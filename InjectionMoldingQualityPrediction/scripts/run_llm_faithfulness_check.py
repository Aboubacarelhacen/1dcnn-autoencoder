"""Faithfulness audit of the local LLM diagnoser on real flagged cycles.

For each high-risk cycle, build the deterministic explanation tuple
(top abnormal signals + counterfactual suggestions), run both the
Ollama LLM and the template diagnoser, and check that the LLM
response references only the features supplied to it. The audit
report is saved to `reports/llm_faithfulness_check.md`.

Run from project root:
    python -m scripts.run_llm_faithfulness_check
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.explain.counterfactual import (
    compute_feature_stats,
    find_counterfactual,
    raw_anomaly_score,
)
from src.explain.llm_diagnosis import (
    AbnormalSignal,
    CounterfactualSuggestion,
    CycleExplanation,
    OllamaDiagnoser,
    TemplateDiagnoser,
    mentions_only,
)
from src.factory_mode import (
    load_scatim_dataset1,
    prepare_factory_dataset,
    robust_feature_deviation,
    score_factory_anomalies,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_PATH = REPORTS_DIR / "results.json"
AUDIT_PATH = REPORTS_DIR / "llm_faithfulness_check.md"
N_CYCLES = 20


def build_explanation(
    cycle_id: int | str,
    cycle_row: pd.Series,
    feature_columns: list[str],
    medians: pd.Series,
    scales: pd.Series,
    hypothesis: str,
    risk_score: float,
    risk_level: str,
    suggestions: list[CounterfactualSuggestion],
) -> CycleExplanation:
    deviations = ((cycle_row[feature_columns] - medians) / scales).astype(float)
    abs_deviations = deviations.abs().sort_values(ascending=False)
    top_signals = []
    for feature in abs_deviations.index[:3]:
        direction = "high" if deviations[feature] > 0 else "low"
        top_signals.append(
            AbnormalSignal(
                feature=feature,
                direction=direction,
                value=float(cycle_row[feature]),
                deviation_score=float(abs_deviations[feature]),
            )
        )
    return CycleExplanation(
        cycle_id=cycle_id,
        risk_score=float(risk_score),
        risk_level=risk_level,
        hypothesis=hypothesis,
        top_signals=top_signals,
        suggestions=suggestions,
    )


def main(n_cycles: int = N_CYCLES) -> None:
    start = time.time()
    print(f"Auditing LLM faithfulness on {n_cycles} real flagged cycles...")

    raw = load_scatim_dataset1()
    enriched, profile, pipeline = score_factory_anomalies(raw, contamination=0.08)
    normalized, _ = prepare_factory_dataset(raw)
    feature_columns = profile.process_columns
    feature_frame = normalized[feature_columns]
    stats = compute_feature_stats(feature_frame)
    deviations, medians, scales = robust_feature_deviation(normalized, feature_columns)

    scores = raw_anomaly_score(pipeline, feature_frame)
    order = np.argsort(-scores)
    flagged_idx = [i for i in order if scores[i] >= 0.0][:n_cycles]
    print(f"  selected {len(flagged_idx)} highest-scoring flagged cycles")

    llm = OllamaDiagnoser()
    template = TemplateDiagnoser()

    rows = []
    for cycle_index in flagged_idx:
        cycle_row = normalized.iloc[cycle_index]
        cycle_id = int(cycle_row.get("cycle_id", cycle_index))
        risk_score = float(enriched.iloc[cycle_index]["anomaly_risk_score"])
        risk_level = str(enriched.iloc[cycle_index]["risk_level"])
        hypothesis = str(enriched.iloc[cycle_index].get("inspection_hypothesis", "general_process_anomaly"))

        cf_result = find_counterfactual(
            cycle=cycle_row,
            feature_columns=feature_columns,
            pipeline=pipeline,
            feature_stats=stats,
            target_score=0.0,
            budget=500,
        )
        cf_summary = cf_result.summary_table()
        suggestions = [
            CounterfactualSuggestion(
                feature=str(row["feature"]),
                direction=str(row["direction"]),
                original_value=float(row["original_value"]),
                new_value=float(row["new_value"]),
            )
            for _, row in cf_summary.head(3).iterrows()
        ]

        explanation = build_explanation(
            cycle_id=cycle_id,
            cycle_row=cycle_row,
            feature_columns=feature_columns,
            medians=medians,
            scales=scales,
            hypothesis=hypothesis,
            risk_score=risk_score,
            risk_level=risk_level,
            suggestions=suggestions,
        )

        llm_text = llm.diagnose(explanation)
        template_text = template.diagnose(explanation)
        allowed = explanation.referenced_features()
        llm_ok, llm_off = mentions_only(llm_text, allowed)
        template_ok, template_off = mentions_only(template_text, allowed)

        rows.append(
            {
                "cycle_id": cycle_id,
                "risk": risk_score,
                "hypothesis": hypothesis,
                "n_suggestions": len(suggestions),
                "llm_ok": llm_ok,
                "llm_offending": llm_off,
                "template_ok": template_ok,
                "llm_text": llm_text,
                "template_text": template_text,
                "explanation": explanation.to_payload(),
            }
        )

    llm_pass = sum(1 for r in rows if r["llm_ok"])
    template_pass = sum(1 for r in rows if r["template_ok"])
    llm_rate = llm_pass / len(rows)
    template_rate = template_pass / len(rows)

    print(f"  LLM faithfulness:      {llm_pass}/{len(rows)}  ({llm_rate:.0%})")
    print(f"  Template faithfulness: {template_pass}/{len(rows)}  ({template_rate:.0%})")

    lines = ["# LLM Faithfulness Check\n"]
    lines.append(
        f"Audited {len(rows)} highest-risk flagged cycles. Faithfulness means "
        "the response references only features supplied in the explanation tuple.\n"
    )
    lines.append("| Metric | Value |\n|---|---|")
    lines.append(f"| LLM model | `llama3.2:latest` via Ollama |")
    lines.append(f"| LLM faithfulness rate | **{llm_rate:.0%}** ({llm_pass}/{len(rows)}) |")
    lines.append(f"| Template faithfulness rate | **{template_rate:.0%}** ({template_pass}/{len(rows)}) |")
    lines.append(f"| Audit runtime | {round(time.time() - start, 1)} s |\n")

    lines.append("## Per-cycle results\n")
    for r in rows:
        status_llm = "PASS" if r["llm_ok"] else "FAIL"
        lines.append(f"### Cycle {r['cycle_id']} — LLM {status_llm}")
        lines.append(f"- risk={r['risk']:.3f}, hypothesis=`{r['hypothesis']}`")
        if r["llm_offending"]:
            lines.append(f"- offending feature mentions: {r['llm_offending']}")
        lines.append(f"\n**LLM:** {r['llm_text']}\n")
        lines.append(f"**Template:** {r['template_text']}\n")

    AUDIT_PATH.write_text("\n".join(lines), encoding="utf-8")

    results: dict = {}
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text())
    results["llm_faithfulness"] = {
        "n_cycles": len(rows),
        "llm_pass_rate": float(llm_rate),
        "template_pass_rate": float(template_rate),
        "model": "llama3.2:latest",
        "seconds": round(time.time() - start, 1),
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nWritten audit: {AUDIT_PATH}")


if __name__ == "__main__":
    main()
