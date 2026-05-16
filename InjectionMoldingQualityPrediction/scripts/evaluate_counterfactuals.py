"""Evaluate counterfactual success rate on real flagged cycles.

For every cycle classified as anomalous by the scalar Isolation Forest,
run the counterfactual search and record whether the cycle could be
brought below the decision boundary within the evaluation budget.

Run from project root:
    python -m scripts.evaluate_counterfactuals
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
from src.factory_mode import (
    load_scatim_dataset1,
    normalize_factory_columns,
    prepare_factory_dataset,
    score_factory_anomalies,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "reports" / "results.json"


def main(budget: int = 500, max_cycles: int | None = None) -> None:
    start = time.time()
    print("Loading and scoring scalar data...")
    raw = load_scatim_dataset1()
    enriched, profile, pipeline = score_factory_anomalies(raw, contamination=0.08)

    normalized, _ = prepare_factory_dataset(raw)
    feature_columns = profile.process_columns
    feature_frame = normalized[feature_columns]

    print(f"  process features: {len(feature_columns)}")
    stats = compute_feature_stats(feature_frame)

    scores = raw_anomaly_score(pipeline, feature_frame)
    flagged_mask = scores >= 0.0
    flagged_idx = np.where(flagged_mask)[0]
    print(f"  cycles flagged by Isolation Forest: {len(flagged_idx)}")

    if max_cycles is not None:
        flagged_idx = flagged_idx[:max_cycles]

    successes = 0
    total_steps = 0
    total_features_changed = 0
    examples: list[dict] = []
    for cycle_index in flagged_idx:
        cycle = feature_frame.iloc[cycle_index]
        result = find_counterfactual(
            cycle=cycle,
            feature_columns=feature_columns,
            pipeline=pipeline,
            feature_stats=stats,
            target_score=0.0,
            budget=budget,
        )
        if result.success:
            successes += 1
        total_steps += len(result.steps)
        total_features_changed += result.n_features_changed
        if len(examples) < 5 and result.success and result.steps:
            examples.append(
                {
                    "cycle_index": int(cycle_index),
                    "initial_score": result.initial_score,
                    "final_score": result.final_score,
                    "evaluations_used": result.evaluations_used,
                    "changes": result.summary_table().to_dict(orient="records"),
                }
            )

    n = len(flagged_idx)
    success_rate = successes / n if n else float("nan")
    avg_steps = total_steps / n if n else 0.0
    avg_features = total_features_changed / n if n else 0.0

    print()
    print(f"Counterfactual success rate: {success_rate:.3f}  ({successes}/{n})")
    print(f"Average steps per cycle:     {avg_steps:.2f}")
    print(f"Average features changed:    {avg_features:.2f}")

    results: dict = {}
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text())
    results["counterfactual"] = {
        "n_flagged_cycles": int(n),
        "successes": int(successes),
        "success_rate": float(success_rate),
        "avg_steps_per_cycle": float(avg_steps),
        "avg_features_changed": float(avg_features),
        "budget": int(budget),
        "examples": examples,
        "seconds": round(time.time() - start, 1),
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nUpdated: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
