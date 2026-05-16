"""Factory defect intelligence dashboard for injection molding process data."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="matplotlib-"))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.factory_mode import (
    infer_factory_profile,
    load_scatim_dataset1,
    normalize_factory_columns,
    read_factory_csv,
    robust_feature_deviation,
    score_factory_anomalies,
)
from src.explain.counterfactual import (
    compute_feature_stats,
    find_counterfactual,
)
from src.explain.llm_diagnosis import (
    AbnormalSignal,
    CounterfactualSuggestion,
    CycleExplanation,
    OllamaDiagnoser,
    TemplateDiagnoser,
)


WAVEFORM_MODEL_PATH = PROJECT_ROOT / "models" / "waveform_ae.pt"
WAVEFORM_MEAN_PATH = PROJECT_ROOT / "models" / "waveform_normalization_mean.npy"
WAVEFORM_STD_PATH = PROJECT_ROOT / "models" / "waveform_normalization_std.npy"


st.set_page_config(
    page_title="Factory Defect Intelligence",
    layout="wide",
)


def render_table_styles() -> None:
    """Style HTML tables without relying on Streamlit's pyarrow dataframe path."""
    st.markdown(
        """
        <style>
        table.plain-data-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.88rem;
        }
        table.plain-data-table th,
        table.plain-data-table td {
            border-bottom: 1px solid rgba(49, 51, 63, 0.18);
            padding: 0.45rem 0.55rem;
            text-align: left;
            vertical-align: top;
        }
        table.plain-data-table th {
            font-weight: 650;
            background: rgba(49, 51, 63, 0.06);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_table(data: pd.DataFrame, max_rows: int | None = None) -> None:
    """Render tabular output as HTML to avoid pyarrow binary issues."""
    display_data = data.copy()
    if max_rows is not None:
        display_data = display_data.head(max_rows)

    for column in display_data.select_dtypes(include=["float"]).columns:
        display_data[column] = display_data[column].map(
            lambda value: f"{value:.4f}" if pd.notna(value) else ""
        )

    st.markdown(
        display_data.to_html(index=False, escape=True, classes="plain-data-table"),
        unsafe_allow_html=True,
    )


def format_percent(value: float) -> str:
    """Format a ratio as a compact percentage."""
    return f"{value * 100:.1f}%"


@st.cache_data
def load_demo_data() -> pd.DataFrame:
    """Load scatimdata dataset 1 scalar cycle data."""
    return load_scatim_dataset1()


@st.cache_resource
def load_waveform_assets():
    """Load the trained waveform autoencoder, normalization stats, and bundle.

    Returns `(model, bundle, normalized_waveforms)` if all artifacts exist,
    otherwise `None`. Cached as a resource so torch model state is shared
    across reruns.
    """
    if not WAVEFORM_MODEL_PATH.exists():
        return None
    import numpy as np
    from src.waveform.autoencoder import load_model
    from src.waveform.loader import apply_normalization, load_pressure_waveforms

    bundle = load_pressure_waveforms()
    mean = np.load(WAVEFORM_MEAN_PATH)
    std = np.load(WAVEFORM_STD_PATH)
    normalized = apply_normalization(bundle.waveforms, {"mean": mean, "std": std})
    model = load_model(WAVEFORM_MODEL_PATH)
    return model, bundle, normalized


@st.cache_resource
def get_llm_diagnoser():
    """Cached LLM diagnoser (auto-falls back to template if Ollama is down)."""
    return OllamaDiagnoser()


def render_profile(profile) -> None:
    """Render inferred factory dataset profile."""
    st.subheader("Factory Dataset Profile")
    cols = st.columns(4)
    cols[0].metric("Rows", f"{profile.row_count:,}")
    cols[1].metric("Columns", f"{profile.column_count:,}")
    cols[2].metric("Process signals", f"{len(profile.process_columns):,}")
    cols[3].metric("Quality measures", f"{len(profile.quality_columns):,}")

    for message in profile.messages:
        st.warning(message)

    group_rows = [
        {"signal_group": group, "count": len(columns), "columns": ", ".join(columns)}
        for group, columns in profile.feature_groups.items()
    ]
    if group_rows:
        with st.expander("Detected Signal Groups", expanded=True):
            render_table(pd.DataFrame(group_rows))


def render_risk_summary(enriched: pd.DataFrame) -> None:
    """Render anomaly-risk summary and charts."""
    st.subheader("Risk Summary")

    abnormal_count = int((enriched["predicted_process_status"] == "abnormal_process").sum())
    high_risk_count = int((enriched["risk_level"] == "high").sum())
    medium_risk_count = int((enriched["risk_level"] == "medium").sum())
    quality_issue_count = int(enriched.get("quality_deviation_flag", False).sum())

    cols = st.columns(4)
    cols[0].metric("Abnormal cycles", f"{abnormal_count:,}")
    cols[1].metric("High risk", f"{high_risk_count:,}")
    cols[2].metric("Medium risk", f"{medium_risk_count:,}")
    cols[3].metric("Quality deviations", f"{quality_issue_count:,}")

    chart_cols = st.columns([1, 2])

    risk_counts = enriched["risk_level"].value_counts().reindex(
        ["low", "medium", "high"],
        fill_value=0,
    )
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(risk_counts.index, risk_counts.values, color=["#5f7f6f", "#d7a84a", "#b84a4a"])
    ax.set_ylabel("Cycles")
    ax.set_xlabel("Risk level")
    fig.tight_layout()
    chart_cols[0].pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3))
    enriched["anomaly_risk_score"].reset_index(drop=True).plot(ax=ax, linewidth=1.2)
    ax.axhline(0.75, color="#d7a84a", linestyle="--", linewidth=1)
    ax.axhline(0.90, color="#b84a4a", linestyle="--", linewidth=1)
    ax.set_xlabel("Cycle row")
    ax.set_ylabel("Anomaly risk")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    chart_cols[1].pyplot(fig)
    plt.close(fig)


def render_high_risk_cycles(enriched: pd.DataFrame) -> None:
    """Render the cycles operators should inspect first."""
    st.subheader("Cycles To Inspect First")
    columns = [
        "cycle_id",
        "anomaly_risk_score",
        "risk_level",
        "predicted_process_status",
        "inspection_hypothesis",
        "quality_deviation_score",
        "quality_deviation_flag",
        "most_deviant_quality_measure",
        "top_abnormal_feature_1",
        "top_abnormal_feature_1_direction",
        "top_abnormal_feature_1_score",
        "top_abnormal_feature_2",
        "top_abnormal_feature_2_direction",
        "top_abnormal_feature_2_score",
        "top_abnormal_feature_3",
        "top_abnormal_feature_3_direction",
        "top_abnormal_feature_3_score",
    ]
    available_columns = [column for column in columns if column in enriched.columns]
    high_risk = enriched.sort_values("anomaly_risk_score", ascending=False).head(30)
    render_table(high_risk[available_columns])


def render_hypothesis_summary(enriched: pd.DataFrame) -> None:
    """Show process-inspection hypotheses inferred from abnormal signals."""
    st.subheader("Inspection Hypotheses")
    summary = (
        enriched["inspection_hypothesis"]
        .value_counts()
        .rename_axis("hypothesis")
        .reset_index(name="cycles")
    )
    render_table(summary)


def _render_top_features_chart(row: pd.Series) -> None:
    features = []
    scores = []
    for rank in (1, 2, 3):
        feature_col = f"top_abnormal_feature_{rank}"
        score_col = f"top_abnormal_feature_{rank}_score"
        if feature_col in row.index and pd.notna(row[feature_col]):
            features.append(str(row[feature_col]))
            scores.append(float(row[score_col]))
    if not features:
        return
    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.barh(features[::-1], scores[::-1], color="#b84a4a")
    ax.set_xlabel("robust deviation (|z|)")
    ax.set_title("Top abnormal process signals")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _render_waveform_panel(cycle_id: int) -> None:
    assets = load_waveform_assets()
    if assets is None:
        st.info(
            "Waveform autoencoder not available (run "
            "`python -m scripts.train_waveform_ae` to enable)."
        )
        return
    import numpy as np
    import torch

    model, bundle, normalized = assets
    matches = np.where(bundle.cycle_ids == cycle_id)[0]
    if len(matches) == 0:
        st.info(f"No waveform record for cycle_id={cycle_id}.")
        return
    idx = int(matches[0])
    tensor = torch.from_numpy(normalized[idx : idx + 1]).unsqueeze(1)
    with torch.no_grad():
        reconstruction = model(tensor).squeeze().cpu().numpy()
    actual = normalized[idx]
    mse = float(((actual - reconstruction) ** 2).mean())

    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.plot(bundle.time_axis, actual, color="#1f77b4", linewidth=1.0, label="actual")
    ax.plot(
        bundle.time_axis, reconstruction,
        color="#d62728", linewidth=1.0, linestyle="--", label="autoencoder reconstruction",
    )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("normalized pressure")
    ax.set_title(f"Pressure waveform vs reconstruction  (MSE={mse:.3f})")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _render_counterfactual_panel(
    cycle_row: pd.Series,
    pipeline,
    feature_columns: list[str],
    feature_stats: dict,
) -> list[CounterfactualSuggestion]:
    result = find_counterfactual(
        cycle=cycle_row,
        feature_columns=feature_columns,
        pipeline=pipeline,
        feature_stats=feature_stats,
        target_score=0.0,
        budget=500,
    )
    cols = st.columns(3)
    cols[0].metric("Initial score", f"{result.initial_score:+.3f}")
    cols[1].metric("Final score", f"{result.final_score:+.3f}", delta=f"target < 0")
    cols[2].metric("Status", "fixed" if result.success else "not fixed")
    summary = result.summary_table()
    if summary.empty:
        st.info("This cycle is already below the anomaly boundary; no adjustment needed.")
        return []
    render_table(summary.head(8))
    return [
        CounterfactualSuggestion(
            feature=str(row["feature"]),
            direction=str(row["direction"]),
            original_value=float(row["original_value"]),
            new_value=float(row["new_value"]),
        )
        for _, row in summary.head(3).iterrows()
    ]


def _render_llm_panel(explanation: CycleExplanation) -> None:
    diagnoser = get_llm_diagnoser()
    with st.spinner("Generating Turkish operator diagnosis (local llama3.2)..."):
        text = diagnoser.diagnose(explanation)
    st.markdown(f"> {text}")
    template_text = TemplateDiagnoser().diagnose(explanation)
    with st.expander("Template fallback (always grammatical)"):
        st.write(template_text)


def render_drilldown(
    enriched: pd.DataFrame,
    normalized: pd.DataFrame,
    pipeline,
    feature_columns: list[str],
    feature_stats: dict,
    medians,
    scales,
) -> None:
    """Per-cycle drill-down with waveform, counterfactual, and LLM diagnosis."""
    st.subheader("Cycle Drill-down")
    selected_index = st.number_input(
        "Cycle row",
        min_value=0,
        max_value=max(len(enriched) - 1, 0),
        value=0,
        step=1,
    )
    row_index = int(selected_index)
    row = enriched.iloc[row_index]
    cycle_id = int(row.get("cycle_id", row_index))

    cols = st.columns(4)
    cols[0].metric("Risk", str(row["risk_level"]))
    cols[1].metric("Risk score", f"{float(row['anomaly_risk_score']):.3f}")
    cols[2].metric("Status", str(row["predicted_process_status"]))
    cols[3].metric("Hypothesis", str(row["inspection_hypothesis"]))

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Top abnormal signals**")
        _render_top_features_chart(row)
    with right:
        st.markdown("**Counterfactual prescription**")
        suggestions = _render_counterfactual_panel(
            cycle_row=normalized.iloc[row_index],
            pipeline=pipeline,
            feature_columns=feature_columns,
            feature_stats=feature_stats,
        )

    st.markdown("**Pressure waveform (autoencoder reconstruction)**")
    _render_waveform_panel(cycle_id)

    top_signals = []
    cycle_norm = normalized.iloc[row_index]
    deviations = ((cycle_norm[feature_columns] - medians) / scales).astype(float)
    abs_dev = deviations.abs().sort_values(ascending=False)
    for feature in abs_dev.index[:3]:
        direction = "high" if deviations[feature] > 0 else "low"
        top_signals.append(
            AbnormalSignal(
                feature=feature,
                direction=direction,
                value=float(cycle_norm[feature]),
                deviation_score=float(abs_dev[feature]),
            )
        )

    explanation = CycleExplanation(
        cycle_id=cycle_id,
        risk_score=float(row["anomaly_risk_score"]),
        risk_level=str(row["risk_level"]),
        hypothesis=str(row["inspection_hypothesis"]),
        top_signals=top_signals,
        suggestions=suggestions,
    )

    st.markdown("**Operatör için Türkçe teşhis (local LLM)**")
    _render_llm_panel(explanation)


def main() -> None:
    """Run the Streamlit app."""
    render_table_styles()

    st.title("Factory Defect Intelligence")
    st.caption(
        "Flexible process anomaly detection for injection molding cycle data. "
        "This mode does not require the old fixed 13-column schema."
    )

    uploaded_file = st.file_uploader("Upload factory cycle CSV", type=["csv"])
    use_demo_data = st.toggle(
        "Use scatimdata dataset 1 demo",
        value=uploaded_file is None,
    )

    if uploaded_file is None and not use_demo_data:
        st.info("Upload a CSV or enable the scatimdata demo.")
        return

    if uploaded_file is not None:
        try:
            raw_data = read_factory_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
            return
    else:
        raw_data = load_demo_data()

    normalized = normalize_factory_columns(raw_data)
    auto_profile = infer_factory_profile(normalized)

    st.sidebar.header("Model Setup")
    contamination = st.sidebar.slider(
        "Expected abnormal cycle rate",
        min_value=0.01,
        max_value=0.25,
        value=0.08,
        step=0.01,
    )

    numeric_options = auto_profile.numeric_columns
    selected_quality_columns = st.sidebar.multiselect(
        "Quality measurement columns",
        options=numeric_options,
        default=auto_profile.quality_columns,
    )
    selected_id_columns = st.sidebar.multiselect(
        "Identifier columns",
        options=numeric_options,
        default=auto_profile.id_columns,
    )

    configured_profile = infer_factory_profile(
        normalized,
        quality_columns=selected_quality_columns,
        id_columns=selected_id_columns,
    )
    selected_process_columns = st.sidebar.multiselect(
        "Process signal columns",
        options=numeric_options,
        default=configured_profile.process_columns,
    )

    render_profile(configured_profile)

    try:
        enriched, profile, pipeline = score_factory_anomalies(
            normalized,
            process_columns=selected_process_columns,
            quality_columns=selected_quality_columns,
            contamination=contamination,
        )
    except Exception as exc:
        st.error(f"Could not score factory dataset: {exc}")
        return

    feature_columns = list(profile.process_columns)
    feature_frame = normalized[feature_columns]
    feature_stats = compute_feature_stats(feature_frame)
    _, medians, scales = robust_feature_deviation(normalized, feature_columns)

    render_risk_summary(enriched)
    render_hypothesis_summary(enriched)
    render_high_risk_cycles(enriched)
    render_drilldown(
        enriched=enriched,
        normalized=normalized,
        pipeline=pipeline,
        feature_columns=feature_columns,
        feature_stats=feature_stats,
        medians=medians,
        scales=scales,
    )

    st.download_button(
        "Download enriched factory-risk CSV",
        data=enriched.to_csv(index=False).encode("utf-8"),
        file_name="factory_defect_intelligence_output.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
