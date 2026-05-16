"""Flexible factory-mode analytics for injection molding process data.

This module is intentionally not tied to the old 13-column demo model. It accepts
factory-style cycle data with arbitrary numeric process columns, trains an
unsupervised process anomaly model, and explains high-risk cycles by ranking the
signals that deviate most from the normal process center.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_SCATIM_DATASET1_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "external"
    / "scatimdata"
    / "dataset1"
    / "ds1_scalar_and_quality.csv"
)

SCATIM_COLUMN_MAP = {
    "cycle_counter": "cycle_id",
    "cycle_time": "cycle_time",
    "umschaltvolumen": "switchover_volume",
    "maximaler_spritzdruck": "max_injection_pressure",
    "umschaltspritzdruck": "switchover_injection_pressure",
    "einspritzzeit": "injection_time",
    "massepolster": "melt_cushion",
    "dosierzeit": "dosing_time",
    "zylinderheizzone_1": "barrel_heating_zone_1",
    "zylinderheizzone_2": "barrel_heating_zone_2",
    "zylinderheizzone_3": "barrel_heating_zone_3",
    "zylinderheizzone_4": "barrel_heating_zone_4",
    "zylinderheizzone_5": "barrel_heating_zone_5",
    "zylinderheizzone_6": "barrel_heating_zone_6",
    "zylinderheizzone_7": "barrel_heating_zone_7",
    "zylinderheizzone_8": "barrel_heating_zone_8",
    "werkzeugheizkreis_1": "mold_heating_circuit_1",
    "oeil_temperatur_ist": "oil_temperature_actual",
    "staudruck_ist": "back_pressure_actual",
    "weight": "part_weight",
    "distanceA": "dimension_distance_a",
}

DEFAULT_ID_COLUMNS = {"cycle_id", "cycle_counter", "timestamp", "date", "time"}
DEFAULT_QUALITY_COLUMNS = {"part_weight", "dimension_distance_a", "weight", "distanceA"}

FEATURE_GROUP_KEYWORDS = {
    "pressure": ["pressure", "druck", "staudruck", "spritzdruck"],
    "temperature": ["temperature", "temperatur", "heating", "heizzone", "heizkreis"],
    "time": ["time", "zeit"],
    "position_volume": ["volume", "volumen", "cushion", "polster", "position"],
    "cycle_identity": ["cycle_id", "cycle_counter"],
}


@dataclass
class FactoryProfile:
    """Summary of a factory dataset after schema inference."""

    row_count: int
    column_count: int
    numeric_columns: list[str]
    process_columns: list[str]
    quality_columns: list[str]
    id_columns: list[str]
    feature_groups: dict[str, list[str]]
    messages: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return plain Python objects for app/API use."""
        return asdict(self)


def read_factory_csv(path_or_file: str | Path | Any) -> pd.DataFrame:
    """Read a factory CSV with automatic delimiter detection."""
    return pd.read_csv(path_or_file, sep=None, engine="python")


def _coerce_numeric_series(series: pd.Series) -> pd.Series:
    """Convert common factory numeric formats, including decimal commas."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def normalize_factory_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize known scatimdata columns while preserving unknown factory fields."""
    normalized = data.copy()
    normalized.columns = [str(column).strip() for column in normalized.columns]
    normalized = normalized.rename(columns=SCATIM_COLUMN_MAP)

    for column in normalized.columns:
        converted = _coerce_numeric_series(normalized[column])
        if converted.notna().sum() > 0:
            normalized[column] = converted

    return normalized


def infer_feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Group detected process fields into industrial signal categories."""
    groups: dict[str, list[str]] = {}
    for column in columns:
        normalized = column.lower()
        matched = False
        for group, keywords in FEATURE_GROUP_KEYWORDS.items():
            if any(keyword in normalized for keyword in keywords):
                groups.setdefault(group, []).append(column)
                matched = True
        if not matched:
            groups.setdefault("other_process", []).append(column)

    return groups


def infer_factory_profile(
    data: pd.DataFrame,
    quality_columns: list[str] | None = None,
    id_columns: list[str] | None = None,
) -> FactoryProfile:
    """Infer usable numeric process columns and quality columns."""
    normalized = normalize_factory_columns(data)
    numeric_columns = [
        column
        for column in normalized.columns
        if pd.api.types.is_numeric_dtype(normalized[column])
        and normalized[column].notna().sum() > 0
    ]

    requested_quality = set(quality_columns or [])
    requested_ids = set(id_columns or [])

    inferred_quality = [
        column
        for column in numeric_columns
        if column in DEFAULT_QUALITY_COLUMNS or column in requested_quality
    ]
    inferred_ids = [
        column
        for column in numeric_columns
        if column in DEFAULT_ID_COLUMNS or column in requested_ids
    ]

    excluded = set(inferred_quality) | set(inferred_ids)
    process_columns = [
        column
        for column in numeric_columns
        if column not in excluded and normalized[column].nunique(dropna=True) > 1
    ]

    messages = []
    if not inferred_quality:
        messages.append(
            "No quality measurement column was detected. The system will still "
            "score process anomalies, but it cannot label quality deviations."
        )
    if len(process_columns) < 3:
        messages.append(
            "Fewer than three numeric process columns were detected. Anomaly "
            "scores may be weak."
        )

    return FactoryProfile(
        row_count=len(normalized),
        column_count=len(normalized.columns),
        numeric_columns=numeric_columns,
        process_columns=process_columns,
        quality_columns=inferred_quality,
        id_columns=inferred_ids,
        feature_groups=infer_feature_groups(process_columns),
        messages=messages,
    )


def prepare_factory_dataset(
    data: pd.DataFrame,
    process_columns: list[str] | None = None,
    quality_columns: list[str] | None = None,
    id_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, FactoryProfile]:
    """Normalize factory data and return numeric process columns."""
    normalized = normalize_factory_columns(data)
    profile = infer_factory_profile(
        normalized,
        quality_columns=quality_columns,
        id_columns=id_columns,
    )

    selected_process_columns = process_columns or profile.process_columns
    missing = [
        column for column in selected_process_columns if column not in normalized.columns
    ]
    if missing:
        raise ValueError("Selected process columns are missing: " + ", ".join(missing))

    return normalized, profile


def _min_max_scale(values: np.ndarray) -> np.ndarray:
    """Scale values into [0, 1] while handling constant vectors."""
    min_value = np.nanmin(values)
    max_value = np.nanmax(values)
    if np.isclose(max_value, min_value):
        return np.zeros_like(values, dtype=float)
    return (values - min_value) / (max_value - min_value)


def _risk_level(score: float) -> str:
    """Convert a 0-1 risk score into a compact business label."""
    if score >= 0.90:
        return "high"
    if score >= 0.75:
        return "medium"
    return "low"


def robust_feature_deviation(
    prepared: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return robust absolute z-like deviations for explanation."""
    features = prepared[feature_columns].copy()
    medians = features.median(numeric_only=True)
    q1 = features.quantile(0.25, numeric_only=True)
    q3 = features.quantile(0.75, numeric_only=True)
    iqr = (q3 - q1).replace(0, np.nan)
    fallback_scale = features.std(numeric_only=True).replace(0, np.nan)
    scale = iqr.fillna(fallback_scale).fillna(1.0)
    deviations = ((features - medians) / scale).abs()
    return deviations, medians, scale


def top_deviation_features(
    deviations: pd.DataFrame,
    signed_deviations: pd.DataFrame,
    top_n: int = 3,
) -> pd.DataFrame:
    """Return top abnormal process features per row."""
    rows: list[dict[str, Any]] = []
    for row_index, row in deviations.iterrows():
        ranked = row.sort_values(ascending=False).head(top_n)
        result: dict[str, Any] = {}
        for rank, (feature, score) in enumerate(ranked.items(), start=1):
            signed_score = signed_deviations.loc[row_index, feature]
            result[f"top_abnormal_feature_{rank}"] = feature
            result[f"top_abnormal_feature_{rank}_score"] = score
            result[f"top_abnormal_feature_{rank}_direction"] = (
                "high" if signed_score > 0 else "low"
            )
        rows.append(result)

    return pd.DataFrame(rows, index=deviations.index)


def infer_defect_hypotheses(signed_deviations: pd.DataFrame) -> pd.Series:
    """Infer practical inspection hypotheses from process-signal deviations.

    These are not ground-truth defect labels. They are operator-facing triage
    hints that combine anomaly detection with basic injection-molding process
    logic.
    """
    hypotheses: list[str] = []
    for _, row in signed_deviations.iterrows():
        if row.abs().max() < 1.5:
            hypotheses.append("normal_process_window")
            continue

        low_pressure = any(
            row.get(feature, 0) <= -1.5
            for feature in [
                "max_injection_pressure",
                "switchover_injection_pressure",
                "back_pressure_actual",
            ]
        )
        high_pressure = any(
            row.get(feature, 0) >= 1.5
            for feature in [
                "max_injection_pressure",
                "switchover_injection_pressure",
                "back_pressure_actual",
            ]
        )
        low_fill_or_volume = any(
            row.get(feature, 0) <= -1.5
            for feature in ["switchover_volume", "injection_time", "melt_cushion"]
        )
        high_fill_or_volume = any(
            row.get(feature, 0) >= 1.5
            for feature in ["switchover_volume", "melt_cushion"]
        )
        high_temperature = any(
            value >= 1.5
            for feature, value in row.items()
            if "temperature" in feature or "heating" in feature
        )
        low_temperature = any(
            value <= -1.5
            for feature, value in row.items()
            if "temperature" in feature or "heating" in feature
        )

        if low_pressure or low_fill_or_volume or low_temperature:
            hypotheses.append("short_shot_or_underfill_risk")
        elif high_pressure and high_fill_or_volume:
            hypotheses.append("flash_or_overpacking_risk")
        elif high_temperature and high_pressure:
            hypotheses.append("burn_mark_or_material_degradation_risk")
        elif high_pressure:
            hypotheses.append("packing_pressure_related_risk")
        else:
            hypotheses.append("general_process_anomaly")

    return pd.Series(hypotheses, index=signed_deviations.index)


def score_quality_deviation(
    prepared: pd.DataFrame,
    quality_columns: list[str],
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Score deviations in available measured quality columns."""
    if not quality_columns:
        return pd.DataFrame(index=prepared.index)

    deviations, _, _ = robust_feature_deviation(prepared, quality_columns)
    result = pd.DataFrame(index=prepared.index)
    result["quality_deviation_score"] = deviations.max(axis=1)
    result["quality_deviation_flag"] = result["quality_deviation_score"] >= threshold
    result["most_deviant_quality_measure"] = deviations.idxmax(axis=1)
    return result


def score_factory_anomalies(
    data: pd.DataFrame,
    process_columns: list[str] | None = None,
    quality_columns: list[str] | None = None,
    contamination: float = 0.08,
    random_state: int = 42,
) -> tuple[pd.DataFrame, FactoryProfile, Pipeline]:
    """Train an anomaly model on the uploaded batch and append risk outputs."""
    prepared, profile = prepare_factory_dataset(
        data,
        process_columns=process_columns,
        quality_columns=quality_columns,
    )
    selected_process_columns = process_columns or profile.process_columns

    if len(selected_process_columns) < 3:
        raise ValueError("At least three numeric process columns are required.")

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=250,
                    contamination=contamination,
                    random_state=random_state,
                ),
            ),
        ]
    )
    feature_frame = prepared[selected_process_columns]
    model.fit(feature_frame)

    raw_anomaly_score = -model.named_steps["model"].decision_function(
        model[:-1].transform(feature_frame)
    )
    anomaly_risk_score = _min_max_scale(raw_anomaly_score)
    predicted_outlier = model.named_steps["model"].predict(
        model[:-1].transform(feature_frame)
    )

    deviations, medians, scale = robust_feature_deviation(
        prepared,
        selected_process_columns,
    )
    signed_deviations = (prepared[selected_process_columns] - medians) / scale
    top_features = top_deviation_features(deviations, signed_deviations)
    quality_scores = score_quality_deviation(prepared, profile.quality_columns)

    enriched = prepared.copy()
    enriched["anomaly_score"] = raw_anomaly_score
    enriched["anomaly_risk_score"] = anomaly_risk_score
    enriched["risk_level"] = [_risk_level(score) for score in anomaly_risk_score]
    enriched["predicted_process_status"] = np.where(
        predicted_outlier == -1,
        "abnormal_process",
        "normal_process",
    )
    hypotheses = infer_defect_hypotheses(signed_deviations)
    enriched["inspection_hypothesis"] = np.where(
        enriched["anomaly_risk_score"] >= 0.75,
        hypotheses,
        "normal_process_window",
    )
    enriched = pd.concat(
        [enriched.reset_index(drop=True), top_features.reset_index(drop=True)],
        axis=1,
    )

    if not quality_scores.empty:
        enriched = pd.concat(
            [enriched.reset_index(drop=True), quality_scores.reset_index(drop=True)],
            axis=1,
        )

    return enriched, profile, model


def load_scatim_dataset1() -> pd.DataFrame:
    """Load the downloaded scatimdata dataset 1 scalar/quality file."""
    return read_factory_csv(DEFAULT_SCATIM_DATASET1_PATH)
