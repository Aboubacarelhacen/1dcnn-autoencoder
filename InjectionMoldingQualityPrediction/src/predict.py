"""Prediction utilities for the final saved model.

The trained scikit-learn pipeline expects a fixed set of feature columns. This
module provides a safer interface around that strict requirement:

- accepts raw dataset column names or cleaned project column names;
- reorders columns to the trained feature order;
- ignores extra columns;
- fills missing expected columns with NaN so the pipeline imputer can handle
  them;
- returns clear warnings for anything that may affect prediction quality.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_validation import ValidationReport, attach_predictions, validate_and_prepare_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"


RAW_TO_CLEAN_COLUMN_MAP = {
    "Melt temperature": "melt_temperature",
    "Mold temperature": "mold_temperature",
    "time_to_fill": "filling_time",
    "ZDx - Plasticizing time": "plasticizing_time",
    "ZUx - Cycle time": "cycle_time",
    "SKx - Closing force": "closing_force",
    "SKs - Clamping force peak value": "clamping_force_peak_value",
    "Ms - Torque peak value current cycle": "torque_peak_value_current_cycle",
    "Mm - Torque mean value current cycle": "torque_mean_value_current_cycle",
    "APSs - Specific back pressure peak value": "specific_back_pressure_peak_value",
    "APVs - Specific injection pressure peak value": "specific_injection_pressure_peak_value",
    "CPn - Screw position at the end of hold pressure": "screw_position_at_the_end_of_hold_pressure",
    "SVo - Shot volume": "shot_volume",
}


def _normalize_name(column_name: str) -> str:
    """Normalize a user-provided column name for tolerant matching."""
    normalized = column_name.strip().lower()
    for old, new in [
        ("°", ""),
        ("·", "_"),
        ("/", "_"),
        ("-", "_"),
        (" ", "_"),
        ("(", ""),
        (")", ""),
        (".", ""),
    ]:
        normalized = normalized.replace(old, new)

    while "__" in normalized:
        normalized = normalized.replace("__", "_")

    return normalized.strip("_")


def _build_alias_lookup(feature_columns: Sequence[str]) -> dict[str, str]:
    """Build lookup table from accepted aliases to canonical feature names."""
    alias_lookup: dict[str, str] = {}

    for feature in feature_columns:
        alias_lookup[feature] = feature
        alias_lookup[_normalize_name(feature)] = feature

    for raw_name, clean_name in RAW_TO_CLEAN_COLUMN_MAP.items():
        if clean_name in feature_columns:
            alias_lookup[raw_name] = clean_name
            alias_lookup[_normalize_name(raw_name)] = clean_name

    return alias_lookup


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the saved model artifact."""
    return joblib.load(model_path)


def prepare_input(
    data: Mapping[str, Any] | pd.DataFrame | Sequence[Mapping[str, Any]],
    feature_columns: Sequence[str],
    allow_missing: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare user input for the trained model pipeline.

    Parameters
    ----------
    data:
        One sample as a dictionary, many samples as a list of dictionaries, or a
        pandas DataFrame.
    feature_columns:
        Feature names used during training.
    allow_missing:
        If True, missing features are added as NaN and handled by the model
        pipeline's imputer. If False, missing features raise a ValueError.

    Returns
    -------
    prepared:
        DataFrame ordered exactly like the training feature columns.
    warnings:
        Human-readable warnings about ignored, missing, or coerced columns.
    """
    if isinstance(data, pd.DataFrame):
        input_df = data.copy()
    elif isinstance(data, Mapping):
        input_df = pd.DataFrame([data])
    else:
        input_df = pd.DataFrame(list(data))

    if input_df.empty:
        raise ValueError("No input rows were provided for prediction.")

    warnings: list[str] = []
    alias_lookup = _build_alias_lookup(feature_columns)
    renamed_columns: dict[str, str] = {}
    unknown_columns: list[str] = []

    for column in input_df.columns:
        canonical_name = alias_lookup.get(column) or alias_lookup.get(_normalize_name(str(column)))
        if canonical_name is None:
            unknown_columns.append(str(column))
            continue
        renamed_columns[str(column)] = canonical_name

    input_df = input_df.rename(columns=renamed_columns)

    duplicated_features = input_df.columns[input_df.columns.duplicated()].unique().tolist()
    if duplicated_features:
        raise ValueError(
            "Multiple input columns map to the same feature: "
            + ", ".join(map(str, duplicated_features))
        )

    if unknown_columns:
        warnings.append(
            "Ignored extra columns not used by the model: " + ", ".join(unknown_columns)
        )
        input_df = input_df.drop(columns=unknown_columns)

    missing_columns = [col for col in feature_columns if col not in input_df.columns]
    if missing_columns and not allow_missing:
        raise ValueError("Missing required feature columns: " + ", ".join(missing_columns))

    for column in missing_columns:
        input_df[column] = np.nan

    if missing_columns:
        warnings.append(
            "Missing columns were filled with NaN and will be imputed by the model: "
            + ", ".join(missing_columns)
        )

    prepared = input_df.loc[:, list(feature_columns)].copy()

    for column in prepared.columns:
        missing_before = prepared[column].isna().sum()
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        missing_after = prepared[column].isna().sum()
        introduced_missing = missing_after - missing_before

        if introduced_missing > 0:
            warnings.append(
                f"Column '{column}' had {introduced_missing} non-numeric value(s) converted to NaN."
            )

    return prepared, warnings


def predict_quality(
    data: Mapping[str, Any] | pd.DataFrame | Sequence[Mapping[str, Any]],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    allow_missing: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Predict quality labels and probabilities for one or more samples."""
    artifact = load_model(model_path)
    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    class_mapping = artifact["quality_class_mapping"]

    prepared, warnings = prepare_input(
        data=data,
        feature_columns=feature_columns,
        allow_missing=allow_missing,
    )

    predicted_labels = pipeline.predict(prepared)
    probabilities = pipeline.predict_proba(prepared)
    model_classes = pipeline.named_steps["model"].classes_

    prediction_results = pd.DataFrame(
        {
            "predicted_label": predicted_labels,
            "predicted_class": [class_mapping[int(label)] for label in predicted_labels],
            "confidence": probabilities.max(axis=1),
        }
    )

    for index, class_label in enumerate(model_classes):
        prediction_results[f"probability_class_{int(class_label)}"] = probabilities[:, index]

    return prediction_results, warnings


def predict_uploaded_dataset(
    data: pd.DataFrame,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    max_missing_features: int = 3,
    column_mapping_overrides: dict[str, str | None] | None = None,
) -> tuple[pd.DataFrame, ValidationReport, list[str]]:
    """Validate an uploaded dataset, predict all rows, and append results.

    This is the safest entry point for a frontend or API because it performs
    schema mapping and validation before calling the model.
    """
    prepared, report = validate_and_prepare_dataset(
        data=data,
        max_missing_features=max_missing_features,
        column_mapping_overrides=column_mapping_overrides,
    )

    if not report.can_predict:
        return data.copy(), report, []

    predictions, prediction_warnings = predict_quality(
        prepared,
        model_path=model_path,
        allow_missing=True,
    )
    enriched = attach_predictions(data, predictions)

    return enriched, report, prediction_warnings
