"""Dataset ingestion and validation for batch defect prediction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from src.schema import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TRAINING_RANGES,
    build_alias_lookup,
    display_feature,
    normalize_column_name,
)


@dataclass
class RangeWarning:
    """Summary of values outside the training data range."""

    column: str
    display_name: str
    training_min: float
    training_max: float
    out_of_range_count: int
    out_of_range_percent: float


@dataclass
class ValidationReport:
    """Structured report for uploaded production data."""

    row_count: int
    can_predict: bool
    mapped_columns: dict[str, str] = field(default_factory=dict)
    missing_columns: list[str] = field(default_factory=list)
    ignored_columns: list[str] = field(default_factory=list)
    duplicate_mappings: dict[str, list[str]] = field(default_factory=dict)
    non_numeric_counts: dict[str, int] = field(default_factory=dict)
    missing_value_counts: dict[str, int] = field(default_factory=dict)
    range_warnings: list[RangeWarning] = field(default_factory=list)
    target_column: str | None = None
    messages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the report to plain Python objects for APIs or UI display."""
        return asdict(self)


def map_columns(
    columns: list[str],
    column_mapping_overrides: dict[str, str | None] | None = None,
) -> tuple[dict[str, str], list[str], dict[str, list[str]]]:
    """Map uploaded column names to the canonical project schema."""
    alias_lookup = build_alias_lookup()
    column_mapping_overrides = column_mapping_overrides or {}
    mapped_columns: dict[str, str] = {}
    ignored_columns: list[str] = []
    reverse_mapping: dict[str, list[str]] = {}

    for column in columns:
        if column in column_mapping_overrides:
            canonical = column_mapping_overrides[column]
        else:
            canonical = alias_lookup.get(column) or alias_lookup.get(
                normalize_column_name(column)
            )

        if canonical is None:
            ignored_columns.append(column)
            continue

        mapped_columns[column] = canonical
        reverse_mapping.setdefault(canonical, []).append(column)

    duplicate_mappings = {
        canonical: originals
        for canonical, originals in reverse_mapping.items()
        if len(originals) > 1
    }

    return mapped_columns, ignored_columns, duplicate_mappings


def validate_and_prepare_dataset(
    data: pd.DataFrame,
    max_missing_features: int = 3,
    column_mapping_overrides: dict[str, str | None] | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate uploaded data and return model-ready feature columns.

    Missing feature columns are filled with NaN only when the dataset still has
    enough signal to make a prediction. The model pipeline's imputer handles the
    actual replacement values during prediction.
    """
    if data.empty:
        report = ValidationReport(
            row_count=0,
            can_predict=False,
            messages=["The uploaded dataset is empty."],
        )
        return pd.DataFrame(columns=FEATURE_COLUMNS), report

    original_columns = [str(column) for column in data.columns]
    input_df = data.copy()
    input_df.columns = original_columns

    mapped_columns, ignored_columns, duplicate_mappings = map_columns(
        original_columns,
        column_mapping_overrides=column_mapping_overrides,
    )
    target_original = next(
        (
            original
            for original, canonical in mapped_columns.items()
            if canonical == TARGET_COLUMN
        ),
        None,
    )

    report = ValidationReport(
        row_count=len(input_df),
        can_predict=True,
        mapped_columns=mapped_columns,
        ignored_columns=ignored_columns,
        duplicate_mappings=duplicate_mappings,
        target_column=target_original,
    )

    if duplicate_mappings:
        report.can_predict = False
        report.messages.append(
            "Multiple uploaded columns map to the same model field. Resolve the "
            "duplicates before prediction."
        )
        return pd.DataFrame(columns=FEATURE_COLUMNS), report

    feature_mapping = {
        original: canonical
        for original, canonical in mapped_columns.items()
        if canonical in FEATURE_COLUMNS
    }

    prepared = input_df.loc[:, list(feature_mapping.keys())].rename(columns=feature_mapping)
    report.missing_columns = [
        feature for feature in FEATURE_COLUMNS if feature not in prepared.columns
    ]

    if len(report.missing_columns) > max_missing_features:
        report.can_predict = False
        report.messages.append(
            f"{len(report.missing_columns)} required model fields are missing. "
            f"The limit is {max_missing_features}; prediction is blocked."
        )
        return pd.DataFrame(columns=FEATURE_COLUMNS), report

    for column in report.missing_columns:
        prepared[column] = pd.NA

    prepared = prepared.loc[:, FEATURE_COLUMNS].copy()

    for column in FEATURE_COLUMNS:
        missing_before = prepared[column].isna().sum()
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        missing_after = prepared[column].isna().sum()

        introduced_missing = int(missing_after - missing_before)
        if introduced_missing > 0:
            report.non_numeric_counts[column] = introduced_missing

        if missing_after > 0:
            report.missing_value_counts[column] = int(missing_after)

    for column, (min_value, max_value) in TRAINING_RANGES.items():
        series = prepared[column].dropna()
        if series.empty:
            continue

        out_of_range = (series < min_value) | (series > max_value)
        out_of_range_count = int(out_of_range.sum())
        if out_of_range_count == 0:
            continue

        report.range_warnings.append(
            RangeWarning(
                column=column,
                display_name=display_feature(column),
                training_min=min_value,
                training_max=max_value,
                out_of_range_count=out_of_range_count,
                out_of_range_percent=round(out_of_range_count / len(prepared) * 100, 2),
            )
        )

    if report.missing_columns:
        report.messages.append(
            "Missing model fields were filled with NaN and will be imputed by "
            "the model. Predictions may be less reliable."
        )

    if report.non_numeric_counts:
        report.messages.append(
            "Some values could not be converted to numbers and were treated as missing."
        )

    if report.range_warnings:
        report.messages.append(
            "Some values are outside the training data range. Treat those "
            "predictions as lower-confidence extrapolations."
        )

    return prepared, report


def attach_predictions(
    original_data: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Append model prediction columns to the uploaded dataset."""
    enriched = original_data.reset_index(drop=True).copy()
    prediction_columns = predictions.reset_index(drop=True).copy()
    return pd.concat([enriched, prediction_columns], axis=1)
