"""Canonical schema for injection molding defect prediction.

The rest of the project should use these internal names even when uploaded
factory files use different column labels.
"""

from __future__ import annotations


TARGET_COLUMN = "quality_label"

FEATURE_COLUMNS = [
    "melt_temperature",
    "mold_temperature",
    "filling_time",
    "plasticizing_time",
    "cycle_time",
    "closing_force",
    "clamping_force_peak_value",
    "torque_peak_value_current_cycle",
    "torque_mean_value_current_cycle",
    "specific_back_pressure_peak_value",
    "specific_injection_pressure_peak_value",
    "screw_position_at_the_end_of_hold_pressure",
    "shot_volume",
]

QUALITY_CLASS_MAPPING = {
    1: "Waste",
    2: "Acceptable",
    3: "Target / Good quality",
    4: "Inefficient / Over-quality",
}

FEATURE_DISPLAY_NAMES = {
    "melt_temperature": "Melt temperature",
    "mold_temperature": "Mold temperature",
    "filling_time": "Filling time",
    "plasticizing_time": "Plasticizing time",
    "cycle_time": "Cycle time",
    "closing_force": "Closing force",
    "clamping_force_peak_value": "Clamping force peak value",
    "torque_peak_value_current_cycle": "Torque peak value current cycle",
    "torque_mean_value_current_cycle": "Torque mean value current cycle",
    "specific_back_pressure_peak_value": "Specific back pressure peak value",
    "specific_injection_pressure_peak_value": "Specific injection pressure peak value",
    "screw_position_at_the_end_of_hold_pressure": (
        "Screw position at the end of hold pressure"
    ),
    "shot_volume": "Shot volume",
}

FEATURE_UNITS = {
    "melt_temperature": "deg C",
    "mold_temperature": "deg C",
    "filling_time": "s",
    "plasticizing_time": "s",
    "cycle_time": "s",
    "closing_force": "kN",
    "clamping_force_peak_value": "kN",
    "torque_peak_value_current_cycle": "%",
    "torque_mean_value_current_cycle": "%",
    "specific_back_pressure_peak_value": "bar",
    "specific_injection_pressure_peak_value": "bar",
    "screw_position_at_the_end_of_hold_pressure": "mm",
    "shot_volume": "cm3",
}

# Observed min/max values from data/processed/injection_molding_cleaned.csv.
# The validator uses these as a drift warning, not as a hard rejection rule.
TRAINING_RANGES = {
    "melt_temperature": (81.747, 155.032),
    "mold_temperature": (78.409, 82.159),
    "filling_time": (6.084, 11.232),
    "plasticizing_time": (2.780, 6.610),
    "cycle_time": (74.780, 75.790),
    "closing_force": (876.700, 930.600),
    "clamping_force_peak_value": (894.800, 946.500),
    "torque_peak_value_current_cycle": (94.200, 130.300),
    "torque_mean_value_current_cycle": (76.500, 114.900),
    "specific_back_pressure_peak_value": (144.800, 150.500),
    "specific_injection_pressure_peak_value": (780.500, 943.000),
    "screw_position_at_the_end_of_hold_pressure": (8.330, 9.060),
    "shot_volume": (18.510, 19.230),
}

RAW_COLUMN_ALIASES = {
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
    "APVs - Specific injection pressure peak value": (
        "specific_injection_pressure_peak_value"
    ),
    "CPn - Screw position at the end of hold pressure": (
        "screw_position_at_the_end_of_hold_pressure"
    ),
    "SVo - Shot volume": "shot_volume",
    "Quality": TARGET_COLUMN,
    "quality": TARGET_COLUMN,
    "quality label": TARGET_COLUMN,
    "quality_label": TARGET_COLUMN,
}

EXTRA_COLUMN_ALIASES = {
    "melt temp": "melt_temperature",
    "melt_temp": "melt_temperature",
    "melt temp c": "melt_temperature",
    "melt_temperature_c": "melt_temperature",
    "barrel temperature": "melt_temperature",
    "barrel_temp": "melt_temperature",
    "mold temp": "mold_temperature",
    "mold_temp": "mold_temperature",
    "mold temp c": "mold_temperature",
    "mold_temperature_c": "mold_temperature",
    "fill time": "filling_time",
    "fill_time": "filling_time",
    "injection time": "filling_time",
    "injection_time": "filling_time",
    "plasticizing time": "plasticizing_time",
    "plast time": "plasticizing_time",
    "cycle time": "cycle_time",
    "clamp force": "closing_force",
    "closing force": "closing_force",
    "clamping force": "clamping_force_peak_value",
    "peak clamp force": "clamping_force_peak_value",
    "torque peak": "torque_peak_value_current_cycle",
    "peak torque": "torque_peak_value_current_cycle",
    "torque mean": "torque_mean_value_current_cycle",
    "mean torque": "torque_mean_value_current_cycle",
    "back pressure": "specific_back_pressure_peak_value",
    "specific back pressure": "specific_back_pressure_peak_value",
    "injection pressure": "specific_injection_pressure_peak_value",
    "specific injection pressure": "specific_injection_pressure_peak_value",
    "screw position": "screw_position_at_the_end_of_hold_pressure",
    "hold pressure screw position": "screw_position_at_the_end_of_hold_pressure",
    "shot volume": "shot_volume",
    "shot_size": "shot_volume",
    "shot size": "shot_volume",
    "defect": TARGET_COLUMN,
    "label": TARGET_COLUMN,
    "target": TARGET_COLUMN,
}


def normalize_column_name(column_name: str) -> str:
    """Normalize user-provided column names for tolerant matching."""
    normalized = str(column_name).strip().lower()
    for old, new in [
        ("°", ""),
        ("·", "_"),
        ("/", "_"),
        ("-", "_"),
        (" ", "_"),
        ("(", ""),
        (")", ""),
        ("[", ""),
        ("]", ""),
        ("{", ""),
        ("}", ""),
        (".", ""),
        ("%", "percent"),
    ]:
        normalized = normalized.replace(old, new)

    while "__" in normalized:
        normalized = normalized.replace("__", "_")

    return normalized.strip("_")


def build_alias_lookup() -> dict[str, str]:
    """Return normalized and exact aliases mapped to canonical column names."""
    alias_lookup: dict[str, str] = {}

    for column in [*FEATURE_COLUMNS, TARGET_COLUMN]:
        alias_lookup[column] = column
        alias_lookup[normalize_column_name(column)] = column

    for alias_map in [RAW_COLUMN_ALIASES, EXTRA_COLUMN_ALIASES]:
        for alias, canonical in alias_map.items():
            alias_lookup[alias] = canonical
            alias_lookup[normalize_column_name(alias)] = canonical

    return alias_lookup


def display_feature(feature: str) -> str:
    """Return a human-readable feature label with units when known."""
    label = FEATURE_DISPLAY_NAMES.get(feature, feature)
    unit = FEATURE_UNITS.get(feature)
    return f"{label} ({unit})" if unit else label
