"""
Shared helpers for EcoType: feature vector construction and cover-type labels.
Matches sklearn.datasets.fetch_covtype column order.
"""

from __future__ import annotations

import numpy as np

# First 10 columns: quantitative (same order as sklearn / UCI)
NUMERIC_FEATURE_NAMES = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]

WILDERNESS_OPTIONS = {
    1: "Rawah Wilderness Area",
    2: "Neota Wilderness Area",
    3: "Comanche Peak Wilderness Area",
    4: "Cache la Poudre Wilderness Area",
}

# UCI class codes 1–7
COVER_TYPE_NAMES = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz",
}


def build_sklearn_feature_vector(
    numeric: dict[str, float],
    wilderness_area: int,
    soil_type: int,
) -> np.ndarray:
    """
    Build the 54-column feature row expected by models trained on fetch_covtype:
    10 numeric + 4 wilderness one-hot + 40 soil one-hot.
    """
    if wilderness_area not in (1, 2, 3, 4):
        raise ValueError("Wilderness_Area must be 1, 2, 3, or 4.")
    if soil_type < 1 or soil_type > 40:
        raise ValueError("Soil_Type must be between 1 and 40.")

    vec = np.zeros(54, dtype=np.float64)
    for i, name in enumerate(NUMERIC_FEATURE_NAMES):
        vec[i] = float(numeric[name])

    vec[9 + wilderness_area] = 1.0  # indices 10–13: Wilderness_Area1–4
    vec[13 + soil_type] = 1.0  # indices 14–53: Soil_Type1–40 (soil_type 1 -> index 14)

    return vec.reshape(1, -1)


def cover_type_label(code: int) -> str:
    """Inverse mapping: numeric Cover_Type -> human-readable name."""
    name = COVER_TYPE_NAMES.get(int(code))
    if name is None:
        return f"Unknown (code={code})"
    return name
