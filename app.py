"""
EcoType — Streamlit UI for Forest Cover Type prediction.
Loads trained artifacts from train_model.py and maps predictions to cover-type names.
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import streamlit as st

from utils import (
    COVER_TYPE_NAMES,
    NUMERIC_FEATURE_NAMES,
    WILDERNESS_OPTIONS,
    build_sklearn_feature_vector,
    cover_type_label,
)

ARTIFACT_PATH = os.path.join(os.path.dirname(__file__), "artifacts", "forest_cover_model.pkl")


@st.cache_resource
def load_bundle():
    if not os.path.isfile(ARTIFACT_PATH):
        return None
    return joblib.load(ARTIFACT_PATH)


def predict_cover_type(bundle, feature_row: np.ndarray) -> tuple[int, str]:
    prep = bundle["preprocessor"]
    selector = bundle["selector"]
    model = bundle["model"]
    le = bundle["label_encoder"]
    name = bundle["best_model_name"]

    x = prep.transform(feature_row)
    x = selector.transform(x)
    raw = model.predict(x)

    if name == "XGBoost":
        code = int(le.inverse_transform(np.asarray(raw).ravel().astype(int))[0])
    else:
        code = int(np.asarray(raw).ravel()[0])

    return code, cover_type_label(code)


def main():
    st.set_page_config(page_title="EcoType — Forest Cover", layout="wide")
    st.title("EcoType: Forest Cover Type Prediction")
    st.caption(
        "Predict dominant forest cover from cartographic variables (UCI Covertype / sklearn format)."
    )

    bundle = load_bundle()
    if bundle is None:
        st.error(
            f"Model bundle not found at `{ARTIFACT_PATH}`. "
            "Run `python train_model.py` from the project folder to train and save the model."
        )
        return

    st.sidebar.header("About")
    st.sidebar.markdown(
        """
**Domain:** Environmental data & geospatial modeling  

**Models compared:** Random Forest, Decision Tree, Logistic Regression, KNN, XGBoost  

**Best model (training run):**  
"""
        + str(bundle.get("best_model_name", "—"))
    )
    st.sidebar.metric("Tuned test accuracy (saved run)", f"{bundle.get('final_accuracy', 0):.4f}")
    if bundle.get("results_all_models"):
        st.sidebar.subheader("All-model accuracies")
        for k, v in bundle["results_all_models"].items():
            st.sidebar.write(f"- {k}: {v:.4f}")

    st.subheader("Enter feature values")

    col_a, col_b = st.columns(2)
    numeric_vals: dict[str, float] = {}

    defaults = {
        "Elevation": 3000.0,
        "Aspect": 180.0,
        "Slope": 14.0,
        "Horizontal_Distance_To_Hydrology": 250.0,
        "Vertical_Distance_To_Hydrology": 50.0,
        "Horizontal_Distance_To_Roadways": 2300.0,
        "Hillshade_9am": 210.0,
        "Hillshade_Noon": 220.0,
        "Hillshade_3pm": 140.0,
        "Horizontal_Distance_To_Fire_Points": 2000.0,
    }

    for i, name in enumerate(NUMERIC_FEATURE_NAMES):
        target = col_a if i < 5 else col_b
        with target:
            numeric_vals[name] = st.number_input(
                name.replace("_", " "),
                value=float(defaults.get(name, 0.0)),
                format="%.4f",
                key=f"num_{name}",
            )

    c1, c2 = st.columns(2)
    with c1:
        wilderness = st.selectbox(
            "Wilderness Area",
            options=list(WILDERNESS_OPTIONS.keys()),
            format_func=lambda k: f"{k} — {WILDERNESS_OPTIONS[k]}",
        )
    with c2:
        soil_type = st.selectbox("Soil type (1–40, USFS ELU code)", options=list(range(1, 41)))

    if st.button("Predict forest cover type", type="primary"):
        vec = build_sklearn_feature_vector(numeric_vals, int(wilderness), int(soil_type))
        code, label = predict_cover_type(bundle, vec)
        st.success(f"**Predicted Cover_Type:** `{code}` — **{label}**")
        st.info(
            "Class codes: 1 Spruce/Fir · 2 Lodgepole Pine · 3 Ponderosa Pine · "
            "4 Cottonwood/Willow · 5 Aspen · 6 Douglas-fir · 7 Krummholz"
        )


if __name__ == "__main__":
    main()
