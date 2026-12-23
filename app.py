from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Asteroid Risk & Diameter Prediction",
    page_icon="☄️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

PHA_MODEL_PATH = MODEL_DIR / "best_pha_model.pkl"
DIAMETER_MODEL_PATH = MODEL_DIR / "best_diameter_model.pkl"
PHA_FEATURES_PATH = MODEL_DIR / "pha_feature_columns.pkl"
DIAMETER_FEATURES_PATH = MODEL_DIR / "diameter_feature_columns.pkl"


@st.cache_resource
def load_artifacts():
    required_files = [
        PHA_MODEL_PATH,
        DIAMETER_MODEL_PATH,
        PHA_FEATURES_PATH,
        DIAMETER_FEATURES_PATH,
    ]

    missing_files = [
        str(path.relative_to(BASE_DIR))
        for path in required_files
        if not path.exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Missing required files:\n- " + "\n- ".join(missing_files)
        )

    return (
        joblib.load(PHA_MODEL_PATH),
        joblib.load(DIAMETER_MODEL_PATH),
        list(joblib.load(PHA_FEATURES_PATH)),
        list(joblib.load(DIAMETER_FEATURES_PATH)),
    )


def prediction_form(feature_columns, form_key):
    """Collect numeric values in the same order used during model training."""
    values = {}

    with st.form(form_key):
        st.caption(
            "Enter actual asteroid measurements. The initial 0.0 values are "
            "placeholders only and should be replaced with real values."
        )

        col1, col2 = st.columns(2)
        for index, feature in enumerate(feature_columns):
            target_col = col1 if index % 2 == 0 else col2
            with target_col:
                values[feature] = st.number_input(
                    str(feature),
                    value=0.0,
                    format="%.8f",
                    key=f"{form_key}_{feature}",
                )

        submitted = st.form_submit_button(
            "Predict",
            type="primary",
            use_container_width=True,
        )

    return submitted, values


def build_input(values, feature_columns):
    return pd.DataFrame(
        [{feature: values[feature] for feature in feature_columns}],
        columns=feature_columns,
    )


st.title("☄️ NASA Asteroid Analytics")
st.write(
    "Predict Potentially Hazardous Asteroid (PHA) classification and "
    "estimate asteroid diameter using your trained machine-learning models."
)
st.info(
    "Educational project only. These model estimates are not official NASA "
    "hazard assessments."
)

try:
    pha_model, diameter_model, pha_features, diameter_features = load_artifacts()
except Exception as error:
    st.error(f"Could not load model files: {error}")
    st.stop()

tab_pha, tab_diameter, tab_about = st.tabs(
    ["PHA Classification", "Diameter Prediction", "About"]
)

with tab_pha:
    st.subheader("Potentially Hazardous Asteroid Classification")
    st.write(f"Required input features: **{len(pha_features)}**")

    submitted, values = prediction_form(
        pha_features,
        "pha_prediction_form",
    )

    if submitted:
        try:
            model_input = build_input(values, pha_features)
            prediction = int(pha_model.predict(model_input)[0])

            st.subheader("Prediction result")
            if prediction == 1:
                st.error("Potentially Hazardous Asteroid (PHA)")
            else:
                st.success("Not classified as PHA")

            if hasattr(pha_model, "predict_proba"):
                probabilities = pha_model.predict_proba(model_input)[0]
                classes = list(pha_model.classes_)
                if 1 in classes:
                    probability = float(probabilities[classes.index(1)])
                    st.metric("Estimated PHA probability", f"{probability * 100:.2f}%")
                    st.progress(max(0.0, min(1.0, probability)))

        except Exception as error:
            st.error(f"PHA prediction failed: {error}")

with tab_diameter:
    st.subheader("Asteroid Diameter Prediction")
    st.write(f"Required input features: **{len(diameter_features)}**")

    submitted, values = prediction_form(
        diameter_features,
        "diameter_prediction_form",
    )

    if submitted:
        try:
            model_input = build_input(values, diameter_features)
            prediction = float(diameter_model.predict(model_input)[0])

            if np.isfinite(prediction):
                st.metric("Predicted diameter", f"{prediction:.6f}")
                st.caption(
                    "The value uses the same units as the diameter target "
                    "used during model training. Check the dataset metadata "
                    "to confirm those units."
                )
            else:
                st.warning("The model returned a non-finite prediction.")

        except Exception as error:
            st.error(f"Diameter prediction failed: {error}")

with tab_about:
    st.subheader("Project Overview")
    st.markdown(
        """
        **Machine-learning tasks**

        1. **PHA classification:** predicts class 1 (PHA) or class 0 (not PHA).
        2. **Diameter regression:** estimates an asteroid's diameter.

        **Saved model files**
        - `models/best_pha_model.pkl`
        - `models/best_diameter_model.pkl`

        **Saved feature lists**
        - `models/pha_feature_columns.pkl`
        - `models/diameter_feature_columns.pkl`

        The application loads the saved trained pipelines and uses the feature
        lists to preserve the input column order expected by each model.
        """
    )

st.divider()
st.caption("NASA Small-Body Database | Machine Learning Project")

