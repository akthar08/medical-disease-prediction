import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from utils.preprocess import (
    clean_diabetes_data,
    clean_heart_data,
    clean_liver_data,
    prepare_uploaded_input,
)

st.set_page_config(page_title="Advanced Disease Prediction", layout="wide")


# -----------------------------
# Load models safely
# -----------------------------
@st.cache_resource
def load_model(path):
    return joblib.load(path)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATHS = {
    "Diabetes": os.path.join(BASE_DIR, "models", "diabetes_model.pkl"),
    "Heart Disease": os.path.join(BASE_DIR, "models", "heart_model.pkl"),
    "Liver Disease": os.path.join(BASE_DIR, "models", "liver_model.pkl"),
}

models = {}

for disease_name, model_path in MODEL_PATHS.items():
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        try:
            models[disease_name] = load_model(model_path)
        except Exception as e:
            st.warning(f"Could not load {disease_name} model: {e}")
    else:
        st.warning(f"{disease_name} model file is missing or empty.")


# -----------------------------
# Preprocessing
# -----------------------------
def preprocess_input_df(disease_name, df):
    if disease_name == "Diabetes":
        return clean_diabetes_data(df)

    elif disease_name == "Heart Disease":
        df = clean_heart_data(df)
        df = pd.get_dummies(df, drop_first=True)
        return df

    elif disease_name == "Liver Disease":
        return clean_liver_data(df)

    return df


# -----------------------------
# Result text
# -----------------------------
def get_result_text(disease_name, pred):
    pred = int(pred)

    if disease_name == "Diabetes":
        return "🔴 High chance of Diabetes" if pred == 1 else "🟢 Low chance of Diabetes"

    elif disease_name == "Heart Disease":
        return "🔴 High chance of Heart Disease" if pred == 1 else "🟢 Low chance of Heart Disease"

    elif disease_name == "Liver Disease":
        return "🔴 High chance of Liver Disease" if pred == 1 else "🟢 Low chance of Liver Disease"

    return str(pred)


# -----------------------------
# UI
# -----------------------------
st.title("🩺 Advanced Disease Prediction System")
st.markdown("### Multi-Disease Prediction using Machine Learning")
st.info("This project is for educational use only. It is not a medical diagnosis tool.")

if not models:
    st.error("No trained model found. Run training files first.")
    st.stop()

menu = st.sidebar.selectbox(
    "Choose Module",
    ["Single Prediction", "CSV Batch Prediction", "Model Info"]
)

available_diseases = list(models.keys())
selected_disease = st.sidebar.selectbox("Select Disease", available_diseases)

model_package = models[selected_disease]
model = model_package["model"]
feature_names = model_package["feature_names"]


# -----------------------------
# Single Prediction
# -----------------------------
if menu == "Single Prediction":
    st.subheader(f"{selected_disease} - Single Prediction")

    input_values = {}
    cols = st.columns(2)

    for i, feature in enumerate(feature_names):
        with cols[i % 2]:
            input_values[feature] = st.number_input(feature, value=0.0)

    if st.button("Predict"):
        input_df = pd.DataFrame([input_values])
        input_df = preprocess_input_df(selected_disease, input_df)
        input_df = prepare_uploaded_input(input_df, feature_names)

        prediction = model.predict(input_df)[0]
        result = get_result_text(selected_disease, prediction)

        if prediction == 1:
            st.error(result)
        else:
            st.success(result)

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(input_df)[0]
            st.write({
                "Class 0": round(float(prob[0]), 3),
                "Class 1": round(float(prob[1]), 3),
            })


# -----------------------------
# CSV Prediction
# -----------------------------
elif menu == "CSV Batch Prediction":
    st.subheader(f"{selected_disease} - CSV Prediction")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:
        df = pd.read_csv(file)
        st.dataframe(df.head())

        df = preprocess_input_df(selected_disease, df)
        df = prepare_uploaded_input(df, feature_names)

        preds = model.predict(df)
        df["Prediction"] = preds
        df["Result"] = df["Prediction"].apply(
            lambda x: get_result_text(selected_disease, x)
        )

        st.dataframe(df)

        st.download_button(
            "Download Results",
            df.to_csv(index=False),
            "results.csv"
        )

        # Graph
        fig, ax = plt.subplots()
        df["Prediction"].value_counts().plot(kind="bar", ax=ax)
        st.pyplot(fig)


# -----------------------------
# Model Info
# -----------------------------
else:
    st.subheader("Model Information")
    st.write("Features:", feature_names)
    st.write("Target:", model_package["target_name"])
    st.write("Model:", type(model).__name__)