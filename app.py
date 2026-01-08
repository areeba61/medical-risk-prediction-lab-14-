import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# Load trained pipeline
# -------------------------------
pipeline = joblib.load("risk_pipeline.pkl")

st.set_page_config(page_title="Health Risk Prediction", layout="centered")

st.title("🩺 Health Risk Level Prediction")
st.write("Enter patient details to predict risk level")

# -------------------------------
# UI INPUTS
# -------------------------------

age = st.number_input("Age", min_value=1, max_value=120, value=30)
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=22.5)
heart_rate = st.number_input("Heart Rate", min_value=40, max_value=200, value=75)

gender = st.selectbox("Gender", ["Male", "Female"])
smoking = st.selectbox("Smoking", ["Yes", "No"])
diabetes = st.selectbox("Diabetes", ["Yes", "No"])

st.subheader("📝 Clinical Text Information")

symptoms = st.text_area("Symptoms", "fever cough headache")
lab_reports = st.text_area("Lab Reports", "blood test normal")
doctor_notes = st.text_area("Doctor Notes", "patient stable")

medications = st.text_area("Medications", "none")
lifestyle = st.text_area("Lifestyle", "moderate exercise")
medical_history = st.text_area("Medical History", "no major illness")
diagnosis = st.text_area("Diagnosis", "under observation")

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔍 Predict Risk Level"):

    input_df = pd.DataFrame([{
        "Age": age,
        "BMI": bmi,
        "Heart_Rate": heart_rate,
        "Gender": gender,
        "Smoking": smoking,
        "Diabetes": diabetes,
        "Symptoms": symptoms,
        "Lab_Reports": lab_reports,
        "Doctor_Notes": doctor_notes,
        "Medications": medications,
        "Lifestyle": lifestyle,
        "Medical_History": medical_history,
        "Diagnosis": diagnosis
    }])

    prediction = pipeline.predict(input_df)[0]

    st.success(f"✅ Predicted Risk Level: **{prediction}**")

    if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        st.write("### 🔢 Prediction Confidence")
        for i, p in enumerate(probs):
            st.write(f"Class {i}: {p:.2f}")
    # SHAP explanation (if model is tree-based)
    try:
        preprocessor = pipeline.named_steps.get("preprocessor")
        classifier = pipeline.named_steps.get("classifier")
        if preprocessor is not None and classifier is not None and hasattr(classifier, "predict_proba"):
            X_prep = preprocessor.transform(input_df)
            # Tree explainer for tree-based models
            if hasattr(classifier, "feature_importances_"):
                explainer = shap.TreeExplainer(classifier)
                shap_values = explainer.shap_values(X_prep)
                st.write("### 🔍 SHAP explanation (top features)")
                # For multiclass, shap_values is list
                if isinstance(shap_values, list):
                    vals = np.abs(shap_values).mean(0).mean(0)
                else:
                    vals = np.abs(shap_values).mean(0)
                feature_names = preprocessor.get_feature_names_out()
                idx = np.argsort(vals)[-10:][::-1]
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.barh(np.arange(len(idx))[::-1], vals[idx])
                ax.set_yticks(np.arange(len(idx)))
                ax.set_yticklabels(feature_names[idx])
                ax.set_title("Mean(|SHAP value|) — top features")
                st.pyplot(fig)
    except Exception:
        pass




