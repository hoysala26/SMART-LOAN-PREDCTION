

import streamlit as st
import pandas as pd
import joblib


base_model = joblib.load("models/base_model.pkl")
fair_model = joblib.load("models/fair_model.pkl")

X_columns = joblib.load("X_columns.pkl")

st.set_page_config(page_title="Smart Loan Prediction", layout="wide")
st.title("🌾 Smart Loan Accessibility Prediction for Farmers")
st.markdown("Adjust the sliders to explore 'what-if' scenarios and see updated loan predictions.")

st.sidebar.header("Farmer Information")

age = st.sidebar.slider("Age", 18, 80, 35)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
land_size = st.sidebar.slider("Land Size (acres)", 0.5, 50.0, 5.0)
crop_type = st.sidebar.selectbox("Crop Type", ["Wheat", "Rice", "Maize", "Sugarcane"])
annual_income = st.sidebar.slider("Annual Income ($)", 1000, 50000, 10000)
credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
previous_loan = st.sidebar.selectbox("Previous Loan Taken", ["Yes", "No"])
current_debt = st.sidebar.slider("Current Debt ($)", 0, 20000, 2000)
region = st.sidebar.selectbox("Region", ["North", "South", "East", "West"])
subsidy_access = st.sidebar.selectbox("Subsidy Access", ["Yes", "No"])
dependents = st.sidebar.slider("Number of Dependents", 0, 10, 2)


input_dict = {
    "Age": [age],
    "Gender": [gender],
    "Land_Size": [land_size],
    "Crop_Type": [crop_type],
    "Annual_Income": [annual_income],
    "Credit_Score": [credit_score],
    "Previous_Loan": [previous_loan],
    "Current_Debt": [current_debt],
    "Region": [region],
    "Subsidy_Access": [subsidy_access],
    "Dependents": [dependents]
}

input_df = pd.DataFrame(input_dict)

categorical_cols = ["Gender", "Crop_Type", "Previous_Loan", "Region", "Subsidy_Access"]
input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)

input_encoded = input_encoded.reindex(columns=X_columns, fill_value=0)

prediction = fair_model.predict(input_encoded)[0]

def loan_recommendation(pred, credit_score):
    if pred == 1:
        return "Eligible – Low Risk" if credit_score >= 700 else "Eligible – Medium Risk"
    else:
        return "Not Eligible – High Risk"

recommendation = loan_recommendation(prediction, credit_score)

st.subheader("Prediction & Recommendation")
st.write(f"**Loan Prediction:** {'Approved ✅' if prediction==1 else 'Not Approved ❌'}")
st.write(f"**Recommendation:** {recommendation}")
