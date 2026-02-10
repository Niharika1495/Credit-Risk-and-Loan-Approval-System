import streamlit as st
import pandas as pd
import joblib

# Load Model
rf = joblib.load("loan_model.pkl")

# Load Training Columns
model_columns = joblib.load("model_columns.pkl")

st.title("🏦 Loan Approval Prediction System")

st.subheader("Customer Details")

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", [0, 1, 2, 3])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

st.subheader("Financial Details")

app_income = st.number_input("Applicant Monthly Income", min_value=0)
coapp_income = st.number_input("Coapplicant Monthly Income", min_value=0)

loan_amount = st.number_input("Loan Amount", min_value=0)
loan_term = st.selectbox("Loan Term (Months)", [360, 240, 180, 120, 60])

existing_emis = st.number_input("Existing EMI Payments", min_value=0)

st.subheader("Credit Behaviour")

credit_history = st.selectbox("Credit History", ["Good", "Bad"])

st.subheader("Property Area")

property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# Feature Engineering
total_income = app_income + coapp_income
dti = loan_amount / total_income if total_income > 0 else 0
emi_income_ratio = existing_emis / total_income if total_income > 0 else 0

# Encoding
gender = 1 if gender == "Male" else 0
married = 1 if married == "Yes" else 0
education = 1 if education == "Graduate" else 0
self_employed = 1 if self_employed == "Yes" else 0
credit_history = 1 if credit_history == "Good" else 0

prop_semi = 1 if property_area == "Semiurban" else 0
prop_urban = 1 if property_area == "Urban" else 0
prop_new = 0

# Prediction
if st.button("Predict Loan Approval"):

    input_data = pd.DataFrame([[ 
        gender,
        married,
        dependents,
        education,
        self_employed,
        app_income,
        coapp_income,
        loan_amount,
        loan_term,
        credit_history,
        30,
        existing_emis,
        prop_semi,
        prop_urban,
        prop_new,
        total_income,
        dti,
        emi_income_ratio
    ]], columns=[
        'Gender','Married','Dependents','Education','Self_Employed',
        'ApplicantIncome','CoapplicantIncome','LoanAmount',
        'Loan_Amount_Term','Credit_History','Age','Existing EMIs',
        'Property_Area_Semiurban','Property_Area_Urban','Property_Area_New',
        'Total_Income','DTI','EMI_Income_Ratio'
    ])

    # ⭐ COLUMN ALIGNMENT FIX
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    prediction = rf.predict(input_data)[0]

    if prediction == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")
