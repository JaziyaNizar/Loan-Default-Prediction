import streamlit as st
import pickle
import pandas as pd
import numpy as np
import time
from PIL import Image

# ---------------- LOAD FILES ----------------
model = pickle.load(open('model_loan_default.sav', 'rb'))
scaler = pickle.load(open('scaler_loan_default.sav', 'rb'))
encoder = pickle.load(open('encoded_loan_default.sav', 'rb'))

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="centered"
)

# ---------------- SESSION STATE ----------------
if "page" not in st.session_state:
    st.session_state.page = "home"


# ================= HOME PAGE =================
if st.session_state.page == "home":

    # TITLE
    st.markdown("<h1 style='text-align:center;'>🏦 Loan Default Prediction System</h1>", unsafe_allow_html=True)
    st.write("")

    # -------- SECTION 1 --------
    img1 = Image.open("loan_img2.avif")

    col1, col2 = st.columns([2, 2])

    with col1:
        st.image(img1, width=500)

    with col2:
        st.markdown("### 📊 About the App")
        st.write("""
        This application predicts whether a customer is likely to default on a loan using Machine Learning techniques.

        It helps financial institutions assess risk and make better lending decisions.
        """)

    st.write("---")

    # -------- SECTION 2 --------
    img2 = Image.open("loan_img1.avif")

    col3, col4 = st.columns([2, 2])

    with col3:
        st.markdown("### 🤖 Model & Objective")
        st.write("""
        We used **XGBoost Classifier** as the final model due to its high accuracy and balanced performance.

        **Objective:**
        - Identify high-risk customers
        - Reduce loan default risk
        - Improve decision-making for banks
        """)

    with col4:
        st.image(img2,width=500)

    st.write("---")
    st.write("")

    # -------- BUTTON (NOT CENTERED) --------
    if st.button("🚀 Proceed to Prediction"):
        st.session_state.page = "predict"


# ================= PREDICTION PAGE =================
elif st.session_state.page == "predict":

    st.title("📋 Enter Customer Details")
    st.write("")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input('Age',18,75)
        income = st.slider('Income',1000,500000)
        loan_amount = st.slider('Loan Amount',10000,max_value=1000000)
        credit_score = st.slider('Credit Score',300,850)
        months_employed = st.slider('Months Employed',0,500)
        num_credit_lines = st.slider('Number of Credit Lines',1,15)

    with col2:
        interest_rate = st.slider('Interest Rate',10.0,50.0,0.1)
        dti = st.slider('DTI Ratio',0.0,25.0,0.1)
        education = st.selectbox('Education', encoder[0].classes_,index=None)
        employment = st.selectbox('Employment Type', encoder[1].classes_,index=None)
        has_mortgage = st.selectbox('Has Mortgage', encoder[3].classes_,index=None)
        has_dependents = st.selectbox('Has Dependents', encoder[4].classes_,index=None)
        has_cosigner = st.selectbox('Has Co-signer', encoder[6].classes_,index=None)

    predict = st.button('🔍 Check Prediction')

    if predict:

        # Encoding
        education_encod = encoder[0].transform([education])[0]
        employment_encod = encoder[1].transform([employment])[0]
        has_mortgage_encod = encoder[3].transform([has_mortgage])[0]
        has_dependents_encod = encoder[4].transform([has_dependents])[0]
        has_cosigner_encod = encoder[6].transform([has_cosigner])[0]

        # Feature dataframe
        features = pd.DataFrame([[
            age, income, loan_amount, credit_score,
            months_employed, num_credit_lines,
            interest_rate, dti,
            education_encod, employment_encod,
            has_mortgage_encod, has_dependents_encod,
            has_cosigner_encod
        ]],
        columns=[
            "Age","Income","LoanAmount","CreditScore",
            "MonthsEmployed","NumCreditLines",
            "InterestRate","DTIRatio",
            "Education","EmploymentType",
            "HasMortgage","HasDependents",
            "HasCoSigner"
        ])

        # Scaling
        features_scaled = scaler.transform(features)
        features = pd.DataFrame(features_scaled, columns=features.columns) #Converts scaled data back into DataFrame

        # Loading effect
        with st.spinner("Processing your application..."):
            time.sleep(2)

        # Prediction
        result = model.predict(features)

        if result[0] == 1:
            st.markdown(
                "<h3 style='color:red;'><b>⚠️ Risk Alert: This applicant may not be able to repay the loan</b></h3>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                "<h3 style='color:green;'><b>✅ Low Risk: Customer is likely to repay the loan</b></h3>",
                unsafe_allow_html=True
            )
    # Back button
    if st.button("⬅️ Back to Home"):
        st.session_state.page = "home"