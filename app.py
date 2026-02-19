import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------- Page Config ----------------
st.set_page_config(page_title="Ad Sales Prediction", layout="centered")

st.title("📢 Ad Spend Sales Prediction (Gradient Boosting)")

# ---------------- Load Dataset ----------------
try:
    df = pd.read_csv("ad_spend.csv")
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    
    # Detect target column automatically
    target_col = df.columns[-1]

except:
    st.error("Dataset not found")
    df = None
    target_col = None

# ---------------- Load Model ----------------
try:
    model = joblib.load("gradient_boosting_model.pkl")
    st.success("Model loaded successfully")
except:
    st.error("Model file not found")

# ---------------- Input Section ----------------
st.subheader("Enter Advertising Budget")

col1, col2, col3 = st.columns(3)

with col1:
    tv = st.number_input("TV Spend", min_value=0.0, value=100.0)

with col2:
    radio = st.number_input("Radio Spend", min_value=0.0, value=25.0)

with col3:
    newspaper = st.number_input("Newspaper Spend", min_value=0.0, value=20.0)

# ---------------- Prediction ----------------
if st.button("Predict Sales"):
    try:
        input_data = np.array([[tv, radio, newspaper]])
        prediction = model.predict(input_data)[0]

        st.markdown(f"### 📈 Predicted Sales: **{prediction:.2f} units**")

        # Show comparison only if dataset loaded
        if df is not None:
            avg_sales = df[target_col].mean()

            if prediction > avg_sales:
                st.success("High expected sales 🚀")
            else:
                st.warning("Moderate / Low expected sales")

    except Exception as e:
        st.error(f"Prediction error: {e}")
