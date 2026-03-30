import streamlit as st
from src.predict import predict

st.title("💓 Heart Attack Prediction System")

age = st.slider("Age", 20, 80)
chol = st.slider("Cholesterol", 100, 400)
bp = st.slider("Resting BP", 80, 200)

# adjust based on dataset columns
input_data = [age, bp, chol] + [0]*10

if st.button("Predict"):
    pred, prob = predict(input_data)

    if pred == 1:
        st.error(f"⚠️ High Risk ({prob:.2f})")
    else:
        st.success(f"✅ Low Risk ({prob:.2f})")