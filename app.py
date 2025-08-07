# app.py
import streamlit as st
import joblib
import numpy as np

# Load model and encoders
model = joblib.load('bike_model.pkl')
owner_encoder = joblib.load('owner_encoder.pkl')
city_encoder = joblib.load('city_encoder.pkl')
brand_encoder = joblib.load('brand_encoder.pkl')

# App title
st.title("🏍️ Bike Price Predictor")
st.markdown("Predict the price of a used bike based on its details.")

# Input sliders and dropdowns
kms = st.slider("KMs Driven", 0, 200000, 10000, step=1000)
age = st.slider("Bike Age (Years)", 0, 15, 3)
power = st.slider("Engine Power (CC)", 50, 1000, 150, step=10)

owner = st.selectbox("Owner Type", owner_encoder.classes_)
city = st.selectbox("City", city_encoder.classes_)
brand = st.selectbox("Brand", brand_encoder.classes_)

# Prediction logic
if st.button("Predict Price 💸"):
    owner_encoded = owner_encoder.transform([owner])[0]
    city_encoded = city_encoder.transform([city])[0]
    brand_encoded = brand_encoder.transform([brand])[0]

    input_data = np.array([[kms, age, power, owner_encoded, city_encoded, brand_encoded]])
    predicted_price = model.predict(input_data)[0]

    st.success(f"Estimated Bike Price: ₹{round(predicted_price, 2)}")
