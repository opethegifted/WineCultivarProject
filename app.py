import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('wine_cultivar_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("Wine Cultivar Origin Prediction System")

st.write("Enter the wine's chemical properties:")

# User inputs for the 6 features you selected
alcohol = st.number_input("Alcohol", 0.0, 20.0, 12.0)
malic_acid = st.number_input("Malic Acid", 0.0, 10.0, 2.0)
ash = st.number_input("Ash", 0.0, 5.0, 2.0)
alcalinity_of_ash = st.number_input("Alcalinity of Ash", 0.0, 30.0, 15.0)
flavanoids = st.number_input("Flavanoids", 0.0, 10.0, 3.0)
color_intensity = st.number_input("Color Intensity", 0.0, 15.0, 5.0)

# Predict button
if st.button("Predict Cultivar"):
    input_features = np.array([[alcohol, malic_acid, ash, alcalinity_of_ash, flavanoids, color_intensity]])
    input_scaled = scaler.transform(input_features)
    prediction = model.predict(input_scaled)
    st.success(f"Predicted Cultivar: {prediction[0]}")
