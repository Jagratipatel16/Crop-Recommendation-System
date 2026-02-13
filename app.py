import streamlit as st
import pickle
import numpy as np

# --- Load Saved Files ---
with open('random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# --- App Title ---
st.title("🌿 Crop Recommendation System using Random Forest")

st.markdown("""
This app predicts the **most suitable crop** based on soil and climate conditions.
Please enter the required parameters below 👇
""")

# --- User Input Section ---
N = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=50)
P = st.number_input("Phosphorus (P)", min_value=0, max_value=200, value=50)
K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=50)
temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=25.0)
humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=70.0)
ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.5)
rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=100.0)

# --- Predict Button ---
if st.button("🌾 Predict Crop"):
    # Prepare input features
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    
    # Scale input
    scaled_features = scaler.transform(features)
    
    # Predict
    prediction = model.predict(scaled_features)
    predicted_crop = label_encoder.inverse_transform(prediction)[0]
    
    # Display result
    st.success(f"✅ The most suitable crop is: **{predicted_crop}**")

# --- Footer ---
st.markdown("---")
st.caption("Developed with using Streamlit and Random Forest")
