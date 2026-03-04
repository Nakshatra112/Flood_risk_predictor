import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load trained model
model = pickle.load(open("flood_model.pkl", "rb"))

st.title("AI-Based Urban Flood Risk Predictor")
st.markdown("---")
st.subheader("How It Works")
st.write("""
This system uses a Machine Learning model trained on environmental data.
It predicts flood risk based on rainfall, humidity, temperature, and water level.
""")
st.markdown("---")
st.markdown("""
### Problem:
Urban floods occur suddenly due to extreme rainfall and rising water levels.

### Solution:
This AI model predicts flood risk based on environmental factors.
""")

st.write("Adjust environmental parameters below:")

rainfall = st.slider("Rainfall (mm)", 0, 300, 50)
temperature = st.slider("Temperature (°C)", 20, 45, 30)
humidity = st.slider("Humidity (%)", 40, 100, 70)
water_level = st.slider("Water Level (m)", 0.0, 10.0, 2.0)

if st.button("Predict Flood Risk"):

    input_data = np.array([[rainfall, temperature, humidity, water_level]])
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    
    if prediction[0] == 1:

        st.error(f"⚠ HIGH FLOOD RISK! Probability: {probability:.2f}")
        st.warning("Immediate preventive measures recommended.")
    else:

        st.success(f"✅ LOW FLOOD RISK. Probability: {probability:.2f}")
        st.info("Conditions are currently stable.")

    st.subheader("Feature Importance")

    importance = model.feature_importances_
    features = ["Rainfall", "Temperature", "Humidity", "Water_Level"]

    fig, ax = plt.subplots()
    ax.barh(features, importance)
    st.pyplot(fig)