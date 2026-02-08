import streamlit as st
import pandas as pd
import joblib
import numpy as np
from tensorflow.keras.models import load_model

# --- PAGE CONFIG ---
st.set_page_config(page_title="Ford Price Predictor", page_icon="🚗", layout="centered")

# --- LOAD ASSETS ---
@st.cache_resource
def load_assets():
    model = load_model('ford_price_model.keras')
    scaler = joblib.load('scaler.pkl')
    # This is now a simple Python list
    cols = joblib.load('columns.pkl')
    return model, scaler, cols

try:
    model, scaler, model_columns = load_assets()
except Exception as e:
    st.error(f"Error loading model assets: {e}")
    st.stop()

st.title("🚗 Ford Price Predictor")
st.markdown("Estimate the market value of a Ford vehicle using Deep Learning.")

# --- INPUT AREA ---
st.header("Vehicle Specifications")
col1, col2 = st.columns(2)

with col1:
    # Adding spaces to names if your CSV had leading spaces (e.g., " Fiesta")
    model_name = st.selectbox("Model", [
        'Fiesta', 'Focus', 'Kuga', 'EcoSport', 'Puma', 'Mondeo', 
        'Ka+', 'B-MAX', 'C-MAX', 'Edge', 'Mustang', 'Ranger'
    ])
    year = st.number_input("Year", min_value=2000, max_value=2026, value=2018)
    mileage = st.number_input("Mileage", min_value=0, value=20000, step=1000)
    engineSize = st.number_input("Engine Size (L)", min_value=0.0, max_value=6.0, value=1.2, step=0.1)

with col2:
    transmission = st.selectbox("Transmission", ['Manual', 'Automatic', 'Semi-Auto'])
    fuel = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'Hybrid', 'Electric', 'Other'])
    tax = st.number_input("Annual Road Tax (£)", min_value=0, value=145)
    mpg = st.number_input("Fuel Economy (MPG)", min_value=0.0, value=55.0, step=1.0)

# --- PREDICTION ---
if st.button("Calculate Estimated Value", use_container_width=True):
    # 1. Initialize DataFrame with zeros
    # Using float32 for Neural Network compatibility
    input_df = pd.DataFrame(0.0, index=[0], columns=model_columns, dtype='float32')
    
    # 2. Map Numerical Inputs
    input_df['year'] = float(year)
    input_df['mileage'] = float(mileage)
    input_df['tax'] = float(tax)
    input_df['mpg'] = float(mpg)
    input_df['engineSize'] = float(engineSize)
    
    # 3. Map Categorical Inputs 
    # (Note: We use .strip() or add spaces if your specific data needs it)
    # The snippet showed " Fiesta", so we look for "model_ Fiesta"
    # Adjust the string formatting below if your column names differ
    target_model = f"model_ {model_name}" if f"model_ {model_name}" in model_columns else f"model_{model_name}"
    target_trans = f"transmission_{transmission}"
    target_fuel = f"fuelType_{fuel}"

    if target_model in input_df.columns:
        input_df[target_model] = 1.0
    if target_trans in input_df.columns:
        input_df[target_trans] = 1.0
    if target_fuel in input_df.columns:
        input_df[target_fuel] = 1.0

    # 4. Scale Numerical Columns
    scale_cols = ["year", "mileage", "tax", "mpg", "engineSize"]
    try:
        input_df[scale_cols] = scaler.transform(input_df[scale_cols])
        
        # 5. Predict
        prediction = model.predict(input_df, verbose=0)
        final_price = float(prediction[0][0])
        
        # --- DISPLAY ---
        st.divider()
        st.balloons()
        st.subheader("Estimated Market Value")
        st.success(f"## £{final_price:,.2f}")
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")