import streamlit as st
import pandas as pd
import numpy as np
import pickle

# =========================
# UNIQUE PREMIUM BACKGROUND
# =========================
st.markdown("""
<style>

/* Animated gradient background */
.stApp {
    background: linear-gradient(-45deg, #1e3c72, #2a5298, #0f2027, #203a43);
    background-size: 400% 400%;
    animation: gradientBG 10s ease infinite;
}

/* Animation */
@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* Glass UI */
.block-container {
    background-color: rgba(255, 255, 255, 0.92);
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0px 10px 30px rgba(0,0,0,0.3);
}

/* Title */
h1 {
    color: #0b1f3a;
    text-align: center;
}

/* Button */
div.stButton > button {
    background: linear-gradient(90deg, #1e3c72, #2a5298);
    color: white;
    border-radius: 10px;
    height: 3em;
    font-size: 18px;
}

/* Image styling */
img {
    border-radius: 15px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
import os

BASE_DIR = os.path.dirname(__file__)

model_path = os.path.join(BASE_DIR, 'model.pkl')
columns_path = os.path.join(BASE_DIR, 'columns.pkl')

model = pickle.load(open(model_path, 'rb'))
columns = pickle.load(open(columns_path, 'rb'))

# =========================
# HEADER IMAGE
# =========================
st.image("https://images.unsplash.com/photo-1517336714731-489689fd1ca8", use_container_width=True)

# =========================
# TITLE
# =========================
st.markdown("<h1>💻 Laptop Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Smart ML-based price estimation system</p>", unsafe_allow_html=True)

# =========================
# INPUTS
# =========================
company = st.selectbox("Brand", ["HP", "Dell", "Lenovo", "Asus", "Acer", "Apple"])
ram = st.selectbox("RAM (GB)", [4, 8, 16, 32])
weight = st.slider("Weight (kg)", 1.0, 3.0, 2.0)
touchscreen = st.selectbox("Touchscreen", ["No", "Yes"])
ips = st.selectbox("IPS Display", ["No", "Yes"])
screen_size = st.slider("Screen Size (Inches)", 11.0, 18.0, 15.6)
resolution = st.selectbox("Resolution", ["1920x1080", "1366x768", "2560x1600"])

cpu = st.selectbox("CPU Brand", ["Intel", "AMD"])
gpu = st.selectbox("GPU Brand", ["Intel", "AMD", "Nvidia"])

ssd = st.selectbox("SSD", [0, 1])
hdd = st.selectbox("HDD", [0, 1])

# =========================
# PREDICTION
# =========================
if st.button("🔍 Predict Price"):

    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])
    ppi = ((X_res**2 + Y_res**2)**0.5) / screen_size

    touchscreen_val = 1 if touchscreen == "Yes" else 0
    ips_val = 1 if ips == "Yes" else 0

    input_dict = {
        'Ram': ram,
        'Weight': weight,
        'Inches': screen_size,
        'ppi': ppi,
        'SSD': ssd,
        'HDD': hdd,
        'Touchscreen': touchscreen_val,
        'Ips': ips_val
    }

    input_df = pd.DataFrame([input_dict])

    # Match columns
    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0

    if 'Company_' + company in input_df.columns:
        input_df['Company_' + company] = 1

    if 'Cpu brand_' + cpu in input_df.columns:
        input_df['Cpu brand_' + cpu] = 1

    if 'Gpu brand_' + gpu in input_df.columns:
        input_df['Gpu brand_' + gpu] = 1

    input_df = input_df[columns]

    prediction = model.predict(input_df)[0]

    st.success(f"💰 Predicted Price: ₹{round(prediction * 90, 2)}")

# =========================
# FOOTER IMAGE
# =========================
st.image("https://images.unsplash.com/photo-1498050108023-c5249f4df085", use_container_width=True)