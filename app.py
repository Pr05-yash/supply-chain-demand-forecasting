# app.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import os

st.set_page_config(page_title="Supply Chain Demand Forecaster", page_icon="📦", layout="wide")

# 1. LOAD MODEL & DATA
@st.cache_resource
def load_ml_assets():
    model_path = "models/demand_rf_model.pkl"
    if not os.path.exists(model_path):
        st.error("❌ Model pickle file not found! Run 'python train.py' first to train the model.")
        st.stop()
    with open(model_path, "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_historical_data():
    return pd.read_csv("data/historical_sales.csv")

# Load assets
assets = load_ml_assets()
model = assets["model"]
le = assets["label_encoder"]
df = load_historical_data()
df['Date'] = pd.to_datetime(df['Date'])

# UI Header
st.title("📦 Smart Supply Chain Demand Forecasting System")
st.markdown("### `Production Environment` | Architecture: Random Forest Regressor")
st.write("---")

# Sidebar Controls
st.sidebar.header("🕹️ Parameters Panel")
product_list = list(le.classes_)
selected_product = st.sidebar.selectbox("Select Product", product_list)

st.sidebar.subheader("🔮 Forecast Configuration")
input_date = st.sidebar.date_input("Target Date for Prediction", datetime.date(2026, 7, 10))
input_price = st.sidebar.slider("Expected Unit Price ($)", min_value=10.0, max_value=250.0, value=75.0, step=1.0)
is_promo = st.sidebar.checkbox("Is Promo Running?")

# Run Inference
target_dt = pd.to_datetime(input_date)
product_encoded = le.transform([selected_product])[0]

# Prepare feature input matrix
input_data = pd.DataFrame([{
    'Product_ID_Encoded': product_encoded,
    'Price': input_price,
    'Is_Promotion': 1 if is_promo else 0,
    'Year': target_dt.year,
    'Month': target_dt.month,
    'Day': target_dt.day,
    'DayOfWeek': target_dt.weekday()
}])

prediction = int(model.predict(input_data)[0])

# Display Dashboard Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("🎯 Real-Time AI Prediction")
    st.success(f"### Predicted Demand: **{prediction} Units**")
    
    # Business Decision Engine
    st.markdown("##### 🏪 Inventory Strategy Recommendation:")
    if prediction > 180:
        st.error("🚨 **Heavy Demand expected:** Order +20% safety stock to avoid stockouts.")
    elif prediction < 70:
        st.warning("⚠️ **Low Turnover Period:** Hold replenishment; risk of deadstock.")
    else:
        st.info("✅ **Optimum Stock Level:** Maintain regular weekly fulfillment cycle.")

with col2:
    st.subheader("🛠️ Model & Metadata Information")
    st.write(f"**Target Model Loaded:** Random Forest Regressor (Ensemble of 150 Decision Trees)")
    st.write(f"**Feature Set Used:** `Product_ID`, `Price`, `Is_Promo`, `Year`, `Month`, `Day`, `DayOfWeek`")
    st.write(f"**Last Updated:** Model is pre-trained and statically served from memory.")

st.write("---")
st.subheader("📊 Historical Market Performance")

# Show history for selected product
fig, ax = plt.subplots(figsize=(12, 4))
prod_history = df[df['Product_ID'] == selected_product].sort_values('Date').tail(120)
sns.lineplot(data=prod_history, x='Date', y='Historical_Demand', color='#1f77b4', ax=ax, label="Historical Sales")
ax.set_title(f"Demand Trend for {selected_product} (Last 4 Months)")
plt.xticks(rotation=30)
st.pyplot(fig)