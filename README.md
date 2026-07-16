# 📦 Smart Supply Chain Analytics & Demand Forecasting System

An end-to-end, production-ready Machine Learning pipeline designed to forecast inventory demands, optimize procurement cycles, and prevent stockouts or deadstock in enterprise supply chains.

## 🚀 Live Deployment
🔗 **View Live Interactive Dashboard:** [Paste Your Streamlit Cloud Link Here]

---

## 🏗️ System Architecture & MLOps Pipeline
Unlike traditional monolithic ML scripts, this system utilizes a **Decoupled MLOps Split-Pipeline Architecture** to separate heavy model training from real-time application inference. This ensures high efficiency and millisecond-level prediction runtimes.



1. **Data Generation Pipeline (`generate_data.py`)**: Simulates 2.5+ years of daily transaction logs, dynamic pricing, and marketing promotions across multiple product categories (Electronics, Apparel, Home Appliances).
2. **Model Training Pipeline (`train.py`)**: Extracts high-dimensional time-based features (Year, Month, Day, DayOfWeek), encodes categorical features using Label Encoding, trains an ensemble **Random Forest Regressor**, and serializes the trained artifacts into a binary (`.pkl`) format.
3. **Lightweight Inference Engine (`app.py`)**: A production-grade Streamlit dashboard that loads the static model into memory to process real-time input sliders and provide instantaneous demand forecasts.

---

## 📊 Core Features & Business Logic
* **Dynamic Parameter Control:** Real-time forecasting based on target date changes, promotion toggles, and price fluctuations.
* **Automated Stock Recommendations:** Built-in decision engine that advises inventory managers whether to order safety stock (+20%), hold procurement (to prevent deadstock), or maintain regular replenishment cycles.
* **Data Visualization:** Interactive line charts mapping the historical demand patterns against seasonal shifts.

---

## 🛠️ Tech Stack & Dependencies
* **Frontend Dashboard:** Streamlit
* **Machine Learning Engine:** Scikit-Learn
* **Data Engineering & Analytics:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn

---

## 💻 Local Installation & Setup

Follow these steps to set up and run the production pipeline on your local machine:

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)Pr05-yash/supply-chain-demand-forecasting.git
   cd supply-chain-demand-forecasting