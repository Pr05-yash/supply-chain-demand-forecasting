# train.py
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

def train_pipeline():
    print("🔄 Loading dataset...")
    df = pd.read_csv("data/historical_sales.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    
    print("⚙️ Feature Engineering...")
    # Extracting date features
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    
    # Encoding categorical Product_ID to numbers (e.g., Electronics -> 0, Apparel -> 1)
    le = LabelEncoder()
    df['Product_ID_Encoded'] = le.fit_transform(df['Product_ID'])
    
    # Target and features
    features = ['Product_ID_Encoded', 'Price', 'Is_Promotion', 'Year', 'Month', 'Day', 'DayOfWeek']
    X = df[features]
    y = df['Historical_Demand']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("🏋️ Training Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Validation
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f"\n📊 --- Model Evaluation ---")
    print(f"Mean Absolute Error (MAE): {mae:.2f} units")
    print(f"Model Confidence (R² Score): {r2*100:.2f}%")
    
    # Saving assets
    os.makedirs("models", exist_ok=True)
    
    # We save both the trained model and the label encoder to decode product names later
    artifacts = {
        "model": model,
        "label_encoder": le,
        "features": features
    }
    
    with open("models/demand_rf_model.pkl", "wb") as f:
        pickle.dump(artifacts, f)
        
    print("\n💾 Model artifacts saved successfully inside 'models/' folder!")

if __name__ == "__main__":
    train_pipeline()