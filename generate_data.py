# generate_data.py
import pandas as pd
import numpy as np
import os

def create_dataset():
    np.random.seed(42)
    # Generates ~2.5 years of daily data for 3 products (approx 2600 rows)
    dates = pd.date_range(start="2024-01-01", end="2026-06-01", freq="D")
    products = ["Electronics_Gadgets", "Apparel_Clothing", "Home_Appliances"]
    
    data_list = []
    for prod in products:
        base_demand = np.random.randint(80, 250)
        price_base = 99.99 if "Electronics" in prod else (29.99 if "Apparel" in prod else 149.99)
        
        for date in dates:
            # Adding Weekend effects, Seasonality, and Promo spikes
            weekday_effect = 25 if date.weekday() >= 5 else 0
            seasonality = np.sin(date.dayofyear / 365.0 * 2 * np.pi) * 40
            promo = np.random.choice([0, 1], p=[0.85, 0.15])
            promo_effect = np.random.randint(30, 70) if promo == 1 else 0
            
            # Random market fluctuation
            noise = np.random.normal(0, 15)
            
            demand = max(5, int(base_demand + weekday_effect + seasonality + promo_effect + noise))
            price = round(price_base * (0.9 if promo else 1.0), 2)
            
            data_list.append({
                "Date": date.strftime('%Y-%m-%d'),
                "Product_ID": prod,
                "Historical_Demand": demand,
                "Price": price,
                "Is_Promotion": promo
            })
            
    df = pd.DataFrame(data_list)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/historical_sales.csv", index=False)
    print("✅ Success: 'data/historical_sales.csv' generated with 2,600+ rows!")

if __name__ == "__main__":
    create_dataset()