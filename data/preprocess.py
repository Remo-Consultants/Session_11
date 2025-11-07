# data/preprocess.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib # <--- NEW IMPORT

def preprocess_stock_data(in_csv, out_csv, column='Close', scaler_path='scaler.pkl'): # <--- Added scaler_path
    # <--- NEW: Load scaler if it exists ---
    """
    Preprocess stock CSV:
    1. Coerce the specified column to numeric, handling errors.
    2. Calculate daily percentage change.
    3. Standardize these percentage changes (mean=0, std=1).
    """
    df = pd.read_csv(in_csv, low_memory=False)
    
    df[column] = pd.to_numeric(df[column], errors='coerce')
    df.dropna(subset=[column], inplace=True)

    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(by=['Ticker', 'Date'])

    df['pct_change'] = df.groupby('Ticker')[column].pct_change().fillna(0)

    # --- CHANGE: Use StandardScaler ---
    scaler = StandardScaler()
    df['standardized_pct_change'] = scaler.fit_transform(df[['pct_change']])

    # --- NEW: Save the scaler ---
    joblib.dump(scaler, scaler_path)
    print(f"StandardScaler saved to {scaler_path}")
    # Keep only the necessary columns
    out_df = df[['Ticker', 'Date', 'standardized_pct_change']].copy()
    
    out_df.to_csv(out_csv, index=False)
    print(f"Preprocessed data with standardized percentage change saved to {out_csv}")

if __name__ == "__main__":
    preprocess_stock_data(
        "data/stock_data.csv",
        "data/preprocessed_stock_data.csv",
        scaler_path="data/standard_scaler.pkl"
    )