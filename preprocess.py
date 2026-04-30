import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

YFINANCE_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "yfinance"
YFINANCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))

def load_data(ticker="AAPL"):
    data = yf.download(ticker, start="2015-01-01", end="2024-01-01")
    if data.empty:
        raise RuntimeError(
            f"No data downloaded for {ticker}. Check your internet connection or try again later."
        )
    return data[['Close']]

def preprocess_data(data):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    return scaled_data, scaler

def create_sequences(data, seq_length=60):
    X, y = [], []
    
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        y.append(data[i])
    
    return np.array(X), np.array(y)
