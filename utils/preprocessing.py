import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from datetime import date, timedelta

def fetch_data(ticker, start="2010-01-01", end=date.today()):
    df = yf.download(ticker, start=start, end=end)
    df.reset_index(inplace=True)

    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
    else:
        df.index = pd.to_datetime(df.index)

    return df

def prepare_data(ticker, seq_length=60):
    df = fetch_data(ticker)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df)

    X, y = [], []
    for i in range(seq_length, len(scaled_data)):
        X.append(scaled_data[i - seq_length:i])  # shape: (seq_length, features)
        y.append(scaled_data[i, 3])  # Close is index 3

    X = np.array(X)  # shape: (samples, seq_length, features)
    y = np.array(y)  # shape: (samples,)

    split = int(len(X) * 0.8)
    return df, X[:split], y[:split], X[split:], y[split:], scaler