import numpy as np
import os
from sklearn.svm import SVR
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout

# ---- LSTM ----
def train_lstm(X, y):
    model = Sequential()
    model.add(LSTM(50, return_sequences=False, input_shape=(X.shape[1], X.shape[2])))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=10, batch_size=32, verbose=0)
    return model

# ---- BiLSTM ----
def train_bilstm(X, y):
    model = Sequential()
    model.add(Bidirectional(LSTM(50, return_sequences=False), input_shape=(X.shape[1], X.shape[2])))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=10, batch_size=32, verbose=0)
    return model

# ---- SVR ----
def train_svr(X, y):
    model = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.01)
    model.fit(X, y)
    return model

# ---- Helper: Inverse only close ----
def inverse_transform_close_only(scaler, values):
    dummy = np.zeros((len(values), scaler.n_features_in_))
    dummy[:, 3] = values.flatten()
    return scaler.inverse_transform(dummy)[:, 3]

# ---- Predict LSTM ----
def predict_lstm(model, last_sequence, scaler, future_days=30):
    predictions = []
    current_seq = last_sequence.reshape(1, -1, last_sequence.shape[-1])

    for _ in range(future_days):
        pred = model.predict(current_seq, verbose=0)[0][0]
        predictions.append(pred)
        current_seq = np.append(current_seq[:, 1:, :], [[[pred]*current_seq.shape[2]]], axis=1)

    return inverse_transform_close_only(scaler, np.array(predictions).reshape(-1, 1))

# ---- Predict BiLSTM ----
def predict_bilstm(model, last_sequence, scaler, future_days=30):
    predictions = []
    current_seq = last_sequence.reshape(1, -1, last_sequence.shape[-1])

    for _ in range(future_days):
        pred = model.predict(current_seq, verbose=0)[0][0]
        predictions.append(pred)
        current_seq = np.append(current_seq[:, 1:, :], [[[pred]*current_seq.shape[2]]], axis=1)

    return inverse_transform_close_only(scaler, np.array(predictions).reshape(-1, 1))

# ---- Predict SVR ----
def predict_svr(model, last_sequence, scaler, future_days=30):
    predictions = []
    current_seq = last_sequence.reshape(1, -1)

    for _ in range(future_days):
        pred = model.predict(current_seq)[0]
        predictions.append(pred)
        current_seq = np.append(current_seq[:, 1:], [[pred]], axis=1)

    return inverse_transform_close_only(scaler, np.array(predictions).reshape(-1, 1))