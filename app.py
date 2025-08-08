import dash
from dash import html, dcc, Input, Output, State
import plotly.graph_objs as go
import yfinance as yf
import os
import numpy as np
import pandas as pd
from datetime import date, timedelta
from utils.preprocessing import prepare_data
from utils.model_utils import (
    train_lstm, predict_lstm,
    train_svr, predict_svr,
    train_bilstm, predict_bilstm,
    inverse_transform_close_only
)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

app = dash.Dash(__name__, external_stylesheets=['style.css'])
app.title = "Stock Price Forecasting"

app.layout = html.Div([
    html.H1("📈 Stock Price Forecasting", style={
    'textAlign': 'center',
    'fontSize': '3em',
    'fontWeight': '700',
    'background': 'linear-gradient(90deg, #007cf0, #00dfd8)',
    'WebkitBackgroundClip': 'text',
    'WebkitTextFillColor': 'transparent',
    'marginBottom': '30px',
    'textShadow': '1px 1px 3px rgba(0,0,0,0.1)',
    'letterSpacing': '1px',
    'animation': 'fadeSlideDown 1s ease-out',
    }),

    html.Div([
        dcc.Input(id='stock-input', type='text', placeholder='Enter Stock Symbol (e.g., AAPL)', style={'width': '30%'}),
        dcc.Dropdown(
            id='model-select',
            options=[
                {'label': 'LSTM', 'value': 'lstm'},
                {'label': 'BiLSTM', 'value': 'bilstm'},
                {'label': 'SVR', 'value': 'svr'}
            ],
            value='lstm',
            style={'width': '40%'}
        ),
        dcc.DatePickerRange(
            id='date-range-picker',
            min_date_allowed=date.today() + timedelta(days=1),
            max_date_allowed=date.today() + timedelta(days=90),
            start_date=date.today() + timedelta(days=1),
            end_date=date.today() + timedelta(days=30)
        ),
        html.Button("Predict", id='predict-button', n_clicks=0)
    ], style={'display': 'flex', 'gap': '10px', 'justifyContent': 'center'}),
    
    html.Div(id='metrics-output', style={'textAlign': 'center', 'marginTop': '20px', 'fontSize': '18px'}),
    dcc.Graph(id='price-graph'),
])


@app.callback(
    [Output('price-graph', 'figure'), Output('metrics-output', 'children')],
    Input('predict-button', 'n_clicks'),
    State('stock-input', 'value'),
    State('model-select', 'value'),
    State('date-range-picker', 'start_date'),
    State('date-range-picker', 'end_date')
)
def update_graph(n_clicks, ticker, model_type, start_date, end_date):
    if not ticker or not start_date or not end_date:
        return go.Figure(), "Enter valid stock symbol and date range."

    try:
        df, X_train, y_train, X_test, y_test, scaler = prepare_data(ticker)
        future_days = len(pd.date_range(start=start_date, end=end_date, freq='B'))

        if model_type == 'lstm':
            model = train_lstm(X_train, y_train)
            y_true = inverse_transform_close_only(scaler, y_test.reshape(-1, 1))
            y_pred = inverse_transform_close_only(scaler, model.predict(X_test))
            future_preds = predict_lstm(model, X_test[-1], scaler, future_days)

        elif model_type == 'bilstm':
            model = train_bilstm(X_train, y_train)
            y_true = inverse_transform_close_only(scaler, y_test.reshape(-1, 1))
            y_pred = inverse_transform_close_only(scaler, model.predict(X_test))
            future_preds = predict_bilstm(model, X_test[-1], scaler, future_days)

        else:  # SVR
            model = train_svr(X_train.reshape(X_train.shape[0], -1), y_train)
            y_true = inverse_transform_close_only(scaler, y_test.reshape(-1, 1))
            y_pred = inverse_transform_close_only(scaler, model.predict(X_test.reshape(X_test.shape[0], -1)).reshape(-1, 1))
            future_preds = predict_svr(model, X_test[-1], scaler, future_days)

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        metrics = f"📊 RMSE: {rmse:.2f} | MAE: {mae:.2f} | R²: {r2:.4f}"

        future_dates = pd.date_range(start=start_date, end=end_date, freq='B')

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index[-len(y_true):], y=y_true, mode='lines', name='Actual'))
        fig.add_trace(go.Scatter(x=df.index[-len(y_pred):], y=y_pred, mode='lines', name='Predicted'))
        fig.add_trace(go.Scatter(x=future_dates, y=future_preds, mode='lines', name='Forecast', line=dict(dash='dot')))
        fig.update_layout(title=f'{ticker.upper()} Forecast ({model_type.upper()})', xaxis_title='Date', yaxis_title='Price')

        return fig, metrics

    except Exception as e:
        return go.Figure(), f"❌ Error: {str(e)}"

if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    app.run(debug=True)
