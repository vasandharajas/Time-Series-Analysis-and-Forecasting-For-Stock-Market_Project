#### Import Libraries
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta
import joblib
from keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

try:
    from prophet import Prophet
except ImportError:
    Prophet = None

try:
    import statsmodels.api as sm
except ImportError:
    sm = None


#  1. Page Setup -----
st.set_page_config(page_title="📈 TSLA Stock Forecasting", layout="wide")
st.title("📈 TSLA Stock Price Forecasting Dashboard")

#  2. Upload Custom Data ------
st.sidebar.header(" Upload or Use Default Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV (Date, Close[, Volume])", type=["csv"])
if uploaded_file:
    data = pd.read_csv(uploaded_file, parse_dates=["Date"])
    st.sidebar.success(" Custom data loaded!")
else:
    data = pd.read_csv(r"your csv", parse_dates=["Date"])
    st.sidebar.info("ℹ Using default TSLA dataset.")

data.set_index("Date", inplace=True)

#  3. Model & Frequency Selection ------
st.sidebar.header(" Forecast Settings")
model_choice = st.sidebar.selectbox("Select Forecasting Model", ["ARIMA", "SARIMA", "Prophet", "LSTM"])
freq_choice = st.sidebar.radio("Forecast Frequency", ["Daily", "Weekly", "30 Days"])
horizon = {"Daily": 1, "Weekly": 7, "30 Days": 30}[freq_choice]

# 4. Forecast Button -------
if st.sidebar.button(f" Predict Next {horizon} Day(s)"):
    last_100 = data['Close'][-100:]

    try:
        # 5. Forecasting Logic -----
        if model_choice == "ARIMA":
            if sm is None:
                st.error(" Statsmodels not installed. Run: pip install statsmodels")
            else:
                model = joblib.load(r"your model")
                forecast = model.forecast(horizon)
                forecast_dates = pd.date_range(start=data.index[-1] + timedelta(days=1), periods=horizon)

        elif model_choice == "SARIMA":
            if sm is None:
                st.error(" Statsmodels not installed. Run: pip install statsmodels")
            else:
                model = joblib.load(r"your model")
                forecast = model.forecast(horizon)
                forecast_dates = pd.date_range(start=data.index[-1] + timedelta(days=1), periods=horizon)

        elif model_choice == "Prophet":
            if Prophet is None:
                st.error(" Prophet not installed. Run: pip install prophet")
            else:
                model = joblib.load(r"your model")
                future = pd.DataFrame({'ds': pd.date_range(start=data.index[-1] + timedelta(days=1), periods=horizon)})
                forecast_df = model.predict(future)
                forecast = forecast_df['yhat'].values
                forecast_dates = forecast_df['ds']

        elif model_choice == "LSTM":
            model = load_model(r"your model")
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(data[['Close']])
            input_seq = scaled[-60:]
            preds = []

            for _ in range(horizon):
                inp = input_seq.reshape((1, 60, 1))
                pred = model.predict(inp, verbose=0)
                preds.append(pred[0][0])
                input_seq = np.append(input_seq[1:], [[pred[0][0]]], axis=0)

            forecast = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
            forecast_dates = pd.date_range(start=data.index[-1] + timedelta(days=1), periods=horizon)

        #    6. Plot Forecast ----
        st.subheader(f"📊 {model_choice} Forecast for {horizon} Day(s)")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=last_100.index, y=last_100.values,
                                 mode='lines', name='Actual Price', line=dict(color='royalblue')))
        fig.add_trace(go.Scatter(x=forecast_dates, y=forecast,
                                 mode='lines+markers', name='Forecast',
                                 line=dict(color='limegreen', dash='dash')))
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Stock Price (USD)",
            template="plotly_white",
            hovermode='x unified',
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

        #     7. Evaluation Metrics -----
        actual_future = data['Close'][-horizon:] if len(data) >= horizon else None
        if actual_future is not None and len(actual_future) == horizon:
            mae = mean_absolute_error(actual_future, forecast[:horizon])
            rmse = np.sqrt(mean_squared_error(actual_future, forecast[:horizon]))
            st.success(f"✅ MAE: {mae:.2f} | RMSE: {rmse:.2f}")
        else:
            st.info("ℹ Not enough future data to compute MAE/RMSE.")

        #    8. Export Forecast to CSV ----
        forecast_df = pd.DataFrame({
            "Date": forecast_dates,
            "Forecasted_Close": forecast
        })
        csv = forecast_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label=" Download Forecast as CSV",
            data=csv,
            file_name=f"{model_choice}_forecast.csv",
            mime='text/csv'
        )

    except Exception as e:
        st.error(f" Error while running {model_choice}: {e}")

#     9. Volume Chart ----
st.markdown("### 📉 TSLA Trading Volume (Last 100 Days)")
if 'Volume' in data.columns:
    volume_data = data['Volume'][-100:]
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(x=volume_data.index, y=volume_data.values,
                                 mode='lines+markers', name='Volume', line=dict(color='orange')))
    fig_vol.update_layout(
        xaxis_title="Date",
        yaxis_title="Volume",
        template="plotly_white",
        height=400
    )
    st.plotly_chart(fig_vol, use_container_width=True)
else:
    st.warning(" 'Volume' column not found in the dataset.")
