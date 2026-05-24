import numpy as np
import pandas as pd
import ccxt 
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

app = FastAPI(title="BTC Pro Analytics API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- KONFIGURASI ---
LOOKBACK_WINDOW = 60 

# Load Model & Scaler
try:
    model = load_model("bitcoin_price_prediction_model.keras")
    scaler = joblib.load("scaler.pkl")
    print("[SYSTEM] Model & Scaler loaded successfully.")
except Exception as e:
    print(f"[ERROR] Loading model/scaler: {e}")
    model = None
    scaler = None

exchange = ccxt.kraken({'enableRateLimit': True})

def calculate_metrics_on_whole_history(y_true, y_pred):
    """
    Menghitung metrik berdasarkan array y_true dan y_pred yang sudah disiapkan
    """
    try:
        # Pastikan panjang sama
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)

        return float(rmse), float(mae)
    except Exception as e:
        print(f"Metric Error: {e}")
        return 0, 0

@app.get("/api/market-data")
async def get_market_data(timeframe: str = "1h"):
    try:
        # 1. KONFIGURASI LIMIT DATA (Agar panjang ke belakang)
        future_steps = 30 # Default untuk timeframe kecil

        # Sesuaikan panjang prediksi berdasarkan timeframe
        if timeframe == "1m":   future_steps = 60  # 1 jam ke depan
        elif timeframe == "5m": future_steps = 48  # 4 jam ke depan
        elif timeframe == "15m":future_steps = 96  # 1 hari ke depan
        elif timeframe == "1h": future_steps = 168 # 1 minggu ke depan (7 * 24 jam)
        elif timeframe == "4h": future_steps = 180 # 1 bulan ke depan (30 * 6 candle)
        elif timeframe == "1d": future_steps = 90  # 3 bulan ke depan
        data_limit = 720 # Kraken max limit per request biasanya 720
        delta_seconds = 3600
        
        if timeframe == "1m": delta_seconds = 60
        elif timeframe == "5m": delta_seconds = 300
        elif timeframe == "15m": delta_seconds = 900
        elif timeframe == "1h": delta_seconds = 3600
        elif timeframe == "4h": delta_seconds = 14400
        elif timeframe == "1d": delta_seconds = 86400

        # 2. FETCH DATA REAL-TIME
        symbol = 'BTC/USD'
        # Kita paksa ambil data sebanyak mungkin (limit 720 adalah standar Kraken)
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=data_limit)
        
        if not ohlcv: raise Exception("No data from Kraken")
        
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        
        # Format History untuk Frontend
        history_data = []
        for _, row in df.iterrows():
            history_data.append({
                "time": int(row['timestamp'] / 1000),
                "open": float(row['open']),
                "high": float(row['high']),
                "low": float(row['low']),
                "close": float(row['close']),
            })

        forecast_data = [] 
        rmse, mae = 0, 0

        if model and scaler:
            # Persiapan Data
            close_prices = df['close'].values.reshape(-1, 1)
            scaled_close = scaler.transform(close_prices)
            
            # --- A. PREDIKSI FULL HISTORY (OVERLAY) ---
            # Kita akan memprediksi dari index ke-60 sampai candle terakhir.
            # Ini akan membuat garis biru panjang menutupi seluruh chart.
            
            batch_inputs = []
            batch_timestamps = [] # Waktu dimana prediksi seharusnya muncul
            y_true_for_metrics = [] # Data asli untuk hitung error
            
            # Loop dari data ke-60 sampai akhir
            start_idx = LOOKBACK_WINDOW
            
            for i in range(start_idx, len(scaled_close)):
                # Input: 60 candle sebelumnya
                # Target: Candle ke-i (current)
                input_seq = scaled_close[i-LOOKBACK_WINDOW:i]
                batch_inputs.append(input_seq)
                
                # Timestamp: Kita plot prediksi di waktu yang sama dengan candle aslinya
                batch_timestamps.append(history_data[i]['time'])
                y_true_for_metrics.append(history_data[i]['close'])
            
            # PROSES BATCH (Sangat Cepat)
            if len(batch_inputs) > 0:
                batch_inputs_np = np.array(batch_inputs)
                
                # Predict sekali jalan untuk ratusan data
                batch_preds_scaled = model.predict(batch_inputs_np, verbose=0)
                batch_preds = scaler.inverse_transform(batch_preds_scaled).flatten()
                
                # Masukkan ke forecast_data untuk Chart
                for i in range(len(batch_preds)):
                    forecast_data.append({
                        "time": batch_timestamps[i],
                        "value": float(batch_preds[i])
                    })
                
                # Hitung Metrics berdasarkan FULL HISTORY
                rmse, mae = calculate_metrics_on_whole_history(y_true_for_metrics, batch_preds)

            # --- B. PREDIKSI MASA DEPAN (FUTURE FORECAST) ---
            # Lanjut dari data terakhir
            last_window = scaled_close[-LOOKBACK_WINDOW:]
            curr_input = last_window.reshape(1, LOOKBACK_WINDOW, 1)
            last_time = history_data[-1]['time']
            
            for i in range(future_steps):
                next_pred_scaled = model.predict(curr_input, verbose=0)
                next_pred = scaler.inverse_transform(next_pred_scaled)[0][0]
                next_time = last_time + ((i + 1) * delta_seconds)
                
                forecast_data.append({
                    "time": next_time,
                    "value": float(next_pred)
                })
                
                # Update input window (Autoregressive)
                curr_input = np.append(curr_input[:, 1:, :], [[next_pred_scaled[0]]], axis=1)

        return {
            "history": history_data,
            "forecast": forecast_data,
            "metrics": {
                "price": float(history_data[-1]['close']),
                "rmse": round(rmse, 2),
                "mae": round(mae, 2),
                "algorithm": "LSTM Network"
            }
        }

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)