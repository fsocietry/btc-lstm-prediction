import numpy as np
import ccxt
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import warnings
import logging
import traceback
import json
import zipfile
import tempfile
import shutil
import os

warnings.filterwarnings("ignore")

class _SuppressMetricsLog(logging.Filter):
    def filter(self, record):
        return "/metrics" not in record.getMessage()

logging.getLogger("uvicorn.access").addFilter(_SuppressMetricsLog())

app = FastAPI(title="BTC Pro Analytics API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LOOKBACK_WINDOW = 30
DATA_LIMIT = 720

TIMEFRAME_DELTA = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}

def _load_model_compat(path):
    """Load a .keras model saved by a newer Keras than the one installed here.

    Colab currently ships Keras 3.13.x, which writes a `quantization_config`
    key into every layer config. Keras 3.10 (the latest version on PyPI as of
    this deploy) doesn't recognize that key and refuses to deserialize. The
    key isn't needed to reconstruct the architecture/weights, so strip it and
    repack before loading.
    """
    try:
        return load_model(path)
    except Exception:
        tmpdir = tempfile.mkdtemp()
        try:
            with zipfile.ZipFile(path) as z:
                z.extractall(tmpdir)

            config_path = os.path.join(tmpdir, "config.json")
            with open(config_path) as f:
                cfg = json.load(f)

            def strip_unknown(obj):
                if isinstance(obj, dict):
                    obj.pop("quantization_config", None)
                    for v in obj.values():
                        strip_unknown(v)
                elif isinstance(obj, list):
                    for v in obj:
                        strip_unknown(v)

            strip_unknown(cfg)
            with open(config_path, "w") as f:
                json.dump(cfg, f)

            patched_path = os.path.join(tmpdir, "_patched.keras")
            with zipfile.ZipFile(patched_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for root, _, files in os.walk(tmpdir):
                    for file in files:
                        full = os.path.join(root, file)
                        if full == patched_path:
                            continue
                        zf.write(full, os.path.relpath(full, tmpdir))

            return load_model(patched_path)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

try:
    model = _load_model_compat("model_lstm_bitcoin.keras")
    scaler = joblib.load("scaler.pkl")
    expected_shape = model.input_shape
    print(f"[SYSTEM] Model & Scaler loaded successfully. input_shape={expected_shape}")
    if expected_shape[1] != LOOKBACK_WINDOW:
        print(
            f"[WARNING] Model expects {expected_shape[1]} timesteps but "
            f"LOOKBACK_WINDOW={LOOKBACK_WINDOW}. Update LOOKBACK_WINDOW to match."
        )
except Exception:
    print("[ERROR] Loading model/scaler failed:")
    traceback.print_exc()
    model = None
    scaler = None

exchange = ccxt.kraken({'enableRateLimit': True})

def _predict(x):
    return model(x, training=False).numpy()

@app.get("/api/market-data")
async def get_market_data(timeframe: str = "1h"):
    try:
        delta_seconds = TIMEFRAME_DELTA.get(timeframe, 3600)

        ohlcv = exchange.fetch_ohlcv('BTC/USD', timeframe, limit=DATA_LIMIT)
        if not ohlcv:
            raise Exception("No data from Kraken")

        ohlcv = np.array(ohlcv, dtype=float)
        times = (ohlcv[:, 0] / 1000).astype(np.int64)
        closes = ohlcv[:, 4]

        history_data = [
            {"time": int(t), "open": float(o), "high": float(h), "low": float(l), "close": float(c)}
            for t, o, h, l, c in zip(times, ohlcv[:, 1], ohlcv[:, 2], ohlcv[:, 3], closes)
        ]

        prediction_data = []
        rmse, mae = 0, 0
        naive_rmse, naive_mae = 0, 0

        if model is None or scaler is None:
            raise HTTPException(
                status_code=503,
                detail="Model/scaler not loaded — check backend startup logs for the load error.",
            )

        scaled = scaler.transform(closes.reshape(-1, 1)).ravel()
        print(f"[DEBUG] candles fetched={len(closes)} LOOKBACK_WINDOW={LOOKBACK_WINDOW}")

        # Backtest hanya pada candle yang sudah tutup (buang candle terakhir yang
        # masih berjalan) supaya metrik stabil, tidak berubah tiap polling.
        if len(scaled) > LOOKBACK_WINDOW + 1:
            windows = np.lib.stride_tricks.sliding_window_view(scaled[:-2], LOOKBACK_WINDOW)
            print(f"[DEBUG] backtest windows shape={windows.shape} -> model input {windows.reshape(-1, LOOKBACK_WINDOW, 1).shape}")
            y_pred = scaler.inverse_transform(_predict(windows.reshape(-1, LOOKBACK_WINDOW, 1))).ravel()
            y_true = closes[LOOKBACK_WINDOW:-1]
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            mae = float(mean_absolute_error(y_true, y_pred))

            # Baseline naif: prediksi(t+1) = harga(t). Pembanding kelayakan model:
            # kalau error model tidak lebih kecil dari ini, model hanya meniru lag.
            y_naive = closes[LOOKBACK_WINDOW - 1:-2]
            naive_rmse = float(np.sqrt(mean_squared_error(y_true, y_naive)))
            naive_mae = float(mean_absolute_error(y_true, y_naive))

            # Garis prediksi model di sepanjang history (one-step-ahead) untuk overlay chart.
            pred_times = times[LOOKBACK_WINDOW:-1]
            prediction_data = [{"time": int(t), "value": float(v)} for t, v in zip(pred_times, y_pred)]

        # Prediksi 1 candle ke depan (t+1), disambung di ujung garis.
        curr_input = scaled[-LOOKBACK_WINDOW:].reshape(1, LOOKBACK_WINDOW, 1)
        print(f"[DEBUG] next-candle input shape={curr_input.shape}")
        next_price = float(scaler.inverse_transform(_predict(curr_input))[0][0])
        prediction_data.append({"time": history_data[-1]['time'] + delta_seconds, "value": next_price})

        return {
            "history": history_data,
            "prediction": prediction_data,
            "metrics": {
                "price": float(closes[-1]),
                "rmse": round(rmse, 2),
                "mae": round(mae, 2),
                "naive_rmse": round(naive_rmse, 2),
                "naive_mae": round(naive_mae, 2),
                "algorithm": "LSTM Network",
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] /api/market-data failed: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
