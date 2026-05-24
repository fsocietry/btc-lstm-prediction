# BTC LSTM Prediction Dashboard

Dashboard prediksi harga Bitcoin secara real-time menggunakan model **LSTM (Long Short-Term Memory)** berbasis deep learning. Data harga diambil langsung dari exchange **Kraken** dan divisualisasikan dalam bentuk candlestick chart interaktif dengan overlay prediksi.

---

## Fitur

- **Prediksi Real-Time** — Model LSTM memprediksi harga BTC/USD dari data live Kraken
- **Multi-Timeframe** — Pilih timeframe: `1m`, `5m`, `15m`, `1h`, `4h`, `1d`
- **Overlay Prediksi** — Garis prediksi ditampilkan langsung di atas candlestick chart
- **Future Forecast** — Prediksi otomatis ke depan (hingga 168 candle berikutnya)
- **Metrik Evaluasi** — Menampilkan RMSE dan MAE secara live di dashboard
- **Auto-Refresh** — Data diperbarui otomatis setiap 15 detik

---

## Tech Stack

| Layer | Teknologi |
|---|---|
| Backend | FastAPI, Python |
| ML Model | TensorFlow / Keras (LSTM) |
| Data Source | Kraken Exchange via `ccxt` |
| Frontend | React 19, Vite |
| Chart | Lightweight Charts (TradingView) |
| Styling | Inline CSS (dark trading theme) |

---

## Struktur Proyek

```
btc-lstm-prediction/
├── backend/
│   ├── main.py                          # FastAPI server & endpoint prediksi
│   ├── bitcoin_price_prediction_model.keras  # Model LSTM terlatih
│   ├── scaler.pkl                       # MinMaxScaler untuk normalisasi
│   ├── requirements.txt                 # Python dependencies
│   └── ...                              # Script laporan & diagram
└── frontend/
    ├── src/
    │   ├── App.jsx                      # Komponen utama dashboard
    │   └── components/
    │       └── TradingChart.jsx         # Komponen candlestick + forecast chart
    ├── package.json
    └── vite.config.js
```

---

## Instalasi & Menjalankan

### Prasyarat

- Python 3.9+
- Node.js 18+
- npm

### 1. Setup Backend

```bash
cd backend

# Buat virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Jalankan server
uvicorn main:app --reload --port 8000
```

Backend akan berjalan di: `http://localhost:8000`

### 2. Setup Frontend

```bash
cd frontend

# Install dependencies
npm install

# Jalankan dev server
npm run dev
```

Frontend akan berjalan di: `http://localhost:5173`

---

## API Endpoint

### `GET /api/market-data`

Mengambil data historis, prediksi overlay, dan forecast masa depan.

| Parameter | Tipe | Default | Keterangan |
|---|---|---|---|
| `timeframe` | string | `1h` | Timeframe candle (`1m`, `5m`, `15m`, `1h`, `4h`, `1d`) |

**Contoh Response:**

```json
{
  "history": [{ "time": 1716000000, "open": 67000, "high": 68000, "low": 66500, "close": 67500 }],
  "forecast": [{ "time": 1716003600, "value": 67800.25 }],
  "metrics": {
    "price": 67500.00,
    "rmse": 1523.45,
    "mae": 987.12,
    "algorithm": "LSTM Network"
  }
}
```

---

## Cara Kerja Model

1. **Data Input** — 720 candle terakhir diambil dari Kraken (harga close)
2. **Normalisasi** — Harga dinormalisasi menggunakan `MinMaxScaler`
3. **Lookback Window** — Model menggunakan 60 candle terakhir sebagai input
4. **Prediksi Historis** — Model memprediksi ulang seluruh history untuk ditampilkan sebagai overlay
5. **Future Forecast** — Secara autoregressive, model menghasilkan prediksi N candle ke depan

---

## Disclaimer

> Prediksi yang dihasilkan model ini **hanya untuk tujuan edukasi dan informasi**, bukan merupakan saran keuangan. Kinerja masa lalu tidak menjamin hasil di masa depan. Perdagangan aset kripto mengandung risiko tinggi.

---

## Lisensi

MIT License
