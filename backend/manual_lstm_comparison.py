"""
Perbandingan Perhitungan LSTM Manual vs Model Keras
====================================================
Script ini mengimplementasikan forward pass LSTM secara manual menggunakan
numpy murni, lalu membandingkan hasilnya dengan prediksi model Keras.

Arsitektur model:
  Input (60, 1)
  -> LSTM Layer 1 : units=64, return_sequences=True
  -> Dropout (diabaikan saat inference)
  -> LSTM Layer 2 : units=32, return_sequences=False
  -> Dense         : units=1
"""

import numpy as np
import joblib
import ccxt
import pandas as pd
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────
# 1. LOAD MODEL, SCALER, DAN DATA NYATA
# ─────────────────────────────────────────────
print("=" * 65)
print("PERBANDINGAN LSTM MANUAL vs MODEL KERAS")
print("=" * 65)

model  = load_model("bitcoin_price_prediction_model.keras")
scaler = joblib.load("scaler.pkl")

# Ambil data BTC/USD dari Kraken (60 candle terakhir)
print("\n[1] Mengambil data real-time dari Kraken...")
exchange = ccxt.kraken({"enableRateLimit": True})
ohlcv    = exchange.fetch_ohlcv("BTC/USD", "1h", limit=70)
df       = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
close    = df["close"].values[-61:-1].reshape(-1, 1)   # 60 candle terakhir
scaled   = scaler.transform(close)                      # shape (60, 1)

print(f"   60 close price terakhir (USD) : {close[-3:].flatten().round(2).tolist()} ...")
print(f"   Setelah normalisasi (scaled)   : {scaled[-3:].flatten().round(6).tolist()} ...")

# ─────────────────────────────────────────────
# 2. HELPER FUNCTIONS
# ─────────────────────────────────────────────
sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))

def lstm_cell_step(x_t, h_prev, c_prev, W_x, W_h, b, units):
    """
    Satu langkah LSTM cell:
      i = sigmoid(W_xi @ x  +  W_hi @ h  +  b_i)   # input gate
      f = sigmoid(W_xf @ x  +  W_hf @ h  +  b_f)   # forget gate
      g = tanh   (W_xg @ x  +  W_hg @ h  +  b_g)   # cell gate (candidate)
      o = sigmoid(W_xo @ x  +  W_ho @ h  +  b_o)   # output gate
      c = f * c_prev + i * g
      h = o * tanh(c)
    Urutan gate di Keras : [i, f, g, o]
    """
    gates = x_t @ W_x + h_prev @ W_h + b        # shape (4*units,)

    i_gate = sigmoid(gates[0 * units : 1 * units])
    f_gate = sigmoid(gates[1 * units : 2 * units])
    g_gate = np.tanh (gates[2 * units : 3 * units])
    o_gate = sigmoid(gates[3 * units : 4 * units])

    c_new = f_gate * c_prev + i_gate * g_gate
    h_new = o_gate * np.tanh(c_new)
    return h_new, c_new

def run_lstm_layer(sequence, W_x, W_h, b, units, return_sequences=False):
    """Jalankan seluruh sequence melalui satu LSTM layer."""
    T = sequence.shape[0]
    h = np.zeros(units, dtype=np.float64)
    c = np.zeros(units, dtype=np.float64)

    all_h = []
    for t in range(T):
        h, c = lstm_cell_step(sequence[t], h, c, W_x, W_h, b, units)
        all_h.append(h.copy())

    return np.array(all_h) if return_sequences else h

# ─────────────────────────────────────────────
# 3. EKSTRAK WEIGHTS DARI MODEL
# ─────────────────────────────────────────────
print("\n[2] Mengekstrak bobot (weights) dari model Keras...")

# --- Layer 0: LSTM 1 (units=64) ---
W_x1, W_h1, b1 = model.layers[0].get_weights()   # (1,256), (64,256), (256,)
UNITS1 = 64

# --- Layer 2: LSTM 2 (units=32) ---
W_x2, W_h2, b2 = model.layers[2].get_weights()   # (64,128), (32,128), (128,)
UNITS2 = 32

# --- Layer 3: Dense (units=1) ---
W_d, b_d = model.layers[3].get_weights()          # (32,1), (1,)

print(f"   LSTM-1 kernel  : {W_x1.shape}  recurrent: {W_h1.shape}  bias: {b1.shape}")
print(f"   LSTM-2 kernel  : {W_x2.shape}  recurrent: {W_h2.shape}  bias: {b2.shape}")
print(f"   Dense  kernel  : {W_d.shape}   bias     : {b_d.shape}")

# ─────────────────────────────────────────────
# 4. FORWARD PASS MANUAL (NUMPY MURNI)
# ─────────────────────────────────────────────
print("\n[3] Menjalankan forward pass MANUAL (numpy)...")

input_seq = scaled.reshape(60, 1).astype(np.float64)   # (60,1)

# Pass melalui LSTM Layer 1 → return_sequences=True → shape (60, 64)
out_lstm1 = run_lstm_layer(input_seq, W_x1.astype(np.float64),
                            W_h1.astype(np.float64), b1.astype(np.float64),
                            UNITS1, return_sequences=True)

# Dropout diabaikan saat inference (rate tidak berpengaruh pada predict)

# Pass melalui LSTM Layer 2 → return_sequences=False → shape (32,)
out_lstm2 = run_lstm_layer(out_lstm1, W_x2.astype(np.float64),
                            W_h2.astype(np.float64), b2.astype(np.float64),
                            UNITS2, return_sequences=False)

# Dense → linear activation
out_dense_manual = out_lstm2 @ W_d.astype(np.float64) + b_d.astype(np.float64)   # (1,)

# Inverse transform ke harga USD
pred_manual_scaled = out_dense_manual.reshape(1, 1)
pred_manual_usd    = scaler.inverse_transform(pred_manual_scaled)[0][0]

# ─────────────────────────────────────────────
# 5. PREDIKSI MODEL KERAS (REFERENSI)
# ─────────────────────────────────────────────
print("[4] Menjalankan prediksi model Keras (referensi)...")

x_keras      = scaled.reshape(1, 60, 1)
pred_scaled_k = model.predict(x_keras, verbose=0)
pred_keras_usd = scaler.inverse_transform(pred_scaled_k)[0][0]

# ─────────────────────────────────────────────
# 6. TAMPILKAN HASIL PERBANDINGAN
# ─────────────────────────────────────────────
diff_scaled = abs(float(out_dense_manual[0]) - float(pred_scaled_k[0][0]))
diff_usd    = abs(pred_manual_usd - pred_keras_usd)
pct_diff    = diff_usd / pred_keras_usd * 100

print("\n" + "=" * 65)
print("HASIL PERBANDINGAN")
print("=" * 65)
print(f"{'Item':<38} {'Manual (NumPy)':>12}  {'Keras Model':>12}")
print("-" * 65)
print(f"{'Prediksi (scaled)':<38} {float(out_dense_manual[0]):>12.8f}  {float(pred_scaled_k[0][0]):>12.8f}")
print(f"{'Prediksi (USD)':<38} {pred_manual_usd:>12.2f}  {pred_keras_usd:>12.2f}")
print("-" * 65)
print(f"{'Selisih (scaled)':<38} {diff_scaled:>12.2e}")
print(f"{'Selisih (USD)':<38} {diff_usd:>12.6f}")
print(f"{'Selisih (%)':<38} {pct_diff:>12.8f}%")
print("=" * 65)

# ─────────────────────────────────────────────
# 7. VERIFIKASI TIAP GATE LSTM-1 (LANGKAH PERTAMA)
# ─────────────────────────────────────────────
print("\n[5] DETAIL GATE LSTM-1 pada timestep t=0 (verifikasi)")
x0      = input_seq[0]                                # (1,)
h0      = np.zeros(UNITS1, dtype=np.float64)
c0      = np.zeros(UNITS1, dtype=np.float64)
gates0  = x0 @ W_x1.astype(np.float64) + h0 @ W_h1.astype(np.float64) + b1.astype(np.float64)

i0 = sigmoid(gates0[0*UNITS1 : 1*UNITS1])
f0 = sigmoid(gates0[1*UNITS1 : 2*UNITS1])
g0 = np.tanh (gates0[2*UNITS1 : 3*UNITS1])
o0 = sigmoid(gates0[3*UNITS1 : 4*UNITS1])
c1 = f0 * c0 + i0 * g0
h1 = o0 * np.tanh(c1)

print(f"  Input gate    (i) mean : {i0.mean():.6f}  min: {i0.min():.6f}  max: {i0.max():.6f}")
print(f"  Forget gate   (f) mean : {f0.mean():.6f}  min: {f0.min():.6f}  max: {f0.max():.6f}")
print(f"  Cell gate     (g) mean : {g0.mean():.6f}  min: {g0.min():.6f}  max: {g0.max():.6f}")
print(f"  Output gate   (o) mean : {o0.mean():.6f}  min: {o0.min():.6f}  max: {o0.max():.6f}")
print(f"  Cell state    (c) mean : {c1.mean():.6f}")
print(f"  Hidden state  (h) mean : {h1.mean():.6f}")

# ─────────────────────────────────────────────
# 8. KESIMPULAN
# ─────────────────────────────────────────────
print("\n[6] KESIMPULAN")
if pct_diff < 0.001:
    verdict = "IDENTIK — perhitungan manual sesuai sempurna dengan model Keras"
elif pct_diff < 0.01:
    verdict = "SANGAT DEKAT — perbedaan hanya akibat presisi float32 vs float64"
else:
    verdict = "ADA DEVIASI — periksa implementasi gate atau urutan bobot"

print(f"  Selisih prediksi : ${diff_usd:.6f}  ({pct_diff:.8f}%)")
print(f"  Verdict          : {verdict}")
print()
