"""
LAPORAN PERHITUNGAN MANUAL LSTM - STEP BY STEP
vs Prediksi Model Keras
================================================
Menampilkan setiap langkah forward pass LSTM
dengan angka nyata dari data BTC/USD.
"""

import numpy as np
import joblib
import ccxt
import pandas as pd
from tensorflow.keras.models import load_model

np.set_printoptions(precision=6, suppress=True, linewidth=120)

SEP  = "=" * 70
SEP2 = "-" * 70
SEP3 = "·" * 70

sigmoid = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def show_vec(label, v, n=5):
    vals = v.flatten()[:n]
    fmt  = "  ".join(f"{x:+.6f}" for x in vals)
    print(f"    {label:<28}: [{fmt}  ... ] (shape={v.shape})")

def lstm_step(x_t, h, c, Wx, Wh, b, units, label="", verbose=False):
    gates = x_t @ Wx + h @ Wh + b

    i = sigmoid(gates[0*units : 1*units])
    f = sigmoid(gates[1*units : 2*units])
    g = np.tanh (gates[2*units : 3*units])
    o = sigmoid(gates[3*units : 4*units])

    c_new = f * c + i * g
    h_new = o * np.tanh(c_new)

    if verbose:
        print(f"    ── Gate pre-activation (5 dari {units*4} nilai) ──")
        show_vec("W_x·x + W_h·h + b", gates, n=5)
        print(f"    ── Setelah aktivasi ──")
        show_vec("Input  gate i=σ(·)", i, n=5)
        show_vec("Forget gate f=σ(·)", f, n=5)
        show_vec("Cell   gate g=tanh(·)", g, n=5)
        show_vec("Output gate o=σ(·)", o, n=5)
        print(f"    ── State baru ──")
        show_vec("c_new = f⊙c + i⊙g", c_new, n=5)
        show_vec("h_new = o⊙tanh(c)", h_new, n=5)

    return h_new, c_new, {"i": i, "f": f, "g": g, "o": o, "c": c_new, "h": h_new}


# ══════════════════════════════════════════════════════════════════════
print(SEP)
print("  LAPORAN PERHITUNGAN MANUAL LSTM — BTC/USD PREDICTION")
print(SEP)

# ══════════════════════════════════════════════════════════════════════
print("\n┌─────────────────────────────────────────────────┐")
print("│  LANGKAH 0 : ARSITEKTUR MODEL                   │")
print("└─────────────────────────────────────────────────┘")
model  = load_model("bitcoin_price_prediction_model.keras")
scaler = joblib.load("scaler.pkl")
model.summary()

print("""
  Formula LSTM per timestep:
    i(t) = σ( W_xi·x(t)  +  W_hi·h(t-1)  +  b_i )   ← Input Gate
    f(t) = σ( W_xf·x(t)  +  W_hf·h(t-1)  +  b_f )   ← Forget Gate
    g(t) = tanh( W_xg·x(t) + W_hg·h(t-1) + b_g )    ← Cell Gate
    o(t) = σ( W_xo·x(t)  +  W_ho·h(t-1)  +  b_o )   ← Output Gate
    c(t) = f(t) ⊙ c(t-1)  +  i(t) ⊙ g(t)            ← Cell State
    h(t) = o(t) ⊙ tanh( c(t) )                        ← Hidden State
""")

# ══════════════════════════════════════════════════════════════════════
print("┌─────────────────────────────────────────────────┐")
print("│  LANGKAH 1 : AMBIL & PERSIAPKAN DATA            │")
print("└─────────────────────────────────────────────────┘")
exchange = ccxt.kraken({"enableRateLimit": True})
ohlcv    = exchange.fetch_ohlcv("BTC/USD", "1h", limit=70)
df       = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
df["time_str"] = pd.to_datetime(df["timestamp"], unit="ms").dt.strftime("%Y-%m-%d %H:%M")

raw_close = df["close"].values[-61:-1]   # 60 candle
timestamps = df["time_str"].values[-61:-1]

print(f"\n  Sumber data   : Kraken (BTC/USD, timeframe 1h, real-time)")
print(f"  Jumlah candle : 60 (lookback window = 60)")
print(f"\n  {'No':<4} {'Waktu':<18} {'Close (USD)':>14}")
print(f"  {SEP2[:40]}")
for idx in [0, 1, 2, 3, 4, 58, 59]:
    marker = " ← input pertama" if idx == 0 else (" ← input terakhir" if idx == 59 else "")
    print(f"  {idx+1:<4} {timestamps[idx]:<18} {raw_close[idx]:>14,.2f}{marker}")
print(f"  {'...(55 baris lainnya)...'}")

# ── Normalisasi ──────────────────────────────────────────────────────
print(f"\n  ── Normalisasi dengan MinMaxScaler ──")
data_min = scaler.data_min_[0]
data_max = scaler.data_max_[0]
print(f"  Formula   : x_scaled = (x - {data_min:,.2f}) / ({data_max:,.2f} - {data_min:,.2f})")
print(f"  data_min  : {data_min:,.2f}")
print(f"  data_max  : {data_max:,.2f}")

scaled_close = scaler.transform(raw_close.reshape(-1,1)).flatten()

print(f"\n  {'No':<4} {'Close (USD)':>14} {'Scaled':>12}  Contoh Hitung")
print(f"  {SEP2[:55]}")
for idx in [0, 1, 58, 59]:
    manual_s = (raw_close[idx] - data_min) / (data_max - data_min)
    marker = "← input [0]" if idx == 0 else ("← input [59]" if idx == 59 else "")
    print(f"  {idx+1:<4} {raw_close[idx]:>14,.2f} {scaled_close[idx]:>12.6f}  "
          f"({raw_close[idx]:,.2f}-{data_min:,.2f})/({data_max:,.2f}-{data_min:,.2f}) "
          f"= {manual_s:.6f}  {marker}")

input_seq = scaled_close.reshape(60,1).astype(np.float64)

# ══════════════════════════════════════════════════════════════════════
print(f"\n{'┌─────────────────────────────────────────────────┐'}")
print( "│  LANGKAH 2 : EKSTRAK BOBOT MODEL                │")
print( "└─────────────────────────────────────────────────┘")
W_x1, W_h1, b1 = [w.astype(np.float64) for w in model.layers[0].get_weights()]
W_x2, W_h2, b2 = [w.astype(np.float64) for w in model.layers[2].get_weights()]
W_d,  b_d       = [w.astype(np.float64) for w in model.layers[3].get_weights()]
UNITS1, UNITS2  = 64, 32

print(f"\n  LSTM Layer 1 (units={UNITS1}):")
print(f"    W_x1 (kernel input→hidden)  : {W_x1.shape}  → {UNITS1*4} = 4×{UNITS1} kolom [i|f|g|o]")
print(f"    W_h1 (recurrent hidden→hidden): {W_h1.shape}")
print(f"    b1   (bias)                  : {b1.shape}")
show_vec("W_x1[0] (5 bobot pertama)", W_x1[0], n=8)
show_vec("b1 [i-gate, 5 pertama]",    b1[:8],  n=8)

print(f"\n  LSTM Layer 2 (units={UNITS2}):")
print(f"    W_x2 (kernel L1→L2)         : {W_x2.shape}")
print(f"    W_h2 (recurrent)             : {W_h2.shape}")
print(f"    b2   (bias)                  : {b2.shape}")

print(f"\n  Dense Layer (units=1, linear):")
print(f"    W_d  : {W_d.shape}   b_d : {b_d.shape}")
show_vec("W_d (5 nilai pertama)",  W_d.flatten(), n=5)
print(f"    b_d  : {b_d[0]:.8f}")

# ══════════════════════════════════════════════════════════════════════
print(f"\n{'┌─────────────────────────────────────────────────┐'}")
print( "│  LANGKAH 3 : LSTM LAYER 1  (60 timestep → 64)  │")
print( "└─────────────────────────────────────────────────┘")
print(f"\n  Input  : (60, 1)  → setiap timestep x(t) adalah scalar scaled close")
print(f"  Output : (60, 64) → return_sequences=True")
print(f"  State awal : h(0) = zeros({UNITS1}),  c(0) = zeros({UNITS1})")

h1s = np.zeros(UNITS1); c1s = np.zeros(UNITS1)
all_h1 = []
gate_log = {}

for t in range(60):
    verbose_this = t in (0, 1, 59)
    if verbose_this:
        print(f"\n  {'──'*10}")
        print(f"  Timestep t={t}  |  x({t}) = {input_seq[t][0]:.8f}  (= ${raw_close[t]:,.2f})")
        print(f"  h_prev mean={h1s.mean():.6f}  |  c_prev mean={c1s.mean():.6f}")
    h1s, c1s, gates = lstm_step(input_seq[t], h1s, c1s, W_x1, W_h1, b1, UNITS1,
                                 verbose=verbose_this)
    all_h1.append(h1s.copy())
    gate_log[t] = {k: v.copy() for k, v in gates.items()}

    if t == 1:
        print(f"\n  ... (timestep 2 s/d 58 diproses, tidak ditampilkan) ...")

out_lstm1 = np.array(all_h1)   # (60, 64)

print(f"\n  {'── Ringkasan Output LSTM-1 ──'}")
print(f"  {'Timestep':<12} {'h mean':>10} {'h min':>10} {'h max':>10}")
print(f"  {SEP2[:45]}")
for t in [0, 1, 2, 30, 57, 58, 59]:
    h = out_lstm1[t]
    print(f"  {t:<12} {h.mean():>10.6f} {h.min():>10.6f} {h.max():>10.6f}")

# ── Gate statistics ──────────────────────────────────────────────────
print(f"\n  ── Statistik Gate per Timestep (i, f, g, o) ──")
print(f"  {'t':<5} {'i_mean':>9} {'f_mean':>9} {'g_mean':>9} {'o_mean':>9} {'c_mean':>9} {'h_mean':>9}")
print(f"  {SEP2[:60]}")
for t in [0, 1, 30, 58, 59]:
    g = gate_log[t]
    print(f"  {t:<5} {g['i'].mean():>9.5f} {g['f'].mean():>9.5f} {g['g'].mean():>9.5f} "
          f"{g['o'].mean():>9.5f} {g['c'].mean():>9.5f} {g['h'].mean():>9.5f}")

# ══════════════════════════════════════════════════════════════════════
print(f"\n{'┌─────────────────────────────────────────────────┐'}")
print( "│  LANGKAH 4 : DROPOUT (DIABAIKAN SAAT INFERENCE) │")
print( "└─────────────────────────────────────────────────┘")
print(f"\n  Rate dropout : 0.2  (hanya aktif saat training)")
print(f"  Saat predict() / inference → semua neuron AKTIF (tidak ada yang di-drop)")
print(f"  Output Dropout = Output LSTM-1 tanpa perubahan")

# ══════════════════════════════════════════════════════════════════════
print(f"\n{'┌─────────────────────────────────────────────────┐'}")
print( "│  LANGKAH 5 : LSTM LAYER 2  (60 timestep → 32)  │")
print( "└─────────────────────────────────────────────────┘")
print(f"\n  Input  : (60, 64)  → setiap timestep adalah vektor h dari LSTM-1")
print(f"  Output : (32,)     → return_sequences=False, hanya h terakhir (t=59)")
print(f"  State awal : h(0) = zeros({UNITS2}),  c(0) = zeros({UNITS2})")

h2s = np.zeros(UNITS2); c2s = np.zeros(UNITS2)
all_h2 = []
gate_log2 = {}

for t in range(60):
    verbose_this = t in (0, 1, 59)
    if verbose_this:
        print(f"\n  {'──'*10}")
        print(f"  Timestep t={t}  |  input = h_lstm1[{t}]  (shape 64, mean={out_lstm1[t].mean():.6f})")
        print(f"  h_prev mean={h2s.mean():.6f}  |  c_prev mean={c2s.mean():.6f}")
    h2s, c2s, gates2 = lstm_step(out_lstm1[t], h2s, c2s, W_x2, W_h2, b2, UNITS2,
                                  verbose=verbose_this)
    all_h2.append(h2s.copy())
    gate_log2[t] = {k: v.copy() for k, v in gates2.items()}

    if t == 1:
        print(f"\n  ... (timestep 2 s/d 58 diproses) ...")

out_lstm2 = h2s   # hanya timestep terakhir, shape (32,)

print(f"\n  ── Output LSTM-2 (hanya h[t=59], shape=32) ──")
show_vec("h_final (32 nilai)", out_lstm2, n=8)
print(f"  mean={out_lstm2.mean():.6f}  min={out_lstm2.min():.6f}  max={out_lstm2.max():.6f}")

# ── Gate stats LSTM-2 ──────────────────────────────────────────────
print(f"\n  ── Statistik Gate LSTM-2 per Timestep ──")
print(f"  {'t':<5} {'i_mean':>9} {'f_mean':>9} {'g_mean':>9} {'o_mean':>9} {'c_mean':>9} {'h_mean':>9}")
print(f"  {SEP2[:60]}")
for t in [0, 1, 30, 58, 59]:
    g = gate_log2[t]
    print(f"  {t:<5} {g['i'].mean():>9.5f} {g['f'].mean():>9.5f} {g['g'].mean():>9.5f} "
          f"{g['o'].mean():>9.5f} {g['c'].mean():>9.5f} {g['h'].mean():>9.5f}")

# ══════════════════════════════════════════════════════════════════════
print(f"\n{'┌─────────────────────────────────────────────────┐'}")
print( "│  LANGKAH 6 : DENSE LAYER  (32 → 1, linear)     │")
print( "└─────────────────────────────────────────────────┘")
print(f"\n  Formula : y = W_d^T · h_lstm2 + b_d")
print(f"\n  ── Perhitungan Detail ──")

dot_product = 0.0
print(f"  {'Unit':>5}  {'W_d[i]':>12}  {'h[i]':>12}  {'W_d[i] × h[i]':>16}")
print(f"  {SEP2[:50]}")
for i in range(UNITS2):
    contrib = float(W_d[i,0]) * float(out_lstm2[i])
    dot_product += contrib
    if i < 5 or i >= 27:
        marker = " ← unit terakhir" if i == 31 else ""
        print(f"  {i:>5}  {W_d[i,0]:>12.8f}  {out_lstm2[i]:>12.8f}  {contrib:>16.10f}{marker}")
    elif i == 5:
        print(f"  {'...(unit 5-26 dihapus untuk singkatnya)...'}")

print(f"  {SEP2[:50]}")
print(f"  Σ (dot product)            = {dot_product:>16.10f}")
print(f"  + b_d                      = {b_d[0]:>16.10f}")
out_dense_manual = dot_product + b_d[0]
print(f"  ─────────────────────────────────────────────────")
print(f"  y (scaled) = Σ + b_d       = {out_dense_manual:>16.10f}")

# ══════════════════════════════════════════════════════════════════════
print(f"\n{'┌─────────────────────────────────────────────────┐'}")
print( "│  LANGKAH 7 : INVERSE TRANSFORM → HARGA USD     │")
print( "└─────────────────────────────────────────────────┘")
print(f"\n  Formula : x_original = x_scaled × (max - min) + min")
print(f"  data_min : {data_min:,.2f}")
print(f"  data_max : {data_max:,.2f}")
print(f"  range    : {data_max - data_min:,.2f}")
print(f"\n  x_scaled (output Dense)     = {out_dense_manual:.10f}")
print(f"  × (max - min)               = {out_dense_manual * (data_max - data_min):.6f}")
pred_manual_usd = out_dense_manual * (data_max - data_min) + data_min
print(f"  + min                       = + {data_min:,.2f}")
print(f"  ─────────────────────────────────────────────────")
print(f"  Prediksi Manual (USD)       = ${pred_manual_usd:,.6f}")

# ══════════════════════════════════════════════════════════════════════
print(f"\n{'┌─────────────────────────────────────────────────┐'}")
print( "│  LANGKAH 8 : PREDIKSI MODEL KERAS (REFERENSI)  │")
print( "└─────────────────────────────────────────────────┘")
x_keras           = scaled_close.reshape(1, 60, 1)
pred_scaled_keras = model.predict(x_keras, verbose=0)
pred_keras_usd    = scaler.inverse_transform(pred_scaled_keras)[0][0]
pred_keras_scaled = float(pred_scaled_keras[0][0])

print(f"\n  Input shape       : {x_keras.shape}")
print(f"  Output (scaled)   : {pred_keras_scaled:.10f}")
print(f"  Output (USD)      : ${pred_keras_usd:,.6f}")

# ══════════════════════════════════════════════════════════════════════
print(f"\n{'┌─────────────────────────────────────────────────┐'}")
print( "│  LANGKAH 9 : TABEL PERBANDINGAN LENGKAP         │")
print( "└─────────────────────────────────────────────────┘")

diff_scaled = abs(out_dense_manual - pred_keras_scaled)
diff_usd    = abs(pred_manual_usd  - pred_keras_usd)
pct_diff    = diff_usd / pred_keras_usd * 100

print(f"""
  ╔══════════════════════════════════════════════════════════════╗
  ║           TABEL PERBANDINGAN HASIL AKHIR                     ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  Tahap              Manual NumPy        Keras Model          ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  Scaled (Dense out) {out_dense_manual:>18.10f}  {pred_keras_scaled:>18.10f}  ║
  ║  Harga USD          ${pred_manual_usd:>16,.6f}  ${pred_keras_usd:>16,.6f}  ║
  ╠══════════════════════════════════════════════════════════════╣
  ║  Selisih (scaled)   {diff_scaled:>38.2e}  ║
  ║  Selisih (USD)      ${diff_usd:>37,.6f}  ║
  ║  Selisih (%)        {pct_diff:>37.8f}%  ║
  ╚══════════════════════════════════════════════════════════════╝
""")

# ── Gate summary perbandingan antar layer ──────────────────────────
print(f"  ── Perbandingan Statistik Gate LSTM-1 vs LSTM-2 (t=59) ──")
print(f"  {'Gate':<14} {'LSTM-1 mean':>12} {'LSTM-1 std':>12} {'LSTM-2 mean':>12} {'LSTM-2 std':>12}")
print(f"  {SEP2[:65]}")
for gate_name in ['i','f','g','o','c','h']:
    g1 = gate_log[59][gate_name]
    g2 = gate_log2[59][gate_name]
    print(f"  {gate_name:<14} {g1.mean():>12.6f} {g1.std():>12.6f} {g2.mean():>12.6f} {g2.std():>12.6f}")

# ══════════════════════════════════════════════════════════════════════
print(f"\n{'┌─────────────────────────────────────────────────┐'}")
print( "│  KESIMPULAN                                      │")
print( "└─────────────────────────────────────────────────┘")

if pct_diff < 0.001:
    status = "✓ VALID"
    reason = "Perbedaan hanya akibat float32 (Keras) vs float64 (NumPy). Secara matematis identik."
elif pct_diff < 0.01:
    status = "⚠ HAMPIR SAMA"
    reason = "Ada akumulasi error presisi kecil, namun implementasi sudah benar."
else:
    status = "✗ PERLU DIPERIKSA"
    reason = "Deviasi signifikan — periksa urutan gate atau versi Keras."

print(f"""
  Status validasi      : {status}
  Selisih USD          : ${diff_usd:.6f}  ({pct_diff:.8f}%)
  Keterangan           : {reason}

  Ringkasan alur data:
  ┌────────────┐   norm    ┌──────────┐  t=0..59  ┌──────────┐
  │ 60 candle  │ ───────▶  │ (60,1)   │ ─────────▶│ LSTM-1   │
  │ BTC/USD    │  MinMax   │ scaled   │           │ (60,64)  │
  └────────────┘           └──────────┘           └────┬─────┘
                                                        │ return_seq=True
                                                   ┌────▼─────┐
                                                   │ Dropout  │ (no-op)
                                                   └────┬─────┘
                                                        │
                                                   ┌────▼─────┐
                                                   │ LSTM-2   │
                                                   │ (32,)    │ ← h[t=59]
                                                   └────┬─────┘
                                                        │
                                                   ┌────▼─────┐
                                                   │  Dense   │
                                                   │ (1,) lin │
                                                   └────┬─────┘
                                                        │ inverse_transform
                                                   ┌────▼──────────┐
                                                   │  Prediksi USD │
                                                   └───────────────┘
""")
print(SEP)
print("  Selesai.")
print(SEP)
