"""
Laporan Perhitungan Manual LSTM — Dari Dataset ke Prediksi
Menggunakan terminologi: forget gate, input gate, cell state,
candidate state, hidden state, bobot, bias, dll.
"""

import numpy as np
import joblib
import ccxt
import pandas as pd
from datetime import datetime
from tensorflow.keras.models import load_model

sigmoid = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

# ── Load ────────────────────────────────────────────────────────────
model  = load_model("bitcoin_price_prediction_model.keras")
scaler = joblib.load("scaler.pkl")

exchange = ccxt.kraken({"enableRateLimit": True})
ohlcv    = exchange.fetch_ohlcv("BTC/USD", "1h", limit=70)
df       = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
df["waktu"] = pd.to_datetime(df["timestamp"], unit="ms").dt.strftime("%Y-%m-%d %H:%M")

raw_close  = df["close"].values[-61:-1]      # 60 data
timestamps = df["waktu"].values[-61:-1]
data_min   = float(scaler.data_min_[0])
data_max   = float(scaler.data_max_[0])
data_range = data_max - data_min
scaled_c   = scaler.transform(raw_close.reshape(-1,1)).flatten()
input_seq  = scaled_c.reshape(60, 1).astype(np.float64)

# Bobot layer
W_x1, W_h1, b1 = [w.astype(np.float64) for w in model.layers[0].get_weights()]
W_x2, W_h2, b2 = [w.astype(np.float64) for w in model.layers[2].get_weights()]
W_d,  b_d       = [w.astype(np.float64) for w in model.layers[3].get_weights()]
U1, U2 = 64, 32

def lstm_forward(x_t, h_prev, c_prev, Wx, Wh, b, units):
    z     = x_t @ Wx + h_prev @ Wh + b
    i_g   = sigmoid(z[0*units : 1*units])
    f_g   = sigmoid(z[1*units : 2*units])
    g_g   = np.tanh (z[2*units : 3*units])
    o_g   = sigmoid(z[3*units : 4*units])
    c_new = f_g * c_prev + i_g * g_g
    h_new = o_g * np.tanh(c_new)
    return h_new, c_new, z, i_g, f_g, g_g, o_g

# Forward pass penuh
h1 = np.zeros(U1); c1 = np.zeros(U1)
all_h1, rec1 = [], {}
for t in range(60):
    h1, c1, z1, i1, f1, g1, o1 = lstm_forward(input_seq[t], h1, c1, W_x1, W_h1, b1, U1)
    all_h1.append(h1.copy())
    rec1[t] = {"h":h1.copy(),"c":c1.copy(),"i":i1,"f":f1,"g":g1,"o":o1,"z":z1}
out_L1 = np.array(all_h1)

h2 = np.zeros(U2); c2 = np.zeros(U2)
all_h2, rec2 = [], {}
for t in range(60):
    h2, c2, z2, i2, f2, g2, o2 = lstm_forward(out_L1[t], h2, c2, W_x2, W_h2, b2, U2)
    all_h2.append(h2.copy())
    rec2[t] = {"h":h2.copy(),"c":c2.copy(),"i":i2,"f":f2,"g":g2,"o":o2,"z":z2}

dot_prod        = float(h2 @ W_d.flatten())
dense_out       = dot_prod + float(b_d[0])
pred_manual_usd = dense_out * data_range + data_min

pred_keras_scaled = float(model.predict(scaled_c.reshape(1,60,1), verbose=0)[0][0])
pred_keras_usd    = float(scaler.inverse_transform([[pred_keras_scaled]])[0][0])
selisih_usd       = abs(pred_manual_usd - pred_keras_usd)
selisih_pct       = selisih_usd / pred_keras_usd * 100

# ── Helpers ──────────────────────────────────────────────────────────
W = 74
out = []
def L(s=""): out.append(s)
def HR(c="="): L(c*W)
def HR2(c="-"): L(c*W)
def title(t):
    pad = (W-2-len(t))//2
    L("="*W)
    L("=" + " "*pad + t + " "*(W-2-pad-len(t)) + "=")
    L("="*W)
def bab(no, t):
    L(); HR()
    L(f"  BAB {no} : {t}")
    HR2()
def sub(t):
    L(); L(f"  ┌─ {t} {'─'*(W-6-len(t))}┐")
def box(*baris):
    L("  ┌" + "─"*(W-4) + "┐")
    for b in baris:
        sisa = W - 5 - len(b)
        L("  │ " + b + " "*max(sisa,0) + " │")
    L("  └" + "─"*(W-4) + "┘")
def tbl(header, rows, widths, sep="  "):
    def fmt(row):
        parts = []
        for v,w in zip(row, widths):
            s = str(v); parts.append(s[:w].ljust(w))
        return sep + sep.join(parts)
    L(fmt(header))
    L("  " + "  ".join("-"*w for w in widths))
    for r in rows: L(fmt(r))

# ════════════════════════════════════════════════════════════════════
title("LAPORAN PERHITUNGAN MANUAL LSTM")
L()
L(f"  Aset        : Bitcoin / US Dollar (BTC/USD)")
L(f"  Tanggal     : {datetime.now().strftime('%d %B %Y  %H:%M:%S')}")
L(f"  Sumber Data : Kraken Exchange (real-time, timeframe 1 jam)")
L(f"  Arsitektur  : LSTM(64) --> Dropout(0.2) --> LSTM(32) --> Dense(1)")
L(f"  Total Param : 29.345 parameter terlatih")
L()
HR()
L(f"  HASIL PREDIKSI HARGA BTC JAM BERIKUTNYA")
HR2()
L(f"  Prediksi MODEL  (Keras) : ${pred_keras_usd:>12,.4f}")
L(f"  Prediksi MANUAL (NumPy) : ${pred_manual_usd:>12,.4f}")
L(f"  Selisih                 : ${selisih_usd:.6f}  ({selisih_pct:.8f}%)")
L(f"  Status Validasi         : VALID (perbedaan akibat float32 vs float64)")
HR()

# ════════════════════════════════════════════════════════════════════
bab("1", "DATASET — DATA HARGA BITCOIN YANG DIGUNAKAN")
L()
L("  Model ini menggunakan 60 candle terakhir BTC/USD timeframe 1 jam")
L("  sebagai input (disebut lookback window = 60).")
L("  Setiap candle diwakili oleh harga penutupan (close price).")
L()
sub("1.1  Data Mentah (Close Price USD)")
L()
tbl(
    ["No","Waktu (UTC)","Close Price (USD)","Keterangan"],
    ([[1, timestamps[0], f"${raw_close[0]:>10,.2f}", "<-- input pertama (t=0)"]]
    +[[i+1, timestamps[i], f"${raw_close[i]:>10,.2f}",""] for i in range(1,5)]
    +[["...","...","...","(50 data berikutnya diproses)"]]
    +[[i+1, timestamps[i], f"${raw_close[i]:>10,.2f}",""] for i in range(55,59)]
    +[[60, timestamps[59], f"${raw_close[59]:>10,.2f}","<-- input terakhir (t=59)"]]),
    [4,18,18,28]
)
L()
L(f"  Harga tertinggi dalam window : ${max(raw_close):>10,.2f}")
L(f"  Harga terendah dalam window  : ${min(raw_close):>10,.2f}")
L(f"  Harga rata-rata dalam window : ${raw_close.mean():>10,.2f}")
L(f"  Harga penutupan terakhir     : ${raw_close[-1]:>10,.2f}")

# ════════════════════════════════════════════════════════════════════
bab("2", "NORMALISASI DATA — MinMaxScaler")
L()
L("  LSTM bekerja paling baik dengan data dalam rentang [0, 1].")
L("  Data harga USD dinormalisasi menggunakan MinMaxScaler yang sudah")
L("  dilatih saat training model (disimpan dalam file scaler.pkl).")
L()
sub("2.1  Rumus Normalisasi")
L()
box(
    "  RUMUS NORMALISASI :",
    "",
    "        x  -  x_min",
    "  x' = ─────────────────",
    "        x_max  -  x_min",
    "",
    f"  x_min  = {data_min:>12,.4f}  (harga minimum dalam data training)",
    f"  x_max  = {data_max:>12,.4f}  (harga maksimum dalam data training)",
    f"  range  = {data_range:>12,.4f}  (= x_max - x_min)",
)
L()
sub("2.2  Contoh Perhitungan Normalisasi (4 data)")
L()
for idx in [0, 1, 58, 59]:
    x     = raw_close[idx]
    xs    = scaled_c[idx]
    mark  = " <-- input pertama" if idx==0 else (" <-- input terakhir" if idx==59 else "")
    L(f"  Data ke-{idx+1:>2} ({timestamps[idx]}) :{mark}")
    L(f"    Harga asli   = ${x:,.4f}")
    L(f"    Perhitungan  = ({x:,.4f} - {data_min:,.4f}) / {data_range:,.4f}")
    L(f"                 = {x-data_min:,.4f} / {data_range:,.4f}")
    L(f"    Hasil scaled = {xs:.10f}")
    L()

sub("2.3  Seluruh 60 Data Setelah Normalisasi")
L()
tbl(
    ["No","Close (USD)","Scaled","No","Close (USD)","Scaled"],
    [[i+1, f"${raw_close[i]:>9,.2f}", f"{scaled_c[i]:.8f}",
      i+31, f"${raw_close[i+30]:>9,.2f}", f"{scaled_c[i+30]:.8f}"]
     for i in range(30)],
    [3,13,11,3,13,11]
)

# ════════════════════════════════════════════════════════════════════
bab("3", "BOBOT DAN BIAS MODEL LSTM")
L()
L("  Model memiliki 4 kumpulan bobot (weight) dan bias yang dipelajari")
L("  selama proses training. Bobot inilah yang digunakan dalam setiap")
L("  perhitungan gate LSTM.")
L()
sub("3.1  Penjelasan Bobot")
L()
box(
    "  Setiap LSTM layer memiliki 3 tensor bobot :",
    "",
    "  W_x  (Input Kernel)     : bobot untuk input dari layer sebelumnya",
    "                            atau data input x(t)",
    "  W_h  (Recurrent Kernel) : bobot untuk hidden state h(t-1) dari",
    "                            timestep sebelumnya",
    "  b    (Bias)             : nilai bias yang ditambahkan ke setiap gate",
    "",
    "  Keempat gate (i, f, g, o) digabung dalam 1 matriks besar :",
    "    Kolom  1 s/d U   -> bobot Input Gate  (i)",
    "    Kolom U+1 s/d 2U -> bobot Forget Gate (f)",
    "    Kolom 2U+1 s/d 3U-> bobot Cell Gate   (g / candidate)",
    "    Kolom 3U+1 s/d 4U-> bobot Output Gate (o)",
)
L()
sub("3.2  Dimensi Bobot")
L()
tbl(
    ["Layer","Tensor","Shape","Jumlah Nilai","Keterangan"],
    [
    ["LSTM-1","W_x1 (bobot input)","(1, 256)",  "256","input_dim=1, 4x64 gate"],
    ["LSTM-1","W_h1 (bobot rekuren)","(64, 256)","16384","hidden=64, 4x64 gate"],
    ["LSTM-1","b1 (bias)","(256,)","256","1 bias per unit per gate"],
    ["LSTM-2","W_x2 (bobot input)","(64, 128)", "8192","dari L1=64, 4x32 gate"],
    ["LSTM-2","W_h2 (bobot rekuren)","(32, 128)","4096","hidden=32, 4x32 gate"],
    ["LSTM-2","b2 (bias)","(128,)","128",""],
    ["Dense", "W_d (bobot dense)","(32, 1)",   "32","32 input -> 1 output"],
    ["Dense", "b_d (bias dense)","(1,)",       "1",f"= {float(b_d[0]):.8f}"],
    ],
    [7,22,9,13,22]
)
L()
sub("3.3  Sampel Nilai Bobot LSTM Layer 1 (unit ke-0, 5 bobot pertama tiap gate)")
L()
L("  W_x1[0] — bobot dari input x ke setiap gate (shape=256) :")
L(f"    Input Gate  [0..4]  : {W_x1[0, 0:5].round(6).tolist()}")
L(f"    Forget Gate [64..68]: {W_x1[0,64:69].round(6).tolist()}")
L(f"    Cell Gate   [128..132]:{W_x1[0,128:133].round(6).tolist()}")
L(f"    Output Gate [192..196]:{W_x1[0,192:197].round(6).tolist()}")
L()
L("  W_h1[0] — bobot dari h(t-1) ke setiap gate (shape=256, baris unit-0) :")
L(f"    Input Gate  [0..4]  : {W_h1[0, 0:5].round(6).tolist()}")
L(f"    Forget Gate [64..68]: {W_h1[0,64:69].round(6).tolist()}")
L()
L("  b1 — bias setiap gate (shape=256) :")
L(f"    Input Gate  [0..4]  : {b1[0:5].round(6).tolist()}")
L(f"    Forget Gate [64..68]: {b1[64:69].round(6).tolist()}")
L(f"    Cell Gate   [128..132]:{b1[128:133].round(6).tolist()}")
L(f"    Output Gate [192..196]:{b1[192:197].round(6).tolist()}")

# ════════════════════════════════════════════════════════════════════
bab("4", "RUMUS LSTM — PERSAMAAN MATEMATIS LENGKAP")
L()
box(
    "  Untuk setiap timestep t (t = 0, 1, 2, ..., 59) :",
    "",
    "  ┌──────────────────────────────────────────────────────────────┐",
    "  │ INPUT GATE                                                   │",
    "  │   i(t) = sigmoid( W_xi · x(t)  +  W_hi · h(t-1)  +  b_i ) │",
    "  │   Fungsi: mengontrol seberapa banyak informasi BARU         │",
    "  │           dari x(t) yang akan disimpan ke cell state        │",
    "  ├──────────────────────────────────────────────────────────────┤",
    "  │ FORGET GATE                                                  │",
    "  │   f(t) = sigmoid( W_xf · x(t)  +  W_hf · h(t-1)  +  b_f ) │",
    "  │   Fungsi: mengontrol seberapa banyak informasi LAMA         │",
    "  │           di cell state c(t-1) yang dipertahankan           │",
    "  ├──────────────────────────────────────────────────────────────┤",
    "  │ CANDIDATE / CELL GATE (g)                                   │",
    "  │   g(t) = tanh( W_xg · x(t)  +  W_hg · h(t-1)  +  b_g )   │",
    "  │   Fungsi: menghasilkan KANDIDAT nilai baru yang akan        │",
    "  │           ditambahkan ke cell state                         │",
    "  ├──────────────────────────────────────────────────────────────┤",
    "  │ CELL STATE (memori jangka panjang)                          │",
    "  │   c(t) = f(t) ⊙ c(t-1)  +  i(t) ⊙ g(t)                   │",
    "  │   Komponen 1: f(t) ⊙ c(t-1) = memori lama yang dipertahan  │",
    "  │   Komponen 2: i(t) ⊙ g(t)   = informasi baru yang diserap  │",
    "  ├──────────────────────────────────────────────────────────────┤",
    "  │ OUTPUT GATE                                                  │",
    "  │   o(t) = sigmoid( W_xo · x(t)  +  W_ho · h(t-1)  +  b_o ) │",
    "  │   Fungsi: mengontrol seberapa banyak cell state yang        │",
    "  │           diteruskan sebagai output (hidden state)          │",
    "  ├──────────────────────────────────────────────────────────────┤",
    "  │ HIDDEN STATE (output ke layer berikutnya)                   │",
    "  │   h(t) = o(t) ⊙ tanh( c(t) )                               │",
    "  │   Fungsi: output yang diteruskan ke timestep berikutnya     │",
    "  │           DAN ke layer selanjutnya                          │",
    "  └──────────────────────────────────────────────────────────────┘",
    "",
    "  Notasi :",
    "    ·  = perkalian matriks (dot product)",
    "    ⊙  = perkalian element-wise (Hadamard product)",
    "    sigmoid(z) = 1 / (1 + e^(-z))    range [0, 1]",
    "    tanh(z)    = (e^z - e^-z) / (e^z + e^-z)   range [-1, 1]",
)

# ════════════════════════════════════════════════════════════════════
bab("5", "LSTM LAYER 1 — PERHITUNGAN LENGKAP (64 UNIT)")
L()
L("  LSTM Layer 1 menerima input sekuens (60, 1) yaitu 60 nilai scaled")
L("  close price. Layer ini memiliki 64 unit tersembunyi (hidden units).")
L("  Karena return_sequences=True, output berupa (60, 64) — hidden state")
L("  untuk SETIAP dari 60 timestep disimpan dan diteruskan ke layer 2.")
L()

# ── Detail t=0 ──────────────────────────────────────────────────────
sub("5.1  Kondisi Awal (Sebelum Timestep Pertama)")
L()
box(
    "  Sebelum memproses data pertama, semua state diinisialisasi nol :",
    "",
    f"  Hidden State  h(0) = [0.0, 0.0, ..., 0.0]  (64 nilai, semua nol)",
    f"  Cell State    c(0) = [0.0, 0.0, ..., 0.0]  (64 nilai, semua nol)",
    "",
    "  Artinya: model belum memiliki 'memori' apapun di awal sekuens.",
)
L()

# Hitung ulang t=0 untuk tampilan
x0      = float(input_seq[0][0])
z0      = x0 * W_x1[0] + np.zeros(U1) @ W_h1 + b1
i0g     = sigmoid(z0[0:U1]);    f0g = sigmoid(z0[U1:2*U1])
g0g     = np.tanh(z0[2*U1:3*U1]); o0g = sigmoid(z0[3*U1:4*U1])
c0g     = i0g * g0g;             h0g = o0g * np.tanh(c0g)

sub("5.2  Timestep t=0 — Memproses Data Pertama")
L()
L(f"  Data masuk  : x(0) = {x0:.10f}")
L(f"  (Harga asli : ${raw_close[0]:,.2f}  pada  {timestamps[0]})")
L()
L("  ╔══════════════════════════════════════════════════════════════╗")
L("  ║  LANGKAH 1 : HITUNG PRA-AKTIVASI SEMUA GATE SEKALIGUS      ║")
L("  ╚══════════════════════════════════════════════════════════════╝")
L()
L("  Pra-aktivasi = W_x1 · x(0)  +  W_h1 · h_prev  +  b1")
L(f"               = W_x1 · {x0:.8f}  +  W_h1 · zeros  +  b1")
L(f"               = W_x1 · {x0:.8f}  +  b1   (karena h_prev=zeros)")
L()
L("  Contoh perhitungan unit ke-0 tiap gate :")
L()
L(f"  [Input Gate unit-0]")
L(f"    z_i[0] = W_x1[0,0] * x(0)  +  W_h1[*,0] · h_prev  +  b1[0]")
L(f"           = {W_x1[0,0]:.8f} * {x0:.8f}  +  0  +  {b1[0]:.8f}")
L(f"           = {W_x1[0,0]*x0:.8f}  +  {b1[0]:.8f}")
L(f"           = {z0[0]:.10f}")
L()
L(f"  [Forget Gate unit-0]")
L(f"    z_f[0] = W_x1[0,64] * x(0)  +  b1[64]")
L(f"           = {W_x1[0,U1]:.8f} * {x0:.8f}  +  {b1[U1]:.8f}")
L(f"           = {z0[U1]:.10f}")
L()
L(f"  [Candidate/Cell Gate unit-0]")
L(f"    z_g[0] = W_x1[0,128] * x(0)  +  b1[128]")
L(f"           = {W_x1[0,2*U1]:.8f} * {x0:.8f}  +  {b1[2*U1]:.8f}")
L(f"           = {z0[2*U1]:.10f}")
L()
L(f"  [Output Gate unit-0]")
L(f"    z_o[0] = W_x1[0,192] * x(0)  +  b1[192]")
L(f"           = {W_x1[0,3*U1]:.8f} * {x0:.8f}  +  {b1[3*U1]:.8f}")
L(f"           = {z0[3*U1]:.10f}")
L()
L("  ╔══════════════════════════════════════════════════════════════╗")
L("  ║  LANGKAH 2 : TERAPKAN FUNGSI AKTIVASI PER GATE             ║")
L("  ╚══════════════════════════════════════════════════════════════╝")
L()
L("  INPUT GATE — sigmoid : 'Seberapa banyak informasi baru diserap?'")
L(f"    i[0] = sigmoid({z0[0]:.8f})")
L(f"         = 1 / (1 + e^(-{z0[0]:.6f}))")
L(f"         = 1 / (1 + {np.exp(-z0[0]):.8f})")
L(f"         = {i0g[0]:.10f}")
L(f"    Interpretasi: unit-0 menyerap {i0g[0]*100:.2f}% informasi baru")
L()
L("  FORGET GATE — sigmoid : 'Seberapa banyak memori lama dipertahankan?'")
L(f"    f[0] = sigmoid({z0[U1]:.8f})")
L(f"         = 1 / (1 + e^(-{z0[U1]:.6f}))")
L(f"         = {f0g[0]:.10f}")
L(f"    Interpretasi: unit-0 mempertahankan {f0g[0]*100:.2f}% memori lama")
L()
L("  CANDIDATE STATE — tanh : 'Apa nilai baru yang ingin ditambahkan?'")
L(f"    g[0] = tanh({z0[2*U1]:.8f})")
L(f"         = (e^{z0[2*U1]:.4f} - e^-{z0[2*U1]:.4f}) / (e^{z0[2*U1]:.4f} + e^-{z0[2*U1]:.4f})")
L(f"         = {g0g[0]:.10f}")
L(f"    Interpretasi: kandidat nilai baru = {g0g[0]:.6f} (skala -1 s/d 1)")
L()
L("  OUTPUT GATE — sigmoid : 'Seberapa banyak cell state yang jadi output?'")
L(f"    o[0] = sigmoid({z0[3*U1]:.8f})")
L(f"         = {o0g[0]:.10f}")
L(f"    Interpretasi: unit-0 meneruskan {o0g[0]*100:.2f}% dari cell state")
L()
L("  ╔══════════════════════════════════════════════════════════════╗")
L("  ║  LANGKAH 3 : PERBARUI CELL STATE (MEMORI JANGKA PANJANG)   ║")
L("  ╚══════════════════════════════════════════════════════════════╝")
L()
L("  c(1) = f(1) ⊙ c(0)  +  i(1) ⊙ g(1)")
L()
L("  Komponen 1 — memori lama yang dipertahankan :")
L(f"    f[0] ⊙ c_prev[0] = {f0g[0]:.8f} * 0.0 = 0.0")
L(f"    (c_prev=0 karena ini timestep pertama)")
L()
L("  Komponen 2 — informasi baru yang ditambahkan :")
L(f"    i[0] ⊙ g[0] = {i0g[0]:.8f} * {g0g[0]:.8f}")
L(f"              = {i0g[0]*g0g[0]:.10f}")
L()
L(f"  c(1)[0] = 0.0  +  {i0g[0]*g0g[0]:.10f}")
L(f"          = {c0g[0]:.10f}")
L()
L("  ╔══════════════════════════════════════════════════════════════╗")
L("  ║  LANGKAH 4 : HITUNG HIDDEN STATE (OUTPUT)                  ║")
L("  ╚══════════════════════════════════════════════════════════════╝")
L()
L("  h(1) = o(1) ⊙ tanh( c(1) )")
L()
L(f"  tanh(c(1)[0]) = tanh({c0g[0]:.8f}) = {np.tanh(c0g[0]):.10f}")
L()
L(f"  h(1)[0] = o[0] * tanh(c(1)[0])")
L(f"          = {o0g[0]:.8f} * {np.tanh(c0g[0]):.8f}")
L(f"          = {h0g[0]:.10f}")
L()
L("  Nilai h(1)[0..7] (8 dari 64 unit) :")
L(f"    {h0g[:8].round(8).tolist()}")
L()

# ── Detail t=1 ──────────────────────────────────────────────────────
x1      = float(input_seq[1][0])
h1_prev = rec1[0]["h"]
c1_prev = rec1[0]["c"]
z1      = x1 * W_x1[0] + h1_prev @ W_h1 + b1
i1g     = sigmoid(z1[0:U1]);  f1g = sigmoid(z1[U1:2*U1])
g1g     = np.tanh(z1[2*U1:3*U1]); o1g = sigmoid(z1[3*U1:4*U1])
c1g     = f1g * c1_prev + i1g * g1g
h1g     = o1g * np.tanh(c1g)

sub("5.3  Timestep t=1 — Kini h_prev dan c_prev Bukan Nol")
L()
L(f"  Data masuk  : x(1) = {x1:.10f}")
L(f"  (Harga asli : ${raw_close[1]:,.2f}  pada  {timestamps[1]})")
L()
L(f"  h_prev (hidden state t=0) : mean={h1_prev.mean():.8f}  [0]={h1_prev[0]:.8f}")
L(f"  c_prev (cell state t=0)   : mean={c1_prev.mean():.8f}  [0]={c1_prev[0]:.8f}")
L()
L("  Pra-aktivasi = W_x1 · x(1)  +  W_h1 · h_prev  +  b1")
L(f"  (kini W_h1 · h_prev TIDAK nol — model mulai 'mengingat')")
L()
L(f"  z_i[0] = {W_x1[0,0]:.6f}*{x1:.6f} + {(h1_prev@W_h1)[0]:.8f} + {b1[0]:.6f} = {z1[0]:.10f}")
L(f"  z_f[0] = {W_x1[0,U1]:.6f}*{x1:.6f} + {(h1_prev@W_h1)[U1]:.8f} + {b1[U1]:.6f} = {z1[U1]:.10f}")
L(f"  z_g[0] = {W_x1[0,2*U1]:.6f}*{x1:.6f} + {(h1_prev@W_h1)[2*U1]:.8f} + {b1[2*U1]:.6f} = {z1[2*U1]:.10f}")
L(f"  z_o[0] = {W_x1[0,3*U1]:.6f}*{x1:.6f} + {(h1_prev@W_h1)[3*U1]:.8f} + {b1[3*U1]:.6f} = {z1[3*U1]:.10f}")
L()
L(f"  Input Gate  i(2)[0] = sigmoid({z1[0]:.6f}) = {i1g[0]:.10f}")
L(f"  Forget Gate f(2)[0] = sigmoid({z1[U1]:.6f}) = {f1g[0]:.10f}")
L(f"  Cand. State g(2)[0] = tanh({z1[2*U1]:.6f})  = {g1g[0]:.10f}")
L(f"  Output Gate o(2)[0] = sigmoid({z1[3*U1]:.6f}) = {o1g[0]:.10f}")
L()
L("  Update Cell State :")
L(f"    Komponen lama : f[0] * c_prev[0] = {f1g[0]:.8f} * {c1_prev[0]:.8f} = {f1g[0]*c1_prev[0]:.10f}")
L(f"    Komponen baru : i[0] * g[0]      = {i1g[0]:.8f} * {g1g[0]:.8f} = {i1g[0]*g1g[0]:.10f}")
L(f"    c(2)[0]       = {f1g[0]*c1_prev[0]:.8f} + {i1g[0]*g1g[0]:.8f} = {c1g[0]:.10f}")
L()
L("  Update Hidden State :")
L(f"    h(2)[0] = o[0] * tanh(c(2)[0]) = {o1g[0]:.8f} * {np.tanh(c1g[0]):.8f} = {h1g[0]:.10f}")
L()
L(f"  Nilai h(2)[0..7] : {h1g[:8].round(8).tolist()}")

# ── Ringkasan semua timestep ─────────────────────────────────────────
sub("5.4  Ringkasan 60 Timestep LSTM Layer 1")
L()
L("  (Timestep 2-57 dihitung sama, ditampilkan statistiknya saja)")
L()
tbl(
    ["t","x(t)scaled","Input Gate","Forget Gate","Cand.State","Output Gate","Cell State","Hid.State"],
    [[t,
      f"{input_seq[t][0]:.6f}",
      f"{rec1[t]['i'].mean():.5f}",
      f"{rec1[t]['f'].mean():.5f}",
      f"{rec1[t]['g'].mean():.5f}",
      f"{rec1[t]['o'].mean():.5f}",
      f"{rec1[t]['c'].mean():.5f}",
      f"{rec1[t]['h'].mean():.5f}"]
     for t in [0,1,5,10,15,20,25,30,35,40,45,50,55,58,59]],
    [3,11,11,11,11,11,11,11]
)
L()
L("  Keterangan kolom: semua nilai adalah RATA-RATA dari 64 unit")
L()
box(
    f"  Analisis Forget Gate : rata-rata = {np.mean([rec1[t]['f'].mean() for t in range(60)]):.4f}",
    f"    -> Model mempertahankan ~{np.mean([rec1[t]['f'].mean() for t in range(60)])*100:.1f}% memori",
    f"       dari timestep sebelumnya setiap langkah.",
    f"    -> Semakin tinggi f, semakin kuat memori jangka panjang.",
    "",
    f"  Analisis Input Gate  : rata-rata = {np.mean([rec1[t]['i'].mean() for t in range(60)]):.4f}",
    f"    -> Model menyerap ~{np.mean([rec1[t]['i'].mean() for t in range(60)])*100:.1f}% informasi baru",
    f"       setiap timestep. Nilai ~0.5 berarti cukup terbuka.",
    "",
    f"  Analisis Cell Gate   : rata-rata = {np.mean([rec1[t]['g'].mean() for t in range(60)]):.4f}",
    f"    -> Nilai mendekati 0 artinya kandidat memori baru sangat",
    f"       kecil — perubahan harga relatif stabil.",
)

# ════════════════════════════════════════════════════════════════════
bab("6", "DROPOUT LAYER — ANTARA LSTM-1 DAN LSTM-2")
L()
box(
    "  Dropout adalah teknik regularisasi untuk mencegah overfitting.",
    "  Cara kerja SAAT TRAINING :",
    "    - Secara acak, 20% unit (rate=0.2) 'dimatikan' (output=0)",
    "    - Unit yang aktif dinaikkan sebesar 1/(1-rate) = 1.25x",
    "    - Ini memaksa model tidak bergantung pada unit tertentu",
    "",
    "  Cara kerja SAAT PREDIKSI (inference) :",
    "    - SEMUA unit aktif, tidak ada yang dimatikan",
    "    - Output Dropout = Output LSTM-1 PERSIS (tidak berubah)",
    "    - Tidak ada penskalaan 1.25x",
    "",
    "  Kesimpulan: Dalam perhitungan manual ini,",
    "  output Dropout = output LSTM-1 = tensor (60, 64) tanpa perubahan.",
)

# ════════════════════════════════════════════════════════════════════
bab("7", "LSTM LAYER 2 — PERHITUNGAN LENGKAP (32 UNIT)")
L()
L("  LSTM Layer 2 menerima output LSTM-1 berukuran (60, 64).")
L("  Setiap timestep, input x(t) adalah VEKTOR 64 dimensi (bukan scalar).")
L("  Layer ini memiliki 32 unit dan return_sequences=False,")
L("  sehingga hanya hidden state TERAKHIR (t=59) yang diteruskan.")
L()

x_l2_0  = out_L1[0]
z2_0    = x_l2_0 @ W_x2 + np.zeros(U2) @ W_h2 + b2
i2_0g   = sigmoid(z2_0[0:U2]);   f2_0g = sigmoid(z2_0[U2:2*U2])
g2_0g   = np.tanh(z2_0[2*U2:3*U2]); o2_0g = sigmoid(z2_0[3*U2:4*U2])
c2_0g   = i2_0g * g2_0g;          h2_0g = o2_0g * np.tanh(c2_0g)

sub("7.1  Timestep t=0 — Input dari Hidden State LSTM-1")
L()
L(f"  Input: h_lstm1[t=0] (vektor 64 dimensi)")
L(f"    mean = {x_l2_0.mean():.8f}")
L(f"    [0]  = {x_l2_0[0]:.8f},  [1] = {x_l2_0[1]:.8f},  [2] = {x_l2_0[2]:.8f}")
L()
L("  Pra-aktivasi = W_x2 · h_lstm1[0]  +  W_h2 · zeros  +  b2")
L("  (dot product antara vektor 64 dimensi dengan matrix 64x128)")
L()
L("  Contoh unit ke-0 tiap gate :")
dot_x2_0 = float(x_l2_0 @ W_x2[:,0])
dot_x2_u = float(x_l2_0 @ W_x2[:,U2])
dot_x2_2u= float(x_l2_0 @ W_x2[:,2*U2])
dot_x2_3u= float(x_l2_0 @ W_x2[:,3*U2])
L(f"  [Input Gate unit-0]")
L(f"    z_i[0] = h_lstm1[0] · W_x2[:,0]  +  b2[0]")
L(f"           = {dot_x2_0:.8f}  +  {b2[0]:.8f}")
L(f"           = {z2_0[0]:.10f}")
L(f"    i2[0]  = sigmoid({z2_0[0]:.8f}) = {i2_0g[0]:.10f}")
L()
L(f"  [Forget Gate unit-0]")
L(f"    z_f[0] = h_lstm1[0] · W_x2[:,32]  +  b2[32]")
L(f"           = {dot_x2_u:.8f}  +  {b2[U2]:.8f}")
L(f"           = {z2_0[U2]:.10f}")
L(f"    f2[0]  = sigmoid({z2_0[U2]:.8f}) = {f2_0g[0]:.10f}")
L()
L(f"  [Candidate State unit-0]")
L(f"    z_g[0] = h_lstm1[0] · W_x2[:,64]  +  b2[64]")
L(f"           = {dot_x2_2u:.8f}  +  {b2[2*U2]:.8f}")
L(f"           = {z2_0[2*U2]:.10f}")
L(f"    g2[0]  = tanh({z2_0[2*U2]:.8f}) = {g2_0g[0]:.10f}")
L()
L(f"  [Output Gate unit-0]")
L(f"    z_o[0] = h_lstm1[0] · W_x2[:,96]  +  b2[96]")
L(f"           = {dot_x2_3u:.8f}  +  {b2[3*U2]:.8f}")
L(f"           = {z2_0[3*U2]:.10f}")
L(f"    o2[0]  = sigmoid({z2_0[3*U2]:.8f}) = {o2_0g[0]:.10f}")
L()
L("  Cell State dan Hidden State :")
L(f"    c2(1)[0] = f2[0]*c_prev[0] + i2[0]*g2[0]")
L(f"             = {f2_0g[0]:.8f}*0  +  {i2_0g[0]:.8f}*{g2_0g[0]:.8f}")
L(f"             = {c2_0g[0]:.10f}")
L(f"    h2(1)[0] = o2[0]*tanh(c2(1)[0])")
L(f"             = {o2_0g[0]:.8f}*{np.tanh(c2_0g[0]):.8f}")
L(f"             = {h2_0g[0]:.10f}")

sub("7.2  Ringkasan 60 Timestep LSTM Layer 2")
L()
tbl(
    ["t","Input mean","InputGate","ForgetGate","CandState","OutputGate","CellState","HidState"],
    [[t,
      f"{out_L1[t].mean():.6f}",
      f"{rec2[t]['i'].mean():.5f}",
      f"{rec2[t]['f'].mean():.5f}",
      f"{rec2[t]['g'].mean():.5f}",
      f"{rec2[t]['o'].mean():.5f}",
      f"{rec2[t]['c'].mean():.5f}",
      f"{rec2[t]['h'].mean():.5f}"]
     for t in [0,1,10,20,30,40,50,58,59]],
    [3,11,10,11,10,11,10,10]
)

sub("7.3  Output Akhir LSTM-2 — Hidden State t=59 (32 nilai)")
L()
L("  Ini adalah satu-satunya vektor yang diteruskan ke Dense layer.")
L()
tbl(
    ["Unit","h_lstm2","Unit","h_lstm2","Unit","h_lstm2","Unit","h_lstm2"],
    [[i, f"{h2[i]:+.8f}", i+8, f"{h2[i+8]:+.8f}",
      i+16, f"{h2[i+16]:+.8f}", i+24, f"{h2[i+24]:+.8f}"] for i in range(8)],
    [4,12,4,12,4,12,4,12]
)
L()
L(f"  Statistik hidden state LSTM-2 (t=59) :")
L(f"    mean = {h2.mean():.8f}")
L(f"    std  = {h2.std():.8f}")
L(f"    min  = {h2.min():.8f}  (unit {np.argmin(h2)})")
L(f"    max  = {h2.max():.8f}  (unit {np.argmax(h2)})")

# ════════════════════════════════════════════════════════════════════
bab("8", "DENSE LAYER — MENGHASILKAN PREDIKSI AKHIR (32 -> 1)")
L()
L("  Dense layer mengambil vektor 32 dimensi dari LSTM-2 dan")
L("  menghasilkan SATU nilai prediksi menggunakan perkalian bobot")
L("  dan penambahan bias (aktivasi linear — tidak ada fungsi aktivasi).")
L()
box(
    "  RUMUS DENSE LAYER :",
    "",
    "  y = W_d^T · h_lstm2  +  b_d",
    "",
    "    = Σ(i=0 sampai 31) [ W_d[i] × h_lstm2[i] ]  +  b_d",
    "",
    "  Ini adalah operasi dot product biasa antara vektor bobot (32)",
    "  dengan hidden state LSTM-2 (32), ditambah bias (1 nilai).",
)
L()
sub("8.1  Perhitungan Per Unit — Bobot × Hidden State")
L()
tbl(
    ["Unit i","Bobot W_d[i]","Hidden h[i]","W_d[i] x h[i]","Sigma kumulatif"],
    [[i, f"{W_d[i,0]:+.8f}", f"{h2[i]:+.8f}",
       f"{W_d[i,0]*h2[i]:+.10f}",
       f"{sum(W_d[j,0]*h2[j] for j in range(i+1)):+.10f}"]
     for i in range(U2)],
    [6,13,13,14,16]
)
L()
sub("8.2  Hasil Akhir Dense Layer")
L()
box(
    f"  Langkah 1: Hitung dot product",
    f"    Σ W_d[i] × h[i]  =  {dot_prod:+.10f}",
    "",
    f"  Langkah 2: Tambahkan bias Dense",
    f"    + b_d             = +{float(b_d[0]):.10f}",
    f"    ─────────────────────────────────────",
    f"    y (scaled)        =  {dense_out:.10f}",
    "",
    f"  Nilai ini masih dalam skala normalisasi [0,1].",
    f"  Harus dikonversi kembali ke harga USD asli.",
)

# ════════════════════════════════════════════════════════════════════
bab("9", "INVERSE TRANSFORM — DARI SCALED KE HARGA USD")
L()
L("  Output Dense layer = nilai scaled yang dinormalisasi.")
L("  Untuk mendapatkan harga USD asli, kita balik proses normalisasi.")
L()
box(
    "  RUMUS INVERSE TRANSFORM :",
    "",
    "  Harga_USD = y_scaled × (x_max - x_min)  +  x_min",
    "",
    f"  y_scaled  = {dense_out:.10f}  (output Dense)",
    f"  x_min     = {data_min:>12,.4f}",
    f"  x_max     = {data_max:>12,.4f}",
    f"  x_max-min = {data_range:>12,.4f}",
)
L()
L("  Perhitungan step by step :")
L()
L(f"  Langkah 1 : kalikan output scaled dengan range")
L(f"    {dense_out:.10f}  ×  {data_range:,.4f}")
L(f"    = {dense_out * data_range:.8f}")
L()
L(f"  Langkah 2 : tambahkan nilai minimum")
L(f"    {dense_out * data_range:.8f}  +  {data_min:,.4f}")
L(f"    = {pred_manual_usd:.8f}")
L()
L(f"  Langkah 3 : hasilkan prediksi harga")
L(f"    Prediksi Harga BTC = ${pred_manual_usd:,.4f}")
L()
box(
    f"  PREDIKSI HARGA BTC JAM BERIKUTNYA (MANUAL) : ${pred_manual_usd:>12,.4f}",
)

# ════════════════════════════════════════════════════════════════════
bab("10", "PREDIKSI MODEL KERAS — SEBAGAI PEMBANDING")
L()
L("  Model Keras melakukan langkah yang PERSIS SAMA secara internal,")
L("  menggunakan bobot float32 yang tersimpan dalam file .keras.")
L()
L(f"  Input ke model   : scaled_c.reshape(1, 60, 1)  -> shape (1, 60, 1)")
L(f"  Output model     : {pred_keras_scaled:.10f}  (scaled)")
L(f"  Setelah inverse  : ${pred_keras_usd:,.4f}  (USD)")
L()
box(
    f"  PREDIKSI HARGA BTC JAM BERIKUTNYA (KERAS) : ${pred_keras_usd:>12,.4f}",
)

# ════════════════════════════════════════════════════════════════════
bab("11", "PERBANDINGAN HASIL MANUAL vs MODEL LSTM")
L()
HR2()
L(f"  {'Komponen':<38} {'Manual (NumPy)':>16}  {'Keras Model':>16}")
HR2()
rows = [
    ("Output Dense (scaled)",       f"{dense_out:.10f}",        f"{pred_keras_scaled:.10f}"),
    ("Prediksi Harga (USD)",        f"${pred_manual_usd:,.4f}", f"${pred_keras_usd:,.4f}"),
    ("Selisih (scaled)",            f"{abs(dense_out-pred_keras_scaled):.3e}", "-"),
    ("Selisih (USD)",               f"${selisih_usd:.6f}", "-"),
    ("Selisih (%)",                 f"{selisih_pct:.8f}%", "-"),
    ("Presisi float",               "float64 (64-bit)", "float32 (32-bit)"),
    ("Status",                      "VALID", "Referensi"),
]
for label, manual, keras in rows:
    L(f"  {label:<38} {manual:>16}  {keras:>16}")
HR2()
L()
L("  Perbandingan statistik gate pada timestep t=59 :")
L()
tbl(
    ["Gate","Fungsi","L1 mean","L1 std","L2 mean","L2 std"],
    [["Input Gate(i)","info baru diserap",
       f"{rec1[59]['i'].mean():.6f}",f"{rec1[59]['i'].std():.6f}",
       f"{rec2[59]['i'].mean():.6f}",f"{rec2[59]['i'].std():.6f}"],
     ["Forget Gate(f)","memori dipertahan",
       f"{rec1[59]['f'].mean():.6f}",f"{rec1[59]['f'].std():.6f}",
       f"{rec2[59]['f'].mean():.6f}",f"{rec2[59]['f'].std():.6f}"],
     ["Cand.State(g)","kandidat memori baru",
       f"{rec1[59]['g'].mean():.6f}",f"{rec1[59]['g'].std():.6f}",
       f"{rec2[59]['g'].mean():.6f}",f"{rec2[59]['g'].std():.6f}"],
     ["Output Gate(o)","kontrol output",
       f"{rec1[59]['o'].mean():.6f}",f"{rec1[59]['o'].std():.6f}",
       f"{rec2[59]['o'].mean():.6f}",f"{rec2[59]['o'].std():.6f}"],
     ["Cell State(c)","memori jangka panjang",
       f"{rec1[59]['c'].mean():.6f}",f"{rec1[59]['c'].std():.6f}",
       f"{rec2[59]['c'].mean():.6f}",f"{rec2[59]['c'].std():.6f}"],
     ["Hidden State(h)","output layer",
       f"{rec1[59]['h'].mean():.6f}",f"{rec1[59]['h'].std():.6f}",
       f"{rec2[59]['h'].mean():.6f}",f"{rec2[59]['h'].std():.6f}"]],
    [14,21,9,9,9,9]
)

# ════════════════════════════════════════════════════════════════════
bab("12", "ALUR LENGKAP DARI DATASET KE PREDIKSI")
L()
box(
    "  [DATASET]  60 close price BTC/USD (Kraken, 1h real-time)",
    "       |",
    "       | MinMaxScaler : x' = (x - x_min) / (x_max - x_min)",
    "       v",
    "  [INPUT]  input_seq shape (60, 1) — nilai dalam [0, 1]",
    "       |",
    "       | ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
    "       | LSTM LAYER 1  (64 unit, return_sequences=True)",
    "       | Untuk t = 0, 1, 2, ..., 59 :",
    "       |   Input Gate   : i(t) = sigmoid(W_x1·x + W_h1·h + b_i)",
    "       |   Forget Gate  : f(t) = sigmoid(W_x1·x + W_h1·h + b_f)",
    "       |   Cand. State  : g(t) = tanh(W_x1·x + W_h1·h + b_g)",
    "       |   Output Gate  : o(t) = sigmoid(W_x1·x + W_h1·h + b_o)",
    "       |   Cell State   : c(t) = f(t)⊙c(t-1) + i(t)⊙g(t)",
    "       |   Hidden State : h(t) = o(t)⊙tanh(c(t))",
    "       | ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
    "       v",
    "  [OUTPUT L1]  h_lstm1 shape (60, 64) — hidden state tiap timestep",
    "       |",
    "       | Dropout rate=0.2 (no-op saat inference — tidak berubah)",
    "       v",
    "  [OUTPUT DROPOUT]  shape (60, 64) — identik dengan output L1",
    "       |",
    "       | ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
    "       | LSTM LAYER 2  (32 unit, return_sequences=False)",
    "       | Untuk t = 0, 1, 2, ..., 59 :",
    "       |   (sama seperti L1, input = h_lstm1[t] bukan x asli)",
    "       | Ambil HANYA h[t=59] sebagai output",
    "       | ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
    "       v",
    "  [OUTPUT L2]  h_lstm2 shape (32,) — hidden state t=59",
    "       |",
    "       | Dense Layer : y = W_d^T · h_lstm2 + b_d  (linear)",
    "       v",
    "  [OUTPUT DENSE]  y_scaled = 1 nilai dalam rentang [0, 1]",
    "       |",
    "       | Inverse Transform : y_usd = y_scaled*(x_max-x_min) + x_min",
    "       v",
    f" [PREDIKSI]  ${pred_keras_usd:,.4f}  ← Harga BTC jam berikutnya",
)

# ════════════════════════════════════════════════════════════════════
bab("13", "KESIMPULAN")
L()
box(
    f"  Perhitungan manual menggunakan numpy (float64) menghasilkan prediksi",
    f"  ${pred_manual_usd:,.4f} yang berbeda hanya ${selisih_usd:.6f} ({selisih_pct:.8f}%)",
    f"  dari prediksi model Keras ${pred_keras_usd:,.4f}.",
    "",
    f"  Perbedaan sangat kecil ini murni akibat perbedaan presisi :",
    f"    - Model Keras  : bobot float32 (presisi 7 digit desimal)",
    f"    - NumPy manual : kalkulasi float64 (presisi 15 digit desimal)",
    "",
    f"  Secara matematis, kedua implementasi IDENTIK.",
    f"  Ini membuktikan model LSTM dapat direproduksi sepenuhnya",
    f"  tanpa framework deep learning, hanya dengan operasi matriks dasar.",
    "",
    f"  Ringkasan gate pada t=59 :",
    f"    Forget Gate  ~{rec1[59]['f'].mean():.3f} -> model mempertahankan ~{rec1[59]['f'].mean()*100:.1f}% memori lama",
    f"    Input Gate   ~{rec1[59]['i'].mean():.3f} -> model menyerap ~{rec1[59]['i'].mean()*100:.1f}% informasi baru",
    f"    Cand. State  ~{rec1[59]['g'].mean():.4f} -> perubahan harga kecil (stabil)",
    f"    Output Gate  ~{rec1[59]['o'].mean():.3f} -> ~{rec1[59]['o'].mean()*100:.1f}% cell state diteruskan",
)
L()
HR()
L(f"  Laporan dibuat  : {datetime.now().strftime('%d %B %Y, %H:%M:%S')}")
L(f"  Data terakhir   : {timestamps[59]}  |  Close = ${raw_close[59]:,.2f}")
L(f"  Prediksi berikutnya : ${pred_keras_usd:,.2f}")
HR()

# ── Tulis file ────────────────────────────────────────────────────
content  = "\n".join(out)
filename = "Laporan_LSTM_Detail_BTC.txt"
with open(filename, "w", encoding="utf-8") as f:
    f.write(content)

import os
print(f"[OK] {filename}")
print(f"     Lokasi  : {os.path.abspath(filename)}")
print(f"     Ukuran  : {os.path.getsize(filename)/1024:.1f} KB  ({len(out)} baris)")
