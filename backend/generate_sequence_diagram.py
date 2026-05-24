"""
Sequence Diagram — Alur Prediksi LSTM BTC/USD
Dari dataset hingga hasil prediksi, divisualisasikan
sebagai sequence diagram profesional.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.patheffects as pe
import numpy as np
import joblib, ccxt, pandas as pd
from datetime import datetime
from tensorflow.keras.models import load_model

# ── Ambil data nyata ────────────────────────────────────────────────
model  = load_model("bitcoin_price_prediction_model.keras")
scaler = joblib.load("scaler.pkl")
exchange = ccxt.kraken({"enableRateLimit": True})
ohlcv    = exchange.fetch_ohlcv("BTC/USD", "1h", limit=70)
df = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
raw_close  = df["close"].values[-61:-1]
data_min   = float(scaler.data_min_[0])
data_max   = float(scaler.data_max_[0])
scaled_c   = scaler.transform(raw_close.reshape(-1,1)).flatten()

sigmoid = lambda x: 1/(1+np.exp(-np.clip(x,-500,500)))
W_x1,W_h1,b1 = [w.astype(np.float64) for w in model.layers[0].get_weights()]
W_x2,W_h2,b2 = [w.astype(np.float64) for w in model.layers[2].get_weights()]
W_d, b_d     = [w.astype(np.float64) for w in model.layers[3].get_weights()]

def lstm_fwd(x,h,c,Wx,Wh,b,u):
    z=x@Wx+h@Wh+b
    i=sigmoid(z[:u]); f=sigmoid(z[u:2*u])
    g=np.tanh(z[2*u:3*u]); o=sigmoid(z[3*u:4*u])
    c2=f*c+i*g; h2=o*np.tanh(c2)
    return h2,c2,i,f,g,o

h1=np.zeros(64); c1=np.zeros(64); recs1=[]
for t in range(60):
    h1,c1,i1,f1,g1,o1 = lstm_fwd(scaled_c[t:t+1],h1,c1,W_x1,W_h1,b1,64)
    recs1.append({"i":i1.mean(),"f":f1.mean(),"g":g1.mean(),"o":o1.mean(),
                  "c":c1.mean(),"h":h1.mean()})
out_l1=h1.copy()

h2=np.zeros(32); c2=np.zeros(32); recs2=[]
all_h1=[]
h1r=np.zeros(64); c1r=np.zeros(64)
for t in range(60):
    h1r,c1r,_,_,_,_ = lstm_fwd(scaled_c[t:t+1],h1r,c1r,W_x1,W_h1,b1,64)
    all_h1.append(h1r.copy())

for t in range(60):
    h2,c2,i2,f2,g2,o2 = lstm_fwd(all_h1[t],h2,c2,W_x2,W_h2,b2,32)
    recs2.append({"i":i2.mean(),"f":f2.mean(),"g":g2.mean(),"o":o2.mean(),
                  "c":c2.mean(),"h":h2.mean()})

dense_out  = float(h2@W_d.flatten()) + float(b_d[0])
pred_usd   = dense_out*(data_max-data_min)+data_min
keras_pred = float(scaler.inverse_transform(
    [[float(model.predict(scaled_c.reshape(1,60,1),verbose=0)[0][0])]])[0][0])

# ════════════════════════════════════════════════════════════════════
# WARNA TEMA
# ════════════════════════════════════════════════════════════════════
BG        = "#0b0e11"
CARD      = "#151924"
BORDER    = "#2a2e39"
BLUE      = "#2962ff"
ORANGE    = "#f7931a"
GREEN     = "#089981"
RED       = "#f23645"
YELLOW    = "#ffd600"
PURPLE    = "#9c27b0"
CYAN      = "#00bcd4"
PINK      = "#e91e63"
WHITE     = "#ffffff"
MUTED     = "#787b86"
TEXT      = "#d1d4dc"

# ════════════════════════════════════════════════════════════════════
# DIAGRAM 1 — SEQUENCE DIAGRAM UTAMA
# ════════════════════════════════════════════════════════════════════
fig_w, fig_h = 22, 28
fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=BG)
ax.set_facecolor(BG)
ax.set_xlim(0, fig_w)
ax.set_ylim(0, fig_h)
ax.axis("off")

# ── Aktor / Lifeline ────────────────────────────────────────────────
actors = [
    ("User /\nClient",   1.2,  ORANGE),
    ("Kraken\nAPI",      3.4,  CYAN),
    ("MinMax\nScaler",   5.6,  YELLOW),
    ("LSTM\nLayer 1",    8.2,  BLUE),
    ("Dropout\nLayer",   11.0, PURPLE),
    ("LSTM\nLayer 2",    13.6, GREEN),
    ("Dense\nLayer",     16.4, PINK),
    ("Prediksi\nOutput", 19.0, ORANGE),
]

BOX_W  = 1.55
BOX_H  = 0.72
TOP_Y  = 26.8
BOT_Y  = 0.6

# Gambar kotak aktor
for name, x, color in actors:
    # Box atas
    bbox = FancyBboxPatch((x - BOX_W/2, TOP_Y - BOX_H/2), BOX_W, BOX_H,
                           boxstyle="round,pad=0.06", linewidth=1.5,
                           edgecolor=color, facecolor=CARD, zorder=4)
    ax.add_patch(bbox)
    ax.text(x, TOP_Y, name, ha="center", va="center", fontsize=7.5,
            color=color, fontweight="bold", zorder=5, linespacing=1.3)
    # Lifeline
    ax.plot([x, x], [TOP_Y - BOX_H/2, BOT_Y + BOX_H/2],
            color=color, linewidth=0.7, linestyle="--", alpha=0.35, zorder=1)
    # Box bawah
    bbox2 = FancyBboxPatch((x - BOX_W/2, BOT_Y - BOX_H/2), BOX_W, BOX_H,
                            boxstyle="round,pad=0.06", linewidth=1.5,
                            edgecolor=color, facecolor=CARD, zorder=4)
    ax.add_patch(bbox2)
    ax.text(x, BOT_Y, name, ha="center", va="center", fontsize=7.5,
            color=color, fontweight="bold", zorder=5, linespacing=1.3)

# ── Helper: gambar panah pesan ───────────────────────────────────────
def arrow(ax, x1, x2, y, label, color=TEXT, label_color=None, style="->",
          dashed=False, detail="", detail_color=MUTED, bold=False):
    lc = label_color or color
    lw = 1.8 if bold else 1.3
    ls = "--" if dashed else "-"
    dx = x2 - x1
    # Panah
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                 arrowprops=dict(
                     arrowstyle="->" if not dashed else "->",
                     color=color, lw=lw,
                     linestyle=ls,
                     connectionstyle="arc3,rad=0.0"
                 ), zorder=3)
    # Label pesan
    mx = (x1 + x2) / 2
    off_y = 0.13
    fw = "bold" if bold else "normal"
    ax.text(mx, y + off_y, label, ha="center", va="bottom",
            fontsize=7.2, color=lc, fontweight=fw, zorder=4,
            bbox=dict(boxstyle="round,pad=0.12", facecolor=BG,
                      edgecolor="none", alpha=0.85))
    if detail:
        ax.text(mx, y - 0.15, detail, ha="center", va="top",
                fontsize=6.2, color=detail_color, style="italic", zorder=4)

def activation_box(ax, x, y, h, title, lines, color, width=1.9):
    rect = FancyBboxPatch((x - width/2, y - h/2), width, h,
                           boxstyle="round,pad=0.05", linewidth=1.2,
                           edgecolor=color, facecolor=CARD, zorder=3, alpha=0.92)
    ax.add_patch(rect)
    ax.text(x, y + h/2 - 0.14, title, ha="center", va="top",
            fontsize=7.0, color=color, fontweight="bold", zorder=4)
    for i, ln in enumerate(lines):
        ax.text(x, y + h/2 - 0.34 - i*0.165, ln, ha="center", va="top",
                fontsize=5.8, color=TEXT, zorder=4, family="monospace")

def divider(ax, y, label=""):
    ax.axhline(y, color=BORDER, linewidth=0.6, linestyle=":", alpha=0.7, zorder=0)
    if label:
        ax.text(0.15, y + 0.06, label, fontsize=6, color=MUTED, va="bottom", zorder=2)

# ── Judul ────────────────────────────────────────────────────────────
ax.text(fig_w/2, fig_h - 0.45, "SEQUENCE DIAGRAM — PREDIKSI HARGA BTC/USD DENGAN LSTM",
        ha="center", va="top", fontsize=15, color=WHITE, fontweight="bold", zorder=5)
ax.text(fig_w/2, fig_h - 0.92,
        f"Real-time data Kraken  |  Arsitektur: LSTM(64)→Dropout→LSTM(32)→Dense(1)  |  {datetime.now().strftime('%d %B %Y')}",
        ha="center", va="top", fontsize=8.5, color=MUTED, zorder=5)

# ── FASE 1: Request Data ─────────────────────────────────────────────
divider(ax, 26.0, "FASE 1 — PERMINTAAN DATA")
arrow(ax, 1.2, 3.4, 25.65, "1. fetch_ohlcv('BTC/USD', '1h', limit=60)",
      color=CYAN, bold=True)
arrow(ax, 3.4, 1.2, 25.0, "2. Return 60 candle OHLCV",
      color=CYAN, dashed=True,
      detail=f"close[-1] = ${raw_close[-1]:,.2f}  |  range: {df['waktu'].values[-61] if 'waktu' in df.columns else '...'}",
      detail_color=CYAN)

# Box data mentah
activation_box(ax, 3.4, 24.35, 0.55, "RAW DATA",
    [f"60 close price USD",
     f"${raw_close[0]:,.2f} ... ${raw_close[-1]:,.2f}"],
    CYAN, width=2.1)

# ── FASE 2: Normalisasi ──────────────────────────────────────────────
divider(ax, 23.85, "FASE 2 — NORMALISASI (MinMaxScaler)")
arrow(ax, 1.2, 5.6, 23.5, "3. transform(close_prices)",
      color=YELLOW, bold=True)
activation_box(ax, 5.6, 22.9, 0.82, "MinMaxScaler",
    [f"x' = (x - {data_min:,.0f}) / {data_max-data_min:,.0f}",
     f"x[0]  = {scaled_c[0]:.6f}",
     f"x[59] = {scaled_c[59]:.6f}",
     f"output shape: (60, 1)"],
    YELLOW, width=2.2)
arrow(ax, 5.6, 1.2, 22.2, "4. scaled_input (60,1)  range [0,1]",
      color=YELLOW, dashed=True,
      detail=f"nilai min={scaled_c.min():.4f}  max={scaled_c.max():.4f}  mean={scaled_c.mean():.4f}",
      detail_color=YELLOW)
arrow(ax, 1.2, 8.2, 21.55, "5. Kirim scaled_input (60,1) ke LSTM-1",
      color=BLUE, bold=True)

# ── FASE 3: LSTM Layer 1 ─────────────────────────────────────────────
divider(ax, 21.2, "FASE 3 — LSTM LAYER 1  (64 unit, 60 timestep)")
activation_box(ax, 8.2, 19.95, 2.4, "LSTM Layer 1  [Loop t=0..59]",
    ["Bobot: W_x1(1,256)  W_h1(64,256)  b1(256)",
     "─────────────────────────────────────────",
     f"Forget Gate  f(t) = σ(W_xf·x + W_hf·h + b_f)",
     f"  f mean t=0: {recs1[0]['f']:.5f}  t=59: {recs1[59]['f']:.5f}",
     f"Input Gate   i(t) = σ(W_xi·x + W_hi·h + b_i)",
     f"  i mean t=0: {recs1[0]['i']:.5f}  t=59: {recs1[59]['i']:.5f}",
     f"Cand.State   g(t) = tanh(W_xg·x + W_hg·h + b_g)",
     f"  g mean t=0: {recs1[0]['g']:.5f}  t=59: {recs1[59]['g']:.5f}",
     f"Cell State   c(t) = f(t)⊙c(t-1) + i(t)⊙g(t)",
     f"  c mean t=0: {recs1[0]['c']:.5f}  t=59: {recs1[59]['c']:.5f}",
     f"Output Gate  o(t) = σ(W_xo·x + W_ho·h + b_o)",
     f"  o mean t=0: {recs1[0]['o']:.5f}  t=59: {recs1[59]['o']:.5f}",
     f"Hidden State h(t) = o(t)⊙tanh(c(t))",
     f"  h mean t=0: {recs1[0]['h']:.5f}  t=59: {recs1[59]['h']:.5f}"],
    BLUE, width=3.2)

arrow(ax, 8.2, 11.0, 18.5, "6. output h_lstm1 shape (60, 64)",
      color=BLUE, dashed=True,
      detail="return_sequences=True — simpan h setiap timestep",
      detail_color=BLUE)

# ── FASE 4: Dropout ──────────────────────────────────────────────────
divider(ax, 18.15, "FASE 4 — DROPOUT LAYER")
activation_box(ax, 11.0, 17.55, 0.72, "Dropout (rate=0.2)",
    ["Inference mode → NO-OP",
     "Output = Input (tidak berubah)"],
    PURPLE, width=2.2)
arrow(ax, 11.0, 13.6, 17.0, "7. output (60,64) — identik",
      color=PURPLE, dashed=True,
      detail="Dropout hanya aktif saat training, bukan saat predict()",
      detail_color=PURPLE)

# ── FASE 5: LSTM Layer 2 ─────────────────────────────────────────────
divider(ax, 16.65, "FASE 5 — LSTM LAYER 2  (32 unit, ambil h terakhir)")
activation_box(ax, 13.6, 15.3, 2.45, "LSTM Layer 2  [Loop t=0..59]",
    ["Bobot: W_x2(64,128)  W_h2(32,128)  b2(128)",
     "─────────────────────────────────────────",
     f"Forget Gate  f2(t) = σ(W_x2f·h_L1 + W_h2f·h + b_f2)",
     f"  f mean t=0: {recs2[0]['f']:.5f}  t=59: {recs2[59]['f']:.5f}",
     f"Input Gate   i2(t) = σ(W_x2i·h_L1 + W_h2i·h + b_i2)",
     f"  i mean t=0: {recs2[0]['i']:.5f}  t=59: {recs2[59]['i']:.5f}",
     f"Cand.State   g2(t) = tanh(W_x2g·h_L1 + W_h2g·h + b_g2)",
     f"  g mean t=0: {recs2[0]['g']:.5f}  t=59: {recs2[59]['g']:.5f}",
     f"Cell State   c2(t) = f2(t)⊙c2(t-1) + i2(t)⊙g2(t)",
     f"  c mean t=0: {recs2[0]['c']:.5f}  t=59: {recs2[59]['c']:.5f}",
     f"Output Gate  o2(t) = σ(W_x2o·h_L1 + W_h2o·h + b_o2)",
     f"  o mean t=0: {recs2[0]['o']:.5f}  t=59: {recs2[59]['o']:.5f}",
     f"Hidden State h2(t) = o2(t)⊙tanh(c2(t))",
     f"  h mean t=59: {recs2[59]['h']:.5f}  (HANYA ini yang disimpan)"],
    GREEN, width=3.2)

arrow(ax, 13.6, 16.4, 14.3, "8. output h_lstm2[t=59] shape (32,)",
      color=GREEN, dashed=True,
      detail="return_sequences=False — hanya hidden state timestep terakhir",
      detail_color=GREEN)

# ── FASE 6: Dense Layer ──────────────────────────────────────────────
divider(ax, 13.95, "FASE 6 — DENSE LAYER  (32→1, aktivasi linear)")
activation_box(ax, 16.4, 13.2, 0.9, "Dense Layer",
    [f"y = W_d^T · h_lstm2 + b_d",
     f"y = dot({float(h2@W_d.flatten()):.6f}) + {float(b_d[0]):.6f}",
     f"y_scaled = {dense_out:.8f}"],
    PINK, width=2.6)
arrow(ax, 16.4, 19.0, 12.6, "9. y_scaled = {:.8f}".format(dense_out),
      color=PINK, dashed=True,
      detail="nilai masih dalam skala normalisasi [0,1]",
      detail_color=PINK)

# ── FASE 7: Inverse Transform ────────────────────────────────────────
divider(ax, 12.25, "FASE 7 — INVERSE TRANSFORM & OUTPUT")
activation_box(ax, 19.0, 11.35, 1.1, "Inverse Transform",
    [f"y_usd = y_scaled × (x_max - x_min) + x_min",
     f"      = {dense_out:.6f} × {data_max-data_min:,.2f}",
     f"      + {data_min:,.2f}",
     f"      = ${pred_usd:,.4f}"],
    ORANGE, width=2.6)

# Kirim ke user
arrow(ax, 19.0, 1.2, 10.5, "10. Prediksi harga BTC = ${:,.2f}".format(keras_pred),
      color=ORANGE, bold=True,
      detail=f"Selisih manual vs Keras: ${abs(pred_usd-keras_pred):.4f}  ({abs(pred_usd-keras_pred)/keras_pred*100:.7f}%)",
      detail_color=GREEN)

# ── Kotak hasil akhir ────────────────────────────────────────────────
result_box = FancyBboxPatch((0.5, 9.4), 21, 0.72,
    boxstyle="round,pad=0.1", linewidth=2,
    edgecolor=GREEN, facecolor="#0d2b0d", zorder=4)
ax.add_patch(result_box)
ax.text(11, 9.77, f"HASIL PREDIKSI : ${keras_pred:,.2f}  (Model Keras)   vs   ${pred_usd:,.2f}  (Manual NumPy)",
        ha="center", va="center", fontsize=11.5, color=GREEN,
        fontweight="bold", zorder=5)

# ── Legend Fase ──────────────────────────────────────────────────────
legend_y = 9.05
legend_items = [
    ("FASE 1: Fetch Data",       CYAN),
    ("FASE 2: Normalisasi",      YELLOW),
    ("FASE 3: LSTM Layer 1",     BLUE),
    ("FASE 4: Dropout",          PURPLE),
    ("FASE 5: LSTM Layer 2",     GREEN),
    ("FASE 6: Dense Layer",      PINK),
    ("FASE 7: Output",           ORANGE),
]
for i, (label, color) in enumerate(legend_items):
    lx = 0.5 + i * 3.05
    ax.plot([lx, lx+0.35], [legend_y, legend_y],
            color=color, linewidth=2.5, solid_capstyle="round")
    ax.text(lx+0.5, legend_y, label, va="center", fontsize=7,
            color=color, fontweight="bold")

# ── Keterangan nomor urut ─────────────────────────────────────────────
steps_y = 8.55
steps = [
    "① Req Data", "② OHLCV", "③ Normalize",
    "④ scaled", "⑤ LSTM-1", "⑥ h(60,64)",
    "⑦ Dropout", "⑧ h(32,)", "⑨ y_scaled", "⑩ Prediksi"
]
ax.text(0.5, steps_y + 0.3, "Urutan pesan:", fontsize=7.5, color=MUTED, va="bottom")
for i, s in enumerate(steps):
    ax.text(0.5 + i*2.15, steps_y, s, fontsize=7, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.1", facecolor=CARD,
                      edgecolor=BORDER, linewidth=0.7))

# ── Footer ────────────────────────────────────────────────────────────
ax.plot([0.3, fig_w-0.3], [8.05, 8.05], color=BORDER, linewidth=0.8)
ax.text(fig_w/2, 7.82,
        f"Sequence Diagram — LSTM BTC/USD Prediction  |  "
        f"Data: Kraken real-time  |  {datetime.now().strftime('%d %B %Y %H:%M')}",
        ha="center", va="center", fontsize=7.5, color=MUTED)

plt.tight_layout(pad=0.3)
fig.savefig("sequence_diagram_lstm.png", dpi=160, bbox_inches="tight",
            facecolor=BG, edgecolor="none")
plt.close(fig)
print("[1/2] sequence_diagram_lstm.png  — selesai")

# ════════════════════════════════════════════════════════════════════
# DIAGRAM 2 — INTERNAL LSTM CELL SEQUENCE (1 TIMESTEP)
# ════════════════════════════════════════════════════════════════════
fig2, ax2 = plt.subplots(figsize=(22, 16), facecolor=BG)
ax2.set_facecolor(BG)
ax2.set_xlim(0, 22); ax2.set_ylim(0, 16)
ax2.axis("off")

ax2.text(11, 15.55, "SEQUENCE DIAGRAM — INTERNAL LSTM CELL (SATU TIMESTEP)",
         ha="center", va="top", fontsize=14, color=WHITE, fontweight="bold")
ax2.text(11, 15.05,
         f"Menampilkan alur data dalam 1 sel LSTM Layer 1 pada timestep t=0  |  x(0)={scaled_c[0]:.6f}  (${raw_close[0]:,.2f})",
         ha="center", va="top", fontsize=8.5, color=MUTED)

# Aktor internal
actors2 = [
    ("Input\nx(t)",     1.4,  YELLOW),
    ("h(t-1)\nPrev",    3.5,  BLUE),
    ("c(t-1)\nPrev",    5.6,  CYAN),
    ("Forget\nGate",    7.7,  RED),
    ("Input\nGate",     9.8,  GREEN),
    ("Cand.\nState",    11.9, ORANGE),
    ("Cell\nState",     14.0, CYAN),
    ("Output\nGate",    16.1, PURPLE),
    ("Hidden\nState",   18.2, BLUE),
    ("h(t)\nOutput",    20.3, WHITE),
]

TOP2 = 14.4; BOT2 = 0.8
for name, x, color in actors2:
    for yy in [TOP2, BOT2]:
        bbox = FancyBboxPatch((x-0.72, yy-0.32), 1.44, 0.64,
                               boxstyle="round,pad=0.05", linewidth=1.3,
                               edgecolor=color, facecolor=CARD, zorder=4)
        ax2.add_patch(bbox)
        ax2.text(x, yy, name, ha="center", va="center", fontsize=7,
                 color=color, fontweight="bold", zorder=5, linespacing=1.3)
    ax2.plot([x,x], [TOP2-0.32, BOT2+0.32], color=color,
             linewidth=0.6, linestyle="--", alpha=0.3, zorder=1)

def arrow2(x1, x2, y, label, color=TEXT, detail="", dashed=False, bold=False):
    ls = "--" if dashed else "-"
    lw = 1.8 if bold else 1.3
    ax2.annotate("", xy=(x2,y), xytext=(x1,y),
                 arrowprops=dict(arrowstyle="->", color=color,
                                 lw=lw, linestyle=ls))
    ax2.text((x1+x2)/2, y+0.1, label, ha="center", va="bottom",
             fontsize=7, color=color, fontweight="bold" if bold else "normal",
             bbox=dict(boxstyle="round,pad=0.1", facecolor=BG,
                       edgecolor="none", alpha=0.85), zorder=4)
    if detail:
        ax2.text((x1+x2)/2, y-0.12, detail, ha="center", va="top",
                 fontsize=5.8, color=MUTED, style="italic", zorder=4)

def box2(x, y, h, title, lines, color, w=2.0):
    r = FancyBboxPatch((x-w/2, y-h/2), w, h,
                        boxstyle="round,pad=0.05", linewidth=1.2,
                        edgecolor=color, facecolor=CARD, zorder=3)
    ax2.add_patch(r)
    ax2.text(x, y+h/2-0.13, title, ha="center", va="top",
             fontsize=7.2, color=color, fontweight="bold", zorder=4)
    for i,ln in enumerate(lines):
        ax2.text(x, y+h/2-0.3-i*0.17, ln, ha="center", va="top",
                 fontsize=5.8, color=TEXT, zorder=4, family="monospace")

def divider2(y, label=""):
    ax2.axhline(y, color=BORDER, linewidth=0.5, linestyle=":", alpha=0.6)
    if label: ax2.text(0.1, y+0.05, label, fontsize=5.8, color=MUTED)

# Ambil nilai nyata
x0    = float(scaled_c[0])
z_all = x0 * W_x1[0] + b1   # h_prev=0
i0  = float(sigmoid(z_all[0]))
f0  = float(sigmoid(z_all[64]))
g0  = float(np.tanh(z_all[128]))
o0  = float(sigmoid(z_all[192]))
c_new = i0*g0
h_new = o0*np.tanh(c_new)

divider2(13.85, "LANGKAH 1 — INPUT MASUK")
arrow2(1.4, 7.7, 13.5, f"x(t)={x0:.6f}", YELLOW, bold=True)
arrow2(3.5, 7.7, 13.1, "h(t-1)=zeros", BLUE, detail="(t=0, belum ada memori)")
arrow2(5.6, 14.0, 12.7, "c(t-1)=zeros", CYAN, detail="(t=0, cell state awal)")

divider2(12.35, "LANGKAH 2 — FORGET GATE: 'Lupakan berapa banyak memori lama?'")
box2(7.7, 11.7, 0.9, "FORGET GATE",
    [f"z_f = W_xf·x + W_hf·h + b_f",
     f"    = {W_x1[0,64]:.5f}×{x0:.5f} + 0 + {b1[64]:.5f}",
     f"    = {z_all[64]:.8f}",
     f"f   = sigmoid({z_all[64]:.5f}) = {f0:.8f}"],
    RED, w=2.8)
ax2.text(7.7, 11.15, f"→ pertahankan {f0*100:.1f}% memori", ha="center",
         fontsize=7, color=RED, fontstyle="italic")

divider2(10.8, "LANGKAH 3 — INPUT GATE: 'Terima berapa banyak info baru?'")
box2(9.8, 10.1, 0.9, "INPUT GATE",
    [f"z_i = W_xi·x + W_xi·h + b_i",
     f"    = {W_x1[0,0]:.5f}×{x0:.5f} + 0 + {b1[0]:.5f}",
     f"    = {z_all[0]:.8f}",
     f"i   = sigmoid({z_all[0]:.5f}) = {i0:.8f}"],
    GREEN, w=2.8)
ax2.text(9.8, 9.55, f"→ serap {i0*100:.1f}% informasi baru", ha="center",
         fontsize=7, color=GREEN, fontstyle="italic")

divider2(9.2, "LANGKAH 4 — CANDIDATE STATE: 'Nilai baru apa yang ingin disimpan?'")
box2(11.9, 8.5, 0.9, "CANDIDATE STATE",
    [f"z_g = W_xg·x + W_xg·h + b_g",
     f"    = {W_x1[0,128]:.5f}×{x0:.5f} + 0 + {b1[128]:.5f}",
     f"    = {z_all[128]:.8f}",
     f"g   = tanh({z_all[128]:.5f}) = {g0:.8f}"],
    ORANGE, w=2.8)
ax2.text(11.9, 7.95, f"→ kandidat nilai = {g0:.6f}", ha="center",
         fontsize=7, color=ORANGE, fontstyle="italic")

divider2(7.6, "LANGKAH 5 — CELL STATE: 'Perbarui memori jangka panjang'")
arrow2(7.7, 14.0, 7.2, f"f⊙c_prev = {f0:.4f}×0 = 0.0", RED, detail="komponen memori lama")
arrow2(9.8, 14.0, 6.7, f"i⊙g = {i0:.4f}×{g0:.4f} = {i0*g0:.6f}", GREEN, detail="komponen info baru")
box2(14.0, 6.1, 0.75, "CELL STATE UPDATE",
    [f"c(t) = f⊙c(t-1) + i⊙g",
     f"     = 0.0 + {i0*g0:.8f}",
     f"     = {c_new:.8f}"],
    CYAN, w=2.8)
ax2.text(14.0, 5.65, f"→ cell state baru = {c_new:.6f}", ha="center",
         fontsize=7, color=CYAN, fontstyle="italic")

divider2(5.3, "LANGKAH 6 — OUTPUT GATE: 'Keluarkan berapa banyak dari cell state?'")
box2(16.1, 4.6, 0.9, "OUTPUT GATE",
    [f"z_o = W_xo·x + W_xo·h + b_o",
     f"    = {W_x1[0,192]:.5f}×{x0:.5f} + 0 + {b1[192]:.5f}",
     f"    = {z_all[192]:.8f}",
     f"o   = sigmoid({z_all[192]:.5f}) = {o0:.8f}"],
    PURPLE, w=2.8)
ax2.text(16.1, 4.05, f"→ teruskan {o0*100:.1f}% dari cell state", ha="center",
         fontsize=7, color=PURPLE, fontstyle="italic")

divider2(3.7, "LANGKAH 7 — HIDDEN STATE: 'Output akhir sel ini'")
arrow2(14.0, 18.2, 3.3, f"tanh(c)={np.tanh(c_new):.6f}", CYAN, detail="cell state difilter tanh")
arrow2(16.1, 18.2, 2.85, f"o={o0:.6f}", PURPLE, detail="output gate")
box2(18.2, 2.2, 0.8, "HIDDEN STATE",
    [f"h(t) = o ⊙ tanh(c(t))",
     f"     = {o0:.6f} × {np.tanh(c_new):.6f}",
     f"     = {h_new:.8f}"],
    BLUE, w=2.5)
arrow2(18.2, 20.3, 1.5, f"h(t)[0]={h_new:.6f}", WHITE, bold=True,
       detail="diteruskan ke LSTM-2 dan timestep t+1")

# Kotak rangkuman
ax2.add_patch(FancyBboxPatch((0.4, 0.18), 21.2, 0.5,
    boxstyle="round,pad=0.08", linewidth=1.5,
    edgecolor=GREEN, facecolor="#0d2b0d", zorder=4))
ax2.text(11, 0.43,
    f"RANGKUMAN t=0 :  i={i0:.4f}  f={f0:.4f}  g={g0:.4f}  o={o0:.4f}  "
    f"c={c_new:.6f}  h={h_new:.6f}",
    ha="center", va="center", fontsize=8.5, color=GREEN, fontweight="bold", zorder=5)

plt.tight_layout(pad=0.3)
fig2.savefig("sequence_diagram_lstm_cell.png", dpi=160, bbox_inches="tight",
             facecolor=BG, edgecolor="none")
plt.close(fig2)
print("[2/2] sequence_diagram_lstm_cell.png — selesai")

import os
for f in ["sequence_diagram_lstm.png", "sequence_diagram_lstm_cell.png"]:
    kb = os.path.getsize(f)/1024
    print(f"      {f}  ({kb:.0f} KB)  ->  {os.path.abspath(f)}")
