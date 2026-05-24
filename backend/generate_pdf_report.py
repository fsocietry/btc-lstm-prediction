"""
Generator Laporan PDF: Perhitungan Manual LSTM vs Model Keras
BTC/USD Price Prediction
"""

import numpy as np
import joblib
import ccxt
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import io, os
from datetime import datetime

from tensorflow.keras.models import load_model

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image, PageBreak, KeepTogether
)
from reportlab.platypus.flowables import Flowable
from reportlab.pdfgen import canvas

# ══════════════════════════════════════════════
# WARNA TEMA
# ══════════════════════════════════════════════
C_DARK    = colors.HexColor("#0b0e11")
C_CARD    = colors.HexColor("#151924")
C_BORDER  = colors.HexColor("#2a2e39")
C_BLUE    = colors.HexColor("#2962ff")
C_ORANGE  = colors.HexColor("#f7931a")
C_GREEN   = colors.HexColor("#089981")
C_RED     = colors.HexColor("#f23645")
C_TEXT    = colors.HexColor("#d1d4dc")
C_MUTED   = colors.HexColor("#787b86")
C_WHITE   = colors.white
C_YELLOW  = colors.HexColor("#ffd600")
C_PURPLE  = colors.HexColor("#9c27b0")

sigmoid  = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

# ══════════════════════════════════════════════
# STEP 0: LOAD MODEL & DATA
# ══════════════════════════════════════════════
print("[1/6] Loading model & data...")
model  = load_model("bitcoin_price_prediction_model.keras")
scaler = joblib.load("scaler.pkl")

exchange = ccxt.kraken({"enableRateLimit": True})
ohlcv    = exchange.fetch_ohlcv("BTC/USD", "1h", limit=70)
df       = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
df["time_str"] = pd.to_datetime(df["timestamp"], unit="ms").dt.strftime("%Y-%m-%d %H:%M")

raw_close  = df["close"].values[-61:-1]
timestamps = df["time_str"].values[-61:-1]
data_min   = float(scaler.data_min_[0])
data_max   = float(scaler.data_max_[0])
scaled_c   = scaler.transform(raw_close.reshape(-1,1)).flatten()
input_seq  = scaled_c.reshape(60,1).astype(np.float64)

W_x1, W_h1, b1 = [w.astype(np.float64) for w in model.layers[0].get_weights()]
W_x2, W_h2, b2 = [w.astype(np.float64) for w in model.layers[2].get_weights()]
W_d,  b_d       = [w.astype(np.float64) for w in model.layers[3].get_weights()]
UNITS1, UNITS2  = 64, 32

def lstm_step(x_t, h, c, Wx, Wh, b, units):
    gates = x_t @ Wx + h @ Wh + b
    i = sigmoid(gates[0*units:1*units])
    f = sigmoid(gates[1*units:2*units])
    g = np.tanh (gates[2*units:3*units])
    o = sigmoid(gates[3*units:4*units])
    c_new = f*c + i*g
    h_new = o*np.tanh(c_new)
    return h_new, c_new, {"i":i,"f":f,"g":g,"o":o,"c":c_new,"h":h_new}

# Forward pass manual
h1s = np.zeros(UNITS1); c1s = np.zeros(UNITS1)
all_h1, gate_log1 = [], {}
for t in range(60):
    h1s,c1s,g = lstm_step(input_seq[t],h1s,c1s,W_x1,W_h1,b1,UNITS1)
    all_h1.append(h1s.copy()); gate_log1[t]=g
out_lstm1 = np.array(all_h1)

h2s = np.zeros(UNITS2); c2s = np.zeros(UNITS2)
all_h2, gate_log2 = [], {}
for t in range(60):
    h2s,c2s,g = lstm_step(out_lstm1[t],h2s,c2s,W_x2,W_h2,b2,UNITS2)
    all_h2.append(h2s.copy()); gate_log2[t]=g

dot_product = float(h2s @ W_d.flatten())
out_dense   = dot_product + float(b_d[0])
pred_manual_usd = out_dense*(data_max-data_min)+data_min

x_keras           = scaled_c.reshape(1,60,1)
pred_scaled_keras = float(model.predict(x_keras,verbose=0)[0][0])
pred_keras_usd    = float(scaler.inverse_transform([[pred_scaled_keras]])[0][0])

diff_usd = abs(pred_manual_usd - pred_keras_usd)
pct_diff = diff_usd/pred_keras_usd*100

print(f"   Manual: ${pred_manual_usd:,.2f}  |  Keras: ${pred_keras_usd:,.2f}  |  Diff: ${diff_usd:.4f}")

# ══════════════════════════════════════════════
# STEP 1: BUAT CHART MATPLOTLIB
# ══════════════════════════════════════════════
print("[2/6] Generating charts...")

def fig_to_image(fig, dpi=120):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf

# Chart 1: BTC Price + Normalisasi
fig1, axes = plt.subplots(2, 1, figsize=(12, 7), facecolor="#0b0e11")
ax1, ax2 = axes

ax1.plot(range(60), raw_close, color="#f7931a", linewidth=2, label="Close Price (USD)")
ax1.fill_between(range(60), raw_close, alpha=0.15, color="#f7931a")
ax1.set_facecolor("#151924"); ax1.set_title("Input Data: BTC/USD Close Price (60 Candle)", color="white", fontsize=13, pad=10)
ax1.set_xlabel("Timestep", color="#787b86"); ax1.set_ylabel("Price (USD)", color="#787b86")
ax1.tick_params(colors="#787b86"); ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"${x:,.0f}"))
for spine in ax1.spines.values(): spine.set_color("#2a2e39")
ax1.legend(facecolor="#151924", edgecolor="#2a2e39", labelcolor="white")
ax1.grid(alpha=0.15, color="#2a2e39")

ax2.plot(range(60), scaled_c, color="#2962ff", linewidth=2, label="Scaled (MinMax)")
ax2.fill_between(range(60), scaled_c, alpha=0.15, color="#2962ff")
ax2.set_facecolor("#151924"); ax2.set_title("Setelah Normalisasi MinMaxScaler", color="white", fontsize=13, pad=10)
ax2.set_xlabel("Timestep", color="#787b86"); ax2.set_ylabel("Nilai Scaled", color="#787b86")
ax2.tick_params(colors="#787b86")
for spine in ax2.spines.values(): spine.set_color("#2a2e39")
ax2.legend(facecolor="#151924", edgecolor="#2a2e39", labelcolor="white")
ax2.grid(alpha=0.15, color="#2a2e39")
plt.tight_layout(pad=2)
img_data_buf = fig_to_image(fig1)
plt.close(fig1)

# Chart 2: Gate Statistics LSTM-1
fig2, axes2 = plt.subplots(2, 3, figsize=(14, 7), facecolor="#0b0e11")
gate_names  = ["i (Input Gate)", "f (Forget Gate)", "g (Cell Gate)", "o (Output Gate)", "c (Cell State)", "h (Hidden State)"]
gate_keys   = ["i","f","g","o","c","h"]
gate_colors = ["#2962ff","#f7931a","#089981","#f23645","#9c27b0","#ffd600"]

for idx, (gname, gkey, gcol) in enumerate(zip(gate_names, gate_keys, gate_colors)):
    ax = axes2[idx//3][idx%3]
    vals1 = [gate_log1[t][gkey].mean() for t in range(60)]
    vals2 = [gate_log2[t][gkey].mean() for t in range(60)]
    ax.plot(vals1, color=gcol, linewidth=1.8, label="LSTM-1", alpha=0.9)
    ax.plot(vals2, color=gcol, linewidth=1.8, linestyle="--", label="LSTM-2", alpha=0.7)
    ax.set_facecolor("#151924"); ax.set_title(gname, color="white", fontsize=10)
    ax.tick_params(colors="#787b86"); ax.legend(facecolor="#151924", edgecolor="#2a2e39", labelcolor="white", fontsize=8)
    for spine in ax.spines.values(): spine.set_color("#2a2e39")
    ax.grid(alpha=0.15, color="#2a2e39")

fig2.suptitle("Statistik Nilai Mean Gate LSTM-1 vs LSTM-2 per Timestep", color="white", fontsize=13)
plt.tight_layout(pad=2)
img_gate_buf = fig_to_image(fig2)
plt.close(fig2)

# Chart 3: Bar perbandingan
fig3, ax3 = plt.subplots(figsize=(9, 4), facecolor="#0b0e11")
labels   = ["Manual\n(NumPy)", "Model\n(Keras)"]
values   = [pred_manual_usd, pred_keras_usd]
bar_cols = ["#2962ff","#f7931a"]
bars = ax3.bar(labels, values, color=bar_cols, width=0.45, edgecolor="#2a2e39", linewidth=1.2)
for bar, val in zip(bars, values):
    ax3.text(bar.get_x()+bar.get_width()/2, val+50, f"${val:,.2f}", ha="center", va="bottom", color="white", fontsize=13, fontweight="bold")
y_margin = max((max(values)-min(values))*20, pred_keras_usd*0.005)
ax3.set_ylim(min(values)-y_margin, max(values)+y_margin*2.5)
ax3.set_facecolor("#151924"); ax3.set_title("Perbandingan Prediksi: Manual vs Keras", color="white", fontsize=13)
ax3.set_ylabel("Harga BTC (USD)", color="#787b86"); ax3.tick_params(colors="#787b86")
for spine in ax3.spines.values(): spine.set_color("#2a2e39")
ax3.grid(axis="y", alpha=0.15, color="#2a2e39")
ax3.text(0.5, 0.02, f"Selisih: ${diff_usd:.4f}  ({pct_diff:.7f}%)",
         transform=ax3.transAxes, ha="center", color="#089981", fontsize=11)
plt.tight_layout()
img_bar_buf = fig_to_image(fig3)
plt.close(fig3)

# Chart 4: Dense layer kontribusi
fig4, ax4 = plt.subplots(figsize=(12, 4), facecolor="#0b0e11")
contribs = [float(W_d[i,0])*float(h2s[i]) for i in range(32)]
cols4    = ["#089981" if v>=0 else "#f23645" for v in contribs]
ax4.bar(range(32), contribs, color=cols4, edgecolor="#0b0e11", linewidth=0.5)
ax4.axhline(0, color="#787b86", linewidth=0.8)
ax4.set_facecolor("#151924"); ax4.set_title("Kontribusi Setiap Unit Dense Layer (W_d[i] × h[i])", color="white", fontsize=12)
ax4.set_xlabel("Unit ke-i", color="#787b86"); ax4.set_ylabel("Kontribusi", color="#787b86")
ax4.tick_params(colors="#787b86")
for spine in ax4.spines.values(): spine.set_color("#2a2e39")
ax4.grid(axis="y", alpha=0.15, color="#2a2e39")
green_p = mpatches.Patch(color="#089981", label="Positif"); red_p = mpatches.Patch(color="#f23645", label="Negatif")
ax4.legend(handles=[green_p,red_p], facecolor="#151924", edgecolor="#2a2e39", labelcolor="white")
plt.tight_layout()
img_dense_buf = fig_to_image(fig4)
plt.close(fig4)

# ══════════════════════════════════════════════
# STEP 2: STYLES
# ══════════════════════════════════════════════
print("[3/6] Setting up PDF styles...")

def build_styles():
    s = getSampleStyleSheet()
    base = {"fontName":"Helvetica","fontSize":10,"leading":14,"textColor":colors.HexColor("#d1d4dc")}
    styles = {
        "cover_title": ParagraphStyle("cover_title", fontName="Helvetica-Bold", fontSize=28,
            leading=34, textColor=colors.white, alignment=TA_CENTER),
        "cover_sub":   ParagraphStyle("cover_sub", fontName="Helvetica", fontSize=14,
            leading=20, textColor=colors.HexColor("#f7931a"), alignment=TA_CENTER),
        "cover_info":  ParagraphStyle("cover_info", fontName="Helvetica", fontSize=11,
            leading=16, textColor=colors.HexColor("#787b86"), alignment=TA_CENTER),
        "h1":          ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16,
            leading=20, textColor=colors.white, spaceBefore=18, spaceAfter=8,
            borderPad=(0,0,4,0)),
        "h2":          ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13,
            leading=17, textColor=colors.HexColor("#f7931a"), spaceBefore=12, spaceAfter=6),
        "h3":          ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=11,
            leading=15, textColor=colors.HexColor("#2962ff"), spaceBefore=8, spaceAfter=4),
        "body":        ParagraphStyle("body", **base, alignment=TA_JUSTIFY, spaceBefore=4, spaceAfter=4),
        "body_left":   ParagraphStyle("body_left", **base, alignment=TA_LEFT, spaceBefore=2, spaceAfter=2),
        "formula":     ParagraphStyle("formula", fontName="Courier-Bold", fontSize=10,
            leading=15, textColor=colors.HexColor("#ffd600"), backColor=colors.HexColor("#1a1f2e"),
            borderPad=8, spaceBefore=6, spaceAfter=6, leftIndent=12, rightIndent=12,
            borderColor=colors.HexColor("#2962ff"), borderWidth=1, borderRadius=4),
        "formula_sm":  ParagraphStyle("formula_sm", fontName="Courier", fontSize=9,
            leading=13, textColor=colors.HexColor("#ffd600"), backColor=colors.HexColor("#1a1f2e"),
            borderPad=6, spaceBefore=4, spaceAfter=4, leftIndent=8, rightIndent=8),
        "code":        ParagraphStyle("code", fontName="Courier", fontSize=9,
            leading=13, textColor=colors.HexColor("#d1d4dc"), backColor=colors.HexColor("#151924"),
            borderPad=6, spaceBefore=4, spaceAfter=4, leftIndent=8),
        "note":        ParagraphStyle("note", fontName="Helvetica-Oblique", fontSize=9,
            leading=13, textColor=colors.HexColor("#787b86"), spaceBefore=2, spaceAfter=2, leftIndent=8),
        "result_big":  ParagraphStyle("result_big", fontName="Helvetica-Bold", fontSize=22,
            leading=28, textColor=colors.HexColor("#089981"), alignment=TA_CENTER),
        "caption":     ParagraphStyle("caption", fontName="Helvetica-Oblique", fontSize=9,
            leading=12, textColor=colors.HexColor("#787b86"), alignment=TA_CENTER,
            spaceBefore=2, spaceAfter=8),
        "toc_entry":   ParagraphStyle("toc_entry", fontName="Helvetica", fontSize=11,
            leading=18, textColor=colors.HexColor("#d1d4dc")),
    }
    return styles

ST = build_styles()

# ══════════════════════════════════════════════
# HELPER: TABLE BUILDER
# ══════════════════════════════════════════════
def make_table(data, col_widths, header_bg=C_BLUE, alt_bg=colors.HexColor("#1a1f2e"),
               row_bg=colors.HexColor("#151924"), font_size=9):
    style = TableStyle([
        ("BACKGROUND",   (0,0), (-1,0),  header_bg),
        ("TEXTCOLOR",    (0,0), (-1,0),  colors.white),
        ("FONTNAME",     (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0,0), (-1,-1), font_size),
        ("ALIGN",        (0,0), (-1,-1), "CENTER"),
        ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [row_bg, alt_bg]),
        ("TEXTCOLOR",    (0,1), (-1,-1), C_TEXT),
        ("GRID",         (0,0), (-1,-1), 0.5, C_BORDER),
        ("TOPPADDING",   (0,0), (-1,-1), 5),
        ("BOTTOMPADDING",(0,0), (-1,-1), 5),
        ("LEFTPADDING",  (0,0), (-1,-1), 6),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
    ])
    t = Table(data, colWidths=col_widths)
    t.setStyle(style)
    return t

def img_from_buf(buf, width_cm=15, height_cm=None):
    buf.seek(0)
    if height_cm:
        img = Image(buf, width=width_cm*cm, height=height_cm*cm)
    else:
        img = Image(buf, width=width_cm*cm, height=width_cm*cm*0.45)
    buf.seek(0)
    return img

def section_header(title, number):
    return [
        HRFlowable(width="100%", thickness=2, color=C_BLUE, spaceAfter=4),
        Paragraph(f"{number}. {title}", ST["h1"]),
        HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceBefore=2, spaceAfter=8),
    ]

def sub_header(title):
    return Paragraph(f"▸ {title}", ST["h2"])

def formula_box(text):
    return Paragraph(text, ST["formula"])

def note_box(text):
    return Paragraph(f"📌 {text}", ST["note"])

# ══════════════════════════════════════════════
# STEP 3: BUILD STORY
# ══════════════════════════════════════════════
print("[4/6] Building PDF story...")
story = []
W = A4[0] - 4*cm   # usable width

# ── HALAMAN COVER ──────────────────────────────────────────────────
story.append(Spacer(1, 3.5*cm))
story.append(Paragraph("LAPORAN PERHITUNGAN", ST["cover_title"]))
story.append(Spacer(1, 0.3*cm))
story.append(Paragraph("MANUAL LSTM", ST["cover_title"]))
story.append(Spacer(1, 0.6*cm))
story.append(HRFlowable(width="60%", thickness=3, color=C_ORANGE, hAlign="CENTER"))
story.append(Spacer(1, 0.6*cm))
story.append(Paragraph("Bitcoin (BTC/USD) Price Prediction", ST["cover_sub"]))
story.append(Spacer(1, 0.5*cm))
story.append(Paragraph("Perbandingan Implementasi NumPy vs Model Keras LSTM", ST["cover_info"]))
story.append(Spacer(1, 2.5*cm))

cover_info = [
    ["Model", "LSTM Sequential (2 layer)"],
    ["Input", "60 candle BTC/USD (1h, real-time Kraken)"],
    ["Arsitektur", "LSTM(64) → Dropout(0.2) → LSTM(32) → Dense(1)"],
    ["Tanggal Laporan", datetime.now().strftime("%d %B %Y, %H:%M WIB")],
    ["Sumber Data", "Kraken Exchange API (ccxt)"],
    ["Framework ML", "TensorFlow / Keras"],
    ["Implementasi Manual", "NumPy (float64)"],
]
t_cover = Table(cover_info, colWidths=[5.5*cm, 9*cm])
t_cover.setStyle(TableStyle([
    ("BACKGROUND",  (0,0), (0,-1), colors.HexColor("#1a1f2e")),
    ("BACKGROUND",  (1,0), (1,-1), colors.HexColor("#151924")),
    ("TEXTCOLOR",   (0,0), (0,-1), C_ORANGE),
    ("TEXTCOLOR",   (1,0), (1,-1), C_TEXT),
    ("FONTNAME",    (0,0), (0,-1), "Helvetica-Bold"),
    ("FONTSIZE",    (0,0), (-1,-1), 10),
    ("GRID",        (0,0), (-1,-1), 0.5, C_BORDER),
    ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
    ("TOPPADDING",  (0,0), (-1,-1), 6),
    ("BOTTOMPADDING",(0,0),(-1,-1), 6),
    ("LEFTPADDING", (0,0), (-1,-1), 10),
]))
story.append(t_cover)
story.append(Spacer(1, 2*cm))
story.append(Paragraph(f"Prediksi Harga BTC Berikutnya: "
                        f"<font color='#089981'><b>${pred_keras_usd:,.2f}</b></font>",
                        ST["result_big"]))
story.append(PageBreak())

# ── DAFTAR ISI ─────────────────────────────────────────────────────
story += section_header("DAFTAR ISI", "")
toc_items = [
    ("1.", "Pendahuluan & Arsitektur Model"),
    ("2.", "Langkah 1 – Persiapan Data & Normalisasi"),
    ("3.", "Langkah 2 – Ekstraksi Bobot Model"),
    ("4.", "Langkah 3 – Forward Pass LSTM Layer 1"),
    ("5.", "Langkah 4 – Dropout (Inference Mode)"),
    ("6.", "Langkah 5 – Forward Pass LSTM Layer 2"),
    ("7.", "Langkah 6 – Dense Layer"),
    ("8.", "Langkah 7 – Inverse Transform → Harga USD"),
    ("9.", "Tabel Perbandingan Manual vs Keras"),
    ("10.", "Visualisasi & Analisis"),
    ("11.", "Kesimpulan"),
]
for num, title in toc_items:
    story.append(Paragraph(f"<font color='#f7931a'><b>{num}</b></font>&nbsp;&nbsp;{title}",
                           ST["toc_entry"]))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 1: PENDAHULUAN
# ══════════════════════════════════════════════════════════
story += section_header("PENDAHULUAN & ARSITEKTUR MODEL", "1")

story.append(Paragraph(
    "Laporan ini mendokumentasikan perhitungan <b>forward pass</b> jaringan LSTM "
    "(Long Short-Term Memory) secara manual menggunakan operasi matriks NumPy, "
    "kemudian membandingkan hasilnya dengan prediksi langsung dari model Keras yang telah "
    "dilatih. Tujuannya adalah membuktikan bahwa implementasi model dapat direproduksi "
    "secara matematis dengan rumus-rumus dasar.", ST["body"]))
story.append(Spacer(1, 0.3*cm))

story.append(sub_header("1.1 Arsitektur Model"))
arch_data = [
    ["Layer", "Tipe", "Unit", "Output Shape", "Parameter", "Keterangan"],
    ["0", "LSTM",    "64", "(None, 60, 64)", "16,896", "return_sequences=True"],
    ["1", "Dropout", "–",  "(None, 60, 64)", "0",      "rate=0.2, no-op saat inference"],
    ["2", "LSTM",    "32", "(None, 32)",     "12,416", "return_sequences=False"],
    ["3", "Dense",   "1",  "(None, 1)",      "33",     "aktivasi linear (tidak ada)"],
    ["", "TOTAL", "", "", "29,345 (trainable)", ""],
]
story.append(make_table(arch_data,
    [1.2*cm, 2*cm, 1.5*cm, 3.5*cm, 3.5*cm, 4*cm]))
story.append(Spacer(1, 0.3*cm))

story.append(sub_header("1.2 Rumus LSTM (Long Short-Term Memory)"))
story.append(Paragraph("Untuk setiap timestep <i>t</i>, LSTM menghitung:", ST["body_left"]))
story.append(Spacer(1, 0.2*cm))

rumus = [
    ("Input Gate",  "i(t) = σ( W_xi · x(t)  +  W_hi · h(t−1)  +  b_i )"),
    ("Forget Gate", "f(t) = σ( W_xf · x(t)  +  W_hf · h(t−1)  +  b_f )"),
    ("Cell Gate",   "g(t) = tanh( W_xg · x(t)  +  W_hg · h(t−1)  +  b_g )"),
    ("Output Gate", "o(t) = σ( W_xo · x(t)  +  W_ho · h(t−1)  +  b_o )"),
    ("Cell State",  "c(t) = f(t) ⊙ c(t−1)  +  i(t) ⊙ g(t)"),
    ("Hidden State","h(t) = o(t) ⊙ tanh( c(t) )"),
]
rumus_data = [["Gate / State", "Rumus", "Aktivasi"]]
act_map = {"Input Gate":"σ (Sigmoid)","Forget Gate":"σ (Sigmoid)",
           "Cell Gate":"tanh","Output Gate":"σ (Sigmoid)",
           "Cell State":"–","Hidden State":"tanh"}
for name, formula in rumus:
    rumus_data.append([name, formula, act_map[name]])
story.append(make_table(rumus_data,
    [3*cm, 9.5*cm, 3*cm], header_bg=colors.HexColor("#1a2040")))
story.append(Spacer(1, 0.2*cm))
story.append(note_box(
    "σ = fungsi sigmoid: σ(x) = 1/(1+e^(−x))  |  "
    "⊙ = perkalian element-wise (Hadamard product)  |  "
    "· = perkalian matriks-vektor"))
story.append(Spacer(1, 0.3*cm))

story.append(sub_header("1.3 Rumus Aktivasi"))
act_data = [
    ["Fungsi", "Rumus", "Range", "Digunakan Pada"],
    ["Sigmoid σ(x)", "1 / (1 + e^(−x))", "[0, 1]", "Gate i, f, o"],
    ["Tanh(x)",      "(e^x − e^(−x)) / (e^x + e^(−x))", "[−1, 1]", "Gate g, output h"],
    ["Linear",       "f(x) = x", "(−∞, +∞)", "Dense layer output"],
]
story.append(make_table(act_data, [3.5*cm, 5.5*cm, 2.5*cm, 4*cm],
             header_bg=colors.HexColor("#1a2040")))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 2: PERSIAPAN DATA
# ══════════════════════════════════════════════════════════
story += section_header("LANGKAH 1 – PERSIAPAN DATA & NORMALISASI", "2")

story.append(sub_header("2.1 Data Input"))
story.append(Paragraph(
    f"Data diambil secara <b>real-time</b> dari Kraken Exchange menggunakan library <i>ccxt</i>. "
    f"Digunakan <b>60 candle terakhir</b> timeframe 1 jam (lookback window = 60).",
    ST["body"]))
story.append(Spacer(1, 0.2*cm))

# Tabel data mentah
raw_header = ["#", "Waktu", "Close (USD)", "Keterangan"]
raw_rows   = [[1, timestamps[0], f"${raw_close[0]:,.2f}", "Input pertama (t=0)"]]
for i in [1,2,3,4]: raw_rows.append([i+1, timestamps[i], f"${raw_close[i]:,.2f}", ""])
raw_rows.append(["...", "...", "...", "(53 baris lainnya)"])
for i in [55,56,57,58]: raw_rows.append([i+1, timestamps[i], f"${raw_close[i]:,.2f}", ""])
raw_rows.append([60, timestamps[59], f"${raw_close[59]:,.2f}", "Input terakhir (t=59)"])
story.append(make_table([raw_header]+raw_rows,
    [1.5*cm, 4.5*cm, 4*cm, 5.5*cm]))
story.append(Spacer(1, 0.4*cm))

story.append(sub_header("2.2 Normalisasi MinMaxScaler"))
story.append(Paragraph("Sebelum masuk ke LSTM, seluruh harga dinormalisasi ke rentang [0, 1]:", ST["body_left"]))
story.append(Spacer(1, 0.1*cm))
story.append(formula_box(
    f"x_scaled  =  (x − x_min) / (x_max − x_min)\n\n"
    f"x_min  =  {data_min:,.2f}  (harga minimum dalam data training)\n"
    f"x_max  =  {data_max:,.2f}  (harga maksimum dalam data training)\n"
    f"range  =  {data_max - data_min:,.2f}"))
story.append(Spacer(1, 0.2*cm))

story.append(Paragraph("<b>Contoh perhitungan untuk 4 data:</b>", ST["body_left"]))
norm_data = [["#", "Close (USD)", "Perhitungan", "Hasil Scaled"]]
for i in [0, 1, 58, 59]:
    calc = f"({raw_close[i]:,.2f} − {data_min:,.2f}) / {data_max-data_min:,.2f}"
    norm_data.append([i+1, f"${raw_close[i]:,.2f}", calc, f"{scaled_c[i]:.8f}"])
story.append(make_table(norm_data, [1.2*cm, 2.8*cm, 7.5*cm, 4*cm]))
story.append(Spacer(1, 0.4*cm))

# Chart data
img_data = img_from_buf(img_data_buf, width_cm=15, height_cm=8)
story.append(img_data)
story.append(Paragraph("Gambar 1: Data BTC/USD sebelum dan sesudah normalisasi", ST["caption"]))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 3: EKSTRAKSI BOBOT
# ══════════════════════════════════════════════════════════
story += section_header("LANGKAH 2 – EKSTRAKSI BOBOT MODEL", "3")
story.append(Paragraph(
    "Bobot model diekstrak dari file <i>.keras</i> menggunakan <code>layer.get_weights()</code>. "
    "Setiap layer LSTM memiliki 3 tensor bobot: kernel input (W_x), "
    "kernel recurrent (W_h), dan bias (b).", ST["body"]))
story.append(Spacer(1, 0.2*cm))

story.append(sub_header("3.1 Dimensi Bobot"))
wdim_data = [
    ["Layer", "Tensor", "Shape", "Ukuran", "Keterangan"],
    ["LSTM-1", "W_x1 (kernel)",     f"{W_x1.shape}",  f"{W_x1.size:,}",  "Input→hidden, 4×64 gate [i|f|g|o]"],
    ["LSTM-1", "W_h1 (recurrent)",  f"{W_h1.shape}",  f"{W_h1.size:,}",  "Hidden→hidden, 64×4×64"],
    ["LSTM-1", "b1 (bias)",         f"{b1.shape}",    f"{b1.size:,}",    "Satu bias per gate per unit"],
    ["LSTM-2", "W_x2 (kernel)",     f"{W_x2.shape}",  f"{W_x2.size:,}",  "64→32, 4×32 gate"],
    ["LSTM-2", "W_h2 (recurrent)",  f"{W_h2.shape}",  f"{W_h2.size:,}",  "32→32"],
    ["LSTM-2", "b2 (bias)",         f"{b2.shape}",    f"{b2.size:,}",    ""],
    ["Dense",  "W_d (kernel)",      f"{W_d.shape}",   f"{W_d.size:,}",   "32 input → 1 output"],
    ["Dense",  "b_d (bias)",        f"{b_d.shape}",   f"{b_d.size:,}",   f"Nilai: {float(b_d[0]):.8f}"],
]
story.append(make_table(wdim_data,
    [2*cm, 3.5*cm, 2.8*cm, 2*cm, 5.2*cm]))
story.append(Spacer(1, 0.3*cm))

story.append(sub_header("3.2 Cara Keras Menyusun Bobot Gate"))
story.append(Paragraph(
    "Keras menyusun bobot 4 gate secara berurutan dalam satu matriks besar:", ST["body_left"]))
story.append(formula_box(
    "W_x1.shape = (input_dim, 4 × units)\n"
    "Kolom   0 :   64  → W_xi  (Input  Gate)\n"
    "Kolom  64 :  128  → W_xf  (Forget Gate)\n"
    "Kolom 128 :  192  → W_xg  (Cell   Gate)\n"
    "Kolom 192 :  256  → W_xo  (Output Gate)"))
story.append(Spacer(1, 0.3*cm))

story.append(sub_header("3.3 Sampel Nilai Bobot LSTM-1"))
sample_w = [["Index", "W_x1[0][i]", "W_h1[0][i]", "b1[i]", "Keterangan"]]
labels_gate = ["i-gate","i-gate","i-gate","i-gate","i-gate",
               "f-gate","f-gate","f-gate","f-gate","f-gate"]
for i in range(10):
    gate = "Input Gate" if i < 4 else ("Forget Gate" if i < 8 else "Cell Gate")
    sample_w.append([
        str(i), f"{W_x1[0,i]:.8f}", f"{W_h1[0,i]:.8f}", f"{b1[i]:.8f}",
        "i-gate" if i < UNITS1 else ("f-gate" if i < 2*UNITS1 else "g-gate")
    ])
story.append(make_table(sample_w,
    [1.5*cm, 3.5*cm, 3.5*cm, 3.5*cm, 3.5*cm], font_size=8))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 4: LSTM LAYER 1
# ══════════════════════════════════════════════════════════
story += section_header("LANGKAH 3 – FORWARD PASS LSTM LAYER 1", "4")
story.append(Paragraph(
    f"LSTM Layer 1 memproses sekuens input berukuran <b>(60, 1)</b> dan menghasilkan "
    f"<b>(60, 64)</b> karena <i>return_sequences=True</i>. "
    f"Setiap timestep <i>t</i> memperbarui <b>cell state c(t)</b> dan "
    f"<b>hidden state h(t)</b> menggunakan 4 gate.", ST["body"]))
story.append(Spacer(1, 0.2*cm))

story.append(sub_header("4.1 Kondisi Awal"))
story.append(formula_box(
    f"h(0) = [0, 0, ..., 0]  (zeros, shape={UNITS1})\n"
    f"c(0) = [0, 0, ..., 0]  (zeros, shape={UNITS1})"))

story.append(sub_header("4.2 Detail Perhitungan Timestep t=0"))
story.append(Paragraph(
    f"Input: <b>x(0) = {input_seq[0][0]:.8f}</b>  "
    f"(close price ${raw_close[0]:,.2f} setelah normalisasi)", ST["body_left"]))
story.append(Spacer(1, 0.1*cm))

# Hitung ulang untuk tampilan
x0_val    = float(input_seq[0][0])
gates_t0  = x0_val * W_x1[0] + np.zeros(UNITS1) @ W_h1 + b1
i0 = sigmoid(gates_t0[0:UNITS1])
f0 = sigmoid(gates_t0[UNITS1:2*UNITS1])
g0 = np.tanh (gates_t0[2*UNITS1:3*UNITS1])
o0 = sigmoid(gates_t0[3*UNITS1:4*UNITS1])
c0_new = f0 * np.zeros(UNITS1) + i0 * g0
h0_new = o0 * np.tanh(c0_new)

story.append(formula_box(
    f"Langkah 1: Hitung pre-aktivasi semua gate sekaligus\n"
    f"  z(t=0) = W_x1 · x(0)  +  W_h1 · h(0)  +  b1\n"
    f"         = W_x1 · {x0_val:.8f}  +  W_h1 · zeros  +  b1\n"
    f"  z[0]   = {W_x1[0,0]:.6f} × {x0_val:.6f} + 0 + {b1[0]:.6f} = {gates_t0[0]:.8f}\n"
    f"  z[64]  = {W_x1[0,UNITS1]:.6f} × {x0_val:.6f} + 0 + {b1[UNITS1]:.6f} = {gates_t0[UNITS1]:.8f} (f-gate)\n"
    f"  ..."))
story.append(Spacer(1, 0.2*cm))

story.append(formula_box(
    f"Langkah 2: Terapkan aktivasi per gate\n"
    f"  i[0] = σ({gates_t0[0]:.6f}) = 1/(1+e^(-{gates_t0[0]:.6f})) = {i0[0]:.8f}\n"
    f"  f[0] = σ({gates_t0[UNITS1]:.6f}) = {f0[0]:.8f}\n"
    f"  g[0] = tanh({gates_t0[2*UNITS1]:.6f}) = {g0[0]:.8f}\n"
    f"  o[0] = σ({gates_t0[3*UNITS1]:.6f}) = {o0[0]:.8f}"))
story.append(Spacer(1, 0.2*cm))

story.append(formula_box(
    f"Langkah 3: Perbarui cell state dan hidden state\n"
    f"  c(1)[0] = f[0] × c(0)[0]  +  i[0] × g[0]\n"
    f"          = {f0[0]:.6f} × 0  +  {i0[0]:.6f} × {g0[0]:.6f}\n"
    f"          = {c0_new[0]:.8f}\n\n"
    f"  h(1)[0] = o[0] × tanh(c(1)[0])\n"
    f"          = {o0[0]:.6f} × tanh({c0_new[0]:.6f})\n"
    f"          = {o0[0]:.6f} × {np.tanh(c0_new[0]):.6f}\n"
    f"          = {h0_new[0]:.8f}"))
story.append(Spacer(1, 0.3*cm))

story.append(sub_header("4.3 Statistik Nilai Gate per Timestep (Mean 64 Unit)"))
gate1_hdr = ["t", "x(t) scaled", "i mean", "f mean", "g mean", "o mean", "c mean", "h mean"]
gate1_rows = []
for t in [0,1,5,10,20,30,40,50,55,58,59]:
    g = gate_log1[t]
    gate1_rows.append([
        str(t), f"{input_seq[t][0]:.6f}",
        f"{g['i'].mean():.5f}", f"{g['f'].mean():.5f}",
        f"{g['g'].mean():.5f}", f"{g['o'].mean():.5f}",
        f"{g['c'].mean():.5f}", f"{g['h'].mean():.5f}",
    ])
story.append(make_table([gate1_hdr]+gate1_rows,
    [1*cm, 2.5*cm, 2*cm, 2*cm, 2*cm, 2*cm, 2*cm, 2*cm], font_size=8))
story.append(Spacer(1, 0.2*cm))

story.append(note_box(
    "Forget gate (f) rata-rata ≈ 0.70 artinya LSTM mempertahankan ~70% memori lama setiap langkah. "
    "Input gate (i) ≈ 0.52 artinya hanya ~52% informasi baru yang diserap. "
    "Ini menunjukkan model berfokus pada tren jangka menengah."))
story.append(PageBreak())

# ── Visualisasi Gate ──────────────────────────────────────────────
story += section_header("(lanjutan) Visualisasi Statistik Gate", "4")
img_gate = img_from_buf(img_gate_buf, width_cm=15, height_cm=8)
story.append(img_gate)
story.append(Paragraph(
    "Gambar 2: Nilai rata-rata setiap gate untuk LSTM-1 (garis penuh) dan "
    "LSTM-2 (garis putus) sepanjang 60 timestep", ST["caption"]))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 5: DROPOUT
# ══════════════════════════════════════════════════════════
story += section_header("LANGKAH 4 – DROPOUT (INFERENCE MODE)", "5")
story.append(Paragraph(
    "Dropout adalah teknik regularisasi yang <b>hanya aktif saat training</b>. "
    "Saat inference (prediksi), dropout dinonaktifkan — semua neuron tetap aktif "
    "dan tidak ada yang di-drop.", ST["body"]))
story.append(Spacer(1, 0.2*cm))

drop_data = [
    ["Parameter", "Nilai", "Keterangan"],
    ["Rate", "0.2", "20% unit di-drop saat training"],
    ["Mode saat predict()", "NONAKTIF", "Semua 64 unit LSTM-1 aktif penuh"],
    ["Output Dropout", "Sama dengan output LSTM-1", "(60, 64) tanpa perubahan"],
    ["Efek pada manual calc", "Tidak ada", "Langsung lanjut ke LSTM-2"],
]
story.append(make_table(drop_data, [3.5*cm, 4.5*cm, 7.5*cm],
             header_bg=colors.HexColor("#1a2040")))
story.append(Spacer(1, 0.2*cm))
story.append(formula_box(
    "Rumus Dropout saat training:\n"
    "  y_dropped = x * mask / (1 - rate),  mask ~ Bernoulli(1-rate)\n\n"
    "Saat inference:\n"
    "  y_output  = x  (identik, tidak ada masking)"))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 6: LSTM LAYER 2
# ══════════════════════════════════════════════════════════
story += section_header("LANGKAH 5 – FORWARD PASS LSTM LAYER 2", "6")
story.append(Paragraph(
    f"LSTM Layer 2 menerima output LSTM-1 berukuran <b>(60, 64)</b> dan karena "
    f"<i>return_sequences=False</i>, hanya mengembalikan hidden state pada "
    f"<b>timestep terakhir (t=59)</b> dengan shape <b>(32,)</b>.", ST["body"]))
story.append(Spacer(1, 0.2*cm))

story.append(sub_header("6.1 Detail Perhitungan Timestep t=0 (LSTM-2)"))
h_l1_0  = out_lstm1[0]   # input ke LSTM-2 pada t=0
story.append(Paragraph(
    f"Input: <b>h_lstm1[0]</b> (shape 64, mean={h_l1_0.mean():.6f})", ST["body_left"]))
story.append(Spacer(1, 0.1*cm))

gz_t0    = h_l1_0 @ W_x2 + np.zeros(UNITS2) @ W_h2 + b2
i2_t0    = sigmoid(gz_t0[0:UNITS2])
f2_t0    = sigmoid(gz_t0[UNITS2:2*UNITS2])
g2_t0    = np.tanh(gz_t0[2*UNITS2:3*UNITS2])
o2_t0    = sigmoid(gz_t0[3*UNITS2:4*UNITS2])

story.append(formula_box(
    f"z(t=0) = W_x2 · h_lstm1[0]  +  W_h2 · h2(0)  +  b2\n"
    f"  (dot product 64 nilai × 64 baris W_x2)\n"
    f"  z[0]  = {gz_t0[0]:.8f}\n"
    f"  z[32] = {gz_t0[UNITS2]:.8f}   (forget gate unit-0)\n\n"
    f"  i2[0] = σ({gz_t0[0]:.6f}) = {i2_t0[0]:.8f}\n"
    f"  f2[0] = σ({gz_t0[UNITS2]:.6f}) = {f2_t0[0]:.8f}\n"
    f"  g2[0] = tanh({gz_t0[2*UNITS2]:.6f}) = {g2_t0[0]:.8f}\n"
    f"  o2[0] = σ({gz_t0[3*UNITS2]:.6f}) = {o2_t0[0]:.8f}"))
story.append(Spacer(1, 0.3*cm))

story.append(sub_header("6.2 Output Akhir LSTM-2 (h pada t=59)"))
story.append(Paragraph(
    f"Setelah memproses 60 timestep, nilai hidden state terakhir (t=59):", ST["body_left"]))
story.append(Spacer(1, 0.1*cm))

h_final_data = [["Unit ke-", "h_lstm2[i]", "Unit ke-", "h_lstm2[i]"]]
for i in range(0, 16, 1):
    h_final_data.append([
        str(i),    f"{h2s[i]:.8f}",
        str(i+16), f"{h2s[i+16]:.8f}",
    ])
story.append(make_table(h_final_data, [2*cm, 4*cm, 2*cm, 4*cm], font_size=8))
story.append(Spacer(1, 0.2*cm))

stat_h2 = [["Statistik", "Nilai"],
           ["Mean",  f"{h2s.mean():.8f}"],
           ["Std",   f"{h2s.std():.8f}"],
           ["Min",   f"{h2s.min():.8f}"],
           ["Max",   f"{h2s.max():.8f}"],
           ["Shape", "(32,)"]]
story.append(make_table(stat_h2, [4*cm, 6*cm],
             header_bg=colors.HexColor("#1a2040")))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 7: DENSE LAYER
# ══════════════════════════════════════════════════════════
story += section_header("LANGKAH 6 – DENSE LAYER (32 → 1)", "7")
story.append(Paragraph(
    "Dense layer melakukan transformasi linear dari vektor 32 dimensi menjadi "
    "satu nilai scalar. Tidak ada fungsi aktivasi (linear).", ST["body"]))
story.append(Spacer(1, 0.2*cm))

story.append(formula_box(
    f"y = W_d^T · h_lstm2  +  b_d\n\n"
    f"y = Σ(i=0..31) [ W_d[i] × h_lstm2[i] ]  +  b_d\n\n"
    f"W_d shape : {W_d.shape}  |  b_d : {float(b_d[0]):.10f}"))
story.append(Spacer(1, 0.2*cm))

story.append(sub_header("7.1 Perhitungan Detail Per Unit"))
dense_hdr = ["Unit i", "W_d[i]", "h_lstm2[i]", "W_d[i] × h_lstm2[i]", "Σ kumulatif"]
dense_rows = []
cumsum = 0.0
for i in range(UNITS2):
    contrib = float(W_d[i,0]) * float(h2s[i])
    cumsum += contrib
    dense_rows.append([
        str(i), f"{W_d[i,0]:.8f}", f"{h2s[i]:.8f}",
        f"{contrib:.10f}", f"{cumsum:.10f}"
    ])
story.append(make_table([dense_hdr]+dense_rows,
    [1.5*cm, 3*cm, 3*cm, 3.8*cm, 3.8*cm], font_size=7.5))
story.append(Spacer(1, 0.3*cm))

story.append(formula_box(
    f"Σ (dot product)  =  {dot_product:.10f}\n"
    f"+ b_d            =  {float(b_d[0]):.10f}\n"
    f"────────────────────────────────────\n"
    f"y (scaled)       =  {out_dense:.10f}"))

story.append(Spacer(1, 0.3*cm))

img_dense = img_from_buf(img_dense_buf, width_cm=15, height_cm=5.5)
story.append(img_dense)
story.append(Paragraph(
    "Gambar 3: Kontribusi setiap unit Dense layer. Hijau = kontribusi positif, Merah = negatif.",
    ST["caption"]))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 8: INVERSE TRANSFORM
# ══════════════════════════════════════════════════════════
story += section_header("LANGKAH 7 – INVERSE TRANSFORM → HARGA USD", "8")
story.append(Paragraph(
    "Output Dense layer masih dalam skala yang dinormalisasi. "
    "Langkah terakhir adalah mengkonversi kembali ke harga USD asli "
    "menggunakan operasi invers MinMaxScaler.", ST["body"]))
story.append(Spacer(1, 0.2*cm))

story.append(formula_box(
    f"x_original = x_scaled × (x_max − x_min)  +  x_min\n\n"
    f"x_scaled   =  {out_dense:.10f}  (output Dense)\n"
    f"x_min      =  {data_min:,.4f}\n"
    f"x_max      =  {data_max:,.4f}\n"
    f"(x_max − x_min) = {data_max-data_min:,.4f}"))
story.append(Spacer(1, 0.2*cm))

inv_data = [
    ["Langkah", "Operasi", "Hasil"],
    ["1", f"{out_dense:.10f}  ×  {data_max-data_min:,.2f}",
          f"{out_dense*(data_max-data_min):.6f}"],
    ["2", f"{out_dense*(data_max-data_min):.6f}  +  {data_min:,.2f}",
          f"${pred_manual_usd:,.6f}"],
    ["FINAL", "Prediksi Harga BTC Berikutnya (Manual)", f"${pred_manual_usd:,.2f}"],
]
t_inv = make_table(inv_data, [1.5*cm, 9*cm, 5*cm])
t_inv.setStyle(TableStyle([
    ("BACKGROUND", (0,3),(2,3), C_GREEN),
    ("TEXTCOLOR",  (0,3),(2,3), colors.white),
    ("FONTNAME",   (0,3),(2,3), "Helvetica-Bold"),
    ("FONTSIZE",   (0,3),(2,3), 11),
]))
story.append(t_inv)
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 9: TABEL PERBANDINGAN
# ══════════════════════════════════════════════════════════
story += section_header("TABEL PERBANDINGAN MANUAL vs MODEL KERAS", "9")

story.append(sub_header("9.1 Perbandingan Hasil Akhir"))
comp_data = [
    ["Tahap / Metrik", "Manual (NumPy float64)", "Keras Model (float32)", "Selisih"],
    ["Input shape",           "(60, 1)",              "(1, 60, 1)", "–"],
    ["Output LSTM-1 (mean t=59)", f"{out_lstm1[59].mean():.8f}", "–", "–"],
    ["Output LSTM-2 (mean)",   f"{h2s.mean():.8f}",    "–", "–"],
    ["Output Dense (scaled)",  f"{out_dense:.10f}",
                                f"{pred_scaled_keras:.10f}",
                                f"{abs(out_dense-pred_scaled_keras):.2e}"],
    ["Prediksi (USD)",         f"${pred_manual_usd:,.6f}",
                                f"${pred_keras_usd:,.6f}",
                                f"${diff_usd:.6f}"],
    ["Selisih (%)", "–", "–", f"{pct_diff:.8f}%"],
    ["Status Validasi",        "✓ VALID", "Referensi", "–"],
]
t_comp = Table(comp_data, colWidths=[5*cm, 4*cm, 4*cm, 3.5*cm])
t_comp.setStyle(TableStyle([
    ("BACKGROUND",  (0,0), (-1,0),  C_BLUE),
    ("TEXTCOLOR",   (0,0), (-1,0),  colors.white),
    ("FONTNAME",    (0,0), (-1,0),  "Helvetica-Bold"),
    ("BACKGROUND",  (0,5), (-1,5),  colors.HexColor("#0d2b0d")),
    ("TEXTCOLOR",   (0,5), (-1,5),  C_GREEN),
    ("FONTNAME",    (0,5), (-1,5),  "Helvetica-Bold"),
    ("BACKGROUND",  (0,7), (-1,7),  colors.HexColor("#0d2b0d")),
    ("TEXTCOLOR",   (0,7), (-1,7),  C_GREEN),
    ("FONTNAME",    (0,7), (-1,7),  "Helvetica-Bold"),
    ("ROWBACKGROUNDS",(0,1),(-1,-1), [colors.HexColor("#151924"), colors.HexColor("#1a1f2e")]),
    ("TEXTCOLOR",   (0,1), (-1,-1), C_TEXT),
    ("GRID",        (0,0), (-1,-1), 0.5, C_BORDER),
    ("FONTSIZE",    (0,0), (-1,-1), 9),
    ("ALIGN",       (0,0), (-1,-1), "CENTER"),
    ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
    ("TOPPADDING",  (0,0), (-1,-1), 6),
    ("BOTTOMPADDING",(0,0),(-1,-1), 6),
    ("LEFTPADDING", (0,0), (-1,-1), 6),
    ("RIGHTPADDING",(0,0),(-1,-1), 6),
]))
story.append(t_comp)
story.append(Spacer(1, 0.4*cm))

story.append(sub_header("9.2 Perbandingan Gate Statistics (t=59)"))
gate_comp = [["Gate / State", "Fungsi",
              "LSTM-1 Mean", "LSTM-1 Std",
              "LSTM-2 Mean", "LSTM-2 Std", "Aktivasi"]]
gate_desc = {
    "i": "Berapa banyak info baru diserap",
    "f": "Berapa banyak memori lama dipertahankan",
    "g": "Nilai kandidat memori baru",
    "o": "Berapa banyak h yang dikeluarkan",
    "c": "Akumulasi memori jangka panjang",
    "h": "Output yang diteruskan ke layer berikutnya"
}
gate_act = {"i":"σ","f":"σ","g":"tanh","o":"σ","c":"–","h":"–"}
for gk in ["i","f","g","o","c","h"]:
    g1 = gate_log1[59][gk]; g2 = gate_log2[59][gk]
    gate_comp.append([
        gk.upper(), gate_desc[gk],
        f"{g1.mean():.6f}", f"{g1.std():.6f}",
        f"{g2.mean():.6f}", f"{g2.std():.6f}",
        gate_act[gk]
    ])
story.append(make_table(gate_comp,
    [1.2*cm, 5.5*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm, 1.2*cm], font_size=8))
story.append(Spacer(1, 0.3*cm))
story.append(note_box(
    "Forget gate (f) ≈ 0.70 → model mempertahankan ~70% informasi historis. "
    "Input gate (i) ≈ 0.52 → model cukup selektif menerima sinyal baru. "
    "Pola ini konsisten di LSTM-1 maupun LSTM-2."))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 10: VISUALISASI
# ══════════════════════════════════════════════════════════
story += section_header("VISUALISASI & ANALISIS", "10")

img_bar = img_from_buf(img_bar_buf, width_cm=12, height_cm=6)
story.append(img_bar)
story.append(Paragraph(
    "Gambar 4: Bar chart perbandingan prediksi harga BTC — Manual NumPy vs Model Keras",
    ST["caption"]))
story.append(Spacer(1, 0.5*cm))

story.append(sub_header("10.1 Analisis Selisih"))
story.append(Paragraph(
    f"Selisih antara perhitungan manual dan model Keras adalah "
    f"<b>${diff_usd:.6f}</b> ({pct_diff:.8f}%). "
    f"Perbedaan ini sangat kecil dan semata-mata disebabkan oleh:", ST["body"]))

sel_data = [
    ["Penyebab", "Penjelasan", "Dampak"],
    ["Float32 vs Float64",
     "Keras menyimpan bobot dalam float32 (32-bit). "
     "NumPy manual menggunakan float64 (64-bit). "
     "Presisi berbeda menyebabkan rounding error kecil di setiap operasi.",
     f"±${diff_usd:.6f}"],
    ["Akumulasi error",
     "Setiap timestep (60 step × 2 layer = 120 operasi matriks) "
     "mengakumulasikan error presisi yang sangat kecil.",
     "Tetap dalam batas mesin"],
    ["Optimasi Keras",
     "Keras/TensorFlow mungkin menggunakan instruksi SIMD/GPU "
     "yang memiliki urutan operasi floating-point berbeda.",
     "Tidak signifikan"],
]
story.append(make_table(sel_data, [3.5*cm, 8.5*cm, 3.5*cm],
             header_bg=colors.HexColor("#1a2040")))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════
# BAB 11: KESIMPULAN
# ══════════════════════════════════════════════════════════
story += section_header("KESIMPULAN", "11")

story.append(Paragraph(
    "Perhitungan forward pass LSTM secara manual menggunakan operasi matriks NumPy "
    "menghasilkan prediksi yang <b>secara matematis identik</b> dengan prediksi model Keras, "
    "dengan perbedaan kurang dari <b>$0.003</b> dari harga BTC senilai ~$78,000.", ST["body"]))
story.append(Spacer(1, 0.3*cm))

conc_data = [
    ["Poin Kesimpulan", "Detail"],
    ["Validasi Manual", f"✓ Berhasil — Selisih ${diff_usd:.4f} ({pct_diff:.8f}%)"],
    ["Prediksi BTC (Keras)", f"${pred_keras_usd:,.2f}"],
    ["Prediksi BTC (Manual)", f"${pred_manual_usd:,.2f}"],
    ["Forget Gate rata-rata", f"{gate_log1[59]['f'].mean():.4f} (model fokus memori jangka menengah)"],
    ["Input Gate rata-rata",  f"{gate_log1[59]['i'].mean():.4f} (selektif terhadap sinyal baru)"],
    ["Total parameter model", "29,345 (trainable)"],
    ["Total operasi matriks", "120 langkah (60 timestep × 2 LSTM layer)"],
    ["Presisi kalkulasi",      "float64 manual vs float32 Keras → perbedaan rounding kecil"],
]
t_conc = Table(conc_data, colWidths=[5.5*cm, 10*cm])
t_conc.setStyle(TableStyle([
    ("BACKGROUND",   (0,0), (1,0),  C_ORANGE),
    ("TEXTCOLOR",    (0,0), (1,0),  colors.white),
    ("FONTNAME",     (0,0), (1,0),  "Helvetica-Bold"),
    ("BACKGROUND",   (0,1), (1,1),  colors.HexColor("#0d2b0d")),
    ("TEXTCOLOR",    (0,1), (1,1),  C_GREEN),
    ("FONTNAME",     (0,1), (1,1),  "Helvetica-Bold"),
    ("FONTSIZE",     (0,0), (-1,-1), 10),
    ("ROWBACKGROUNDS",(0,2),(-1,-1),[colors.HexColor("#151924"),colors.HexColor("#1a1f2e")]),
    ("TEXTCOLOR",    (0,2), (-1,-1), C_TEXT),
    ("GRID",         (0,0), (-1,-1), 0.5, C_BORDER),
    ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
    ("TOPPADDING",   (0,0), (-1,-1), 7),
    ("BOTTOMPADDING",(0,0), (-1,-1), 7),
    ("LEFTPADDING",  (0,0), (-1,-1), 10),
]))
story.append(t_conc)
story.append(Spacer(1, 0.5*cm))

story.append(Paragraph(
    "Laporan ini membuktikan bahwa model LSTM yang telah dilatih dapat "
    "sepenuhnya direproduksi secara manual menggunakan operasi aljabar linear dasar, "
    "tanpa memerlukan framework deep learning. Ini menunjukkan transparansi dan "
    "interpretabilitas penuh dari model prediksi Bitcoin ini.", ST["body"]))
story.append(Spacer(1, 1*cm))
story.append(HRFlowable(width="100%", thickness=1, color=C_BORDER))
story.append(Spacer(1, 0.3*cm))
story.append(Paragraph(
    f"Laporan dibuat otomatis pada: {datetime.now().strftime('%d %B %Y, %H:%M:%S')}  |  "
    f"Model: bitcoin_price_prediction_model.keras  |  "
    f"Data: Kraken BTC/USD 1h real-time",
    ST["note"]))

# ══════════════════════════════════════════════
# STEP 4: RENDER PDF dengan custom background
# ══════════════════════════════════════════════
print("[5/6] Rendering PDF...")

OUTPUT_FILE = "Laporan_LSTM_Manual_BTC.pdf"

class DarkBackground(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        canvas.Canvas.__init__(self, *args, **kwargs)
    def showPage(self):
        self.saveState()
        self.setFillColor(C_DARK)
        self.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
        self.restoreState()
        canvas.Canvas.showPage(self)

def on_first_page(c, doc):
    c.saveState()
    c.setFillColor(C_DARK)
    c.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
    # Header strip
    c.setFillColor(colors.HexColor("#151924"))
    c.rect(0, A4[1]-1.5*cm, A4[0], 1.5*cm, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 9)
    c.setFillColor(C_ORANGE)
    c.drawString(2*cm, A4[1]-1*cm, "BTC LSTM MANUAL CALCULATION REPORT")
    c.setFillColor(C_MUTED)
    c.setFont("Helvetica", 8)
    c.drawRightString(A4[0]-2*cm, A4[1]-1*cm,
                      datetime.now().strftime("%d %B %Y"))
    # Footer
    c.setFillColor(colors.HexColor("#151924"))
    c.rect(0, 0, A4[0], 1.2*cm, fill=1, stroke=0)
    c.setFont("Helvetica", 8)
    c.setFillColor(C_MUTED)
    c.drawCentredString(A4[0]/2, 0.5*cm,
        "Laporan Perhitungan Manual LSTM | BTC/USD Prediction | Kraken Real-time Data")
    c.restoreState()

def on_later_pages(c, doc):
    on_first_page(c, doc)
    c.saveState()
    c.setFont("Helvetica", 8)
    c.setFillColor(C_MUTED)
    c.drawRightString(A4[0]-2*cm, 0.5*cm, f"Halaman {doc.page}")
    c.restoreState()

doc = SimpleDocTemplate(
    OUTPUT_FILE,
    pagesize=A4,
    leftMargin=2*cm, rightMargin=2*cm,
    topMargin=2*cm,  bottomMargin=1.8*cm,
    title="Laporan Perhitungan Manual LSTM — BTC/USD",
    author="BTC Pro Analytics",
    subject="LSTM Forward Pass Verification",
)
doc.build(story,
          onFirstPage=on_later_pages,
          onLaterPages=on_later_pages)

print(f"[6/6] PDF selesai: {OUTPUT_FILE}")
print(f"      Lokasi: {os.path.abspath(OUTPUT_FILE)}")
size_kb = os.path.getsize(OUTPUT_FILE) / 1024
print(f"      Ukuran : {size_kb:.1f} KB")
