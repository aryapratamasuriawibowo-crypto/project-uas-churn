"""
Project UAS Churn — Aplikasi Prediksi Customer Churn
UAS Bengkel Koding Data Science - Universitas Dian Nuswantoro
Nama  : Arya Pratama Suriawibowo
NIM   : A11.2023.15481

Jalankan lokal:
    streamlit run app.py

File wajib ada di folder yang sama:
    best_model.joblib, scaler.joblib, label_encoders.joblib
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ─────────────────────────────────────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Project UAS Churn",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────
# DESIGN TOKENS & CSS
# ─────────────────────────────────────────────────────────────────────────
INK = "#0B0F14"
SURFACE = "#141A21"
SURFACE_2 = "#1B232C"
LINE = "#26323D"
TEXT = "#E8EBEE"
TEXT_DIM = "#8B97A3"
SIGNAL_RISK = "#E8915C"
SIGNAL_SAFE = "#5FB99D"
MONO = "'JetBrains Mono', 'Courier New', monospace"
DISPLAY = "'Fraunces', 'Georgia', serif"
BODY = "'Inter', 'Helvetica Neue', sans-serif"

st.markdown(
    f"""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">

    <style>
    .stApp {{
        background: {INK};
        color: {TEXT};
        font-family: {BODY};
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{ display: none; }}
    .block-container {{ padding-top: 2rem; max-width: 1180px; }}

    /* ── Hero ───────────────────────────────────────────────────── */
    .hero {{
        border-bottom: 1px solid {LINE};
        padding-bottom: 28px;
        margin-bottom: 36px;
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 24px;
        flex-wrap: wrap;
    }}
    .hero-eyebrow {{
        font-family: {MONO};
        font-size: 0.72rem;
        letter-spacing: 0.18em;
        color: {SIGNAL_RISK};
        text-transform: uppercase;
        margin-bottom: 10px;
        display: block;
    }}
    .hero-title {{
        font-family: {DISPLAY};
        font-size: 2.6rem;
        font-weight: 500;
        line-height: 1.08;
        color: {TEXT};
        margin: 0;
        letter-spacing: -0.01em;
    }}
    .hero-title em {{
        font-style: italic;
        color: {TEXT_DIM};
    }}
    .hero-meta {{
        font-family: {MONO};
        font-size: 0.78rem;
        color: {TEXT_DIM};
        text-align: right;
        line-height: 1.6;
    }}
    .hero-meta b {{ color: {TEXT}; font-weight: 500; }}

    /* ── Section labels ─────────────────────────────────────────── */
    .sec-label {{
        font-family: {MONO};
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: {TEXT_DIM};
        border-left: 2px solid {SIGNAL_RISK};
        padding-left: 10px;
        margin: 0 0 18px 0;
    }}

    /* ── Panels ─────────────────────────────────────────────────── */
    .panel {{
        background: {SURFACE};
        border: 1px solid {LINE};
        border-radius: 4px;
        padding: 22px 24px;
    }}

    /* ── Streamlit widget overrides ─────────────────────────────── */
    div[data-baseweb="select"] > div,
    .stNumberInput input, .stTextInput input {{
        background: {SURFACE_2} !important;
        border: 1px solid {LINE} !important;
        color: {TEXT} !important;
        border-radius: 3px !important;
        font-family: {BODY} !important;
    }}
    .stSlider [data-baseweb="slider"] {{ padding-top: 6px; }}
    label, .stMarkdown p {{ color: {TEXT_DIM} !important; font-size: 0.86rem !important; }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 4px;
        border-bottom: 1px solid {LINE};
    }}
    .stTabs [data-baseweb="tab"] {{
        font-family: {MONO};
        font-size: 0.78rem;
        letter-spacing: 0.04em;
        color: {TEXT_DIM};
        background: transparent;
        border: none;
        padding: 10px 4px;
        margin-right: 18px;
    }}
    .stTabs [aria-selected="true"] {{
        color: {TEXT} !important;
        border-bottom: 2px solid {SIGNAL_RISK} !important;
    }}

    /* ── Button ─────────────────────────────────────────────────── */
    .stButton button {{
        background: {TEXT} !important;
        color: {INK} !important;
        border: none !important;
        border-radius: 3px !important;
        font-family: {MONO} !important;
        font-size: 0.82rem !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase !important;
        padding: 14px 0 !important;
        transition: opacity 0.15s ease;
    }}
    .stButton button:hover {{ opacity: 0.82; }}

    /* ── Divider ────────────────────────────────────────────────── */
    hr {{ border-color: {LINE} !important; margin: 36px 0 !important; }}

    /* ── Verdict card ───────────────────────────────────────────── */
    .verdict {{
        border: 1px solid {LINE};
        border-radius: 4px;
        background: {SURFACE};
        padding: 28px 30px;
        position: relative;
        overflow: hidden;
    }}
    .verdict::before {{
        content: "";
        position: absolute;
        top: 0; left: 0; bottom: 0;
        width: 4px;
        background: var(--accent);
    }}
    .verdict-tag {{
        font-family: {MONO};
        font-size: 0.7rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 8px;
        display: block;
    }}
    .verdict-title {{
        font-family: {DISPLAY};
        font-size: 1.7rem;
        color: {TEXT};
        margin: 0 0 10px 0;
    }}
    .verdict-body {{
        color: {TEXT_DIM};
        font-size: 0.92rem;
        line-height: 1.6;
        max-width: 520px;
    }}

    /* ── Footer ─────────────────────────────────────────────────── */
    .footnote {{
        font-family: {MONO};
        font-size: 0.72rem;
        color: {TEXT_DIM};
        letter-spacing: 0.02em;
        opacity: 0.7;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    missing = [f for f in ["best_model.joblib", "scaler.joblib", "label_encoders.joblib"]
               if not os.path.exists(f)]
    if missing:
        st.error("File model tidak ditemukan: " + ", ".join(missing))
        st.stop()
    return (joblib.load("best_model.joblib"),
            joblib.load("scaler.joblib"),
            joblib.load("label_encoders.joblib"))


model, scaler, le_encoders = load_artifacts()

FEATURE_ORDER = [
    "gender", "age", "country", "city", "acquisition_channel", "device_type",
    "subscription_type", "is_premium_user", "total_visits", "avg_session_time",
    "pages_per_session", "email_open_rate", "email_click_rate", "total_spent",
    "avg_order_value", "discount_used", "support_tickets", "refund_requested",
    "delivery_delay_days", "payment_method", "satisfaction_score", "nps_score",
    "marketing_spend_per_user", "lifetime_value", "last_3_month_purchase_freq",
]
CATEGORICAL_COLS = list(le_encoders.keys())

# ─────────────────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="hero">
        <div>
            <span class="hero-eyebrow">◈ Signal Detection — Customer Retention</span>
            <h1 class="hero-title">Akankah pelanggan ini<br><em>tetap bertahan</em>?</h1>
        </div>
        <div class="hero-meta">
            MODEL <b>Random Forest</b> · TUNED<br>
            REBALANCING <b>SMOTE</b><br>
            UAS BENGKEL KODING DATA SCIENCE
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────
# FORM INPUT
# ─────────────────────────────────────────────────────────────────────────
st.markdown('<p class="sec-label">01 — PROFIL PELANGGAN</p>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["DEMOGRAFI", "PERILAKU & ENGAGEMENT", "TRANSAKSI & LAYANAN"])

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", le_encoders["gender"].classes_)
        age = st.number_input("Usia", min_value=18, max_value=90, value=35, step=1)
    with c2:
        country = st.selectbox("Negara", le_encoders["country"].classes_)
        city = st.selectbox("Kota", le_encoders["city"].classes_)
    with c3:
        acquisition_channel = st.selectbox("Kanal Akuisisi", le_encoders["acquisition_channel"].classes_)
        device_type = st.selectbox("Tipe Device", le_encoders["device_type"].classes_)

    c4, c5 = st.columns(2)
    with c4:
        subscription_type = st.selectbox("Tipe Subscription", le_encoders["subscription_type"].classes_)
    with c5:
        is_premium_user = st.selectbox("Pengguna Premium?", ["Tidak", "Ya"])
        is_premium_user = 1 if is_premium_user == "Ya" else 0

with tab2:
    c1, c2, c3 = st.columns(3)
    with c1:
        total_visits = st.number_input("Total Kunjungan", min_value=0, max_value=50, value=15)
        avg_session_time = st.number_input("Rata-rata Waktu Sesi (menit)", min_value=0.0, max_value=30.0, value=8.0, step=0.1)
    with c2:
        pages_per_session = st.number_input("Halaman per Sesi", min_value=0.0, max_value=20.0, value=4.0, step=0.1)
        email_open_rate = st.slider("Email Open Rate", 0.0, 1.0, 0.5, step=0.01)
    with c3:
        email_click_rate = st.slider("Email Click Rate", 0.0, 1.0, 0.25, step=0.01)
        last_3_month_purchase_freq = st.number_input("Frekuensi Pembelian 3 Bulan Terakhir", min_value=0, max_value=20, value=7)

with tab3:
    c1, c2, c3 = st.columns(3)
    with c1:
        total_spent = st.number_input("Total Pengeluaran ($)", min_value=0.0, max_value=20000.0, value=500.0, step=10.0)
        avg_order_value = st.number_input("Rata-rata Nilai Order ($)", min_value=0.0, max_value=300.0, value=60.0, step=1.0)
        lifetime_value = st.number_input("Lifetime Value ($)", min_value=0.0, max_value=5000.0, value=1200.0, step=10.0)
    with c2:
        discount_used = st.selectbox("Pernah Pakai Diskon?", ["Tidak", "Ya"])
        discount_used = 1 if discount_used == "Ya" else 0
        support_tickets = st.number_input("Jumlah Tiket Support", min_value=0, max_value=20, value=2)
        refund_requested = st.selectbox("Pernah Minta Refund?", ["Tidak", "Ya"])
        refund_requested = 1 if refund_requested == "Ya" else 0
    with c3:
        delivery_delay_days = st.number_input("Keterlambatan Pengiriman (hari)", min_value=0, max_value=20, value=3)
        payment_method = st.selectbox("Metode Pembayaran", le_encoders["payment_method"].classes_)
        marketing_spend_per_user = st.number_input("Marketing Spend per User ($)", min_value=0.0, max_value=50.0, value=17.0, step=0.5)

    c4, c5 = st.columns(2)
    with c4:
        satisfaction_score = st.slider("Skor Kepuasan (1-5)", 1, 5, 4)
    with c5:
        nps_score = st.slider("NPS Score (0-10)", 0, 10, 5)

st.write("")
predict_btn = st.button("JALANKAN DETEKSI →", type="primary", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────
# SVG ARC GAUGE (signature element)
# ─────────────────────────────────────────────────────────────────────────
def render_arc_gauge(prob_churn: float, accent: str) -> str:
    """Busur (arc) 180 derajat menampilkan probabilitas churn."""
    import math
    r = 80
    cx, cy = 100, 100
    start_angle, end_angle = 180, 0
    angle = start_angle - (start_angle - end_angle) * prob_churn

    def point(a):
        rad = math.radians(a)
        return cx + r * math.cos(rad), cy - r * math.sin(rad)

    x1, y1 = point(180)
    x2, y2 = point(0)
    xm, ym = point(angle)

    pct = int(round(prob_churn * 100))

    return f"""
    <svg viewBox="0 0 200 120" style="width:100%; max-width:280px; margin:0 auto; display:block;">
        <path d="M {x1:.1f} {y1:.1f} A {r} {r} 0 0 1 {x2:.1f} {y2:.1f}"
              fill="none" stroke="{LINE}" stroke-width="14" stroke-linecap="round" />
        <path d="M {x1:.1f} {y1:.1f} A {r} {r} 0 0 1 {xm:.1f} {ym:.1f}"
              fill="none" stroke="{accent}" stroke-width="14" stroke-linecap="round" />
        <text x="100" y="92" text-anchor="middle"
              font-family="{MONO}" font-size="34" font-weight="700" fill="{TEXT}">{pct}%</text>
        <text x="100" y="112" text-anchor="middle"
              font-family="{MONO}" font-size="10" letter-spacing="2" fill="{TEXT_DIM}">CHURN RISK</text>
    </svg>
    """


# ─────────────────────────────────────────────────────────────────────────
# PROSES PREDIKSI
# ─────────────────────────────────────────────────────────────────────────
if predict_btn:
    input_dict = {
        "gender": gender, "age": age, "country": country, "city": city,
        "acquisition_channel": acquisition_channel, "device_type": device_type,
        "subscription_type": subscription_type, "is_premium_user": is_premium_user,
        "total_visits": total_visits, "avg_session_time": avg_session_time,
        "pages_per_session": pages_per_session, "email_open_rate": email_open_rate,
        "email_click_rate": email_click_rate, "total_spent": total_spent,
        "avg_order_value": avg_order_value, "discount_used": discount_used,
        "support_tickets": support_tickets, "refund_requested": refund_requested,
        "delivery_delay_days": delivery_delay_days, "payment_method": payment_method,
        "satisfaction_score": satisfaction_score, "nps_score": nps_score,
        "marketing_spend_per_user": marketing_spend_per_user, "lifetime_value": lifetime_value,
        "last_3_month_purchase_freq": last_3_month_purchase_freq,
    }

    input_df = pd.DataFrame([input_dict])[FEATURE_ORDER]
    for col in CATEGORICAL_COLS:
        le = le_encoders[col]
        input_df[col] = le.transform(input_df[col].astype(str))

    input_scaled = scaler.transform(input_df)
    pred = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]
    prob_churn = float(proba[1])

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<p class="sec-label">02 — HASIL DETEKSI</p>', unsafe_allow_html=True)

    col_gauge, col_verdict = st.columns([1, 1.6], gap="large")

    accent = SIGNAL_RISK if pred == 1 else SIGNAL_SAFE

    with col_gauge:
        st.markdown(
            f"<div class='panel' style='text-align:center; padding:30px 20px;'>"
            f"{render_arc_gauge(prob_churn, accent)}"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_verdict:
        if pred == 1:
            tag = "SINYAL TERDETEKSI"
            title = "Pelanggan berisiko churn"
            body = (
                "Pola perilaku pelanggan ini mendekati profil pelanggan yang "
                "berhenti berlangganan. Pertimbangkan retention offer, follow-up "
                "personal, atau insentif loyalitas sebelum momentum churn berlanjut."
            )
        else:
            tag = "STATUS STABIL"
            title = "Pelanggan kemungkinan bertahan"
            body = (
                "Pola engagement dan transaksi pelanggan ini sejalan dengan "
                "profil pelanggan loyal. Tidak ada tindakan retensi mendesak "
                "yang diperlukan saat ini."
            )

        st.markdown(
            f"""
            <div class="verdict" style="--accent: {accent};">
                <span class="verdict-tag">{tag}</span>
                <h3 class="verdict-title">{title}</h3>
                <p class="verdict-body">{body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                f"<div class='panel' style='margin-top:14px;'>"
                f"<span style='font-family:{MONO}; font-size:0.7rem; color:{TEXT_DIM}; letter-spacing:0.1em;'>P(TIDAK CHURN)</span>"
                f"<div style='font-family:{MONO}; font-size:1.6rem; color:{SIGNAL_SAFE}; margin-top:4px;'>{proba[0]*100:.1f}%</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"<div class='panel' style='margin-top:14px;'>"
                f"<span style='font-family:{MONO}; font-size:0.7rem; color:{TEXT_DIM}; letter-spacing:0.1em;'>P(CHURN)</span>"
                f"<div style='font-family:{MONO}; font-size:1.6rem; color:{SIGNAL_RISK}; margin-top:4px;'>{proba[1]*100:.1f}%</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with st.expander("Lihat data terproses (setelah encoding & scaling)"):
        st.dataframe(input_df, use_container_width=True)

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    f"""
    <p class="footnote">
    PROJECT UAS CHURN — Bengkel Koding Data Science · Universitas Dian Nuswantoro<br>
    Arya Pratama Suriawibowo — A11.2023.15481 · Dataset: Sales & Marketing Customer (Kaggle, bhaskerpaul)<br>
    Model untuk keperluan akademik, bukan rekomendasi bisnis final.
    </p>
    """,
    unsafe_allow_html=True,
)
