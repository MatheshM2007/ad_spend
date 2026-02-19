import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ad Spend Revenue Predictor",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');

/* ── Global Reset & Background ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

/* ── Remove default padding ── */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* ── Hero Header ── */
.hero {
    text-align: center;
    padding: 3rem 1rem 2rem;
    animation: fadeInDown 0.8s ease;
}
.hero h1 {
    font-size: 3.2rem;
    font-weight: 900;
    background: linear-gradient(90deg, #a78bfa, #38bdf8, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.4rem;
}
.hero p {
    color: #94a3b8;
    font-size: 1.1rem;
    font-weight: 300;
}

/* ── Glassmorphism Cards ── */
.glass-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.12);
    backdrop-filter: blur(16px);
    border-radius: 20px;
    padding: 1.8rem;
    margin-bottom: 1.5rem;
    animation: fadeInUp 0.6s ease;
    transition: transform 0.2s, box-shadow 0.2s;
}
.glass-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 16px 48px rgba(167,139,250,0.15);
}

/* ── Section Labels ── */
.section-label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 0.6rem;
}
.section-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 1.2rem;
}

/* ── Stat Tiles ── */
.stat-grid {
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    margin-bottom: 1.5rem;
}
.stat-tile {
    flex: 1;
    min-width: 130px;
    background: rgba(167,139,250,0.1);
    border: 1px solid rgba(167,139,250,0.25);
    border-radius: 16px;
    padding: 1.2rem 1rem;
    text-align: center;
    animation: fadeInUp 0.7s ease;
}
.stat-tile .val {
    font-size: 1.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-tile .lbl {
    font-size: 0.75rem;
    color: #94a3b8;
    margin-top: 0.2rem;
}

/* ── Input Labels ── */
label, .stNumberInput label, .stSelectbox label {
    color: #cbd5e1 !important;
    font-weight: 500 !important;
}

/* ── Number inputs ── */
.stNumberInput > div > div > input {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(167,139,250,0.3) !important;
    border-radius: 10px !important;
    color: #f1f5f9 !important;
    font-size: 1rem !important;
    padding: 0.5rem 0.8rem !important;
}
.stNumberInput > div > div > input:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 3px rgba(167,139,250,0.15) !important;
}

/* ── Select box ── */
.stSelectbox > div > div {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(167,139,250,0.3) !important;
    border-radius: 10px !important;
    color: #f1f5f9 !important;
}

/* ── Predict Button ── */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.85rem 2rem !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.03em;
    cursor: pointer;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.4) !important;
    margin-top: 0.5rem;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(124,58,237,0.55) !important;
}

/* ── Result Banner ── */
.result-banner {
    background: linear-gradient(135deg, rgba(52,211,153,0.15), rgba(56,189,248,0.15));
    border: 1px solid rgba(52,211,153,0.35);
    border-radius: 18px;
    padding: 2rem;
    text-align: center;
    animation: pulse 2s infinite;
}
.result-banner .amount {
    font-size: 3rem;
    font-weight: 900;
    background: linear-gradient(90deg, #34d399, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.result-banner .label {
    color: #94a3b8;
    font-size: 1rem;
    margin-top: 0.3rem;
}

/* ── Badge ── */
.badge-high {
    display: inline-block;
    background: linear-gradient(135deg, #059669, #0284c7);
    color: white;
    border-radius: 999px;
    padding: 0.3rem 1.1rem;
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 0.8rem;
}
.badge-low {
    display: inline-block;
    background: linear-gradient(135deg, #b45309, #dc2626);
    color: white;
    border-radius: 999px;
    padding: 0.3rem 1.1rem;
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 0.8rem;
}

/* ── Divider ── */
.fancy-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #a78bfa55, transparent);
    margin: 1.5rem 0;
}

/* ── Dataframe ── */
.stDataFrame {
    border-radius: 12px !important;
    overflow: hidden;
}

/* ── Animations ── */
@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-30px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(52,211,153,0.2); }
    50%       { box-shadow: 0 0 0 12px rgba(52,211,153,0); }
}

/* ── Hide streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Load Data & Model ───────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("ad_spend.csv")

@st.cache_resource
def load_model():
    return joblib.load("gradient_boosting_model.pkl")

try:
    df = load_data()
    target_col = df.columns[-1]
    feature_col = df.columns[0]
    season_col = df.columns[1]
except Exception:
    df = None
    target_col = feature_col = season_col = None

try:
    model = load_model()
    model_loaded = True
except Exception:
    model_loaded = False

# ─── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>💹 Ad Spend Revenue Predictor</h1>
    <p>Gradient Boosting · Seasonal Intelligence · Real-time Insights</p>
</div>
""", unsafe_allow_html=True)

# ─── Stats Row ──────────────────────────────────────────────────────────────────
if df is not None:
    avg_rev  = df[target_col].mean()
    max_rev  = df[target_col].max()
    avg_spend = df[feature_col].mean()
    n_records = len(df)

    st.markdown(f"""
    <div class="stat-grid">
        <div class="stat-tile">
            <div class="val">{n_records}</div>
            <div class="lbl">Total Records</div>
        </div>
        <div class="stat-tile">
            <div class="val">${avg_spend:,.0f}</div>
            <div class="lbl">Avg Ad Spend</div>
        </div>
        <div class="stat-tile">
            <div class="val">${avg_rev:,.0f}</div>
            <div class="lbl">Avg Revenue</div>
        </div>
        <div class="stat-tile">
            <div class="val">${max_rev:,.0f}</div>
            <div class="lbl">Peak Revenue</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

# ─── Main Layout ────────────────────────────────────────────────────────────────
left, right = st.columns([1, 1.4], gap="large")

# ── Left: Prediction Panel ────────────────────────────────────────────────────
with left:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">🎯 Prediction Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Enter Campaign Details</div>', unsafe_allow_html=True)

    ad_spend = st.number_input(
        "💰 Ad Spend ($)",
        min_value=0.0, max_value=5000.0,
        value=500.0, step=10.0,
        help="Total advertising budget in dollars"
    )

    seasons = ["Summer", "Winter", "Monsoon"]
    season = st.selectbox("🌤️ Season", seasons, index=0)

    # One-hot encode season → Season_Summer, Season_Winter (Monsoon = [0,0])
    season_summer = 1 if season == "Summer" else 0
    season_winter = 1 if season == "Winter" else 0

    predict_btn = st.button("🚀 Predict Revenue", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Result ──────────────────────────────────────────────────────────────────
    if predict_btn:
        if not model_loaded:
            st.error("⚠️ Model not loaded. Ensure `gradient_boosting_model.pkl` exists.")
        else:
            try:
                input_df = pd.DataFrame([[ad_spend, season_summer, season_winter]],
                                        columns=["Ad Spend ($)", "Season_Summer", "Season_Winter"])
                prediction = model.predict(input_df)[0]

                badge_html = ""
                if df is not None:
                    avg = df[target_col].mean()
                    if prediction > avg:
                        badge_html = '<div class="badge-high">🚀 High Expected Revenue</div>'
                    else:
                        badge_html = '<div class="badge-low">⚠️ Moderate / Low Revenue</div>'

                st.markdown(f"""
                <div class="result-banner" style="margin-top:1rem;">
                    <div class="label">Predicted Revenue</div>
                    <div class="amount">${prediction:,.2f}</div>
                    {badge_html}
                </div>
                """, unsafe_allow_html=True)

                # ROI mini-metric
                if ad_spend > 0:
                    roi = ((prediction - ad_spend) / ad_spend) * 100
                    color = "#34d399" if roi >= 0 else "#f87171"
                    st.markdown(f"""
                    <div style="text-align:center;margin-top:1rem;color:{color};font-size:1rem;font-weight:600;">
                        {'📈' if roi >= 0 else '📉'} Estimated ROI: {roi:+.1f}%
                    </div>
                    """, unsafe_allow_html=True)

                # Store for chart highlight
                st.session_state["last_spend"] = ad_spend
                st.session_state["last_pred"]  = prediction
                st.session_state["last_season"] = season

            except Exception as e:
                st.error(f"Prediction error: {e}")

# ── Right: Charts ─────────────────────────────────────────────────────────────
with right:
    if df is not None:
        # ── Scatter: Ad Spend vs Revenue coloured by Season ──
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">📊 Data Insights</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Ad Spend vs Revenue</div>', unsafe_allow_html=True)

        color_map = {"Summer": "#f59e0b", "Winter": "#38bdf8", "Monsoon": "#a78bfa"}

        fig_scatter = px.scatter(
            df, x=feature_col, y=target_col, color=season_col,
            color_discrete_map=color_map,
            labels={feature_col: "Ad Spend ($)", target_col: "Revenue ($)", season_col: "Season"},
            opacity=0.75,
            template="plotly_dark",
        )

        # Highlight last prediction if available
        if "last_spend" in st.session_state:
            fig_scatter.add_trace(go.Scatter(
                x=[st.session_state["last_spend"]],
                y=[st.session_state["last_pred"]],
                mode="markers",
                marker=dict(size=18, color="#34d399", symbol="star",
                            line=dict(width=2, color="white")),
                name="Your Prediction",
                hovertemplate=f"Spend: ${st.session_state['last_spend']:,.0f}<br>"
                              f"Predicted: ${st.session_state['last_pred']:,.2f}<extra></extra>"
            ))

        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.03)",
            font=dict(color="#94a3b8", family="Inter"),
            legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)"),
            margin=dict(l=10, r=10, t=10, b=10),
            height=280,
        )
        fig_scatter.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)")
        fig_scatter.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)")

        st.plotly_chart(fig_scatter, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Bar: Avg Revenue by Season ──
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">📊 Seasonal Performance</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Average Revenue by Season</div>', unsafe_allow_html=True)

        season_avg = df.groupby(season_col)[target_col].mean().reset_index()
        season_avg.columns = ["Season", "Avg Revenue"]

        fig_bar = px.bar(
            season_avg, x="Season", y="Avg Revenue",
            color="Season",
            color_discrete_map=color_map,
            template="plotly_dark",
            text_auto=".0f",
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.03)",
            font=dict(color="#94a3b8", family="Inter"),
            showlegend=False,
            margin=dict(l=10, r=10, t=10, b=10),
            height=230,
        )
        fig_bar.update_xaxes(gridcolor="rgba(255,255,255,0.06)")
        fig_bar.update_yaxes(gridcolor="rgba(255,255,255,0.06)")
        fig_bar.update_traces(textfont_color="white", marker_line_width=0)

        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

# ─── Dataset Preview ────────────────────────────────────────────────────────────
st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
with st.expander("📋 View Raw Dataset", expanded=False):
    if df is not None:
        st.dataframe(
            df.style.background_gradient(cmap="Purples", subset=[target_col]),
            use_container_width=True,
            height=280,
        )
