import streamlit as st

st.set_page_config(
    page_title="Kelompok 9 – Modsim 2025/2026",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f172a 0%, #1a2540 60%, #1e1b4b 100%);
    border-right: 1px solid rgba(99,102,241,0.2);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label { color: #94a3b8 !important; font-size: 12px; }
[data-testid="stSidebarContent"] hr { border-color: rgba(99,102,241,0.3); margin: 8px 0; }

.hero {
    background: linear-gradient(135deg, #0f172a 0%, #1a2540 50%, #1e1b4b 100%);
    border-radius: 20px;
    padding: 36px 40px;
    margin-bottom: 28px;
    border: 1px solid rgba(99,102,241,0.25);
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
}
.hero-badge {
    display: inline-block;
    background: rgba(99,102,241,0.2);
    border: 1px solid rgba(99,102,241,0.4);
    color: #a5b4fc;
    padding: 4px 14px;
    border-radius: 100px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 14px;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #fff 30%, #a5b4fc 70%, #60a5fa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 10px 0;
    line-height: 1.15;
}
.hero-sub { color: #94a3b8; font-size: 0.95rem; margin: 0 0 20px 0; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }
.chip {
    padding: 6px 14px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 500;
    border: 1px solid;
}
.chip-blue  { background: rgba(37,99,235,0.2);  border-color: rgba(37,99,235,0.4);  color: #93c5fd; }
.chip-green { background: rgba(5,150,105,0.2);  border-color: rgba(5,150,105,0.4);  color: #6ee7b7; }
.chip-amber { background: rgba(217,119,6,0.2);  border-color: rgba(217,119,6,0.4);  color: #fcd34d; }
.chip-purple{ background: rgba(124,58,237,0.2); border-color: rgba(124,58,237,0.4); color: #c4b5fd; }

.member-card {
    background: linear-gradient(135deg, #f8faff, #eef2ff);
    border: 1px solid #c7d2fe;
    border-radius: 14px;
    padding: 18px;
    text-align: center;
}
.member-avatar {
    width: 48px; height: 48px;
    border-radius: 50%;
    background: linear-gradient(135deg, #2563eb, #6366f1);
    color: white;
    font-size: 18px;
    font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    margin: 0 auto 10px;
    font-family: 'Syne', sans-serif;
}
.member-name  { font-weight: 600; color: #0f172a; font-size: 13px; margin-bottom: 2px; }
.member-nim   { font-size: 11px; color: #64748b; font-family: monospace; }

.sec-label {
    display: flex; align-items: center; gap: 12px; margin-bottom: 18px;
}
.sec-num {
    font-size: 11px; font-weight: 700; color: #2563eb;
    letter-spacing: 0.1em; text-transform: uppercase; white-space: nowrap;
}
.sec-line { flex: 1; height: 1px; background: linear-gradient(90deg, rgba(37,99,235,0.3), transparent); }

.metric-row { display: grid; grid-template-columns: repeat(4,1fr); gap: 14px; margin: 16px 0; }
.mcard {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05);
}
.mcard-val {
    font-family: 'Syne', sans-serif;
    font-size: 1.7rem; font-weight: 800; color: #0f172a; margin-bottom: 4px;
}
.mcard-label { font-size: 12px; color: #64748b; font-weight: 500; }
.mcard-delta-up   { font-size: 11px; color: #059669; margin-top: 4px; }
.mcard-delta-down { font-size: 11px; color: #dc2626; margin-top: 4px; }

.info-box {
    background: linear-gradient(135deg, #eff6ff, #eef2ff);
    border: 1px solid #c7d2fe;
    border-left: 4px solid #2563eb;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 14px 0;
    font-size: 0.9rem;
    color: #475569;
}
.warn-box {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #d97706;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 14px 0;
    font-size: 0.9rem;
    color: #92400e;
}
.success-box {
    background: #ecfdf5;
    border: 1px solid #a7f3d0;
    border-left: 4px solid #059669;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 14px 0;
    font-size: 0.9rem;
    color: #065f46;
}

.formula-box {
    background: #1e293b;
    border-radius: 12px;
    padding: 18px 22px;
    margin: 14px 0;
    font-family: monospace;
    color: #a5b4fc;
    font-size: 0.9rem;
    line-height: 1.8;
    border: 1px solid rgba(99,102,241,0.3);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: #eef2ff;
    border-radius: 12px;
    padding: 5px;
    border: 1px solid #c7d2fe;
}

/* Tab default (tidak aktif) */
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 600;
    font-size: 13.5px;
    color: #1e293b !important;
    background: rgba(255,255,255,0.85) !important;
    padding: 8px 16px;
    border: 1px solid #cbd5e1 !important;
    transition: all 0.2s;
}

/* Tab hover */
.stTabs [data-baseweb="tab"]:hover {
    background: rgba(99,102,241,0.12) !important;
    color: #4338ca !important;
}

/* Tab aktif (selected) */
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #2563eb, #6366f1) !important;
    color: #ffffff !important;
    box-shadow: 0 4px 12px rgba(37,99,235,0.35);
    font-weight: 700;
}

/* Hilangkan underline bawaan Streamlit */
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 8px 0 16px;">
        <div style="font-family:'Syne',sans-serif; font-size:18px; font-weight:800;
             background:linear-gradient(135deg,#a5b4fc,#60a5fa);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
            ⚗️ ModSim 2025/2026
        </div>
        <div style="font-size:11px; color:#64748b; margin-top:4px;">Kelompok 9 · Topik B + C</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio(
        "Navigasi",
        ["🏠 Beranda", "🦠 Topik B: SIR COVID-19", "🎲 Topik C: Monte Carlo"],
        label_visibility="collapsed"
    )
    st.markdown("---")

    st.markdown("""
    <div style="font-size:11px; color:#475569; line-height:1.7;">
        <b style="color:#94a3b8;">Anggota Kelompok 9:</b><br>
        · Michael H. Siburian<br>
        · Great Dillon A.A.<br>
        · Renaldi Tambunan<br>
        · Afredo Sianturi
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    <div style="font-size:10px; color:#334155; text-align:center;">
        Pemodelan &amp; Simulasi<br>Institut Teknologi Del · 2025/2026
    </div>
    """, unsafe_allow_html=True)

# ── Page Routing ───────────────────────────────────────────────────────────
if page == "🏠 Beranda":
    from pages.home import render
    render()
elif page == "🦠 Topik B: SIR COVID-19":
    from pages.sir_covid import render
    render()
elif page == "🎲 Topik C: Monte Carlo":
    from pages.monte_carlo import render
    render()
