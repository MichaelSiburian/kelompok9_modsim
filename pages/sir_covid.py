import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd


# ── ODE Models ────────────────────────────────────────────────────────────

def sir_model(t, y, beta, gamma, N):
    S, I, R = y
    dS = -beta * S * I / N
    dI =  beta * S * I / N - gamma * I
    dR =  gamma * I
    return [dS, dI, dR]


def seir_model(t, y, beta, gamma, sigma, N):
    S, E, I, R = y
    dS = -beta * S * I / N
    dE =  beta * S * I / N - sigma * E
    dI =  sigma * E - gamma * I
    dR =  gamma * I
    return [dS, dE, dI, dR]


def seird_model(t, y, beta, gamma, sigma, mu, N):
    S, E, I, R, D = y
    dS = -beta * S * I / N
    dE =  beta * S * I / N - sigma * E
    dI =  sigma * E - gamma * I - mu * I
    dR =  gamma * I
    dD =  mu * I
    return [dS, dE, dI, dR, dD]


def run_sir(N, I0, beta, gamma, days):
    S0, R0 = N - I0, 0
    t_span = (0, days)
    t_eval = np.linspace(0, days, days * 4 + 1)
    sol = solve_ivp(sir_model, t_span, [S0, I0, R0],
                    t_eval=t_eval, args=(beta, gamma, N),
                    method="RK45", dense_output=True)
    return sol.t, sol.y[0], sol.y[1], sol.y[2]


def run_seir(N, I0, E0, beta, gamma, sigma, days):
    S0, R0 = N - I0 - E0, 0
    t_span = (0, days)
    t_eval = np.linspace(0, days, days * 4 + 1)
    sol = solve_ivp(seir_model, t_span, [S0, E0, I0, R0],
                    t_eval=t_eval, args=(beta, gamma, sigma, N),
                    method="RK45")
    return sol.t, sol.y[0], sol.y[1], sol.y[2], sol.y[3]


def run_seird(N, I0, E0, beta, gamma, sigma, mu, days):
    S0, R0, D0 = N - I0 - E0, 0, 0
    t_span = (0, days)
    t_eval = np.linspace(0, days, days * 4 + 1)
    sol = solve_ivp(seird_model, t_span, [S0, E0, I0, R0, D0],
                    t_eval=t_eval, args=(beta, gamma, sigma, mu, N),
                    method="RK45")
    return sol.t, sol.y[0], sol.y[1], sol.y[2], sol.y[3], sol.y[4]


# ── Plot Helpers ──────────────────────────────────────────────────────────

COLORS = {
    "S": "#2563eb",   # blue
    "E": "#d97706",   # amber
    "I": "#dc2626",   # red
    "R": "#059669",   # green
    "D": "#7c3aed",   # purple
    "Inc": "#f97316", # orange
}


def plot_sir(t, S, I, R, N, title="Simulasi SIR"):
    incidence = np.diff(R, prepend=R[0])
    incidence = np.maximum(incidence, 0)

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=["S/I/R vs Waktu", "Incidence Harian",
                                        "Phase Portrait (S vs I)", "Proporsi Populasi"],
                        specs=[[{"type": "xy"}, {"type": "xy"}],
                               [{"type": "xy"}, {"type": "domain"}]],
                        vertical_spacing=0.18, horizontal_spacing=0.14)

    # S I R curves
    for label, arr, col in [("Susceptible (S)", S, COLORS["S"]),
                              ("Infectious (I)", I, COLORS["I"]),
                              ("Recovered (R)", R, COLORS["R"])]:
        fig.add_trace(go.Scatter(x=t, y=arr, mode="lines", name=label,
                                  line=dict(color=col, width=2.5)), row=1, col=1)

    # Incidence
    fig.add_trace(go.Bar(x=t, y=incidence, name="Incidence",
                          marker_color=COLORS["Inc"], opacity=0.7), row=1, col=2)

    # Phase portrait
    fig.add_trace(go.Scatter(x=S, y=I, mode="lines", name="Phase (S,I)",
                              line=dict(color="#6366f1", width=2),
                              showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=[S[0]], y=[I[0]], mode="markers", name="Mulai",
                              marker=dict(color="#059669", size=10, symbol="circle"),
                              showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=[S[-1]], y=[I[-1]], mode="markers", name="Akhir",
                              marker=dict(color="#dc2626", size=10, symbol="square"),
                              showlegend=False), row=2, col=1)

    # Pie
    final_S = S[-1] / N * 100
    final_I = I[-1] / N * 100
    final_R = R[-1] / N * 100
    fig.add_trace(go.Pie(
        labels=["Susceptible", "Infectious", "Recovered"],
        values=[final_S, final_I, final_R],
        marker_colors=[COLORS["S"], COLORS["I"], COLORS["R"]],
        textinfo="label+percent",
        textfont=dict(size=11, color="#1e293b"),
        hole=0.4,
        showlegend=False
    ), row=2, col=2)

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, family="Syne", color="#0f172a")),
        plot_bgcolor="#f8fafc", paper_bgcolor="white",
        legend=dict(orientation="h", y=1.06, x=0,
                    font=dict(size=12, color="#1e293b"),
                    bgcolor="rgba(255,255,255,0.8)"),
        margin=dict(t=110, b=50, l=70, r=70), height=650,
        font=dict(color="#1e293b")
    )

    # Integer tick format for all xy axes — no "M" abbreviation
    int_axis = dict(gridcolor="#e2e8f0", tickformat=",d",
                    tickfont=dict(size=11, color="#334155"),
                    title_font=dict(size=12, color="#1e293b"))
    for ax in ["xaxis", "xaxis2", "xaxis3", "yaxis", "yaxis2", "yaxis3"]:
        fig.update_layout(**{ax: int_axis})
    # Pie (row=2,col=2) doesn't have xaxis4/yaxis4 in domain mode — skip those

    # Axis labels
    fig.update_xaxes(title_text="Hari", row=1, col=1)
    fig.update_xaxes(title_text="Hari", row=1, col=2)
    fig.update_xaxes(title_text="S (Susceptible)", row=2, col=1)
    fig.update_yaxes(title_text="Jumlah Individu", row=1, col=1)
    fig.update_yaxes(title_text="Kasus Baru / Hari", row=1, col=2)
    fig.update_yaxes(title_text="I (Infectious)", row=2, col=1)

    # Subplot title font color
    for ann in fig.layout.annotations:
        ann.font.color = "#0f172a"
        ann.font.size  = 13
    return fig


def plot_seir(t, S, E, I, R, N, title="Simulasi SEIR"):
    fig = go.Figure()
    for label, arr, col in [("Susceptible (S)", S, COLORS["S"]),
                              ("Exposed (E)", E, COLORS["E"]),
                              ("Infectious (I)", I, COLORS["I"]),
                              ("Recovered (R)", R, COLORS["R"])]:
        fig.add_trace(go.Scatter(x=t, y=arr / N * 100, mode="lines",
                                  name=label, line=dict(color=col, width=2.5)))
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, family="Syne", color="#0f172a")),
        xaxis=dict(title="Hari", gridcolor="#e2e8f0",
                   tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b")),
        yaxis=dict(title="% Populasi", gridcolor="#e2e8f0",
                   tickformat=".1f",
                   tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b")),
        plot_bgcolor="#f8fafc", paper_bgcolor="white",
        hovermode="x unified", margin=dict(t=70, b=40),
        legend=dict(orientation="h", y=1.02,
                    font=dict(size=12, color="#1e293b")),
        font=dict(color="#1e293b")
    )
    return fig


def plot_seird(t, S, E, I, R, D, N, title="Simulasi SEIRD"):
    fig = go.Figure()
    for label, arr, col in [("Susceptible (S)", S, COLORS["S"]),
                              ("Exposed (E)", E, COLORS["E"]),
                              ("Infectious (I)", I, COLORS["I"]),
                              ("Recovered (R)", R, COLORS["R"]),
                              ("Deceased (D)", D, COLORS["D"])]:
        fig.add_trace(go.Scatter(x=t, y=arr, mode="lines",
                                  name=label, line=dict(color=col, width=2.5)))
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, family="Syne", color="#0f172a")),
        xaxis=dict(title="Hari", gridcolor="#e2e8f0",
                   tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b")),
        yaxis=dict(title="Jumlah Individu", gridcolor="#e2e8f0",
                   tickformat=",d",
                   tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b")),
        plot_bgcolor="#f8fafc", paper_bgcolor="white",
        hovermode="x unified", margin=dict(t=70, b=40),
        legend=dict(orientation="h", y=1.02,
                    font=dict(size=12, color="#1e293b")),
        font=dict(color="#1e293b")
    )
    return fig


def plot_r0_heatmap():
    beta_vals = np.linspace(0.05, 0.8, 40)
    gamma_vals = np.linspace(0.02, 0.5, 40)
    B, G = np.meshgrid(beta_vals, gamma_vals)
    R0 = B / G

    fig = go.Figure(data=go.Heatmap(
        z=R0, x=beta_vals.round(3), y=gamma_vals.round(3),
        colorscale="RdYlGn_r",
        colorbar=dict(title="R₀"),
        zmin=0, zmax=8
    ))
    # R0=1 contour line
    fig.add_contour(z=R0, x=beta_vals, y=gamma_vals,
                    contours=dict(start=1, end=1, size=0.01, coloring="lines"),
                    line=dict(color="white", width=2.5, dash="dash"),
                    showscale=False, name="R₀=1")
    fig.update_layout(
        title=dict(text="Heatmap R₀ = β/γ<br><sup>Garis putih = ambang batas (R₀=1)</sup>",
                   font=dict(size=14, family="Syne")),
        xaxis_title="β (laju transmisi)",
        yaxis_title="γ (laju pemulihan)",
        margin=dict(t=80, b=40),
        paper_bgcolor="white", height=420
    )
    return fig


def plot_scenario_comparison(scenarios, N, days):
    """scenarios: list of dicts with keys: name, beta, gamma, color"""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Kurva Infeksi (I)", "Total Kasus (R)"],
                        horizontal_spacing=0.14)
    rows_data = []
    for sc in scenarios:
        t, S, I, R = run_sir(N, sc.get("I0", 10), sc["beta"], sc["gamma"], days)
        fig.add_trace(go.Scatter(x=t, y=I, mode="lines", name=sc["name"],
                                  line=dict(color=sc["color"], width=2.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=t, y=R, mode="lines", name=sc["name"],
                                  line=dict(color=sc["color"], width=2.5),
                                  showlegend=False), row=1, col=2)
        peak_i = I.max()
        peak_day = t[I.argmax()]
        R0 = sc["beta"] / sc["gamma"]
        rows_data.append({
            "Skenario": sc["name"],
            "R₀": round(R0, 2),
            "β": sc["beta"],
            "γ": sc["gamma"],
            "Puncak Infeksi": f"{peak_i:,.0f}",
            "Hari Puncak": int(peak_day),
            "Total Terinfeksi": f"{R[-1]:,.0f} ({R[-1]/N*100:.1f}%)"
        })
    int_ax = dict(gridcolor="#e2e8f0", tickformat=",d",
                  tickfont=dict(size=11, color="#334155"),
                  title_font=dict(size=12, color="#1e293b"))
    fig.update_layout(
        plot_bgcolor="#f8fafc", paper_bgcolor="white",
        margin=dict(t=70, b=50, l=70, r=70), height=420,
        legend=dict(orientation="h", y=1.12,
                    font=dict(size=11, color="#1e293b")),
        font=dict(color="#1e293b")
    )
    for ax in ["xaxis", "xaxis2", "yaxis", "yaxis2"]:
        fig.update_layout(**{ax: int_ax})
    fig.update_xaxes(title_text="Hari", title_font=dict(size=12, color="#1e293b"))
    fig.update_yaxes(title_text="Individu", row=1, col=1,
                     title_font=dict(size=12, color="#1e293b"))
    fig.update_yaxes(title_text="Individu", row=1, col=2,
                     title_font=dict(size=12, color="#1e293b"))
    for ann in fig.layout.annotations:
        ann.font.color = "#0f172a"
        ann.font.size  = 13
    return fig, pd.DataFrame(rows_data)


# ── Main Render ───────────────────────────────────────────────────────────

def render():
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">🦠 Topik B · Continuous Simulation</div>
        <h1>Model SIR Penyebaran<br>COVID-19</h1>
        <p class="hero-sub">
            Pemodelan dinamika epidemi COVID-19 menggunakan sistem persamaan diferensial
            biasa (ODE) Susceptible-Infectious-Recovered. Analisis puncak infeksi,
            herd immunity, dan dampak intervensi.
        </p>
        <div class="hero-chips">
            <span class="chip chip-green">🔬 ODE · scipy.integrate</span>
            <span class="chip chip-blue">📊 SIR / SEIR / SEIRD</span>
            <span class="chip chip-amber">📈 What-If Scenarios</span>
            <span class="chip chip-purple">🛡️ Herd Immunity Analysis</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Theory expander
    with st.expander("📚 Teori Model SIR – Klik untuk Buka", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            <div class="sec-label"><span class="sec-num">Persamaan Diferensial SIR</span><div class="sec-line"></div></div>
            <div class="formula-box">
Model SIR (Kermack-McKendrick, 1927):

  dS/dt = -β·S·I/N
  dI/dt =  β·S·I/N - γ·I
  dR/dt =  γ·I

Model SEIR (dengan inkubasi):
  dS/dt = -β·S·I/N
  dE/dt =  β·S·I/N - σ·E
  dI/dt =  σ·E - γ·I
  dR/dt =  γ·I

Model SEIRD (dengan mortalitas):
  dD/dt =  μ·I

Dimana:
  N = S + E + I + R (+ D) = konstan
  β = laju transmisi (contacts × prob. infeksi)
  γ = laju pemulihan (1/infectious period)
  σ = laju inkubasi (1/incubation period)
  μ = laju mortalitas (case fatality rate × γ)
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div class="sec-label"><span class="sec-num">Bilangan Reproduksi Dasar R₀</span><div class="sec-line"></div></div>
            <div class="formula-box">
Bilangan Reproduksi Dasar:
  R₀ = β / γ

Interpretasi:
  R₀ > 1 → epidemi menyebar
  R₀ = 1 → ambang batas (threshold)
  R₀ < 1 → epidemi mereda

Herd Immunity Threshold:
  p_c = 1 - 1/R₀

Contoh COVID-19 Varian Delta:
  β ≈ 0.3–0.5 per hari
  γ ≈ 0.1 per hari (10 hari infeksius)
  R₀ ≈ 3–5

Untuk R₀=4: p_c = 75% populasi
harus kebal agar transmisi terhenti

Efektif Reproductive Number:
  Rₜ = R₀ · S(t)/N
  Rₜ < 1 → infeksi mulai turun
            </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div class="success-box">
            <b>Metode Numerik:</b> scipy <code>solve_ivp</code> dengan Runge-Kutta orde 4/5 (RK45).
            Ukuran langkah adaptif memastikan akurasi dan stabilitas solusi ODE.
            </div>
            """, unsafe_allow_html=True)

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔬 Simulasi SIR",
        "🧬 Model SEIR",
        "💀 Model SEIRD",
        "📊 Analisis R₀",
        "⚖️ Komparasi Skenario"
    ])

    # ──────────────────── TAB 1: SIR ──────────────────────────────────────
    with tab1:
        st.markdown("### 🔬 Simulasi Model SIR Interaktif")
        st.markdown("""
        <div class="info-box">
        Model SIR membagi populasi menjadi tiga kompartemen: <b>Susceptible</b> (rentan),
        <b>Infectious</b> (menular), dan <b>Recovered</b> (pulih/kebal).
        Ubah parameter di bawah untuk melihat dinamika epidemi secara real-time.
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns([1, 2.5])
        with c1:
            st.markdown("**Parameter Populasi**")
            N_sir = st.number_input("Ukuran Populasi (N)", 1000, 10_000_000, 1_000_000,
                                     step=10000, format="%d", key="sir_N")
            I0_sir = st.number_input("Kasus Awal (I₀)", 1, 10000, 100,
                                      key="sir_I0")
            days_sir = st.slider("Durasi Simulasi (hari)", 30, 365, 200, 10, key="sir_days")

            st.markdown("**Parameter Epidemiologi**")
            beta_sir = st.slider("β – Laju Transmisi", 0.05, 1.0, 0.30, 0.01, key="sir_beta",
                                   help="β = rata-rata kontak efektif per hari")
            gamma_sir = st.slider("γ – Laju Pemulihan", 0.01, 0.5, 0.10, 0.01, key="sir_gamma",
                                    help="γ = 1 / periode infeksius")
            R0_sir = beta_sir / gamma_sir
            herd = (1 - 1 / R0_sir) * 100 if R0_sir > 1 else 0.0

            st.markdown(f"""
            <div style="background:{'#eff6ff' if R0_sir <= 1 else '#fef2f2'};
                 border:1px solid {'#c7d2fe' if R0_sir <= 1 else '#fecaca'};
                 border-radius:12px;padding:14px;margin-top:8px;">
                <div style="font-size:11px;font-weight:700;color:{'#2563eb' if R0_sir<=1 else '#dc2626'};
                     letter-spacing:0.08em;text-transform:uppercase;">Bilangan Reproduksi</div>
                <div style="font-family:'Syne',sans-serif;font-size:2.6rem;font-weight:800;
                     color:{'#1d4ed8' if R0_sir<=1 else '#b91c1c'};">
                    R₀ = {R0_sir:.2f}
                </div>
                <div style="font-size:12px;color:#475569;">
                    {'⚠️ Epidemi MENYEBAR (R₀ > 1)' if R0_sir > 1 else '✅ Epidemi MEREDA (R₀ ≤ 1)'}<br>
                    Herd immunity threshold: <b>{herd:.1f}%</b><br>
                    Periode infeksius: <b>{1/gamma_sir:.1f} hari</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            t, S, I, R = run_sir(N_sir, I0_sir, beta_sir, gamma_sir, days_sir)
            st.plotly_chart(plot_sir(t, S, I, R, N_sir,
                            f"SIR COVID-19 (N={N_sir:,}, R₀={R0_sir:.2f})"),
                            use_container_width=True)

        # Key metrics
        peak_I = I.max()
        peak_day = int(t[I.argmax()])
        total_infected = R[-1]
        attack_rate = total_infected / N_sir * 100

        st.markdown("""
        <div class="sec-label" style="margin-top:16px;">
            <span class="sec-num">Metrik Kunci Simulasi</span><div class="sec-line"></div>
        </div>
        """, unsafe_allow_html=True)
        cols = st.columns(4)
        metrics = [
            ("Puncak Infeksi", f"{peak_I:,.0f}", f"Hari ke-{peak_day}", "#dc2626"),
            ("Attack Rate", f"{attack_rate:.1f}%", f"{total_infected:,.0f} individu", "#d97706"),
            ("Sisa Rentan", f"{S[-1]/N_sir*100:.1f}%", f"{S[-1]:,.0f} individu", "#2563eb"),
            ("R₀", f"{R0_sir:.2f}", "β/γ", "#7c3aed"),
        ]
        for col, (label, val, sub, color) in zip(cols, metrics):
            with col:
                st.markdown(f"""
                <div class="mcard" style="border-left:4px solid {color};">
                    <div class="mcard-val" style="color:{color};">{val}</div>
                    <div class="mcard-label">{label}</div>
                    <div class="mcard-delta-up">{sub}</div>
                </div>
                """, unsafe_allow_html=True)

        # Download data
        df_sir = pd.DataFrame({
            "Hari": t, "Susceptible": S.round(1), "Infectious": I.round(1), "Recovered": R.round(1)
        })
        st.download_button(
            "⬇️ Download Data SIR (CSV)",
            data=df_sir.to_csv(index=False).encode("utf-8"),
            file_name="sir_simulation.csv", mime="text/csv"
        )

    # ──────────────────── TAB 2: SEIR ─────────────────────────────────────
    with tab2:
        st.markdown("### 🧬 Model SEIR — Dengan Periode Inkubasi")
        st.markdown("""
        <div class="info-box">
        Model SEIR menambahkan kompartemen <b>Exposed (E)</b> — individu yang sudah terinfeksi
        tetapi belum menular (dalam masa inkubasi). Ini lebih realistis untuk COVID-19
        yang memiliki periode inkubasi 5–14 hari.
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns([1, 2.5])
        with c1:
            N_seir = st.number_input("Populasi (N)", 1000, 10_000_000, 1_000_000,
                                      step=10000, key="seir_N")
            I0_seir = st.number_input("Kasus Infeksius Awal", 1, 10000, 50, key="seir_I0")
            E0_seir = st.number_input("Kasus Terpapar Awal (E₀)", 0, 10000, 100, key="seir_E0")
            days_seir = st.slider("Durasi (hari)", 30, 365, 200, 10, key="seir_days")
            beta_seir = st.slider("β – Laju Transmisi", 0.05, 1.0, 0.30, 0.01, key="seir_beta")
            gamma_seir = st.slider("γ – Laju Pemulihan", 0.01, 0.5, 0.10, 0.01, key="seir_gamma")
            incubation = st.slider("Periode Inkubasi (hari)", 1, 21, 5, 1, key="seir_incub",
                                    help="σ = 1/periode inkubasi")
            sigma_seir = 1.0 / incubation
            R0_seir = beta_seir / gamma_seir

            st.markdown(f"""
            <div style="background:#f0fdf4;border:1px solid #a7f3d0;border-radius:12px;padding:14px;margin-top:8px;">
                <div style="font-size:11px;font-weight:700;color:#059669;letter-spacing:0.08em;text-transform:uppercase;">Parameter SEIR</div>
                <div style="font-size:13px;color:#065f46;margin-top:6px;">
                    R₀ = β/γ = <b>{R0_seir:.2f}</b><br>
                    σ = 1/{incubation} = <b>{sigma_seir:.3f}/hari</b><br>
                    Inkubasi: <b>{incubation} hari</b><br>
                    Infeksius: <b>{1/gamma_seir:.1f} hari</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            t_s, S_s, E_s, I_s, R_s = run_seir(N_seir, I0_seir, E0_seir,
                                                  beta_seir, gamma_seir, sigma_seir, days_seir)
            st.plotly_chart(plot_seir(t_s, S_s, E_s, I_s, R_s, N_seir,
                            f"SEIR Model (Inkubasi={incubation} hari, R₀={R0_seir:.2f})"),
                            use_container_width=True)

        # SIR vs SEIR comparison
        st.markdown("#### 📊 Perbandingan SIR vs SEIR")
        st.markdown("""
        <div class="info-box">
        Pengaruh periode inkubasi: model SEIR menggeser puncak infeksi lebih lambat
        dan memperhalus kurva dibanding SIR sederhana.
        </div>
        """, unsafe_allow_html=True)

        t_sir_cmp, _, I_sir_cmp, _ = run_sir(N_seir, I0_seir, beta_seir, gamma_seir, days_seir)
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Scatter(x=t_sir_cmp, y=I_sir_cmp, mode="lines",
                                      name="SIR – Infectious",
                                      line=dict(color="#dc2626", width=2.5, dash="dash")))
        fig_cmp.add_trace(go.Scatter(x=t_s, y=I_s, mode="lines",
                                      name="SEIR – Infectious",
                                      line=dict(color="#7c3aed", width=2.5)))
        fig_cmp.add_trace(go.Scatter(x=t_s, y=E_s, mode="lines",
                                      name="SEIR – Exposed",
                                      line=dict(color="#d97706", width=2, dash="dot")))
        fig_cmp.update_layout(
            title=dict(text="SIR vs SEIR: Kurva Infeksi", font=dict(size=14, family="Syne")),
            xaxis=dict(title="Hari", gridcolor="#e2e8f0"),
            yaxis=dict(title="Jumlah Individu", gridcolor="#e2e8f0"),
            plot_bgcolor="#f8fafc", paper_bgcolor="white",
            hovermode="x unified", legend=dict(orientation="h", y=1.05),
            margin=dict(t=70, b=40)
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Puncak SIR", f"{I_sir_cmp.max():,.0f}", f"Hari ke-{int(t_sir_cmp[I_sir_cmp.argmax()])}")
        c2.metric("Puncak SEIR", f"{I_s.max():,.0f}", f"Hari ke-{int(t_s[I_s.argmax()])}")
        c3.metric("Selisih Puncak", f"{int(t_s[I_s.argmax()]) - int(t_sir_cmp[I_sir_cmp.argmax()])} hari",
                  "Akibat inkubasi")

    # ──────────────────── TAB 3: SEIRD ────────────────────────────────────
    with tab3:
        st.markdown("### 💀 Model SEIRD — Dengan Mortalitas")
        st.markdown("""
        <div class="info-box">
        Model SEIRD memperluas SEIR dengan kompartemen <b>Deceased (D)</b>.
        Parameter μ (laju mortalitas) mencerminkan case fatality rate (CFR).
        Berguna untuk memproyeksikan beban kematian dan kapasitas rumah sakit.
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns([1, 2.5])
        with c1:
            N_d = st.number_input("Populasi (N)", 1000, 10_000_000, 1_000_000,
                                   step=10000, key="seird_N")
            I0_d = st.number_input("Infeksius Awal", 1, 10000, 50, key="seird_I0")
            E0_d = st.number_input("Terpapar Awal (E₀)", 0, 10000, 100, key="seird_E0")
            days_d = st.slider("Durasi (hari)", 30, 365, 200, 10, key="seird_days")
            beta_d = st.slider("β – Transmisi", 0.05, 1.0, 0.30, 0.01, key="seird_beta")
            gamma_d = st.slider("γ – Pemulihan", 0.01, 0.5, 0.10, 0.01, key="seird_gamma")
            incub_d = st.slider("Inkubasi (hari)", 1, 21, 5, 1, key="seird_incub")
            sigma_d = 1.0 / incub_d
            cfr = st.slider("CFR – Case Fatality Rate (%)", 0.1, 10.0, 1.5, 0.1,
                             key="seird_cfr", help="Persentase kasus yang berakhir kematian")
            mu_d = (cfr / 100) * gamma_d
            R0_d = beta_d / gamma_d

            st.markdown(f"""
            <div style="background:#fdf4ff;border:1px solid #e9d5ff;border-radius:12px;padding:14px;margin-top:8px;">
                <div style="font-size:11px;font-weight:700;color:#7c3aed;letter-spacing:0.08em;text-transform:uppercase;">Parameter SEIRD</div>
                <div style="font-size:13px;color:#4c1d95;margin-top:6px;">
                    R₀ = <b>{R0_d:.2f}</b><br>
                    CFR = <b>{cfr:.1f}%</b><br>
                    μ = {cfr/100:.3f} × {gamma_d:.2f} = <b>{mu_d:.4f}/hari</b><br>
                    IFR est. ≈ <b>{cfr * 0.6:.2f}%</b> (asumsi 40% under-reported)
                </div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            t_d, S_d, E_d, I_d, R_d, D_d = run_seird(N_d, I0_d, E0_d,
                                                         beta_d, gamma_d, sigma_d, mu_d, days_d)
            st.plotly_chart(plot_seird(t_d, S_d, E_d, I_d, R_d, D_d, N_d,
                            f"SEIRD — CFR={cfr:.1f}%, R₀={R0_d:.2f}"),
                            use_container_width=True)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Kematian", f"{D_d[-1]:,.0f}", f"{D_d[-1]/N_d*100:.2f}% populasi")
        col2.metric("Total Pulih", f"{R_d[-1]:,.0f}", f"{R_d[-1]/N_d*100:.1f}% populasi")
        col3.metric("Puncak Infeksi", f"{I_d.max():,.0f}", f"Hari ke-{int(t_d[I_d.argmax()])}")
        col4.metric("IFR Realisasi", f"{D_d[-1]/(R_d[-1]+D_d[-1]+1e-9)*100:.2f}%", "D/(R+D)")

        # Mortality curve detail
        st.markdown("#### 📈 Kurva Kematian Harian")
        daily_deaths = np.diff(D_d, prepend=D_d[0])
        daily_deaths = np.maximum(daily_deaths, 0)
        fig_deaths = go.Figure()
        fig_deaths.add_trace(go.Bar(x=t_d, y=daily_deaths,
                                     name="Kematian Harian",
                                     marker_color="#7c3aed", opacity=0.8))
        fig_deaths.add_trace(go.Scatter(x=t_d, y=D_d, mode="lines",
                                         name="Total Kematian",
                                         line=dict(color="#4c1d95", width=2.5),
                                         yaxis="y2"))
        fig_deaths.update_layout(
            title=dict(text="Kematian Harian & Kumulatif",
                       font=dict(size=14, family="Syne", color="#0f172a")),
            xaxis=dict(title="Hari", gridcolor="#e2e8f0",
                       tickfont=dict(size=11, color="#334155"),
                       title_font=dict(size=12, color="#1e293b")),
            yaxis=dict(title="Kematian Harian", gridcolor="#e2e8f0",
                       tickformat=",d",
                       tickfont=dict(size=11, color="#334155"),
                       title_font=dict(size=12, color="#1e293b")),
            yaxis2=dict(title="Kematian Kumulatif", overlaying="y", side="right",
                        tickformat=",d",
                        tickfont=dict(size=11, color="#334155"),
                        title_font=dict(size=12, color="#1e293b")),
            plot_bgcolor="#f8fafc", paper_bgcolor="white",
            legend=dict(orientation="h", y=1.05,
                        font=dict(size=12, color="#1e293b")),
            margin=dict(t=70, b=40),
            font=dict(color="#1e293b")
        )
        st.plotly_chart(fig_deaths, use_container_width=True)

    # ──────────────────── TAB 4: R₀ Analysis ──────────────────────────────
    with tab4:
        st.markdown("### 📊 Analisis Bilangan Reproduksi R₀")
        st.markdown("""
        <div class="info-box">
        R₀ adalah rata-rata jumlah infeksi baru yang dihasilkan satu kasus dalam populasi yang
        seluruhnya rentan. R₀ menentukan apakah wabah akan tumbuh (R₀>1) atau mereda (R₀<1).
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1.5])
        with c1:
            st.plotly_chart(plot_r0_heatmap(), use_container_width=True)

        with c2:
            st.markdown("#### 🛡️ Kalkulator Herd Immunity")
            R0_calc = st.slider("R₀ target", 0.5, 10.0, 3.5, 0.1, key="r0_calc")
            herd_pct = max(0, (1 - 1/R0_calc) * 100) if R0_calc > 1 else 0.0
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#eff6ff,#eef2ff);
                 border:1px solid #c7d2fe;border-radius:16px;padding:24px;margin:10px 0;">
                <div style="font-size:11px;font-weight:700;color:#6366f1;letter-spacing:0.1em;text-transform:uppercase;">
                    Herd Immunity Threshold
                </div>
                <div style="font-family:'Syne',sans-serif;font-size:3rem;font-weight:800;color:#2563eb;margin:8px 0;">
                    {herd_pct:.1f}%
                </div>
                <div style="font-size:13px;color:#475569;">
                    Dengan R₀={R0_calc:.1f}, butuh <b>{herd_pct:.1f}%</b> populasi kebal<br>
                    Contoh 1 juta orang: ~<b>{herd_pct/100*1_000_000:,.0f}</b> orang
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### 📉 Dampak Intervensi pada Reff")
            st.markdown("""
            <div class="formula-box">
Intervensi menurunkan β efektif:

Masking: β_eff = β × (1 - 0.6)
Lockdown: β_eff = β × (1 - 0.7)
Vaksinasi (p%): Reff = R₀ × (1-p)
Kombinasi: multiplicative

Syarat: Reff < 1 untuk hentikan epidemi
            </div>
            """, unsafe_allow_html=True)

        # Sensitivity: how different interventions affect peak
        st.markdown("#### 🔬 Sensitivity Analysis — Dampak Intervensi pada Puncak Infeksi")
        N_sa = 1_000_000
        beta_base = 0.30
        gamma_base = 0.10
        days_sa = 200
        I0_sa = 100

        interventions = [
            ("Tanpa Intervensi",    beta_base,          gamma_base, "#dc2626"),
            ("Masking (60% eff.)",  beta_base * 0.40,   gamma_base, "#f97316"),
            ("Lockdown (70% eff.)", beta_base * 0.30,   gamma_base, "#eab308"),
            ("Vaksin 50%",          beta_base * 0.50,   gamma_base, "#22c55e"),
            ("Vaksin 70%",          beta_base * 0.30,   gamma_base, "#0ea5e9"),
            ("Vaksin 70% + Mask",   beta_base * 0.30 * 0.40, gamma_base, "#6366f1"),
        ]

        fig_sa, df_sa = plot_scenario_comparison(
            [{"name": n, "beta": b, "gamma": g, "color": c, "I0": I0_sa}
             for n, b, g, c in interventions],
            N_sa, days_sa
        )
        st.plotly_chart(fig_sa, use_container_width=True)
        st.dataframe(df_sa, use_container_width=True, hide_index=True)

    # ──────────────────── TAB 5: Scenario Comparison ──────────────────────
    with tab5:
        st.markdown("### ⚖️ Komparasi 5 Skenario COVID-19")
        st.markdown("""
        <div class="info-box">
        Bandingkan 5 skenario berbeda untuk melihat dampak intervensi secara kuantitatif.
        Sesuaikan parameter populasi dan intervensi masing-masing skenario.
        </div>
        """, unsafe_allow_html=True)

        N_sc = st.number_input("Populasi (semua skenario)", 10000, 10_000_000, 1_000_000,
                                step=10000, key="sc_N")
        days_sc = st.slider("Durasi Simulasi (hari)", 60, 365, 200, key="sc_days")
        I0_sc = st.number_input("Kasus Awal", 1, 10000, 100, key="sc_I0")

        st.markdown("#### Definisikan Parameter Skenario")
        default_scenarios = [
            {"name": "Skenario 1: No Intervention",       "beta": 0.40, "gamma": 0.10, "color": "#dc2626"},
            {"name": "Skenario 2: Masking Saja",          "beta": 0.16, "gamma": 0.10, "color": "#f97316"},
            {"name": "Skenario 3: Vaksin 50%",            "beta": 0.20, "gamma": 0.10, "color": "#eab308"},
            {"name": "Skenario 4: Vaksin 70% + Masking",  "beta": 0.048, "gamma": 0.10, "color": "#22c55e"},
            {"name": "Skenario 5: Vaksin 70% + Lockdown", "beta": 0.036, "gamma": 0.10, "color": "#2563eb"},
        ]

        user_scenarios = []
        cols_sc = st.columns(len(default_scenarios))
        for col, sc_def in zip(cols_sc, default_scenarios):
            with col:
                sc_name = sc_def["name"].split(":")[0]
                st.markdown(f"**{sc_name}**")
                b = st.number_input("β", 0.01, 1.0, sc_def["beta"], 0.01,
                                     key=f"b_{sc_name}", format="%.3f")
                g = st.number_input("γ", 0.01, 0.5, sc_def["gamma"], 0.01,
                                     key=f"g_{sc_name}", format="%.3f")
                user_scenarios.append({
                    "name": sc_def["name"], "beta": b, "gamma": g,
                    "color": sc_def["color"], "I0": int(I0_sc)
                })

        fig_sc, df_sc = plot_scenario_comparison(user_scenarios, N_sc, days_sc)
        st.plotly_chart(fig_sc, use_container_width=True)

        st.markdown("#### 📋 Tabel Ringkasan Skenario")
        st.dataframe(df_sc.style.highlight_min(subset=["Hari Puncak"], color="#bbf7d0"),
                     use_container_width=True, hide_index=True)

        # Export
        rows_exp = []
        for sc in user_scenarios:
            t_e, S_e, I_e, R_e = run_sir(N_sc, sc["I0"], sc["beta"], sc["gamma"], days_sc)
            for ti, si, ii, ri in zip(t_e, S_e, I_e, R_e):
                rows_exp.append({"Skenario": sc["name"], "Hari": round(ti),
                                  "S": round(si), "I": round(ii), "R": round(ri)})
        df_exp = pd.DataFrame(rows_exp)
        st.download_button(
            "⬇️ Download Semua Skenario (CSV)",
            data=df_exp.to_csv(index=False).encode("utf-8"),
            file_name="sir_scenarios.csv", mime="text/csv"
        )

        st.markdown("""
        <div class="success-box">
        <b>💡 Kesimpulan Model SIR:</b><br>
        • Tanpa intervensi, COVID-19 dengan R₀≈4 dapat menginfeksi 75%+ populasi.<br>
        • Masking saja (efektivitas 60%) mampu menurunkan puncak infeksi secara signifikan.<br>
        • Kombinasi vaksinasi 70% + masking hampir menghentikan penularan (Reff ≈ 0.48).<br>
        • Model SIR menunjukkan bahwa intervensi dini paling efektif — semakin terlambat,
          semakin besar jumlah kasus yang sudah terjadi sebelum kurva diratakan.
        </div>
        """, unsafe_allow_html=True)
