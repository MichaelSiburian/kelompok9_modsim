import streamlit as st
import numpy as np
from scipy import stats, integrate
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd


# ── Core Monte Carlo Functions ─────────────────────────────────────────────

def mc_estimate_pi(n_samples, seed=42):
    """Estimasi π dengan metode lingkaran-persegi."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n_samples)
    y = rng.uniform(-1, 1, n_samples)
    dist = x**2 + y**2
    inside = dist <= 1.0
    pi_est = 4 * np.mean(inside)
    error  = abs(pi_est - np.pi)
    return x, y, inside, pi_est, error


def mc_integral_1d(func, a, b, n_samples, seed=42):
    """Estimasi integral 1D: ∫_a^b f(x)dx."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(a, b, n_samples)
    fx = func(x)
    integral = (b - a) * np.mean(fx)
    se = (b - a) * np.std(fx) / np.sqrt(n_samples)
    ci_low, ci_high = integral - 1.96*se, integral + 1.96*se
    return integral, se, ci_low, ci_high, x, fx


def mc_integral_2d(func, x_range, y_range, n_samples, seed=42):
    """Estimasi integral 2D: ∬f(x,y)dxdy."""
    rng = np.random.default_rng(seed)
    a, b = x_range
    c, d = y_range
    x = rng.uniform(a, b, n_samples)
    y = rng.uniform(c, d, n_samples)
    fxy = func(x, y)
    volume = (b-a)*(d-c)
    integral = volume * np.mean(fxy)
    se = volume * np.std(fxy) / np.sqrt(n_samples)
    ci_low, ci_high = integral - 1.96*se, integral + 1.96*se
    return integral, se, ci_low, ci_high, x, y, fxy


def mc_convergence(func_mc, n_max, n_steps=100, seed=42):
    """Hitung konvergensi estimasi terhadap jumlah sample."""
    sizes = np.unique(np.logspace(1, np.log10(n_max), n_steps).astype(int))
    estimates = []
    ci_lows = []
    ci_highs = []
    for n in sizes:
        est, se, cl, ch, *_ = func_mc(n)
        estimates.append(est)
        ci_lows.append(cl)
        ci_highs.append(ch)
    return sizes, np.array(estimates), np.array(ci_lows), np.array(ci_highs)


def mc_stratified(func, a, b, n_samples, n_strata, seed=42):
    """Stratified sampling untuk varians lebih rendah."""
    rng = np.random.default_rng(seed)
    stratum_size = n_samples // n_strata
    edges = np.linspace(a, b, n_strata + 1)
    all_x, all_fx, sub_ests = [], [], []
    for i in range(n_strata):
        xi = rng.uniform(edges[i], edges[i+1], stratum_size)
        fxi = func(xi)
        all_x.extend(xi)
        all_fx.extend(fxi)
        sub_ests.append((edges[i+1] - edges[i]) * np.mean(fxi))
    integral = sum(sub_ests)
    se = np.std(all_fx) / np.sqrt(n_samples) * (b - a)
    return integral, se, np.array(all_x), np.array(all_fx)


def mc_importance_sampling(n_samples, seed=42):
    """Importance sampling untuk estimasi π dengan proposal distribution."""
    rng = np.random.default_rng(seed)
    # Sample dari Normal(0, 0.5) sebagai proposal
    x = rng.normal(0, 0.7, n_samples)
    y = rng.normal(0, 0.7, n_samples)
    mask = (np.abs(x) <= 1) & (np.abs(y) <= 1)
    x_f, y_f = x[mask], y[mask]
    inside = x_f**2 + y_f**2 <= 1
    return x_f, y_f, inside


# ── Plotting Functions ─────────────────────────────────────────────────────

def plot_pi_estimation(x, y, inside, pi_est, n_vis=3000):
    """Scatter plot estimasi π."""
    idx = np.random.choice(len(x), min(n_vis, len(x)), replace=False)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x[idx][~inside[idx]], y=y[idx][~inside[idx]],
        mode="markers", name=f"Luar Lingkaran ({(~inside).sum():,})",
        marker=dict(color="#e2e8f0", size=3, opacity=0.7)
    ))
    fig.add_trace(go.Scatter(
        x=x[idx][inside[idx]], y=y[idx][inside[idx]],
        mode="markers", name=f"Dalam Lingkaran ({inside.sum():,})",
        marker=dict(color="#2563eb", size=3, opacity=0.7)
    ))
    theta = np.linspace(0, 2*np.pi, 300)
    fig.add_trace(go.Scatter(
        x=np.cos(theta), y=np.sin(theta),
        mode="lines", name="Unit Circle",
        line=dict(color="#dc2626", width=2.5)
    ))
    fig.update_layout(
        title=dict(
            text=f"Estimasi Pi via Monte Carlo<br><sup>Pi ≈ {pi_est:.6f} | Error = {abs(pi_est-np.pi):.6f} | n = {len(x):,}</sup>",
            font=dict(size=15, family="Syne", color="#0f172a")
        ),
        xaxis=dict(range=[-1.1, 1.1], gridcolor="#e2e8f0", title="x",
                   tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b")),
        yaxis=dict(range=[-1.1, 1.1], gridcolor="#e2e8f0", title="y",
                   scaleanchor="x",
                   tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b")),
        plot_bgcolor="#f8fafc", paper_bgcolor="white",
        margin=dict(t=80, b=40),
        legend=dict(orientation="h", y=1.0,
                    font=dict(size=12, color="#1e293b")),
        font=dict(color="#1e293b")
    )
    return fig


def plot_convergence(sizes, estimates, ci_lows, ci_highs, true_val, title="Konvergensi Estimasi Monte Carlo"):
    fig = go.Figure()
    fig.add_hline(y=true_val, line_dash="dash", line_color="#059669",
                  annotation_text=f"Nilai Eksak = {true_val:.6f}",
                  annotation_font=dict(color="#065f46", size=12))
    fig.add_trace(go.Scatter(
        x=sizes, y=ci_highs, fill=None, mode="lines",
        line=dict(color="rgba(37,99,235,0.1)"), showlegend=False, name="CI Upper"
    ))
    fig.add_trace(go.Scatter(
        x=sizes, y=ci_lows, fill="tonexty", mode="lines",
        line=dict(color="rgba(37,99,235,0.1)"),
        fillcolor="rgba(37,99,235,0.1)", name="95% CI"
    ))
    fig.add_trace(go.Scatter(
        x=sizes, y=estimates, mode="lines+markers",
        line=dict(color="#2563eb", width=2.5),
        marker=dict(size=4), name="Estimasi MC"
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, family="Syne", color="#0f172a")),
        xaxis=dict(type="log", title="Jumlah Sampel (N)", gridcolor="#e2e8f0",
                   tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b")),
        yaxis=dict(title="Estimasi", gridcolor="#e2e8f0",
                   tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b")),
        plot_bgcolor="#f8fafc", paper_bgcolor="white",
        hovermode="x unified", margin=dict(t=60, b=40),
        legend=dict(font=dict(size=12, color="#1e293b")),
        font=dict(color="#1e293b")
    )
    return fig


def plot_integral_1d(func, a, b, x_samples, label="f(x)"):
    x_plot = np.linspace(a, b, 500)
    fx_plot = func(x_plot)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_plot, y=fx_plot, mode="lines", name=label,
        line=dict(color="#2563eb", width=3),
        fill="tozeroy", fillcolor="rgba(37,99,235,0.1)"
    ))
    fx_samp = func(x_samples)
    fig.add_trace(go.Scatter(
        x=x_samples, y=fx_samp, mode="markers", name="Sampel MC",
        marker=dict(color="#dc2626", size=4, opacity=0.5)
    ))
    fig.update_layout(
        title=dict(text=f"Estimasi Integral 1D: ∫ {label} dx dari [{a},{b}]",
                   font=dict(size=14, family="Syne", color="#0f172a")),
        xaxis_title="x", yaxis_title="f(x)",
        xaxis=dict(tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b"),
                   gridcolor="#e2e8f0"),
        yaxis=dict(tickfont=dict(size=11, color="#334155"),
                   title_font=dict(size=12, color="#1e293b"),
                   gridcolor="#e2e8f0"),
        plot_bgcolor="#f8fafc", paper_bgcolor="white",
        margin=dict(t=60, b=40),
        legend=dict(font=dict(size=12, color="#1e293b")),
        font=dict(color="#1e293b")
    )
    return fig


def plot_2d_mc(x, y, fxy, x_range, y_range, func_name="f(x,y)"):
    # Surface plot of true function
    xg = np.linspace(x_range[0], x_range[1], 60)
    yg = np.linspace(y_range[0], y_range[1], 60)
    Xg, Yg = np.meshgrid(xg, yg)

    fig = make_subplots(rows=1, cols=2,
                        specs=[[{"type": "scatter3d"}, {"type": "scatter"}]],
                        subplot_titles=["Fungsi 3D (Surface)", "Titik Sampel MC (Top View)"])

    from importlib import import_module
    return fig  # placeholder — surface handled inline


def plot_error_distribution(n_trials=500, n_each=1000, seed=42):
    """Distribusi error dari banyak estimasi independen."""
    rng = np.random.default_rng(seed)
    errors = []
    for trial in range(n_trials):
        x_ = rng.uniform(-1, 1, n_each)
        y_ = rng.uniform(-1, 1, n_each)
        pi_ = 4 * np.mean(x_**2 + y_**2 <= 1)
        errors.append(pi_ - np.pi)

    errors = np.array(errors)
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Distribusi Error", "Q-Q Plot vs Normal"])

    # Histogram
    fig.add_trace(go.Histogram(
        x=errors, nbinsx=40, name="Error",
        marker_color="#2563eb", opacity=0.7,
        histnorm="probability density"
    ), row=1, col=1)

    # Fitted normal
    mu_e, std_e = np.mean(errors), np.std(errors)
    x_norm = np.linspace(errors.min(), errors.max(), 200)
    y_norm = stats.norm.pdf(x_norm, mu_e, std_e)
    fig.add_trace(go.Scatter(x=x_norm, y=y_norm, mode="lines",
                              line=dict(color="#dc2626", width=2.5),
                              name=f"Normal(μ={mu_e:.4f}, σ={std_e:.4f})"), row=1, col=1)

    # Q-Q
    qq = stats.probplot(errors, dist="norm")
    fig.add_trace(go.Scatter(x=qq[0][0], y=qq[0][1], mode="markers",
                              marker=dict(color="#2563eb", size=4), name="Q-Q Data"), row=1, col=2)
    fig.add_trace(go.Scatter(x=qq[0][0], y=qq[1][0]*qq[0][0]+qq[1][1],
                              mode="lines", line=dict(color="#dc2626", width=2), name="Garis Referensi"), row=1, col=2)

    fig.update_layout(
        title=dict(text=f"Distribusi Error Estimasi π ({n_trials} percobaan, n={n_each}/percobaan)",
                   font=dict(size=14, family="Syne")),
        plot_bgcolor="#f8fafc", paper_bgcolor="white",
        margin=dict(t=80, b=40), showlegend=False
    )
    for ax in ["xaxis", "xaxis2", "yaxis", "yaxis2"]:
        fig.update_layout(**{ax: dict(gridcolor="#e2e8f0")})
    return fig, mu_e, std_e


# ── Main Render ────────────────────────────────────────────────────────────

def render():
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">🎲 Topik C · Monte Carlo Simulation</div>
        <h1>Estimasi Integral<br>Multidimensi Monte Carlo</h1>
        <p class="hero-sub">
            Menggunakan metode sampling acak berulang untuk mengestimasi integral
            yang sulit atau tidak mungkin dihitung secara analitik.
            Dilengkapi analisis konvergensi, variance reduction, dan distribusi error.
        </p>
        <div class="hero-chips">
            <span class="chip chip-amber">🎲 Random Sampling</span>
            <span class="chip chip-blue">📐 Estimasi π</span>
            <span class="chip chip-green">📈 Convergence Analysis</span>
            <span class="chip chip-purple">🔬 Variance Reduction</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Theory
    with st.expander("📚 Teori Monte Carlo – Klik untuk Buka", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            <div class="sec-label"><span class="sec-num">Dasar Teoritis</span><div class="sec-line"></div></div>
            <div class="formula-box">
Integral 1D:
  I = ∫_a^b f(x) dx ≈ (b-a)/N · Σ f(xᵢ)
  dimana xᵢ ~ Uniform(a,b)

Integral 2D:
  I = ∬ f(x,y) dxdy
    ≈ (b-a)(d-c)/N · Σ f(xᵢ,yᵢ)

Estimasi π (metode hit-or-miss):
  π ≈ 4 · (titik dalam lingkaran) / N
  xᵢ,yᵢ ~ Uniform(-1,1)

Standard Error:
  SE = σ_f / √N
  (SE ∝ 1/√N → perlu 100× sampel
  untuk 10× lebih akurat)
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div class="sec-label"><span class="sec-num">Law of Large Numbers & CLT</span><div class="sec-line"></div></div>
            <div class="formula-box">
Law of Large Numbers:
  lim(N→∞) (1/N)Σf(xᵢ) = E[f(X)] = I/(b-a)

Central Limit Theorem:
  √N · (Î - I) / σ_f → Normal(0,1)

95% Confidence Interval:
  [Î - 1.96·SE, Î + 1.96·SE]

Variance Reduction Techniques:
  1. Stratified Sampling
     → Bagi domain jadi strata
  2. Importance Sampling
     → Sampel lebih banyak di area
       kontribusi besar
  3. Antithetic Variates
     → Pakai pasangan (xᵢ, 1-xᵢ)
  4. Control Variates
     → Kurangi varians dengan
       fungsi yang diketahui
            </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div class="success-box">
            <b>Keunggulan Monte Carlo:</b><br>
            • Efisien untuk dimensi tinggi (curse of dimensionality tidak berlaku)<br>
            • Mudah diimplementasikan<br>
            • Error ∝ 1/√N (independent dari dimensi)
            </div>
            """, unsafe_allow_html=True)

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎯 Estimasi Pi",
        "📐 Integral 1D",
        "🌐 Integral 2D / 3D",
        "📉 Analisis Konvergensi",
        "🔬 Variance Reduction"
    ])

    # ──────────────────── TAB 1: Estimasi π ───────────────────────────────
    with tab1:
        st.markdown("### 🎯 Estimasi Pi dengan Metode Hit-or-Miss")
        st.markdown("""
        <div class="info-box">
        Titik-titik acak dilempar ke persegi [-1,1]×[-1,1].
        Perbandingan titik dalam lingkaran unit terhadap total → π/4.
        Ini adalah demonstrasi klasik Monte Carlo!
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns([1, 2])
        with c1:
            n_pi = st.select_slider(
                "Jumlah Sampel",
                options=[100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000],
                value=10000, key="pi_n"
            )
            seed_pi = st.number_input("Random Seed", 0, 9999, 42, key="pi_seed")

            x_pi, y_pi, inside_pi, pi_est, err_pi = mc_estimate_pi(n_pi, seed_pi)
            pct_inside = inside_pi.mean() * 100

            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#eff6ff,#eef2ff);
                 border:1px solid #c7d2fe;border-radius:14px;padding:20px;margin-top:10px;">
                <div style="font-size:11px;color:#6366f1;font-weight:700;
                     letter-spacing:0.1em;text-transform:uppercase;">Hasil Estimasi</div>
                <div style="font-family:'Syne',sans-serif;font-size:2.4rem;
                     font-weight:800;color:#2563eb;margin:6px 0;">
                    π ≈ {pi_est:.6f}
                </div>
                <div style="font-size:13px;color:#475569;">
                    Nilai eksak: π = {np.pi:.6f}<br>
                    <b>Error absolut: {err_pi:.6f}</b><br>
                    Error relatif: {err_pi/np.pi*100:.4f}%<br>
                    Titik dalam lingkaran: {inside_pi.sum():,}/{n_pi:,}
                    ({pct_inside:.2f}%)<br>
                    4 × {pct_inside:.4f}% = <b>{pi_est:.4f}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Teori:** Error ~ 1/√N")
            expected_err = 1.0 / np.sqrt(n_pi)
            st.metric("Expected SE", f"~{expected_err:.4f}", f"actual err = {err_pi:.4f}")

        with c2:
            st.plotly_chart(plot_pi_estimation(x_pi, y_pi, inside_pi, pi_est), use_container_width=True)

        # Konvergensi π
        st.markdown("#### 📈 Konvergensi Estimasi π vs Jumlah Sampel")

        @st.cache_data
        def pi_conv_cached(n_max, seed):
            def pi_mc(n):
                rng = np.random.default_rng(seed)
                x_ = rng.uniform(-1,1,n); y_ = rng.uniform(-1,1,n)
                inside_ = x_**2+y_**2 <= 1
                pi_ = 4*np.mean(inside_)
                se_ = 4*np.std(inside_)/np.sqrt(n)
                return pi_, se_, pi_-1.96*se_, pi_+1.96*se_
            return mc_convergence(pi_mc, n_max, 80, seed)

        sz, ests, cil, cih = pi_conv_cached(min(n_pi, 100_000), seed_pi)
        st.plotly_chart(plot_convergence(sz, ests, cil, cih, np.pi,
                        "Konvergensi Estimasi π — LLN Demo"), use_container_width=True)

        # Error distribution
        st.markdown("#### 📊 Distribusi Error (Central Limit Theorem)")
        n_trials_err = st.slider("Jumlah Percobaan Independen", 50, 2000, 500, 50, key="err_trials")
        n_each_err   = st.select_slider("Sampel per Percobaan", [100,500,1000,5000], 1000, key="err_each")
        fig_err, mu_e, std_e = plot_error_distribution(n_trials_err, n_each_err, seed_pi)
        st.plotly_chart(fig_err, use_container_width=True)
        st.markdown(f"""
        <div class="info-box">
        <b>Central Limit Theorem terbukti:</b> Distribusi error mendekati Normal(μ≈{mu_e:.4f}, σ≈{std_e:.4f}).
        Karena N={n_each_err:,}, SE teoritis = {1/np.sqrt(n_each_err):.4f}. Empiris: {std_e:.4f}
        (expected SE × correction ≈ {std_e/(4*np.sqrt((1-(np.pi/4))*(np.pi/4)/n_each_err)):.2f}×)
        </div>
        """, unsafe_allow_html=True)

    # ──────────────────── TAB 2: Integral 1D ──────────────────────────────
    with tab2:
        st.markdown("### ∫ Estimasi Integral 1D")
        st.markdown("""
        <div class="info-box">
        Pilih fungsi dan interval untuk mengestimasi integral secara Monte Carlo.
        Dibandingkan dengan nilai analitik (jika tersedia) atau scipy.integrate.
        </div>
        """, unsafe_allow_html=True)

        func_options = {
            "sin(x)":       (lambda x: np.sin(x),          0, np.pi,   "sin(x)"),
            "exp(-x²)":     (lambda x: np.exp(-x**2),      0, 1,       "exp(-x²)"),
            "sin(x²)":      (lambda x: np.sin(x**2),       0, np.pi,   "sin(x²)"),
            "x·cos(x)":     (lambda x: x*np.cos(x),        0, np.pi,   "x·cos(x)"),
            "1/(1+x²)":     (lambda x: 1/(1+x**2),         0, 1,       "1/(1+x²)"),
            "√(1-x²)":      (lambda x: np.sqrt(np.maximum(0,1-x**2)), 0, 1, "√(1-x²)"),
        }

        c1, c2 = st.columns([1, 2.5])
        with c1:
            chosen = st.selectbox("Pilih Fungsi", list(func_options.keys()), key="int1d_func")
            func1d, a_def, b_def, func_label = func_options[chosen]
            a_1d = st.number_input("Batas Bawah (a)", value=float(a_def), key="int1d_a")
            b_1d = st.number_input("Batas Atas (b)",  value=float(b_def), key="int1d_b")
            n_1d = st.select_slider("Jumlah Sampel", [1000,5000,10000,50000,100000,500000], 10000, key="int1d_n")
            seed_1d = st.number_input("Seed", 0, 9999, 42, key="int1d_seed")

            est_1d, se_1d, cl_1d, ch_1d, xs_1d, fxs_1d = mc_integral_1d(func1d, a_1d, b_1d, n_1d, seed_1d)

            # True value from scipy
            true_1d, _ = integrate.quad(func1d, a_1d, b_1d)
            err_1d = abs(est_1d - true_1d)

            st.markdown(f"""
            <div style="background:#f0fdf4;border:1px solid #a7f3d0;border-radius:12px;padding:16px;margin-top:10px;">
                <div style="font-size:11px;color:#059669;font-weight:700;">Hasil Estimasi Integral</div>
                <div style="font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800;color:#047857;">
                    ≈ {est_1d:.6f}
                </div>
                <div style="font-size:12px;color:#065f46;">
                    Nilai eksak: {true_1d:.6f}<br>
                    Error: {err_1d:.6f}<br>
                    SE: ±{se_1d:.6f}<br>
                    95% CI: [{cl_1d:.4f}, {ch_1d:.4f}]
                </div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.plotly_chart(plot_integral_1d(func1d, a_1d, b_1d, xs_1d[:500], func_label), use_container_width=True)

        # Convergence for 1D
        st.markdown("#### 📈 Konvergensi Integral 1D")

        def conv1d_run(func_name, a, b, n_max, seed):
            f = func_options[func_name][0]
            def mc_fn(n): return mc_integral_1d(f, a, b, n, seed)
            return mc_convergence(mc_fn, n_max, 80, seed)

        sz1, es1, cl1, ch1 = conv1d_run(chosen, a_1d, b_1d, min(n_1d, 50000), seed_1d)
        st.plotly_chart(plot_convergence(sz1, es1, cl1, ch1, true_1d,
                        f"Konvergensi ∫ {func_label} dx"), use_container_width=True)

        # Multiple functions comparison table
        st.markdown("#### 📋 Perbandingan Estimasi Semua Fungsi")
        comparison_rows = []
        for fname, (f_, a_, b_, lbl_) in func_options.items():
            est_, se_, cl_, ch_, *_ = mc_integral_1d(f_, a_, b_, 50000, 42)
            true_, _ = integrate.quad(f_, a_, b_)
            comparison_rows.append({
                "Fungsi": fname, "Interval": f"[{a_:.2f},{b_:.2f}]",
                "Estimasi MC": round(est_, 5), "Nilai Eksak": round(true_, 5),
                "Error Absolut": round(abs(est_-true_), 6),
                "95% CI": f"[{cl_:.4f},{ch_:.4f}]"
            })
        df_cmp = pd.DataFrame(comparison_rows)
        st.dataframe(
            df_cmp.style.background_gradient(subset=["Error Absolut"], cmap="RdYlGn_r"),
            use_container_width=True
        )

    # ──────────────────── TAB 3: Integral 2D ──────────────────────────────
    with tab3:
        st.markdown("### ∬ Estimasi Integral 2D dan Simulasi 3D")
        st.markdown("""
        <div class="info-box">
        Monte Carlo sangat efisien untuk integral multidimensi karena error tetap O(1/√N)
        terlepas dari jumlah dimensi — tidak seperti metode grid yang eksponensial.
        </div>
        """, unsafe_allow_html=True)

        func2d_opts = {
            "sin(x)+cos(y)":     (lambda x,y: np.sin(x)+np.cos(y), (0,np.pi),(0,np.pi)),
            "exp(-(x²+y²))":     (lambda x,y: np.exp(-(x**2+y**2)), (-2,2), (-2,2)),
            "x²+y²":             (lambda x,y: x**2+y**2, (0,1),(0,1)),
            "sin(x²+y²)":        (lambda x,y: np.sin(x**2+y**2), (0,np.sqrt(np.pi)),(0,np.sqrt(np.pi))),
            "1/(1+x²+y²)":       (lambda x,y: 1/(1+x**2+y**2), (0,1),(0,1)),
        }

        c1, c2 = st.columns([1, 2.5])
        with c1:
            chosen2d = st.selectbox("Pilih Fungsi 2D", list(func2d_opts.keys()), key="int2d_func")
            f2d, xr, yr = func2d_opts[chosen2d]
            n_2d = st.select_slider("Jumlah Sampel", [1000,5000,10000,50000,100000], 10000, key="int2d_n")
            seed_2d = st.number_input("Seed", 0, 9999, 42, key="int2d_seed")

            est_2d, se_2d, cl_2d, ch_2d, xs_2d, ys_2d, fxys_2d = mc_integral_2d(f2d, xr, yr, n_2d, seed_2d)

            # Scipy double integral
            true_2d, _ = integrate.dblquad(
                lambda y_, x_: f2d(np.array([x_]), np.array([y_]))[0],
                xr[0], xr[1], yr[0], yr[1]
            )
            err_2d = abs(est_2d - true_2d)

            st.markdown(f"""
            <div style="background:#fef3c7;border:1px solid #fde68a;border-radius:12px;padding:16px;margin-top:10px;">
                <div style="font-size:11px;color:#d97706;font-weight:700;">Integral 2D</div>
                <div style="font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800;color:#92400e;">
                    ≈ {est_2d:.5f}
                </div>
                <div style="font-size:12px;color:#78350f;">
                    Nilai eksak: {true_2d:.5f}<br>
                    Error: {err_2d:.6f}<br>
                    SE: ±{se_2d:.6f}<br>
                    95% CI: [{cl_2d:.4f},{ch_2d:.4f}]
                </div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            # 2D scatter of samples colored by f(x,y)
            idx_vis = np.random.choice(len(xs_2d), min(3000, len(xs_2d)), replace=False)
            fig_2d = go.Figure()
            fig_2d.add_trace(go.Scatter(
                x=xs_2d[idx_vis], y=ys_2d[idx_vis],
                mode="markers",
                marker=dict(color=fxys_2d[idx_vis], colorscale="Viridis",
                            size=4, opacity=0.7, showscale=True,
                            colorbar=dict(title="f(x,y)")),
                name="Titik Sampel MC"
            ))
            fig_2d.update_layout(
                title=dict(text=f"Distribusi Sampel MC: {chosen2d}", font=dict(size=14, family="Syne")),
                xaxis_title="x", yaxis_title="y",
                plot_bgcolor="#f8fafc", paper_bgcolor="white",
                margin=dict(t=60, b=40)
            )
            fig_2d.update_xaxes(gridcolor="#e2e8f0")
            fig_2d.update_yaxes(gridcolor="#e2e8f0")
            st.plotly_chart(fig_2d, use_container_width=True)

        # 3D surface plot
        st.markdown("#### 🌐 Visualisasi 3D Fungsi")
        xg = np.linspace(xr[0], xr[1], 60)
        yg = np.linspace(yr[0], yr[1], 60)
        Xg, Yg = np.meshgrid(xg, yg)
        Zg = f2d(Xg, Yg)

        fig_3d = go.Figure(data=[
            go.Surface(
                x=Xg, y=Yg, z=Zg,
                colorscale="Viridis", opacity=0.85,
                contours=dict(z=dict(show=True, usecolormap=True, project_z=True))
            )
        ])
        # Sample points on surface
        idx_3d = np.random.choice(len(xs_2d), min(500, len(xs_2d)), replace=False)
        fig_3d.add_trace(go.Scatter3d(
            x=xs_2d[idx_3d], y=ys_2d[idx_3d], z=fxys_2d[idx_3d],
            mode="markers",
            marker=dict(color="#dc2626", size=3, opacity=0.6),
            name="Titik MC"
        ))
        fig_3d.update_layout(
            title=dict(text=f"Surface 3D: {chosen2d}", font=dict(size=14, family="Syne")),
            scene=dict(
                xaxis_title="x", yaxis_title="y", zaxis_title="f(x,y)",
                bgcolor="#f8fafc"
            ),
            margin=dict(t=60, b=20), paper_bgcolor="white", height=500
        )
        st.plotly_chart(fig_3d, use_container_width=True)

        # Dimension comparison
        st.markdown("#### 📊 Komparasi Estimasi vs Dimensi (Curse of Dimensionality)")
        st.markdown("""
        <div class="info-box">
        Keunggulan Monte Carlo: error tetap ~O(1/√N) terlepas dimensi.
        Metode numerik deterministik (trapezoid, Simpson) error tumbuh eksponensial dengan dimensi.
        </div>
        """, unsafe_allow_html=True)

        dims   = [1, 2, 3, 4, 5, 6, 8, 10]
        n_grid = 10000  # total evaluasi
        mc_errors, grid_pts = [], []
        for d in dims:
            pts_per_dim = int(round(n_grid ** (1/d)))
            grid_pts.append(pts_per_dim**d)
            rng_ = np.random.default_rng(42)
            samples_ = rng_.uniform(0, 1, (n_grid, d))
            f_d = np.prod(np.sin(np.pi/2 * samples_), axis=1)
            est_ = np.mean(f_d)
            true_ = (2/np.pi) ** d
            mc_errors.append(abs(est_ - true_))

        fig_curse = make_subplots(rows=1, cols=2,
                                   subplot_titles=["Error MC vs Dimensi (N=10K fixed)",
                                                   "Jumlah Titik Grid yang Diperlukan"])
        fig_curse.add_trace(go.Scatter(x=dims, y=mc_errors, mode="lines+markers",
                                        line=dict(color="#2563eb", width=2.5), name="MC Error"), row=1, col=1)
        fig_curse.add_trace(go.Bar(x=dims, y=grid_pts, name="Grid Points",
                                    marker_color="#dc2626"), row=1, col=2)
        fig_curse.update_layout(
            title=dict(text="Monte Carlo vs Grid: Curse of Dimensionality", font=dict(size=14, family="Syne")),
            plot_bgcolor="#f8fafc", paper_bgcolor="white", margin=dict(t=80, b=40)
        )
        for ax in ["xaxis","xaxis2","yaxis","yaxis2"]:
            fig_curse.update_layout(**{ax: dict(gridcolor="#e2e8f0")})
        fig_curse.update_yaxes(type="log", row=1, col=2)
        st.plotly_chart(fig_curse, use_container_width=True)

    # ──────────────────── TAB 4: Convergence Analysis ─────────────────────
    with tab4:
        st.markdown("### 📉 Analisis Konvergensi Mendalam")
        st.markdown("""
        <div class="info-box">
        Konvergensi Monte Carlo dijamin oleh LLN: estimasi mendekati nilai eksak seiring N→∞.
        Kecepatan konvergensi: error ∝ 1/√N (dapat ditingkatkan dengan variance reduction).
        </div>
        """, unsafe_allow_html=True)

        n_max_conv = st.select_slider(
            "N maksimum untuk konvergensi",
            [10000, 50000, 100000, 500000, 1000000],
            100000, key="conv_nmax"
        )
        seeds_conv = [42, 123, 456]

        @st.cache_data
        def compute_multi_seed_conv(n_max, seeds):
            results = {}
            for s in seeds:
                def pi_mc_(n, seed=s):
                    rng_ = np.random.default_rng(seed)
                    x_ = rng_.uniform(-1,1,n); y_ = rng_.uniform(-1,1,n)
                    inside_ = x_**2+y_**2 <= 1
                    pi_ = 4*np.mean(inside_)
                    se_ = 4*np.std(inside_)/np.sqrt(n)
                    return pi_, se_, pi_-1.96*se_, pi_+1.96*se_
                sz_, es_, cl_, ch_ = mc_convergence(pi_mc_, n_max, 80, s)
                results[s] = (sz_, es_, cl_, ch_)
            return results

        conv_results = compute_multi_seed_conv(n_max_conv, seeds_conv)

        fig_multi = go.Figure()
        fig_multi.add_hline(y=np.pi, line_dash="dash", line_color="#059669",
                             annotation_text=f"π = {np.pi:.6f}")
        colors_mc = ["#2563eb", "#d97706", "#dc2626"]
        for s, col in zip(seeds_conv, colors_mc):
            sz_, es_, cl_, ch_ = conv_results[s]
            fig_multi.add_trace(go.Scatter(
                x=sz_, y=es_, mode="lines", name=f"Seed={s}",
                line=dict(color=col, width=2)
            ))
        fig_multi.update_layout(
            title=dict(text="Konvergensi dari 3 Random Seed Berbeda", font=dict(size=14, family="Syne")),
            xaxis=dict(type="log", title="N", gridcolor="#e2e8f0"),
            yaxis=dict(title="Estimasi π", gridcolor="#e2e8f0"),
            plot_bgcolor="#f8fafc", paper_bgcolor="white",
            hovermode="x unified", margin=dict(t=60, b=40)
        )
        st.plotly_chart(fig_multi, use_container_width=True)

        # Error decay
        st.markdown("#### 📐 Hukum Akar: Error ∝ 1/√N")
        sz_ref, es_ref, cl_ref, ch_ref = conv_results[42]
        abs_err = np.abs(es_ref - np.pi)
        # Fit 1/sqrt(N)
        valid = abs_err > 0
        log_n = np.log10(sz_ref[valid])
        log_e = np.log10(abs_err[valid])
        slope, intercept = np.polyfit(log_n, log_e, 1)

        fig_decay = go.Figure()
        fig_decay.add_trace(go.Scatter(
            x=sz_ref, y=abs_err, mode="lines+markers",
            line=dict(color="#dc2626", width=2), name="Error absolut |π̂-π|",
            marker=dict(size=4)
        ))
        n_fit = np.logspace(np.log10(sz_ref[0]), np.log10(sz_ref[-1]), 100)
        fig_decay.add_trace(go.Scatter(
            x=n_fit, y=10**intercept * n_fit**slope,
            mode="lines", line=dict(color="#2563eb", width=2, dash="dash"),
            name=f"Fit: O(N^{slope:.2f})"
        ))
        fig_decay.add_trace(go.Scatter(
            x=n_fit, y=3.0/np.sqrt(n_fit),
            mode="lines", line=dict(color="#059669", width=2, dash="dot"),
            name="Teoritis O(1/√N)"
        ))
        fig_decay.update_layout(
            title=dict(text=f"Error Decay — Fitted slope = {slope:.3f} (teori: -0.5)",
                       font=dict(size=14, family="Syne")),
            xaxis=dict(type="log", title="N", gridcolor="#e2e8f0"),
            yaxis=dict(type="log", title="Error Absolut", gridcolor="#e2e8f0"),
            plot_bgcolor="#f8fafc", paper_bgcolor="white",
            margin=dict(t=60, b=40)
        )
        st.plotly_chart(fig_decay, use_container_width=True)
        st.markdown(f"""
        <div class="success-box">
        <b>Hasil Fitting:</b> Slope log-log = {slope:.3f} (teoritis: -0.500).
        Ini mengkonfirmasi bahwa error Monte Carlo memang mengikuti hukum 1/√N.<br>
        Untuk mengurangi error 10×, butuh N yang 100× lebih banyak.
        </div>
        """, unsafe_allow_html=True)

        # Praktis: berapa N untuk akurasi tertentu?
        st.markdown("#### 🎯 Kalkulator: Berapa N untuk Akurasi Target?")
        c1, c2 = st.columns(2)
        with c1:
            target_err = st.number_input("Target Error Absolut", 0.00001, 0.1, 0.001, format="%.5f")
            sigma_est  = st.number_input("σ estimasi fungsi (dari percobaan)", 0.1, 5.0, 1.73, format="%.2f",
                                         help="Untuk estimasi π, σ ≈ √(π/4 · (1-π/4)) × 4 ≈ 1.73")
            conf_level = st.selectbox("Confidence Level", ["90% (z=1.645)", "95% (z=1.96)", "99% (z=2.576)"])
            z_map = {"90% (z=1.645)": 1.645, "95% (z=1.96)": 1.96, "99% (z=2.576)": 2.576}
            z_val = z_map[conf_level]
            N_needed = int(np.ceil((z_val * sigma_est / target_err) ** 2))
            with c2:
                st.markdown(f"""
                <div style="background:#eff6ff;border:1px solid #c7d2fe;border-radius:14px;padding:20px;margin-top:20px;">
                    <div style="font-size:11px;color:#2563eb;font-weight:700;">Jumlah Sampel Dibutuhkan</div>
                    <div style="font-family:'Syne',sans-serif;font-size:2.5rem;font-weight:800;color:#1d4ed8;">
                        N = {N_needed:,}
                    </div>
                    <div style="font-size:12px;color:#475569;">
                        Formula: N = (z·σ/ε)²<br>
                        = ({z_val} × {sigma_est:.2f} / {target_err:.5f})²<br>
                        = <b>{N_needed:,}</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ──────────────────── TAB 5: Variance Reduction ───────────────────────
    with tab5:
        st.markdown("### 🔬 Variance Reduction Techniques")
        st.markdown("""
        <div class="info-box">
        Teknik variance reduction memungkinkan kita mendapat estimasi yang lebih akurat
        dengan jumlah sampel yang sama — atau jumlah sampel lebih sedikit untuk akurasi yang sama.
        </div>
        """, unsafe_allow_html=True)

        N_vr = st.select_slider("Jumlah Sampel", [1000,5000,10000,50000], 10000, key="vr_n")
        seed_vr = st.number_input("Seed", 0, 9999, 42, key="vr_seed")

        func_vr = lambda x: np.exp(-x)
        a_vr, b_vr = 0.0, 3.0
        true_vr = 1 - np.exp(-3)  # analitik

        # ── Naive MC ──
        rng_vr = np.random.default_rng(seed_vr)
        x_naive = rng_vr.uniform(a_vr, b_vr, N_vr)
        f_naive = func_vr(x_naive)
        est_naive = (b_vr - a_vr) * np.mean(f_naive)
        se_naive  = (b_vr - a_vr) * np.std(f_naive) / np.sqrt(N_vr)

        # ── Stratified ──
        est_strat, se_strat, xs_strat, fxs_strat = mc_stratified(func_vr, a_vr, b_vr, N_vr, 20, seed_vr)

        # ── Antithetic Variates ──
        rng_vr2 = np.random.default_rng(seed_vr)
        x_ant = rng_vr2.uniform(a_vr, b_vr, N_vr // 2)
        x_ant_mirror = a_vr + b_vr - x_ant
        f_ant = 0.5 * (func_vr(x_ant) + func_vr(x_ant_mirror))
        est_antith = (b_vr - a_vr) * np.mean(f_ant)
        se_antith  = (b_vr - a_vr) * np.std(f_ant) / np.sqrt(len(f_ant))

        # ── Importance Sampling (exponential proposal) ──
        rng_vr3 = np.random.default_rng(seed_vr)
        lam_is = 1.0
        x_is = rng_vr3.exponential(1.0/lam_is, N_vr)
        x_is = x_is[x_is < b_vr]
        # g(x) = λ·exp(-λx)  (proposal PDF) but trimmed → approximate
        f_is_vals = func_vr(x_is)
        g_is = lam_is * np.exp(-lam_is * x_is)
        # unnormalized: weight = f/g
        weights = f_is_vals / g_is
        est_is = np.mean(weights)  # ∫f(x)dx = E_g[f(x)/g(x)]
        se_is  = np.std(weights) / np.sqrt(len(weights))

        # Display
        methods = [
            ("Naive Monte Carlo",        est_naive,  se_naive,  "#2563eb"),
            ("Stratified Sampling",      est_strat,  se_strat,  "#059669"),
            ("Antithetic Variates",      est_antith, se_antith, "#d97706"),
            ("Importance Sampling (IS)", est_is,     se_is,     "#7c3aed"),
        ]

        c1, c2 = st.columns(2)

        # Bar chart of SE comparison
        fig_vr = go.Figure()
        for name, est, se, col in methods:
            fig_vr.add_trace(go.Bar(
                x=[name], y=[se],
                name=name, marker_color=col,
                text=[f"SE={se:.5f}"], textposition="outside"
            ))
        fig_vr.add_hline(y=se_naive, line_dash="dash", line_color="#dc2626",
                          annotation_text=f"Naive SE = {se_naive:.5f}")
        fig_vr.update_layout(
            title=dict(text="Perbandingan Standard Error per Metode (N sama)",
                       font=dict(size=14, family="Syne")),
            xaxis_title="Metode", yaxis_title="Standard Error",
            plot_bgcolor="#f8fafc", paper_bgcolor="white",
            showlegend=False, margin=dict(t=60, b=60)
        )
        fig_vr.update_yaxes(gridcolor="#e2e8f0")
        c1.plotly_chart(fig_vr, use_container_width=True)

        # Accuracy comparison bar
        fig_acc = go.Figure()
        for name, est, se, col in methods:
            err_m = abs(est - true_vr)
            fig_acc.add_trace(go.Bar(
                x=[name], y=[err_m],
                name=name, marker_color=col,
                text=[f"Err={err_m:.5f}"], textposition="outside"
            ))
        fig_acc.add_hline(y=abs(est_naive-true_vr), line_dash="dash", line_color="#dc2626")
        fig_acc.update_layout(
            title=dict(text="Error Absolut vs Nilai Eksak", font=dict(size=14, family="Syne")),
            xaxis_title="Metode", yaxis_title="|Estimasi - Nilai Eksak|",
            plot_bgcolor="#f8fafc", paper_bgcolor="white",
            showlegend=False, margin=dict(t=60, b=60)
        )
        fig_acc.update_yaxes(gridcolor="#e2e8f0")
        c2.plotly_chart(fig_acc, use_container_width=True)

        # Summary table
        st.markdown("#### 📋 Tabel Ringkasan Variance Reduction")
        rows_vr = []
        for name, est, se, col in methods:
            err_m = abs(est - true_vr)
            var_reduction = (1 - (se/se_naive)**2) * 100 if se_naive > 0 else 0
            rows_vr.append({
                "Metode": name,
                "Estimasi": round(est, 6),
                "Standard Error": round(se, 6),
                "Error Absolut": round(err_m, 6),
                "Var. Reduction (%)": round(max(0, var_reduction), 1),
                "Efektif N ekuivalen": int(round((se_naive/se)**2 * N_vr)) if se > 0 else N_vr,
            })

        df_vr = pd.DataFrame(rows_vr)
        st.dataframe(
            df_vr.style
                .background_gradient(subset=["Standard Error"], cmap="RdYlGn_r")
                .background_gradient(subset=["Var. Reduction (%)"], cmap="RdYlGn"),
            use_container_width=True
        )

        st.markdown(f"""
        <div class="success-box">
        <b>💡 Nilai Eksak:</b> ∫₀³ e⁻ˣ dx = 1 - e⁻³ = {true_vr:.6f}<br><br>
        <b>Kesimpulan:</b><br>
        • <b>Stratified Sampling</b> membagi domain secara merata → varians lebih kecil karena sampel
          terdistribusi lebih representatif di seluruh domain.<br>
        • <b>Antithetic Variates</b> menggunakan pasangan simetris → korelasi negatif antara pair
          mengurangi varians total.<br>
        • <b>Importance Sampling</b> paling efektif ketika proposal distribution sesuai dengan
          bentuk fungsi — terutama untuk ekor distribusi yang berat.
        </div>
        """, unsafe_allow_html=True)

        # Visualize stratified vs naive
        st.markdown("#### 🔍 Visualisasi: Naive vs Stratified Sampling")
        fig_strat = go.Figure()
        x_plot_vr = np.linspace(a_vr, b_vr, 300)
        fig_strat.add_trace(go.Scatter(
            x=x_plot_vr, y=func_vr(x_plot_vr), mode="lines",
            line=dict(color="#0f172a", width=2.5), name="f(x) = e⁻ˣ",
            fill="tozeroy", fillcolor="rgba(99,102,241,0.08)"
        ))
        fig_strat.add_trace(go.Scatter(
            x=x_naive[:200], y=func_vr(x_naive[:200]), mode="markers",
            marker=dict(color="#dc2626", size=5, opacity=0.5), name="Naive MC"
        ))
        fig_strat.add_trace(go.Scatter(
            x=xs_strat[:200], y=fxs_strat[:200], mode="markers",
            marker=dict(color="#059669", size=5, opacity=0.5, symbol="diamond"),
            name="Stratified"
        ))
        for edge in np.linspace(a_vr, b_vr, 21):
            fig_strat.add_vline(x=edge, line_color="rgba(5,150,105,0.2)", line_width=1)
        fig_strat.update_layout(
            title=dict(text="Distribusi Titik Sampel: Naive vs Stratified", font=dict(size=14, family="Syne")),
            xaxis_title="x", yaxis_title="f(x) = e⁻ˣ",
            plot_bgcolor="#f8fafc", paper_bgcolor="white",
            margin=dict(t=60, b=40)
        )
        fig_strat.update_xaxes(gridcolor="#e2e8f0")
        fig_strat.update_yaxes(gridcolor="#e2e8f0")
        st.plotly_chart(fig_strat, use_container_width=True)

        # Download results
        df_export_mc = pd.DataFrame({
            "Metode": [m[0] for m in methods],
            "Estimasi": [round(m[1],6) for m in methods],
            "SE": [round(m[2],6) for m in methods],
            "Nilai_Eksak": [round(true_vr,6)]*len(methods),
        })
        st.download_button(
            "⬇️ Download Hasil Variance Reduction (CSV)",
            data=df_export_mc.to_csv(index=False).encode("utf-8"),
            file_name="monte_carlo_variance_reduction.csv",
            mime="text/csv"
        )