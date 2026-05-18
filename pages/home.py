import streamlit as st


def render():
    # ── Hero ──────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">📐 Pemodelan &amp; Simulasi · 2025/2026</div>
        <h1>Kelompok 9<br>Simulasi Sistem Kompleks</h1>
        <p class="hero-sub">
            Demonstrasi dua metode simulasi menggunakan pendekatan matematika komputasional
            dan AI-assisted analysis untuk memahami fenomena dunia nyata.
        </p>
        <div class="hero-chips">
            <span class="chip chip-green">🦠 Topik B · Continuous Simulation (SIR COVID-19)</span>
            <span class="chip chip-amber">🎲 Topik C · Monte Carlo Simulation</span>
            <span class="chip chip-blue">📅 Deadline: 19 Mei 2026</span>
            <span class="chip chip-purple">👥 4 Anggota</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Anggota Kelompok ──────────────────────────────────────────────────
    st.markdown("""
    <div class="sec-label">
        <span class="sec-num">01 · Anggota Kelompok</span>
        <div class="sec-line"></div>
    </div>
    """, unsafe_allow_html=True)

    members = [
        {"initial": "MH", "name": "Michael Handreak Siburian", "nim": "11S25007"},
        {"initial": "GD", "name": "Great Dillon Alberto Ariosem", "nim": "11S25036"},
        {"initial": "RT", "name": "Renaldi Tambunan",            "nim": "11S25022"},
        {"initial": "AS", "name": "Afredo Sianturi",             "nim": "11S25023"},
    ]

    cols = st.columns(4)
    for col, m in zip(cols, members):
        with col:
            st.markdown(f"""
            <div class="member-card">
                <div class="member-avatar">{m['initial']}</div>
                <div class="member-name">{m['name']}</div>
                <div class="member-nim">{m['nim']}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Dua Topik Overview ────────────────────────────────────────────────
    st.markdown("""
    <div class="sec-label">
        <span class="sec-num">02 · Penugasan Topik</span>
        <div class="sec-line"></div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style="background:linear-gradient(135deg,#ecfdf5,#d1fae5);
             border:1px solid #a7f3d0; border-radius:18px; padding:24px;">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:14px;">
                <span style="font-size:2rem;">🦠</span>
                <div>
                    <div style="font-size:10px; font-weight:700; color:#059669;
                         letter-spacing:0.1em; text-transform:uppercase;">Topik B</div>
                    <div style="font-family:'Syne',sans-serif; font-size:1.05rem;
                         font-weight:700; color:#064e3b;">Continuous Simulation</div>
                </div>
            </div>
            <div style="font-size:0.92rem; color:#065f46; margin-bottom:14px;">
                <b>Skenario:</b> Model SIR Penyebaran COVID-19 di Populasi Tertutup
            </div>
            <div style="font-size:0.85rem; color:#047857; line-height:1.7;">
                Memodelkan dinamika epidemi menggunakan sistem persamaan diferensial
                biasa (ODE) Susceptible-Infectious-Recovered. Analisis puncak infeksi,
                herd immunity threshold, dan dampak intervensi vaksinasi.
            </div>
            <div style="margin-top:14px; display:flex; flex-wrap:wrap; gap:6px;">
                <span style="background:#d1fae5;border:1px solid #6ee7b7;color:#065f46;
                      padding:3px 10px;border-radius:6px;font-size:11px;font-weight:600;">
                    ODE · scipy.integrate</span>
                <span style="background:#d1fae5;border:1px solid #6ee7b7;color:#065f46;
                      padding:3px 10px;border-radius:6px;font-size:11px;font-weight:600;">
                    matplotlib · plotly</span>
                <span style="background:#d1fae5;border:1px solid #6ee7b7;color:#065f46;
                      padding:3px 10px;border-radius:6px;font-size:11px;font-weight:600;">
                    Skenario What-If</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:linear-gradient(135deg,#fffbeb,#fef3c7);
             border:1px solid #fde68a; border-radius:18px; padding:24px;">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:14px;">
                <span style="font-size:2rem;">🎲</span>
                <div>
                    <div style="font-size:10px; font-weight:700; color:#d97706;
                         letter-spacing:0.1em; text-transform:uppercase;">Topik C</div>
                    <div style="font-family:'Syne',sans-serif; font-size:1.05rem;
                         font-weight:700; color:#451a03;">Monte Carlo Simulation</div>
                </div>
            </div>
            <div style="font-size:0.92rem; color:#92400e; margin-bottom:14px;">
                <b>Skenario:</b> Estimasi Integral Multidimensi Monte Carlo
            </div>
            <div style="font-size:0.85rem; color:#78350f; line-height:1.7;">
                Menggunakan metode sampling acak untuk mengestimasi integral multidimensi
                yang sulit dihitung secara analitik. Termasuk estimasi π, integral 2D/3D,
                dan analisis konvergensi dengan confidence interval.
            </div>
            <div style="margin-top:14px; display:flex; flex-wrap:wrap; gap:6px;">
                <span style="background:#fef3c7;border:1px solid #fde68a;color:#92400e;
                      padding:3px 10px;border-radius:6px;font-size:11px;font-weight:600;">
                    NumPy · SciPy</span>
                <span style="background:#fef3c7;border:1px solid #fde68a;color:#92400e;
                      padding:3px 10px;border-radius:6px;font-size:11px;font-weight:600;">
                    Plotly 3D</span>
                <span style="background:#fef3c7;border:1px solid #fde68a;color:#92400e;
                      padding:3px 10px;border-radius:6px;font-size:11px;font-weight:600;">
                    Convergence Analysis</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Metodologi ────────────────────────────────────────────────────────
    st.markdown("""
    <div class="sec-label">
        <span class="sec-num">03 · Metodologi & Pipeline</span>
        <div class="sec-line"></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>🔄 Pipeline Pengerjaan:</b><br>
        <b style="color:#2563eb;">Claude AI</b> → Konseptualisasi model matematis & kode Python →
        <b style="color:#2563eb;">Scipy/NumPy</b> → Komputasi simulasi numerik →
        <b style="color:#2563eb;">Plotly/Matplotlib</b> → Visualisasi interaktif →
        <b style="color:#2563eb;">Streamlit</b> → Dashboard real-time →
        <b style="color:#2563eb;">Analisis What-If</b> → Insight & Rekomendasi
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("""
        **📐 Model Matematika**

        Setiap simulasi dibangun dari fondasi matematika yang rigorous. Model SIR
        menggunakan sistem ODE orde pertama. Monte Carlo menggunakan Law of Large Numbers
        dan Central Limit Theorem.
        """)
    with col2:
        st.info("""
        **💻 Implementasi Python**

        Kode ditulis dengan best practice: modular, terdokumentasi, reproducible dengan
        random seed. Library utama: `scipy.integrate`, `numpy`, `plotly`, `streamlit`.
        """)
    with col3:
        st.info("""
        **📊 Analisis & Insight**

        Setiap simulasi disertai analisis skenario what-if, sensitivity analysis,
        dan interpretasi hasil yang bermakna — bukan sekadar menjalankan kode.
        """)

    # ── Quick Stats ───────────────────────────────────────────────────────
    st.markdown("""
    <div class="sec-label" style="margin-top:24px;">
        <span class="sec-num">04 · Statistik Proyek</span>
        <div class="sec-line"></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-row">
        <div class="mcard">
            <div class="mcard-val">2</div>
            <div class="mcard-label">Metode Simulasi</div>
            <div class="mcard-delta-up">Continuous + Monte Carlo</div>
        </div>
        <div class="mcard">
            <div class="mcard-val">5+</div>
            <div class="mcard-label">Skenario What-If</div>
            <div class="mcard-delta-up">Analisis komparatif</div>
        </div>
        <div class="mcard">
            <div class="mcard-val">10K+</div>
            <div class="mcard-label">Sample Points MC</div>
            <div class="mcard-delta-up">Convergence validated</div>
        </div>
        <div class="mcard">
            <div class="mcard-val">4</div>
            <div class="mcard-label">Anggota Aktif</div>
            <div class="mcard-delta-up">IT Del 2025</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Rubrik reminder ───────────────────────────────────────────────────
    st.markdown("""
    <div class="sec-label">
        <span class="sec-num">05 · Rubrik Penilaian</span>
        <div class="sec-line"></div>
    </div>
    """, unsafe_allow_html=True)

    rubrik = [
        ("Ketepatan Konsep",         "30%", "#4f46e5", "Model sesuai definisi matematis, parameter valid, output benar"),
        ("Kualitas Prompting",       "25%", "#059669", "Prompt spesifik, iteratif, menunjukkan pemahaman domain"),
        ("Visualisasi & Demo",       "20%", "#2563eb", "Grafik jelas, narasi menjelaskan makna output"),
        ("Analisis & Insight",       "15%", "#d97706", "Komparasi ≥2 skenario, kesimpulan bermakna"),
        ("Presentasi & Kreativitas", "10%", "#7c3aed", "Terstruktur, editing rapi, kreatif pakai AI tools"),
    ]

    for r in rubrik:
        col1, col2 = st.columns([5, 1])
        with col1:
            st.markdown(f"""
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-left:3px solid {r[2]};
                 border-radius:10px; padding:10px 16px; margin-bottom:6px;">
                <b style="color:#0f172a;">{r[0]}</b>
                <span style="font-size:12px; color:#64748b; margin-left:8px;">— {r[3]}</span>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px;
                 padding:10px 16px; margin-bottom:6px; text-align:center;">
                <b style="font-family:'Syne',sans-serif; font-size:1.2rem; color:{r[2]};">{r[1]}</b>
            </div>
            """, unsafe_allow_html=True)