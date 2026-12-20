import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from simulation import LeniaChemotaxisModel

st.set_page_config(
    page_title="Lenia-Hemotaksis: Awtonom Nawigasiýa",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #090D16; color: #E2E8F0; }
    section[data-testid="stSidebar"] { background-color: #0D1320; border-right: 1px solid #1E293B; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        padding: 12px 16px;
        border-radius: 8px;
    }
    h1 { font-size: 1.65rem !important; font-weight: 600 !important; color: #F8FAFC !important; letter-spacing: -0.01em; }
    div[data-baseweb="slider"] div[role="slider"] { background-color: #38BDF8 !important; }
    div[data-baseweb="slider"] div[data-testid="stThumbValue"] { color: #38BDF8 !important; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #38BDF8 !important; border-bottom-color: #38BDF8 !important; }
    button[kind="primary"] { background-color: #0284C7 !important; border: none !important; color: #F8FAFC !important; }
    button[kind="primary"]:hover { background-color: #0369A1 !important; }
</style>
""", unsafe_allow_html=True)

st.title("Üznüksiz öýjükli awtomatlarda (Lenia) hemotaksis arkaly awtonom nawigasiýa modeli")
st.caption(
    "Neýron torlaryny we global kartany ulanmazdan, ýumşak agentleriň "
    "päsgelçiliklerden özbaşdak geçmek algoritminiň hasaplama modeli"
)

st.sidebar.header("Modeliň parametrleri")

obstacle_map = {
    "Erkin gurşaw (päsgelçiliksiz)": "none",
    "Tekiz päsgelçilik (Barýer)": "bar",
    "Dar kapillýar (Geçelge)": "slit",
    "U-görnüşli päsgelçilik": "trap"
}
selected_label = st.sidebar.selectbox(
    "Gurşawyň topologiýasy:",
    list(obstacle_map.keys()),
    index=3
)
obstacle_type = obstacle_map[selected_label]

chi = st.sidebar.slider("Hemotaksis duýgurlygy (χ):", 0.0, 1.0, 0.90, step=0.05)
alpha = st.sidebar.slider(
    "Reseptor doýgunlygy (α):", 0.0, 4.0, 2.5, step=0.5,
    help="α = 0 bolanda nyşanyň ýanynda kollaps (dargama) ýüze çykýar. α > 0 bolanda soliton durnukly saklanýar."
)
steps_total = st.sidebar.slider("Simulýasiýa ädimleriniň sany:", 200, 900, 800, step=50)
start_x = st.sidebar.slider("Başlangyç X koordinatasy:", 26, 84, 56, step=2)
start_y = st.sidebar.slider("Başlangyç Y koordinatasy:", 76, 88, 84, step=2)

run_btn = st.sidebar.button("Simulýasiýany başlat", type="primary", use_container_width=True)

CMAP_ORGANISM = LinearSegmentedColormap.from_list(
    "mono_org", ["#090D16", "#1E293B", "#0284C7", "#38BDF8", "#F8FAFC"]
)
CMAP_FIELD = LinearSegmentedColormap.from_list(
    "mono_field", ["#090D16", "#0F172A", "#1E3A8A", "#2563EB", "#93C5FD"]
)
CMAP_WALL = ListedColormap(["#334155"])

def style_scientific_ax(ax, title):
    ax.set_facecolor("#090D16")
    ax.set_title(title, color="#F1F5F9", fontsize=11, fontweight="600", pad=10)
    ax.tick_params(colors="#64748B", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1E293B")

tab1, tab2, tab3 = st.tabs([
    "Janly Simulýasiýa",
    "Grafiklar (300 DPI)",
    "A* bilen Deňeşdirme"
])

with tab1:
    if run_btn or "sim_done" not in st.session_state:
        st.session_state["sim_done"] = True
        sim = LeniaChemotaxisModel(
            size=128,
            dt=0.1,
            chi=chi,
            obstacle_type=obstacle_type,
            boundary="walled",
            saturation_alpha=alpha,
            repulsion=2.5
        )
        sim.reset(pos=(start_y, start_x), rot=2)

        col_vis1, col_vis2 = st.columns(2)
        plot_spot1 = col_vis1.empty()
        plot_spot2 = col_vis2.empty()
        progress_bar = st.progress(0)

        barrier_overlay = np.ma.masked_where(~sim.mask, np.ones_like(sim.A))

        for step_i in range(1, steps_total + 1):
            sim.step()
            if step_i % 25 == 0 or step_i == steps_total:
                progress_bar.progress(step_i / steps_total)

                fig1, ax1 = plt.subplots(figsize=(5.2, 4.4), facecolor="#090D16")
                ax1.imshow(sim.A, cmap=CMAP_ORGANISM, vmin=0, vmax=1)
                ax1.imshow(barrier_overlay, cmap=CMAP_WALL, alpha=0.95)
                ax1.plot(sim.log["cx"], sim.log["cy"], color="#7DD3FC", lw=1.6, alpha=0.85, label="Traýektoriýa")
                ax1.scatter([sim.target[1]], [sim.target[0]], c="#F8FAFC", edgecolors="#0284C7", linewidths=1.2, s=85, marker="D", zorder=5, label="Nyşan")
                style_scientific_ax(ax1, f"Organizm A (Ädim t = {step_i})")
                leg1 = ax1.legend(loc="lower right", fontsize=8, facecolor="#0F172A", edgecolor="#1E293B")
                for text in leg1.get_texts():
                    text.set_color("#E2E8F0")
                plot_spot1.pyplot(fig1)
                plt.close(fig1)

                fig2, ax2 = plt.subplots(figsize=(5.2, 4.4), facecolor="#090D16")
                ax2.imshow(sim.S, cmap=CMAP_FIELD)
                ax2.imshow(barrier_overlay, cmap=CMAP_WALL, alpha=0.95)
                ax2.scatter([sim.target[1]], [sim.target[0]], c="#F8FAFC", edgecolors="#0284C7", linewidths=1.2, s=85, marker="D", zorder=5, label="Signal çeşmesi")
                style_scientific_ax(ax2, f"Attraktant meýdany S (χ = {chi}, α = {alpha})")
                leg2 = ax2.legend(loc="lower right", fontsize=8, facecolor="#0F172A", edgecolor="#1E293B")
                for text in leg2.get_texts():
                    text.set_color("#E2E8F0")
                plot_spot2.pyplot(fig2)
                plt.close(fig2)

        min_d = float(np.nanmin(sim.log["dist"]))
        final_m = float(sim.log["mass"][-1])
        is_success = (min_d < 14.0) and (final_m > 40.0)

        st.write("")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Iň kiçi aralyk (d_min)", f"{min_d:.2f} px")
        m2.metric("Soňky massa M(T)", f"{final_m:.1f}")
        m3.metric("Ýetiş ädimi", f"{sim.capture_step}" if sim.capture_step else "—")
        if final_m <= 40.0:
            status_text = "Dargady"
        elif min_d < 14.0:
            status_text = "Üstünlikli"
        else:
            status_text = "Ýetmedi (wagt az)"
        m4.metric("Netije", status_text)


        st.subheader("Wagtyň dowamynda dinamika")
        fig_dyn, (ax_d1, ax_d2) = plt.subplots(1, 2, figsize=(11, 3.0), facecolor="#090D16")
        ax_d1.plot(sim.log["dist"], color="#38BDF8", lw=2)
        ax_d1.axhline(14.0, color="#64748B", linestyle="--", lw=1.1, label="Nyşan çägi (14 px)")
        style_scientific_ax(ax_d1, "Nyşana çenli aralyk d(t)")
        ax_d1.set_xlabel("Ädim (t)", color="#64748B")
        ax_d1.set_ylabel("Aralyk (px)", color="#64748B")
        ax_d1.grid(True, color="#1E293B", alpha=0.6)
        leg_d1 = ax_d1.legend(facecolor="#0F172A", edgecolor="#1E293B")
        for text in leg_d1.get_texts():
            text.set_color("#E2E8F0")

        ax_d2.plot(sim.log["mass"], color="#93C5FD", lw=2)
        ax_d2.axhline(73.1, color="#64748B", linestyle="--", lw=1.1, label="Kanoniki massa (73.1)")
        style_scientific_ax(ax_d2, "Solitonyň massasy M(t)")
        ax_d2.set_xlabel("Ädim (t)", color="#64748B")
        ax_d2.set_ylabel("Massa M", color="#64748B")
        ax_d2.grid(True, color="#1E293B", alpha=0.6)
        leg_d2 = ax_d2.legend(facecolor="#0F172A", edgecolor="#1E293B")
        for text in leg_d2.get_texts():
            text.set_color("#E2E8F0")

        plt.tight_layout()
        st.pyplot(fig_dyn)
        plt.close(fig_dyn)

with tab2:
    st.subheader("Geçirilen ylmy synaglaryň netijeleri")
    st.info("Bu grafiklar `experiment.py` arkaly 48 sany garaşsyz Monte-Karlo synagynyň esasynda alyndy.")
    try:
        st.image("fig1_saturation_effect.png", caption="1-nji surat: Reseptor doýgunlygynyň täsiri (α=0 vs α=2.5)")
        st.divider()
        st.image("fig2_topologies_and_stats.png", caption="2-nji surat: 4 dürli gurşawda nawigasiýa we 100% durnuklylyk statistikasy")
    except Exception:
        st.warning("Grafik faýllary tapylmady. Ilki `python experiment.py` işlediň.")

with tab3:
    st.subheader("Nusgawy A* algoritmi bilen hasaplama deňeşdirmesi")
    try:
        df_bench = pd.read_csv("benchmark_summary.csv")
        st.table(df_bench)

        lenia_ms = float(df_bench.iloc[0, 1])
        astar_ms = float(df_bench.iloc[0, 2])
        speedup = astar_ms / lenia_ms if lenia_ms > 0 else 0.0

        st.info(
            f"Esasy netije: Dinamiki üýtgeýän gurşawda Lenia-hemotaksis bir ädimi {lenia_ms:.2f} ms wagtyň içinde hasaplaýar, "
            f"bu bolsa nusgawy A* algoritminiň ýoly täzeden gurmagyndan ({astar_ms:.2f} ms) {speedup:.1f} esse çaltdyr "
            "we global kartany talap etmeýär."
        )
    except FileNotFoundError:
        st.warning("`benchmark_summary.csv` faýly tapylmady. Ilki `python experiment.py` işlediň.")
    except Exception as e:
        st.error(f"Maglumatlary okamakda ýalňyşlyk ýüze çykdy: {e}")

