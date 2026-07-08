"""
Cortex-Nexus V6 — Dashboard de Monitoreo en Tiempo Real
Soporta los 2 experimentos: V6A y V6B
Auto-refresh cada 30 segundos.
"""
import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Cortex-Nexus V6 Dashboard",
    layout="wide",
    page_icon="🤖",
)
st_autorefresh(interval=30_000, key="v6_refresh")

# ─────────────────────────────────────────────
# PALETA
# ─────────────────────────────────────────────
COLORS = {
    "azul":     "#4DA8DA",
    "verde":    "#2ECC71",
    "naranja":  "#F39C12",
    "rojo":     "#E74C3C",
    "violeta":  "#9B59B6",
    "gris":     "#95A5A6",
    "fondo":    "#0E1117",
}

BLOQUE_COLORS = {
    "bajo":                      COLORS["gris"],
    "medio":                     COLORS["azul"],
    "alto":                      COLORS["naranja"],
    "extremo":                   COLORS["rojo"],
    "maestria_085":              COLORS["naranja"],
    "precision_085":             COLORS["azul"],
    "maestria_plus_precision":   COLORS["verde"],
}

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_jsonl(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "score_combinado_exp" in df.columns and "score_combinado_ctl" in df.columns:
        df["win"]   = df["score_combinado_exp"] > df["score_combinado_ctl"]
        df["loss"]  = df["score_combinado_exp"] < df["score_combinado_ctl"]
        df["tie"]   = df["score_combinado_exp"] == df["score_combinado_ctl"]
        df["delta"] = (df["score_combinado_exp"] - df["score_combinado_ctl"]).round(4)
    else:
        df["win"]   = False
        df["loss"]  = False
        df["tie"]   = False
        df["delta"] = 0.0
    return df

def kpi_row(df: pd.DataFrame, total: int):
    """Muestra la fila de KPIs + barra de progreso."""
    n       = len(df)
    pct     = min(n / total, 1.0)
    wins    = int(df["win"].sum())
    losses  = int(df["loss"].sum())
    ties    = int(df["tie"].sum())
    valid   = wins + losses + ties
    wr      = wins / valid * 100 if valid > 0 else 0
    delta_m = df["delta"].mean()
    errors  = int(df.get("judge_error", pd.Series([False]*n)).sum()) if "judge_error" in df.columns else 0

    st.progress(pct)
    st.caption(f"**{n} / {total}** ciclos  ({int(pct*100)}%)")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("✅ Wins",    wins)
    c2.metric("❌ Losses",  losses)
    c3.metric("🤝 Empates", ties)
    c4.metric("🏆 Win Rate", f"{wr:.1f}%")
    c5.metric("📈 Δ Medio",  f"{delta_m:+.4f}")
    c6.metric("⚠️ Errores", errors)

def chart_delta_evolution(df: pd.DataFrame, color: str = "#4DA8DA", title: str = "Evolución del Delta"):
    """Gráfico de línea del delta con media móvil de 10."""
    if df.empty or "delta" not in df.columns:
        return
    df = df.copy().reset_index(drop=True)
    df["tau_local"] = df.index + 1
    df["rolling"]   = df["delta"].rolling(10, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["tau_local"], y=df["delta"],
        mode="markers", name="Delta ciclo",
        marker=dict(color=color, size=5, opacity=0.45),
    ))
    fig.add_trace(go.Scatter(
        x=df["tau_local"], y=df["rolling"],
        mode="lines", name="Media móvil (10)",
        line=dict(color=color, width=2.5),
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.3)
    fig.update_layout(
        title=title,
        xaxis_title="Ciclo",
        yaxis_title="Delta (Exp − Ctl)",
        template="plotly_dark",
        height=320,
        legend=dict(orientation="h"),
        margin=dict(t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

def chart_bloque_comparison(df: pd.DataFrame, bloque_col: str = "bloque",
                            title: str = "Delta Medio por Bloque"):
    """Barchart comparativo por bloque."""
    if df.empty or bloque_col not in df.columns:
        return
    summary = (
        df.groupby(bloque_col, observed=True)
        .agg(
            n=("delta", "count"),
            delta_mean=("delta", "mean"),
            win_rate=("win", "mean"),
        )
        .reset_index()
    )
    summary["color"] = summary[bloque_col].map(
        lambda b: BLOQUE_COLORS.get(b, COLORS["gris"])
    )
    fig = go.Figure(go.Bar(
        x=summary[bloque_col],
        y=summary["delta_mean"].round(4),
        marker_color=summary["color"],
        text=[f"n={r.n}<br>WR={r.win_rate*100:.0f}%" for r in summary.itertuples()],
        textposition="outside",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.35)
    fig.update_layout(
        title=title,
        yaxis_title="Δ Medio",
        template="plotly_dark",
        height=320,
        margin=dict(t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

def chart_dimension_radar(df: pd.DataFrame, dims: list, label: str, color: str):
    """Radar de dimensiones promedio exp vs ctl."""
    exp_cols = [f"judge_{d}_exp" for d in dims]
    ctl_cols = [f"judge_{d}_ctl" for d in dims]
    if not all(c in df.columns for c in exp_cols + ctl_cols):
        return
    exp_vals = [df[c].mean() for c in exp_cols]
    ctl_vals = [df[c].mean() for c in ctl_cols]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=exp_vals + [exp_vals[0]], theta=dims + [dims[0]],
                                  fill="toself", name="Experimental",
                                  line=dict(color=color)))
    fig.add_trace(go.Scatterpolar(r=ctl_vals + [ctl_vals[0]], theta=dims + [dims[0]],
                                  fill="toself", name="Control",
                                  line=dict(color=COLORS["gris"])))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        title=f"Radar de Dimensiones — {label}",
        template="plotly_dark",
        height=380,
        margin=dict(t=50, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center; color:#2ECC71;'>💻 Cortex-Nexus V6 — Monitor de Código en Tiempo Real</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center; color:#888; font-size:1.1em;'>"
    "V6A: Validación Maestría por Bloques · V6B: Maestría + Precisión 2D"
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ─────────────────────────────────────────────
# CARGA DE DATOS
# ─────────────────────────────────────────────
BASE = os.path.join(os.path.dirname(__file__), "..", "data")
df_a = load_jsonl(os.path.join(BASE, "cycles_v6a_code.jsonl"))
df_b = load_jsonl(os.path.join(BASE, "cycles_v6b_code.jsonl"))

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab_a, tab_b, tab_resumen = st.tabs([
    "📈 V6A — Escalera de Maestría",
    "🔬 V6B — Precisión Bidimensional",
    "📊 Resumen Global V6",
])

# ══════════════════════════════════════════════
# TAB V6A
# ══════════════════════════════════════════════
with tab_a:
    st.subheader("V6A — Validación de Maestría Técnica por Escalera de Intensidad")
    st.caption("**Juez:** Qwen-2.5-72B · **Meta:** Evaluar comportamiento según intensidad")

    if df_a.empty:
        st.info("⏳ Esperando datos… `data/cycles_v6a_code.jsonl`")
    else:
        kpi_row(df_a, total=120)
        st.markdown("---")

        col_l, col_r = st.columns(2)
        with col_l:
            chart_delta_evolution(df_a, color=COLORS["azul"], title="Evolución del Delta — V6A")
        with col_r:
            if "bloque" in df_a.columns:
                chart_bloque_comparison(df_a, title="Delta Medio por Nivel de Maestría")

        if "bloque" in df_a.columns and len(df_a["bloque"].unique()) > 0:
            st.subheader("Análisis por Intensidad")
            bloques_a = sorted(df_a["bloque"].unique())
            tabs_bloques = st.tabs(bloques_a)
            CODE_DIMS = ["correctitud", "eficiencia", "robustez", "legibilidad", "simplicidad", "idiomaticidad"]
            for blq, tab_blq in zip(bloques_a, tabs_bloques):
                with tab_blq:
                    sub = df_a[df_a["bloque"] == blq]
                    n, w, t, l = len(sub), int(sub["win"].sum()), int(sub["tie"].sum()), int(sub["loss"].sum())
                    wr = w / n * 100 if n > 0 else 0
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Ciclos", n)
                    c2.metric("Win Rate", f"{wr:.1f}%")
                    c3.metric("Δ Medio", f"{sub['delta'].mean():+.4f}")
                    c4.metric("Δ Std", f"{sub['delta'].std():.4f}")
                    chart_dimension_radar(sub, CODE_DIMS, blq, BLOQUE_COLORS.get(blq, COLORS["azul"]))

# ══════════════════════════════════════════════
# TAB V6B
# ══════════════════════════════════════════════
with tab_b:
    st.subheader("V6B — Maestría + Precisión Bidimensional")
    st.caption("**Juez:** Qwen-2.5-72B · **Pregunta:** ¿Se suman los efectos de maestría 0.85 y precisión 0.85?")

    if df_b.empty:
        st.info("⏳ Esperando datos… `data/cycles_v6b_code.jsonl`")
    else:
        kpi_row(df_b, total=120)
        st.markdown("---")

        col_l, col_r = st.columns(2)
        with col_l:
            chart_delta_evolution(df_b, color=COLORS["verde"], title="Evolución del Delta — V6B")
        with col_r:
            if "bloque" in df_b.columns:
                chart_bloque_comparison(df_b, title="Comparativa Cognitiva (Maestría vs Precisión vs Mixto)")

        if "bloque" in df_b.columns and len(df_b["bloque"].unique()) >= 1:
            st.subheader("Detalle por Bloque")
            bloques_b = sorted(df_b["bloque"].unique())
            tabs_bloques_b = st.tabs(bloques_b)
            CODE_DIMS = ["correctitud", "eficiencia", "robustez", "legibilidad", "simplicidad", "idiomaticidad"]
            for blq, tab_blq in zip(bloques_b, tabs_bloques_b):
                with tab_blq:
                    sub = df_b[df_b["bloque"] == blq]
                    n, w, t, l = len(sub), int(sub["win"].sum()), int(sub["tie"].sum()), int(sub["loss"].sum())
                    wr = w / n * 100 if n > 0 else 0
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Ciclos", n)
                    c2.metric("Win Rate", f"{wr:.1f}%")
                    c3.metric("Δ Medio", f"{sub['delta'].mean():+.4f}")
                    c4.metric("Δ Std", f"{sub['delta'].std():.4f}")
                    
                    col_radar, col_hist = st.columns(2)
                    with col_radar:
                        chart_dimension_radar(sub, CODE_DIMS, blq, BLOQUE_COLORS.get(blq, COLORS["verde"]))
                    with col_hist:
                        fig_hist = px.histogram(sub, x="delta", nbins=15,
                                                title=f"Distribución Delta — {blq}",
                                                color_discrete_sequence=[BLOQUE_COLORS.get(blq, COLORS["verde"])],
                                                template="plotly_dark")
                        fig_hist.add_vline(x=0, line_dash="dash", line_color="white", opacity=0.4)
                        st.plotly_chart(fig_hist, use_container_width=True)

# ══════════════════════════════════════════════
# TAB RESUMEN GLOBAL
# ══════════════════════════════════════════════
with tab_resumen:
    st.subheader("📊 Resumen Global V6")
    st.caption("Hoja de ruta del programa final de código")

    resumen_data = {
        "Experimento": ["V6A", "V6B"],
        "Ciclos Target": [120, 120],
        "Ciclos Actuales": [len(df_a), len(df_b)],
        "Delta Medio": [
            f"{df_a['delta'].mean():+.4f}" if not df_a.empty else "—",
            f"{df_b['delta'].mean():+.4f}" if not df_b.empty else "—",
        ],
        "Win Rate": [
            f"{df_a['win'].mean()*100:.1f}%" if not df_a.empty else "—",
            f"{df_b['win'].mean()*100:.1f}%" if not df_b.empty else "—",
        ],
        "Estado": [
            "✅ COMPLETO" if len(df_a) >= 120 else f"🔄 {len(df_a)}/120",
            "✅ COMPLETO" if len(df_b) >= 120 else f"🔄 {len(df_b)}/120",
        ],
    }
    st.dataframe(pd.DataFrame(resumen_data), use_container_width=True, hide_index=True)

    # Gráfico de progreso global
    st.subheader("Progreso por Experimento")
    fig_prog = go.Figure()
    for exp, curr, total, color in [
        ("V6A", len(df_a), 120, COLORS["azul"]),
        ("V6B", len(df_b), 120, COLORS["verde"]),
    ]:
        fig_prog.add_trace(go.Bar(
            name=exp,
            x=[exp],
            y=[min(curr / total * 100, 100)],
            marker_color=color,
            text=[f"{curr}/{total}"],
            textposition="outside",
        ))
    fig_prog.update_layout(
        title="% Completado por Experimento",
        yaxis=dict(range=[0, 115], title="% Completado"),
        template="plotly_dark",
        height=300,
        showlegend=False,
        margin=dict(t=40, b=20),
    )
    st.plotly_chart(fig_prog, use_container_width=True)

st.markdown("---")
st.caption("🔁 Auto-refresh cada 30 segundos · Cortex-Nexus V6 · Maximiliano Rodrigo Speranza")
