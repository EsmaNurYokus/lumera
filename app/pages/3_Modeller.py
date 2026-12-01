import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (COLORS, M, cv_params, cv_predictions, month_label, page, results_ready,
                    summary, verdict)

page("Modeller ve H1", step="Adım 3 · Hedef 2",
     lead="Dört model aylık blok çapraz doğrulama ile karşılaştırılır: her ay sırayla test edilir, "
          "test ayına komşu ±1 gün eğitimden çıkarılır, hiperparametreler yalnızca eğitim aylarında seçilir.")

with st.expander("Model tanımları ve doğrulama düzeni", expanded=not results_ready()):
    st.markdown("""
| Model | Tanım |
|---|---|
| **B0** | İklimsel ortalama — eğitim aylarındaki aynı saat × panel ortalaması (hava bilgisi yok) |
| **B1** | Doğrusal fiziksel-esinli regresyon: `P ≈ a·G·cosθ + b·G + c·G·T` |
| **RF** | Random Forest, tüm özellikler |
| **GB** | Histogram Gradient Boosting, tüm özellikler (önerilen ana model) |

- Gece saatleri (ışınım = 0) için tahmin 0; modeller yalnızca gündüz satırlarında eğitilir.
- Panel kimliği özellik değildir; yönelim bilgisi geliş açısı kosinüsünden gelir. Bu sayede model, görülmemiş yönelime de uygulanabilir.
- Tüm ölçütler yalnızca gündüz saatlerinde hesaplanır. nMAE = MAE / ortalama gündüz üretimi.
""")

with st.container(border=True):
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown("**Deneyleri çalıştır**  \nHızlı mod hiperparametre aramasını atlar (~1 dk). "
                    "Tam mod her ay için iç CV ile arama yapar (birkaç dakika).")
    with c2:
        fast = st.toggle("Hızlı mod", value=False)
        run = st.button("Çalıştır", type="primary", width="stretch")
    if run:
        from pvlab.pipeline import run as run_pipeline
        with st.status("Deneyler çalışıyor…", expanded=True) as status:
            run_pipeline(fast=fast, log=st.write)
            status.update(label="Tamamlandı", state="complete")
        st.cache_data.clear()
        st.rerun()

if not results_ready():
    st.stop()

pred, s = cv_predictions(), summary()

st.subheader("Genel sonuç (gündüz, 10 ay birleşik)")
overall = M.metric_table(pred)
cols = st.columns(4)
b1_mae = overall.set_index("model").loc["B1", "MAE"]
for col, (_, r) in zip(cols, overall.iterrows()):
    delta = None if r["model"] == "B1" else f"{100 * (r['MAE'] - b1_mae) / b1_mae:+.0f}% vs B1"
    col.metric(M.MODEL_LABELS[r["model"]], f"{r['MAE']:.1f} W", delta, delta_color="inverse")
st.dataframe(overall.set_index("model").rename(index=M.MODEL_LABELS)
             .style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "nMAE": "{:.1f}%", "R2": "{:.3f}",
                            "Bias": "{:+.2f}"}), width="stretch")

st.subheader("H1 · Aylık gündüz MAE")
by_month = M.metric_table(pred, by="month")
by_month["Ay"] = by_month["month"].map(month_label)
fig = px.line(by_month, x="Ay", y="MAE", color="model", markers=True, color_discrete_map=COLORS,
              labels={"MAE": "Gündüz MAE (W)", "model": ""},
              category_orders={"model": M.MODEL_NAMES})
fig.update_layout(height=380)
st.plotly_chart(fig, width="stretch")

h1 = M.wilcoxon_h1(pred)
c1, c2 = st.columns([2, 3])
with c1:
    verdict(h1["supported"], "H1 " + ("desteklendi" if h1["supported"] else "desteklenmedi"),
            f"GB, B1'den <b>{h1['wins']}/{h1['n']}</b> ayda daha düşük MAE elde etti (eşik: ≥7).<br>"
            f"Wilcoxon işaretli sıra testi (tek yönlü, GB &lt; B1): W = {h1['statistic']:.0f}, "
            f"<b>p = {h1['p_value']:.4f}</b> (α = 0,05).")
with c2:
    d = h1["diff"].reset_index()
    d.columns = ["month", "fark"]
    d["Ay"] = d["month"].map(month_label)
    fig = go.Figure(go.Bar(x=d["Ay"], y=d["fark"],
                           marker_color=["#0d9488" if v < 0 else "#e11d48" for v in d["fark"]]))
    fig.update_layout(height=260, title="MAE(GB) − MAE(B1)  ·  negatif = GB daha iyi", yaxis_title="W")
    st.plotly_chart(fig, width="stretch")

st.subheader("Bir haftayı yakından incele")
days = sorted(pred["day"].unique())
c1, c2 = st.columns([3, 1])
with c1:
    start = st.slider("Başlangıç günü", int(days[0]), int(days[-1]) - 6, 15)
with c2:
    panel = st.selectbox("Panel", [1, 2, 3, 4, 5], format_func=lambda p: f"PV-{p}")
w = pred[(pred["panel"] == panel) & pred["day"].between(start, start + 6)].sort_values(["day", "hour"])
x = (w["day"] - start) * 24 + w["hour"]
fig = go.Figure()
fig.add_scatter(x=x, y=w["power"], name="Ölçülmüş", line=dict(color=COLORS["Ölçülmüş"], width=3))
for m in M.MODEL_NAMES:
    fig.add_scatter(x=x, y=w[m], name=m, line=dict(color=COLORS[m], width=1.6,
                                                     dash="dot" if m.startswith("B") else "solid"))
fig.update_layout(height=360, xaxis_title="Saat (pencere başından)", yaxis_title="W")
st.plotly_chart(fig, width="stretch")

with st.expander("Her ay seçilen hiperparametreler"):
    p = cv_params()
    p["Ay"] = p["month"].map(month_label)
    st.dataframe(p.drop(columns="month"), hide_index=True, width="stretch")
    st.caption(f"Sonuçların üretildiği mod: {'hızlı' if s['fast'] else 'tam'} · süre {s['seconds']} sn")
