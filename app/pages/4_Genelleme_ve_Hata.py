import pandas as pd
import plotly.express as px
import streamlit as st

from common import COLORS, M, cv_predictions, importance, lopo_predictions, month_label, page, \
    require_results

page("Genelleme ve Hata Analizi", step="Adım 4 · Hedef 3",
     lead="Toplanma alanlarındaki paneller veri setindekilerden farklı yönelimde olacak. Bu yüzden her "
          "seferinde bir paneli eğitimden tamamen çıkarıp modelin onu ne kadar iyi tahmin ettiğine bakıyoruz.")
require_results()

cv, lopo = cv_predictions(), lopo_predictions()

st.subheader("Bir paneli dışarıda bırakma (LOPO)")
a = M.metric_table(cv, by="panel").assign(düzen="Panel eğitimde")
b = M.metric_table(lopo, by="panel").assign(düzen="Panel dışarıda (LOPO)")
both = pd.concat([a, b])
both["Panel"] = "PV-" + both["panel"].astype(str)
fig = px.bar(both[both["model"].isin(["B1", "RF", "GB"])], x="Panel", y="MAE", color="model",
             barmode="group", facet_col="düzen", color_discrete_map=COLORS,
             category_orders={"model": ["B1", "RF", "GB"]}, labels={"MAE": "Gündüz MAE (W)", "model": ""})
fig.for_each_annotation(lambda an: an.update(text=an.text.split("=")[-1]))
fig.update_layout(height=380)
st.plotly_chart(fig, width="stretch")

pivot = both.groupby(["düzen", "model"])["MAE"].mean().unstack(0)
pivot["Artış (%)"] = 100 * (pivot["Panel dışarıda (LOPO)"] - pivot["Panel eğitimde"]) / pivot["Panel eğitimde"]
st.dataframe(pivot.loc[M.MODEL_NAMES].rename(index=M.MODEL_LABELS)
             .style.format("{:.2f}"), width="stretch")
st.caption("Görülmemiş yönelimde hatadaki artış küçükse, model geliş açısı kosinüsü üzerinden yönelimi "
           "genelleyebiliyor demektir.")

st.subheader("Hata kırılımları (aylık blok CV, gündüz)")
model = st.radio("Model", M.MODEL_NAMES, index=3, horizontal=True, format_func=M.MODEL_LABELS.get)
day = cv[cv["daylight"]].assign(abs_err=lambda d: (d[model] - d["power"]).abs(),
                                err=lambda d: d[model] - d["power"])
c1, c2 = st.columns(2)
with c1:
    hm = day.pivot_table(index="month", columns="hour", values="abs_err", aggfunc="mean")
    fig = px.imshow(hm, aspect="auto", color_continuous_scale="Reds",
                    y=[month_label(m) for m in hm.index], labels=dict(x="Saat", y="", color="MAE"))
    fig.update_layout(height=340, title="Ay × saat MAE (W)")
    st.plotly_chart(fig, width="stretch")
with c2:
    w = day.groupby("weather")["abs_err"].agg(["mean", "size"]).reset_index()
    w["weather"] = w["weather"].astype(str)
    fig = px.bar(w, x="weather", y="mean", text="size", color_discrete_sequence=[COLORS.get(model)],
                 labels={"weather": "Hava kodu", "mean": "MAE (W)"})
    fig.update_traces(texttemplate="n=%{text}", textposition="outside")
    fig.update_layout(height=340, title="Hava koduna göre MAE")
    st.plotly_chart(fig, width="stretch")

fig = px.histogram(day, x="err", nbins=80, color_discrete_sequence=[COLORS.get(model)],
                   labels={"err": "Tahmin − ölçülen (W)"})
fig.update_layout(height=260, title="Hata dağılımı", yaxis_title="satır")
st.plotly_chart(fig, width="stretch")

st.subheader("Özellik önemi · Gradient Boosting (permutation importance)")
imp = importance().sort_values("mean")
fig = px.bar(imp, x="mean", y="feature", error_x="std", orientation="h",
             color_discrete_sequence=[COLORS["GB"]],
             labels={"mean": "MAE artışı (W) — özellik karıştırılınca", "feature": ""})
fig.update_layout(height=420)
st.plotly_chart(fig, width="stretch")
st.caption("Her aylık katmanda test ayı üzerinde hesaplanıp aylar boyunca ortalanmıştır. "
           "Işınım veya geliş açısı karıştırıldığında türetilmiş `poa = G·cosθ` da yeniden hesaplanır.")
