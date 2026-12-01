import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import PANEL_COLORS, load_long, load_wide, month_label, page

page("Keşifsel Analiz", step="Adım 2",
     lead="Üretimin saatten saate, aydan aya ve panelden panele nasıl değiştiğine bakıyoruz. "
          "Yıllık ortalamayla boyutlandırmanın neden yanıltıcı olabileceği burada görülür.")

wide, long = load_wide(), load_long()

st.subheader("Günlük toplam üretim")
daily = wide.groupby("date").agg(kwh=("total", lambda s: s.sum() / 1000)).reset_index()
daily["7 gün ort."] = daily["kwh"].rolling(7, center=True).mean()
fig = go.Figure()
fig.add_bar(x=daily["date"], y=daily["kwh"], marker_color="#fda4af", name="Günlük (kWh)")
fig.add_scatter(x=daily["date"], y=daily["7 gün ort."], line=dict(color="#e11d48", width=2.5),
                name="7 günlük ortalama")
fig.update_layout(height=340, yaxis_title="kWh / gün (5 panel)")
st.plotly_chart(fig, width="stretch")
worst = daily.nsmallest(1, "kwh").iloc[0]
best = daily.nlargest(1, "kwh").iloc[0]
st.caption(f"En düşük gün {worst['date']:%d.%m}: {worst['kwh']:.2f} kWh · en yüksek {best['date']:%d.%m}: "
           f"{best['kwh']:.2f} kWh · oran ≈ {best['kwh'] / max(worst['kwh'], 1e-3):.0f}×. "
           "Bulutlu kış günleri ortalamanın çok altında kalıyor.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Ay × saat ortalama gücü")
    hm = wide.pivot_table(index="month", columns="hour", values="total", aggfunc="mean")
    fig = px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd",
                    labels=dict(x="Saat", y="Ay", color="W"),
                    y=[month_label(m) for m in hm.index])
    fig.update_layout(height=360)
    st.plotly_chart(fig, width="stretch")
with c2:
    st.subheader("Panellerin ortalama gün profili")
    prof = long.groupby(["panel", "hour"])["power"].mean().reset_index()
    fig = px.line(prof, x="hour", y="power", color="panel", color_discrete_sequence=PANEL_COLORS,
                  labels={"hour": "Saat", "power": "Ortalama güç (W)", "panel": "Panel"})
    fig.update_layout(height=360)
    st.plotly_chart(fig, width="stretch")

st.subheader("Fiziksel ilişki: düzlem-içi ışınım ve güç")
st.markdown("Işınım × geliş açısı kosinüsü (`G·cosθ`) güçle neredeyse doğrusal; sapmalar sıcaklık, "
            "bulut geçişi ve saatlik ortalamadan kaynaklanıyor. B1 baseline'ı bu ilişkiye dayanıyor.")
panel = st.radio("Panel", [1, 2, 3, 4, 5], horizontal=True, format_func=lambda p: f"PV-{p}")
d = long[(long["panel"] == panel) & long["daylight"]]
fig = px.scatter(d, x="poa", y="power", color="temp", opacity=0.5, color_continuous_scale="RdBu_r",
                 labels={"poa": "G·cosθ (W/m²)", "power": "Güç (W)", "temp": "°C"})
fig.update_layout(height=380)
st.plotly_chart(fig, width="stretch")

st.subheader("Hava durumu koduna göre gündüz üretimi")
dd = long[long["daylight"]].copy()
dd["weather"] = dd["weather"].astype(str)
fig = px.box(dd, x="weather", y="power", color_discrete_sequence=["#0d9488"], points=False,
             labels={"weather": "Hava kodu", "power": "Panel gücü (W)"},
             category_orders={"weather": [str(i) for i in range(1, 11)]})
fig.update_layout(height=320)
st.plotly_chart(fig, width="stretch")
