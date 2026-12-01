import pandas as pd
import plotly.express as px
import streamlit as st

from common import D, card, load_long, load_wide, page

page("Veri ve Kalite", step="Adım 1 · Hedef 1",
     lead="Excel dosyası başlıksız okunur, sütun adları Readme'den atanır ve 5 panel uzun formata "
          "çevrilir. Aşağıdaki bulgular dosyada belgelenmemiş noktalardır.")

wide, long = load_wide(), load_long()
c1, c2, c3 = st.columns(3)
with c1:
    card("Geniş tablo", f"{wide.shape[0]:,} × 21".replace(",", "."), "saat × sütun")
with c2:
    card("Uzun tablo", f"{len(long):,}".replace(",", "."), "saat × panel")
with c3:
    card("Eksik hücre", str(int(wide[D.WIDE_COLUMNS].isna().sum().sum())), "yinelenen kayıt da yok")

st.subheader("Ön inceleme bulguları")
q = pd.DataFrame(D.quality_report(wide)).rename(
    columns={"bulgu": "Bulgu", "kanit": "Kanıt (veriden hesaplandı)", "onlem": "Alınan önlem"})
st.dataframe(q, hide_index=True, width="stretch")

st.subheader("'Dewpoint' sütunu neden bağıl nem?")
st.markdown("Çiy noktası tanım gereği hava sıcaklığından büyük olamaz. Grafikteki çizginin üstündeki "
            "her nokta bu kuralı ihlal ediyor; değer aralığı (7–94) ve sıcaklıkla ters ilişki bağıl neme uyuyor.")
sample = wide.sample(2000, random_state=0)
fig = px.scatter(sample, x="temp", y="rh", opacity=0.35, color_discrete_sequence=["#e11d48"],
                 labels={"temp": "Hava sıcaklığı (°C)", "rh": "'Dewpoint' sütunu"})
fig.add_shape(type="line", x0=-15, y0=-15, x1=40, y1=40, line=dict(color="#1c1917", dash="dash"))
fig.add_annotation(x=30, y=33, text="y = x (çiy noktası sınırı)", showarrow=False, font=dict(size=11))
fig.update_layout(height=360)
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Rüzgâr hızı dağılımı")
    fig = px.histogram(wide, x="wind", nbins=40, color_discrete_sequence=["#0d9488"],
                       labels={"wind": "Rüzgâr hızı (Readme birimi: m/s)"})
    fig.update_layout(height=300, yaxis_title="saat")
    st.plotly_chart(fig, width="stretch")
    st.caption("En yüksek 52: m/s için fırtına seviyesinin üstü; km/h daha olası. "
               "Ağaç modelleri ölçek değişikliğine duyarsız olduğundan sonuçları etkilemez.")
with c2:
    st.subheader("Hava durumu kodları")
    wc = wide["weather"].value_counts().sort_index().reset_index()
    wc.columns = ["kod", "saat"]
    fig = px.bar(wc, x="kod", y="saat", color_discrete_sequence=["#d97706"])
    fig.update_layout(height=300, xaxis=dict(dtick=1))
    st.plotly_chart(fig, width="stretch")
    st.caption("Kod 8 hiç görülmüyor; kodların anlamı Readme'de yok. One-hot kodlanır.")

st.subheader("Sızıntı kontrolü")
st.markdown("`Total PV Power` her satırda 5 panelin toplamına **tam** eşit. Girdi olarak kullanılırsa "
            "hedefi doğrudan ele verir. Bu nedenle hem `Total` hem de diğer panellerin güçleri girdi "
            "listesinden çıkarıldı; kod tarafında bir `assert` ile korunuyor.")
from pvlab.models import CATEGORICAL, NUMERIC  # noqa: E402
st.code("Model girdileri: " + ", ".join(NUMERIC + CATEGORICAL), language=None)

with st.expander("Uzun formatlı tablonun ilk satırları"):
    st.dataframe(long[long["daylight"]].head(50), width="stretch")
    st.download_button("Uzun tabloyu CSV indir", long.to_csv(index=False).encode("utf-8"),
                       "pv_long.csv", "text/csv")
