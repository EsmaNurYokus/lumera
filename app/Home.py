import streamlit as st

from common import card, load_wide, page, results_ready, summary, verdict

page("Lumera",
     step="Afet toplanma alanlarında güneş enerjisi",
     lead="Ölçülmüş PV verisinden öğrenen bir kestirim modelinin hatası, toplanma alanlarının "
          "24/48/72 saatlik şebeke kesintisinde kritik yükü karşılama oranını ne kadar değiştirir?")

wide = load_wide()
c1, c2, c3, c4 = st.columns(4)
with c1:
    card("Saatlik kayıt", f"{len(wide):,}".replace(",", "."), "295 gün × 24 saat")
with c2:
    card("Panel", "5", "farklı eğim ve azimut")
with c3:
    card("Gündüz satırı", f"%{100 * wide['daylight'].mean():.0f}", "ışınım > 0")
with c4:
    card("Dönem", f"{wide['date'].min():%d.%m} – {wide['date'].max():%d.%m}", "Kasım–Aralık yok")

st.write("")
st.subheader("Adımlar")
steps = [
    ("1 · Veri ve Kalite", "Başlıksız sayfa, birim şüpheleri, sızıntı kontrolü — belgelenmemiş noktalar."),
    ("2 · Keşifsel Analiz", "Üretim profilleri, panel yönelimi farkları, hava durumu etkisi."),
    ("3 · Modeller (H1)", "B0, B1, Random Forest, Gradient Boosting · aylık blok CV · Wilcoxon."),
    ("4 · Genelleme ve Hata", "Bir paneli dışarıda bırakma (LOPO), hata kırılımları, özellik önemi."),
    ("5 · Kesinti Simülasyonu (H2)", "Toplanma alanları için saatlik batarya dengesi, 3 üretim profili."),
    ("6 · Sonuç Raporu", "Hipotezlerin özeti ve indirilebilir tablolar."),
]
cols = st.columns(3)
for i, (t, d) in enumerate(steps):
    with cols[i % 3]:
        st.markdown(f'<div class="card"><b>{t}</b><div class="s" style="margin-top:.3rem">{d}</div></div>',
                    unsafe_allow_html=True)
        st.write("")

st.subheader("Durum")
if results_ready():
    s = summary()
    h1 = s["h1"]
    verdict(h1["supported"], "Model sonuçları hazır",
            f"En iyi ağaç modeli: <b>{s['best_model']}</b> · GB, B1'den {h1['wins']}/{h1['n']} ayda daha iyi "
            f"(Wilcoxon p = {h1['p_value']:.4f}) · mod: {'hızlı' if s['fast'] else 'tam (hiperparametre aramalı)'}")
else:
    verdict(False, "Model sonuçları yok", "Modeller sayfasından deneyleri çalıştırın.")

st.caption("Prototip resmî toplanma alanı belirlemez; yalnızca planlama amaçlı karar desteği sunar. "
           "Veri: Çunkaş, Arslan ve Çevik (2026), Zenodo, doi:10.5281/zenodo.19245713 (CC BY 4.0).")
