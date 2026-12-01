import pandas as pd
import streamlit as st

from common import D, M, cv_predictions, lopo_predictions, page, require_results, summary, verdict
from pvlab import simulation as S

page("Sonuç Raporu", step="Adım 6 · Hedef 5",
     lead="Hipotezlerin özeti, sınırlılıklar ve indirilebilir tablolar. Varsayılan simülasyon ayarlarıyla "
          "(başlangıç 00:00, %100 dolu batarya, %20 alt sınır, %95 verim) hesaplanır.")
require_results()

s, pred = summary(), cv_predictions()
best = s["best_model"]
overall = M.metric_table(pred).set_index("model")
h1 = M.wilcoxon_h1(pred)


@st.cache_data(show_spinner="Simülasyon çalışıyor…")
def default_sim(model_col: str, mtime: float):
    sites = [S.Site(**r) for r in pd.read_csv(D.DATA_DIR / "sites.csv").fillna({"note": ""}).to_dict("records")]
    prof = S.per_panel_profiles(cv_predictions(), [model_col, "B0"])
    return S.compare_profiles(prof, sites, list(S.LOAD_SCENARIOS), [24, 48, 72], [model_col, "B0"])


sim_model = "GB"
sim = default_sim(sim_model, (D.RESULTS_DIR / "cv_predictions.parquet").stat().st_mtime)
h2 = S.h2_summary(sim, sim_model)
lopo = M.metric_table(lopo_predictions()).set_index("model")

c1, c2 = st.columns(2)
with c1:
    verdict(h1["supported"], "H1 — Gradient Boosting, doğrusal baseline'dan daha doğru",
            f"Gündüz MAE: GB <b>{overall.loc['GB', 'MAE']:.1f} W</b> · B1 {overall.loc['B1', 'MAE']:.1f} W "
            f"({100 * (1 - overall.loc['GB', 'MAE'] / overall.loc['B1', 'MAE']):.0f}% daha düşük).<br>"
            f"GB {h1['wins']}/{h1['n']} ayda daha iyi; Wilcoxon p = {h1['p_value']:.4f}.")
with c2:
    o = h2["overall"]
    verdict(h2["supported"], "H2 — Model kestirimi karar sonucunu korur",
            f"|Sapma| medyanı: GB <b>{o.loc[sim_model, 'median']:.2f} yp</b> · B0 {o.loc['B0', 'median']:.2f} yp; "
            f"ortalama: GB {o.loc[sim_model, 'mean']:.2f} · B0 {o.loc['B0', 'mean']:.2f} yp; "
            f"p90: GB {o.loc[sim_model, 'p90']:.2f} · B0 {o.loc['B0', 'p90']:.2f} yp.")

st.subheader("Özet tablo")
rows = []
for m in M.MODEL_NAMES:
    rows.append({"Model": M.MODEL_LABELS[m], "Gündüz MAE (W)": overall.loc[m, "MAE"],
                 "RMSE (W)": overall.loc[m, "RMSE"], "nMAE (%)": overall.loc[m, "nMAE"],
                 "R² (gündüz)": overall.loc[m, "R2"], "LOPO MAE (W)": lopo.loc[m, "MAE"]})
st.dataframe(pd.DataFrame(rows).style.format(precision=2), hide_index=True, width="stretch")
st.caption(f"Genel MAE'ye göre en iyi ağaç modeli: {best}. H2 testi önerideki ana model (GB) ile yapılmıştır.")

st.subheader("H2 · senaryo ve süreye göre |sapma|")
by = h2["by"].pivot_table(index=["scenario", "duration"], columns="profile", values=["median", "p90"])
st.dataframe(by.style.format("{:.2f}"), width="stretch")

st.subheader("Sınırlılıklar")
st.markdown(f"""
- **Tek çatı sistemi** ve konumu yazarlarca teyit edilmemiş veri (basınç ≈ 900 hPa Konya ile tutarlı).
- **Kasım–Aralık yok**: kış kötü durumu yalnızca Ocak–Şubat'a dayanır; gerçek kış ihtiyacı daha yüksek olabilir.
- **Yük değerleri varsayımdır**; sonuçlar senaryolara ayrı raporlanmıştır.
- **Toplanma alanları** örnek/varsayımsaldır; gerçek alanlar e-Devlet'ten derlenince `data/sites.csv` güncellenmelidir.
- **'Dewpoint' sütunu** değer aralığı nedeniyle bağıl nem olarak yorumlanmıştır; rüzgâr birimi belirsizdir.
- Yıl bilgisi veride yok; gün numaraları {D.ASSUMED_YEAR} yılına (artık olmayan) eşlenmiştir.
""")

st.subheader("İndir")
c1, c2, c3 = st.columns(3)
c1.download_button("CV tahminleri (CSV)", pred.to_csv(index=False).encode("utf-8"), "cv_tahminleri.csv")
c2.download_button("Aylık MAE (CSV)", h1["monthly"].to_csv().encode("utf-8"), "aylik_mae.csv")
c3.download_button("Simülasyon (CSV)", sim.to_csv(index=False).encode("utf-8"), "simulasyon.csv")
