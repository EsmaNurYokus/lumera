import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, D, M, cv_predictions, page, require_results, summary, verdict
from pvlab import simulation as S

page("Kesinti Simülasyonu ve H2", step="Adım 5 · Hedef 4",
     lead="Her toplanma alanı için saatlik batarya dengesi kurulur. 24/48/72 saatlik kesinti veri "
          "döneminin her gününde başlatılır ve üç üretim profiliyle çalıştırılır: ölçülmüş, en iyi model "
          "kestirimi ve B0. Model profili, modelin o ayı hiç görmeden ürettiği (çapraz doğrulama) tahmindir.")
require_results()

SITES_CSV = D.DATA_DIR / "sites.csv"
best = summary()["best_model"]

# ---------------------------------------------------------------- girdiler
st.subheader("Toplanma alanları")
st.caption("Örnek alanlar varsayımsaldır. e-Devlet AFAD Toplanma Alanı Sorgulama'dan derlediğiniz "
           "gerçek alanlarla tabloyu düzenleyip kaydedin.")
sites_df = st.data_editor(pd.read_csv(SITES_CSV), num_rows="dynamic", width="stretch",
                          column_config={
                              "name": "Alan", "people": st.column_config.NumberColumn("Kişi", min_value=1),
                              "n_panels": st.column_config.NumberColumn("Panel (~300 Wp)", min_value=0),
                              "battery_kwh": st.column_config.NumberColumn("Batarya (kWh)", min_value=0.0),
                              "note": "Not"})
if st.button("Alan tablosunu kaydet"):
    sites_df.to_csv(SITES_CSV, index=False)
    st.success("Kaydedildi.")
sites = [S.Site(**r) for r in sites_df.dropna(subset=["name"]).fillna({"note": ""}).to_dict("records")]

with st.sidebar:
    st.header("Simülasyon ayarları")
    model_col = st.selectbox("Model profili", ["GB", "RF", "B1"],
                             index=["GB", "RF", "B1"].index(best) if best in ["GB", "RF"] else 0,
                             help=f"Genel MAE'ye göre en iyi ağaç modeli: {best}")
    start_hour = st.select_slider("Kesinti başlangıç saati", list(range(1, 25)), value=1,
                                  format_func=lambda h: f"{h - 1:02d}:00")
    soc_start = st.slider("Başlangıç batarya doluluğu", 0.2, 1.0, 1.0, 0.05, format="%.2f")
    soc_min = st.slider("En düşük doluluk (derin deşarj sınırı)", 0.0, 0.5, 0.2, 0.05, format="%.2f")
    eff = st.slider("Şarj / deşarj verimi", 0.80, 1.0, 0.95, 0.01)
    st.divider()
    st.markdown("**Yük senaryoları** (varsayım)")
    st.dataframe(pd.DataFrame(S.LOAD_SCENARIOS).T.rename(columns={
        "lighting_w": "Aydınlatma W", "phone_wh_per_person": "Wh/kişi·gün",
        "comm_w": "İletişim W", "charge_share": "Şarj eden oran"}), width="stretch")
cfg = S.BatteryConfig(soc_start=soc_start, soc_min=soc_min, eff_charge=eff, eff_discharge=eff)


@st.cache_data(show_spinner="Simülasyon çalışıyor…")
def run_sim(sites_key: str, model_col: str, start_hour: int, cfg_key: tuple):
    profiles = S.per_panel_profiles(cv_predictions(), [model_col, "B0"])
    return S.compare_profiles(profiles, sites, list(S.LOAD_SCENARIOS), [24, 48, 72],
                              [model_col, "B0"], start_hour, cfg)


sim = run_sim(sites_df.to_json(), model_col, start_hour,
              (soc_start, soc_min, eff, D.RESULTS_DIR.joinpath("cv_predictions.parquet").stat().st_mtime))
pcolors = {**COLORS, model_col: COLORS.get(model_col, "#e11d48")}

# ---------------------------------------------------------------- H2
st.subheader("H2 · Kestirim hatası karar sonucuna ne kadar yansıyor?")
h2 = S.h2_summary(sim, model_col)
o = h2["overall"]
c1, c2, c3 = st.columns(3)
c1.metric(f"{model_col} · |sapma| medyanı", f"{o.loc[model_col, 'median']:.2f} yp",
          f"ortalama {o.loc[model_col, 'mean']:.2f} · p90 {o.loc[model_col, 'p90']:.2f}", delta_color="off")
c2.metric("B0 · |sapma| medyanı", f"{o.loc['B0', 'median']:.2f} yp",
          f"ortalama {o.loc['B0', 'mean']:.2f} · p90 {o.loc['B0', 'p90']:.2f}", delta_color="off")
with c3:
    verdict(h2["supported"], "H2 " + ("desteklendi" if h2["supported"] else "desteklenmedi"),
            f"Medyan ≤ 5 yp: <b>{'evet' if h2['within'] else 'hayır'}</b> · "
            f"B0'dan küçük: <b>{'evet' if h2['smaller'] else 'hayır'}</b>")
st.caption("yp = yüzde puanı. Sapma = (profil ile karşılama oranı) − (ölçülmüş üretimle karşılama oranı); "
           "tüm alan × senaryo × süre × başlangıç günü üzerinden. Medyanlar eşitse ortalama, o da eşitse p90 "
           "karşılaştırılır.")

dev = sim[sim["profile"] != "Ölçülmüş"].copy()
fig = px.box(dev, x="scenario", y="dev_pp", color="profile", facet_col="duration", points=False,
             color_discrete_map=pcolors, category_orders={"scenario": list(S.LOAD_SCENARIOS)},
             labels={"dev_pp": "Sapma (yp)", "scenario": "", "profile": "Profil"})
fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1] + " saat"))
fig.add_hline(y=0, line_color="#1c1917", line_width=1)
fig.update_layout(height=380)
st.plotly_chart(fig, width="stretch")
st.caption("B0 kötü havayı göremediği için bulutlu dönemlerde karşılama oranını olduğundan yüksek gösterir "
           "(pozitif sapma) — planlamada en tehlikeli hata türü budur.")

# ---------------------------------------------------------------- alan bazında
st.subheader("Kritik yük karşılama oranı")
c1, c2 = st.columns([1, 3])
with c1:
    scen = st.radio("Yük senaryosu", list(S.LOAD_SCENARIOS), index=1)
    dur = st.radio("Kesinti süresi", [24, 48, 72], index=2, format_func=lambda d: f"{d} saat")
sub = sim[(sim["scenario"] == scen) & (sim["duration"] == dur)]
agg = (sub.groupby(["site", "profile"])
       .agg(medyan=("served_pct", "median"), p10=("served_pct", lambda s: s.quantile(0.1)),
            karsilanamayan_wh=("unmet_wh", "median"), ozerklik_h=("autonomy_h", "median"))
       .reset_index())
with c2:
    fig = go.Figure()
    order = [s.name for s in sites]
    for prof in ["Ölçülmüş", model_col, "B0"]:
        a = agg[agg["profile"] == prof].set_index("site").reindex(order)
        fig.add_bar(x=order, y=a["p10"], name=prof, marker_color=pcolors[prof])
    fig.update_layout(barmode="group", height=360, yaxis=dict(title="%10'luk dilim karşılama (%)",
                                                              range=[0, 105]),
                      title="Kötü günler (%10'luk dilim) — profil karşılaştırması")
    st.plotly_chart(fig, width="stretch")

tbl = agg[agg["profile"] == "Ölçülmüş"].drop(columns="profile").rename(columns={
    "site": "Alan", "medyan": "Medyan %", "p10": "%10 dilim %",
    "karsilanamayan_wh": "Karşılanamayan (Wh, medyan)", "ozerklik_h": "Özerklik (saat, medyan)"})
st.dataframe(tbl.style.format({"Medyan %": "{:.1f}", "%10 dilim %": "{:.1f}",
                               "Karşılanamayan (Wh, medyan)": "{:,.0f}",
                               "Özerklik (saat, medyan)": "{:.0f}"}),
             hide_index=True, width="stretch",
             column_config={"%10 dilim %": st.column_config.ProgressColumn(
                 "%10 dilim %", min_value=0, max_value=100, format="%.1f")})

# ---------------------------------------------------------------- tek kesinti izi
st.subheader("Tek bir kesintiyi izle")
c1, c2 = st.columns([1, 3])
with c1:
    site_name = st.selectbox("Alan", [s.name for s in sites])
    site = next(s for s in sites if s.name == site_name)
    worst_day = int(sub[(sub["site"] == site_name) & (sub["profile"] == "Ölçülmüş")]
                    .nsmallest(1, "served_pct")["start_day"].iloc[0])
    day = st.number_input("Başlangıç günü", 1, 296 - dur // 24, worst_day,
                          help="Varsayılan: bu alan için en kötü başlangıç günü")
profiles = S.per_panel_profiles(cv_predictions(), [model_col, "B0"])
hours_idx = profiles.index.get_level_values("hour").to_numpy()
day_idx = profiles.index.get_level_values("day").to_numpy()
s0 = int(np.where((day_idx == day) & (hours_idx == start_hour))[0][0])
sl = slice(s0, s0 + dur)
load = S.hourly_load(hours_idx[sl], site.people, S.LOAD_SCENARIOS[scen])
with c2:
    fig = go.Figure()
    fig.add_scatter(y=load, name="Kritik yük", line=dict(color="#57534e", dash="dash"))
    for prof, col in [("Ölçülmüş", "power"), (model_col, model_col), ("B0", "B0")]:
        pv = profiles[col].to_numpy()[sl] * site.n_panels
        _, _, _, soc = S.simulate_window(pv, load, site.battery_kwh * 1000, cfg)
        fig.add_scatter(y=pv, name=f"PV · {prof}", line=dict(color=pcolors[prof], width=1.5))
        fig.add_scatter(y=soc / 1000, name=f"SOC · {prof}", yaxis="y2",
                        line=dict(color=pcolors[prof], width=3), opacity=0.5)
    fig.update_layout(height=380, xaxis_title="Kesinti başından itibaren saat",
                      yaxis=dict(title="Güç (W)"),
                      yaxis2=dict(title="Batarya (kWh)", overlaying="y", side="right", showgrid=False))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- boyutlandırma
st.subheader("Kapasite haritası: kaç panel ve ne kadar batarya?")
st.caption(f"{site_name} · {site.people} kişi · {scen} yük · {dur} saat · ölçülmüş üretim. "
           "Hücre = kötü günlerde (%10'luk dilim) karşılama oranı.")
panels_grid = np.unique(np.linspace(max(1, site.n_panels // 3), site.n_panels * 2 + 2, 9).astype(int))
batt_grid = np.round(np.linspace(max(1.0, site.battery_kwh / 3), site.battery_kwh * 2.5 + 2, 9), 1)
z = np.array([[np.quantile(S.simulate_site(profiles["power"], S.Site("x", site.people, int(n), float(b)),
                                           S.LOAD_SCENARIOS[scen], dur, start_hour, cfg).served_ratio, 0.1) * 100
               for n in panels_grid] for b in batt_grid])
fig = px.imshow(z, x=[str(n) for n in panels_grid], y=[f"{b:g}" for b in batt_grid], origin="lower",
                color_continuous_scale="RdYlGn", zmin=40, zmax=100, text_auto=".0f", aspect="auto",
                labels=dict(x="Panel sayısı", y="Batarya (kWh)", color="%"))
fig.update_layout(height=420)
st.plotly_chart(fig, width="stretch")

st.download_button("Tüm simülasyon sonuçlarını CSV indir", sim.to_csv(index=False).encode("utf-8"),
                   "simulasyon.csv", "text/csv")
