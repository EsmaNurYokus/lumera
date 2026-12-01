"""Adım 4 — Toplanma alanları için saatlik batarya dengesi ve kesinti simülasyonu.

Her alan: N adet panel (veri setindeki panellere benzer ~300 Wp), bir batarya ve bir kişi kapasitesi.
Üretim profili, veri setindeki 5 panelin saat başına ortalama gücü (W/panel) × panel sayısıdır.
Üç profil karşılaştırılır: ölçülmüş, en iyi model (OOF kestirimi) ve B0.

Batarya kuralları (saat adımı):
  net = üretim − yük
  net ≥ 0 → fazlası (verim ile) bataryaya, kapasite sınırında kırpılır
  net < 0 → açık bataryadan (verim ile) karşılanır, en düşük SOC sınırına kadar
  karşılanamayan kısım "karşılanamayan enerji"dir.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---- yük senaryoları (cihaz teknik belgelerine dayalı VARSAYIMLAR, ölçülmüş değildir)
# lighting_w: alan başına LED aydınlatma gücü (gece saatlerinde açık)
# phone_wh_per_person: kişi başı günlük telefon şarjı (≈ 15 Wh/şarj × şarj sayısı)
# comm_w: telsiz / modem / anons sistemi sürekli yükü
LOAD_SCENARIOS = {
    "Düşük": {"lighting_w": 200, "phone_wh_per_person": 10, "comm_w": 30, "charge_share": 0.3},
    "Orta": {"lighting_w": 400, "phone_wh_per_person": 15, "comm_w": 60, "charge_share": 0.5},
    "Yüksek": {"lighting_w": 800, "phone_wh_per_person": 25, "comm_w": 120, "charge_share": 0.7},
}
NIGHT_HOURS = set(range(19, 25)) | set(range(1, 7))   # saat etiketi 1..24
CHARGE_HOURS = set(range(8, 23))                        # şarj talebinin yayıldığı saatler


def hourly_load(hours: np.ndarray, people: int, scenario: dict) -> np.ndarray:
    """Saat etiketleri (1..24) için W cinsinden kritik yük."""
    hours = np.asarray(hours)
    lighting = np.where(np.isin(hours, list(NIGHT_HOURS)), scenario["lighting_w"], 0.0)
    daily_phone_wh = people * scenario["charge_share"] * scenario["phone_wh_per_person"]
    phone = np.where(np.isin(hours, list(CHARGE_HOURS)), daily_phone_wh / len(CHARGE_HOURS), 0.0)
    return lighting + phone + scenario["comm_w"]


@dataclass
class Site:
    name: str
    people: int
    n_panels: int
    battery_kwh: float
    note: str = ""


@dataclass
class BatteryConfig:
    soc_start: float = 1.0      # kesinti başında doluluk (0–1)
    soc_min: float = 0.2        # derin deşarj sınırı
    eff_charge: float = 0.95
    eff_discharge: float = 0.95


@dataclass
class OutcomeSet:
    served_ratio: np.ndarray        # her başlangıç günü için karşılama oranı (0–1)
    unmet_wh: np.ndarray
    autonomy_h: np.ndarray          # ilk karşılanamayan saate kadar geçen süre
    start_days: np.ndarray
    traces: dict = field(default_factory=dict)


def simulate_window(pv_w: np.ndarray, load_w: np.ndarray, battery_wh: float, cfg: BatteryConfig):
    """Tek pencere — saatlik dizilerle. Döndürür: karşılanan Wh, karşılanamayan Wh, özerklik (h), SOC izi."""
    soc = battery_wh * cfg.soc_start
    floor = battery_wh * cfg.soc_min
    served = unmet = 0.0
    autonomy = None
    soc_trace = np.empty(len(load_w))
    for t, (gen, load) in enumerate(zip(pv_w, load_w)):
        net = gen - load
        if net >= 0:
            soc = min(battery_wh, soc + net * cfg.eff_charge)
            served += load
        else:
            need = -net
            available = (soc - floor) * cfg.eff_discharge
            draw = min(need, max(available, 0.0))
            soc -= draw / cfg.eff_discharge
            served += gen + draw
            short = need - draw
            if short > 1e-9:
                unmet += short
                if autonomy is None:
                    autonomy = t
        soc_trace[t] = soc
    return served, unmet, (len(load_w) if autonomy is None else autonomy), soc_trace


def simulate_site(per_panel_w: pd.Series, site: Site, scenario: dict, duration_h: int,
                  start_hour: int = 1, cfg: BatteryConfig | None = None) -> OutcomeSet:
    """per_panel_w: zamana göre sıralı, (day, hour) indeksli panel başına güç (W).
    Kesinti, veri dönemindeki her gün `start_hour`'da başlatılır (pencere veri içinde kalmalı)."""
    cfg = cfg or BatteryConfig()
    pv = per_panel_w.to_numpy() * site.n_panels
    days = per_panel_w.index.get_level_values("day").to_numpy()
    hours = per_panel_w.index.get_level_values("hour").to_numpy()
    load_all = hourly_load(hours, site.people, scenario)
    starts = np.where(hours == start_hour)[0]
    starts = starts[starts + duration_h <= len(pv)]
    idx = starts[:, None] + np.arange(duration_h)[None, :]          # (pencere, saat)
    served, unmet, auto = simulate_batch(pv[idx], load_all[idx], site.battery_kwh * 1000, cfg)
    demand = load_all[idx].sum(axis=1)
    ratio = np.where(demand > 0, served / np.maximum(demand, 1e-9), 1.0)
    return OutcomeSet(ratio, unmet, auto, days[starts])


def simulate_batch(pv: np.ndarray, load: np.ndarray, battery_wh: float, cfg: BatteryConfig):
    """simulate_window'un tüm pencereler için aynı anda çalışan (vektörel) sürümü.
    pv, load: (pencere, saat). Döndürür: karşılanan Wh, karşılanamayan Wh, özerklik (h)."""
    n, T = pv.shape
    soc = np.full(n, battery_wh * cfg.soc_start)
    floor = battery_wh * cfg.soc_min
    served = np.zeros(n)
    unmet = np.zeros(n)
    autonomy = np.full(n, T, dtype=float)
    for t in range(T):
        net = pv[:, t] - load[:, t]
        surplus = net >= 0
        soc = np.where(surplus, np.minimum(battery_wh, soc + np.maximum(net, 0) * cfg.eff_charge), soc)
        need = np.maximum(-net, 0)
        draw = np.minimum(need, np.maximum((soc - floor) * cfg.eff_discharge, 0))
        soc = soc - draw / cfg.eff_discharge
        short = need - draw
        served += np.where(surplus, load[:, t], pv[:, t] + draw)
        unmet += short
        first = (short > 1e-9) & (autonomy == T)
        autonomy[first] = t
    return served, unmet, autonomy


def per_panel_profiles(pred: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    """Uzun formatlı tahmin tablosundan 5 panelin saatlik ortalaması (W/panel)."""
    cols = ["power"] + model_cols
    return pred.groupby(["day", "hour"])[cols].mean().sort_index()


def compare_profiles(profiles: pd.DataFrame, sites: list[Site], scenario_names: list[str],
                     durations: list[int], model_cols: list[str], start_hour: int = 1,
                     cfg: BatteryConfig | None = None) -> pd.DataFrame:
    """Tüm alan × senaryo × süre × profil kombinasyonları için başlangıç günü bazında sonuçlar."""
    rows = []
    for site in sites:
        for sc in scenario_names:
            for dur in durations:
                res = {c: simulate_site(profiles[c], site, LOAD_SCENARIOS[sc], dur, start_hour, cfg)
                       for c in ["power"] + model_cols}
                base = res["power"]
                for c, r in res.items():
                    rows.append(pd.DataFrame({
                        "site": site.name, "scenario": sc, "duration": dur,
                        "profile": "Ölçülmüş" if c == "power" else c,
                        "start_day": r.start_days, "served_pct": 100 * r.served_ratio,
                        "unmet_wh": r.unmet_wh, "autonomy_h": r.autonomy_h,
                        "dev_pp": 100 * (r.served_ratio - base.served_ratio),
                    }))
    return pd.concat(rows, ignore_index=True)


def h2_summary(sim: pd.DataFrame, best: str, baseline: str = "B0", threshold_pp: float = 5.0) -> dict:
    """H2: en iyi modelin |sapma| medyanı ≤ eşik VE B0'ınkinden küçük mü?

    Çoğu pencerede iki profil de %100 karşıladığından medyanlar 0'da eşitlenebilir; bu durumda
    'küçüklük' karşılaştırması sırasıyla ortalama ve %90'lık dilim ile yapılır (ikincil ölçüt)."""
    dev = sim[sim["profile"].isin([best, baseline])].assign(abs_dev=lambda d: d["dev_pp"].abs())

    def stats(g):
        return pd.Series({"median": g.median(), "mean": g.mean(), "p90": g.quantile(0.9)})

    overall = dev.groupby("profile")["abs_dev"].apply(stats).unstack()
    by = dev.groupby(["scenario", "duration", "profile"])["abs_dev"].apply(stats).unstack().reset_index()
    m, b = overall.loc[best], overall.loc[baseline]
    within = bool(m["median"] <= threshold_pp)
    smaller = next((bool(m[k] < b[k]) for k in ["median", "mean", "p90"] if not np.isclose(m[k], b[k])),
                   False)
    return {"overall": overall, "by": by, "within": within, "smaller": smaller,
            "supported": within and smaller}
