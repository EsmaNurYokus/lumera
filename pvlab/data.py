"""Adım 1 — Veri okuma, kalite kontrolleri ve uzun formata dönüşüm."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
XLSX = DATA_DIR / "PV_Data.xlsx"

# Yıl veri setinde yazmıyor; 295 gün 1 Ocak – 22 Ekim'e denk gelsin diye artık olmayan bir yıl varsayıyoruz.
ASSUMED_YEAR = 2023
PANELS = [1, 2, 3, 4, 5]

# Readme'deki sıraya göre sütun adları. "rh" Readme'de "Dewpoint" olarak geçiyor,
# ancak değerler (7–94) ve sıcaklıktan büyük olması bağıl nem (%) olduğunu düşündürüyor.
WIDE_COLUMNS = [
    "day", "cos_day", "hour", "cos_hour", "temp", "rh", "wind", "pressure", "weather", "radiation",
    "cos_1", "p_1", "cos_2", "p_2", "cos_3", "p_3", "cos_4", "p_4", "cos_5", "p_5", "total",
]

COLUMN_LABELS = {
    "temp": "Hava sıcaklığı (°C)",
    "rh": "Bağıl nem (%) — Readme: 'Dewpoint'",
    "wind": "Rüzgâr hızı (Readme: m/s, muhtemelen km/h)",
    "pressure": "Basınç (hPa)",
    "weather": "Hava durumu kodu",
    "radiation": "Işınım (W/m²)",
}

MONTH_NAMES_TR = {1: "Ocak", 2: "Şubat", 3: "Mart", 4: "Nisan", 5: "Mayıs", 6: "Haziran",
                  7: "Temmuz", 8: "Ağustos", 9: "Eylül", 10: "Ekim", 11: "Kasım", 12: "Aralık"}


def load_wide(path: Path = XLSX) -> pd.DataFrame:
    """'DATA' sayfasını başlıksız (header=None) okur, sütun adlarını atar, zaman sütunlarını ekler."""
    df = pd.read_excel(path, sheet_name="DATA", header=None)
    if df.shape[1] != len(WIDE_COLUMNS):
        raise ValueError(f"Beklenen {len(WIDE_COLUMNS)} sütun, bulunan {df.shape[1]}")
    df.columns = WIDE_COLUMNS
    df = df.astype({"day": int, "hour": int, "weather": int})
    for p in PANELS:
        df[f"p_{p}"] = df[f"p_{p}"].astype(float)
    # Saat 1..24 → aralık başlangıcı (saat-1). Satır indeksi = (gün-1)*24 + (saat-1)
    df["date"] = pd.Timestamp(f"{ASSUMED_YEAR}-01-01") + pd.to_timedelta(df["day"] - 1, unit="D")
    df["time"] = df["date"] + pd.to_timedelta(df["hour"] - 1, unit="h")
    df["month"] = df["date"].dt.month
    df["daylight"] = df["radiation"] > 0
    return df.sort_values(["day", "hour"]).reset_index(drop=True)


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """5 paneli uzun formata çevirir: her satır = (saat, panel). 7.080 × 5 = 35.400 satır."""
    common = ["day", "hour", "date", "time", "month", "daylight", "temp", "rh", "wind",
              "pressure", "weather", "radiation"]
    parts = []
    for p in PANELS:
        part = wide[common].copy()
        part["panel"] = p
        part["cos_inc"] = wide[f"cos_{p}"].values
        part["power"] = wide[f"p_{p}"].values
        parts.append(part)
    long = pd.concat(parts, ignore_index=True)
    long["row_idx"] = (long["day"] - 1) * 24 + (long["hour"] - 1)
    return long.sort_values(["panel", "day", "hour"]).reset_index(drop=True)


def add_features(long: pd.DataFrame) -> pd.DataFrame:
    """Döngüsel zaman kodlaması ve fiziksel-esinli türetilmiş özellikler."""
    out = long.copy()
    out["day_sin"] = np.sin(2 * np.pi * (out["day"] - 1) / 365)
    out["day_cos"] = np.cos(2 * np.pi * (out["day"] - 1) / 365)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["poa"] = out["radiation"] * out["cos_inc"]          # G·cosθ  (düzlem-içi ışınım yaklaşığı)
    out["g_t"] = out["radiation"] * out["temp"]              # G·T     (sıcaklık kaybı terimi)
    return out


def quality_report(wide: pd.DataFrame) -> list[dict]:
    """Ön incelemede bulunan belgelenmemiş noktaları sayısal kanıtlarıyla döndürür."""
    panel_sum = wide[[f"p_{p}" for p in PANELS]].sum(axis=1)
    weather_counts = wide["weather"].value_counts().sort_index()
    missing_codes = sorted(set(range(1, 11)) - set(weather_counts.index))
    findings = [
        {"bulgu": "Excel sayfasında başlık satırı yok",
         "kanit": f"İlk satır doğrudan veri; {wide.shape[0]} satır × {len(WIDE_COLUMNS)} sütun",
         "onlem": "header=None ile okuma, adlar Readme sırasından atanır"},
        {"bulgu": "Eksik / yinelenen kayıt",
         "kanit": f"Eksik hücre: {int(wide[WIDE_COLUMNS].isna().sum().sum())}, "
                  f"yinelenen (gün,saat): {int(wide.duplicated(['day', 'hour']).sum())}",
         "onlem": "Ek işlem gerekmiyor"},
        {"bulgu": "Total PV Power = 5 panelin toplamı",
         "kanit": f"Tam eşit satır oranı: %{100 * (wide['total'] == panel_sum).mean():.1f}",
         "onlem": "Hedef sızıntısı — girdi listesinden çıkarıldı (diğer panel güçleri de)"},
        {"bulgu": "Rüzgâr hızı birimi şüpheli",
         "kanit": f"Readme: m/s, en yüksek değer {wide['wind'].max():.0f} (m/s için aşırı yüksek; km/h olası)",
         "onlem": "Ağaç modelleri ölçekten bağımsız; yazarlardan teyit istenecek"},
        {"bulgu": "'Dewpoint' sütunu bağıl nem gibi davranıyor (YENİ)",
         "kanit": f"Aralık {wide['rh'].min():.0f}–{wide['rh'].max():.0f}; satırların "
                  f"%{100 * (wide['rh'] > wide['temp']).mean():.0f}'inde sıcaklıktan büyük "
                  f"(çiy noktası sıcaklığı geçemez)",
         "onlem": "Değişken 'bağıl nem (%)' olarak yorumlanır; raporda belirtilir"},
        {"bulgu": "Hava durumu kodlarının anlamı belgelenmemiş",
         "kanit": "Dağılım: " + ", ".join(f"{k}:{v}" for k, v in weather_counts.items())
                  + (f"; hiç görülmeyen kod: {missing_codes}" if missing_codes else ""),
         "onlem": "Kategorik (one-hot) kodlanır; anlamlar yazarlara sorulacak"},
        {"bulgu": "Kasım–Aralık verisi yok",
         "kanit": f"Gün {wide['day'].min()}–{wide['day'].max()} → "
                  f"{wide['date'].min():%d.%m} – {wide['date'].max():%d.%m} (yıl varsayımı {ASSUMED_YEAR})",
         "onlem": "Kış kötü durumu Ocak–Şubat'a dayanır; sınırlılık olarak raporlanır"},
        {"bulgu": "Işınım 0 iken üretim > 0",
         "kanit": f"{int(((wide['radiation'] == 0) & (wide['total'] > 0)).sum())} satır",
         "onlem": "İhmal edilebilir; gündüz maskesi ışınım > 0"},
        {"bulgu": "Gündüz satırları",
         "kanit": f"{int(wide['daylight'].sum())} / {len(wide)} (%{100 * wide['daylight'].mean():.0f})",
         "onlem": "Ölçütler yalnızca gündüz; MAPE kullanılmaz"},
        {"bulgu": "Panel tepe güçleri",
         "kanit": ", ".join(f"PV-{p}: {wide[f'p_{p}'].max():.0f} W" for p in PANELS),
         "onlem": "Bir paneli dışarıda bırakma (LOPO) ile yönelim genellemesi test edilir"},
    ]
    return findings
