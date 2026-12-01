<img src="assets/icon.svg" width="64" height="64" alt="">

# Lumera

**Afet toplanma alanlarında makine öğrenmesiyle güneş enerjisi kestirimi ve kesinti dayanıklılığı (Konya örneği)**

Ölçülmüş saatlik PV verisinden öğrenen bir kestirim modelinin hatası, toplanma alanlarının 24/48/72 saatlik
şebeke kesintisinde kritik yükü karşılama oranını ne kadar değiştirir?

## Çalıştırma

```bat
baslat.bat
```

veya elle:

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pvlab.pipeline          # deneyler (~3,5 dk; --fast ile ~1 dk)
.venv\Scripts\python -m streamlit run app\Home.py
```

Arayüz: <http://localhost:8501>. Deneyler arayüzdeki **Modeller** sayfasından da çalıştırılabilir.

## Yapı

| Yol | İçerik |
|---|---|
| `pvlab/data.py` | Başlıksız okuma, uzun formata dönüşüm (35.400 satır), özellikler, kalite raporu |
| `pvlab/models.py` | B0, B1, RF, GB · aylık blok CV (±1 gün tampon, iç CV ile hiperparametre) · LOPO · Wilcoxon |
| `pvlab/simulation.py` | Yük senaryoları, saatlik batarya dengesi (vektörel), H2 özeti |
| `pvlab/pipeline.py` | Tüm deneyleri çalıştırıp `results/` altına yazar |
| `app/` | Streamlit arayüzü (6 adım) |
| `data/sites.csv` | Toplanma alanları — **örnek değerler**, gerçek alanlarla değiştirilmeli |

## Öneriden farklılıklar

- **pvlib kullanılmadı**: veri seti her panel için geliş açısı kosinüsünü zaten içeriyor.
- **"Dewpoint" sütunu bağıl nem olarak yorumlandı**: değerler 7–94 aralığında ve satırların %91'inde sıcaklıktan büyük.
- **Gradient Boosting** için scikit-learn `HistGradientBoostingRegressor` kullanıldı.
- Panel kimliği özellik değil; yönelim geliş açısı kosinüsünden öğreniliyor, böylece LOPO doğrudan uygulanabiliyor.

Veri: Çunkaş, Arslan ve Çevik (2026), *Photovoltaic (PV) Generation Dataset with Orientation Diversity*,
Zenodo, doi:10.5281/zenodo.19245713 (CC BY 4.0).
