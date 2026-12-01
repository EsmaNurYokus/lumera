"""Tüm deneyleri sırayla çalıştırır ve sonuçları results/ altına yazar.

Kullanım:  python -m pvlab.pipeline            (tam; hiperparametre aramalı)
           python -m pvlab.pipeline --fast     (arama yok; hızlı deneme)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import data as D
from . import models as M


def permutation_importances(df: pd.DataFrame, params: pd.DataFrame, repeats: int = 5) -> pd.DataFrame:
    """Her aylık katmanda test ayı üzerinde GB permutation importance; aylar boyunca ortalama."""
    feats = M.NUMERIC + M.CATEGORICAL
    rows = []
    for month in sorted(df["month"].unique()):
        tr = df[M.train_mask(df, month) & df["daylight"].to_numpy()]
        te = df[(df["month"] == month) & df["daylight"]]
        row = params[(params["model"] == "GB") & (params["month"] == month)].iloc[0]
        est = M.make_estimator("GB", {k: _num(row[k]) for k in M.GRIDS["GB"][0]})
        est.fit(tr, tr["power"])
        r = _perm(est, te, feats, repeats)
        r["month"] = month
        rows.append(r)
    return pd.concat(rows).groupby("feature")["importance"].agg(["mean", "std"]).sort_values(
        "mean", ascending=False).reset_index()


def _perm(est, te: pd.DataFrame, feats: list[str], repeats: int) -> pd.DataFrame:
    rng = np.random.default_rng(M.SEED)
    y = te["power"].to_numpy()
    base = np.mean(np.abs(np.clip(est.predict(te), 0, None) - y))
    out = []
    for f in feats:
        inc = []
        for _ in range(repeats):
            shuffled = te.copy()
            shuffled[f] = rng.permutation(shuffled[f].to_numpy())
            if f in ("radiation", "cos_inc"):   # fiziksel türetilmiş özelliği tutarlı tut
                shuffled["poa"] = shuffled["radiation"] * shuffled["cos_inc"]
            inc.append(np.mean(np.abs(np.clip(est.predict(shuffled), 0, None) - y)) - base)
        out.append({"feature": f, "importance": float(np.mean(inc))})
    return pd.DataFrame(out)


def run(fast: bool = False, log=print) -> dict:
    t0 = time.time()
    D.RESULTS_DIR.mkdir(exist_ok=True)
    wide = D.load_wide()
    long = D.add_features(D.to_long(wide))
    log(f"[1/5] Veri: {len(wide)} saat → {len(long)} uzun satır")
    pd.DataFrame(D.quality_report(wide)).to_csv(D.RESULTS_DIR / "quality.csv", index=False)

    log("[2/5] Aylık blok CV (B0, B1, RF, GB)…")
    cv = M.monthly_block_cv(long, tune=not fast,
                            progress=lambda i, n, mo, m: log(f"   ay {mo:>2} · {m}"))
    cv.predictions.to_parquet(D.RESULTS_DIR / "cv_predictions.parquet")
    cv.params.to_csv(D.RESULTS_DIR / "cv_params.csv", index=False)

    overall = M.metric_table(cv.predictions)
    best = overall.set_index("model").loc[["RF", "GB"], "MAE"].idxmin()
    h1 = M.wilcoxon_h1(cv.predictions)
    log(f"   GB–B1 Wilcoxon p={h1['p_value']:.4g}, GB daha iyi olan ay: {h1['wins']}/{h1['n']}")

    log("[3/5] Bir paneli dışarıda bırakma (LOPO)…")
    # LOPO'da her katmanda arama yapmamak için CV'de en sık seçilen parametreler kullanılır
    lopo_params = {m: most_common_params(cv.params, m) for m in ["RF", "GB"]}
    lopo = M.leave_one_panel_out(long, params=lopo_params,
                                 progress=lambda s, n, p, mo: s % 10 == 0 and log(f"   {s}/{n}"))
    lopo.to_parquet(D.RESULTS_DIR / "lopo_predictions.parquet")

    log("[4/5] Permutation importance (GB)…")
    imp = permutation_importances(long, cv.params, repeats=3 if fast else 5)
    imp.to_csv(D.RESULTS_DIR / "importance.csv", index=False)

    summary = {
        "fast": fast, "best_model": best, "seconds": round(time.time() - t0, 1),
        "overall": overall.to_dict(orient="records"),
        "h1": {k: h1[k] for k in ["wins", "n", "statistic", "p_value", "supported"]},
        "lopo_params": lopo_params,
    }
    (D.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    log(f"[5/5] Bitti — {summary['seconds']} sn. En iyi ağaç modeli: {best}")
    return summary


def most_common_params(params: pd.DataFrame, model: str) -> dict:
    """CV katmanlarında en sık seçilen hiperparametre kombinasyonu."""
    keys = list(M.GRIDS[model][0])
    sub = params.loc[params["model"] == model, keys]
    top = sub.value_counts().index[0]
    return {k: _num(v) for k, v in zip(keys, top)}


def _num(v):
    """CSV/DataFrame'den gelen sayıyı sklearn'ün beklediği int/float'a çevirir."""
    v = float(v)
    return int(v) if v.is_integer() else v


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    run(fast=ap.parse_args().fast)
