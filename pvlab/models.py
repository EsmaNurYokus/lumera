"""Adım 2–3 — B0, B1, Random Forest ve Gradient Boosting; aylık blok CV ve LOPO.

Tasarım kararları
- Gece (ışınım = 0) tahmini fiziksel olarak 0'dır; modeller yalnızca gündüz satırlarında eğitilir.
- Panel kimliği özellik DEĞİLDİR: yönelim bilgisi geliş açısı kosinüsünden gelir. Böylece aynı
  modeller görülmemiş panel yönelimine (LOPO) doğrudan uygulanabilir.
- Total PV Power ve diğer panellerin güçleri hiçbir zaman girdi olmaz (hedef sızıntısı).
- Test ayının komşu günleri (±1 gün tampon) eğitimden çıkarılır.
- Hiperparametreler yalnızca eğitim aylarında, iç aylık-grup CV ile seçilir.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
NUMERIC = ["temp", "rh", "wind", "pressure", "radiation", "cos_inc", "poa",
           "day_sin", "day_cos", "hour_sin", "hour_cos"]
CATEGORICAL = ["weather"]
B1_FEATURES = ["poa", "radiation", "g_t"]   # P ≈ a·G·cosθ + b·G + c·G·T
FORBIDDEN = {"total", "p_1", "p_2", "p_3", "p_4", "p_5", "power", "panel"}

MODEL_NAMES = ["B0", "B1", "RF", "GB"]
MODEL_LABELS = {"B0": "B0 · İklimsel ortalama", "B1": "B1 · Doğrusal fiziksel",
                "RF": "Random Forest", "GB": "Gradient Boosting"}

GRIDS = {
    "GB": [{"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": 400}
           for lr, leaves in itertools.product([0.05, 0.1], [15, 31])],
    "RF": [{"min_samples_leaf": leaf, "max_features": mf, "n_estimators": 200}
           for leaf, mf in itertools.product([2, 8], [0.5, 1.0])],
}

assert not (set(NUMERIC) | set(CATEGORICAL)) & FORBIDDEN, "Sızıntı: yasaklı sütun özellik listesinde"


def _preprocessor(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def make_estimator(name: str, params: dict | None = None):
    params = params or {}
    if name == "B1":
        return Pipeline([("cols", ColumnTransformer([("b1", "passthrough", B1_FEATURES)])),
                         ("lr", LinearRegression(fit_intercept=False))])
    if name == "RF":
        return Pipeline([("prep", _preprocessor(False)),
                         ("m", RandomForestRegressor(random_state=SEED, n_jobs=-1, **params))])
    if name == "GB":
        return Pipeline([("prep", _preprocessor(False)),
                         ("m", HistGradientBoostingRegressor(random_state=SEED, **params))])
    raise ValueError(name)


class ClimatologyB0:
    """Eğitim satırlarındaki aynı saat × panel ortalaması (hava bilgisi kullanmaz).
    LOPO'da test paneli eğitimde olmadığından saat ortalamasına (tüm paneller) düşer."""

    def fit(self, X: pd.DataFrame, y: pd.Series):
        d = X[["hour", "panel"]].assign(y=y.values)
        self.hp_ = d.groupby(["hour", "panel"])["y"].mean()
        self.h_ = d.groupby("hour")["y"].mean()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        key = pd.MultiIndex.from_frame(X[["hour", "panel"]])
        out = self.hp_.reindex(key).to_numpy()
        fallback = self.h_.reindex(X["hour"]).to_numpy()
        out = np.where(np.isnan(out), fallback, out)
        return np.nan_to_num(out)


def _clip(pred: np.ndarray) -> np.ndarray:
    return np.clip(pred, 0, None)


def train_mask(df: pd.DataFrame, test_month: int, buffer_days: int = 1) -> np.ndarray:
    """Test ayı dışındaki satırlar; test ayına ±buffer_days gün komşu olanlar çıkarılır."""
    test_days = df.loc[df["month"] == test_month, "day"]
    lo, hi = test_days.min() - buffer_days, test_days.max() + buffer_days
    return ((df["month"] != test_month) & ~df["day"].between(lo, hi)).to_numpy()


def select_params(name: str, train: pd.DataFrame, inner_folds: int = 3) -> dict:
    """Yalnızca eğitim aylarında iç aylık-grup CV ile hiperparametre seçimi (gündüz MAE)."""
    months = np.array(sorted(train["month"].unique()))
    groups = np.array_split(months, min(inner_folds, len(months)))
    day = train[train["daylight"]]
    best, best_mae = None, np.inf
    for params in GRIDS[name]:
        maes = []
        for g in groups:
            va = day["month"].isin(g).to_numpy()
            est = make_estimator(name, params).fit(day[~va], day.loc[~va, "power"])
            maes.append(np.mean(np.abs(_clip(est.predict(day[va])) - day.loc[va, "power"])))
        if np.mean(maes) < best_mae:
            best, best_mae = params, float(np.mean(maes))
    return best


def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame, params: dict | None) -> np.ndarray:
    """Gündüz satırlarında eğit, test için tahmin et; gece tahmini 0."""
    pred = np.zeros(len(test))
    day_tr = train[train["daylight"]]
    day_te = test["daylight"].to_numpy()
    if day_te.sum() == 0:
        return pred
    if name == "B0":
        est = ClimatologyB0().fit(day_tr, day_tr["power"])
    else:
        est = make_estimator(name, params).fit(day_tr, day_tr["power"])
    pred[day_te] = _clip(est.predict(test[day_te]))
    return pred


@dataclass
class CVResult:
    predictions: pd.DataFrame   # satır bazında: ölçülen + her modelin OOF tahmini
    params: pd.DataFrame        # ay × model seçilen hiperparametreler


def monthly_block_cv(df: pd.DataFrame, models=MODEL_NAMES, tune: bool = True,
                     progress=None) -> CVResult:
    out = df[["day", "hour", "month", "panel", "daylight", "weather", "radiation", "power"]].copy()
    for m in models:
        out[m] = np.nan
    chosen = []
    months = sorted(df["month"].unique())
    for i, month in enumerate(months):
        tr = df[train_mask(df, month)]
        te_mask = (df["month"] == month).to_numpy()
        te = df[te_mask]
        for m in models:
            params = None
            if m in GRIDS:
                params = select_params(m, tr) if tune else GRIDS[m][0]
                chosen.append({"month": month, "model": m, **params})
            out.loc[te_mask, m] = fit_predict(m, tr, te, params)
            if progress:
                progress(i, len(months), month, m)
    return CVResult(out, pd.DataFrame(chosen))


def leave_one_panel_out(df: pd.DataFrame, models=MODEL_NAMES, params: dict | None = None,
                        progress=None) -> pd.DataFrame:
    """Her seferinde bir paneli tamamen dışarıda bırak; aylık blok CV ile birleştirilir
    (test = dışarıdaki panelin test ayı, eğitim = diğer paneller × diğer aylar)."""
    params = params or {}
    out = df[["day", "hour", "month", "panel", "daylight", "power"]].copy()
    for m in models:
        out[m] = np.nan
    months = sorted(df["month"].unique())
    panels = sorted(df["panel"].unique())
    step = 0
    for p in panels:
        for month in months:
            tr = df[train_mask(df, month) & (df["panel"] != p).to_numpy()]
            te_mask = ((df["month"] == month) & (df["panel"] == p)).to_numpy()
            for m in models:
                out.loc[te_mask, m] = fit_predict(m, tr, df[te_mask], params.get(m))
            step += 1
            if progress:
                progress(step, len(panels) * len(months), p, month)
    return out


# ---------------------------------------------------------------- ölçütler

def metrics(y: np.ndarray, p: np.ndarray, capacity: float | None = None) -> dict:
    err = p - y
    mae = float(np.mean(np.abs(err)))
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((y - y.mean()) ** 2))
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "nMAE": 100 * mae / (capacity if capacity else np.mean(y)),
        "R2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "Bias": float(np.mean(err)),
    }


def metric_table(pred: pd.DataFrame, models=MODEL_NAMES, by: str | None = None) -> pd.DataFrame:
    """Gündüz satırlarında ölçütler. nMAE = MAE / ortalama gündüz üretimi (%)."""
    day = pred[pred["daylight"]]
    rows = []
    groups = [(None, day)] if by is None else day.groupby(by)
    for key, g in groups:
        for m in models:
            r = metrics(g["power"].to_numpy(), g[m].to_numpy())
            r["model"] = m
            if by is not None:
                r[by] = key
            rows.append(r)
    return pd.DataFrame(rows)


def wilcoxon_h1(pred: pd.DataFrame, a: str = "GB", b: str = "B1") -> dict:
    from scipy.stats import wilcoxon
    monthly = metric_table(pred, [a, b], by="month").pivot(index="month", columns="model", values="MAE")
    diff = monthly[a] - monthly[b]
    stat = wilcoxon(monthly[a], monthly[b], alternative="less")
    wins = int((diff < 0).sum())
    return {"monthly": monthly, "diff": diff, "wins": wins, "n": len(diff),
            "statistic": float(stat.statistic), "p_value": float(stat.pvalue),
            "supported": bool(wins >= 7 and stat.pvalue < 0.05)}
