"""Date-only sunlight model: date + hour + city in -> sunlight (and a likely range) out.

Trained on the stored NASA history. Evaluation: learn from the early years, test on the LAST year
(never a random split). The final model is then refitted on all years and saved.

Honest limit: with only a date as input the model knows the typical sunlight for that time of year, not
tomorrow's clouds. It is compared with a plain seasonal average so you can see what it really adds.
"""
import os
import uuid
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from pvlib.location import Location
from sklearn.ensemble import HistGradientBoostingRegressor

from app import config
from app.config import CITIES, GHI_MAX, TEMP_MAX, TEMP_MIN
from app.logging_setup import get_logger
from app.power import pv_power_kw

log = get_logger("model")

FEATURES = ["doy_sin", "doy_cos", "hour_sin", "hour_cos", "clearsky", "lat", "lon"]
SUN_UP = 1.0        # W/m2 of clear-sky sunlight; below this the sun is down and sunlight is 0
DAYTIME = 10.0      # W/m2: rows below this are not scored (night / twilight)
_cache = {"key": None, "bundle": None}


def _utc(times):
    idx = pd.DatetimeIndex(times)
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")


def build_features(city, times):
    """Only things known for ANY future date: calendar position, clear-sky sunlight, place."""
    idx = _utc(times)
    lat, lon = CITIES[city]
    clearsky = Location(lat, lon, tz="UTC").get_clearsky(idx, model="haurwitz")["ghi"].to_numpy()
    day = 2 * np.pi * idx.dayofyear.to_numpy() / 365.25
    hour = 2 * np.pi * (idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0) / 24.0
    return pd.DataFrame({
        "doy_sin": np.sin(day), "doy_cos": np.cos(day),
        "hour_sin": np.sin(hour), "hour_cos": np.cos(hour),
        "clearsky": np.nan_to_num(clearsky), "lat": lat, "lon": lon,
    }, index=idx)


def make_table(df):
    """History rows (city, ts, ghi, temp_c) -> feature table with the true values attached."""
    parts = []
    for city, rows in df.groupby("city"):
        if city not in CITIES:
            continue
        rows = rows.sort_values("ts")
        table = build_features(city, rows["ts"])
        table["ghi_true"] = rows["ghi"].to_numpy(dtype=float)
        table["temp_true"] = rows["temp_c"].to_numpy(dtype=float)
        table["city"] = city
        table["year"] = table.index.year
        parts.append(table)
    if not parts:
        raise ValueError("no usable rows for the known cities")
    return pd.concat(parts)


def _regressor(loss="squared_error", quantile=None, max_iter=150):
    # Small trees + strong regularisation: weather noise is large, so a simple model generalises best.
    extra = {"quantile": quantile} if loss == "quantile" else {}
    return HistGradientBoostingRegressor(
        loss=loss, max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=300, l2_regularization=5.0, random_state=0, **extra)


def _fit_all(table, max_iter):
    sun = table["clearsky"].to_numpy() > SUN_UP
    day, y = table.loc[sun, FEATURES], table.loc[sun, "ghi_true"].to_numpy()
    return {
        "ghi": _regressor(max_iter=max_iter).fit(day, y),
        "ghi_low": _regressor("quantile", 0.1, max_iter).fit(day, y),     # 10th percentile
        "ghi_high": _regressor("quantile", 0.9, max_iter).fit(day, y),    # 90th percentile
        "temp": _regressor(max_iter=max_iter).fit(table[FEATURES], table["temp_true"].to_numpy()),
    }


def _predict_with(models, X):
    X = X[FEATURES]
    sun = X["clearsky"].to_numpy() > SUN_UP
    out = {key: np.zeros(len(X)) for key in ("ghi", "ghi_low", "ghi_high")}
    if sun.any():
        for key in out:
            out[key][sun] = models[key].predict(X[sun])
    ghi = np.clip(np.nan_to_num(out["ghi"]), 0.0, GHI_MAX)
    low = np.clip(np.minimum(np.nan_to_num(out["ghi_low"]), ghi), 0.0, GHI_MAX)
    high = np.clip(np.maximum(np.nan_to_num(out["ghi_high"]), ghi), 0.0, GHI_MAX)
    temp = np.clip(np.nan_to_num(models["temp"].predict(X), nan=25.0), TEMP_MIN, TEMP_MAX)
    return pd.DataFrame({"ghi": ghi, "ghi_low": low, "ghi_high": high, "temp_c": temp}, index=X.index)


def seasonal_baseline(train, test, window=7):
    """The plain answer to beat: average of the same hour, +-7 calendar days, in the training years."""
    pred = np.full(len(test), np.nan)
    for city in test["city"].unique():
        tr = train[train["city"] == city]
        if tr.empty:
            continue
        table = (tr.groupby([tr.index.dayofyear, tr.index.hour])["ghi_true"].mean().unstack()
                 .reindex(index=range(1, 367), columns=range(24)))
        wrapped = pd.concat([table.iloc[-window:], table, table.iloc[:window]])   # Dec wraps to Jan
        smooth = wrapped.rolling(2 * window + 1, center=True, min_periods=1).mean().iloc[window:-window]
        mask = (test["city"] == city).to_numpy()
        pred[mask] = smooth.to_numpy()[test.index.dayofyear.to_numpy()[mask] - 1,
                                       test.index.hour.to_numpy()[mask]]
    return np.nan_to_num(pred)


def _err(true, pred):
    diff = np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)
    return {"mae": float(np.mean(np.abs(diff))), "rmse": float(np.sqrt(np.mean(diff ** 2)))}


def evaluate(table, test_year, max_iter=150):
    train, test = table[table["year"] < test_year], table[table["year"] == test_year]
    models = _fit_all(train, max_iter)
    pred = _predict_with(models, test)
    base = seasonal_baseline(train, test)
    day = test["clearsky"].to_numpy() > DAYTIME
    true_ghi = test["ghi_true"].to_numpy()[day]
    m_ghi, b_ghi = _err(true_ghi, pred["ghi"].to_numpy()[day]), _err(true_ghi, base[day])
    true_p = pv_power_kw(true_ghi, test["temp_true"].to_numpy()[day])
    m_pow = _err(true_p, pv_power_kw(pred["ghi"].to_numpy()[day], test["temp_true"].to_numpy()[day]))
    b_pow = _err(true_p, pv_power_kw(base[day], test["temp_true"].to_numpy()[day]))
    inside = (true_ghi >= pred["ghi_low"].to_numpy()[day]) & (true_ghi <= pred["ghi_high"].to_numpy()[day])
    ratio = m_ghi["mae"] / b_ghi["mae"] if b_ghi["mae"] > 0 else float("nan")
    if ratio < 0.97:
        verdict = "model is better than the seasonal average"
    elif ratio <= 1.05:
        verdict = ("model is about the same as the seasonal average "
                   "(expected: a date alone cannot know tomorrow's clouds)")
    else:
        verdict = "model is worse than the seasonal average, use the average"
    return {
        "test_year": int(test_year),
        "train_years": sorted(int(y) for y in train["year"].unique()),
        "test_rows_daytime": int(day.sum()),
        "ghi_w_m2": {"model": m_ghi, "seasonal_average": b_ghi,
                     "mean_daytime_ghi": float(true_ghi.mean())},
        "power_kw_for_5kw": {"model": m_pow, "seasonal_average": b_pow},
        "temp_c_mae": float(np.mean(np.abs(pred["temp_c"].to_numpy() - test["temp_true"].to_numpy()))),
        "range_p10_p90_coverage": float(inside.mean()),   # should be about 0.80
        "verdict": verdict,
    }


def train(df, max_iter=150, test_year=None):
    """Returns (bundle, report). `df` needs columns city, ts, ghi, temp_c."""
    table = make_table(df)
    years = sorted(int(y) for y in table["year"].unique())
    report = {"rows": int(len(table)), "cities": sorted(table["city"].unique().tolist()),
              "years": years, "test": None}
    if len(years) >= 2:
        year = int(test_year) if test_year in years else years[-1]
        report["test"] = evaluate(table, year, max_iter)
    else:
        log.warning("one_year_only", extra={"ctx": {"msg": "no test year available"}})
    models = _fit_all(table, max_iter)           # final model learns from every year
    import sklearn
    bundle = {"version": 1, "models": models, "features": FEATURES, "cities": report["cities"],
              "years": years, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "sklearn": sklearn.__version__}
    return bundle, report


def save(bundle, path=None):
    path = path or config.MODEL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        joblib.dump(bundle, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_model(path=None):
    """The saved model, or None if it is missing, damaged or from an incompatible version.
    The API then falls back to the seasonal average instead of failing."""
    path = path or config.MODEL_FILE
    try:
        key = (str(path), os.stat(path).st_mtime_ns)
    except OSError:
        return None
    if key == _cache["key"]:
        return _cache["bundle"]
    bundle = None
    try:
        data = joblib.load(path)
        if (isinstance(data, dict) and data.get("features") == FEATURES
                and all(k in data.get("models", {}) for k in ("ghi", "ghi_low", "ghi_high", "temp"))):
            bundle = data
        else:
            log.warning("model_file_invalid", extra={"ctx": {"path": str(path)}})
    except Exception as exc:   # damaged file, version mismatch, ...
        log.warning("model_load_failed", extra={"ctx": {"path": str(path), "error": repr(exc)}})
    _cache.update(key=key, bundle=bundle)
    return bundle


def predict(city, times, bundle=None):
    """Sunlight (W/m2, with a 10-90 % range) and temperature for any date. Raises if no model."""
    bundle = bundle or load_model()
    if bundle is None:
        raise RuntimeError("no trained sunlight model available")
    if city not in CITIES:
        raise ValueError(f"unknown city {city!r}")
    idx = _utc(times)
    if len(idx) == 0:
        return pd.DataFrame(columns=["ghi", "ghi_low", "ghi_high", "temp_c"], dtype=float)
    return _predict_with(bundle["models"], build_features(city, idx))
