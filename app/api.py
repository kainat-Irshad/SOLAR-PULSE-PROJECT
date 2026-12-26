"""SolarPulse API.

Forecast sources, best first (each one is a fallback for the one before it):
  1. Open-Meteo weather forecast   days 1-7
  2. trained date-only model       day 8 onward, or when Open-Meteo is down
  3. seasonal average from the DB  when no trained model is available
The user controls dust / shadow / wiring losses and system size with query parameters.
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import Counter, make_asgi_app

from app import config, db, model, sources, system
from app.config import CITIES, DEFAULT_LOSSES_PCT, MAX_LOSS_PCT
from app.logging_setup import get_logger
from app.power import DEFAULT_PARAMS, load_params, pv_power_kw
from app.safety import finite_float, read_json
from app.validation import validate

log = get_logger("api")
app = FastAPI(
    title="SolarPulse API",
    description="Solar power estimates for Pakistani cities. Try /docs to set dust, shadow and wiring losses.")
app.mount("/metrics", make_asgi_app())

FORECAST_POINTS = Counter("solar_forecast_points", "Forecast hours served, by source", ["source"])
FORECAST_FALLBACKS = Counter("solar_forecast_fallbacks", "Times a forecast source failed", ["source"])
CITY_LOOKUP = {name.lower(): name for name in CITIES}


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    # Any bug or surprise becomes a clean JSON answer, never a crash or a stack trace for the caller.
    log.error("unhandled_error", extra={"ctx": {"path": request.url.path, "error": repr(exc)}})
    return JSONResponse(status_code=500, content={"detail": "internal error, please try again"})


def check_city(city: str) -> str:
    name = CITY_LOOKUP.get(str(city).strip().lower())
    if not name:
        raise HTTPException(404, f"unknown city, choose one of: {', '.join(CITIES)}")
    return name


def loss_params(
    capacity_kw: float = Query(config.CAPACITY_KW, gt=0, le=100000, description="size of the solar system in kW"),
    dust_pct: float = Query(DEFAULT_LOSSES_PCT["dust"], ge=0, le=MAX_LOSS_PCT, description="power lost to dust, %"),
    shadow_pct: float = Query(DEFAULT_LOSSES_PCT["shadow"], ge=0, le=MAX_LOSS_PCT, description="power lost to shadow, %"),
    wiring_pct: float = Query(DEFAULT_LOSSES_PCT["wiring"], ge=0, le=MAX_LOSS_PCT, description="power lost in wiring, %"),
) -> dict:
    return {"capacity_kw": capacity_kw, "dust_pct": dust_pct, "shadow_pct": shadow_pct, "wiring_pct": wiring_pct}


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/system")
def system_status():
    return system.status()


@app.get("/cities")
def cities():
    return list(CITIES)


@app.get("/health")
def health():
    try:
        with db.cursor() as cur:
            cur.execute("SELECT 1")
    except Exception:
        raise HTTPException(503, "database unavailable")
    return {"status": "ok"}


@app.get("/stats")
def stats():
    try:
        with db.cursor() as cur:
            cur.execute("SELECT city, count(*), min(ts), max(ts) FROM readings GROUP BY city ORDER BY city")
            rows = cur.fetchall()
            cur.execute("SELECT count(*) FROM quarantine")
            quarantined = cur.fetchone()[0]
    except Exception:
        raise HTTPException(503, "database unavailable")
    return {"cities": [{"city": c, "rows": n, "first": f, "last": last} for c, n, f, last in rows],
            "quarantined_rows": quarantined}


@app.get("/formula")
def formula():
    """The formula that is active right now, and whether Kaggle real data has corrected it."""
    params = load_params()
    calibration = read_json(config.CALIBRATION_FILE) if params != DEFAULT_PARAMS else None
    return {
        "power_kw": "capacity x ghi/1000 x (1 + gamma x (cell_temp - 25)) x base_efficiency "
                    "x (1 - dust) x (1 - shadow) x (1 - wiring)",
        "cell_temp": "air_temp + ghi/800 x heat_k",
        "gamma": params.gamma, "heat_k": params.heat_k, "base_efficiency": params.base_eff,
        "default_capacity_kw": config.CAPACITY_KW, "default_losses_pct": DEFAULT_LOSSES_PCT,
        "corrected_from_kaggle": calibration is not None,
        "kaggle_result": {k: calibration.get(k) for k in ("nrmse_before_pct", "nrmse_after_pct", "created_at")}
        if calibration else None,
    }


@app.get("/model")
def model_info():
    """How good the trained sunlight model was on the held-out test year."""
    return read_json(config.MODEL_METRICS) or {"trained": False, "detail": "run the trainer first"}


@app.get("/history/{city}")
def history(city: str, limit: int = Query(48, ge=1, le=2000), losses: dict = Depends(loss_params)):
    city = check_city(city)
    try:
        with db.cursor() as cur:
            cur.execute("SELECT ts, ghi, temp_c, source FROM readings WHERE city=%s ORDER BY ts DESC LIMIT %s",
                        (city, limit))
            rows = cur.fetchall()
    except Exception:
        raise HTTPException(503, "database unavailable")
    # finite_float: a NaN that somehow reached the database is shown as null instead of breaking the JSON
    return [{"ts": ts, "ghi": finite_float(ghi), "temp_c": finite_float(temp), "source": source,
             "power_kw": round(pv_power_kw(ghi, temp, **losses), 3)} for ts, ghi, temp, source in rows]


def seasonal_average(city, hours):
    """{hour of day: (average ghi, average temp)} for the same calendar days in the stored years."""
    days = sorted({h.strftime("%m-%d") for h in hours})
    with db.cursor() as cur:
        cur.execute(
            "SELECT EXTRACT(HOUR FROM ts AT TIME ZONE 'UTC')::int, AVG(ghi), AVG(temp_c) FROM readings "
            "WHERE city=%s AND to_char(ts AT TIME ZONE 'UTC', 'MM-DD') = ANY(%s) GROUP BY 1", (city, days))
        return {int(hour): (float(ghi), float(temp)) for hour, ghi, temp in cur.fetchall()}


@app.get("/forecast/{city}")
def forecast(city: str, days: int = Query(7, ge=1, le=30), losses: dict = Depends(loss_params)):
    city = check_city(city)
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    hours = pd.date_range(start, periods=days * 24, freq="h")
    wanted = set(hours)
    points = {}

    def add(hour, ghi, temp, source, low=None, high=None):
        point = {"time": hour.isoformat(), "power_kw": round(pv_power_kw(ghi, temp, **losses), 3),
                 "ghi": round(float(ghi), 1), "temp_c": round(float(temp), 1), "source": source}
        if low is not None:
            point["power_low_kw"] = round(pv_power_kw(low, temp, **losses), 3)
            point["power_high_kw"] = round(pv_power_kw(high, temp, **losses), 3)
        points[hour] = point

    # 1. Open-Meteo weather forecast (real forecast, first 7 days)
    try:
        rows = sources.BREAKERS["om_forecast"].call(sources.om_forecast, city,
                                                    min(days, config.FORECAST_API_DAYS))
        good, _bad = validate(city, rows)              # impossible values are dropped here
        for r in good.itertuples():
            if r.ts in wanted:
                add(r.ts, r.ghi, r.temp_c, "open_meteo")
    except Exception as exc:
        FORECAST_FALLBACKS.labels("open_meteo").inc()
        log.warning("forecast_source_failed", extra={"ctx": {"source": "open_meteo", "error": repr(exc)}})

    # 2. trained date-only model for every hour still missing
    missing = [h for h in hours if h not in points]
    if missing:
        try:
            prediction = model.predict(city, pd.DatetimeIndex(missing))
            for hour, r in prediction.iterrows():
                add(hour, r["ghi"], r["temp_c"], "ml_model", r["ghi_low"], r["ghi_high"])
        except Exception as exc:
            FORECAST_FALLBACKS.labels("ml_model").inc()
            log.warning("forecast_source_failed", extra={"ctx": {"source": "ml_model", "error": repr(exc)}})

    # 3. seasonal average from the database for anything still missing
    missing = [h for h in hours if h not in points]
    if missing:
        try:
            average = seasonal_average(city, missing)
            for hour in missing:
                if hour.hour in average:
                    add(hour, average[hour.hour][0], average[hour.hour][1], "seasonal_average")
        except Exception as exc:
            FORECAST_FALLBACKS.labels("seasonal_average").inc()
            log.warning("forecast_source_failed", extra={"ctx": {"source": "seasonal_average", "error": repr(exc)}})

    if not points:
        raise HTTPException(503, "no forecast source is available right now, please try again later")
    ordered = [points[h] for h in hours if h in points]
    used = {}
    for p in ordered:
        used[p["source"]] = used.get(p["source"], 0) + 1
    for source, count in used.items():
        FORECAST_POINTS.labels(source).inc(count)
    return {"city": city, "days": days, "complete": len(ordered) == len(hours),
            "losses": losses, "hours_by_source": used, "forecast": ordered}
