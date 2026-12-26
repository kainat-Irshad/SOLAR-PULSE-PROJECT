"""Data sources with retries, circuit breakers and failover.

History:  NASA POWER -> Open-Meteo Archive -> cached CSV
Forecast: Open-Meteo (days 1-7) -> trained date model -> seasonal average (see api.py)
"""
import time
from collections import Counter

import pandas as pd
import requests
from tenacity import Retrying, stop_after_attempt, wait_exponential

from app.config import CITIES, DATA_DIR
from app.logging_setup import get_logger
from app.storage import atomic_write

log = get_logger("sources")
failures = Counter()


class CircuitOpen(Exception):
    pass


class CircuitBreaker:
    def __init__(self, name, threshold=2, reset_after=60):
        self.name, self.threshold, self.reset_after = name, threshold, reset_after
        self.errors, self.opened_at = 0, None

    def call(self, func, *args):
        if self.opened_at and time.monotonic() - self.opened_at < self.reset_after:
            raise CircuitOpen(self.name)
        try:
            result = func(*args)
        except Exception:
            self.errors += 1
            failures[self.name] += 1
            if self.opened_at or self.errors >= self.threshold:
                self.opened_at = time.monotonic()
                log.warning("circuit_open", extra={"ctx": {"source": self.name}})
            raise
        self.errors, self.opened_at = 0, None
        return result


BREAKERS = {n: CircuitBreaker(n) for n in ("nasa_power", "om_archive", "om_forecast")}


def get_json(url, params, timeout=60, attempts=4):
    # Default: 1 try + 3 retries, waiting 1s, 2s, 4s. The API uses shorter limits so a slow
    # provider never makes a person wait for minutes.
    for attempt in Retrying(stop=stop_after_attempt(attempts),
                            wait=wait_exponential(multiplier=1, min=1, max=4),
                            reraise=True):
        with attempt:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response.json()


def nasa_power(city, year):
    lat, lon = CITIES[city]
    data = get_json("https://power.larc.nasa.gov/api/temporal/hourly/point", {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M,WS10M", "community": "RE",
        "latitude": lat, "longitude": lon, "format": "JSON",
        "start": f"{year}0101", "end": f"{year}1231", "time-standard": "UTC",
    })["properties"]["parameter"]
    return [{
        "ts": f"{k[:4]}-{k[4:6]}-{k[6:8]}T{k[8:]}:00:00+00:00",
        "ghi": ghi, "temp_c": data["T2M"].get(k), "wind_ms": data["WS10M"].get(k),
    } for k, ghi in data["ALLSKY_SFC_SW_DWN"].items()]


def _open_meteo(url, city, extra, timeout=60, attempts=4):
    lat, lon = CITIES[city]
    hourly = get_json(url, {
        "latitude": lat, "longitude": lon, "timezone": "UTC", "wind_speed_unit": "ms",
        "hourly": "shortwave_radiation,temperature_2m,wind_speed_10m", **extra,
    }, timeout=timeout, attempts=attempts)["hourly"]
    return [{"ts": f"{t}:00+00:00", "ghi": g, "temp_c": c, "wind_ms": w}
            for t, g, c, w in zip(hourly["time"], hourly["shortwave_radiation"],
                                  hourly["temperature_2m"], hourly["wind_speed_10m"])]


def om_archive(city, year):
    return _open_meteo("https://archive-api.open-meteo.com/v1/archive", city,
                       {"start_date": f"{year}-01-01", "end_date": f"{year}-12-31"})


def om_forecast(city, days):
    # Short timeout + 1 retry: this runs while a person waits for the API answer.
    return _open_meteo("https://api.open-meteo.com/v1/forecast", city,
                       {"forecast_days": days}, timeout=15, attempts=2)


def fetch_history(city, year, use_cache=False):
    """Returns (rows, source_name)."""
    cache = DATA_DIR / "raw" / f"{city}_{year}.csv"
    if use_cache and cache.exists():
        return read_cache(cache), "csv_cache"
    for name, func in (("nasa_power", nasa_power), ("om_archive", om_archive)):
        try:
            rows = BREAKERS[name].call(func, city, year)
            atomic_write(pd.DataFrame(rows), cache)
            return rows, name
        except Exception as exc:
            log.warning("source_failed", extra={"ctx": {
                "source": name, "city": city, "year": year, "error": repr(exc)}})
    if cache.exists():
        return read_cache(cache), "csv_cache"
    raise RuntimeError(f"all sources failed for {city} {year}")


def read_cache(path):
    df = pd.read_csv(path)
    return df.astype(object).where(df.notna(), None).to_dict("records")
