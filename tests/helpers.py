"""Shared test data. Everything here is made up by the tests; no real data is faked as real."""
from functools import lru_cache

import numpy as np
import pandas as pd
from pvlib.location import Location

from app import model
from app.config import CITIES
from app.power import power_shape


def synthetic_history(cities=("Lahore",), years=(2021, 2022, 2023), seed=0):
    """Hourly sunlight = clear-sky x a random cloud factor per day, plus a seasonal temperature."""
    rng = np.random.default_rng(seed)
    frames = []
    for city in cities:
        idx = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h", tz="UTC")
        lat, lon = CITIES[city]
        clear = Location(lat, lon, tz="UTC").get_clearsky(idx, model="haurwitz")["ghi"].to_numpy()
        days = idx.normalize()
        cloud = pd.Series(rng.uniform(0.35, 1.0, days.nunique()), index=days.unique()).reindex(days).to_numpy()
        temp = 22 + 10 * np.sin(2 * np.pi * (idx.dayofyear - 110) / 365.25) + 4 * np.sin(2 * np.pi * (idx.hour - 9) / 24)
        frames.append(pd.DataFrame({"city": city, "ts": idx, "ghi": clear * cloud, "temp_c": temp}))
    return pd.concat(frames, ignore_index=True)


@lru_cache(maxsize=1)
def tiny_model():
    """A small trained model, built once and shared by the tests. Returns (bundle, report)."""
    return model.train(synthetic_history(), max_iter=40)


def write_kaggle_files(directory, gamma=-0.0055, heat_k=36.0, days=20, seed=1, noise=0.005,
                       bad_rows=True, kw_units=True, lag_minutes=0):
    """Fake files in the exact layout of the Kaggle 'Solar Power Generation Data' dataset."""
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    stamps = pd.date_range("2020-05-15", periods=days * 96, freq="15min")
    hour = stamps.hour + stamps.minute / 60
    sun = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    cloud = pd.Series(rng.uniform(0.5, 1.0, days), index=stamps.normalize().unique()).reindex(stamps.normalize()).to_numpy()
    for plant, scale in ((1, 1000.0), (2, 600.0)):
        irr = 1000 * sun * cloud * (1 + rng.normal(0, 0.01, len(stamps)))
        amb = 24 + 9 * sun + rng.normal(0, 0.3, len(stamps))
        module = amb + heat_k * irr / 800 + rng.normal(0, 0.3, len(stamps))
        steps = lag_minutes // 15            # the plant reacts later than the sensor reports
        shape = power_shape(np.roll(irr, steps), np.roll(amb, steps), gamma, heat_k)
        sensors = pd.DataFrame({
            "DATE_TIME": stamps.strftime("%Y-%m-%d %H:%M:%S"), "PLANT_ID": plant, "SOURCE_KEY": "sensor",
            "AMBIENT_TEMPERATURE": amb, "MODULE_TEMPERATURE": module,
            "IRRADIATION": irr / 1000 if kw_units else irr})      # real file is in kW/m2
        parts = []
        for inverter in range(3):
            ac = scale * shape * (1 + rng.normal(0, noise, len(stamps)))
            parts.append(pd.DataFrame({
                # Plant 1 uses day-first dates in the real file, Plant 2 uses ISO dates
                "DATE_TIME": stamps.strftime("%d-%m-%Y %H:%M" if plant == 1 else "%Y-%m-%d %H:%M:%S"),
                "PLANT_ID": plant, "SOURCE_KEY": f"inv{inverter}", "DC_POWER": ac * 1.05, "AC_POWER": ac,
                "DAILY_YIELD": 0.0, "TOTAL_YIELD": 0.0}))
        generation = pd.concat(parts, ignore_index=True)
        if bad_rows:
            noon = np.where((irr > 700))[0][:40]
            for inverter in range(3):                                 # whole plant off in full sun
                generation.loc[noon + inverter * len(stamps), "AC_POWER"] = 0.0
            more = np.where((irr > 700))[0][40:80]
            generation.loc[more, "AC_POWER"] = 0.0                    # ONE inverter off: median ignores it
            generation.loc[[3, 5, 7], "AC_POWER"] = np.nan
            sensors.loc[[10, 11], "IRRADIATION"] = -999
        generation.to_csv(directory / f"Plant_{plant}_Generation_Data.csv", index=False)
        sensors.to_csv(directory / f"Plant_{plant}_Weather_Sensor_Data.csv", index=False)
