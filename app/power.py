"""Solar power from sunlight (GHI) and air temperature.

    power = capacity x GHI/1000 x temperature factor x base efficiency
            x (1 - dust) x (1 - shadow) x (1 - wiring)

* temperature factor = 1 + gamma x (cell temperature - 25), cell temperature = air + GHI/800 x heat_k
* gamma and heat_k can be corrected from real plant data (app/kaggle_check.py -> data/calibration.json)
* dust, shadow and wiring losses are set by the USER (API parameters or .env defaults)
"""
import os
from typing import NamedTuple

import numpy as np
import pandas as pd

from app import config
from app.safety import clamp, finite_float, read_json


class Params(NamedTuple):
    gamma: float      # power change per deg C of cell temperature above 25
    heat_k: float     # deg C the cell is hotter than the air at 800 W/m2
    base_eff: float   # inverter, mismatch and other fixed losses


DEFAULT_PARAMS = Params(config.TEMP_COEFF, config.HEAT_K, config.BASE_EFFICIENCY)
_cache = {"key": None, "params": DEFAULT_PARAMS}


def _valid(value, bounds):
    number = finite_float(value)
    return number is not None and bounds[0] <= number <= bounds[1]


def load_params(path=None):
    """Formula numbers: calibrated ones if data/calibration.json is valid, else the defaults.
    A missing, damaged or out-of-range file is ignored; this function never raises."""
    path = path or config.CALIBRATION_FILE
    try:
        key = (str(path), os.stat(path).st_mtime_ns)
    except OSError:
        _cache.update(key=None, params=DEFAULT_PARAMS)
        return DEFAULT_PARAMS
    if key == _cache["key"]:
        return _cache["params"]
    data = read_json(path) or {}
    params = Params(
        gamma=float(data["gamma"]) if _valid(data.get("gamma"), config.GAMMA_BOUNDS) else DEFAULT_PARAMS.gamma,
        heat_k=float(data["heat_k"]) if _valid(data.get("heat_k"), config.K_BOUNDS) else DEFAULT_PARAMS.heat_k,
        base_eff=DEFAULT_PARAMS.base_eff,
    )
    _cache.update(key=key, params=params)
    return params


def loss_factor(dust_pct=None, shadow_pct=None, wiring_pct=None):
    """Combined loss as a multiplier (0..1). Each loss is clamped to 0-90 %; bad input uses the default."""
    factor = 1.0
    for name, value in (("dust", dust_pct), ("shadow", shadow_pct), ("wiring", wiring_pct)):
        pct = clamp(value, 0.0, config.MAX_LOSS_PCT, config.DEFAULT_LOSSES_PCT[name])
        factor *= 1.0 - pct / 100.0
    return factor


def power_shape(ghi, temp_c, gamma, heat_k):
    """Output per kW of panels (before efficiency and losses). Arrays in, array out."""
    cell = temp_c + ghi / 800.0 * heat_k
    return ghi / 1000.0 * (1.0 + gamma * (cell - 25.0))


def _as_array(value):
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        shape = np.shape(value)
        return pd.to_numeric(pd.Series(np.ravel(value)), errors="coerce").to_numpy(dtype=float).reshape(shape)


def pv_power_kw(ghi, temp_c, capacity_kw=None, dust_pct=None, shadow_pct=None,
                wiring_pct=None, params=None):
    """Estimated AC output in kW. Works on single numbers, lists or Series.

    Safe by design: NaN, infinite, negative or absurd inputs never crash it. Missing sunlight counts as
    0 (night), missing temperature as 25 deg C, and everything is clipped to physical limits."""
    params = params or load_params()
    capacity = clamp(capacity_kw, 0.01, 1_000_000.0, config.CAPACITY_KW)
    g = np.nan_to_num(_as_array(ghi), nan=0.0, posinf=0.0, neginf=0.0)
    g = np.clip(g, 0.0, config.GHI_MAX)
    t = _as_array(temp_c)
    t = np.clip(np.where(np.isfinite(t), t, 25.0), config.TEMP_MIN - 10.0, config.TEMP_MAX + 10.0)
    power = (capacity * power_shape(g, t, params.gamma, params.heat_k) * params.base_eff
             * loss_factor(dust_pct, shadow_pct, wiring_pct))
    power = np.maximum(power, 0.0)
    return float(power) if power.ndim == 0 else power
