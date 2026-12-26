import json

import numpy as np
import pandas as pd
import pytest

from app import config
from app.power import DEFAULT_PARAMS, Params, load_params, loss_factor, pv_power_kw


def test_basic_physics():
    assert pv_power_kw(0, 20) == 0
    assert pv_power_kw(1000, 25) < pv_power_kw(1000, 0) < config.CAPACITY_KW   # hot panels give less
    assert pv_power_kw(800, 20) > pv_power_kw(400, 20) > 0


def test_capacity_scales_linearly():
    assert pv_power_kw(800, 20, capacity_kw=10) == pytest.approx(2 * pv_power_kw(800, 20, capacity_kw=5))


@pytest.mark.parametrize("ghi,temp", [
    (float("nan"), 20), (float("inf"), 20), (float("-inf"), 20), (-500, 20), ("abc", 20), (None, 20),
])
def test_dangerous_sunlight_never_crashes_and_gives_zero(ghi, temp):
    assert pv_power_kw(ghi, temp) == 0


@pytest.mark.parametrize("temp", [float("nan"), float("inf"), None, "abc", -999, 9999])
def test_dangerous_temperature_never_crashes(temp):
    value = pv_power_kw(800, temp)
    assert np.isfinite(value) and 0 <= value <= config.CAPACITY_KW


def test_huge_sunlight_is_capped_at_the_physical_limit():
    assert pv_power_kw(50_000, 20) == pv_power_kw(config.GHI_MAX, 20)


def test_series_in_array_out():
    out = pv_power_kw(pd.Series([0.0, 500.0, float("nan"), -5.0]), pd.Series([20.0, 30.0, 25.0, float("nan")]))
    assert out.shape == (4,) and out[0] == 0 and out[1] > 0 and out[2] == 0 and out[3] == 0


def test_losses_multiply():
    none = pv_power_kw(800, 20, dust_pct=0, shadow_pct=0, wiring_pct=0)
    assert pv_power_kw(800, 20, dust_pct=10, shadow_pct=0, wiring_pct=0) == pytest.approx(none * 0.9)
    assert pv_power_kw(800, 20, dust_pct=10, shadow_pct=20, wiring_pct=0) == pytest.approx(none * 0.9 * 0.8)
    assert loss_factor(10, 20, 5) == pytest.approx(0.9 * 0.8 * 0.95)


def test_bad_loss_values_are_made_safe():
    assert loss_factor(500, 0, 0) == pytest.approx(1 - config.MAX_LOSS_PCT / 100)   # capped at 90 %
    assert loss_factor(-30, 0, 0) == 1.0                                              # no negative loss
    d = config.DEFAULT_LOSSES_PCT
    default = (1 - d["dust"] / 100) * (1 - d["shadow"] / 100) * (1 - d["wiring"] / 100)
    assert loss_factor(float("nan"), None, "abc") == pytest.approx(default)           # junk -> defaults
    assert loss_factor() == pytest.approx(default)


def test_calibration_file_is_used_when_valid(tmp_path):
    f = tmp_path / "calibration.json"
    f.write_text(json.dumps({"gamma": -0.005, "heat_k": 33.0}))
    p = load_params(f)
    assert p == Params(-0.005, 33.0, DEFAULT_PARAMS.base_eff)


@pytest.mark.parametrize("content", ["not json at all", "[]", "", '{"gamma": "x", "heat_k": null}',
                                     '{"gamma": 5, "heat_k": -3}', '{"gamma": NaN, "heat_k": Infinity}'])
def test_damaged_or_silly_calibration_is_ignored(tmp_path, content):
    f = tmp_path / "calibration.json"
    f.write_text(content)
    assert load_params(f) == DEFAULT_PARAMS


def test_missing_calibration_file_uses_defaults(tmp_path):
    assert load_params(tmp_path / "nope.json") == DEFAULT_PARAMS


def test_partly_valid_calibration_keeps_the_good_number(tmp_path):
    f = tmp_path / "calibration.json"
    f.write_text(json.dumps({"gamma": -0.005, "heat_k": 999}))
    p = load_params(f)
    assert p.gamma == -0.005 and p.heat_k == DEFAULT_PARAMS.heat_k
