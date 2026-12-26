import pandas as pd
import pytest

from app.power import pv_power_kw
from app.sources import CircuitBreaker, CircuitOpen
from app.storage import atomic_write
from app.validation import validate

NOON = {"ts": "2025-06-01T07:00:00+00:00", "ghi": 850, "temp_c": 38, "wind_ms": 2}


def test_valid_row_passes():
    good, bad = validate("Lahore", [NOON])
    assert len(good) == 1 and not bad


@pytest.mark.parametrize("change", [
    {"ghi": -999}, {"temp_c": None}, {"wind_ms": float("nan")},
    {"ts": "2025-06-01T20:00:00+00:00"},   # bright sun at 1 a.m. local
])
def test_corrupt_rows_quarantined(change):
    good, bad = validate("Lahore", [{**NOON, **change}])
    assert good.empty and len(bad) == 1


def test_duplicate_timestamps_collapse():
    good, _ = validate("Lahore", [NOON, NOON])
    assert len(good) == 1


def test_power():
    assert pv_power_kw(0, 20) == 0
    assert pv_power_kw(1000, 25) < pv_power_kw(1000, 0) < 5


def test_atomic_write_overwrites(tmp_path):
    path = tmp_path / "x.csv"
    atomic_write(pd.DataFrame({"a": [1]}), path)
    atomic_write(pd.DataFrame({"a": [2]}), path)
    assert pd.read_csv(path)["a"].tolist() == [2]
    assert list(tmp_path.iterdir()) == [path]


def test_circuit_opens():
    breaker = CircuitBreaker("test", threshold=2)
    def boom():
        raise ValueError
    for _ in range(2):
        with pytest.raises(ValueError):
            breaker.call(boom)
    with pytest.raises(CircuitOpen):
        breaker.call(boom)
