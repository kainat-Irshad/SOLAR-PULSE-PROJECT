from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient
from pvlib.location import Location

from app import api, config, model, sources
from app.config import CITIES
from tests.helpers import tiny_model

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def fresh_breakers():
    for breaker in sources.BREAKERS.values():
        breaker.errors, breaker.opened_at = 0, None


def today():
    return pd.Timestamp.now(tz="UTC").normalize()


def open_meteo_rows(city, days, garbage_hours=()):
    idx = pd.date_range(today(), periods=days * 24, freq="h")
    lat, lon = CITIES[city]
    clear = Location(lat, lon, tz="UTC").get_clearsky(idx, model="haurwitz")["ghi"].to_numpy() * 0.8
    rows = [{"ts": t.strftime("%Y-%m-%dT%H:%M") + ":00+00:00", "ghi": float(g), "temp_c": 30.0, "wind_ms": 2.0}
            for t, g in zip(idx, clear)]
    for i in garbage_hours:                      # dangerous values from the provider
        rows[i]["ghi"] = -999
    return rows


@pytest.fixture
def with_open_meteo(monkeypatch):
    monkeypatch.setattr(sources, "om_forecast", open_meteo_rows)


@pytest.fixture
def without_open_meteo(monkeypatch):
    def down(city, days):
        raise requests.ConnectionError("provider is down")
    monkeypatch.setattr(sources, "om_forecast", down)


@pytest.fixture
def with_model(monkeypatch):
    bundle, _ = tiny_model()
    monkeypatch.setattr(model, "load_model", lambda path=None: bundle)


@pytest.fixture
def without_model(monkeypatch):
    monkeypatch.setattr(model, "load_model", lambda path=None: None)


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows

    def execute(self, *args, **kwargs):
        pass

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


def fake_db(monkeypatch, rows):
    @contextmanager
    def cursor():
        yield FakeCursor(rows)
    monkeypatch.setattr(api.db, "cursor", cursor)


def db_down(monkeypatch):
    @contextmanager
    def cursor():
        raise ConnectionError("database is down")
        yield
    monkeypatch.setattr(api.db, "cursor", cursor)


def sources_of(body):
    return {p["source"] for p in body["forecast"]}


# ---------------------------------------------------------------- the normal paths
def test_first_week_comes_from_open_meteo(with_open_meteo, with_model):
    body = client.get("/forecast/Lahore?days=3").json()
    assert body["complete"] and len(body["forecast"]) == 72 and sources_of(body) == {"open_meteo"}
    assert all(0 <= p["power_kw"] <= config.CAPACITY_KW for p in body["forecast"])


def test_after_day_seven_the_trained_model_takes_over(with_open_meteo, with_model):
    body = client.get("/forecast/Lahore?days=10").json()
    assert body["complete"] and body["hours_by_source"] == {"open_meteo": 168, "ml_model": 72}
    ml = [p for p in body["forecast"] if p["source"] == "ml_model"]
    assert all(p["power_low_kw"] <= p["power_kw"] <= p["power_high_kw"] for p in ml)   # honest range


def test_user_controlled_losses_change_the_answer(with_open_meteo, with_model):
    def total(query):
        body = client.get(f"/forecast/Lahore?days=2&{query}").json()
        return sum(p["power_kw"] for p in body["forecast"]), body
    clean, _ = total("dust_pct=0&shadow_pct=0&wiring_pct=0")
    dusty, body = total("dust_pct=30&shadow_pct=0&wiring_pct=0")
    assert dusty == pytest.approx(clean * 0.7, rel=0.01)
    assert body["losses"]["dust_pct"] == 30
    big, _ = total("dust_pct=0&shadow_pct=0&wiring_pct=0&capacity_kw=10")
    assert big == pytest.approx(clean * 2, rel=0.01)


def test_city_names_are_not_case_sensitive(with_open_meteo, with_model):
    assert client.get("/forecast/lAhOrE?days=1").status_code == 200


# ---------------------------------------------------------------- when things break
def test_open_meteo_down_falls_back_to_the_model(without_open_meteo, with_model):
    body = client.get("/forecast/Lahore?days=7").json()
    assert body["complete"] and sources_of(body) == {"ml_model"}


def test_open_meteo_and_model_down_fall_back_to_seasonal_average(monkeypatch, without_open_meteo, without_model):
    monkeypatch.setattr(api, "seasonal_average", lambda city, hours: {h: (500.0, 28.0) for h in range(24)})
    body = client.get("/forecast/Lahore?days=2").json()
    assert body["complete"] and sources_of(body) == {"seasonal_average"}


def test_everything_down_gives_a_clear_503_not_a_crash(monkeypatch, without_open_meteo, without_model):
    def broken(city, hours):
        raise ConnectionError("database is down")
    monkeypatch.setattr(api, "seasonal_average", broken)
    response = client.get("/forecast/Lahore?days=2")
    assert response.status_code == 503 and "no forecast source" in response.json()["detail"]


def test_dangerous_values_from_the_provider_are_dropped_and_filled(with_model, monkeypatch):
    monkeypatch.setattr(sources, "om_forecast", lambda city, days: open_meteo_rows(city, days, garbage_hours=range(8, 16)))
    body = client.get("/forecast/Lahore?days=2").json()
    assert body["complete"]
    bad_hours = {p["time"] for p in body["forecast"] if p["source"] == "ml_model"}
    assert len(bad_hours) == 8                                      # exactly the garbage hours were replaced
    assert all(np.isfinite(p["power_kw"]) for p in body["forecast"])


def test_provider_sending_nonsense_does_not_crash(with_model, monkeypatch):
    monkeypatch.setattr(sources, "om_forecast", lambda city, days: [{"x": 1}, {"ts": "bad"}])
    body = client.get("/forecast/Lahore?days=1").json()
    assert body["complete"] and sources_of(body) == {"ml_model"}


def test_repeated_provider_failures_open_the_circuit(without_open_meteo, with_model):
    for _ in range(3):
        assert client.get("/forecast/Lahore?days=1").status_code == 200
    assert sources.BREAKERS["om_forecast"].opened_at is not None   # stops hammering a dead provider


def test_database_down_does_not_take_the_forecast_down(monkeypatch, with_open_meteo, with_model):
    db_down(monkeypatch)
    assert client.get("/health").status_code == 503
    assert client.get("/history/Lahore").status_code == 503
    assert client.get("/stats").status_code == 503
    assert client.get("/forecast/Lahore?days=2").status_code == 200


def test_unexpected_bug_becomes_a_clean_500(monkeypatch):
    monkeypatch.setattr(api, "check_city", lambda city: 1 / 0)
    response = TestClient(api.app, raise_server_exceptions=False).get("/forecast/Lahore")
    assert response.status_code == 500 and response.json() == {"detail": "internal error, please try again"}


# ---------------------------------------------------------------- dangerous input from the user
@pytest.mark.parametrize("query", [
    "dust_pct=150", "dust_pct=-5", "dust_pct=nan", "dust_pct=inf", "dust_pct=abc",
    "shadow_pct=91", "wiring_pct=-1", "capacity_kw=0", "capacity_kw=-3", "capacity_kw=inf",
    "capacity_kw=nan", "capacity_kw=1e9", "days=0", "days=31", "days=-2", "days=abc",
])
def test_bad_user_input_is_rejected_with_422(query):
    assert client.get(f"/forecast/Lahore?{query}").status_code == 422


@pytest.mark.parametrize("city", ["Atlantis", "' OR 1=1 --", "%00", "a" * 500, "..%2f..%2fetc"])
def test_unknown_cities_are_a_404(city):
    assert client.get(f"/forecast/{city}").status_code == 404
    assert client.get(f"/history/{city}").status_code == 404


def test_history_limit_is_bounded():
    assert client.get("/history/Lahore?limit=0").status_code == 422
    assert client.get("/history/Lahore?limit=999999").status_code == 422


# ---------------------------------------------------------------- the other endpoints
def test_history_power_is_calculated_with_the_users_losses(monkeypatch):
    ts = pd.Timestamp("2025-06-01T07:00:00+00:00")
    fake_db(monkeypatch, [(ts, 800.0, 30.0, "nasa_power"), (ts, float("nan"), 30.0, "nasa_power")])
    clean = client.get("/history/Lahore?dust_pct=0&shadow_pct=0&wiring_pct=0").json()
    dusty = client.get("/history/Lahore?dust_pct=50&shadow_pct=0&wiring_pct=0").json()
    assert dusty[0]["power_kw"] == pytest.approx(clean[0]["power_kw"] * 0.5, rel=0.01)
    assert clean[1]["power_kw"] == 0                                 # NaN in the database does not crash


def test_formula_endpoint_describes_the_active_formula(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "none.json")
    body = client.get("/formula").json()
    assert body["gamma"] == config.TEMP_COEFF and body["corrected_from_kaggle"] is False
    assert set(body["default_losses_pct"]) == {"dust", "shadow", "wiring"}


def test_model_endpoint_without_training(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_METRICS", tmp_path / "none.json")
    assert client.get("/model").json()["trained"] is False
