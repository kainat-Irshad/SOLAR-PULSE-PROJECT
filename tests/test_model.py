import numpy as np
import pandas as pd
import pytest

from app import model
from tests.helpers import tiny_model


def test_features_only_use_things_known_for_any_future_date():
    X = model.build_features("Lahore", pd.date_range("2031-06-15", periods=24, freq="h", tz="UTC"))
    assert list(X.columns) == model.FEATURES
    assert np.isfinite(X.to_numpy()).all()
    assert X["clearsky"].max() > 800 and X["clearsky"].min() == 0     # June noon is bright, night is dark


def test_training_reports_a_real_test_year():
    bundle, report = tiny_model()
    test = report["test"]
    assert test["test_year"] == 2023 and test["train_years"] == [2021, 2022]
    assert np.isfinite(test["ghi_w_m2"]["model"]["mae"]) and np.isfinite(test["ghi_w_m2"]["seasonal_average"]["mae"])
    assert 0.3 < test["range_p10_p90_coverage"] < 1.0
    assert test["verdict"]
    assert set(bundle["models"]) == {"ghi", "ghi_low", "ghi_high", "temp"}


def test_prediction_for_a_far_future_date():
    bundle, _ = tiny_model()
    times = pd.date_range("2030-06-15", periods=24, freq="h", tz="UTC")
    out = model.predict("Lahore", times, bundle)
    assert len(out) == 24 and np.isfinite(out.to_numpy()).all()
    assert out["ghi"].iloc[21] == 0                     # 21:00 UTC = 02:00 in Lahore, sun is down
    assert out["ghi"].iloc[7] > 300                     # 07:00 UTC = noon in Lahore
    assert (out["ghi_low"] <= out["ghi"]).all() and (out["ghi"] <= out["ghi_high"]).all()
    assert out["ghi_high"].max() <= 1400 and -30 <= out["temp_c"].min() and out["temp_c"].max() <= 60


def test_naive_timestamps_are_treated_as_utc():
    bundle, _ = tiny_model()
    assert len(model.predict("Lahore", pd.date_range("2030-01-01", periods=5, freq="h"), bundle)) == 5


def test_empty_request_and_unknown_city():
    bundle, _ = tiny_model()
    assert model.predict("Lahore", pd.DatetimeIndex([], tz="UTC"), bundle).empty
    with pytest.raises(ValueError):
        model.predict("Atlantis", pd.date_range("2030-01-01", periods=2, freq="h", tz="UTC"), bundle)


def test_no_model_is_a_clean_error(monkeypatch):
    monkeypatch.setattr(model, "load_model", lambda path=None: None)
    with pytest.raises(RuntimeError):
        model.predict("Lahore", pd.date_range("2030-01-01", periods=2, freq="h", tz="UTC"))


def test_save_and_load_roundtrip_and_damage(tmp_path):
    bundle, _ = tiny_model()
    path = tmp_path / "m.joblib"
    assert model.load_model(path) is None                         # missing file
    model.save(bundle, path)
    assert model.load_model(path)["features"] == model.FEATURES
    path.write_bytes(b"this is not a model")                      # damaged file
    assert model.load_model(path) is None


def test_wrong_kind_of_file_is_rejected(tmp_path):
    import joblib
    path = tmp_path / "other.joblib"
    joblib.dump({"models": {}, "features": ["x"]}, path)
    assert model.load_model(path) is None


def test_seasonal_baseline_is_the_calendar_average():
    from tests.helpers import synthetic_history
    table = model.make_table(synthetic_history(years=(2021, 2022, 2023)))
    train, test = table[table["year"] < 2023], table[table["year"] == 2023]
    base = model.seasonal_baseline(train, test)
    day = test["clearsky"].to_numpy() > 10
    assert len(base) == len(test) and (base[day] > 0).all() and base.max() < 1400
