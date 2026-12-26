import subprocess

import pytest

from app import config, kaggle_check as kc
from app.power import DEFAULT_PARAMS, load_params
from app.safety import read_json
from tests.helpers import write_kaggle_files


def test_credentials_placeholders_are_not_keys():
    assert not kc.credentials_present({})
    assert not kc.credentials_present({"KAGGLE_USERNAME": "INSERT_YOUR_KAGGLE_USERNAME_HERE",
                                       "KAGGLE_KEY": "INSERT_YOUR_KAGGLE_KEY_HERE", "KAGGLE_API_TOKEN": ""})
    assert not kc.credentials_present({"KAGGLE_USERNAME": "alice", "KAGGLE_KEY": "INSERT_YOUR_KAGGLE_KEY_HERE"})
    assert kc.credentials_present({"KAGGLE_USERNAME": "alice", "KAGGLE_KEY": "abc123"})
    assert kc.credentials_present({"KAGGLE_API_TOKEN": "KGAT_abc"})


def test_both_date_formats_and_units_are_handled(tmp_path):
    write_kaggle_files(tmp_path)
    found = kc.find_plants(tmp_path)
    assert set(found) == {"Plant_1", "Plant_2"}
    for name in found:
        df, notes = kc.load_plant(*found[name])
        assert len(df) > 1000 and df["ts"].notna().all()           # day-first and ISO dates both parsed
        assert df["irr"].max() > 700                               # kW/m2 converted to W/m2
        assert "irradiation_units" in notes


def test_cleaning_removes_impossible_and_offline_rows(tmp_path):
    write_kaggle_files(tmp_path)
    df, _ = kc.load_plant(*kc.find_plants(tmp_path)["Plant_1"])
    clean, dropped = kc.clean(df)
    assert dropped["invalid_values"] > 0 and dropped["inverter_offline_in_daylight"] > 0
    assert clean["irr"].between(0, 1500).all() and (clean["ac"] >= 0).all()


def test_wrong_formula_is_detected_and_fixed(tmp_path):
    data, calib = tmp_path / "kaggle", tmp_path / "calibration.json"
    write_kaggle_files(data, gamma=-0.0055, heat_k=36.0)
    report = kc.run(data, tolerance=1.0, report_dir=tmp_path / "rep", calibration_file=calib)
    assert report["status"] == "done" and report["verdict"] == "formula_fixed"
    assert report["mean_nrmse_after_pct"] < report["mean_nrmse_before_pct"]
    assert abs(report["fitted_parameters"]["gamma"] - (-0.0055)) < 0.0007
    assert abs(report["fitted_parameters"]["heat_k"] - 36.0) < 2.0
    assert report["calibration_applied"] and calib.exists()
    assert len(report["transfer_to_other_plant"]) == 2              # fit on 1 -> test on 2 and back
    assert (tmp_path / "rep" / "kaggle_validation.png").exists()
    # the corrected numbers are what the rest of the project now uses
    assert load_params(calib).gamma == pytest.approx(report["fitted_parameters"]["gamma"])


def test_correct_formula_is_left_alone(tmp_path):
    data, calib = tmp_path / "kaggle", tmp_path / "calibration.json"
    write_kaggle_files(data, gamma=DEFAULT_PARAMS.gamma, heat_k=DEFAULT_PARAMS.heat_k)
    report = kc.run(data, report_dir=tmp_path / "rep", calibration_file=calib)
    assert report["verdict"] == "formula_ok" and not calib.exists()
    assert report["mean_nrmse_before_pct"] < config.KAGGLE_ACCEPT_NRMSE_PCT


def test_check_only_mode_does_not_write(tmp_path):
    data, calib = tmp_path / "kaggle", tmp_path / "calibration.json"
    write_kaggle_files(data, gamma=-0.0055, heat_k=36.0)
    report = kc.run(data, tolerance=1.0, write=False, report_dir=tmp_path / "rep", calibration_file=calib)
    assert report["verdict"] == "formula_fixed" and not calib.exists() and not report["calibration_applied"]


def test_no_files_is_skipped_not_crashed(tmp_path):
    report = kc.run(tmp_path / "empty", report_dir=tmp_path, calibration_file=tmp_path / "c.json")
    assert report["status"] == "skipped" and "no Kaggle CSV files" in report["message"]


def test_broken_files_are_reported_not_crashed(tmp_path):
    for name in ("Plant_1_Generation_Data.csv", "Plant_1_Weather_Sensor_Data.csv"):
        (tmp_path / name).write_text("this,is\nnot,the,right\n\x00\x01 garbage")
    report = kc.run(tmp_path, report_dir=tmp_path, calibration_file=tmp_path / "c.json")
    assert report["status"] == "skipped" and "error" in report["plants"]["Plant_1"]


def test_missing_columns_are_reported(tmp_path):
    for name in ("Plant_1_Generation_Data.csv", "Plant_1_Weather_Sensor_Data.csv"):
        (tmp_path / name).write_text("A,B\n1,2\n")
    report = kc.run(tmp_path, report_dir=tmp_path, calibration_file=tmp_path / "c.json")
    assert report["status"] == "skipped" and "columns" in report["plants"]["Plant_1"]["error"]


def test_too_little_data_is_skipped(tmp_path):
    write_kaggle_files(tmp_path, days=1)
    report = kc.run(tmp_path, report_dir=tmp_path, calibration_file=tmp_path / "c.json")
    assert report["status"] == "skipped"
    assert all("skipped" in info for info in report["plants"].values())


def test_main_without_a_key_explains_and_exits_cleanly(tmp_path, monkeypatch, capsys):
    for var, value in (("KAGGLE_USERNAME", "INSERT_YOUR_KAGGLE_USERNAME_HERE"),
                       ("KAGGLE_KEY", "INSERT_YOUR_KAGGLE_KEY_HERE"), ("KAGGLE_API_TOKEN", "")):
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "rep")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not try to download without a key"))
    assert kc.main(["--dir", str(tmp_path / "kaggle")]) == 0
    out = capsys.readouterr().out
    assert ".env" in out and "data/kaggle" in out
    assert read_json(tmp_path / "rep" / "kaggle_validation.json")["status"] == "skipped"


def test_main_uses_manually_downloaded_files_without_any_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "rep")
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "calibration.json")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("files exist, no download needed"))
    write_kaggle_files(tmp_path / "kaggle", gamma=DEFAULT_PARAMS.gamma, heat_k=DEFAULT_PARAMS.heat_k)
    assert kc.main(["--dir", str(tmp_path / "kaggle")]) == 0
    assert "formula matches" in capsys.readouterr().out


def test_download_failures_are_handled(tmp_path, monkeypatch):
    monkeypatch.setattr(kc.shutil, "which", lambda name: None)
    ok, msg = kc.download(tmp_path)
    assert not ok and "not installed" in msg

    monkeypatch.setattr(kc.shutil, "which", lambda name: "/usr/bin/kaggle")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "401 Unauthorized"))
    ok, msg = kc.download(tmp_path)
    assert not ok and "401" in msg

    def slow(*a, **k):
        raise subprocess.TimeoutExpired("kaggle", 300)
    monkeypatch.setattr(subprocess, "run", slow)
    ok, msg = kc.download(tmp_path)
    assert not ok and "failed" in msg


def test_main_downloads_when_a_key_is_set_then_checks(tmp_path, monkeypatch, capsys):
    """A stand-in 'kaggle' command copies the 4 files, exactly like the real download would."""
    import os
    src = tmp_path / "src"
    write_kaggle_files(src, gamma=DEFAULT_PARAMS.gamma, heat_k=DEFAULT_PARAMS.heat_k)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "kaggle"
    fake.write_text('#!/bin/sh\nwhile [ "$#" -gt 0 ]; do [ "$1" = "-p" ] && dest="$2"; shift; done\n'
                    f'mkdir -p "$dest" && cp "{src}"/*.csv "$dest"/\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_KEY", "a-real-looking-key")
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "rep")
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "calibration.json")
    assert kc.main(["--dir", str(tmp_path / "downloaded")]) == 0
    assert (tmp_path / "downloaded" / "Plant_1_Generation_Data.csv").exists()
    assert "formula matches" in capsys.readouterr().out


def test_failed_download_still_exits_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_KEY", "wrong-key")
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "rep")
    monkeypatch.setattr(kc, "download", lambda dest: (False, "download failed: 401 Unauthorized"))
    assert kc.main(["--dir", str(tmp_path / "kaggle")]) == 0
    assert "401" in capsys.readouterr().out


def test_placeholder_values_never_reach_the_kaggle_tool(tmp_path, monkeypatch):
    """With only a token filled in, the two INSERT_... lines must not be passed on."""
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_real_token")
    monkeypatch.setenv("KAGGLE_USERNAME", "INSERT_YOUR_KAGGLE_USERNAME_HERE")
    monkeypatch.setenv("KAGGLE_KEY", "INSERT_YOUR_KAGGLE_KEY_HERE")
    monkeypatch.setattr(kc.shutil, "which", lambda name: "/usr/bin/kaggle")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs["env"])
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert kc.download(tmp_path)[0]
    assert seen["KAGGLE_API_TOKEN"] == "KGAT_real_token"
    assert "KAGGLE_USERNAME" not in seen and "KAGGLE_KEY" not in seen


def test_a_clock_offset_between_sensor_and_inverters_is_found(tmp_path):
    """Real plants often have sensor and inverter clocks that are not in step; it must not look like a bad formula."""
    data = tmp_path / "kaggle"
    write_kaggle_files(data, gamma=DEFAULT_PARAMS.gamma, heat_k=DEFAULT_PARAMS.heat_k, lag_minutes=90)
    report = kc.run(data, report_dir=tmp_path / "rep", calibration_file=tmp_path / "calibration.json")
    assert report["clock_offset_minutes"] == {"Plant_1": 90, "Plant_2": 90}
    assert report["mean_nrmse_before_pct"] > config.KAGGLE_ACCEPT_NRMSE_PCT        # looked wrong before
    assert report["mean_nrmse_aligned_pct"] < config.KAGGLE_ACCEPT_NRMSE_PCT       # fine once aligned
    assert report["verdict"] == "formula_ok_after_alignment"
    assert not (tmp_path / "calibration.json").exists()                            # formula untouched


def test_no_offset_is_invented_when_clocks_agree(tmp_path):
    write_kaggle_files(tmp_path / "kaggle")
    report = kc.run(tmp_path / "kaggle", report_dir=tmp_path / "rep", calibration_file=tmp_path / "c.json")
    assert report["clock_offset_minutes"] == {"Plant_1": 0, "Plant_2": 0}
