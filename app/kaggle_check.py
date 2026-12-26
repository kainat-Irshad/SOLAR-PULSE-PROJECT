"""Check the power formula against REAL plant output from Kaggle, and fix the formula if it is wrong.

    docker compose run --rm validator

Data: "Solar Power Generation Data" (two plants in India, real inverter output + on-site weather).
Get it in ONE of two ways:
  1. put your Kaggle key in the file  .env  (KAGGLE_USERNAME + KAGGLE_KEY, or KAGGLE_API_TOKEN), or
  2. download the 4 CSV files by hand and copy them into  data/kaggle/

What it does
  * compares formula output with the real AC power (plant size is unknown, so ONE scale number per plant
    is fitted; everything else must match: the shape over sun and temperature)
  * if the error is above the tolerance, fits the two physical numbers of the formula
    (temperature coefficient gamma and panel heating k) and saves them to data/calibration.json
  * the API and workers read that file automatically, so the corrected formula is used everywhere
It never crashes: no key, no files, broken files or bad values give a clear message and exit code 0.
"""
import argparse
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from app import config
from app.logging_setup import get_logger
from app.power import DEFAULT_PARAMS, power_shape
from app.safety import write_json_atomic

log = get_logger("kaggle_check")

PLANT_FILES = {
    "Plant_1": ("Plant_1_Generation_Data.csv", "Plant_1_Weather_Sensor_Data.csv"),
    "Plant_2": ("Plant_2_Generation_Data.csv", "Plant_2_Weather_Sensor_Data.csv"),
}
MIN_DAY_ROWS = 200     # fewer daytime rows than this cannot support a fit
DAY_IRR = 50.0         # W/m2: dawn and dusk rows are noise and are not scored
FIT_IRR = 100.0        # W/m2: used for fitting the temperature numbers
LAGS_MIN = range(-60, 181, 15)   # sensor clock vs inverter clock: from -1 h to +3 h, in 15-minute steps
LAG_MIN_GAIN = 0.5     # percentage points the best offset must win by, otherwise it is ignored
SETUP_HELP = (
    "Kaggle data not available.\n"
    "  Option 1: open the file  .env  and replace INSERT_YOUR_KAGGLE_USERNAME_HERE and\n"
    "            INSERT_YOUR_KAGGLE_KEY_HERE with your own values (or set KAGGLE_API_TOKEN).\n"
    "  Option 2: download the 4 CSV files from\n"
    f"            https://www.kaggle.com/datasets/{config.KAGGLE_DATASET}\n"
    "            and copy them into  data/kaggle/\n"
    "  Then run this command again. Nothing else in the project depends on it."
)


# ---------------------------------------------------------------- getting the data
def is_placeholder(value):
    value = (value or "").strip()
    return not value or value.upper().startswith("INSERT")


def credentials_present(env=None):
    env = os.environ if env is None else env
    if not is_placeholder(env.get("KAGGLE_API_TOKEN")):
        return True
    return not is_placeholder(env.get("KAGGLE_USERNAME")) and not is_placeholder(env.get("KAGGLE_KEY"))


def download(dest):
    """Download with the official kaggle tool. Returns (ok, message); never raises."""
    if shutil.which("kaggle") is None:
        return False, "the 'kaggle' tool is not installed (pip install kaggle)"
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", config.KAGGLE_DATASET, "-p", str(dest), "--unzip", "-o", "-q"]
    # Placeholder lines such as INSERT_YOUR_KAGGLE_KEY_HERE must never reach the Kaggle tool
    env = {k: v for k, v in os.environ.items()
           if not (k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN") and is_placeholder(v))}
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, f"download failed: {exc!r}"
    if result.returncode != 0:
        return False, "download failed: " + (result.stderr or result.stdout or "unknown error").strip()[-300:]
    return True, "downloaded"


def find_plants(directory):
    directory = Path(directory)
    found = {}
    if not directory.exists():
        return found
    for name, (gen_name, weather_name) in PLANT_FILES.items():
        gen = next(directory.rglob(gen_name), None)
        weather = next(directory.rglob(weather_name), None)
        if gen and weather:
            found[name] = (gen, weather)
    return found


# ---------------------------------------------------------------- reading and cleaning
def parse_time(series):
    """Kaggle mixes '2020-05-15 00:00:00' and '15-05-2020 00:00' in different files."""
    text = series.astype(str).str.strip()
    iso = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    day_first = pd.to_datetime(text, format="%d-%m-%Y %H:%M", errors="coerce")
    return iso.fillna(day_first)


def read_plant(gen_path, weather_path):
    """Read the two CSV files once: AC power per time stamp and the weather sensor values."""
    gen, weather = pd.read_csv(gen_path), pd.read_csv(weather_path)
    if not {"DATE_TIME", "AC_POWER"} <= set(gen.columns) or \
       not {"DATE_TIME", "IRRADIATION", "AMBIENT_TEMPERATURE"} <= set(weather.columns):
        raise ValueError("expected Kaggle columns are missing")
    gen = gen.assign(ts=parse_time(gen["DATE_TIME"]), ac=pd.to_numeric(gen["AC_POWER"], errors="coerce"))
    # median, not mean: a few inverters being switched off must not drag the plant value down
    ac = gen.dropna(subset=["ts"]).groupby("ts")["ac"].median()
    module = pd.to_numeric(weather["MODULE_TEMPERATURE"], errors="coerce") \
        if "MODULE_TEMPERATURE" in weather.columns else np.nan
    weather = weather.assign(
        ts=parse_time(weather["DATE_TIME"]),
        irr=pd.to_numeric(weather["IRRADIATION"], errors="coerce"),
        amb=pd.to_numeric(weather["AMBIENT_TEMPERATURE"], errors="coerce"),
        mod=module)
    sensors = weather.dropna(subset=["ts"]).groupby("ts")[["irr", "amb", "mod"]].mean()
    return ac, sensors


def join_plant(ac, sensors, lag_minutes=0):
    """One row per time stamp. lag_minutes > 0 means the power follows the sunlight reading by that long
    (the two clocks are not exactly in step), so the sensor values are moved later before joining."""
    shifted = sensors.copy()
    shifted.index = shifted.index + pd.Timedelta(minutes=lag_minutes)
    shifted.index.name = "ts"
    df = shifted.join(ac, how="inner").reset_index()
    notes = {}
    if len(df) and df["irr"].max() <= 3.0:       # values like 0.8 mean kW/m2, our formula uses W/m2
        df["irr"] = df["irr"] * 1000.0
        notes["irradiation_units"] = "values were kW/m2, multiplied by 1000 to get W/m2"
    return df, notes


def load_plant(gen_path, weather_path, lag_minutes=0):
    """One row per time stamp: irradiation, air temp, module temp and AC power (typical inverter)."""
    ac, sensors = read_plant(gen_path, weather_path)
    return join_plant(ac, sensors, lag_minutes)


def clean(df):
    """Drop impossible values and rows where the inverter was off while the sun was up."""
    dropped = {}
    ok = np.isfinite(df["irr"]) & np.isfinite(df["amb"]) & np.isfinite(df["ac"])
    ok &= df["irr"].between(0, config.GHI_MAX + 100) & df["amb"].between(-30, 70) & (df["ac"] >= 0)
    dropped["invalid_values"] = int((~ok).sum())
    df = df[ok].copy()
    df.loc[~df["mod"].between(-30, 120), "mod"] = np.nan      # module temperature is optional
    dropped["inverter_offline_in_daylight"] = 0
    if len(df):
        peak = df["ac"].quantile(0.99)
        offline = (df["irr"] >= FIT_IRR) & (df["ac"] < 0.01 * peak)
        dropped["inverter_offline_in_daylight"] = int(offline.sum())
        df = df[~offline]
    return df.reset_index(drop=True), dropped


# ---------------------------------------------------------------- scoring and fitting
def _scale(x, y):
    denom = float(x @ x)
    return float(x @ y) / denom if denom > 0 else float("nan")


def score(df, gamma, heat_k):
    """How well the formula shape matches real output (one scale number per plant is allowed)."""
    day = df[df["irr"] >= DAY_IRR]
    x = power_shape(day["irr"].to_numpy(), day["amb"].to_numpy(), gamma, heat_k)
    y = day["ac"].to_numpy()
    scale = _scale(x, y)
    err = scale * x - y
    mean_y = float(y.mean()) if len(y) else float("nan")
    ss_tot = float(((y - mean_y) ** 2).sum()) if len(y) else 0.0
    return {
        "rows": int(len(y)), "scale_kw_per_inverter": scale,
        "mae_kw": float(np.abs(err).mean()) if len(y) else float("nan"),
        "rmse_kw": float(np.sqrt((err ** 2).mean())) if len(y) else float("nan"),
        "nrmse_pct": float(100 * np.sqrt((err ** 2).mean()) / mean_y) if len(y) and mean_y > 0 else float("nan"),
        "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
    }


def fit_heat_k(plants):
    """Panel heating from the MEASURED module temperature: module - air = k x GHI/800."""
    num = den = 0.0
    for df in plants.values():
        d = df[(df["irr"] >= FIT_IRR) & df["mod"].notna()]
        x = d["irr"].to_numpy() / 800.0
        num += float(x @ (d["mod"] - d["amb"]).to_numpy())
        den += float(x @ x)
    return float(np.clip(num / den, *config.K_BOUNDS)) if den > 0 else None


def fit_gamma(plants, heat_k):
    """Temperature coefficient that makes the formula shape match real output best."""
    def cost(gamma):
        return sum(score(df, gamma, heat_k)["nrmse_pct"] ** 2 for df in plants.values())
    try:
        result = minimize_scalar(cost, bounds=config.GAMMA_BOUNDS, method="bounded",
                                 options={"xatol": 1e-6})
    except Exception as exc:
        log.warning("gamma_fit_failed", extra={"ctx": {"error": repr(exc)}})
        return None
    gamma = float(result.x)
    return gamma if np.isfinite(gamma) and np.isfinite(result.fun) else None


def best_lag(ac, sensors):
    """Which clock offset (minutes) makes the original formula fit best? Returns 0 unless it clearly helps.
    Returns (lag_minutes, error_at_lag_0, error_at_best_lag)."""
    errors = {}
    for lag in LAGS_MIN:
        try:
            df, _ = clean(join_plant(ac, sensors, lag)[0])
            if int((df["irr"] >= DAY_IRR).sum()) < MIN_DAY_ROWS:
                continue
            value = score(df, DEFAULT_PARAMS.gamma, DEFAULT_PARAMS.heat_k)["nrmse_pct"]
            if np.isfinite(value):
                errors[lag] = value
        except Exception:
            continue
    if 0 not in errors:
        return 0, float("nan"), float("nan")
    lag = min(errors, key=errors.get)
    if errors[lag] > errors[0] - LAG_MIN_GAIN:
        return 0, errors[0], errors[0]
    return lag, errors[0], errors[lag]


def transfer_check(plants):
    """Fit on one plant, test on the other: does the fix work at a DIFFERENT site?"""
    rows = []
    for fit_on in plants:
        for test_on in plants:
            if fit_on == test_on:
                continue
            k = fit_heat_k({fit_on: plants[fit_on]})
            k = DEFAULT_PARAMS.heat_k if k is None else k
            gamma = fit_gamma({fit_on: plants[fit_on]}, k)
            if gamma is None:
                continue
            rows.append({
                "fit_on": fit_on, "test_on": test_on, "gamma": gamma, "heat_k": k,
                "nrmse_default_pct": score(plants[test_on], DEFAULT_PARAMS.gamma, DEFAULT_PARAMS.heat_k)["nrmse_pct"],
                "nrmse_fitted_pct": score(plants[test_on], gamma, k)["nrmse_pct"]})
    return rows


def _mean(values):
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def save_plot(plants, gamma, heat_k, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(plants), figsize=(5.5 * len(plants), 5), squeeze=False)
        for ax, (name, df) in zip(axes[0], plants.items()):
            day = df[df["irr"] >= DAY_IRR]
            real = day["ac"].to_numpy()
            top = float(real.max()) if len(real) else 1.0
            for g, k, label, colour in ((DEFAULT_PARAMS.gamma, DEFAULT_PARAMS.heat_k, "original formula", "tab:blue"),
                                        (gamma, heat_k, "corrected formula", "tab:orange")):
                x = power_shape(day["irr"].to_numpy(), day["amb"].to_numpy(), g, k)
                ax.scatter(real, _scale(x, real) * x, s=4, alpha=0.35, label=label, color=colour)
            ax.plot([0, top], [0, top], "r--", label="perfect")
            ax.set_title(name)
            ax.set_xlabel("real AC power (kW per inverter)")
            ax.set_ylabel("formula (kW per inverter)")
            ax.legend()
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
    except Exception as exc:
        log.warning("plot_failed", extra={"ctx": {"error": repr(exc)}})


def run(directory, write=True, tolerance=None, report_dir=None, calibration_file=None):
    """Load, check, and (if needed) fix. Returns the report dict. Never raises."""
    tolerance = tolerance if tolerance is not None else config.KAGGLE_ACCEPT_NRMSE_PCT
    report_dir = Path(report_dir or config.REPORT_DIR)
    calibration_file = Path(calibration_file or config.CALIBRATION_FILE)
    report = {"status": "skipped", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "dataset": config.KAGGLE_DATASET, "tolerance_nrmse_pct": tolerance, "plants": {}, "message": ""}
    found = find_plants(directory)
    if not found:
        report["message"] = f"no Kaggle CSV files found in {directory}"
        return report

    loaded, before = {}, {}
    for name, (gen, weather) in found.items():
        try:
            ac, sensors = read_plant(gen, weather)
            lag, _error_at_zero, _error_at_best = best_lag(ac, sensors)     # 0 unless it clearly helps
            raw_df, notes = join_plant(ac, sensors, 0)
            raw_df, _ = clean(raw_df)
            df, notes = join_plant(ac, sensors, lag)
            df, dropped = clean(df)
            day_rows = int((df["irr"] >= DAY_IRR).sum())
            info = {"rows_used": int(len(df)), "daytime_rows": day_rows, "dropped": dropped,
                    "clock_offset_minutes": lag, **notes}
            if day_rows < MIN_DAY_ROWS:
                info["skipped"] = f"only {day_rows} daytime rows, need {MIN_DAY_ROWS}"
            else:
                loaded[name] = df
                before[name] = score(raw_df, DEFAULT_PARAMS.gamma, DEFAULT_PARAMS.heat_k)
        except Exception as exc:        # damaged or unexpected file: report it and carry on
            info = {"error": f"{type(exc).__name__}: {exc}"}
            log.warning("plant_load_failed", extra={"ctx": {"plant": name, "error": repr(exc)}})
        report["plants"][name] = info
    if not loaded:
        report["message"] = "the Kaggle files could not be used (see 'plants' for the reason)"
        return report

    # before: data exactly as given.  aligned: sensor and inverter clocks matched, original formula.
    # after: aligned + the two physical numbers of the formula fitted to the real plants.
    aligned = {n: score(df, DEFAULT_PARAMS.gamma, DEFAULT_PARAMS.heat_k) for n, df in loaded.items()}
    heat_k = fit_heat_k(loaded)
    heat_k = DEFAULT_PARAMS.heat_k if heat_k is None else heat_k
    gamma = fit_gamma(loaded, heat_k)
    fitted_ok = gamma is not None
    gamma = DEFAULT_PARAMS.gamma if gamma is None else gamma
    after = {n: score(df, gamma, heat_k) for n, df in loaded.items()}
    mean_before = _mean([s["nrmse_pct"] for s in before.values()])
    mean_aligned = _mean([s["nrmse_pct"] for s in aligned.values()])
    mean_after = _mean([s["nrmse_pct"] for s in after.values()])
    offsets = {n: report["plants"][n]["clock_offset_minutes"] for n in loaded}

    if not np.isfinite(mean_before):
        verdict, applied = "not_checked", False
        report["message"] = "the error could not be calculated from this data"
    elif mean_before <= tolerance:
        verdict, applied = "formula_ok", False
        report["message"] = (f"The formula matches real output (error {mean_before:.1f}% <= {tolerance:.1f}%). "
                             "Nothing was changed.")
    elif mean_aligned <= tolerance:
        verdict, applied = "formula_ok_after_alignment", False
        report["message"] = (f"The data's clocks were out of step (offset {offsets} minutes). Matching them, the "
                             f"formula error falls from {mean_before:.1f}% to {mean_aligned:.1f}% "
                             f"(limit {tolerance:.1f}%), so the formula itself is fine. Nothing was changed.")
    elif fitted_ok and mean_after < mean_aligned - 0.1:
        verdict, applied = "formula_fixed", True
        report["message"] = (f"The formula was off by {mean_aligned:.1f}%. After correcting it the error is "
                             f"{mean_after:.1f}%. The corrected numbers are saved.")
    else:
        verdict, applied = "not_improved", False
        report["message"] = (f"The formula error is {mean_aligned:.1f}% but fitting did not improve it, so the "
                             "formula was left unchanged. The remaining gap is most likely panel tilt/direction "
                             "or plant data quality, which a flat-panel formula cannot capture.")

    report.update({
        "status": "done", "verdict": verdict, "plants_checked": list(loaded),
        "clock_offset_minutes": offsets,
        "before": before, "aligned": aligned, "after": after,
        "mean_nrmse_before_pct": mean_before, "mean_nrmse_aligned_pct": mean_aligned,
        "mean_nrmse_after_pct": mean_after, "transfer_to_other_plant": transfer_check(loaded),
        "original_parameters": {"gamma": DEFAULT_PARAMS.gamma, "heat_k": DEFAULT_PARAMS.heat_k},
        "fitted_parameters": {"gamma": gamma, "heat_k": heat_k}, "calibration_applied": False,
        "note": ("Plant size and efficiency are NOT copied from India: only the physical shape "
                 "(temperature effect) is. Dust, shadow and wiring stay user-controlled. "
                 "A clock offset is a data fix only; it is not used in the Pakistani forecasts."),
    })
    if write:
        if applied:
            write_json_atomic(calibration_file, {
                "gamma": gamma, "heat_k": heat_k, "source": "kaggle", "fitted_on": list(loaded),
                "nrmse_before_pct": mean_aligned, "nrmse_after_pct": mean_after,
                "created_at": report["created_at"]})
            report["calibration_applied"] = True
        save_plot(loaded, gamma, heat_k, report_dir / "kaggle_validation.png")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=str(config.KAGGLE_DIR), help="folder with the Kaggle CSV files")
    parser.add_argument("--no-download", action="store_true", help="only use files already in the folder")
    parser.add_argument("--no-write", action="store_true", help="check only; do not save corrected numbers")
    args = parser.parse_args(argv)

    problem = ""
    if not find_plants(args.dir) and not args.no_download:
        if credentials_present():
            ok, problem = download(args.dir)
            problem = "" if ok else problem
        else:
            problem = SETUP_HELP
    report = run(args.dir, write=not args.no_write)
    if report["status"] == "skipped" and problem:
        report["message"] = problem
    try:
        write_json_atomic(config.REPORT_DIR / "kaggle_validation.json", report)
    except OSError as exc:
        log.warning("report_not_saved", extra={"ctx": {"error": repr(exc)}})

    print(report["message"])
    for name in report.get("plants_checked", []):
        line = f"  {name}: error {report['before'][name]['nrmse_pct']:.1f}%"
        lag = report["clock_offset_minutes"][name]
        if lag:
            line += f" -> {report['aligned'][name]['nrmse_pct']:.1f}% after matching the clocks ({lag:+d} min)"
        print(line + f" -> {report['after'][name]['nrmse_pct']:.1f}% after fitting")
    if report.get("calibration_applied"):
        print(f"  corrected formula saved to {config.CALIBRATION_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
