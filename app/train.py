"""Train the date-only sunlight model:  docker compose run --rm trainer

Reads the cleaned history (data/processed/*.parquet written by the workers). If there is none yet it
falls back to the raw NASA CSVs in data/raw, validating them first, so it also works before the pipeline ran.
"""
import argparse

import pandas as pd

from app import config, model
from app.logging_setup import get_logger
from app.safety import write_json_atomic
from app.sources import read_cache
from app.validation import validate

log = get_logger("train")
COLUMNS = ["city", "ts", "ghi", "temp_c"]


def _from_processed():
    frames = []
    for path in sorted((config.DATA_DIR / "processed").glob("*.parquet")):
        try:
            frames.append(pd.read_parquet(path, columns=COLUMNS))
        except Exception as exc:   # a damaged file must not stop training
            log.warning("skip_unreadable_file", extra={"ctx": {"path": str(path), "error": repr(exc)}})
    return frames


def _from_raw():
    frames = []
    for city in config.CITIES:
        for year in config.YEARS:
            path = config.DATA_DIR / "raw" / f"{city}_{year}.csv"
            if not path.exists():
                continue
            try:
                good, _bad = validate(city, read_cache(path))
            except Exception as exc:
                log.warning("skip_unreadable_file", extra={"ctx": {"path": str(path), "error": repr(exc)}})
                continue
            if len(good):
                frames.append(good[COLUMNS])
    return frames


def load_history(source="auto"):
    frames = _from_processed() if source in ("auto", "processed") else []
    if not frames and source in ("auto", "raw"):
        frames = _from_raw()
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.drop_duplicates(["city", "ts"], keep="last")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["auto", "processed", "raw"], default="auto")
    parser.add_argument("--test-year", type=int, default=None, help="default: the last year in the data")
    parser.add_argument("--max-iter", type=int, default=150)
    args = parser.parse_args(argv)

    df = load_history(args.source)
    if df.empty:
        raise SystemExit("No history found. Run the ingestor first (see README), then run this again.")
    print(f"Training on {len(df):,} hourly rows, {df['city'].nunique()} cities.")
    bundle, report = model.train(df, max_iter=args.max_iter, test_year=args.test_year)
    model.save(bundle)
    write_json_atomic(config.MODEL_METRICS, {**report, "trained_at": bundle["trained_at"]})

    test = report["test"]
    if test:
        g = test["ghi_w_m2"]
        print(f"Test year {test['test_year']} (trained on {test['train_years']}), daytime only:")
        print(f"  sunlight error  model MAE {g['model']['mae']:.1f} W/m2   "
              f"seasonal average MAE {g['seasonal_average']['mae']:.1f} W/m2")
        print(f"  power error (5 kW system)  model {test['power_kw_for_5kw']['model']['mae']:.3f} kW   "
              f"seasonal average {test['power_kw_for_5kw']['seasonal_average']['mae']:.3f} kW")
        print(f"  10-90% range covers {100 * test['range_p10_p90_coverage']:.0f}% of real values (target about 80%)")
        print(f"  -> {test['verdict']}")
    else:
        print("Only one year of data, so there was no test year.")
    print(f"Model saved to {config.MODEL_FILE}")


if __name__ == "__main__":
    main()
