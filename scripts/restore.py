"""Rebuild the readings table from the Parquet mirror (safe to re-run)."""
import pandas as pd

from app import db
from app.config import DATA_DIR


def main():
    files = sorted((DATA_DIR / "processed").glob("*.parquet"))
    for path in files:
        with db.cursor() as cur:
            db.upsert_readings(cur, pd.read_parquet(path), "parquet_restore")
        print("restored", path.name)
    print(f"{len(files)} files restored")


if __name__ == "__main__":
    main()
