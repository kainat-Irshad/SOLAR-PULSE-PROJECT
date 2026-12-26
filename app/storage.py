"""Secondary storage tier: atomic Parquet + CSV files."""
import os
import uuid

import pandas as pd

from app.config import DATA_DIR


def atomic_write(df: pd.DataFrame, path):
    """Write to a temp file, then rename, so readers never see a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        if path.suffix == ".parquet":
            df.to_parquet(tmp, index=False)
        else:
            df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def mirror(df, batch_id):
    atomic_write(df, DATA_DIR / "processed" / f"{batch_id}.parquet")
    atomic_write(df, DATA_DIR / "processed" / f"{batch_id}.csv")
