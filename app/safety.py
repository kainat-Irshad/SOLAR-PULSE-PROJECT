"""Small helpers so a bad number or a bad file never crashes the pipeline."""
import json
import math
import os
import uuid
from pathlib import Path

import numpy as np


def finite_float(value, default=None):
    """float(value), or `default` if it is missing, text, NaN or infinite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def clamp(value, low, high, default):
    """Force a user-supplied number into [low, high]; unusable input becomes `default`."""
    number = finite_float(value, None)
    if number is None:
        number = default
    return min(max(number, low), high)


def read_json(path):
    """Dict from a JSON file, or None if the file is missing, empty or damaged."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None   # NaN/inf are not valid JSON
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json_atomic(path, data):
    """Write to a temp file then rename, so readers never see a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(_clean(data), indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
