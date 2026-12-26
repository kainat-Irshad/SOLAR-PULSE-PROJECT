"""Two-stage validation: Pydantic schema/range checks, then pvlib clear-sky physics."""
from datetime import datetime

import numpy as np
import pandas as pd
from pvlib.location import Location
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.config import CITIES


class Reading(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    city: str
    ts: datetime
    ghi: float = Field(ge=0, le=1400)
    temp_c: float = Field(ge=-30, le=60)
    wind_ms: float = Field(ge=0, le=75)

    @field_validator("city")
    @classmethod
    def known_city(cls, value):
        if value not in CITIES:
            raise ValueError("unknown city")
        return value


def clearsky_limit(city, times):
    """Highest believable GHI at each timestamp. Checks one hour either side
    because data providers label hourly averages differently."""
    lat, lon = CITIES[city]
    site = Location(lat, lon, tz="UTC")
    curves = []
    for offset in (-1, 0, 1):
        shifted = times + pd.Timedelta(hours=offset)
        curves.append(site.get_clearsky(shifted, model="haurwitz")["ghi"].to_numpy())
    return np.maximum.reduce(curves) * 1.25 + 100


def validate(city, rows):
    """Returns (good DataFrame, list of rejected rows)."""
    good, bad = [], []
    for row in rows:
        try:
            good.append(Reading(city=city, **row).model_dump())
        except (ValidationError, TypeError) as exc:
            if isinstance(exc, ValidationError):
                field = ".".join(str(p) for p in exc.errors()[0]["loc"])
                reason = f"schema:{field}"
            else:
                reason = "schema:malformed"
            bad.append({"city": city, "ts": str(row.get("ts")), "reason": reason,
                        "raw": {k: None if v != v else v for k, v in row.items()}})

    df = pd.DataFrame(good, columns=list(Reading.model_fields))
    if df.empty:
        return df, bad
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    impossible = df["ghi"].to_numpy() > clearsky_limit(city, pd.DatetimeIndex(df["ts"]))
    for rec in df[impossible].to_dict("records"):
        rec["ts"] = rec["ts"].isoformat()
        bad.append({"city": city, "ts": rec["ts"], "reason": "physics:above_clearsky", "raw": rec})
    df = df[~impossible].drop_duplicates("ts", keep="last").reset_index(drop=True)
    return df, bad
