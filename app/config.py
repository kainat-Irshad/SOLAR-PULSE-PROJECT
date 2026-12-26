import os
from pathlib import Path


def env_float(name, default, low, high):
    """Read a number from the environment. A missing, broken or out-of-range value is made safe."""
    try:
        value = float(os.getenv(name, default))
    except (TypeError, ValueError):
        return float(default)
    if value != value or value in (float("inf"), float("-inf")):
        return float(default)
    return min(max(value, low), high)


DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://solar:solarpulse@localhost:5432/solar")
RABBITMQ_URL = os.getenv("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/%2F")
PUSHGATEWAY_URL = os.getenv("PUSHGATEWAY_URL", "")
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))

QUEUE = "solar.batches"
DLX = "solar.dlx"
DLQ = "solar.dead"
MAX_ATTEMPTS = 3

# name: (latitude, longitude)
CITIES = {
    "Lahore": (31.5204, 74.3587), "Karachi": (24.8607, 67.0011),
    "Islamabad": (33.6844, 73.0479), "Rawalpindi": (33.5651, 73.0169),
    "Faisalabad": (31.4504, 73.1350), "Multan": (30.1575, 71.5249),
    "Peshawar": (34.0151, 71.5249), "Quetta": (30.1798, 66.9750),
    "Hyderabad": (25.3960, 68.3578), "Bahawalpur": (29.3956, 71.6836),
}
YEARS = range(2021, 2026)   # 10 cities x 5 years = 50 batches

# ---- Physical limits used by every safety check -------------------------------------------
GHI_MAX = 1400.0                 # W/m2, above this a reading is impossible
TEMP_MIN, TEMP_MAX = -30.0, 60.0  # deg C

# ---- Reference PV system (formula in power.py) ---------------------------------------------
CAPACITY_KW = env_float("CAPACITY_KW", 5.0, 0.1, 100000.0)
BASE_EFFICIENCY = 0.84   # inverter, mismatch and other fixed losses (dust/shadow/wiring are separate)
TEMP_COEFF = -0.004      # power change per deg C of cell temperature above 25
NOCT = 45.0
HEAT_K = NOCT - 20.0     # cell is about 25 deg C hotter than the air at 800 W/m2

# Losses the USER controls (percent). Defaults come from .env, every API call can override them.
MAX_LOSS_PCT = 90.0
DEFAULT_LOSSES_PCT = {
    "dust": env_float("DUST_LOSS_PCT", 3.0, 0.0, MAX_LOSS_PCT),
    "shadow": env_float("SHADOW_LOSS_PCT", 0.0, 0.0, MAX_LOSS_PCT),
    "wiring": env_float("WIRING_LOSS_PCT", 2.0, 0.0, MAX_LOSS_PCT),
}

# A corrected formula must stay physically sensible, otherwise it is ignored.
GAMMA_BOUNDS = (-0.006, -0.002)
K_BOUNDS = (10.0, 40.0)

# ---- Forecast -------------------------------------------------------------------------------
FORECAST_API_DAYS = 7    # days taken from the Open-Meteo weather forecast

# ---- Files written by the trainer / Kaggle check --------------------------------------------
MODEL_DIR = DATA_DIR / "model"
MODEL_FILE = MODEL_DIR / "sunlight_model.joblib"
MODEL_METRICS = MODEL_DIR / "metrics.json"
CALIBRATION_FILE = DATA_DIR / "calibration.json"
KAGGLE_DIR = DATA_DIR / "kaggle"
REPORT_DIR = DATA_DIR / "reports"

# ---- Kaggle check ---------------------------------------------------------------------------
KAGGLE_DATASET = "anikannal/solar-power-generation-data"
KAGGLE_ACCEPT_NRMSE_PCT = env_float("KAGGLE_ACCEPT_NRMSE_PCT", 10.0, 0.5, 100.0)
