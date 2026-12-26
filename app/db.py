import json
from contextlib import contextmanager

import psycopg2
from psycopg2.extras import execute_values

from app.config import DATABASE_URL


@contextmanager
def cursor():
    conn = psycopg2.connect(DATABASE_URL, connect_timeout=5)
    try:
        with conn, conn.cursor() as cur:   # commits, or rolls back on error
            yield cur
    finally:
        conn.close()


UPSERT = """
INSERT INTO readings (city, ts, ghi, temp_c, wind_ms, power_kw, source) VALUES %s
ON CONFLICT (city, ts) DO UPDATE SET
    ghi = EXCLUDED.ghi, temp_c = EXCLUDED.temp_c, wind_ms = EXCLUDED.wind_ms,
    power_kw = EXCLUDED.power_kw, source = EXCLUDED.source, updated_at = now()
"""


def upsert_readings(cur, df, source):
    rows = [(r.city, r.ts.to_pydatetime(), float(r.ghi), float(r.temp_c),
             float(r.wind_ms), float(r.power_kw), source) for r in df.itertuples()]
    execute_values(cur, UPSERT, rows, page_size=2000)


def insert_quarantine(cur, bad):
    unique = {(b["city"], b["ts"], b["reason"]): json.dumps(b["raw"], default=str) for b in bad}
    execute_values(cur, "INSERT INTO quarantine (city, ts, reason, raw) VALUES %s "
                        "ON CONFLICT DO NOTHING",
                   [(*key, raw) for key, raw in unique.items()])


def log_batch(cur, run_id, batch_id, worker, good, bad, started):
    cur.execute(
        "INSERT INTO batch_log VALUES (%s,%s,%s,%s,%s,%s,clock_timestamp()) "
        "ON CONFLICT (run_id, batch_id) DO UPDATE SET worker=EXCLUDED.worker, "
        "started_at=EXCLUDED.started_at, finished_at=EXCLUDED.finished_at",
        (run_id, batch_id, worker, good, bad, started))
