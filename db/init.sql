CREATE TABLE IF NOT EXISTS readings (
    city        TEXT NOT NULL,
    ts          TIMESTAMPTZ NOT NULL,
    ghi         DOUBLE PRECISION NOT NULL,
    temp_c      DOUBLE PRECISION NOT NULL,
    wind_ms     DOUBLE PRECISION NOT NULL,
    power_kw    DOUBLE PRECISION NOT NULL,
    source      TEXT NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (city, ts)              -- idempotency key
);

CREATE TABLE IF NOT EXISTS quarantine (
    city        TEXT NOT NULL,
    ts          TEXT NOT NULL,
    reason      TEXT NOT NULL,
    raw         JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (city, ts, reason)
);

CREATE TABLE IF NOT EXISTS batch_log (
    run_id      TEXT NOT NULL,
    batch_id    TEXT NOT NULL,
    worker      TEXT NOT NULL,
    good_rows   INTEGER NOT NULL,
    bad_rows    INTEGER NOT NULL,
    started_at  TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (run_id, batch_id)
);
