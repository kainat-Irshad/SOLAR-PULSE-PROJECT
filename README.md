# SolarPulse
Scalable, fault-tolerant, observable solar power estimates for 10 Pakistani cities.
Programming for AI. Team: Zaib un Nisa (2025-AI-67), Kainat Irshad (2025-AI-13).

    NASA POWER (5 years) -> Ingestor -> RabbitMQ -> Workers (x2, scalable) -> PostgreSQL + Parquet/CSV
                                                                                  |
        Trainer: learns sunlight from the date <----------------------------------+
                                                                                  v
    Open-Meteo (next 7 days) ---------------------------------------------->  FastAPI  -> power in kW
                                                                                  ^
    Kaggle real plant data -> Validator: checks the formula, fixes it if wrong ---+  (data/calibration.json)

    Everything is watched by Prometheus + Grafana.

## What it does
1. **NASA POWER** gives 5 years (2021-2025) of hourly sunlight, temperature and wind for 10 cities.
2. A **model learns sunlight from the date** (day of year + hour + city) on those years and predicts any future date.
   It is tested honestly: learn from 4 years, test on the 5th.
3. **Open-Meteo** gives a real weather forecast for the next **7 days**.
4. A **formula** turns sunlight + temperature into power (kW). **You set the losses** from dust, shadow and wiring.
5. **Kaggle** real plant output is used to check the formula. If it is wrong, it is corrected automatically.

## Run (needs Docker Desktop and internet)
*No Docker on your computer? Read **RUN_ONLINE.md**: it explains how to run everything free in your browser (GitHub Codespaces) or without Docker.*

    docker compose up -d --build            # database, RabbitMQ, 2 workers, API, Prometheus, Grafana
    docker compose run --rm ingestor        # downloads 50 batches from NASA (first time)
    #   no internet? the raw files are already in data/raw, so use:
    #   docker compose run --rm ingestor python -m app.ingestor --use-cache
    docker compose run --rm trainer         # learns sunlight from the date (about 1 minute)
    docker compose run --rm validator       # Kaggle check (needs the Kaggle key, see below)

| Service    | Address                                          | Login          |
|------------|--------------------------------------------------|----------------|
| API docs   | http://localhost:8080/docs (set the losses here) |                |
| Grafana    | http://localhost:3000 (dashboard "SolarPulse")   | admin / admin  |
| RabbitMQ   | http://localhost:15672                           | guest / guest  |
| Prometheus | http://localhost:9090                            |                |

## WHERE TO PUT YOUR KAGGLE KEY
Open the file **`.env`** (in the main folder) and replace the two `INSERT_...` lines:

    KAGGLE_USERNAME=INSERT_YOUR_KAGGLE_USERNAME_HERE      <- your Kaggle username
    KAGGLE_KEY=INSERT_YOUR_KAGGLE_KEY_HERE                <- your Kaggle API key

Kaggle's newer single token also works: put it in `KAGGLE_API_TOKEN=` and leave the other two lines alone.
Create the key at https://www.kaggle.com/settings -> API. That is the **only** place you need to change.

**No key?** Download the 4 CSV files from
https://www.kaggle.com/datasets/anikannal/solar-power-generation-data, copy them into `data/kaggle/`,
and run `docker compose run --rm validator`. If there is no key and no files, the check says so and stops
politely. Everything else in the project works without it.

## Use the API
    curl "localhost:8080/forecast/Lahore?days=10"
    curl "localhost:8080/forecast/Lahore?days=7&dust_pct=8&shadow_pct=5&wiring_pct=2&capacity_kw=10"
    curl "localhost:8080/history/Karachi?limit=24"
    curl  localhost:8080/formula       # the formula in use, and whether Kaggle corrected it
    curl  localhost:8080/model        # how good the sunlight model was on the test year

| Parameter    | Meaning                         | Allowed | Default |
|--------------|---------------------------------|---------|---------|
| `days`       | forecast length                 | 1-30    | 7       |
| `capacity_kw`| size of the solar system        | >0-100000 | 5     |
| `dust_pct`   | power lost to dust              | 0-90    | 3       |
| `shadow_pct` | power lost to shadow            | 0-90    | 0       |
| `wiring_pct` | power lost in wiring            | 0-90    | 2       |

Defaults can be changed in `.env`. Losses multiply: `(1-dust) x (1-shadow) x (1-wiring)`.
Each forecast hour says where it came from (`source`). Hours from the trained model also give a likely
range (`power_low_kw` .. `power_high_kw`, the 10th to 90th percentile).

## The five qualities (viva cards)
| Quality | What it means | How it is done here |
|---|---|---|
| **Scaling** | More workers, more batches per minute | `worker` has `replicas: 2` in Docker Compose (`--scale worker=4` for more); RabbitMQ shares the batches between them |
| **Fault tolerance** | A crash loses no data | Manual acks: a batch is acknowledged only after it is saved, so RabbitMQ re-delivers unfinished ones. `restart: unless-stopped` brings crashed containers back. Failed batches retry 3 times, then go to `solar.dead` |
| **Idempotency** | Same batch twice, same result | PostgreSQL primary key `(city, ts)` + `INSERT ... ON CONFLICT DO UPDATE` (the `source` is stored in its own column) |
| **Decoupling** | Stages don't wait for each other | RabbitMQ queue + the staging volume `data/raw` and `data/processed` sit between stages, so each can pause independently |
| **Observability** | You can see what is happening | Workers and API expose `/metrics`, Prometheus collects, Grafana charts and alerts (queue, workers, rejected rows, forecast sources) |

### Demos (one per quality)
1. **Scaling:** `python scripts/benchmark.py` -> `data/benchmark.png`.
2. **Failover:** `docker compose run --rm --no-deps -e HTTPS_PROXY=http://127.0.0.1:1 ingestor` blocks both
   weather APIs: you see retries, the circuit opening and the CSV cache taking over.
3. **Idempotency:** note `curl localhost:8080/stats`, run the ingestor again with `--use-cache`, count is unchanged.
4. **Decoupling:** `docker compose stop worker`, run the ingestor, watch the queue fill, `docker compose start worker`.
5. **Observability:** open Grafana; logs with `docker compose logs -f worker`.

## The formula and the Kaggle check
    cell temperature = air temperature + sunlight/800 x heat_k
    power (kW) = capacity x sunlight/1000 x (1 + gamma x (cell temperature - 25))
                 x base efficiency x (1-dust) x (1-shadow) x (1-wiring)

Start values: gamma = -0.004 per degree, heat_k = 25, base efficiency = 0.84 (inverter and other fixed losses).
`python -m app.kaggle_check` (the `validator` service):
0. first looks for a **clock offset** between each plant's weather sensor and its inverters (tried in 15-minute steps, -1 h to +3 h) and matches them if that clearly helps, because mismatched clocks make a good formula look bad;
1. compares the formula with the **real AC power** of two plants (plant size is unknown, so one scale number per plant is allowed; the shape over sunlight and temperature must match);
2. if the error is still above 10% (`KAGGLE_ACCEPT_NRMSE_PCT`), it fits gamma and heat_k (heat_k from the measured module temperature) and saves them to `data/calibration.json`;
3. the workers and the API read that file automatically, so the corrected formula is used everywhere;
4. it also fits on one plant and tests on the other, to show the fix works at a different site.

Output: `data/reports/kaggle_validation.json` and `kaggle_validation.png`.
Only the physical shape is copied from India. Plant size and efficiency are **not** (dust, shadow, wiring stay yours).

## What to expect from the sunlight model (real result on this project's data)
Learned from 2021-2024, tested on 2025, daytime only, all 10 cities:

| | Sunlight error (MAE) | Power error, 5 kW system |
|---|---|---|
| Date-only model | 67.9 W/m2 | 0.232 kW |
| Plain seasonal average | 65.8 W/m2 | 0.225 kW |

The model is about the same as the seasonal average. That is expected: with only a date as input it knows
the **typical** sunlight for that time of year, not tomorrow's clouds. That is why the first 7 days use the
real Open-Meteo weather forecast. The model adds a likely range (the 10-90% range covered 80% of real values)
and a temperature estimate. The trainer prints this comparison every time, so the result is always honest.

## What happens when something breaks
| Problem | What the project does |
|---|---|
| NASA POWER is down | retries (1s, 2s, 4s), circuit breaker, then Open-Meteo Archive, then the cached CSV |
| Open-Meteo forecast is down or slow | gives up after 15 s, uses the trained date model for those hours |
| Trained model missing, damaged or wrong version | uses the seasonal average from the database |
| Database down | `/health` says 503; forecasts still work; workers save files first and retry the database |
| Every forecast source down | clear `503` message, no crash |
| Provider sends -999, NaN, 99999 or nonsense | those rows are rejected (and recorded in `quarantine`), the rest is used |
| User sends `dust_pct=nan`, `capacity_kw=-5`, `days=999`, a fake city, SQL text | rejected with a clear 422 / 404 message |
| Power function gets NaN, infinity, negative or text | treated as 0 sunlight / 25 degrees, clipped to physical limits, never crashes |
| `calibration.json` damaged or silly values | ignored; the start values are used |
| Kaggle key missing / wrong / no internet / broken CSV | the check explains what to do and exits cleanly; nothing else is affected |
| A worker is killed mid-batch | the message was not acknowledged, so another worker gets it |
| Any unexpected bug in the API | clean JSON 500 message, error logged, server keeps running |

## Other commands
    docker compose run --rm --no-deps api pytest -q          # 100+ tests
    docker compose run --rm --no-deps api python -m app.eda  # EDA charts in data/reports
    docker compose run --rm api python -m scripts.restore    # rebuild DB from Parquet

## Alerts
Three Grafana alert rules are preloaded. To receive them, open Alerting > Contact points,
add Telegram (bot token + chat ID) or Email (needs SMTP settings), and set it in the notification policy.

## Honest limits
- Power is an **estimate** for a reference system with flat panels (no tilt). It is not measured plant output.
- Kaggle data is from two plants in India (34 days). It checks the formula's shape, it is not Pakistani data.
- Open-Meteo is the best free forecast, not a perfect one; accuracy drops after the first few days.
- Islamabad and Rawalpindi are only ~13 km apart and the weather sources return the same grid cell, so their data is identical.
