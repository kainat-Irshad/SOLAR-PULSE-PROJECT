"""Live status of every part, for the dashboard. A check that fails is reported, never raised."""
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pika

from app import config, db

PROM = os.getenv("PROMETHEUS_URL", "http://prometheus:9090")
GRAFANA = os.getenv("GRAFANA_URL", "http://grafana:3000")


def get(url):
    with urllib.request.urlopen(url, timeout=4) as r:
        return r.read()


def database():
    with db.cursor() as cur:
        cur.execute("SELECT count(*) FROM readings")
        return f"{cur.fetchone()[0]:,} rows stored"


def queue():
    params = pika.URLParameters(config.RABBITMQ_URL)
    params.socket_timeout = params.blocked_connection_timeout = 4
    conn = pika.BlockingConnection(params)
    try:
        ch = conn.channel()
        q = ch.queue_declare(config.QUEUE, passive=True).method
        dead = ch.queue_declare(config.DLQ, passive=True).method.message_count
        return f"{q.consumer_count} workers connected, {q.message_count} batches waiting, {dead} failed"
    finally:
        conn.close()


def prometheus():
    result = json.loads(get(f"{PROM}/api/v1/query?query=up"))["data"]["result"]
    up = sum(r["value"][1] == "1" for r in result)
    return f"{up} of {len(result)} targets up"


def grafana():
    return "database " + json.loads(get(f"{GRAFANA}/api/health"))["database"]


def nasa():
    get("https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=T2M&community=RE"
        "&latitude=31.5&longitude=74.3&start=20250101&end=20250101&format=JSON")
    return "answering"


def open_meteo():
    get("https://api.open-meteo.com/v1/forecast?latitude=31.5&longitude=74.3&hourly=temperature_2m&forecast_days=1")
    return "answering"


CHECKS = {"Database": database, "RabbitMQ and workers": queue, "Prometheus": prometheus,
          "Grafana": grafana, "NASA POWER": nasa, "Open-Meteo": open_meteo}


def run(check):
    try:
        return {"ok": True, "detail": check()}
    except Exception as exc:
        return {"ok": False, "detail": f"not reachable ({type(exc).__name__})"}


def status():
    with ThreadPoolExecutor(len(CHECKS)) as pool:
        return dict(zip(CHECKS, pool.map(run, CHECKS.values())))
