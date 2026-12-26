"""Consumes batches: validate -> estimate power -> mirror to files -> upsert."""
import json
import socket
import time
from datetime import datetime, timezone

import psycopg2
from prometheus_client import Counter, Histogram, start_http_server

from app import broker, db, storage
from app.config import MAX_ATTEMPTS, QUEUE
from app.logging_setup import get_logger
from app.power import pv_power_kw
from app.validation import validate

log = get_logger("worker")
BATCHES = Counter("solar_batches", "Batches handled", ["status"])
ROWS = Counter("solar_rows", "Rows stored")
REJECTED = Counter("solar_rejected_rows", "Rows quarantined")
SECONDS = Histogram("solar_batch_seconds", "Batch duration",
                    buckets=(.5, 1, 2, 3, 5, 8, 13, 21, 34, 60))


def process(message):
    started = datetime.now(timezone.utc)
    good, bad = validate(message["city"], message["rows"])
    if not good.empty:
        good["power_kw"] = pv_power_kw(good["ghi"], good["temp_c"])
        storage.mirror(good, message["batch_id"])   # files first: survives a DB outage
    with db.cursor() as cur:                        # one transaction
        if not good.empty:
            db.upsert_readings(cur, good, message["source"])
        if bad:
            db.insert_quarantine(cur, bad)
        db.log_batch(cur, message["run_id"], message["batch_id"],
                     socket.gethostname(), len(good), len(bad), started)
    return len(good), len(bad)


def on_message(channel, method, properties, body):
    attempts = (properties.headers or {}).get("x-attempts", 0) + 1
    try:
        with SECONDS.time():
            message = json.loads(body)
            good, bad = process(message)
    except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
        log.warning("db_unavailable", extra={"ctx": {"error": repr(exc)}})
        channel.connection.sleep(5)
        channel.basic_nack(method.delivery_tag, requeue=True)
        return
    except Exception as exc:
        log.exception("batch_failed", extra={"ctx": {"attempt": attempts, "error": repr(exc)}})
        if attempts >= MAX_ATTEMPTS:
            BATCHES.labels("dead").inc()
            channel.basic_nack(method.delivery_tag, requeue=False)   # -> DLQ
        else:
            BATCHES.labels("retry").inc()
            time.sleep(2 ** attempts)
            broker.publish(channel, body, attempts)
            channel.basic_ack(method.delivery_tag)
        return
    channel.basic_ack(method.delivery_tag)   # ack only after data is safe
    BATCHES.labels("ok").inc()
    ROWS.inc(good)
    REJECTED.inc(bad)
    log.info("batch_done", extra={"ctx": {
        "batch": message["batch_id"], "rows": good, "rejected": bad}})


def main():
    try:
        start_http_server(8000)
    except OSError as exc:   # port taken: lose the charts, never the data
        log.warning("metrics_server_not_started", extra={"ctx": {"error": repr(exc)}})
    while True:
        try:
            _, channel = broker.connect()
            channel.basic_qos(prefetch_count=1)
            channel.basic_consume(QUEUE, on_message)
            log.info("worker_ready")
            channel.start_consuming()
        except Exception as exc:
            log.warning("reconnecting", extra={"ctx": {"error": repr(exc)}})
            time.sleep(5)


if __name__ == "__main__":
    main()
