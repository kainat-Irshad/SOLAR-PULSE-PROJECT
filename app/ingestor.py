"""Fetches data and publishes one message per city-year, then exits."""
import argparse
import json
import uuid

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from app import broker, sources
from app.config import CITIES, PUSHGATEWAY_URL, YEARS
from app.logging_setup import get_logger

log = get_logger("ingestor")


def push_metrics(published, failed):
    if not PUSHGATEWAY_URL:
        return
    registry = CollectorRegistry()
    Gauge("solar_batches_published", "Batches published in last run", registry=registry).set(published)
    Gauge("solar_batches_unfetched", "Batches with no data source", registry=registry).set(failed)
    errors = Gauge("solar_api_failures", "API failures in last run", ["source"], registry=registry)
    for name in sources.BREAKERS:
        errors.labels(name).set(sources.failures[name])
    try:
        push_to_gateway(PUSHGATEWAY_URL, job="ingestor", registry=registry)
    except OSError as exc:
        log.warning("metrics_push_failed", extra={"ctx": {"error": repr(exc)}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cities", nargs="+", default=list(CITIES), choices=list(CITIES))
    parser.add_argument("--years", nargs="+", type=int, default=list(YEARS))
    parser.add_argument("--use-cache", action="store_true", help="prefer saved raw CSVs")
    parser.add_argument("--run-id", default=uuid.uuid4().hex[:8])
    args = parser.parse_args()

    connection, channel = broker.connect()
    published = failed = 0
    for city in args.cities:
        for year in args.years:
            batch_id = f"{city}_{year}"
            try:
                rows, source = sources.fetch_history(city, year, args.use_cache)
            except RuntimeError as exc:
                failed += 1
                log.error("batch_unfetched", extra={"ctx": {"batch": batch_id, "error": str(exc)}})
                continue
            broker.publish(channel, json.dumps({
                "run_id": args.run_id, "batch_id": batch_id, "city": city,
                "source": source, "rows": rows}).encode())
            connection.process_data_events()
            published += 1
            log.info("batch_published", extra={"ctx": {"batch": batch_id, "source": source}})
    connection.close()
    push_metrics(published, failed)
    log.info("ingestion_done", extra={"ctx": {
        "run_id": args.run_id, "published": published, "failed": failed}})
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
