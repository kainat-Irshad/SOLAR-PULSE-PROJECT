"""Fault tolerance: what the worker does when processing works, fails once, or keeps failing."""
from contextlib import contextmanager

import pandas as pd
import pytest

from app import storage, worker
from app.config import MAX_ATTEMPTS
from tests.helpers import synthetic_history


def message(rows):
    return {"city": "Lahore", "rows": rows, "batch_id": "Lahore_2023", "run_id": "run1", "source": "nasa_power"}


def rows_with_garbage():
    df = synthetic_history(years=(2023,)).iloc[:72].copy()
    df["ts"] = df["ts"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    df["wind_ms"] = 2.0
    rows = df[["ts", "ghi", "temp_c", "wind_ms"]].to_dict("records")
    rows[10]["ghi"] = -999                       # NASA's 'missing' marker
    rows[11]["temp_c"] = float("nan")
    rows[12]["ghi"] = 99999                      # impossible sunlight
    return rows


@pytest.fixture
def fake_store(monkeypatch, tmp_path):
    calls = {"upsert": [], "quarantine": [], "log": 0}

    @contextmanager
    def cursor():
        yield object()
    monkeypatch.setattr(worker.db, "cursor", cursor)
    monkeypatch.setattr(worker.db, "upsert_readings", lambda cur, df, source: calls["upsert"].append(df.copy()))
    monkeypatch.setattr(worker.db, "insert_quarantine", lambda cur, bad: calls["quarantine"].append(bad))
    monkeypatch.setattr(worker.db, "log_batch", lambda *a, **k: calls.__setitem__("log", calls["log"] + 1))
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    calls["dir"] = tmp_path
    return calls


def test_batch_with_dangerous_values_is_processed_not_crashed(fake_store):
    good, bad = worker.process(message(rows_with_garbage()))
    assert good == 69 and bad == 3                                  # 72 rows: 3 rejected, 69 kept
    saved = fake_store["upsert"][0]
    assert (saved["power_kw"] >= 0).all() and saved["power_kw"].notna().all()
    assert {b["reason"] for b in fake_store["quarantine"][0]}       # the reasons are recorded
    assert (fake_store["dir"] / "processed" / "Lahore_2023.parquet").exists()   # files saved first


def test_processing_the_same_batch_twice_gives_the_same_files(fake_store):
    msg = message(rows_with_garbage())
    worker.process(msg)
    first = pd.read_parquet(fake_store["dir"] / "processed" / "Lahore_2023.parquet")
    worker.process(msg)
    second = pd.read_parquet(fake_store["dir"] / "processed" / "Lahore_2023.parquet")
    pd.testing.assert_frame_equal(first, second)


class FakeChannel:
    def __init__(self):
        self.events = []

    def basic_ack(self, tag):
        self.events.append("ack")

    def basic_nack(self, tag, requeue):
        self.events.append(("nack", requeue))


class Method:
    delivery_tag = 1


class Props:
    def __init__(self, attempts=0):
        self.headers = {"x-attempts": attempts} if attempts else None


@pytest.fixture
def instant(monkeypatch):
    monkeypatch.setattr(worker.time, "sleep", lambda s: None)
    published = []
    monkeypatch.setattr(worker.broker, "publish", lambda ch, body, attempts: published.append(attempts))
    return published


def test_message_is_acknowledged_only_after_it_is_saved(monkeypatch, instant):
    order = []
    monkeypatch.setattr(worker, "process", lambda m: order.append("saved") or (5, 0))
    channel = FakeChannel()
    channel.basic_ack = lambda tag: order.append("ack")
    worker.on_message(channel, Method(), Props(), b'{"batch_id": "x"}')
    assert order == ["saved", "ack"]


def test_a_crash_before_saving_never_acknowledges(monkeypatch, instant):
    """If the worker dies here, RabbitMQ re-delivers the message to another worker."""
    def crash(message):
        raise KeyboardInterrupt            # simulates the container being killed mid-batch
    monkeypatch.setattr(worker, "process", crash)
    channel = FakeChannel()
    with pytest.raises(KeyboardInterrupt):
        worker.on_message(channel, Method(), Props(), b"{}")
    assert channel.events == []            # nothing acknowledged -> message is not lost


def test_failed_batch_is_retried_then_sent_to_the_dead_letter_queue(monkeypatch, instant):
    monkeypatch.setattr(worker, "process", lambda m: (_ for _ in ()).throw(RuntimeError("database down")))
    channel = FakeChannel()
    worker.on_message(channel, Method(), Props(attempts=0), b"{}")
    assert instant == [1] and channel.events == ["ack"]            # retried (re-queued with attempt 1)
    channel = FakeChannel()
    worker.on_message(channel, Method(), Props(attempts=MAX_ATTEMPTS - 1), b"{}")
    assert channel.events == [("nack", False)]                     # given up -> solar.dead queue


def test_a_busy_metrics_port_does_not_stop_the_worker(monkeypatch):
    """Observability must never take processing down with it."""
    def busy(port):
        raise OSError(98, "Address already in use")

    class StopLoop(BaseException):  # not swallowed by the worker retry loop
        pass

    def stop(*args, **kwargs):
        raise StopLoop                      # reached only if the worker carried on past the metrics error
    monkeypatch.setattr(worker, "start_http_server", busy)
    monkeypatch.setattr(worker.broker, "connect", stop)
    with pytest.raises(StopLoop):
        worker.main()
