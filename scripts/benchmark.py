"""Run on the host: times all 50 batches with 1, 2 and 4 workers.
Needs matplotlib, and raw data already cached (run the ingestor once first)."""
import subprocess
import time
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BATCHES = 50


def compose(*args):
    return subprocess.run(["docker", "compose", *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def sql(query):
    return compose("exec", "-T", "postgres", "psql", "-U", "solar", "-d", "solar", "-tAc", query)


def run(workers):
    run_id = uuid.uuid4().hex[:8]; print(f"Running with {workers} worker(s)...", flush=True)
    compose("stop", "worker")
    sql("TRUNCATE readings, quarantine")          # same starting state each time
    compose("run", "--rm", "ingestor", "python", "-m", "app.ingestor",
            "--use-cache", "--run-id", run_id)    # queue fills while workers are down
    compose("up", "-d", "--scale", f"worker={workers}", "worker")
    deadline = time.time() + 1800
    while int(sql(f"SELECT count(*) FROM batch_log WHERE run_id='{run_id}'")) < BATCHES:
        if time.time() > deadline:
            raise SystemExit("Timed out: check `docker compose logs worker` and the DLQ")
        time.sleep(2)
    return float(sql("SELECT EXTRACT(EPOCH FROM max(finished_at)-min(started_at)) "
                     f"FROM batch_log WHERE run_id='{run_id}'"))


def main():
    counts = [1, 2, 4]
    seconds = [run(n) for n in counts]
    speedup = [seconds[0] / s for s in seconds]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.bar([str(n) for n in counts], seconds)
    a.set(title="Time for 50 batches", xlabel="Workers", ylabel="Seconds")
    b.plot(counts, speedup, "o-", label="Measured")
    b.plot(counts, counts, "--", label="Ideal")
    b.set(title="Speed-up", xlabel="Workers")
    b.legend()
    fig.tight_layout()
    fig.savefig("data/benchmark.png", dpi=150)
    for n, s, x in zip(counts, seconds, speedup):
        print(f"workers={n}  time={s:.1f}s  speedup={x:.2f}x")


if __name__ == "__main__":
    main()
