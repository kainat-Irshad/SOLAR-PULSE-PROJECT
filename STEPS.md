# SolarPulse: Docker, RabbitMQ, Prometheus, Grafana (manual)

Saari commands PowerShell mein, `solarpulse-manual` folder ke andar chalayein. Har step ke baad `docker ps` check karein.
Error aaye to `docker logs <naam>`.

## 0. Purane containers hatayein
    docker compose -p solarpulse down
    docker rm -f postgres rabbitmq pushgateway worker1 worker2 api prometheus grafana
"No such container" wale messages theek hain.

## 1. Docker: files khud likhein
`Dockerfile` aur `.dockerignore` khud type karein (answer-key se milayein).

- `FROM`: base image (Python 3.12)
- `WORKDIR`: container ke andar ka folder
- `COPY requirements.txt` pehle: libraries cache ho jati hain
- `RUN`: build ke waqt chalta hai
- `.dockerignore`: `data/*`, `__pycache__`, `.env` image mein nahi jate

Phir:

    docker build -t solarpulse .
    docker network create sp

## 2. PostgreSQL
    docker run -d --name postgres --network sp -e POSTGRES_USER=solar -e POSTGRES_PASSWORD=solarpulse -e POSTGRES_DB=solar -v sp_manual_pg:/var/lib/postgresql/data -v "${PWD}/db/init.sql:/docker-entrypoint-initdb.d/init.sql:ro" postgres:16

## 3. RabbitMQ
    docker run -d --name rabbitmq --hostname rabbitmq --network sp -p 15672:15672 rabbitmq:3.13-management
30 second rukein, phir http://localhost:15672 (guest / guest).

## 4. Pushgateway, workers, API
    docker run -d --name pushgateway --network sp prom/pushgateway:v1.10.0
    docker run -d --name worker1 --network sp --network-alias worker --env-file app.env -v "${PWD}/data:/srv/data" solarpulse python -m app.worker
    docker run -d --name worker2 --network sp --network-alias worker --env-file app.env -v "${PWD}/data:/srv/data" solarpulse python -m app.worker
    docker run -d --name api --network sp -p 8080:8080 --env-file app.env -v "${PWD}/data:/srv/data" solarpulse uvicorn app.api:app --host 0.0.0.0 --port 8080
`--network-alias worker` se Prometheus ko dono workers aik hi naam se milte hain.

RabbitMQ UI > Queues mein `solar.batches` aur `solar.dead` nazar aani chahiye.

## 5. Data bhejein
    docker run --rm --network sp --env-file app.env -v "${PWD}/data:/srv/data" solarpulse python -m app.ingestor --use-cache
    docker run --rm --network sp --env-file app.env -v "${PWD}/data:/srv/data" solarpulse python -m app.train
    docker exec postgres psql -U solar -d solar -c "select count(*) from readings;"
Phir http://localhost:8080/docs

## 6. Prometheus
`monitoring/prometheus.yml` khud banayein. Aik aik job add karein: worker, api, rabbitmq, pushgateway.

    docker run -d --name prometheus --network sp -p 9090:9090 -v "${PWD}/monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro" prom/prometheus:v2.54.1
http://localhost:9090/targets par sab `UP` hone chahiye (worker ke 2).
File badalne ke baad: `docker restart prometheus`

## 7. Grafana (haath se)
    docker run -d --name grafana --network sp -p 3000:3000 -e GF_SECURITY_ADMIN_PASSWORD=admin grafana/grafana:11.2.0
http://localhost:3000 (admin / admin)

1. Connections > Data sources > Prometheus, URL `http://prometheus:9090`, Save & test.
2. New dashboard, ye panels banayein:
   - Queue depth: `rabbitmq_queue_messages{queue="solar.batches"}`
   - Healthy workers: `sum(up{job="worker"}) or vector(0)`
   - Rows per second: `sum(rate(solar_rows_total[1m]))`
   - p95 time: `histogram_quantile(0.95, sum by (le) (rate(solar_batch_seconds_bucket[5m])))`
   - Dead-letter: `rabbitmq_queue_messages{queue="solar.dead"}`
3. Alert rules > New: dead-letter value 0 se upar ho to fire.

## 8. Grafana dashboard startup par load ho
`answer-key/monitoring/grafana` ko `monitoring/grafana` mein copy karein aur teeno provisioning files parhein (datasource, dashboard, alerts).

    docker rm -f grafana
    docker run -d --name grafana --network sp -p 3000:3000 -e GF_SECURITY_ADMIN_PASSWORD=admin -v "${PWD}/monitoring/grafana/provisioning:/etc/grafana/provisioning:ro" -v "${PWD}/monitoring/grafana/dashboards:/var/lib/grafana/dashboards:ro" grafana/grafana:11.2.0

## 9. Viva demo
- Queue: `docker stop worker1 worker2`, step 5 ka ingestor chalayein, queue mein messages dekhein, phir `docker start worker1 worker2`.
- Crash: processing ke dauran `docker kill worker1`. Unfinished message wapas queue mein jata hai. Dobara: `docker start worker1`.
- Duplicate: ingestor do baar chalayein, `select count(*)` same rehna chahiye.

## 10. Aakhir mein compose
Step 0 wali `docker rm` command chalayein. `docker-compose.yml` khud likhein: har `docker run` aik service hai
(`-p` = ports, `-e` = environment, `-v` = volumes, aakhri command = command). Phir `docker compose up -d --build`.
