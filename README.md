# SolarPulse
## Scalable, Fault-Tolerant and Observable Solar Power Estimation System

SolarPulse is a solar power estimation system designed for 10 cities of Pakistan. It collects historical weather data, processes it through distributed workers, uses machine learning to estimate sunlight, and predicts solar power generation using weather forecasts.

**Course:** Programming for AI

**Team Members:**
- Kainat Irshad (2025-AI-13)
- Zaib un Nisa (2025-AI-67)

---

# 1. Team Contributions

The project was developed collaboratively. The following responsibilities describe the main contributions of each team member.

### Kainat Irshad (2025-AI-13)
**System Infrastructure, Distributed Processing and Monitoring**

- Docker and Docker Compose configuration.
- Container management and service integration.
- RabbitMQ message queue setup and management.
- Worker configuration and horizontal scaling.
- PostgreSQL database infrastructure.
- Data storage pipeline and service coordination.
- Prometheus monitoring and metrics collection.
- Grafana dashboard configuration.
- Queue and worker monitoring.
- Fault tolerance, worker recovery and failure demonstrations.
- Testing system scaling and distributed processing.

### Zaib un Nisa (2025-AI-67)
**Data Engineering, Machine Learning and Application Development**

- NASA POWER API integration.
- Open-Meteo API integration.
- Historical and forecast weather data collection.
- Data preprocessing and validation.
- Machine learning model development and training.
- Model evaluation and performance comparison.
- Solar power calculation formula.
- Kaggle dataset integration and formula validation.
- Automatic formula calibration.
- FastAPI development and forecast endpoints.
- Frontend development and API integration.

### Joint Responsibilities

Both members contributed to understanding the complete system architecture, project integration, testing, documentation and presentation.

**Complete Data Flow:**

Ingestor → RabbitMQ → Workers → PostgreSQL / Parquet → FastAPI → Frontend

---

# 2. Project Introduction

SolarPulse is a scalable solar power estimation system that estimates how much electricity a solar installation can generate.

The system uses historical weather information from NASA POWER and upcoming weather forecasts from Open-Meteo.

Machine learning is used to learn sunlight patterns from historical data. A solar power formula then converts sunlight and temperature into estimated electrical power in kilowatts (kW).

The system also uses Docker, RabbitMQ, PostgreSQL, Prometheus and Grafana to provide distributed processing, reliable data storage and monitoring.

# 3. Project Objectives

The main objectives are:

1. Collect historical weather data for 10 Pakistani cities.
2. Collect upcoming weather forecasts.
3. Process large datasets using multiple workers.
4. Train a machine learning model to estimate sunlight.
5. Calculate estimated solar power generation.
6. Validate the power calculation formula using real solar plant data.
7. Provide solar power forecasts through an API and frontend.
8. Build a scalable and fault-tolerant system.
9. Monitor system performance using Grafana and Prometheus.

# 4. System Architecture

The project follows a distributed processing architecture.

```text
             NASA POWER API
                    |
                    v
                 Ingestor
                    |
                    v
                RabbitMQ
                    |
             +------+------+
             |             |
             v             v
          Worker 1       Worker 2
             |             |
             +------+------+
                    |
                    v
             PostgreSQL
                    |
                    v
              Parquet / CSV
                    |
                    v
              Machine Learning
                    |
                    v
               FastAPI
                    |
                    v
                Frontend

Open-Meteo Forecast --------> FastAPI

Kaggle Dataset -------------> Validator
                                  |
                                  v
                          Calibration Formula

Prometheus ----------------> Grafana
```

The architecture separates data collection, processing, storage, prediction and monitoring into different services.

# 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Docker | Containerization |
| Docker Compose | Managing multiple services |
| RabbitMQ | Message queue |
| PostgreSQL | Database storage |
| Parquet | Efficient data storage |
| Pandas | Data processing |
| NumPy | Numerical calculations |
| Scikit-learn | Machine learning |
| FastAPI | Backend API |
| HTML, CSS, JavaScript | Frontend |
| Prometheus | Metrics collection |
| Grafana | Monitoring dashboards |
| NASA POWER | Historical weather data |
| Open-Meteo | Weather forecasts |
| Kaggle | Real solar plant dataset |

# 6. Data Collection

SolarPulse collects historical weather information from NASA POWER.

The project uses five years of historical data from 2021 to 2025 for 10 Pakistani cities.

The collected information includes:

- Solar radiation.
- Temperature.
- Wind information.

The ingestor downloads the data and divides it into batches.

A total of 50 batches are sent to RabbitMQ for distributed processing.

If the API is unavailable, the project can use cached CSV files.

# 7. Weather Forecasting

Open-Meteo provides real weather forecasts for upcoming days.

The system uses forecast information such as:

- Solar radiation.
- Temperature.
- Weather conditions.

The forecast information is passed to the power calculation system.

The default forecast period is 7 days, but the API supports configurable forecast lengths.

# 8. Machine Learning Model

SolarPulse uses machine learning to learn sunlight patterns from historical weather data.

The model uses:

- Day of the year.
- Hour of the day.
- City information.

The model learns the relationship between dates and typical sunlight availability.

### Model Training

The model is trained using historical data from 2021 to 2024.

The year 2025 is used for testing.

This approach helps evaluate the model on data it has not previously seen.

### Model Evaluation

The project compares the trained model with a simple seasonal average baseline.

| Model | Sunlight MAE | Power Error (5 kW) |
|---|---:|---:|
| Date-only model | 67.9 W/m² | 0.232 kW |
| Seasonal average | 65.8 W/m² | 0.225 kW |

The results show that the date-only model performs approximately at the same level as the seasonal average.

This is expected because the model learns typical sunlight patterns rather than predicting unexpected cloud conditions.

Therefore, Open-Meteo forecasts are used for the first 7 days whenever available.

# 9. Solar Power Calculation Formula

SolarPulse estimates solar power using sunlight, temperature, system capacity and system losses.

### Cell Temperature

```text
Cell Temperature =
Air Temperature + (Sunlight / 800 × heat_k)
```

### Power Calculation

```text
Power (kW) =
Capacity × (Sunlight / 1000)
× [1 + gamma × (Cell Temperature - 25)]
× Base Efficiency
× (1 - Dust)
× (1 - Shadow)
× (1 - Wiring)
```

### Default Values

- Gamma = -0.004 per degree.
- Heat constant = 25.
- Base efficiency = 0.84.
- Dust loss = 3%.
- Shadow loss = 0%.
- Wiring loss = 2%.
- Default system capacity = 5 kW.

The user can adjust dust, shadow and wiring losses according to the installation conditions.

# 10. Kaggle Dataset Validation

SolarPulse uses a Kaggle solar power generation dataset to validate its power calculation formula.

The dataset contains real solar plant measurements from two plants in India.

The validator:

1. Loads the real plant data.
2. Compares estimated power with actual AC power.
3. Checks possible time differences between weather sensors and inverters.
4. Evaluates the formula error.
5. Adjusts gamma and heat-related parameters when required.
6. Saves corrected parameters in `data/calibration.json`.

The API and workers automatically read the calibration file.

The Kaggle data is used to validate the physical behaviour of the formula. It does not represent actual Pakistani solar plant performance.

# 11. Docker and Containerization

Docker is used to run the project services in separate containers.

Docker Compose manages the services together.

The project includes:

- PostgreSQL.
- RabbitMQ.
- Multiple workers.
- API.
- Prometheus.
- Grafana.

This makes the system easier to run, manage and scale.

# 12. RabbitMQ and Distributed Workers

RabbitMQ is used as a message broker.

The ingestor sends batches to a queue, and workers receive and process those batches.

Multiple workers can process different batches simultaneously.

### Worker Processing

1. Ingestor collects weather data.
2. Data is divided into batches.
3. Batches are published to RabbitMQ.
4. Workers receive messages.
5. Workers process the data.
6. Processed data is saved.
7. Messages are acknowledged after successful processing.

The project starts with two workers and supports increasing the worker count.

Example:

```bash
docker compose up -d --scale worker=4
```

This allows the system to process more batches simultaneously.

# 13. Database and Data Storage

PostgreSQL is used to store processed weather information.

Parquet and CSV files are also used for data storage.

The database uses a primary key based on:

```text
(city, ts)
```

The system uses:

```sql
INSERT ... ON CONFLICT DO UPDATE
```

This prevents duplicate records from creating inconsistent results.

Parquet files also provide an efficient way to store and restore processed datasets.

# 14. FastAPI Backend

FastAPI provides endpoints for accessing solar power forecasts, historical information and model results.

The backend receives city and forecast parameters and returns estimated power generation.

### Main API Endpoints

| Endpoint | Purpose |
|---|---|
| `/forecast/{city}` | Solar power forecast |
| `/history/{city}` | Historical weather information |
| `/formula` | Current power calculation formula |
| `/model` | Machine learning model performance |
| `/stats` | Processing statistics |
| `/health` | System health status |
| `/docs` | Interactive API documentation |

### Example Requests

```bash
curl "localhost:8080/forecast/Lahore?days=10"
```

Custom system parameters:

```bash
curl "localhost:8080/forecast/Lahore?days=7&dust_pct=8&shadow_pct=5&wiring_pct=2&capacity_kw=10"
```

Historical data:

```bash
curl "localhost:8080/history/Karachi?limit=24"
```

Check formula:

```bash
curl localhost:8080/formula
```

Check model performance:

```bash
curl localhost:8080/model
```

# 15. Frontend

The frontend provides a user-friendly interface for accessing SolarPulse functionality.

Users can interact with the application to view solar power estimates and forecast information.

The frontend communicates with the FastAPI backend to retrieve prediction results.

It helps users understand the expected solar power generation without directly interacting with backend code.

# 16. Prometheus and Grafana Monitoring

Prometheus and Grafana are used to monitor the complete system.

### Prometheus

Prometheus collects metrics from the API and workers.

It monitors:

- Worker status.
- API performance.
- Queue-related metrics.
- Rejected data rows.
- Forecast sources.

### Grafana

Grafana displays the collected metrics in dashboards.

It helps visualize:

- Queue depth.
- Worker activity.
- Processing throughput.
- API metrics.
- Rejected rows.
- Forecast source information.

Grafana also contains predefined alert rules.

This monitoring system helps identify problems and understand the performance of the application.

# 17. Five Important Qualities of SolarPulse

### 1. Scalability

Scalability means increasing the system's processing capacity when the workload grows.

SolarPulse uses multiple workers to process batches simultaneously.

More workers can be started using Docker Compose.

### 2. Fault Tolerance

Fault tolerance means the system can recover from failures without losing unfinished work.

SolarPulse uses:

- Manual message acknowledgements.
- Message retries.
- RabbitMQ redelivery.
- Container restart policies.
- Dead-letter queues.

If a worker stops before acknowledging a message, RabbitMQ can deliver the unfinished message again.

### 3. Idempotency

Idempotency means processing the same data multiple times should not create duplicate records.

SolarPulse uses the PostgreSQL primary key `(city, ts)` and conflict handling to maintain consistent data.

### 4. Decoupling

Decoupling means different stages can work independently.

RabbitMQ and intermediate storage separate data collection, processing and storage.

For example, workers can be stopped while the ingestor continues sending batches to the queue.

### 5. Observability

Observability means understanding what is happening inside the system.

Prometheus collects metrics, while Grafana displays dashboards and alerts.

This makes it easier to monitor system health and identify problems.

# 18. Fault Handling and Error Management

SolarPulse includes different mechanisms to handle errors.

| Problem | System Response |
|---|---|
| NASA POWER unavailable | Retries, alternative source and cache |
| Open-Meteo unavailable | Uses trained date model |
| Machine learning model missing | Uses seasonal average |
| Database unavailable | Health endpoint reports 503; files provide temporary storage |
| Invalid weather data | Rejects invalid rows |
| Invalid API parameters | Returns validation errors |
| Worker crashes | RabbitMQ redelivers unfinished messages |
| Kaggle key missing | Validator exits with a clear message |
| Calibration file damaged | Uses default formula parameters |
| Unexpected API error | Returns a clean error response |

The system is designed to handle failures without unnecessarily stopping the complete application.

# 19. Installation and Setup

### Requirements

- Python.
- Docker Desktop.
- Git.
- Internet connection.

### Step 1: Clone Repository

```bash
git clone YOUR_REPOSITORY_URL
cd YOUR_REPOSITORY_FOLDER
```

### Step 2: Start Services

```bash
docker compose up -d --build
```

This starts the database, RabbitMQ, workers, API, Prometheus and Grafana.

### Step 3: Collect Historical Data

```bash
docker compose run --rm ingestor
```

This downloads historical data and creates 50 batches.

If internet access is unavailable, use cached files:

```bash
docker compose run --rm ingestor python -m app.ingestor --use-cache
```

### Step 4: Train Machine Learning Model

```bash
docker compose run --rm trainer
```

### Step 5: Validate Formula

```bash
docker compose run --rm validator
```

This step requires Kaggle credentials or downloaded Kaggle CSV files.

# 20. Kaggle Configuration

Open the `.env` file and add your Kaggle credentials:

```env
KAGGLE_USERNAME=YOUR_KAGGLE_USERNAME
KAGGLE_KEY=YOUR_KAGGLE_API_KEY
```

Alternatively, the newer API token can be added:

```env
KAGGLE_API_TOKEN=YOUR_KAGGLE_TOKEN
```

The Kaggle credentials should never be uploaded to a public GitHub repository.

If credentials are unavailable, download the four CSV files from:

https://www.kaggle.com/datasets/anikannal/solar-power-generation-data

Place them inside:

```text
data/kaggle/
```

Then run:

```bash
docker compose run --rm validator
```

# 21. Service Addresses

After starting the project, the following services are available:

| Service | Address | Login |
|---|---|---|
| API Documentation | http://localhost:8080/docs | Not required |
| Grafana | http://localhost:3000 | admin / admin |
| RabbitMQ | http://localhost:15672 | guest / guest |
| Prometheus | http://localhost:9090 | Not required |

# 22. Testing and Demonstrations

SolarPulse includes demonstrations for its five main qualities.

### Scaling Demonstration

```bash
python scripts/benchmark.py
```

This generates a benchmark image.

### Fault Tolerance Demonstration

Stop the workers:

```bash
docker compose stop worker
```

Send data through the ingestor and observe the queue.

Start workers again:

```bash
docker compose start worker
```

The workers process the pending messages.

### Idempotency Demonstration

Check processing statistics:

```bash
curl localhost:8080/stats
```

Run the ingestor again using cached data:

```bash
docker compose run --rm ingestor --use-cache
```

Check the statistics again to verify that duplicate records are not created.

### Decoupling Demonstration

Stop workers, run the ingestor and observe the queue.

Start the workers again to process the pending batches.

### Observability Demonstration

Open Grafana:

```text
http://localhost:3000
```

View the SolarPulse dashboard and worker metrics.

To view worker logs:

```bash
docker compose logs -f worker
```

# 23. Additional Commands

Run automated tests:

```bash
docker compose run --rm --no-deps api pytest -q
```

Generate EDA charts:

```bash
docker compose run --rm --no-deps api python -m app.eda
```

Restore database from Parquet:

```bash
docker compose run --rm api python -m scripts.restore
```

# 24. Project Limitations

- Solar power output is an estimate, not actual measured production.
- The calculation assumes flat solar panels without tilt adjustment.
- Kaggle validation data comes from two Indian solar plants.
- Open-Meteo forecasts are not perfectly accurate.
- Forecast accuracy can decrease for dates further in the future.
- Islamabad and Rawalpindi use the same weather grid cell in the available sources, so their weather data is identical.

# 25. Future Improvements

Possible future improvements include:

1. Integrating real Pakistani solar plant datasets.
2. Improving machine learning model accuracy.
3. Adding more weather parameters.
4. Supporting solar panel tilt and orientation.
5. Adding more Pakistani cities.
6. Improving frontend visualizations.
7. Adding more advanced forecasting models.
8. Improving alert notifications.
9. Adding detailed energy production reports.
10. Integrating real-time solar monitoring devices.

# 26. Conclusion

SolarPulse demonstrates how machine learning, data engineering and distributed systems can work together to estimate solar power generation.

The project combines historical weather data, weather forecasting, machine learning, solar power calculations and real plant validation.

Docker and RabbitMQ provide distributed processing, while PostgreSQL and Parquet manage data storage. FastAPI provides prediction services, and Prometheus with Grafana helps monitor the system.

The project demonstrates five important distributed-system qualities: scalability, fault tolerance, idempotency, decoupling and observability.

SolarPulse provides a complete foundation for building a scalable solar power estimation system for Pakistani cities.

---

**Project:** SolarPulse

**Course:** Programming for AI

**Team Members:**
- Kainat Irshad — 2025-AI-13
- Zaib un Nisa — 2025-AI-67
