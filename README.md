# Transcript Analytics Pipeline 🎙️

A production-style Apache Airflow data pipeline for end-to-end processing of
AI meeting transcript data. This project demonstrates data engineering skills
using a real public dataset — from raw ingestion through to a validated,
warehouse-ready analytics table.

## What it does

Ingests the **AMI Meeting Corpus** (100+ hours of real meeting transcripts,
publicly available via Hugging Face), then runs a 5-step pipeline to produce
a clean, validated analytics dataset ready for a data warehouse.

```
ingest → clean & transform → build analytics table → quality checks → export
```

### Pipeline steps

| Step | Task | What it does |
|------|------|--------------|
| 1 | `ingest_raw_data` | Downloads AMI corpus from Hugging Face, saves raw JSON |
| 2 | `clean_and_transform` | Normalizes text, anonymizes speaker IDs, extracts features, flags low-quality turns |
| 3 | `build_analytics_table` | Aggregates per-meeting metrics (talk time, word count, quality pass rate, etc.) |
| 4 | `data_quality_check` | Assertion-style checks — fails the DAG if data is incomplete or out of range |
| 5 | `export_to_warehouse` | Writes validated parquet to a date-partitioned warehouse layer |

### Output schema

| Column | Type | Description |
|--------|------|-------------|
| `meeting_id` | string | Unique meeting identifier |
| `total_turns` | int | Number of speaker turns |
| `total_words` | int | Total word count |
| `unique_speakers` | int | Number of distinct (anonymized) speakers |
| `avg_turn_duration` | float | Average turn length in seconds |
| `quality_pass_rate` | float | % of turns passing quality checks |
| `topic_segments` | int | Number of distinct topic blocks |
| `pipeline_date` | date | Date the pipeline ran |

---

## Skills demonstrated

- **ETL pipelines** — 5-step DAG covering ingestion, transformation, and loading
- **Data orchestration (Airflow)** — scheduled `@daily` with retries and XCom for inter-task communication
- **AI evaluation datasets** — anonymized, cleaned turn-level data suitable for model evaluation
- **Data quality checks** — assertion-based DQ task following the Great Expectations pattern
- **PII-aware data handling** — deterministic speaker anonymization without storing raw identifiers
- **Visualization-ready output** — parquet schema maps directly to a BI dashboard
- **Modular, testable code** — business logic separated into `include/` modules with full pytest coverage

---

## Quickstart

### 1. Install dependencies
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Initialise Airflow
```bash
export AIRFLOW_HOME=$(pwd)/airflow_home
airflow db init
airflow users create \
    --username admin --password admin \
    --firstname Your --lastname Name \
    --role Admin --email your@email.com
```

### 3. Point Airflow at the DAGs folder
```bash
# In airflow_home/airflow.cfg, set:
# dags_folder = /path/to/this/project/dags
```

### 4. Start Airflow
```bash
airflow webserver --port 8080 &
airflow scheduler &
```

Then open http://localhost:8080, log in, and trigger **transcript_analytics_pipeline**.

### 5. Run tests
```bash
pytest tests/ -v
```

---

## Project structure

```
transcript-analytics-pipeline/
├── dags/
│   └── transcript_analytics_pipeline.py   # Main DAG
├── include/
│   ├── data_loader.py                      # HuggingFace dataset loader
│   └── transformers.py                     # Clean / anonymize / feature extract
├── tests/
│   └── test_transformers.py                # Unit tests (pytest)
├── data/
│   ├── raw/                                # Raw JSON from ingestion
│   ├── processed/                          # Cleaned & transformed records
│   └── output/                             # Analytics parquet + warehouse sink
│       └── warehouse/date=YYYY-MM-DD/
├── requirements.txt
└── README.md
```

---

## Extending to production

| Local (this project) | Production equivalent |
|---|---|
| Local JSON files | S3 / GCS / Azure Blob |
| Local parquet sink | Snowflake / BigQuery / Redshift |
| Task Scheduler | Airflow on MWAA / Cloud Composer |
| Manual DQ assertions | Great Expectations / Soda |
| Print statements | Datadog / OpenTelemetry |

To connect to Snowflake, uncomment the provider in `requirements.txt` and
replace the `export_to_warehouse` task with a `SnowflakeOperator`.

---

## Dataset

**AMI Meeting Corpus** — Edinburgh CSTR
https://huggingface.co/datasets/edinburghcstr/ami
License: CC BY 4.0
