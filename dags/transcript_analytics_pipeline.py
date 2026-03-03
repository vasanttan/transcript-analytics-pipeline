"""
Meeting Transcript Analytics Pipeline
======================================
A production-style Airflow DAG for ingesting AI meeting transcript data,
cleaning and transforming it, building an analytics dataset, and running
quality checks.

Public dataset used:
  AMI Meeting Corpus (via Hugging Face datasets) — real meeting transcripts
  with speaker turns, topics, and metadata.

Pipeline steps:
  1. ingest_raw_data       — download transcript dataset from public source
  2. clean_and_transform   — normalize text, extract features, anonymize speakers
  3. build_analytics_table — aggregate metrics per meeting (talk time, topic count, etc.)
  4. data_quality_check    — validate completeness, nulls, schema
  5. export_to_warehouse   — write final dataset to local Snowflake-style parquet sink
     (swap for actual Snowflake connector in production)
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.trigger_rule import TriggerRule

# ── default args ────────────────────────────────────────────────────────────
default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

# ── DAG definition ───────────────────────────────────────────────────────────
with DAG(
    dag_id="transcript_analytics_pipeline",
    description="Ingest, clean, and analyse AI meeting transcripts from public datasets",
    default_args=default_args,
    start_date=datetime(2024, 1, 1),
    schedule_interval="@daily",          # runs every day — simulates product data freshness SLA
    catchup=False,
    tags=["nlp", "product-analytics", "ai-evaluation"],
) as dag:

    # ── Task 1: Ingest ───────────────────────────────────────────────────────
    def ingest_raw_data(**context):
        """
        Download the AMI Meeting Corpus from Hugging Face.
        In production this would pull from a live event stream / S3 / API.
        Saves raw JSON to data/raw/.
        """
        import json
        from pathlib import Path
        from include.data_loader import load_ami_dataset   # see include/data_loader.py

        print("[INGEST] Pulling AMI Meeting Corpus from Hugging Face...")
        records = load_ami_dataset(split="validation", max_records=200)

        out_path = Path("data/raw") / f"transcripts_{context['ds']}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(records, f, indent=2)

        print(f"[INGEST] Saved {len(records)} records → {out_path}")
        # Push record count to XCom so downstream tasks can check it
        return len(records)

    # ── Task 2: Clean & Transform ────────────────────────────────────────────
    def clean_and_transform(**context):
        """
        - Normalize whitespace and encoding in transcript text
        - Extract structured fields: speaker_id, word_count, duration_seconds
        - Anonymize speaker names (replace with SPEAKER_01, SPEAKER_02, etc.)
        - Flag low-quality segments (too short, empty, garbled)
        This follows standard data engineering best practices for transcript
        processing pipelines.
        """
        import json
        import re
        from pathlib import Path
        from include.transformers import (
            normalize_text,
            anonymize_speakers,
            extract_turn_features,
            flag_low_quality,
        )

        ds = context["ds"]
        raw_path  = Path("data/raw")  / f"transcripts_{ds}.json"
        proc_path = Path("data/processed") / f"transcripts_clean_{ds}.json"
        proc_path.parent.mkdir(parents=True, exist_ok=True)

        with open(raw_path) as f:
            records = json.load(f)

        cleaned = []
        for rec in records:
            rec["text"]       = normalize_text(rec.get("text", ""))
            rec["speaker_id"] = anonymize_speakers(rec.get("speaker_id", ""))
            rec.update(extract_turn_features(rec))
            rec["is_low_quality"] = flag_low_quality(rec)
            cleaned.append(rec)

        with open(proc_path, "w") as f:
            json.dump(cleaned, f, indent=2)

        n_flagged = sum(1 for r in cleaned if r["is_low_quality"])
        print(f"[TRANSFORM] {len(cleaned)} records cleaned, {n_flagged} flagged as low quality.")
        return {"total": len(cleaned), "flagged": n_flagged}

    # ── Task 3: Build Analytics Table ────────────────────────────────────────
    def build_analytics_table(**context):
        """
        Aggregate per-meeting metrics that a product/data team would monitor:
          - total_turns          : number of speaker turns
          - total_words          : total word count
          - unique_speakers      : number of distinct speakers
          - avg_turn_duration_s  : average turn length in seconds
          - quality_pass_rate    : % of turns that passed quality check
          - topic_segments       : number of distinct topic blocks
        This is the 'analytical dataset' that feeds dashboards and AI evaluation.
        """
        import json
        import pandas as pd
        from pathlib import Path

        ds = context["ds"]
        proc_path = Path("data/processed") / f"transcripts_clean_{ds}.json"
        out_path  = Path("data/output")    / f"meeting_analytics_{ds}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(proc_path) as f:
            records = json.load(f)

        df = pd.DataFrame(records)

        analytics = (
            df.groupby("meeting_id")
            .agg(
                total_turns        = ("turn_id",          "count"),
                total_words        = ("word_count",       "sum"),
                unique_speakers    = ("speaker_id",       "nunique"),
                avg_turn_duration  = ("duration_seconds", "mean"),
                quality_pass_rate  = ("is_low_quality",   lambda x: round(1 - x.mean(), 4)),
                topic_segments     = ("topic",            "nunique"),
            )
            .reset_index()
        )
        analytics["pipeline_date"] = ds

        analytics.to_parquet(out_path, index=False)
        print(f"[ANALYTICS] Built analytics table: {len(analytics)} meetings → {out_path}")
        return len(analytics)

    # ── Task 4: Data Quality Check ───────────────────────────────────────────
    def data_quality_check(**context):
        """
        Runs assertion-style checks on the analytics table before it's
        exported to the warehouse. Raises ValueError to fail the DAG if
        any check fails — this is the Great Expectations equivalent pattern.

        Checks:
          - No null meeting_ids
          - quality_pass_rate always between 0 and 1
          - total_words > 0 for all meetings
          - Row count > minimum threshold (catches silent upstream failures)
        """
        import pandas as pd
        from pathlib import Path

        ds = context["ds"]
        path = Path("data/output") / f"meeting_analytics_{ds}.parquet"
        df = pd.read_parquet(path)

        failures = []

        if df["meeting_id"].isnull().any():
            failures.append("FAIL: Null meeting_ids found")

        if not df["quality_pass_rate"].between(0, 1).all():
            failures.append("FAIL: quality_pass_rate out of [0,1] range")

        if (df["total_words"] <= 0).any():
            failures.append("FAIL: Meetings with zero word count detected")

        if len(df) < 5:
            failures.append(f"FAIL: Row count too low ({len(df)}) — possible upstream issue")

        if failures:
            for f in failures:
                print(f)
            raise ValueError(f"Data quality checks failed:\n" + "\n".join(failures))

        print(f"[DQ] All quality checks passed. {len(df)} meetings validated.")

    # ── Task 5: Export to Warehouse ──────────────────────────────────────────
    def export_to_warehouse(**context):
        """
        Writes the validated analytics table to the 'warehouse' layer.
        Locally: writes to data/output/warehouse/ as partitioned parquet.
        In production: replace with SnowflakeOperator or BigQueryInsertJobOperator.

        Schema written:
          meeting_id, total_turns, total_words, unique_speakers,
          avg_turn_duration, quality_pass_rate, topic_segments, pipeline_date
        """
        import pandas as pd
        import shutil
        from pathlib import Path

        ds = context["ds"]
        src  = Path("data/output") / f"meeting_analytics_{ds}.parquet"
        dest = Path("data/output/warehouse") / f"date={ds}"
        dest.mkdir(parents=True, exist_ok=True)

        shutil.copy(src, dest / "part-00000.parquet")

        df = pd.read_parquet(src)
        print(f"[WAREHOUSE] Exported {len(df)} rows to {dest}")
        print(df.describe().to_string())

    # ── Wire up tasks ────────────────────────────────────────────────────────
    start = EmptyOperator(task_id="start")
    end   = EmptyOperator(task_id="end", trigger_rule=TriggerRule.ALL_SUCCESS)

    t_ingest    = PythonOperator(task_id="ingest_raw_data",        python_callable=ingest_raw_data,        provide_context=True)
    t_clean     = PythonOperator(task_id="clean_and_transform",    python_callable=clean_and_transform,    provide_context=True)
    t_analytics = PythonOperator(task_id="build_analytics_table",  python_callable=build_analytics_table,  provide_context=True)
    t_dq        = PythonOperator(task_id="data_quality_check",     python_callable=data_quality_check,     provide_context=True)
    t_export    = PythonOperator(task_id="export_to_warehouse",    python_callable=export_to_warehouse,    provide_context=True)

    # DAG dependency chain:
    # start → ingest → clean → analytics → quality_check → export → end
    start >> t_ingest >> t_clean >> t_analytics >> t_dq >> t_export >> end
