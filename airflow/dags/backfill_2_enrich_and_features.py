"""
Backfill step 2/2: GD1 single-model LLM enrichment -> Qdrant index -> signal pipeline (host-based).

Schedule: None (manual trigger or triggered by backfill_1_collect_and_match). Chained tasks:
    llm_enrich_gd1 >> index_news_qdrant >> trigger_signals

2026-11-24 GD1 single-model cutover: replaced dual Pass-A/Pass-B + merge_ab + nightly shadow pass
with a single student pass (`ENRICH_PASS=GD1`, `gd1_label_v3`) writing both `student_gd1` and unified
`llm_sentiment_final` / `llm_event_type_a` / `llm_signal_strength_a` / `llm_themes` / `llm_impacts`,
while mirroring `student_gd1` onto `news_articles`.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG

from _host_common import BASE_ENV, PYTHON, ROOT, notify_failure, student_task
from airflow.operators.bash import BashOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

QUANT_AI = os.path.join(os.path.dirname(ROOT), "quant_ai")

SLM_API_URL = os.getenv("SLM_API_URL", "http://127.0.0.1:1234/v1")

default_args = {
    "owner": "quant",
    "retries": 1,
    "retry_delay": timedelta(minutes=15),
}

with DAG(
    dag_id="backfill_2_enrich_and_features",
    default_args=default_args,
    description="Backfill step 2/2: GD1 single-model LLM enrich + Qdrant index -> signal pipeline",
    schedule=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["quant", "backfill", "news", "step2"],
) as dag:

    # 2026-11-24: GD1 single-model cutover (`gd1_label_v3`, Qwen3-1.7B + LoRA), writing unified
    # canonical fields + student_gd1 and mirroring onto news_articles for news_linkage.
    enrich_gd1 = student_task(
        "llm_enrich_gd1",
        "research/labeling/student_enrich_articles.py",
        name="label-gd1-student",
        extra_env={"ENRICH_PASS": "GD1"},
        execution_timeout=timedelta(hours=6),
    )

    # Keep the dense leg of hybrid search current (PROJECT_PLAN R.12): embed the newly matched
    # articles into Qdrant news_v1. index_news.py resumes from its _id checkpoint, so a daily run
    # only embeds that day's articles. Runs under lm_session local lock + lm_gpu pool so it never
    # shares the GPU with MLX students (lm_session local keeps embedding models loaded).
    index_news = BashOperator(
        task_id="index_news_qdrant",
        on_failure_callback=notify_failure,
        pool="lm_gpu",
        bash_command=(
            f"cd {QUANT_AI} && {PYTHON} {ROOT}/tools/lm_session.py local --name index-news-qdrant -- "
            f"{QUANT_AI}/.venv/bin/python tools/index_news.py"
        ),
        env={
            **BASE_ENV,
            "LM_STUDIO_URL": SLM_API_URL,
            "EMBED_MODEL": os.getenv("EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5"),
            "QDRANT_URL": os.getenv("QDRANT_URL", "http://localhost:26333"),
            "INDEX_INCLUDE_UNIVERSE": "1",
        },
        append_env=True,
        execution_timeout=timedelta(hours=2),
    )

    # Next link of the daily chain (see backfill_1): signals start as soon as this run is done.
    # Feature rebuild runs once inside daily_signal_pipeline after fresh prices/macro/analyst arrive.
    trigger_signals = TriggerDagRunOperator(
        task_id="trigger_signals",
        trigger_dag_id="daily_signal_pipeline",
        wait_for_completion=False,
        trigger_rule="all_done",
    )

    # Labelling pause flag: exits cleanly before lm_session loads a model; skipped rows are
    # picked up on the first run after the flag file is removed.
    pause_file = os.getenv("LABELING_PAUSE_FILE", os.path.expanduser("~/Library/Application Support/quant/labeling.paused"))
    enrich_gd1.bash_command = (
        f'if [ -e "{pause_file}" ]; then echo "labelling paused: {pause_file}"; exit 0; fi; '
        + enrich_gd1.bash_command
    )

    enrich_gd1 >> index_news >> trigger_signals


# Manual-only utility DAG (retired from automatic nightly triggering after 2026-11-24 GD1 cutover).
with DAG(
    dag_id="gd1_shadow_daily",
    default_args={"owner": "quant", "retries": 0},
    description="Manual-only GD1 shadow backfill utility for historical news_articles rows",
    schedule=None,
    start_date=datetime(2026, 11, 13),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    tags=["quant", "backfill", "news", "shadow"],
) as shadow_dag:
    student_task(
        "gd1_shadow",
        "research/labeling/student_gd1_shadow.py",
        name="gd1-shadow",
        execution_timeout=timedelta(hours=1),
    )
