"""
Intraday news collection DAG (host-based BashOperator).

Schedule: every 30 minutes (the four collectors run in parallel)
Replaces: ENABLE_FINNHUB_JOB / ENABLE_NEWSAPI_JOB / ENABLE_YAHOO_JOB in task.py
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

from _host_common import BASE_ENV, PYTHON, ROOT, host_task, notify_failure

QUANT_AI = os.path.join(os.path.dirname(ROOT), "quant_ai")
SLM_API_URL = os.getenv("SLM_API_URL", "http://127.0.0.1:1234/v1")

default_args = {
    "owner": "quant",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="quant_intraday_news",
    default_args=default_args,
    description="Every 30 min: Finnhub + NewsAPI + Yahoo + Asia RSS news collection -> incremental Qdrant index",
    schedule="*/30 * * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["quant", "news", "intraday"],
) as dag:

    finnhub = host_task(
        "finnhub_news",
        "collectors/news/finnhub/collector.py",
        execution_timeout=timedelta(minutes=10),
    )

    newsapi = host_task(
        "newsapi_news",
        "collectors/news/newsapi/collector.py",
        execution_timeout=timedelta(minutes=10),
    )

    yahoo = host_task(
        "yahoo_news",
        "collectors/news/yahoo/collector.py",
        execution_timeout=timedelta(minutes=10),
    )

    # Korean / Taiwanese / Japanese English-language outlets (2026-11-10): news on SK hynix, TSMC and
    # the like often never reaches the US-centric feeds above.
    asia_rss = host_task(
        "asia_rss_news",
        "collectors/news/asia_rss/collector.py",
        execution_timeout=timedelta(minutes=10),
    )

    # Incremental Qdrant indexing for intraday breaking news (resumes from checkpoint, skips pending noise safely).
    index_news_intraday = BashOperator(
        task_id="index_news_qdrant_intraday",
        on_failure_callback=notify_failure,
        pool="lm_gpu",
        trigger_rule="all_done",
        retries=0,
        bash_command=(
            f"cd {QUANT_AI} && {PYTHON} {ROOT}/tools/lm_session.py local --name index-news-intraday -- "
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
        execution_timeout=timedelta(minutes=5),
    )

    [finnhub, newsapi, yahoo, asia_rss] >> index_news_intraday
