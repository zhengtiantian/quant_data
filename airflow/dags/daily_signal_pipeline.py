"""
Daily signal pipeline DAG (host-based BashOperator).

Schedule: 07:30 daily
  [daily_price, premarket, analyst, macro]
      → daily_features → score_signals → [track_positions, backtest] → data_quality
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG

from _host_common import host_task, notify_failure, wait_for_night_chain

default_args = {
    "owner": "quant",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    dag_id="daily_signal_pipeline",
    default_args=default_args,
    description="Daily, after the nightly news chain: price → premarket → analyst → macro → features → signals → positions → DQ",
    # No clock of its own since 2026-10-24: backfill_2 triggers it when the nightly chain is done
    # (04:00 UTC backfill_1 -> backfill_2 -> here). It
    # used to run at 07:30 UTC; nothing it collects is fresher at 07:30 than at 03:00 (US
    # pre-market opens at 08:00 UTC; the pre-market collector reads the past 7 days).
    schedule=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["quant", "pipeline", "daily"],
) as dag:

    daily_price = host_task(
        "daily_price",
        "collectors/stock/price/collector.py",
        execution_timeout=timedelta(minutes=30),
    )

    refresh_price_history = host_task(
        "refresh_price_history",
        "collectors/stock/price/10y_1d_history_collector.py",
        extra_env={"PRICE_HISTORY_PERIOD": "5d"},
        execution_timeout=timedelta(minutes=20),
    )

    premarket = host_task(
        "premarket_signals",
        "collectors/premarket/collector.py",
        extra_env={"PREMARKET_PERIOD": "5d"},
        execution_timeout=timedelta(minutes=20),
    )

    analyst = host_task(
        "analyst_consensus",
        "collectors/analyst/collector.py",
        execution_timeout=timedelta(minutes=20),
    )

    macro = host_task(
        "macro_indicators",
        "collectors/macro/collector.py",
        extra_env={"MACRO_PERIOD": "1mo"},
        execution_timeout=timedelta(minutes=20),
    )

    features = host_task(
        "daily_features",
        "research/features/daily_symbol_features.py",
        extra_env={
            "FEATURE_OUTPUT_COLLECTION": "daily_symbol_features",
            "FEATURE_LLM_COLLECTION": "news_articles_company_matched_v2",
            "FEATURE_INCLUDE_UNIVERSE": "1",
        },
        execution_timeout=timedelta(hours=2),
    )

    signals = host_task(
        "score_signals",
        "research/signals/score_daily_signals.py",
        extra_env={"SIGNAL_TOP_N": "10"},
        execution_timeout=timedelta(minutes=15),
    )

    positions = host_task(
        "track_positions",
        "research/signals/track_positions.py",
        execution_timeout=timedelta(minutes=15),
    )

    backtest = host_task(
        "backtest_portfolio",
        "research/backtest/backtest_portfolio.py",
        execution_timeout=timedelta(minutes=30),
    )

    data_quality = host_task(
        "data_quality_check",
        "research/quality/data_quality_check.py",
        execution_timeout=timedelta(minutes=10),
    )

    wait = wait_for_night_chain()          # news features come from the nightly chain
    wait >> [daily_price, refresh_price_history, premarket, analyst, macro]
    [daily_price, refresh_price_history, premarket, analyst, macro] >> features >> signals >> [positions, backtest] >> data_quality

    # job_agent's daily scrape runs in its own Airflow DAGs (job_agent_daily.py), 11:00
    # and 16:00 (2026-10-26: started after this chain at ~05:00 it found almost nothing new).
