"""
Weekly model training DAG (host-based BashOperator).

Schedule: Sunday 07:00 — Ridge + LightGBM walk-forward CV on
daily_symbol_features, results saved to MongoDB + MLflow. Alongside it, the
past earnings reactions (research/features/earnings_reactions.py) that the
holdings advisor replays its order plans on (PROJECT_PLAN Q.5); this
week's report joins the history the following Sunday. And the earnings-pulse
model behind quant_ai's live report-evening watch (refresh_earnings_pulse.sh),
replaced only while its walk-forward record stays positive.

Runs 1 hour after weekly_inst13f_holdings (06:00, ~30min timeout) so this
week's 13F refresh is already in the feature set being trained on. Standalone
DAG, not chained — the two are time-sequenced via schedule, not a task
dependency, so a slow/failed 13F run does not block training from firing.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

from _host_common import ROOT, PYTHON, BASE_ENV, lm_command, notify_failure, wait_for_night_chain

default_args = {
    "owner": "quant",
    "retries": 1,
    "retry_delay": timedelta(minutes=30),
}

with DAG(
    dag_id="weekly_model_training",
    default_args=default_args,
    description="Weekly Sunday 07:00: baseline model training (Ridge + LightGBM walk-forward CV)",
    schedule="0 7 * * 0",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["quant", "weekly", "model", "training"],
) as dag:

    gate = wait_for_night_chain()

    gate >> BashOperator(
        task_id="earnings_reactions",
        on_failure_callback=notify_failure,
        bash_command=f"cd {ROOT} && {PYTHON} {ROOT}/research/features/earnings_reactions.py",
        env=BASE_ENV,
        append_env=True,
        execution_timeout=timedelta(hours=1),
    )

    pulse = BashOperator(
        task_id="earnings_pulse_refresh",
        on_failure_callback=notify_failure,
        # The trailing space matters: a bash_command ending in ".sh" is taken for a Jinja template
        # file, and the task fails with TemplateNotFound (2026-11-01).
        bash_command=f"bash {ROOT}/research/models/refresh_earnings_pulse.sh ",
        env=BASE_ENV,
        append_env=True,
        execution_timeout=timedelta(hours=4),   # two walk-forwards of about an hour each at most
    )
    # The daily advice models (Q.16) learn from the same daily bars, which the pulse refresh has just
    # extended with the week; daily_advice.py build + train, then the daily_advice DAG predicts with them.
    gate >> pulse >> BashOperator(
        task_id="daily_advice_train",
        on_failure_callback=notify_failure,
        bash_command=f"cd {ROOT} && {PYTHON} {ROOT}/research/models/daily_advice.py build && {PYTHON} {ROOT}/research/models/daily_advice.py train",
        env=BASE_ENV,
        append_env=True,
        execution_timeout=timedelta(hours=2),
    )

    # The releases the pulse refresh just fetched from EDGAR (earnings_releases.py fetch), read by the
    # local LLM: quant_ai's case against adding quotes the latest one (Q.17 round 4, 2026-11-18). Runs
    # even when the refresh failed, so releases fetched before the failure are still read.
    pulse >> BashOperator(
        task_id="release_extract",
        on_failure_callback=notify_failure,
        pool="lm_gpu",
        trigger_rule="all_done",
        bash_command=f"cd {ROOT} && " + lm_command(f"{PYTHON} {ROOT}/research/models/earnings_releases.py extract",
                                                   "qwen3.5-9b-mlx", workers_env=("LM_WORKERS",)),
        env=BASE_ENV,
        append_env=True,
        execution_timeout=timedelta(hours=1),
    )

    gate >> BashOperator(
        task_id="train_baseline_models",
        on_failure_callback=notify_failure,
        bash_command=(
            f"cd {ROOT} && {PYTHON} {ROOT}/research/models/train_baseline_models.py"
            " --collection daily_symbol_features"
        ),
        env={
            **BASE_ENV,
            "FEATURE_OUTPUT_COLLECTION": "daily_symbol_features",
            "MLFLOW_TRACKING_URI": "http://127.0.0.1:15050",
        },
        append_env=True,
        execution_timeout=timedelta(hours=4),
    )
