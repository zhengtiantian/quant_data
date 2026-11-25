"""
Daily advice DAG (host-based BashOperator), PROJECT_PLAN Q.16.

Three times each weekday the advice models (research/models/daily_advice.py, retrained on Sundays by
weekly_model_training) forecast each holding's next 5 / 20 / 60 sessions from fresh daily bars and
the news store, into /Volumes/Data4T/daily_advice/latest.json, which quant_ai's daily action shows.
The holdings are read from quant_ai at each run (daily_advice.held_symbols), so a stock bought or sold
is followed from the next run; nothing about the portfolio is written here.

Schedule (America/New_York, DST-aware): 08:30 before the open, 12:30 midday, 16:30 after the close.
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

from _host_common import ROOT, PYTHON, BASE_ENV, notify_failure

NY_START = pendulum.datetime(2024, 1, 1, tz="America/New_York")

with DAG(
    dag_id="daily_advice",
    default_args={"owner": "quant", "retries": 1, "retry_delay": timedelta(minutes=10)},
    description="Weekdays 08:30 / 12:30 / 16:30 America/New_York: model advice per holding for the daily action",
    schedule="30 8,12,16 * * 1-5",
    start_date=NY_START,
    catchup=False,
    max_active_runs=1,
    tags=["quant", "advice", "model"],
) as dag:
    BashOperator(
        task_id="predict",
        on_failure_callback=notify_failure,
        bash_command=f"cd {ROOT} && {PYTHON} {ROOT}/research/models/daily_advice.py predict",
        env=BASE_ENV,
        append_env=True,
        execution_timeout=timedelta(minutes=20),
    )
