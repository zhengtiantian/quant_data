"""
Drop-cause & macro baseline DAG (F07 + F26).

Weekdays 08:30 before the open, 12:30 midday, 16:30 after the close (America/New_York):
runs research/models/drop_causes.py -> /Volumes/Data4T/daily_advice/drop_causes.json + latest.json.
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

from _host_common import ROOT, PYTHON, BASE_ENV, notify_failure

NY_START = pendulum.datetime(2024, 1, 1, tz="America/New_York")

with DAG(
    dag_id="drop_causes",
    default_args={"owner": "quant", "retries": 1, "retry_delay": timedelta(minutes=10)},
    description="Weekdays 08:30 / 12:30 / 16:30 America/New_York: F07 drop causes & F26 macro baseline",
    schedule="30 8,12,16 * * 1-5",
    start_date=NY_START,
    catchup=False,
    max_active_runs=1,
    tags=["quant", "news", "macro"],
) as dag:
    BashOperator(
        task_id="drop_causes",
        on_failure_callback=notify_failure,
        bash_command=f"cd {ROOT} && {PYTHON} {ROOT}/research/models/drop_causes.py",
        env=BASE_ENV,
        append_env=True,
        execution_timeout=timedelta(minutes=20),
    )
