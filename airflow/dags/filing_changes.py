"""
Filing changes DAG (host-based BashOperator), PROJECT_PLAN Q.17.5.

Each weekday evening: for the core names, the watchlist and the trade log, the latest 10-K / 10-Q from
EDGAR, its risk factors (Item 1A) against the same form a year earlier, and the flag Q.17.5 tested
(research/models/filing_changes.py -> /Volumes/Data4T/filing_changes/latest.json, read by quant_ai).
Only new filings are downloaded.

Schedule (America/New_York, DST-aware): 17:45 New York, after the SEC's 17:30 cut-off for same-day acceptance.
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

from _host_common import ROOT, PYTHON, BASE_ENV, notify_failure

NY_START = pendulum.datetime(2024, 1, 1, tz="America/New_York")

with DAG(
    dag_id="filing_changes",
    default_args={"owner": "quant", "retries": 1, "retry_delay": timedelta(minutes=20)},
    description="Weekdays 17:45 America/New_York: latest 10-K / 10-Q risk factors against a year earlier (Q.17.5 flag)",
    schedule="45 17 * * 1-5",
    start_date=NY_START,
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    tags=["quant", "sec", "filings"],
) as dag:
    BashOperator(
        task_id="risk_factor_changes",
        on_failure_callback=notify_failure,
        bash_command=f"cd {ROOT} && {PYTHON} {ROOT}/research/models/filing_changes.py",
        env=BASE_ENV,
        append_env=True,
        execution_timeout=timedelta(minutes=50),
    )
