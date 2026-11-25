"""Weekly Airflow operational hygiene DAG.

Schedule: Sunday 03:30 UTC — runs ahead of gdelt_batch_verify (05:30) and weekly_inst13f_holdings (06:00).
Prunes task logs older than 30 days, truncates oversized host scheduler logs, and cleans old Airflow
metadata DB rows (> 45 days) without archiving tables.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

from _host_common import BASE_ENV, PYTHON, ROOT, notify_failure

AIRFLOW_BIN = "/Users/xiz/Quant_trade/.venv-airflow/bin/airflow"

with DAG(
    dag_id="airflow_maintenance",
    default_args={"owner": "quant", "retries": 0},
    description="Weekly Sunday 03:30 UTC: prune >30d Airflow logs, rotate scheduler logs, clean >45d DB history",
    schedule="30 3 * * 0",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    tags=["quant", "ops", "maintenance"],
) as dag:

    prune_logs = BashOperator(
        task_id="prune_airflow_logs",
        on_failure_callback=notify_failure,
        bash_command=(
            "LOG_DIR=\"${AIRFLOW__LOGGING__BASE_LOG_FOLDER:-/Volumes/Data4T/docker-volumes/airflow_logs}\"; "
            "if [ -d \"$LOG_DIR\" ]; then "
            "  find \"$LOG_DIR\" -type f -name '*.log' -mtime +30 -delete && "
            "  find \"$LOG_DIR\" -mindepth 1 -type d -empty -delete; "
            "fi; "
            f"for f in \"{ROOT}/airflow_scheduler.out.log\" \"{ROOT}/airflow_scheduler.err.log\"; do "
            "  if [ -f \"$f\" ] && [ \"$(stat -f%z \"$f\" 2>/dev/null || echo 0)\" -gt 52428800 ]; then "
            "    tail -n 2000 \"$f\" > \"$f.tmp\" && cat \"$f.tmp\" > \"$f\" && rm -f \"$f.tmp\"; "
            "  fi; "
            "done"
        ),
        execution_timeout=timedelta(minutes=20),
    )

    clean_db = BashOperator(
        task_id="clean_airflow_db",
        on_failure_callback=notify_failure,
        bash_command=(
            "CUTOFF=$(date -u -v-45d +%Y-%m-%dT%H:%M:%SZ); "
            f"{AIRFLOW_BIN} db clean --clean-before-timestamp \"$CUTOFF\" --yes --skip-archive"
        ),
        execution_timeout=timedelta(minutes=30),
    )

    prune_logs >> clean_db


with DAG(
    dag_id="labeling_drift_monthly",
    default_args={"owner": "quant", "retries": 0},
    description="Monthly 1st 03:15 UTC: 200-article sampling drift audit on news labeling",
    schedule="15 3 1 * *",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    tags=["quant", "ops", "quality", "labeling"],
) as drift_dag:
    BashOperator(
        task_id="drift_audit_200",
        on_failure_callback=notify_failure,
        bash_command=f"cd {ROOT} && {PYTHON} {ROOT}/research/quality/labeling_drift_audit.py",
        env=BASE_ENV,
        append_env=True,
        execution_timeout=timedelta(minutes=15),
    )
