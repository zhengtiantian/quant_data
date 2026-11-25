#!/usr/bin/env bash
set -euo pipefail

PLIST="${AIRFLOW_PLIST:-$HOME/Library/LaunchAgents/com.quant.airflow-scheduler.plist}"
if [ -f "$PLIST" ]; then
  eval "$(/usr/bin/python3 - "$PLIST" <<'PY'
import plistlib, shlex, sys
data = plistlib.loads(open(sys.argv[1], "rb").read())
for k, v in data.get("EnvironmentVariables", {}).items():
    if k != "PATH":
        print(f"export {k}={shlex.quote(str(v))}")
PY
)"
fi

exec /Users/xiz/Quant_trade/.venv-airflow/bin/airflow "$@"
