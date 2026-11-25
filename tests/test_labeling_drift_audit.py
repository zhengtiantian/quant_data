"""Unit tests for F05 labeling drift audit and parse-failure / shadow skipping helpers."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "quality"))

import labeling_drift_audit as lda  # noqa: E402


def test_compute_drift_healthy_and_alert():
    now = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
    baseline = [
        {"student_gd1": {"sentiment": 0.1, "event_type": "other"}} for _ in range(100)
    ] + [
        {"student_gd1": {"sentiment": 0.2, "event_type": "earnings"}} for _ in range(100)
    ]
    recent_ok = [
        {"student_gd1": {"sentiment": 0.12, "event_type": "other"}} for _ in range(100)
    ] + [
        {"student_gd1": {"sentiment": 0.22, "event_type": "earnings"}} for _ in range(100)
    ]
    ok_rep = lda.compute_drift(recent_ok, baseline, now=now)
    assert ok_rep["ok"] is True
    assert ok_rep["alerts"] == []

    recent_bad = [
        {"student_gd1": {"sentiment": -0.4, "event_type": "regulation"}} for _ in range(180)
    ] + [
        {"llm_parse_fail_gd1": 1} for _ in range(20)
    ]
    bad_rep = lda.compute_drift(recent_bad, baseline, now=now)
    assert bad_rep["ok"] is False
    assert any("unparsed_rate" in a for a in bad_rep["alerts"])
    assert any("mean_shift" in a for a in bad_rep["alerts"])
    assert any("max_event_share_shift" in a for a in bad_rep["alerts"])
