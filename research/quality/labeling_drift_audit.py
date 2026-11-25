#!/usr/bin/env python3
"""Monthly 200-article labeling drift audit (F05).

Samples recent labeled articles (last 30 days) against the prior 90-day baseline
to detect unparsed-rate spikes, sentiment distribution shifts, and event-type drift.
Writes report JSON to /Volumes/Data4T/rule_check/labeling_drift/latest.json and
sends a macOS notification if any threshold is breached.
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
import statistics
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pymongo import MongoClient

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)

MONGO_URI = os.getenv("HOST_LOCAL_MONGO_URI") or os.getenv("LOCAL_MONGO_URI") or os.getenv("MONGO_URI") or "mongodb://root:root@127.0.0.1:37018/"
DB_NAME = os.getenv("FEATURE_DB_NAME", "quant_data")
COLLECTION = os.getenv("DRIFT_COLLECTION", "news_articles_company_matched_v2")
OUT_DIR = Path(os.getenv("DRIFT_OUT_DIR", "/Volumes/Data4T/rule_check/labeling_drift"))

SAMPLE_N = int(os.getenv("DRIFT_SAMPLE_N", "200"))
MAX_UNPARSED_RATE = float(os.getenv("DRIFT_MAX_UNPARSED_RATE", "0.05"))
MAX_MEAN_SHIFT = float(os.getenv("DRIFT_MAX_MEAN_SHIFT", "0.15"))
MAX_EVENT_SHIFT = float(os.getenv("DRIFT_MAX_EVENT_SHIFT", "0.12"))


def _date8_days_ago(now: datetime, days: int) -> str:
    return (now - timedelta(days=days)).strftime("%Y%m%d")


def _extract_label(doc: dict[str, Any]) -> tuple[float | None, str]:
    gd1 = doc.get("student_gd1") or {}
    if gd1.get("sentiment") is not None:
        return float(gd1["sentiment"]), str(gd1.get("event_type") or "other")
    if doc.get("llm_sentiment_final") is not None:
        return float(doc["llm_sentiment_final"]), str(doc.get("llm_event_type_a") or "other")
    return None, "missing"


def compute_drift(
    recent_docs: list[dict[str, Any]],
    baseline_docs: list[dict[str, Any]],
    now: datetime | None = None,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    r_sents: list[float] = []
    r_events: collections.Counter[str] = collections.Counter()
    r_unparsed = 0
    for d in recent_docs:
        s, ev = _extract_label(d)
        fail = (d.get("llm_parse_fail_a", 0) or 0) + (d.get("llm_parse_fail_gd1", 0) or 0)
        if s is None or fail > 0:
            r_unparsed += 1
        if s is not None:
            r_sents.append(s)
            r_events[ev] += 1

    b_sents: list[float] = []
    b_events: collections.Counter[str] = collections.Counter()
    for d in baseline_docs:
        s, ev = _extract_label(d)
        if s is not None:
            b_sents.append(s)
            b_events[ev] += 1

    def _stats(vals: list[float]) -> dict[str, float | None]:
        if not vals:
            return {"n": 0, "mean": None, "std": None, "median": None}
        return {
            "n": len(vals),
            "mean": round(statistics.fmean(vals), 4),
            "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "median": round(statistics.median(vals), 4),
        }

    r_total_ev = sum(r_events.values()) or 1
    b_total_ev = sum(b_events.values()) or 1
    all_ev = sorted(set(r_events) | set(b_events))
    event_shares = {
        ev: {
            "recent": round(r_events[ev] / r_total_ev, 4),
            "baseline": round(b_events[ev] / b_total_ev, 4),
            "diff": round(abs(r_events[ev] / r_total_ev - b_events[ev] / b_total_ev), 4),
        }
        for ev in all_ev
    }

    unparsed_rate = round(r_unparsed / max(len(recent_docs), 1), 4)
    r_st, b_st = _stats(r_sents), _stats(b_sents)
    mean_shift = (
        round(abs(r_st["mean"] - b_st["mean"]), 4)
        if r_st["mean"] is not None and b_st["mean"] is not None
        else None
    )
    max_ev_shift = max((v["diff"] for v in event_shares.values()), default=0.0)

    alerts: list[str] = []
    if not r_sents:
        alerts.append("no labeled articles in recent 30d sample")
    if unparsed_rate > MAX_UNPARSED_RATE:
        alerts.append(f"unparsed_rate={unparsed_rate:.1%} > {MAX_UNPARSED_RATE:.1%}")
    if mean_shift is not None and mean_shift > MAX_MEAN_SHIFT:
        alerts.append(f"sentiment mean_shift={mean_shift:.3f} > {MAX_MEAN_SHIFT:.3f}")
    if max_ev_shift > MAX_EVENT_SHIFT:
        alerts.append(f"max_event_share_shift={max_ev_shift:.1%} > {MAX_EVENT_SHIFT:.1%}")

    return {
        "checked_at": now.isoformat(),
        "ok": not alerts,
        "alerts": alerts,
        "sample_size": len(recent_docs),
        "baseline_size": len(baseline_docs),
        "unparsed_count": r_unparsed,
        "unparsed_rate": unparsed_rate,
        "mean_shift": mean_shift,
        "max_event_share_shift": max_ev_shift,
        "recent_sentiment": r_st,
        "baseline_sentiment": b_st,
        "event_shares": event_shares,
    }


def _notify(title: str, text: str) -> None:
    try:
        subprocess.run(
            ["osascript", "-e", f"display notification {json.dumps(text[:200])} with title {json.dumps(title)}"],
            capture_output=True,
            timeout=10,
        )
    except Exception:  # noqa: BLE001
        pass


def run_audit(now: datetime | None = None, seed: int = 42) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    col = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)[DB_NAME][COLLECTION]
    proj = {
        "_id": 0, "symbol": 1, "date": 1,
        "llm_sentiment_final": 1, "llm_event_type_a": 1,
        "llm_parse_fail_a": 1, "llm_parse_fail_gd1": 1,
        "student_gd1": 1,
    }
    d30 = _date8_days_ago(now, 30)
    d120 = _date8_days_ago(now, 120)
    rng = random.Random(seed)

    recent_pool = list(col.find({"company_match_v2.matched": {"$ne": False}, "date": {"$gte": d30}}, proj).limit(5000))
    recent_sample = rng.sample(recent_pool, min(SAMPLE_N, len(recent_pool))) if recent_pool else []

    base_pool = list(col.find({"company_match_v2.matched": {"$ne": False}, "date": {"$gte": d120, "$lt": d30}}, proj).limit(5000))
    base_sample = rng.sample(base_pool, min(SAMPLE_N * 5, len(base_pool))) if base_pool else []

    report = compute_drift(recent_sample, base_sample, now=now)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT_DIR / f"{now.strftime('%Y-%m')}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        _notify("Quant labeling drift alert", "; ".join(report["alerts"]))
    return report


if __name__ == "__main__":
    run_audit()
