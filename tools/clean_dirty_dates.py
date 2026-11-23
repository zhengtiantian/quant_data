#!/usr/bin/env python3
"""Backfill cleanup for historical out-of-range news & feature dates (F02).

Repairs HTML-parser / template bugs where a trustworthy 2015+ date can be
recovered from URL paths or GDELT `gkg_index`, quarantines unrecoverable/pre-2015
rows in `news_articles` (non-destructive audit trail), removes them from
`news_articles_company_matched_v2`, cleans pre-2015 / null-`trade_date` rows
from `daily_symbol_features`, and synchronizes Qdrant `news_v1` sequentially in
small batches.

Usage:
  .venv311/bin/python tools/clean_dirty_dates.py --dry-run
  .venv311/bin/python tools/clean_dirty_dates.py --apply
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from collectors.news.date_guard import (  # noqa: E402
    MAX_PUBLISH_DRIFT_DAYS,
    MIN_VALID_NEWS_DATE8,
    extract_url_date8,
    is_valid_news_date,
    max_valid_news_date,
    parse_date8,
    url_has_pre_cutoff_year,
)

MONGO_URI = os.getenv("LOCAL_MONGO_URI", "mongodb://root:root@127.0.0.1:37018/")
DB_NAME = os.getenv("FEATURE_DB_NAME", "quant_data")
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:26333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "news_v1")
QDRANT_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")

MONGO_BATCH = 500
QDRANT_RETRIEVE_BATCH = 200
QDRANT_DELETE_BATCH = 500


def _iso_utc_from_date14(date14: str) -> str:
    s = (date14 or "").strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) == 8:
        digits = f"{digits}000000"
    dt = datetime.strptime(digits[:14], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    return dt.isoformat()


def _to_date14(value: str) -> str:
    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    if len(digits) >= 14:
        return digits[:14]
    parsed = parse_date8(value)
    assert parsed is not None
    return f"{parsed.strftime('%Y%m%d')}000000"


def _build_bad_date_query(max_date8: str) -> dict[str, Any]:
    return {
        "$or": [
            {"date": {"$lt": MIN_VALID_NEWS_DATE8}},
            {"date": {"$gt": f"{max_date8}999999"}},
            {"date": {"$not": {"$type": "string"}}},
            {"date": {"$not": {"$regex": r"^(201[5-9]|202[0-9])\d{4}"}}},
        ]
    }


def _is_parser_bug_doc(doc: dict[str, Any], max_date8: str) -> bool:
    raw_date = str(doc.get("date") or "").strip()
    url = str(doc.get("url") or "").lower()
    parsed = parse_date8(raw_date)
    if parsed is not None and parsed.strftime("%Y%m%d") > max_date8:
        return True
    if len(raw_date) >= 4 and raw_date[:4].isdigit():
        if int(raw_date[:4]) < 1971:
            return True
    if raw_date == "20140814231222" and "deadline.com" in url:
        return True
    return False


def classify_dirty_doc(
    doc: dict[str, Any],
    gkg_ts: str | None,
    *,
    now: datetime | date | None = None,
) -> tuple[str, str | None, str]:
    """Classify an out-of-range news document into ('repair', new_date14, source)
    or ('quarantine_remove', None, reason).
    """
    max_date8 = max_valid_news_date(now).strftime("%Y%m%d")
    url = str(doc.get("url") or "")

    gkg_valid = bool(gkg_ts and is_valid_news_date(gkg_ts, now=now))
    gkg_date = parse_date8(gkg_ts) if gkg_valid else None

    url_date8 = extract_url_date8(url, now=now)
    if url_date8 is not None:
        url_date = parse_date8(url_date8)
        if gkg_valid and gkg_date is not None and url_date is not None:
            if abs((gkg_date - url_date).days) <= MAX_PUBLISH_DRIFT_DAYS:
                return ("repair", _to_date14(gkg_ts), "url+gkg_index")
        return ("repair", f"{url_date8}000000", "url_date")

    if (
        not url_has_pre_cutoff_year(url)
        and gkg_valid
        and gkg_ts is not None
        and _is_parser_bug_doc(doc, max_date8)
    ):
        return ("repair", _to_date14(gkg_ts), "gkg_index_parser_bug")

    return ("quarantine_remove", None, "unrecoverable_or_pre2015")


def _lookup_gkg_dates(db, urls: list[str], *, now: datetime | date | None = None) -> dict[str, str]:
    unique_urls = sorted({u for u in urls if u})
    out: dict[str, str] = {}
    for i in range(0, len(unique_urls), MONGO_BATCH):
        chunk = unique_urls[i : i + MONGO_BATCH]
        for row in db.gkg_index.find({"url": {"$in": chunk}}, {"url": 1, "ts": 1}):
            u = row.get("url")
            ts = str(row.get("ts") or "").strip()
            if not u or not is_valid_news_date(ts, now=now):
                continue
            prev = out.get(u)
            if prev is None or ts < prev:
                out[u] = ts
    return out


def _collect_dirty_docs(col, max_date8: str, *, now: datetime | date | None = None) -> list[dict[str, Any]]:
    proj = {"_id": 1, "url": 1, "date": 1, "symbol": 1, "origin": 1, "date_out_of_range": 1}
    docs = []
    for doc in col.find(_build_bad_date_query(max_date8), proj).batch_size(1000):
        if not is_valid_news_date(doc.get("date"), now=now):
            docs.append(doc)
    return docs


def _qdrant_point_id(mongo_id: Any) -> str:
    return str(uuid.uuid5(QDRANT_NAMESPACE, str(mongo_id)))


def run_cleanup(*, apply: bool = False, skip_qdrant: bool = False, skip_features: bool = False) -> dict[str, Any]:
    from pymongo import MongoClient, UpdateOne

    now = datetime.now(UTC)
    now_iso = now.isoformat()
    max_d = max_valid_news_date(now)
    max_date8 = max_d.strftime("%Y%m%d")
    max_date_iso = max_d.isoformat()

    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=10000)
    db = client[DB_NAME]

    raw_dirty = _collect_dirty_docs(db.news_articles, max_date8, now=now)
    v2_dirty = _collect_dirty_docs(db.news_articles_company_matched_v2, max_date8, now=now)
    all_urls = [d.get("url") for d in raw_dirty] + [d.get("url") for d in v2_dirty]
    gkg_map = _lookup_gkg_dates(db, all_urls, now=now)

    raw_actions = Counter()
    v2_actions = Counter()
    raw_repair_ops: list[UpdateOne] = []
    raw_quarantine_ops: list[UpdateOne] = []
    v2_repair_ops: list[UpdateOne] = []
    v2_delete_ids: list[Any] = []
    qdrant_repairs: list[tuple[str, str]] = []
    qdrant_deletes: list[str] = []

    for doc in raw_dirty:
        action, new_date, source = classify_dirty_doc(doc, gkg_map.get(doc.get("url") or ""), now=now)
        raw_actions[(action, source)] += 1
        if action == "repair" and new_date is not None:
            raw_repair_ops.append(
                UpdateOne(
                    {"_id": doc["_id"]},
                    {
                        "$set": {
                            "date": new_date,
                            "timestamp": new_date,
                            "publishedAt": _iso_utc_from_date14(new_date),
                            "date_repaired_from": doc.get("date"),
                            "date_repair_source": source,
                            "date_repaired_at": now_iso,
                        },
                        "$unset": {"date_out_of_range": "", "date_quarantined_at": ""},
                    },
                )
            )
        elif not doc.get("date_out_of_range"):
            raw_quarantine_ops.append(
                UpdateOne(
                    {"_id": doc["_id"]},
                    {
                        "$set": {
                            "date_out_of_range": True,
                            "date_quarantined_at": now_iso,
                        }
                    },
                )
            )

    for doc in v2_dirty:
        action, new_date, source = classify_dirty_doc(doc, gkg_map.get(doc.get("url") or ""), now=now)
        v2_actions[(action, source)] += 1
        pid = _qdrant_point_id(doc["_id"])
        if action == "repair" and new_date is not None:
            v2_repair_ops.append(
                UpdateOne(
                    {"_id": doc["_id"]},
                    {
                        "$set": {
                            "date": new_date,
                            "timestamp": new_date,
                            "publishedAt": _iso_utc_from_date14(new_date),
                            "date_repaired_from": doc.get("date"),
                            "date_repair_source": source,
                            "date_repaired_at": now_iso,
                        }
                    },
                )
            )
            qdrant_repairs.append((pid, new_date))
        else:
            v2_delete_ids.append(doc["_id"])
            qdrant_deletes.append(pid)

    feat_pre2015 = 0
    feat_future = 0
    feat_null_td = 0
    feat_query = {
        "$or": [
            {"date": {"$lt": "2015-01-01"}},
            {"date": {"$gt": max_date_iso}},
            {"trade_date": None},
            {"trade_date": {"$exists": False}},
        ]
    }
    if not skip_features:
        feat_pre2015 = db.daily_symbol_features.count_documents({"date": {"$lt": "2015-01-01"}})
        feat_future = db.daily_symbol_features.count_documents({"date": {"$gt": max_date_iso}})
        feat_null_td = db.daily_symbol_features.count_documents(
            {"$or": [{"trade_date": None}, {"trade_date": {"$exists": False}}]}
        )

    summary: dict[str, Any] = {
        "mode": "apply" if apply else "dry-run",
        "max_valid_date8": max_date8,
        "raw_dirty": len(raw_dirty),
        "raw_breakdown": {f"{a}:{s}": c for (a, s), c in sorted(raw_actions.items())},
        "raw_repair_ops": len(raw_repair_ops),
        "raw_quarantine_ops": len(raw_quarantine_ops),
        "v2_dirty": len(v2_dirty),
        "v2_breakdown": {f"{a}:{s}": c for (a, s), c in sorted(v2_actions.items())},
        "v2_repair_ops": len(v2_repair_ops),
        "v2_delete_count": len(v2_delete_ids),
        "features_to_delete": {
            "pre_2015": feat_pre2015,
            "future": feat_future,
            "null_or_missing_trade_date": feat_null_td,
        },
        "applied": {},
    }

    if not apply:
        if not skip_qdrant:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models as qm

            qc = QdrantClient(url=QDRANT_URL, timeout=60)
            q_filter = qm.Filter(
                should=[
                    qm.FieldCondition(key="date_int", range=qm.Range(lt=int(MIN_VALID_NEWS_DATE8))),
                    qm.FieldCondition(key="date_int", range=qm.Range(gt=int(max_date8))),
                ]
            )
            summary["qdrant_out_of_range_before"] = qc.count(
                collection_name=QDRANT_COLLECTION, count_filter=q_filter, exact=True
            ).count
        return summary

    # Execute strictly sequentially in bounded batches to protect Docker RAM.
    raw_modified = 0
    for ops in (raw_repair_ops, raw_quarantine_ops):
        for i in range(0, len(ops), MONGO_BATCH):
            res = db.news_articles.bulk_write(ops[i : i + MONGO_BATCH], ordered=False)
            raw_modified += int(res.modified_count)

    v2_repaired = 0
    for i in range(0, len(v2_repair_ops), MONGO_BATCH):
        res = db.news_articles_company_matched_v2.bulk_write(v2_repair_ops[i : i + MONGO_BATCH], ordered=False)
        v2_repaired += int(res.modified_count)

    v2_deleted = 0
    for i in range(0, len(v2_delete_ids), MONGO_BATCH):
        res = db.news_articles_company_matched_v2.delete_many({"_id": {"$in": v2_delete_ids[i : i + MONGO_BATCH]}})
        v2_deleted += int(res.deleted_count)

    feat_deleted = 0
    if not skip_features:
        feat_deleted = int(db.daily_symbol_features.delete_many(feat_query).deleted_count)

    qdrant_repaired = 0
    qdrant_deleted_by_id = 0
    qdrant_sweep_deleted = 0
    if not skip_qdrant:
        from qdrant_client import QdrantClient
        from qdrant_client.http import models as qm

        qc = QdrantClient(url=QDRANT_URL, timeout=120)

        repair_map = dict(qdrant_repairs)
        repair_ids = list(repair_map.keys())
        for i in range(0, len(repair_ids), QDRANT_RETRIEVE_BATCH):
            chunk = repair_ids[i : i + QDRANT_RETRIEVE_BATCH]
            existing = qc.retrieve(
                collection_name=QDRANT_COLLECTION,
                ids=chunk,
                with_payload=False,
                with_vectors=False,
            )
            for pt in existing:
                pid = str(pt.id)
                new_date = repair_map[pid]
                qc.set_payload(
                    collection_name=QDRANT_COLLECTION,
                    payload={"date": new_date, "date_int": int(new_date[:8])},
                    points=[pid],
                    wait=True,
                )
                qdrant_repaired += 1

        for i in range(0, len(qdrant_deletes), QDRANT_DELETE_BATCH):
            chunk = qdrant_deletes[i : i + QDRANT_DELETE_BATCH]
            existing = qc.retrieve(
                collection_name=QDRANT_COLLECTION,
                ids=chunk,
                with_payload=False,
                with_vectors=False,
            )
            existing_ids = [str(pt.id) for pt in existing]
            if existing_ids:
                qc.delete(
                    collection_name=QDRANT_COLLECTION,
                    points_selector=qm.PointIdsList(points=existing_ids),
                    wait=True,
                )
                qdrant_deleted_by_id += len(existing_ids)

        bad_filter = qm.Filter(
            should=[
                qm.FieldCondition(key="date_int", range=qm.Range(lt=int(MIN_VALID_NEWS_DATE8))),
                qm.FieldCondition(key="date_int", range=qm.Range(gt=int(max_date8))),
            ]
        )
        remaining_bad = qc.count(collection_name=QDRANT_COLLECTION, count_filter=bad_filter, exact=True).count
        if remaining_bad > 0:
            qc.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=qm.FilterSelector(filter=bad_filter),
                wait=True,
            )
            qdrant_sweep_deleted = remaining_bad

    summary["applied"] = {
        "news_articles_modified": raw_modified,
        "matched_v2_repaired": v2_repaired,
        "matched_v2_deleted": v2_deleted,
        "daily_symbol_features_deleted": feat_deleted,
        "qdrant_repaired": qdrant_repaired,
        "qdrant_deleted_by_id": qdrant_deleted_by_id,
        "qdrant_sweep_deleted": qdrant_sweep_deleted,
    }
    return summary


def main() -> int:
    import json

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report counts without writing (default)")
    mode.add_argument("--apply", action="store_true", help="execute cleanup in MongoDB and Qdrant")
    ap.add_argument("--skip-qdrant", action="store_true", help="skip Qdrant news_v1 sync")
    ap.add_argument("--skip-features", action="store_true", help="skip daily_symbol_features cleanup")
    args = ap.parse_args()

    res = run_cleanup(apply=args.apply, skip_qdrant=args.skip_qdrant, skip_features=args.skip_features)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
