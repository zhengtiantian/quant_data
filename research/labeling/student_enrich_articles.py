#!/usr/bin/env python3
"""Article labels from the distilled students (GD1 single-model default; legacy A/B supported).

Default ENRICH_PASS=GD1 uses gd1_label_v3 (Qwen3-1.7B + GD1 LoRA) and writes both student_gd1
and unified canonical fields (llm_sentiment_final, llm_event_type_a, llm_signal_strength_a,
llm_themes, llm_impacts, llm_model_a, llm_disagreement=0.0) on news_articles_company_matched_v2,
while mirroring student_gd1 onto news_articles by _id so news_linkage stays fed without a
separate shadow pass. Legacy ENRICH_PASS=A|B (Gemma-4-E2B / Qwen3-1.7B) remains supported.

Resumable: rows that already have the target label field are skipped. Rows the relevance pass
rejected (company_match_v2.matched = false) are not labelled. Poison-pill guard skips articles
that fail parsing MAX_PARSE_FAILS times.

Run under `tools/lm_session.py local` with the Python that has mlx_lm:
  ENRICH_PASS=GD1 lm_session.py local --name label-gd1 -- $STUDENT_PYTHON research/labeling/student_enrich_articles.py
Env: ENRICH_PASS (GD1|A|B), ENRICH_COLLECTION, ENRICH_LIMIT, ENRICH_INCLUDE_UNIVERSE=1 (also the 490
universe companies' rows), ENRICH_FETCH_BATCH, ENRICH_DRY_RUN=1 (label and print, write nothing).
"""
from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pymongo import MongoClient, UpdateOne

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_enrich_articles as le  # noqa: E402 - the teacher script: label vocabulary and normalisation
import mlx_students as ms  # noqa: E402

PASS = os.getenv("ENRICH_PASS", "GD1").upper()
LIMIT = int(os.getenv("ENRICH_LIMIT", "0"))
FETCH_BATCH = int(os.getenv("ENRICH_FETCH_BATCH", "512"))
DRY_RUN = os.getenv("ENRICH_DRY_RUN", "0") == "1"
INCLUDE_UNIVERSE = os.getenv("ENRICH_INCLUDE_UNIVERSE", "0") == "1"
MAX_PARSE_FAILS = int(os.getenv("ENRICH_MAX_PARSE_FAILS", "2"))
LABEL_INPUT = "title+content500"
V3_LABEL_INPUT = "v3_title+content500"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def to_label(text: str, title: str) -> dict | None:
    parsed = ms.parse_label(text)
    if parsed is None:
        return None
    event, sentiment, strength = parsed
    event = le._title_override(title, le._normalize_event_type(event))
    return {"sentiment": round(max(-1.0, min(1.0, sentiment)), 4), "event_type": event,
            "signal_strength": strength if strength in le.VALID_STRENGTHS else "low"}


def to_label_v3(text: str, title: str, others: list[str]) -> dict | None:
    """Normalise GD1 v3 label output (keeps `leadership` event type, themes, and impacts)."""
    parsed = ms.parse_label_v3(text, others)
    if parsed is None:
        return None
    raw = parsed["event_type"]
    event = "leadership" if raw.lower() == "leadership" else le._title_override(title, le._normalize_event_type(raw))
    return {
        "sentiment": round(max(-1.0, min(1.0, parsed["sentiment"])), 4),
        "event_type": event,
        "signal_strength": parsed["signal_strength"] if parsed["signal_strength"] in le.VALID_STRENGTHS else "low",
        "themes": parsed["themes"],
        "impacts": parsed["impacts"],
    }


def build_gd1_update_fields(
    doc: dict,
    label: dict,
    others: list[str],
    *,
    model_id: str,
    now: datetime,
) -> tuple[dict, dict]:
    """Build (student_gd1_subdoc, cm_set_fields) for a matched GD1-labeled article."""
    cm_meta = doc.get("company_match_v2") or {}
    rel_model = cm_meta.get("model") or "student:gd1_rel_q17"
    rel_rule = rel_model if isinstance(rel_model, str) and rel_model.startswith("key_person:") else None
    gd1_doc = {
        "relevant": True,
        "student_relevant": True,
        "rel_rule": rel_rule,
        "rel_model": rel_model,
        "label_model": model_id,
        "at": now,
        "sentiment": label["sentiment"],
        "event_type": label["event_type"],
        "signal_strength": label["signal_strength"],
        "themes": label["themes"],
        "impacts": label["impacts"],
        "others": others,
    }
    cm_fields = {
        "student_gd1": gd1_doc,
        "llm_sentiment_final": label["sentiment"],
        "llm_event_type_a": label["event_type"],
        "llm_signal_strength_a": label["signal_strength"],
        "llm_themes": label["themes"],
        "llm_impacts": label["impacts"],
        "llm_model_a": model_id,
        "llm_enriched_a_at": now,
        "llm_disagreement": 0.0,
        "llm_label_input": V3_LABEL_INPUT,
    }
    return gd1_doc, cm_fields


def main() -> None:
    if PASS not in ("A", "B", "GD1"):
        sys.exit(f"Unknown ENRICH_PASS={PASS!r}. Use GD1, A, or B.")
    client = MongoClient(le.MONGO_URI, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")
    coll = client[le.DB_NAME][le.COLLECTION]
    mirror_coll = client[le.DB_NAME]["news_articles"] if (PASS == "GD1" and le.COLLECTION == "news_articles_company_matched_v2") else None

    if PASS == "GD1":
        and_terms: list[dict] = [
            {"$or": [{"student_gd1.sentiment": {"$exists": False}}, {"student_gd1.sentiment": None}]},
            {"company_match_v2.matched": {"$ne": False}},
            {"llm_parse_fail_gd1": {"$not": {"$gte": MAX_PARSE_FAILS}}},
        ]
        if not INCLUDE_UNIVERSE:
            and_terms.append({"origin": {"$ne": "universe_backfill"}})
        else:
            and_terms.append({"$or": [{"origin": {"$ne": "universe_backfill"}}, {"company_match_v2.engine": "student"}]})
        query: dict = {"$and": and_terms}
        spec_name = "gd1_label_v3"
        fail_field = "llm_parse_fail_gd1"
    else:
        suffix = PASS.lower()
        query = {
            f"llm_sentiment_{suffix}": {"$exists": False},
            "company_match_v2.matched": {"$ne": False},
            f"llm_parse_fail_{suffix}": {"$not": {"$gte": MAX_PARSE_FAILS}},
        }
        if not INCLUDE_UNIVERSE:
            query["origin"] = {"$ne": "universe_backfill"}
        else:
            # a universe row is labelled only once the relevance student has judged it (rows promoted on
            # rules alone carry engine backfill_rules until then)
            query["$or"] = [{"origin": {"$ne": "universe_backfill"}}, {"company_match_v2.engine": "student"}]
        spec_name = f"label_{suffix}"
        fail_field = f"llm_parse_fail_{suffix}"

    total = coll.count_documents(query)
    if LIMIT:
        total = min(total, LIMIT)
    log.info("PASS=%s | articles to label: %d", PASS, total)
    if total == 0:
        return

    student = ms.Student(spec_name)
    log.info("student %s ready (batch %d)", student.id, student.batch)
    done = errors = 0
    last_id = None
    start = time.time()
    proj = {"_id": 1, "title": 1, "content": 1, "symbol": 1, "name": 1}
    if PASS == "GD1":
        proj["company_match_v2"] = 1

    while done + errors < total:
        page = dict(query)
        if last_id is not None:
            page["_id"] = {"$gt": last_id}
        docs = list(coll.find(page, proj).sort("_id", 1).limit(min(FETCH_BATCH, total - done - errors)))
        if not docs:
            break
        last_id = docs[-1]["_id"]

        if PASS == "GD1":
            others_list = [
                ms.v3_others(
                    d.get("symbol") or "",
                    d.get("title") or "",
                    "" if le.TITLE_ONLY else d.get("content") or "",
                )
                for d in docs
            ]
            prompts = [
                ms.label_v3_input(
                    d.get("symbol") or "",
                    d.get("name") or d.get("symbol") or "",
                    d.get("title") or "",
                    "" if le.TITLE_ONLY else d.get("content") or "",
                    others,
                )
                for d, others in zip(docs, others_list)
            ]
        else:
            others_list = [[] for _ in docs]
            prompts = [
                ms.label_input(
                    d.get("symbol") or "",
                    d.get("name") or d.get("symbol") or "",
                    d.get("title") or "",
                    "" if le.TITLE_ONLY else d.get("content") or "",
                )
                for d in docs
            ]

        texts = student.generate(prompts)
        now = datetime.now(timezone.utc)
        ops: list[UpdateOne] = []
        mirror_ops: list[UpdateOne] = []
        for d, text, others in zip(docs, texts, others_list):
            title = d.get("title") or ""
            label = to_label_v3(text, title, others) if PASS == "GD1" else to_label(text, title)
            if label is None:
                errors += 1
                if not DRY_RUN:
                    ops.append(UpdateOne({"_id": d["_id"]}, {"$inc": {fail_field: 1}}))
                continue
            done += 1
            if DRY_RUN:
                if done <= 20:
                    print(f"  {d.get('symbol'):6} {label['event_type']:11} {label['sentiment']:+.2f} {label['signal_strength']:6} {(d.get('title') or '')[:80]}")
                continue
            if PASS == "GD1":
                gd1_doc, cm_fields = build_gd1_update_fields(d, label, others, model_id=student.id, now=now)
                ops.append(UpdateOne({"_id": d["_id"]}, {"$set": cm_fields}))
                if mirror_coll is not None:
                    mirror_ops.append(UpdateOne({"_id": d["_id"]}, {"$set": {"student_gd1": gd1_doc}}))
            else:
                suffix = PASS.lower()
                ops.append(UpdateOne({"_id": d["_id"]}, {"$set": {
                    f"llm_sentiment_{suffix}": label["sentiment"],
                    f"llm_event_type_{suffix}": label["event_type"],
                    f"llm_signal_strength_{suffix}": label["signal_strength"],
                    f"llm_enriched_{suffix}_at": now,
                    f"llm_model_{suffix}": student.id,
                    "llm_label_input": LABEL_INPUT,
                }}))
        if ops:
            coll.bulk_write(ops, ordered=False)
        if mirror_ops and mirror_coll is not None:
            mirror_coll.bulk_write(mirror_ops, ordered=False)
        n, elapsed = done + errors, time.time() - start
        rate = n / elapsed if elapsed else 0
        log.info("[%d/%d] done=%d errors=%d | %.1f art/s | ETA %.0f min", n, total, done, errors, rate,
                 (total - n) / rate / 60 if rate else 0)
    log.info("Finished%s. %d labelled, %d unparsed, %.1f art/s", " (dry run, nothing written)" if DRY_RUN else "",
             done, errors, (done + errors) / max(time.time() - start, 1e-9))


if __name__ == "__main__":
    main()
