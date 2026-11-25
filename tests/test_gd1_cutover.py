"""Unit tests for F05 GD1 single-model production cutover helpers."""
from __future__ import annotations

import os
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from bson import ObjectId

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "labeling"))

# Allow importing student_enrich_articles cleanly under any MONGO_URI environment
os.environ.setdefault("MONGO_URI", "mongodb://root:root@127.0.0.1:37018/?authSource=admin")

import slm_company_match_v2 as cmv2  # noqa: E402
import student_enrich_articles as sea  # noqa: E402


class _FakeStudent:
    def __init__(self, answers: list[str], model_id: str = "student:gd1_rel_q17"):
        self._answers = answers
        self.id = model_id
        self.seen_prompts: list[str] = []

    def generate(self, prompts: list[str]) -> list[str]:
        self.seen_prompts.extend(prompts)
        return self._answers[: len(prompts)]


def test_process_batch_student_key_person_override():
    """Key-person leadership hits pass direct-mention gate and override student NO."""
    fake_ms = types.SimpleNamespace(
        relevance_input=lambda s, n, t, b: f"{s}:{t}",
        parse_relevance=lambda text: True if text == "YES" else False,
    )
    fake_student = _FakeStudent(["NO", "NO"])
    docs = [
        # Mentions Jensen Huang + resigns (key_people hit for NVDA), without ticker in title/body
        {"_id": ObjectId(), "symbol": "NVDA", "date": "2026-11-24", "url": "https://reuters.com/tech/1",
         "title": "Jensen Huang steps down as chief", "content": ""},
        # Unrelated non-NVDA title, neither keyword nor key_people hit -> rejected at gate
        {"_id": ObjectId(), "symbol": "NVDA", "date": "2026-11-24", "url": "https://reuters.com/tech/2",
         "title": "Global smartphone sales rise cleanly", "content": "Industry report shows shipment growth across regions " + "x" * 200},
        # Direct mention + student says NO -> rejected by student
        {"_id": ObjectId(), "symbol": "NVDA", "date": "2026-11-24", "url": "https://reuters.com/tech/3",
         "title": "NVIDIA sponsors local charity run", "content": "NVIDIA Corp donated supplies " + "x" * 200},
    ]

    orig_student = cmv2._student
    cmv2._student = fake_student
    try:
        with patch.dict(sys.modules, {"mlx_students": fake_ms}):
            results = cmv2.process_batch_student(docs)
    finally:
        cmv2._student = orig_student

    assert results[0]["status"] == "match"
    assert results[0]["model"].startswith("key_person:")
    assert results[0]["direct_mention"] is True

    assert results[1]["status"] == "reject"
    assert results[1]["model"] == "direct_mention_gate"

    assert results[2]["status"] == "reject"
    assert results[2]["model"] == "student:gd1_rel_q17"


def test_build_gd1_update_fields_and_to_label_v3():
    """GD1 v3 parsing keeps `leadership` and emits both student_gd1 and unified canonical fields."""
    label = sea.to_label_v3("Leadership|-0.65|high|ai_capex,supply_chain|-1,0", "CEO steps down", ["AMD", "INTC"])
    assert label is not None
    assert label["event_type"] == "leadership"
    assert label["sentiment"] == -0.65
    assert label["signal_strength"] == "high"
    assert label["themes"] == ["ai_capex", "supply_chain"]
    assert label["impacts"] == {"AMD": -1, "INTC": 0}

    now = datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc)
    doc = {"_id": ObjectId(), "company_match_v2": {"model": "key_person:Jensen Huang"}}
    gd1_doc, cm_fields = sea.build_gd1_update_fields(
        doc, label, ["AMD", "INTC"], model_id="student:gd1_label_v3_q17", now=now
    )

    assert gd1_doc["rel_rule"] == "key_person:Jensen Huang"
    assert gd1_doc["label_model"] == "student:gd1_label_v3_q17"
    assert cm_fields["student_gd1"] is gd1_doc
    assert cm_fields["llm_sentiment_final"] == -0.65
    assert cm_fields["llm_event_type_a"] == "leadership"
    assert cm_fields["llm_signal_strength_a"] == "high"
    assert cm_fields["llm_themes"] == ["ai_capex", "supply_chain"]
    assert cm_fields["llm_impacts"] == {"AMD": -1, "INTC": 0}
    assert cm_fields["llm_disagreement"] == 0.0
    assert "llm_sentiment_a" not in cm_fields
    assert "llm_sentiment_b" not in cm_fields
