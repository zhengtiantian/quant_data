"""keyword_refresh's collateral check / auto rule and coverage_watch's weekly flags (2026-11-19)."""
import re
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import coverage_watch as cw  # noqa: E402
import keyword_refresh as kr  # noqa: E402


def test_neighbours_find_the_owner_phrase():
    titles = ["Samsung Galaxy A20 review", "Galaxy A20 price cut", "Apple A20 chip leak"]
    nb = kr._neighbours(titles, "A20")
    assert nb["before galaxy"] == 2 and nb["after chip"] == 1


def test_auto_needs_a_clean_screen_and_claude():
    base = {"tier": "add", "stories": 3, "sites": 3}
    assert kr.auto_eligible({**base, "screen": {"risks": [], "claude": {"risky": False}}})
    assert not kr.auto_eligible({**base, "screen": {"risks": [{"code": "claude"}], "claude": {"risky": True}}})
    assert not kr.auto_eligible({**base, "screen": {"risks": []}})                       # Claude did not answer
    assert not kr.auto_eligible({**base, "stories": 2, "screen": {"risks": [], "claude": {"risky": False}}})
    assert not kr.auto_eligible({**base, "tier": "weak", "screen": {"risks": [], "claude": {"risky": False}}})


def test_auto_term_caveat_and_eligible_guards():
    assert kr.auto_term_caveat("18e") == "digit_prefix"
    assert kr.auto_term_caveat("14S") == "digit_prefix"
    assert kr.auto_term_caveat("17 qpr2") == "digit_prefix"
    assert kr.auto_term_caveat("CEO Haas") == "title_prefix"
    assert kr.auto_term_caveat("CEO Nadella") == "title_prefix"
    assert kr.auto_term_caveat("HBC") == "too_short"
    assert kr.auto_term_caveat("Cybercabs", known_keywords=["Cybercab", "Tesla"]) == "plural_duplicate"
    assert kr.auto_term_caveat("Nemotron", known_keywords=["Nvidia"]) is None
    assert kr.auto_term_caveat("M365", known_keywords=["Microsoft"]) is None

    clean_screen = {"risks": [], "claude": {"risky": False}}
    base = {"tier": "add", "stories": 4, "sites": 4, "screen": clean_screen, "current_keywords": ["Tesla", "Cybercab"]}
    assert not kr.auto_eligible({**base, "term": "18e"})
    assert not kr.auto_eligible({**base, "term": "CEO Haas"})
    assert not kr.auto_eligible({**base, "term": "Cybercabs"})
    assert kr.auto_eligible({**base, "term": "Nemotron"})


def test_auto_reject_reason_targets_high_risk_only():
    assert kr.auto_reject_reason({"tier": "add", "screen": {"risks": [{"code": "claude"}, {"code": "history"}]}}) is not None
    assert kr.auto_reject_reason({"tier": "weak", "screen": {"risks": [{"code": "flood"}]}}) is not None
    assert kr.auto_reject_reason({"tier": "add", "screen": {"risks": [{"code": "claude"}]}}) is None
    assert kr.auto_reject_reason({"tier": "add", "screen": {"risks": []}}) is None
    assert kr.auto_reject_reason({"tier": "model_none", "screen": {"risks": [{"code": "flood"}]}}) is None


def test_audit_verdict_does_not_confirm_zero_hit_terms():
    assert kr.audit_verdict(by="auto", age=14, brought_in=0, kept=0, per_week=0.0) == ("idle", None)
    assert kr.audit_verdict(by="auto", age=20, brought_in=5, kept=5, per_week=1.8) == ("idle", None)
    assert kr.audit_verdict(by="auto", age=30, brought_in=0, kept=0, per_week=0.0)[0] == "revert"
    assert kr.audit_verdict(by="auto", age=14, brought_in=12, kept=8, per_week=6.0) == ("confirmed", None)
    assert kr.audit_verdict(by="auto", age=5, brought_in=10, kept=2, per_week=14.0)[0] == "revert"
    assert kr.audit_verdict(by="user", age=5, brought_in=10, kept=2, per_week=14.0) == ("poor", None)


def test_is_proposal_expired():
    today = date(2026, 11, 28)
    recent = {"2026-11-21", "2026-11-28"}
    assert kr.is_proposal_expired("2026-11-04", recent, today=today) is True
    assert kr.is_proposal_expired("2026-11-21", recent, today=today) is False
    assert kr.is_proposal_expired("2026-11-14", recent, today=today) is False


def test_attribute_gate_triggers():
    docs = [
        {"title": "Anthropic IPO Oversubscribed", "content": ""},
        {"title": "Anthropic's big IPO", "content": "AI startups"},
        {"title": "Bedtime room deals", "content": ""},
    ]
    patterns = [
        ("IPO", re.compile(r"(?<!\w)IPO(?!\w)", re.I)),
        ("Airbnb", re.compile(r"(?<!\w)Airbnb(?!\w)", re.I)),
    ]
    assert cw.attribute_gate_triggers(docs, patterns) == {"IPO": 2}


def _frames(days, kept_last_week):
    c, k = [], []
    for i, d in enumerate(days):
        c.append({"symbol": "AAA", "day": d, "n": 20})
        k.append({"symbol": "AAA", "day": d, "n": 10 if i < len(days) - 7 else kept_last_week})
    return pd.DataFrame(c), pd.DataFrame(k)


def test_coverage_flags_a_collapse_and_not_a_steady_week():
    asof = datetime(2026, 11, 19)
    days = pd.date_range("2026-09-01", "2026-11-18").strftime("%Y%m%d")
    c, k = _frames(days, 10)
    assert cw.evaluate(c, k, asof, ["AAA"])["AAA"]["flags"] == []
    c, k = _frames(days, 1)
    codes = {f["code"] for f in cw.evaluate(c, k, asof, ["AAA"])["AAA"]["flags"]}
    assert {"kept_drop", "keep_rate_drop"} <= codes
