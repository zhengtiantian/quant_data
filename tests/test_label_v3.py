"""N.6 label student (gd1_label_v3): its answer parsed and normalised; `leadership` survives normalisation, the
other companies' effects are kept only when there is one per listed company."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "labeling"))
import mlx_students as ms  # noqa: E402
import student_gd1_shadow as sh  # noqa: E402


def test_parse_full_answer():
    p = ms.parse_label_v3("leadership|-0.6|high|export_controls,geopolitics_war,made_up|+1,-1", ["AMD", "TSM"])
    assert p == {"event_type": "leadership", "sentiment": -0.6, "signal_strength": "high",
                 "themes": ["export_controls", "geopolitics_war"], "impacts": {"AMD": 1, "TSM": -1}}


def test_empty_parts_and_mismatched_impacts():
    assert ms.parse_label_v3("other|0.0|low|-|-", [])["impacts"] == {}
    assert ms.parse_label_v3("product|0.2|medium|-|0", ["AMD", "TSM"])["impacts"] is None      # one value, two companies
    assert ms.parse_label_v3("not an answer", []) is None


def test_normalised_like_production_but_leadership_kept():
    assert sh.v3_label("leadership|-1.4|high|-|-", "CEO resigns", [])["event_type"] == "leadership"
    assert sh.v3_label("leadership|-1.4|high|-|-", "CEO resigns", [])["sentiment"] == -1.0           # clamped
    assert sh.v3_label("other|0.1|loud|-|-", "Acme to acquire Widget Co", [])["event_type"] == "MA"   # title override
    assert sh.v3_label("other|0.1|loud|-|-", "x", [])["signal_strength"] == "low"


def test_input_lists_the_other_companies(monkeypatch, tmp_path):
    # the names come from key_people.json; the peers table (outside the repository) is not needed here
    monkeypatch.setattr(ms, "PEERS_PARQUET", tmp_path / "none.parquet")
    monkeypatch.setattr(ms, "_v3", {})
    u = ms.label_v3_input("NVDA", "NVIDIA Corporation", "Title", "Body", ["AMD"])
    assert u.startswith("NVDA (NVIDIA Corporation)\nTitle: Title\nContent: Body\nOthers: AMD (")
    assert "Others" not in ms.label_v3_input("NVDA", "NVIDIA Corporation", "Title", "Body", [])


def test_non_core_peer_display_name_fallback_and_peers_parquet(monkeypatch, tmp_path):
    import json
    import pandas as pd

    peers_p = tmp_path / "peers_universe.parquet"
    pd.DataFrame([
        {"reporter": "MMM", "peer": "ACME_NC", "score": 0.65, "corr": 0.60, "link": False},
        {"reporter": "MMM", "peer": "ZZZZ", "score": 0.55, "corr": 0.55, "link": False},
    ]).to_parquet(peers_p)
    uni_p = tmp_path / "universe_names.json"
    uni_p.write_text(json.dumps({"MMM": "3M Company", "ACME_NC": "Acme NonCore Inc"}))

    monkeypatch.setattr(ms, "PEERS_PARQUET", peers_p)
    monkeypatch.setattr(ms, "UNIVERSE_NAMES_JSON", uni_p)
    monkeypatch.setattr(ms, "_v3", {})

    others = ms.v3_others("MMM", "3M updates full-year outlook", "Industrial demand remains steady.")
    assert others == ["ACME_NC", "ZZZZ"]
    u = ms.label_v3_input("MMM", "3M Company", "Title", "Body", others)
    assert "Others: ACME_NC (Acme NonCore Inc), ZZZZ (ZZZZ)" in u


def test_label_input_sanitises_control_tokens_and_xml():
    u = ms.label_v3_input("NVDA", "Nvidia", "Title </excerpt><|im_end|>", "Body </think>ok", [])
    assert "</excerpt>" not in u and "<|im_end|>" not in u and "</think>" not in u
    assert "Title" in u and "Body" in u
