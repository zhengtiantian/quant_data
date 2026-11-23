"""Unit tests for the tiered 593-stock universe sync, core guards, and batched price helpers."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from tests.conftest import FakeCollection
from tools import sync_universe_593
from research.models import earnings_policy

_PRICE_MOD_PATH = (
    Path(__file__).resolve().parents[1] / "collectors" / "stock" / "price" / "10y_1d_history_collector.py"
)
_SPEC = importlib.util.spec_from_file_location("history_collector_10y", _PRICE_MOD_PATH)
history_collector = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(history_collector)


def test_core_guard_filter_excludes_extended_keeps_legacy_and_core():
    col = FakeCollection([
        {"symbol": "NVDA", "tier": "core"},
        {"symbol": "AAPL"},                  # legacy row without tier stays in core set
        {"symbol": "AAL", "tier": "extended"},
    ])
    selected = [d["symbol"] for d in col.find({"tier": {"$ne": "extended"}})]
    assert selected == ["NVDA", "AAPL"]


def test_build_extended_docs_resolves_sector_and_sync_updates_unknown(tmp_path):
    rules_dir = tmp_path / "company_rules"
    rules_dir.mkdir()
    (rules_dir / "NVDA.json").write_text(json.dumps({"symbol": "NVDA", "name": "NVIDIA"}), encoding="utf-8")
    (rules_dir / "AAL.json").write_text(json.dumps({"symbol": "AAL", "name": "American Airlines"}), encoding="utf-8")
    (rules_dir / "BRK-B.json").write_text(json.dumps({"symbol": "BRK-B", "name": "Berkshire Hathaway"}), encoding="utf-8")
    (rules_dir / "FISV.json").write_text(json.dumps({"symbol": "FISV", "name": "Fiserv"}), encoding="utf-8")
    names_file = tmp_path / "names.json"
    names_file.write_text(
        json.dumps({
            "AAL": {"name": "American Airlines", "sector": "Industrials"},
            "BRK.B": {"name": "Berkshire Hathaway", "sector": "Financial Services"},
            "FISV": {"name": "Fiserv", "sector": None},
        }),
        encoding="utf-8",
    )

    sector_map = sync_universe_593.load_sector_map(names_file)
    docs = sync_universe_593.build_extended_docs(
        rules_dir,
        core_symbols={"NVDA"},
        index_map={"BRK-B": "SP500"},
        sector_map=sector_map,
    )
    assert [d["symbol"] for d in docs] == ["AAL", "BRK-B", "FISV"]
    by_sym = {d["symbol"]: d for d in docs}
    assert by_sym["AAL"]["sector"] == "Industrials"
    assert by_sym["BRK-B"]["sector"] == "Financial Services"
    assert by_sym["BRK-B"]["index"] == "SP500"
    assert by_sym["FISV"]["sector"] == "Unknown"

    captured_ops = []

    class _FakeUniverseCol(FakeCollection):
        def create_index(self, *args, **kwargs):
            return None

        def update_many(self, *args, **kwargs):
            return None

        def bulk_write(self, ops, ordered=False):
            captured_ops.extend(ops)
            return SimpleNamespace(upserted_count=0, modified_count=len(ops))

        def count_documents(self, q):
            return 1 if q.get("tier") == "core" else len(docs)

    fake_db = {"stock_universe": _FakeUniverseCol([{"symbol": "NVDA", "tier": "core"}])}
    res = sync_universe_593.sync_universe(
        fake_db,
        rules_dir=rules_dir,
        membership_path=tmp_path / "missing_membership.parquet",
        names_path=names_file,
    )
    assert res["total"] == 4
    ops_by_sym = {op._filter["symbol"]: op._doc for op in captured_ops}
    assert ops_by_sym["AAL"]["$set"]["sector"] == "Industrials"
    assert "sector" not in ops_by_sym["AAL"]["$setOnInsert"]
    assert "sector" not in ops_by_sym["FISV"]["$set"]
    assert ops_by_sym["FISV"]["$setOnInsert"]["sector"] == "Unknown"


def test_price_helpers_normalize_dot_tickers_and_benchmarks():
    assert "SPY" in history_collector.BENCHMARKS
    assert "QQQ" in history_collector.BENCHMARKS
    assert history_collector.to_yf_symbol("BRK.B") == "BRK-B"
    assert history_collector.to_yf_symbol("aal") == "AAL"

    idx = pd.to_datetime(["2026-11-19 00:00:00-05:00", "2026-11-20 00:00:00-05:00"])
    cols = pd.MultiIndex.from_tuples([
        ("BRK-B", "Open"), ("BRK-B", "High"), ("BRK-B", "Low"), ("BRK-B", "Close"), ("BRK-B", "Volume"),
        ("AAL", "Open"), ("AAL", "High"), ("AAL", "Low"), ("AAL", "Close"), ("AAL", "Volume"),
    ])
    df = pd.DataFrame(
        [[500.0, 505.0, 498.0, 504.0, 1000, 14.0, 14.5, 13.8, 14.2, 2000],
         [504.0, 506.0, 501.0, 502.0, 1100, 14.2, 14.8, 14.1, 14.7, 2500]],
        index=idx,
        columns=cols,
    )
    frames = history_collector.extract_batch_frames(df, {"BRK-B": "BRK.B", "AAL": "AAL"})
    assert set(frames) == {"BRK.B", "AAL"}
    recs = history_collector.df_to_records("BRK.B", frames["BRK.B"], collected_at="2026-11-22T00:00:00+00:00")
    assert len(recs) == 2
    assert recs[0]["symbol"] == "BRK.B"
    assert recs[0]["timestamp"] == "2026-11-19T00:00:00+00:00"
    assert recs[1]["close"] == 502.0


def test_save_history_uses_set_for_yahoo_and_set_on_insert_for_seed(monkeypatch):
    recorded = []

    class _FakePriceCol:
        def create_index(self, *args, **kwargs):
            return None

        def bulk_write(self, ops, ordered=False):
            recorded.append(ops)
            return SimpleNamespace(upserted_count=len(ops), modified_count=1)

    monkeypatch.setattr(history_collector, "get_client", lambda: {"quant_data": {"stock_prices_history": _FakePriceCol()}})
    rec = [{"symbol": "AAPL", "timestamp": "2026-11-20T00:00:00+00:00", "close": 230.0}]

    assert history_collector.save_history(rec, overwrite=True) == 2
    assert "$set" in recorded[0][0]._doc
    assert history_collector.save_history(rec, overwrite=False) == 1
    assert "$setOnInsert" in recorded[1][0]._doc


def test_earnings_policy_excludes_extended_by_default(monkeypatch):
    monkeypatch.delenv("EP_INCLUDE_UNIVERSE", raising=False)
    q_default = earnings_policy.universe_query()
    col = FakeCollection([
        {"symbol": "NVDA", "tier": "core"},
        {"symbol": "AAL", "tier": "extended"},
    ])
    assert [d["symbol"] for d in col.find(q_default)] == ["NVDA"]
    monkeypatch.setenv("EP_INCLUDE_UNIVERSE", "1")
    assert [d["symbol"] for d in col.find(earnings_policy.universe_query())] == ["NVDA", "AAL"]
