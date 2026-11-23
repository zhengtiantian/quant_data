"""Offline unit tests for F02 news & feature date hygiene."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "research" / "labeling") not in sys.path:
    sys.path.insert(0, str(ROOT / "research" / "labeling"))

import prefilter as pf  # noqa: E402
from collectors.news import _canonical as canon  # noqa: E402
from collectors.news import date_guard as dg  # noqa: E402
from research.features import daily_symbol_features as dsf  # noqa: E402
from research.quality import data_quality_check as dqc  # noqa: E402
from tools import clean_dirty_dates as cdd  # noqa: E402

FIXED_NOW = datetime(2026, 11, 23, 12, 0, tzinfo=UTC)


def test_date_guard_parse_and_bounds():
    assert dg.max_valid_news_date(FIXED_NOW).isoformat() == "2026-11-24"
    assert dg.parse_date8("20261123") == datetime(2026, 11, 23).date()
    assert dg.parse_date8("20261123143000") == datetime(2026, 11, 23).date()
    assert dg.parse_date8("2026-11-23T14:30:00Z") == datetime(2026, 11, 23).date()
    assert dg.parse_date8("00011130093952") == datetime(1, 11, 30).date()
    assert dg.parse_date8("20201345") is None
    assert dg.parse_date8("") is None
    assert dg.parse_date8(None) is None
    assert dg.parse_date8(20261123) is None

    assert dg.is_valid_news_date("20150101", now=FIXED_NOW) is True
    assert dg.is_valid_news_date("20261124", now=FIXED_NOW) is True
    assert dg.is_valid_news_date("20261125", now=FIXED_NOW) is False
    assert dg.is_valid_news_date("20141231235959", now=FIXED_NOW) is False
    assert dg.is_valid_news_date("19350901", now=FIXED_NOW) is False
    assert dg.is_valid_news_date("20340719200000", now=FIXED_NOW) is False
    assert dg.is_valid_news_date("20201345", now=FIXED_NOW) is False

    assert dg.is_plausible_publish_date(datetime(2026, 11, 20, 10, 0), "20261121", now=FIXED_NOW) is True
    assert dg.is_plausible_publish_date(datetime(2025, 1, 1, 10, 0), "20261121", now=FIXED_NOW) is False
    assert dg.is_plausible_publish_date(datetime(2034, 7, 19, 20, 0), "20170101", now=FIXED_NOW) is False
    assert dg.is_plausible_publish_date(datetime(2026, 11, 20, 10, 0), "not-a-date", now=FIXED_NOW) is True


def test_date_guard_normalize_publish_date():
    for bad_dt in (
        datetime(2034, 7, 19, 20, 0, tzinfo=UTC),
        datetime(1969, 12, 31, 19, 0, tzinfo=UTC),
        datetime(2014, 8, 14, 23, 12, 22, tzinfo=UTC),
        datetime(2018, 1, 1, 12, 0, tzinfo=UTC),       # >30d drift from 2020 crawl
        datetime(2020, 6, 15, 0, 0, 0, tzinfo=UTC),     # midnight 000000 kept as crawl date
    ):
        base = {"date": "20200615", "timestamp": "20200615000000", "publishedAt": None}
        assert dg.normalize_publish_date(base, bad_dt, now=FIXED_NOW) is False
        assert base["date"] == "20200615"
        assert base["publishedAt"] is None

    good_base = {"date": "20200615", "timestamp": "20200615000000", "publishedAt": None}
    pub = datetime(2020, 6, 14, 15, 42, 10, tzinfo=UTC)
    assert dg.normalize_publish_date(good_base, pub, now=FIXED_NOW) is True
    assert good_base["date"] == "20200614154210"
    assert good_base["timestamp"] == "20200614154210"
    assert good_base["publishedAt"] == pub.isoformat()


def test_date_guard_url_helpers():
    assert (
        dg.extract_url_date8(
            "http://www.techtimes.com/articles/190734/20161230/apples-5-8-inch-iphone-8.htm",
            now=FIXED_NOW,
        )
        == "20161230"
    )
    assert dg.extract_url_date8("https://example.com/2025/03/14/market-wrap", now=FIXED_NOW) == "20250314"
    assert dg.extract_url_date8("https://hbr.org/1995/01/disruptive-technologies", now=FIXED_NOW) is None
    assert dg.extract_url_date8("https://example.com/2025/02/30/bad-calendar", now=FIXED_NOW) is None

    assert dg.url_has_pre_cutoff_year("https://hbr.org/1995/01/disruptive-technologies") is True
    assert dg.url_has_pre_cutoff_year("https://www.theatlantic.com/magazine/archive/1935/09/foo/") is True
    assert dg.url_has_pre_cutoff_year("http://www.techtimes.com/articles/190734/20161230/foo.htm") is False
    assert dg.url_has_pre_cutoff_year("https://example.com/2015/01/foo") is False


def test_canonical_date_valid_and_fallback():
    assert canon.canonical_date("2026-11-20T15:30:00Z") == "20261120153000"
    assert canon.canonical_date("2026-11-20T10:30:00-05:00") == "20261120153000"
    assert canon.canonical_date("2026-11-20T10:30:00") == "20261120103000"

    for bad in ("1969-12-31T19:00:00Z", "2014-12-31T23:59:59Z", "2034-07-19T20:00:00Z", None, "garbage"):
        before = (datetime.now(UTC) - timedelta(seconds=2)).strftime("%Y%m%d%H%M%S")
        got = canon.canonical_date(bad)
        after = (datetime.now(UTC) + timedelta(seconds=2)).strftime("%Y%m%d%H%M%S")
        assert len(got) == 14 and got.isdigit()
        assert before <= got <= after


def test_prefilter_date_guard(monkeypatch):
    monkeypatch.setattr(pf, "_blocked", frozenset({"biztoc.com"}))
    assert pf.junk_reason("Apple reports record quarterly revenue", "https://www.reuters.com/a", date="19350901") == "invalid_date"
    assert pf.junk_reason("Apple reports record quarterly revenue", "https://www.reuters.com/a", date="20340719") == "invalid_date"
    assert pf.junk_reason("Apple reports record quarterly revenue", "https://www.reuters.com/a", date="") == "invalid_date"
    assert pf.junk_reason("Apple reports record quarterly revenue", "https://www.reuters.com/a", date="20201345") == "invalid_date"
    assert pf.junk_reason("Apple reports record quarterly revenue", "https://www.reuters.com/a", date="20250615120000") is None
    assert pf.junk_reason("Apple reports record quarterly revenue", "https://www.reuters.com/a") is None


def test_daily_symbol_features_news_date_and_save_drops_null_trade_date(monkeypatch):
    assert dsf._extract_news_date({"date": "19900401"}) is None
    assert dsf._extract_news_date({"date": "20141231"}) is None
    assert dsf._extract_news_date({"date": "20340719200000"}) is None
    assert dsf._extract_news_date({"date": "20150101"}) == "2015-01-01"
    assert dsf._extract_news_date({"date": "20261120123000"}) == "2026-11-20"

    deleted_queries = []
    bulk_ops = []

    class _FakeFeatureCol:
        def create_index(self, *args, **kwargs):
            return None

        def delete_many(self, q):
            deleted_queries.append(q)

        def bulk_write(self, ops, ordered=False):
            bulk_ops.extend(ops)
            return SimpleNamespace(upserted_count=len(ops), modified_count=0)

    class _FakeUniverseCol:
        def find(self, *args, **kwargs):
            return [{"symbol": "AAPL", "sector": "Technology"}, {"symbol": "CFLT", "sector": "Technology"}]

    fake_db = {
        dsf.FEATURE_COLLECTION: _FakeFeatureCol(),
        dsf.UNIVERSE_COLLECTION: _FakeUniverseCol(),
    }
    monkeypatch.setattr(dsf, "create_client", lambda: {dsf.DB_NAME: fake_db})
    monkeypatch.setattr(dsf, "FEATURE_START_DATE", "2026-11-01")
    monkeypatch.setattr(dsf, "FEATURE_DROP_NULL_TRADE_DATE", True)

    base_row = {
        "name": "Test Corp",
        "article_count": 1,
        "full_count": 1,
        "title_only_count": 0,
        "url_only_count": 0,
        "full_ratio": 1.0,
        "quality_score": 0.5,
        "title_only_ratio": 0.0,
        "avg_content_length": 500.0,
        "max_content_length": 500,
        "unique_url_count": 1,
        "unique_source_count": 1,
        "unique_platform_count": 1,
        "extraction_failed_count": 0,
        "timeout_fallback_count": 0,
        "news_count_3d": 1.0,
        "news_count_5d": 1.0,
        "news_count_20d": 1.0,
        "full_count_5d": 1.0,
        "avg_full_ratio_5d": 1.0,
        "news_burst_20d": 1.0,
        "close": 100.0,
    }
    df = pd.DataFrame([
        {**base_row, "symbol": "AAPL", "date": pd.Timestamp("2026-11-20"), "trade_date": pd.Timestamp("2026-11-20")},
        {**base_row, "symbol": "CFLT", "date": pd.Timestamp("2026-11-17"), "trade_date": pd.NaT, "close": pd.NA},
    ])

    saved = dsf.save_features(df)
    assert saved == 1
    assert len(deleted_queries) == 1
    assert set(deleted_queries[0]["symbol"]["$in"]) == {"AAPL", "CFLT"}
    assert len(bulk_ops) == 1
    assert bulk_ops[0]._doc["$set"]["symbol"] == "AAPL"
    assert bulk_ops[0]._doc["$set"]["trade_date"] == "2026-11-20"

    deleted_queries.clear()
    bulk_ops.clear()
    df_all_null = df.iloc[[1]].copy()
    assert dsf.save_features(df_all_null) == 0
    assert deleted_queries[0]["symbol"]["$in"] == ["CFLT"]
    assert bulk_ops == []


def test_clean_dirty_dates_classify_dirty_doc():
    # URL has explicit date matching GKG within 30d -> uses GKG exact timestamp
    act, new_d, src = cdd.classify_dirty_doc(
        {"date": "20340719200000", "url": "http://www.techtimes.com/articles/190734/20161230/iphone-8.htm"},
        "20170115120000",
        now=FIXED_NOW,
    )
    assert (act, new_d, src) == ("repair", "20170115120000", "url+gkg_index")

    # URL has valid date without GKG hit -> repairs to URL date midnight
    act, new_d, src = cdd.classify_dirty_doc(
        {"date": "20060320200000", "url": "http://www.techtimes.com/articles/200306/20170306/iphone-8.htm"},
        None,
        now=FIXED_NOW,
    )
    assert (act, new_d, src) == ("repair", "20170306000000", "url_date")

    # Parser bug (1969 epoch / future / deadline template) without URL pre-cutoff year -> repairs via GKG
    for bad_doc in (
        {"date": "19691231190000", "url": "http://www.northcountrypublicradio.org/news/npr/462930576/powerball"},
        {"date": "20261218060000", "url": "https://capitalcounselor.com/walmart-statistics/"},
        {"date": "20140814231222", "url": "http://deadline.com/print-article/1201677231/"},
    ):
        act, new_d, src = cdd.classify_dirty_doc(bad_doc, "20221206200000", now=FIXED_NOW)
        assert (act, new_d, src) == ("repair", "20221206200000", "gkg_index_parser_bug")

    # Genuine historical archive URLs must NEVER be re-dated even if GKG indexed a later republish
    for archive_doc in (
        {"date": "19950101050000", "url": "https://hbr.org/1995/01/disruptive-technologies"},
        {"date": "19350901000000", "url": "https://www.theatlantic.com/magazine/archive/1935/09/article/"},
    ):
        act, new_d, src = cdd.classify_dirty_doc(archive_doc, "20200101120000", now=FIXED_NOW)
        assert (act, new_d, src) == ("quarantine_remove", None, "unrecoverable_or_pre2015")

    # Unrecoverable pre-2015 or epoch miss -> quarantine_remove
    act, new_d, src = cdd.classify_dirty_doc(
        {"date": "20120430025830", "url": "http://ww4report.com/node/11043"},
        "20170101120000",
        now=FIXED_NOW,
    )
    assert (act, new_d, src) == ("quarantine_remove", None, "unrecoverable_or_pre2015")


def test_data_quality_check_hygiene():
    class _CountingCol:
        def __init__(self, seq):
            self._seq = list(seq)

        def count_documents(self, query):
            return self._seq.pop(0)

    clean_db = SimpleNamespace(
        news_articles_company_matched_v2=_CountingCol([0]),
        news_articles=_CountingCol([0]),
        daily_symbol_features=_CountingCol([0, 0]),
    )
    n_res = dqc.check_news_date_hygiene(clean_db)
    f_res = dqc.check_feature_date_hygiene(clean_db)
    assert n_res["status"] == "ok" and n_res["metric"] == 0
    assert f_res["status"] == "ok" and f_res["metric"] == 0

    dirty_v2_db = SimpleNamespace(
        news_articles_company_matched_v2=_CountingCol([3]),
        news_articles=_CountingCol([2]),
        daily_symbol_features=_CountingCol([4, 5]),
    )
    n_dirty = dqc.check_news_date_hygiene(dirty_v2_db)
    assert n_dirty["status"] == "fail" and n_dirty["metric"] == 5

    warn_raw_db = SimpleNamespace(
        news_articles_company_matched_v2=_CountingCol([0]),
        news_articles=_CountingCol([2]),
    )
    n_warn = dqc.check_news_date_hygiene(warn_raw_db)
    assert n_warn["status"] == "warn" and n_warn["metric"] == 2

    f_dirty = dqc.check_feature_date_hygiene(dirty_v2_db)
    assert f_dirty["status"] == "fail" and f_dirty["metric"] == 9
