#!/usr/bin/env python3
"""Shared news date-range & sanity validation helpers (F02 date hygiene).

Pure Python stdlib only so every collector, labeling script, feature builder,
and offline test suite can import it without database or ML dependencies.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

DEFAULT_MIN_VALID_NEWS_DATE = "2015-01-01"
MIN_VALID_NEWS_DATE = date.fromisoformat(os.getenv("NEWS_MIN_VALID_DATE", DEFAULT_MIN_VALID_NEWS_DATE))
MIN_VALID_NEWS_DATE8 = MIN_VALID_NEWS_DATE.strftime("%Y%m%d")
MAX_FUTURE_DAYS = int(os.getenv("NEWS_MAX_FUTURE_DAYS", "1"))
MAX_PUBLISH_DRIFT_DAYS = int(os.getenv("NEWS_MAX_PUBLISH_DRIFT_DAYS", "30"))

_URL_SEP_DATE_RE = re.compile(
    r"(?:^|[/_\-.])((?:201[5-9]|202[0-9]))[/\-]([01]\d)[/\-]([0-3]\d)(?:[/_\-.]|$)"
)
_URL_COMPACT_DATE_RE = re.compile(
    r"(?:^|[/_\-.])((?:201[5-9]|202[0-9]))([01]\d)([0-3]\d)(?:[/_\-.]|$)"
)
_URL_PRE_CUTOFF_YEAR_RE = re.compile(
    r"(?:^|[/_\-.])(18\d{2}|19\d{2}|200\d|201[0-4])(?:[/_\-.]|$)"
)


def _reference_utc_date(now: datetime | date | None = None) -> date:
    if now is None:
        return datetime.now(UTC).date()
    if isinstance(now, datetime):
        return (now.astimezone(UTC) if now.tzinfo else now).date()
    if isinstance(now, date):
        return now
    raise TypeError(f"Unsupported reference date type: {type(now).__name__}")


def max_valid_news_date(now: datetime | date | None = None) -> date:
    """Upper bound for news dates (today UTC + MAX_FUTURE_DAYS)."""
    return _reference_utc_date(now) + timedelta(days=MAX_FUTURE_DAYS)


def parse_date8(value: Any) -> date | None:
    """Parse YYYYMMDD, YYYYMMDDHHMMSS, YYYY-MM-DD[...], date, or datetime -> calendar date."""
    if isinstance(value, datetime):
        return (value.astimezone(UTC) if value.tzinfo else value).date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    if (
        len(s) >= 10
        and s[4] == "-"
        and s[7] == "-"
        and s[:4].isdigit()
        and s[5:7].isdigit()
        and s[8:10].isdigit()
    ):
        digits8 = s[:4] + s[5:7] + s[8:10]
    elif len(s) >= 8 and s[:8].isdigit():
        digits8 = s[:8]
    else:
        return None
    try:
        return datetime.strptime(digits8, "%Y%m%d").date()
    except ValueError:
        return None


def is_valid_news_date(
    value: Any,
    *,
    now: datetime | date | None = None,
    min_date: date | None = None,
) -> bool:
    """True when value parses as a real calendar date within [min_date, today+MAX_FUTURE_DAYS]."""
    d = parse_date8(value)
    lo = min_date or MIN_VALID_NEWS_DATE
    return d is not None and lo <= d <= max_valid_news_date(now)


def is_plausible_publish_date(
    publish_date: Any,
    crawl_date: Any = None,
    *,
    now: datetime | date | None = None,
    max_drift_days: int = MAX_PUBLISH_DRIFT_DAYS,
) -> bool:
    """Check HTML-extracted publish_date is in range and close to the crawl date."""
    pub_d = parse_date8(publish_date)
    if pub_d is None or not (MIN_VALID_NEWS_DATE <= pub_d <= max_valid_news_date(now)):
        return False
    if crawl_date is not None:
        crawl_d = parse_date8(crawl_date)
        if crawl_d is not None and MIN_VALID_NEWS_DATE <= crawl_d <= max_valid_news_date(now):
            return abs((pub_d - crawl_d).days) <= max_drift_days
    return True


def normalize_publish_date(
    base_data: dict,
    publish_date: Any,
    *,
    now: datetime | date | None = None,
    max_drift_days: int = MAX_PUBLISH_DRIFT_DAYS,
) -> bool:
    """Overwrite GDELT crawl date with HTML publish_date only when plausible and non-midnight.

    Returns True when base_data was updated, False when base_data was left untouched.
    """
    if not publish_date:
        return False
    if not is_plausible_publish_date(
        publish_date,
        base_data.get("date"),
        now=now,
        max_drift_days=max_drift_days,
    ):
        return False
    article_publish_date = publish_date.strftime("%Y%m%d%H%M%S")
    if len(article_publish_date) == 14 and article_publish_date.isdigit():
        if article_publish_date[8:] != "000000":
            base_data["date"] = article_publish_date
            base_data["timestamp"] = article_publish_date
            base_data["publishedAt"] = publish_date.isoformat()
            return True
    return False


def extract_url_date8(url: str, *, now: datetime | date | None = None) -> str | None:
    """Extract a valid YYYYMMDD date embedded in a URL path, or None."""
    try:
        path = urlsplit(url or "").path
    except ValueError:
        path = ""
    if not path:
        return None
    for pat in (_URL_SEP_DATE_RE, _URL_COMPACT_DATE_RE):
        for match in pat.finditer(path):
            cand = f"{match.group(1)}{match.group(2)}{match.group(3)}"
            if is_valid_news_date(cand, now=now):
                return cand
    return None


def url_has_pre_cutoff_year(url: str, min_year: int = 2015) -> bool:
    """True when URL path contains an explicit standalone year < min_year."""
    try:
        path = urlsplit(url or "").path
    except ValueError:
        path = ""
    if not path:
        return False
    for match in _URL_PRE_CUTOFF_YEAR_RE.finditer(path):
        if int(match.group(1)) < min_year:
            return True
    return False
