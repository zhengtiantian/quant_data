"""N.6 step 3 (2026-11-14): when a storyline is hot enough for Claude to judge.

Checked every 30 minutes (after quant_intraday_news) over the storylines of storylines.py. Only articles
marked `progress` count: a repeat is the same story again, filler says nothing new (noise audit of
2026-11-14). A storyline is hot at time t when, over the 24 hours before t,
  burst       it has at least MIN_PROGRESS progress articles from at least MIN_SITES different sites, and at
              least RATIO times its own daily average of the 7 days before. A storyline that runs every day
              (an earnings-season bucket with 2-9 articles a day) is measured against itself and stays quiet;
              a storyline opened in the last day has no history, so the first two conditions alone decide.
  leadership  at least LEAD_PROGRESS progress articles from LEAD_SITES sites name a key person of the company
              together with a leadership event (key_people: resigns, affair, probe, joins a rival...).
After its first firing a storyline fires again only when the story escalates (at least ESCALATE times, and ESCALATE_MIN
articles more than, the 24-hour progress count of its last firing, the Huang affair going from a report to a board probe to a
resignation), at least LINE_GAP after that firing, or when it is hot again more than QUIET_DAYS after
it; otherwise a storyline that stays hot fires at every check. One symbol is judged at most once per
SYMBOL_GAP, and the storylines hot at that check are judged together (the Huang affair ran as five
storylines at once); a storyline that turns hot in between waits for the next judgment of its symbol.
Articles filed under another company (the `cross` source of step 6) count toward firing only when the label
student gives this symbol its strongest effect (impact +-2); the rest stay in the storyline as context for the
judge. Counting them all doubled the triggers in the 10/29..11/15 replay (103 -> 202, 85 of the new ones led by
other companies' news: one company's scandal firing two of its peers a dozen times each); with the gate it is 115, the same
as without the cross source (2026-11-15).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

import storylines as sl
from storylines import key_people

MIN_PROGRESS, MIN_SITES, RATIO, BASE_DAYS = 5, 3, 3.0, 7
LEAD_PROGRESS, LEAD_SITES = 2, 2
ESCALATE, ESCALATE_MIN, QUIET_DAYS = 2.0, 5, 3
LINE_GAP, SYMBOL_GAP = timedelta(hours=6), timedelta(hours=2)
CROSS_FIRES = 1.0       # |sentiment| of a cross article (impact / 2) needed to count toward firing

V3_THEMES = (
    "ai_capex", "ai_policy", "memory_cycle", "export_controls", "tariffs_trade",
    "rates_inflation", "elections_policy", "geopolitics_war", "energy_oil", "antitrust",
    "supply_chain", "consumer_demand", "health_policy", "crypto",
)
MATERIAL_THEMES = frozenset(V3_THEMES)
MIN_THEMED_PROGRESS = 2
MIN_HIGH_PROGRESS = 2
MIN_SPILLOVER_PROGRESS = 2
UNLABELED_MIN_PROGRESS = 8
UNLABELED_MIN_SITES = 4
MAX_PER_SYMBOL_DAY = 2
MAX_PER_SYMBOL_DAY_ESCALATION = 3


@dataclass
class Hot:
    storyline: str
    reason: str            # burst | leadership | new
    n24: int               # progress articles in the last 24 hours
    sites24: int
    base: float            # progress per day over the BASE_DAYS before
    themes: list[str] = field(default_factory=list)
    spillover_count: int = 0
    high_count: int = 0


@dataclass
class Trigger:
    at: datetime
    symbol: str
    hot: list[Hot] = field(default_factory=list)


def counts(a: sl.Article) -> bool:
    """Whether an article counts toward firing: new progress, and from another company only at the strongest effect."""
    return a.mark == "progress" and (a.src != "cross" or abs(a.sentiment or 0.0) >= CROSS_FIRES)


def _leadership(a: sl.Article) -> bool:
    return bool(a.person) and bool(key_people.EVENT.search(a.title))


def _v3_metrics(last: list[sl.Article]) -> tuple[list[str], int, int, int]:
    """Summarize v3 theme, signal strength, and spillover counts across recent progress articles."""
    theme_counts: Counter = Counter()
    n_themed = 0
    n_high = 0
    n_spillover = 0
    for a in last:
        ths = [t for t in (getattr(a, "themes", None) or []) if t in MATERIAL_THEMES]
        if ths:
            n_themed += 1
            theme_counts.update(ths)
        if (a.strength or 0) >= 2:
            n_high += 1
        impacts = getattr(a, "impacts", None) or {}
        if a.src == "cross" or any(abs(v) >= 1 for v in impacts.values()):
            n_spillover += 1
    top_themes = [t for t, _ in theme_counts.most_common(4)]
    return top_themes, n_themed, n_high, n_spillover


def _v3_signal_ok(last: list[sl.Article], sites: int) -> tuple[bool, list[str], int, int]:
    """Filter burst/new triggers using gd1_label_v3 themes, strength, and spillover features."""
    top_themes, n_themed, n_high, n_spillover = _v3_metrics(last)
    if (
        n_themed >= MIN_THEMED_PROGRESS
        or n_high >= MIN_HIGH_PROGRESS
        or n_spillover >= MIN_SPILLOVER_PROGRESS
        or (n_themed >= 1 and n_high >= 1)
    ):
        return True, top_themes, n_spillover, n_high
    unlabeled = all(
        a.strength is None and not getattr(a, "themes", None) and not getattr(a, "impacts", None)
        for a in last
    )
    if unlabeled and len(last) >= UNLABELED_MIN_PROGRESS and sites >= UNLABELED_MIN_SITES:
        return True, top_themes, n_spillover, n_high
    return False, top_themes, n_spillover, n_high


def symbol_capped(recent_times: list[datetime], now: datetime, hot: list[Hot]) -> bool:
    """Enforce per-symbol daily trigger budget (higher limit only when at least one storyline escalated)."""
    in_24h = sum(1 for ts in recent_times if now - timedelta(days=1) <= ts < now)
    limit = MAX_PER_SYMBOL_DAY_ESCALATION if any(h.reason.endswith("+escalation") for h in hot) else MAX_PER_SYMBOL_DAY
    return in_24h >= limit


def hot_at(line: sl.Storyline, t: datetime) -> Hot | None:
    """Whether `line` is hot at `t`, using only articles collected before `t`."""
    day = timedelta(days=1)
    prog = [a for a in line.articles if counts(a) and a.at < t]
    last = [a for a in prog if a.at >= t - day]
    if not last:
        return None
    sites = len({a.domain for a in last})
    top_themes, _, n_high, n_spillover = _v3_metrics(last)
    lead = [a for a in last if _leadership(a)]
    if len(lead) >= LEAD_PROGRESS and len({a.domain for a in lead}) >= LEAD_SITES:
        return Hot(line.id, "leadership", len(last), sites, 0.0, top_themes, n_spillover, n_high)
    if len(last) < MIN_PROGRESS or sites < MIN_SITES:
        return None
    since = max(t - day - timedelta(days=BASE_DAYS), line.first_at)
    span = (t - day - since).total_seconds() / 86400
    if span < 1:
        ok, top_themes, n_spillover, n_high = _v3_signal_ok(last, sites)
        return Hot(line.id, "new", len(last), sites, 0.0, top_themes, n_spillover, n_high) if ok else None
    base = sum(1 for a in prog if since <= a.at < t - day) / span
    if len(last) >= RATIO * max(base, 1.0):
        ok, top_themes, n_spillover, n_high = _v3_signal_ok(last, sites)
        return Hot(line.id, "burst", len(last), sites, round(base, 1), top_themes, n_spillover, n_high) if ok else None
    return None


def fire(lines: list[sl.Storyline], t: datetime,
         prev_of: Callable[[sl.Storyline], tuple[datetime, int] | None]) -> list[Hot]:
    """The storylines of one symbol that fire at check `t`. `prev_of(line)` gives the (time, n24) of the
    line's last firing, or None: the replay keeps them in a dict, the live job reads them back from its
    stored judgments. The caller applies SYMBOL_GAP."""
    hot = []
    for l in lines:
        if l.first_at >= t or l.last_at < t - timedelta(days=1):
            continue
        h = hot_at(l, t)
        if not h:
            continue
        prev = prev_of(l)
        escalated = bool(prev) and h.n24 >= ESCALATE * prev[1] and h.n24 - prev[1] >= ESCALATE_MIN
        if prev and not ((escalated and t - prev[0] >= LINE_GAP) or t - prev[0] > timedelta(days=QUIET_DAYS)):
            continue
        if escalated:
            h.reason += "+escalation"
        hot.append(h)
    return hot


def replay(lines: list[sl.Storyline], start: datetime, end: datetime, step: timedelta = timedelta(minutes=30)) -> list[Trigger]:
    """Every check from `start` to `end`: the triggers the live job would have raised."""
    last: dict[str, tuple[datetime, int]] = {}      # storyline -> (time, n24) of its last firing
    judged: dict[str, datetime] = {}                 # symbol -> its last judgment
    judged_times: dict[str, list[datetime]] = defaultdict(list)
    out = []
    by_symbol = defaultdict(list)
    for l in lines:
        by_symbol[l.symbol].append(l)
    t = start
    while t <= end:
        for sym, ls in by_symbol.items():
            if sym in judged and t - judged[sym] < SYMBOL_GAP:
                continue
            hot = fire(ls, t, lambda l: last.get(l.id))
            if not hot or symbol_capped(judged_times[sym], t, hot):
                continue
            for h in hot:
                last[h.storyline] = (t, h.n24)
            out.append(Trigger(t, sym, hot))
            judged[sym] = t
            judged_times[sym].append(t)
        t += step
    return out
