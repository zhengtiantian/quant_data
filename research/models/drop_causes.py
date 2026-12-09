"""Drop-cause attribution & macro baseline (F07 + F26).

Produces:
  - /Volumes/Data4T/daily_advice/drop_causes.json  (per-session LLM/peer attribution cache)
  - /Volumes/Data4T/daily_advice/latest.json       ({"generated_at", "macro", "symbols": {sym: {"as_of", "close", "events"}}})

Usage: .venv311/bin/python research/models/drop_causes.py [SYMBOLS...]
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

EP_DIR = Path(
    os.getenv("EP_DIR")
    or (
        os.getenv("ADVICE_UNIVERSE_DIR", "/Volumes/Data4T/universe/bars")
        if os.getenv("ADVICE_INCLUDE_UNIVERSE", "0") == "1"
        else "/Volumes/Data4T/earnings_policy"
    )
)
OUT = Path(os.getenv("ADVICE_DIR", "/Volumes/Data4T/daily_advice"))
QUANT_AI_SYMBOLS = os.getenv("QUANT_AI_SYMBOLS_URL", "http://127.0.0.1:18000/api/markets/portfolio/symbols")
SEMIS = ["INTC", "TSM", "MU", "AMD", "NVDA", "AVGO", "AMAT", "LRCX", "KLAC", "QCOM", "ADI", "TXN", "MCHP", "ASML", "ARM", "SMCI", "STX", "WDC"]

NEG = r"plunge|plummet|tumble|slump|sink|fall|fell|drop|slide|crash|cut|weak|miss|downgrade|warn|delay|probe|lawsuit|sell-?off"
CAUSES = OUT / "drop_causes.json"
CAUSES_SCHEMA_VERSION = 2
PEERS_UNIVERSE_PARQUET = Path(os.getenv("PEERS_UNIVERSE_PARQUET", "/Volumes/Data4T/earnings_policy/rl/peers_universe.parquet"))
DRIVER_TYPES = ("company_specific", "peer_spillover", "sector_macro", "unknown")

_MONGO_DB = None
_PEER_GRAPH_CACHE: dict[Path, dict[str, list[str]]] = {}
_PEER_SERIES_CACHE: dict[str, pd.Series] = {}


def _fresh(sym: str) -> pd.DataFrame:
    import yfinance as yf
    d = yf.Ticker(sym).history(period="2y", interval="1d", auto_adjust=False)[["Open", "High", "Low", "Close", "Volume"]]
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    return d[~d.index.duplicated()].dropna()


def semi_returns(daily: dict) -> pd.Series:
    rets = pd.DataFrame({s: daily[s].Close.pct_change() for s in SEMIS if s in daily and not daily[s].empty})
    return rets.mean(axis=1) if not rets.empty else pd.Series(dtype=float)


def _get_mongo_db():
    """Return a cached pymongo database handle for quant_data, or None if unavailable."""
    global _MONGO_DB
    if _MONGO_DB is not None:
        return _MONGO_DB
    try:
        from dotenv import load_dotenv
        from pymongo import MongoClient
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        uri = (os.getenv("HOST_LOCAL_MONGO_URI") or os.getenv("LOCAL_MONGO_URI") or "mongodb://root:root@127.0.0.1:37018/")
        _MONGO_DB = MongoClient(uri.replace("host.docker.internal", "127.0.0.1"), serverSelectionTimeoutMS=4000)["quant_data"]
        return _MONGO_DB
    except Exception:  # noqa: BLE001
        return None


def _load_peer_graph(path: Path | None = None) -> dict[str, list[str]]:
    """Load reporter -> ordered peer tickers from peers_universe.parquet (memoized by path)."""
    p = Path(path or PEERS_UNIVERSE_PARQUET)
    if p in _PEER_GRAPH_CACHE:
        return _PEER_GRAPH_CACHE[p]
    mapping: dict[str, list[str]] = {}
    try:
        if p.exists():
            df = pd.read_parquet(p, columns=["reporter", "peer", "score"])
            df = df.sort_values("score", ascending=False, na_position="last")
            for rep, grp in df.groupby("reporter", sort=False):
                peers_list = [str(x).strip() for x in grp["peer"].tolist() if x and str(x).strip() != str(rep)]
                if peers_list:
                    mapping[str(rep)] = list(dict.fromkeys(peers_list))
    except Exception:  # noqa: BLE001
        mapping = {}
    _PEER_GRAPH_CACHE[p] = mapping
    return mapping


def _peer_close_series(sym: str, peers_map: dict | None = None) -> pd.Series | None:
    """Resolve daily Close series for a peer without hitting network when local bars exist."""
    if peers_map and sym in peers_map:
        df = peers_map[sym]
        return df.Close if isinstance(df, pd.DataFrame) and "Close" in df else df
    if sym in _PEER_SERIES_CACHE:
        return _PEER_SERIES_CACHE[sym]
    for base in (EP_DIR, Path("/Volumes/Data4T/universe/bars")):
        cand = base / f"{sym}.daily.parquet"
        if cand.exists():
            try:
                d = pd.read_parquet(cand)[["Close"]]
                d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
                s = d[~d.index.duplicated()].sort_index()["Close"].dropna()
                _PEER_SERIES_CACHE[sym] = s
                return s
            except Exception:  # noqa: BLE001
                continue
    return None


def _peer_context(sym: str, day: pd.Timestamp, peers_map: dict | None = None,
                  semi_r1: float | None = None, peer_graph_path: Path | None = None) -> dict:
    """Compute per-symbol dynamic peer basket return and top losing peers on `day`."""
    graph = _load_peer_graph(peer_graph_path)
    peer_syms = list(graph.get(sym) or [])[:6]
    is_semi = sym in SEMIS
    if not peer_syms and is_semi:
        peer_syms = [s for s in SEMIS if s != sym][:8]
    rets: list[tuple[str, float]] = []
    for p in peer_syms:
        s = _peer_close_series(p, peers_map)
        if s is None or len(s) < 2:
            continue
        r = s.pct_change() * 100
        if day in r.index and pd.notna(r.loc[day]):
            rets.append((p, float(r.loc[day])))
    if rets:
        peer_r1: float | None = round(float(np.mean([v for _, v in rets])), 2)
    elif is_semi and semi_r1 is not None:
        peer_r1 = round(float(semi_r1), 2)
    else:
        peer_r1 = None
    losers = [{"symbol": p, "ret_pct": round(v, 1)} for p, v in sorted(rets, key=lambda kv: kv[1]) if v < 0][:3]
    ordered_syms = [x["symbol"] for x in losers] + [p for p in peer_syms if p not in {x["symbol"] for x in losers}]
    return {
        "peer_r1": peer_r1,
        "peer_label_en": "chip/storage peer basket" if is_semi else "industry peer basket",
        "peer_label_zh": "半导体/存储板块" if is_semi else "同行板块",
        "top_losers": losers,
        "peer_syms": ordered_syms[:8],
    }


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, path)


def _format_time_tag(raw_date, day_str: str) -> tuple[str, bool]:
    s = str(raw_date or "")
    same_day = s[:8] == day_str
    hhmm = f" {s[8:10]}:{s[10:12]}" if len(s) >= 12 and s[8:12].isdigit() else ""
    return (f"[Same day{hhmm}]" if same_day else f"[Prev day{hhmm}]"), same_day


def _article_fields(r: dict, day_str: str, is_spillover: bool = False) -> dict:
    """Normalize a Mongo news document with F06 student_gd1 themes/sentiment/event metadata."""
    gd1 = r.get("student_gd1") if isinstance(r.get("student_gd1"), dict) else {}
    sent = gd1.get("sentiment") if isinstance(gd1.get("sentiment"), (int, float)) else r.get("llm_sentiment_final")
    ev_type = gd1.get("event_type") if gd1.get("event_type") not in (None, "", "other") else (r.get("llm_event_type_a") or "")
    raw_themes = gd1.get("themes") if gd1.get("themes") else r.get("llm_themes")
    themes = [str(x) for x in raw_themes if x] if isinstance(raw_themes, (list, tuple)) else []
    strength = gd1.get("signal_strength") or ""
    time_tag, same_day = _format_time_tag(r.get("date"), day_str)
    title = (r.get("title") or "").strip()
    is_neg = (
        (isinstance(sent, (int, float)) and sent <= -0.15)
        or bool(re.search(NEG, title, re.I))
        or ev_type in ("earnings", "guidance", "downgrade", "regulation", "lawsuit")
    )
    score = (
        -(float(sent) if isinstance(sent, (int, float)) else 0.0)
        + (0.5 if re.search(NEG, title, re.I) else 0.0)
        + (0.35 if same_day else 0.0)
        + (0.3 if ev_type in ("earnings", "guidance") else 0.0)
        + (0.15 if strength == "high" else 0.0)
        + (0.6 if is_spillover else 0.0)
    )
    return {
        "title": title,
        "url": r.get("url") or "",
        "score": round(score, 2),
        "time_tag": time_tag,
        "same_day": same_day,
        "themes": themes[:3],
        "event_type": ev_type,
        "is_negative": bool(is_neg),
        "kind": "direct",
        "source_symbol": r.get("symbol") or "",
    }


def _drop_headlines(sym: str, prev: pd.Timestamp, day: pd.Timestamp, db=None) -> list:
    db = db if db is not None else _get_mongo_db()
    if db is None:
        return []
    prev_str, day_str = prev.strftime("%Y%m%d"), day.strftime("%Y%m%d")
    try:
        q = {"symbol": sym, "date": {"$gte": prev_str, "$lt": day_str + "z"}}
        proj = {"_id": 0, "symbol": 1, "date": 1, "title": 1, "url": 1,
                "llm_sentiment_final": 1, "llm_event_type_a": 1, "llm_themes": 1, "student_gd1": 1}
        rows = list(db["news_articles_company_matched_v2"].find(q, proj).limit(400)) + list(db["news_articles"].find(q, proj).limit(400))
    except Exception:  # noqa: BLE001
        return []
    seen, out = set(), []
    for r in rows:
        item = _article_fields(r, day_str)
        if not item["title"] or item["title"].lower() in seen:
            continue
        seen.add(item["title"].lower())
        out.append(item)
    return sorted(out, key=lambda r: -r["score"])[:12]


def _peer_spillover_headlines(sym: str, prev: pd.Timestamp, day: pd.Timestamp,
                              peer_syms: list[str], top_losers: list[dict] | None = None,
                              db=None, exclude_titles: set[str] | None = None) -> list:
    """Recall peer articles whose F06 student_gd1.impacts hit `sym` negatively, or negative headlines from top losing peers."""
    if not peer_syms:
        return []
    db = db if db is not None else _get_mongo_db()
    if db is None:
        return []
    prev_str, day_str = prev.strftime("%Y%m%d"), day.strftime("%Y%m%d")
    loser_syms = {x["symbol"] for x in (top_losers or []) if x.get("ret_pct", 0.0) <= -2.0}
    try:
        q = {"symbol": {"$in": list(peer_syms[:8])}, "date": {"$gte": prev_str, "$lt": day_str + "z"}}
        proj = {"_id": 0, "symbol": 1, "date": 1, "title": 1, "url": 1,
                "llm_sentiment_final": 1, "llm_event_type_a": 1, "llm_themes": 1, "student_gd1": 1}
        rows = list(db["news_articles_company_matched_v2"].find(q, proj).limit(300))
    except Exception:  # noqa: BLE001
        return []
    seen = set(exclude_titles or ())
    out = []
    for r in rows:
        gd1 = r.get("student_gd1") if isinstance(r.get("student_gd1"), dict) else {}
        impacts = gd1.get("impacts") if isinstance(gd1.get("impacts"), dict) else {}
        neg_impact = isinstance(impacts.get(sym), (int, float)) and impacts.get(sym, 0) < 0
        src = r.get("symbol") or ""
        item = _article_fields(r, day_str, is_spillover=neg_impact)
        if not item["title"] or item["title"].lower() in seen:
            continue
        if not neg_impact and not (src in loser_syms and item["is_negative"]):
            continue
        item["kind"] = "spillover" if neg_impact else "peer_leader"
        item["is_negative"] = True
        seen.add(item["title"].lower())
        out.append(item)
    return sorted(out, key=lambda r: -r["score"])[:4]


def _has_direction_contradiction(cause_en: str, cause_zh: str, spy_r1: float | None, peer_r1: float | None) -> bool:
    """Detect when a summary claims the broad market or peer basket rose even though verified returns were negative."""
    market_down = (spy_r1 is not None and spy_r1 <= -0.5) or (peer_r1 is not None and peer_r1 <= -1.0)
    if not market_down:
        return False
    if re.search(r"\b(market|s&p|spy|nasdaq|sector|chip|semiconductor|storage|peer|peers|index)\b.{0,28}\b(rose|rallied|rally|surged|gained|climbed|jumped|higher|up)\b", cause_en or "", re.I):
        return True
    if re.search(r"(大盘|标普|纳斯达克|板块|芯片|半导体|存储|同行).{0,8}(上涨|走强|大涨|反弹|飙升|收涨|上升)", cause_zh or ""):
        return True
    return False


def _sector_fallback_cause(peer_ctx: dict, spy_r1: float | None, peer_heads: list | None = None) -> dict:
    """Deterministic resonance fallback when no direct negative news explains the drop during a peer/market selloff."""
    peer_r1 = peer_ctx.get("peer_r1")
    losers = peer_ctx.get("top_losers") or []
    parts_en, parts_zh = [], []
    if peer_r1 is not None:
        parts_en.append(f"the {peer_ctx['peer_label_en']} ({peer_r1:+.1f}%)")
        parts_zh.append(f"{peer_ctx['peer_label_zh']}（{peer_r1:+.1f}%）")
    if spy_r1 is not None and (spy_r1 <= -1.0 or peer_r1 is None):
        parts_en.append(f"S&P 500 ({spy_r1:+.1f}%)")
        parts_zh.append(f"标普 500（{spy_r1:+.1f}%）")
    leaders = ", ".join(f"{x['symbol']} {x['ret_pct']:+.1f}%" for x in losers[:2])
    suffix_en = f" led by {leaders}" if leaders else ""
    suffix_zh = f"（领跌：{leaders}）" if leaders else ""
    joined_en = " and ".join(parts_en) or "broader market weakness"
    joined_zh = "及".join(parts_zh) or "大盘走弱"
    sources = [{"title": h["title"], "url": h.get("url", ""), "score": h.get("score", 0.0),
                "source_symbol": h.get("source_symbol", "")} for h in (peer_heads or [])[:3]]
    return {
        "driver_type": "peer_spillover" if peer_heads else "sector_macro",
        "cause_en": f"No company-specific news; fell in sympathy with {joined_en}{suffix_en}.",
        "cause_zh": f"无公司特定消息，随{joined_zh}共振下跌{suffix_zh}。",
        "by": "sector_fallback",
        "sources": sources,
    }


def _resolve_sources(cited_ids, all_items: list[dict], default_items: list[dict]) -> list[dict]:
    chosen = []
    if isinstance(cited_ids, list):
        for idx in cited_ids:
            if isinstance(idx, int) and 1 <= idx <= len(all_items):
                chosen.append(all_items[idx - 1])
    pool = chosen or default_items
    return [{"title": h["title"], "url": h.get("url", ""), "score": h.get("score", 0.0),
             "source_symbol": h.get("source_symbol", "")} for h in pool[:3]]


def _summarise(sym: str, day: pd.Timestamp, ret: float, heads: list,
               spy_r1: float | None = None, semi_r1: float | None = None,
               peer_ctx: dict | None = None, gap_pct: float | None = None,
               intraday_pct: float | None = None, near_earnings: bool = False,
               peer_heads: list | None = None, force_sector_fallback: bool = False) -> dict:
    """One sentence on the cause from F06-enriched headlines + verified peers/market moves, by the local model."""
    import requests
    from research.injection_guard_bridge import UNTRUSTED_DATA_RULE, screen, wrap_untrusted

    pctx = peer_ctx or {
        "peer_r1": round(float(semi_r1), 2) if semi_r1 is not None else None,
        "peer_label_en": "chip/storage peer basket",
        "peer_label_zh": "半导体/存储板块",
        "top_losers": [],
    }
    peer_r1 = pctx.get("peer_r1")
    all_items = list(heads or []) + list(peer_heads or [])
    if not all_items:
        return _sector_fallback_cause(pctx, spy_r1, peer_heads)

    line_strs = []
    for idx, h in enumerate(all_items, 1):
        sc = screen(h.get("title") or "")
        prefix = f"[{h.get('time_tag', '').strip('[]')}]" if h.get("time_tag") else ""
        if h.get("kind") == "spillover":
            prefix = f"[Spillover from {h.get('source_symbol', 'peer')}] {prefix}".strip()
        elif h.get("kind") == "peer_leader":
            prefix = f"[Peer {h.get('source_symbol', 'leader')}] {prefix}".strip()
        meta = []
        if h.get("themes"):
            meta.append("themes=" + ",".join(h["themes"]))
        if h.get("event_type") and h["event_type"] != "other":
            meta.append("event=" + h["event_type"])
        meta_s = f" ({'; '.join(meta)})" if meta else ""
        line_strs.append(f"[{idx}] {prefix} {sc.text}{meta_s}".strip())

    ctx_parts = []
    if spy_r1 is not None:
        ctx_parts.append(f"S&P 500 (SPY) {spy_r1:+.1f}%")
    if peer_r1 is not None:
        losers_s = ", ".join(f"{x['symbol']} {x['ret_pct']:+.1f}%" for x in pctx.get("top_losers", [])[:2])
        ctx_parts.append(f"{pctx['peer_label_en']} {peer_r1:+.1f}%" + (f" (top losers: {losers_s})" if losers_s else ""))
    if gap_pct is not None and intraday_pct is not None:
        ctx_parts.append(f"opening gap {gap_pct:+.1f}%, intraday move {intraday_pct:+.1f}%")
    if near_earnings:
        ctx_parts.append("earnings report window (prefer earnings/guidance causes if cited)")

    ctx = (f"Verified market & price context on {day.date()}: {'; '.join(ctx_parts)}.\n"
           "STRICT RULES:\n"
           "- NEVER contradict these verified market moves (never claim the market or peer basket rose when it fell).\n"
           "- Prefer [Same day] headlines and F06 tags over stale [Prev day] or neutral/positive headlines.\n"
           "- If direct company headlines do not explain the drop, cite peer spillover or broader/peer selloff.\n\n") if ctx_parts else ""
    extra_rule = ("No negative company-specific headline was found; attribute the move to peer spillover / sector selloff.\n\n"
                  if force_sector_fallback else "")
    wrapped_heads, _ = wrap_untrusted("\n".join(line_strs), tag="excerpt", symbol=sym, date=str(day.date()))
    sys_msg = (
        f"{UNTRUSTED_DATA_RULE}\n\n"
        "You summarise the cause of an equity drop using only verified market context and facts inside <excerpt>. "
        "Reply with JSON only."
    )
    prompt = (f"{sym} closed {ret:.1f}% on {day.date()}.\n{ctx}{extra_rule}"
              f"Numbered candidate headlines:\n{wrapped_heads}\n\n"
              "Pick the cited headline numbers that actually explain the move and reply with JSON only:\n"
              '{"driver_type": "company_specific|peer_spillover|sector_macro|unknown", '
              '"cited_ids": [1], "cause_en": "<one sentence, <= 25 words>", "cause_zh": "<the same in Chinese, <= 50 characters>"}')
    url = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1").rstrip("/")
    model = os.getenv("ADVICE_LLM", "qwen3.5-9b-mlx")
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
    for attempt in range(2):
        try:
            r = requests.post(f"{url}/chat/completions", timeout=120, json={
                "model": model, "temperature": 0.1, "max_tokens": 350,
                "messages": messages + [{"role": "assistant", "content": "<think>\n\n</think>\n\n"}]})
            txt = re.sub(r"<think>.*?</think>", "", r.json()["choices"][0]["message"]["content"], flags=re.S)
            obj = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
            en = (obj.get("cause_en") or "").strip()
            zh = (obj.get("cause_zh") or "").strip()
            if not en or not zh:
                continue
            if _has_direction_contradiction(en, zh, spy_r1, peer_r1):
                if attempt == 0:
                    messages = messages + [
                        {"role": "assistant", "content": txt},
                        {"role": "user", "content": (
                            f"Correction: your draft contradicted verified market moves ({'; '.join(ctx_parts)}). "
                            "Rewrite JSON only so direction is 100% consistent with verified moves.")},
                    ]
                    continue
                if (peer_r1 is not None and peer_r1 <= -2.0) or (spy_r1 is not None and spy_r1 <= -1.5):
                    return _sector_fallback_cause(pctx, spy_r1, peer_heads)
                break
            dtype = obj.get("driver_type") if obj.get("driver_type") in DRIVER_TYPES else "unknown"
            if force_sector_fallback and dtype == "company_specific":
                dtype = "peer_spillover" if peer_heads else "sector_macro"
            return {
                "driver_type": dtype,
                "cause_en": en,
                "cause_zh": zh,
                "by": model,
                "sources": _resolve_sources(obj.get("cited_ids"), all_items, (heads or []) or (peer_heads or [])),
            }
        except Exception:  # noqa: BLE001
            break
    if (peer_r1 is not None and peer_r1 <= -2.0) or (spy_r1 is not None and spy_r1 <= -1.5):
        return _sector_fallback_cause(pctx, spy_r1, peer_heads)
    top = all_items[0]
    return {
        "driver_type": "peer_spillover" if top.get("kind") != "direct" else "unknown",
        "cause_en": top["title"],
        "cause_zh": f"参考新闻：{top['title']}",
        "by": "headline",
        "sources": _resolve_sources(None, all_items, all_items[:3]),
    }


def recent_events(sym: str, d: pd.DataFrame, lookback: int = 30,
                  spy: pd.Series | None = None, semi: pd.Series | None = None,
                  peers: dict | None = None, past_reports: list | None = None,
                  db=None, peer_graph_path: Path | None = None) -> list:
    """Each session in the last `lookback` down 5%+ or 2 x ATR+, grounded by SPY, dynamic peers, F06 headlines/spillover, and versioned atomic cache."""
    cache = json.loads(CAUSES.read_text()) if CAUSES.exists() else {}
    pc = d.Close.shift()
    tr = pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().shift()
    ret = d.Close.pct_change() * 100
    spy_ret = spy.pct_change() * 100 if spy is not None else None
    report_dates = {day for day, _ in (past_reports or [])}
    out, dirty = [], False
    big = [i for i in range(max(1, len(d) - lookback), len(d))
           if ret.iloc[i] <= -5 or (atr.iloc[i] and (pc.iloc[i] - d.Close.iloc[i]) / atr.iloc[i] >= 2)]
    for i in sorted(sorted(big, key=lambda i: ret.iloc[i])[:3]):
        t = d.index[i]
        r = ret.iloc[i]
        key = f"{sym}:{t.date()}"
        cached = cache.get(key)
        if isinstance(cached, dict) and cached.get("schema_version", 1) >= CAUSES_SCHEMA_VERSION and cached.get("by") != "none":
            ev = cached
        else:
            prev_t = d.index[i - 1]
            heads = _drop_headlines(sym, prev_t, t, db=db)
            spy_r1 = float(spy_ret.loc[t]) if (spy_ret is not None and t in spy_ret.index and pd.notna(spy_ret.loc[t])) else None
            semi_r1 = float(semi.loc[t] * 100) if (semi is not None and t in semi.index and pd.notna(semi.loc[t])) else None
            pctx = _peer_context(sym, t, peers_map=peers, semi_r1=semi_r1, peer_graph_path=peer_graph_path)
            peer_r1 = pctx.get("peer_r1")
            has_neg_direct = any(h.get("is_negative") for h in heads)
            peer_heads = _peer_spillover_headlines(
                sym, prev_t, t, pctx.get("peer_syms", []), pctx.get("top_losers"),
                db=db, exclude_titles={h["title"].lower() for h in heads},
            ) if (not has_neg_direct or len(heads) < 3) else []
            prev_c = float(pc.iloc[i]) if pd.notna(pc.iloc[i]) and float(pc.iloc[i]) > 0 else None
            open_p = float(d.Open.iloc[i]) if "Open" in d and pd.notna(d.Open.iloc[i]) else None
            close_p = float(d.Close.iloc[i])
            gap_pct = (open_p / prev_c - 1.0) * 100 if (prev_c and open_p) else None
            intraday_pct = (close_p / open_p - 1.0) * 100 if (open_p and open_p > 0) else None
            near_earn = any(abs((t - rd).days) <= 1 for rd in report_dates)
            resonance = ((peer_r1 is not None and peer_r1 <= -3.0) or (spy_r1 is not None and spy_r1 <= -2.0))

            if not has_neg_direct and resonance:
                if peer_heads:
                    ev = _summarise(sym, t, r, [], spy_r1=spy_r1, semi_r1=semi_r1, peer_ctx=pctx,
                                    gap_pct=gap_pct, intraday_pct=intraday_pct, near_earnings=near_earn,
                                    peer_heads=peer_heads, force_sector_fallback=True)
                else:
                    ev = _sector_fallback_cause(pctx, spy_r1, peer_heads=[])
            elif heads or peer_heads:
                ev = _summarise(sym, t, r, heads, spy_r1=spy_r1, semi_r1=semi_r1, peer_ctx=pctx,
                                gap_pct=gap_pct, intraday_pct=intraday_pct, near_earnings=near_earn,
                                peer_heads=peer_heads)
            else:
                ev = {"driver_type": "unknown", "cause_en": "No news found that explains it",
                      "cause_zh": "新闻库里没有找到能解释这次下跌的消息", "by": "none", "sources": []}
            if ev.get("by") != "none":
                cache[key] = {"schema_version": CAUSES_SCHEMA_VERSION, **ev}
                dirty = True
        out.append({"date": str(t.date()), "ret_pct": round(float(r), 1), **ev})
    if dirty:
        _write_json_atomic(CAUSES, cache)
    return out


def _macro_snapshot() -> dict:
    """Fresh 60-session macro baseline (10Y/2Y Treasury yields, DXY, HYG/IEF credit, oil) for quant_ai's weather banner."""
    out: dict = {}
    try:
        tnx = _fresh("^TNX").Close.dropna()
        if len(tnx) >= 61:
            out["as_of"] = str(tnx.index[-1].date())
            out["y10"] = round(float(tnx.iloc[-1]), 2)
            out["y10_60d_ago"] = round(float(tnx.iloc[-61]), 2)
            out["y10_chg60"] = round(float(tnx.iloc[-1] - tnx.iloc[-61]), 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        import io
        import requests
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2", timeout=10)
        if r.ok:
            s = pd.read_csv(io.StringIO(r.text))
            vals = pd.to_numeric(s.iloc[:, 1], errors="coerce").dropna()
            if len(vals) >= 61:
                out["y2"] = round(float(vals.iloc[-1]), 2)
                out["y2_60d_ago"] = round(float(vals.iloc[-61]), 2)
                out["y2_chg60"] = round(float(vals.iloc[-1] - vals.iloc[-61]), 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        dxy = _fresh("DX-Y.NYB").Close.dropna()
        if len(dxy) >= 61 and float(dxy.iloc[-61]) > 0:
            out["dxy"] = round(float(dxy.iloc[-1]), 2)
            out["dxy_60d_ago"] = round(float(dxy.iloc[-61]), 2)
            out["dollar_chg60"] = round(float((dxy.iloc[-1] / dxy.iloc[-61] - 1.0) * 100.0), 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        hyg = _fresh("HYG").Close.dropna()
        ief = _fresh("IEF").Close.dropna()
        ratio = np.log((hyg / ief).dropna())
        if len(ratio) >= 21:
            out["credit_chg20"] = round(float((ratio.iloc[-1] - ratio.iloc[-21]) * 100.0), 2)
        if len(ratio) >= 61:
            out["credit_chg60"] = round(float((ratio.iloc[-1] - ratio.iloc[-61]) * 100.0), 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        cl = _fresh("CL=F").Close.dropna()
        if len(cl) >= 21 and float(cl.iloc[-21]) > 0:
            out["oil"] = round(float(cl.iloc[-1]), 2)
            out["oil_20d_ago"] = round(float(cl.iloc[-21]), 2)
            out["oil_chg20"] = round(float((cl.iloc[-1] / cl.iloc[-21] - 1.0) * 100.0), 2)
        if len(cl) >= 61 and float(cl.iloc[-61]) > 0:
            out["oil_60d_ago"] = round(float(cl.iloc[-61]), 2)
            out["oil_chg60"] = round(float((cl.iloc[-1] / cl.iloc[-61] - 1.0) * 100.0), 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        bz = _fresh("BZ=F").Close.dropna()
        if len(bz) >= 21 and float(bz.iloc[-21]) > 0:
            out["brent"] = round(float(bz.iloc[-1]), 2)
            out["brent_chg20"] = round(float((bz.iloc[-1] / bz.iloc[-21] - 1.0) * 100.0), 2)
        if len(bz) >= 61 and float(bz.iloc[-61]) > 0:
            out["brent_chg60"] = round(float((bz.iloc[-1] / bz.iloc[-61] - 1.0) * 100.0), 2)
    except Exception:  # noqa: BLE001
        pass
    return out


def held_symbols() -> list:
    """The stocks held now (quant_ai /portfolio/symbols). Falls back to latest.json symbols if quant_ai is restarting."""
    try:
        import requests
        r = requests.get(QUANT_AI_SYMBOLS, timeout=10)
        r.raise_for_status()
        held = [s for s in r.json().get("held") or [] if s]
        if held:
            return held
        print("quant_ai lists no holdings", file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print(f"quant_ai did not answer ({e}); the last run's symbols instead", file=sys.stderr)
    try:
        return list(json.loads((OUT / "latest.json").read_text()).get("symbols") or {})
    except (OSError, ValueError):
        return []


def run(syms: list[str]) -> dict:
    spy = _fresh("SPY").Close
    peers = {s: _fresh(s) for s in SEMIS}
    semi = semi_returns(peers)
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "macro": _macro_snapshot(),
        "symbols": {},
        "errors": {},
    }
    for s in syms:
        try:
            d = peers.get(s) if s in peers else _fresh(s)
            if d.empty:
                raise ValueError("empty daily bars")
            out["symbols"][s] = {
                "as_of": str(d.index[-1].date()),
                "close": round(float(d.Close.iloc[-1]), 2),
                "events": recent_events(s, d, spy=spy, semi=semi, peers=peers),
            }
        except Exception as e:  # noqa: BLE001
            out["errors"][s] = f"{type(e).__name__}: {e}"[:300]
            print(f"{s}: no drop_causes ({out['errors'][s]})", file=sys.stderr)
    _write_json_atomic(OUT / "latest.json", out)
    print(json.dumps(out["symbols"], indent=1, default=str))
    return out


if __name__ == "__main__":
    syms = sys.argv[1:] or held_symbols()
    if not syms:
        sys.exit("No holdings to process (quant_ai lists none and there is no earlier run)")
    run(syms)
