"""N.6 step 4 (2026-11-14): Claude judges the combined impact of the storylines that fired for a symbol.

Called when triggers.py fires. Claude runs through the Claude Code CLI (`claude -p`) on the user's
subscription, never the API (user, 2026-11-14): ANTHROPIC_API_KEY is removed from the child environment
so the CLI cannot switch to API billing, no tools and no MCP servers are loaded, and it runs in an empty
directory so no project instructions or memory reach it. `--bare` is not used: it only accepts an API key.

The packet Claude reads, all of it from before the moment `at` (no look-ahead):
  - each hot storyline: up to PER_LINE of its new-progress and filler articles (the first three, which say
    how the story began, then the latest), title + 300-character lede, site and time;
  - the symbol's other storylines active in the last 3 days, one line each with their latest titles;
  - (step 6) each article's v3 themes, and a theme backdrop: other companies' strong articles on the themes that
    recur in the packet, from the 3 days before the cutoff; articles filed under another company are marked;
  - background: hybrid retrieval (quant_ai news_rag, cut off at the storyline's first article) for
    earlier articles on the same subject;
  - prices: the stock's daily closes and its move since the day before the storyline began, beside SPY.
Article text passes quant_ai's injection guard first. Claude answers in a fixed JSON schema; every cited
id must be one of the packet's, else the answer is retried once with the error and then marked invalid.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from pymongo import MongoClient

import storylines as sl

_RESEARCH_DIR = Path(__file__).resolve().parents[1]
if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))
QUANT_AI = Path(__file__).resolve().parents[3] / "quant_ai"
if str(QUANT_AI) not in sys.path:
    sys.path.insert(0, str(QUANT_AI))
if str(QUANT_AI / "tools") not in sys.path:
    sys.path.insert(0, str(QUANT_AI / "tools"))

import injection_guard_bridge as _ig_bridge  # noqa: E402

PER_LINE, CONTEXT_LINES, BACKGROUND = 20, 4, 6
LEDE = 300
# N.6 step 6: the themes on at least two of the packet's articles (up to THEMES_SHOWN), and for each up to
# PER_THEME strong articles of other companies from the BACKDROP_DAYS before the cutoff
THEMES_SHOWN, PER_THEME, BACKDROP_DAYS, BACKDROP_LEDE = 3, 3, 3, 200
TIMEOUT_S = 300
CLAUDE_RETRIES = int(os.getenv("NEWS_LINKAGE_CLAUDE_RETRIES", "2"))
RETRY_DELAY_S = float(os.getenv("NEWS_LINKAGE_RETRY_DELAY", "2"))
DROP_INJECTION_FLAGS = frozenset({
    "override", "new_instructions", "role_reassign", "tool_directive",
    "exfiltration", "zh_override", "zh_exfiltration", "control_token", "xml_delimiter_spoof",
})

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "direction": {"type": "integer", "minimum": -2, "maximum": 2,
                      "description": "-2 strongly bearish, -1 bearish, 0 no material effect, 1 bullish, 2 strongly bullish"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "novelty": {"type": "string", "enum": ["new", "partly_priced_in", "priced_in"]},
        "chain": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
        "chain_zh": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
        "cites": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
        "watch": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "watch_zh": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "other_companies": {"type": "array", "maxItems": 5, "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"symbol": {"type": "string"}, "direction": {"type": "integer", "minimum": -2, "maximum": 2},
                           "why": {"type": "string"}, "why_zh": {"type": "string"}},
            "required": ["symbol", "direction", "why", "why_zh"]}},
        "summary_en": {"type": "string"},
        "summary_zh": {"type": "string"},
    },
    "required": [
        "direction", "confidence", "novelty", "chain", "chain_zh",
        "cites", "watch", "watch_zh", "other_companies", "summary_en", "summary_zh",
    ],
}

SYSTEM = f"""You assess how a cluster of news stories affects one US-listed stock. You are given articles grouped into
storylines, a theme backdrop, background articles, and recent prices, all from before a cutoff time. Judge as of that
cutoff: use only what the packet says and general domain knowledge, never knowledge of events after the cutoff.

Decide the combined effect of the hot storylines on the stock over the next 1 to 20 trading days, relative to
the market. Several stories can reinforce, offset or change each other's meaning; say so when they do.
An article marked "filed under X" is about another company and is included because it bears on this stock.
The theme backdrop is other companies' news on the same themes (policy, trade, rates, AI investment...) from the
last few days: a story can matter more, or less, given what else is happening, so weigh the combination.
- direction: -2 strongly bearish (a material, lasting hit such as losing a key leader, a regulatory or legal
  threat to the core business, a guidance cut), -1 bearish, 0 no material effect (commentary, routine product
  news, a story the market already moved on), 1 bullish, 2 strongly bullish.
- confidence: how sure you are of the direction given what is known so far.
- novelty: compare the price move since the story began with how big the news is: new (barely moved),
  partly_priced_in, priced_in.
- chain / chain_zh: 2 to 4 short steps from the facts to the effect on the stock, in English (`chain`) and
  concise Simplified Chinese (`chain_zh`).
- cites: the ids (like A3) of the articles your chain rests on; only ids from the packet.
- watch / watch_zh: up to 3 concrete next events that would change the assessment, in English (`watch`) and
  Simplified Chinese (`watch_zh`).
- other_companies: other listed companies the stories clearly help or hurt (ticker, direction, `why` in English,
  `why_zh` in Simplified Chinese); empty if none.
- summary_en / summary_zh: one sentence each, English and Simplified Chinese, for a holdings page.
{_ig_bridge.UNTRUSTED_DATA_RULE}"""


def _screen(text: str) -> tuple[str, list[str]]:
    mod = sys.modules.get("injection_guard")
    fn = getattr(mod, "screen", None) if mod is not None else _ig_bridge.screen
    if fn is None:
        fn = _ig_bridge.screen
    sc = fn(text or "")
    return str(getattr(sc, "text", text or "")), list(getattr(sc, "flags", []) or [])


def _is_flagged(flags: list[str]) -> bool:
    return bool(DROP_INJECTION_FLAGS.intersection(flags))


def _check_answer_text(text: str) -> list[str]:
    mod = sys.modules.get("injection_guard")
    fn = getattr(mod, "check_answer", None) if mod is not None else _ig_bridge.check_answer
    if fn is None:
        fn = _ig_bridge.check_answer
    try:
        return [x for x in fn(text, n_sources=0, cited=[]) if x != "no_citations"]
    except Exception:  # noqa: BLE001
        return []


def _closes(db, symbol: str, before: datetime, days: int = 40) -> list[tuple[str, float]]:
    lo = (before - timedelta(days=days)).strftime("%Y-%m-%d")
    hi = before.strftime("%Y-%m-%dT%H:%M")
    rows = db["stock_prices_history"].find({"symbol": symbol, "interval": "1d", "timestamp": {"$gte": lo, "$lt": hi}},
                                           {"timestamp": 1, "close": 1}).sort("timestamp", 1)
    # a daily bar is known only after that day's close (~21:00 UTC); before that the latest is the day before
    out = [(r["timestamp"][:10], float(r["close"])) for r in rows]
    if out and out[-1][0] == before.strftime("%Y-%m-%d") and before.hour < 21:
        out = out[:-1]
    return out


def _spy(db, before: datetime, days: int = 40) -> list[tuple[str, float]]:
    lo = (before - timedelta(days=days)).strftime("%Y-%m-%d")
    hi = (before - timedelta(hours=21)).strftime("%Y-%m-%d")   # same "known after the close" rule
    rows = db["macro_indicators"].find({"date": {"$gte": lo, "$lte": hi}, "spy_close": {"$ne": None}},
                                       {"date": 1, "spy_close": 1}).sort("date", 1)
    return [(r["date"], float(r["spy_close"])) for r in rows]


def _move(series, since_day: str) -> float | None:
    base = [c for d, c in series if d < since_day]
    return None if not base or not series else round(100 * (series[-1][1] / base[-1] - 1), 1)


def _pick(line: sl.Storyline, at: datetime) -> list[sl.Article]:
    seen, arts = set(), []
    for a in line.articles:
        key = sl._norm_title(a.title)
        if a.at < at and a.mark != "repeat" and key not in seen:
            seen.add(key)
            arts.append(a)
    prog = [a for a in arts if a.mark == "progress"] or arts
    keep = prog[:3] + prog[3:][-(PER_LINE - 3):]
    if len(keep) < PER_LINE:
        filler = [a for a in arts if a.mark == "filler"][-(PER_LINE - len(keep)):]
        keep += filler
    return sorted(keep, key=lambda a: a.at)


def _text(a: sl.Article) -> tuple[str, str, bool]:
    body = a.text.removeprefix(sl.DOC_PREFIX)
    title, _, lede = body.partition("\n\n")
    clean_t, flags_t = _screen(title)
    clean_l, flags_l = _screen(lede[:LEDE])
    return clean_t, clean_l, _is_flagged(flags_t) or _is_flagged(flags_l)


def _background(symbol: str, query: str, before: datetime, exclude: set[str]) -> list[dict]:
    try:
        from news_rag import search_articles
        r = search_articles(query, symbol=symbol, limit=BACKGROUND + 6, before=before,
                            from_date=(before - timedelta(days=730)).strftime("%Y%m%d"))
    except Exception as e:  # noqa: BLE001 — retrieval down: judge without background, say so
        return [{"error": f"{type(e).__name__}: {str(e)[:120]}"}]
    out = []
    for x in r["articles"]:
        if (x.get("title") or "") in exclude:
            continue
        out.append(x)
        if len(out) >= BACKGROUND:
            break
    return out


def _theme_backdrop(db, symbol: str, at: datetime, themes: list[str], seen: set[str]) -> list[dict]:
    """Other companies' strong, relevant articles on these themes from the BACKDROP_DAYS before `at` (N.6 step 6,
    v3 labels in news_articles.student_gd1): what else is going on that the hot storylines may combine with."""
    lo, hi = (at - timedelta(days=BACKDROP_DAYS)).strftime("%Y-%m-%dT%H:%M"), at.strftime("%Y-%m-%dT%H:%M")
    q = {"publishedAt": {"$gte": lo, "$lt": hi}, "symbol": {"$nin": [symbol, None, ""]}, "origin": {"$ne": "universe_backfill"},
         "student_gd1.relevant": True, "student_gd1.themes": {"$in": themes},
         "student_gd1.signal_strength": {"$in": ["high", "medium"]}}
    proj = {"title": 1, "content": 1, "description": 1, "symbol": 1, "url": 1, "publishedAt": 1, "collectedAt": 1, "student_gd1.themes": 1}
    out, per = [], Counter()
    for d in db["news_articles"].find(q, proj).sort("publishedAt", -1).limit(300):
        when = sl._at(d)
        key = sl._norm_title(d.get("title"))
        hit = [t for t in themes if t in ((d.get("student_gd1") or {}).get("themes") or []) and per[t] < PER_THEME]
        if not when or when >= at or not key or key in seen or not hit:
            continue
        seen.add(key)
        per[hit[0]] += 1
        body = (d.get("content") or "").strip() or str(d.get("description") or "").strip()
        out.append({"at": when, "symbol": d.get("symbol"), "theme": hit[0], "title": (d.get("title") or "").strip(),
                    "lede": body[:BACKDROP_LEDE], "url": d.get("url") or ""})
    return sorted(out, key=lambda x: x["at"])


def packet(symbol: str, at: datetime, hot: list[sl.Storyline], others: list[sl.Storyline], db=None) -> tuple[str, dict]:
    """The text Claude reads and the id -> article map used to check its citations."""
    db = MongoClient(sl.MONGO_URI)["quant_data"] if db is None else db
    ids, parts, n = {}, [], 0
    parts.append(f"Stock: {symbol}. Cutoff: {at:%Y-%m-%d %H:%M} UTC.")
    for k, line in enumerate(hot, 1):
        arts = _pick(line, at)
        head_clean, _ = _screen(getattr(line, "head", "") or "")
        parts.append(f"\n## Hot storyline {k}: {head_clean}\n"
                     f"{sum(a.at < at and a.mark == 'progress' for a in line.articles)} new-progress articles since "
                     f"{line.first_at:%Y-%m-%d}, {sum(a.at < at and a.mark == 'progress' and a.at >= at - timedelta(days=1) for a in line.articles)} in the last 24 hours.")
        screened = [(a, *_text(a)) for a in arts]
        safe = [(a, title, lede, False) for a, title, lede, flagged in screened if not flagged]
        if not safe and screened:
            safe = [(a, title, lede, True) for a, title, lede, _ in screened]
        for a, title, lede, sanitised_only in safe:
            n += 1
            ids[f"A{n}"] = a
            tags = (
                (" (commentary)" if a.mark == "filler" else "")
                + (f" (filed under {a.via})" if a.via else "")
                + (" (sanitised)" if sanitised_only else "")
            )
            parts.append(f"[A{n}] {a.at:%Y-%m-%d %H:%M} {a.domain}{tags}" + (f" themes: {', '.join(a.themes)}" if a.themes else "")
                         + f"\n{title}\n{lede}")
    if others:
        parts.append("\n## Other storylines of this stock active in the last 3 days")
        for line in others[:CONTEXT_LINES]:
            head_clean, _ = _screen(getattr(line, "head", "") or "")
            latest = [_screen(a.title)[0] for a in line.articles if a.at < at and a.mark != "repeat"][-3:]
            parts.append(f"- {head_clean} (latest: " + " | ".join(latest) + ")")
    count = Counter(t for a in ids.values() for t in a.themes)
    themes = [t for t, c in count.most_common(THEMES_SHOWN) if c >= 2]
    if themes:
        bd = _theme_backdrop(db, symbol, at, themes, {sl._norm_title(a.title) for a in ids.values()})
        parts.append(f"\n## Theme backdrop: other companies' news on {', '.join(themes)} in the {BACKDROP_DAYS} days before the cutoff")
        shown_bd = 0
        for x in bd:
            bt, ft = _screen(x["title"])
            bl, fl = _screen(x["lede"])
            if _is_flagged(ft) or _is_flagged(fl):
                continue
            n += 1
            shown_bd += 1
            ids[f"T{n}"] = x
            parts.append(f"[T{n}] {x['at']:%Y-%m-%d %H:%M} filed under {x['symbol']}, theme {x['theme']}\n"
                         f"{bt}\n{bl}")
        if not shown_bd:
            parts.append("(none)")
    first = min(l.first_at for l in hot)
    titles = {x.title if isinstance(x, sl.Article) else x.get("title") for x in ids.values()}   # articles and backdrop rows
    bg_query = getattr(hot[0], "head", None) or (hot[0].articles[0].title if hot[0].articles else symbol)
    bg = _background(symbol, bg_query, first, titles)
    parts.append(f"\n## Background: earlier articles on the subject (published before {first:%Y-%m-%d %H:%M} UTC)")
    for x in bg:
        if "error" in x:
            parts.append(f"(background retrieval unavailable: {x['error']})")
            continue
        bt, ft = _screen(x.get("title") or "")
        bl, fl = _screen((x.get("excerpt") or "")[:LEDE])
        if _is_flagged(ft) or _is_flagged(fl):
            continue
        n += 1
        ids[f"B{n}"] = x
        parts.append(f"[B{n}] {x.get('date', '')[:8]} {bt}\n{bl}")
    closes, spy = _closes(db, symbol, at), _spy(db, at)
    mv, mspy = _move(closes, first.strftime("%Y-%m-%d")), _move(spy, first.strftime("%Y-%m-%d"))
    parts.append(f"\n## Prices (daily closes known at the cutoff)\n{symbol}: " + ", ".join(f"{d[5:]} {c:.2f}" for d, c in closes[-10:]))
    if mv is not None:
        parts.append(f"Move since the close before {first:%Y-%m-%d} (storyline start): {symbol} {mv:+.1f}%"
                     + (f", SPY {mspy:+.1f}%" if mspy is not None else ""))
    wave = min((a.at for l in hot for a in l.articles if a.mark == "progress" and at - timedelta(days=3) <= a.at < at), default=None)
    if wave and wave.date() > first.date():
        w, wspy = _move(closes, wave.strftime("%Y-%m-%d")), _move(spy, wave.strftime("%Y-%m-%d"))
        if w is not None:
            parts.append(f"Move since the close before {wave:%Y-%m-%d} (start of the latest wave): {symbol} {w:+.1f}%"
                         + (f", SPY {wspy:+.1f}%" if wspy is not None else ""))
    return "\n".join(parts), ids


def claude_bin() -> str:
    """The standalone CLI if installed, else the one bundled with the VS Code extension (newest)."""
    for p in (os.getenv("CLAUDE_BIN"), shutil.which("claude"), str(Path.home() / ".local/bin/claude")):
        if p and Path(p).exists():
            return p
    bundled = sorted(Path.home().glob(".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"))
    if bundled:
        return str(bundled[-1])
    raise FileNotFoundError("no claude CLI found")


def _extract_json(raw: str) -> dict | None:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def _resolve_local_model() -> str:
    hint = os.getenv("LOCAL_MODEL_NAME", "qwen3.5-9b").strip()
    try:
        r = requests.get(f"{sl.LM}/models", timeout=4)
        ids = [m["id"] for m in (r.json().get("data") or []) if m.get("id")]
        return next((m for m in ids if hint.lower() in m.lower()), ids[0] if ids else hint)
    except Exception:  # noqa: BLE001
        return hint


def _ask_local_fallback(prompt: str) -> dict:
    """Fallback to local OpenAI-compatible 9B server (THINK_PREFILL + 1 repair) when Claude CLI fails."""
    t0 = time.monotonic()
    model_id = _resolve_local_model()
    sys_p = (
        SYSTEM
        + "\nReturn STRICT JSON only matching: "
        '{"direction":-2..2,"confidence":"low|medium|high","novelty":"new|partly_priced_in|priced_in",'
        '"chain":["..."],"chain_zh":["..."],"cites":["A1"],"watch":["..."],"watch_zh":["..."],'
        '"other_companies":[{"symbol":"SYM","direction":-2..2,"why":"...","why_zh":"..."}],'
        '"summary_en":"...","summary_zh":"..."}.'
    )
    messages = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "<think>\n\n</think>\n\n"},
    ]
    last_err = "empty response"
    for attempt in range(2):
        r = requests.post(
            f"{sl.LM}/chat/completions",
            json={"model": model_id, "messages": messages, "temperature": 0.1, "max_tokens": 1200},
            timeout=180,
        )
        r.raise_for_status()
        msg = ((r.json().get("choices") or [{}])[0]).get("message") or {}
        content = msg.get("content") or msg.get("reasoning_content") or ""
        parsed = _extract_json(content)
        if parsed and parsed.get("direction") in (-2, -1, 0, 1, 2) and isinstance(parsed.get("cites"), list):
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return {
                "structured_output": parsed,
                "engine": "local_fallback",
                "modelUsage": {model_id: {}},
                "duration_ms": elapsed_ms,
            }
        last_err = "invalid JSON or missing required fields"
        if attempt == 0:
            messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": "Return ONLY a valid JSON object matching the schema with integer direction (-2..2) and cites.",
            })
            messages.append({"role": "assistant", "content": "<think>\n\n</think>\n\n"})
    raise RuntimeError(last_err)


def ask(prompt: str, model: str | None = None) -> dict:
    """One `claude -p` call on the subscription (with transient retry), falling back to local 9B if unavailable."""
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    claude_err: str | None = None
    try:
        binary = claude_bin()
        cmd = [binary, "-p", "--output-format", "json", "--json-schema", json.dumps(SCHEMA), "--tools", "",
               "--strict-mcp-config", "--no-session-persistence", "--system-prompt", SYSTEM]
        if model:
            cmd += ["--model", model]
        attempts = max(1, CLAUDE_RETRIES)
        for attempt in range(attempts):
            try:
                with tempfile.TemporaryDirectory(prefix="n6-judge-") as cwd:
                    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=TIMEOUT_S, cwd=cwd, env=env)
                if r.returncode == 0:
                    out = json.loads(r.stdout)
                    out.setdefault("engine", "claude")
                    return out
                claude_err = f"claude exited {r.returncode}: {(r.stderr or r.stdout)[:300]}"
            except Exception as e:  # noqa: BLE001
                claude_err = f"{type(e).__name__}: {e}"
            if attempt + 1 < attempts and RETRY_DELAY_S > 0:
                time.sleep(RETRY_DELAY_S)
    except FileNotFoundError as e:
        claude_err = str(e)

    if os.getenv("NEWS_LINKAGE_LOCAL_FALLBACK", "1").strip() != "0":
        try:
            return _ask_local_fallback(prompt)
        except Exception as fb_err:  # noqa: BLE001
            raise RuntimeError(f"{claude_err}; local fallback failed: {fb_err}") from fb_err
    raise RuntimeError(claude_err or "claude CLI unavailable")


def _answer(res: dict) -> dict | None:
    out = res.get("structured_output")
    if isinstance(out, dict):
        return out
    try:
        return json.loads(res.get("result") or "")
    except (TypeError, ValueError):
        return None


def check(ans: dict | None, ids: dict) -> list[str]:
    if not isinstance(ans, dict):
        return ["no JSON answer"]
    problems = [f"unknown citation {c}" for c in ans.get("cites", []) if c not in ids]
    if not ans.get("cites"):
        problems.append("no citations")
    if ans.get("direction") not in (-2, -1, 0, 1, 2):
        problems.append("direction out of range")
    texts: list[str] = []
    for k in ("summary_en", "summary_zh"):
        if ans.get(k):
            texts.append(str(ans[k]))
    for k in ("chain", "chain_zh", "watch", "watch_zh"):
        for item in ans.get(k) or []:
            if item:
                texts.append(str(item))
    for o in ans.get("other_companies") or []:
        if isinstance(o, dict):
            if o.get("why"):
                texts.append(str(o["why"]))
            if o.get("why_zh"):
                texts.append(str(o["why_zh"]))
    if texts:
        problems.extend(_check_answer_text("\n".join(texts)))
    return problems


def judge(symbol: str, at: datetime, hot: list[sl.Storyline], others: list[sl.Storyline], model: str | None = None) -> dict:
    text, ids = packet(symbol, at, hot, others)
    res = ask(text, model)
    engine = res.get("engine") or "claude"
    ans = _answer(res)
    problems = check(ans, ids)
    tries = 1
    if problems:
        res = ask(text + "\n\nYour previous answer was rejected: " + "; ".join(problems) + ". Answer again in the schema.", model)
        engine = res.get("engine") or engine
        ans, tries = _answer(res), 2
        problems = check(ans, ids)
    def ref(x, key):
        return x.get(key) if isinstance(x, dict) else getattr(x, key, None)
    cited = [{"id": c, "title": ref(ids[c], "title"), "url": ref(ids[c], "url")} for c in (ans or {}).get("cites", []) if c in ids]
    return {"symbol": symbol, "at": at.isoformat(), "storylines": [l.id for l in hot], "answer": ans, "valid": not problems,
            "problems": problems, "tries": tries, "cited": cited, "packet_chars": len(text), "packet_articles": len(ids),
            "engine": engine, "model": list((res.get("modelUsage") or {}).keys()), "duration_ms": res.get("duration_ms"),
            "judged_at": datetime.now(timezone.utc).isoformat()}
