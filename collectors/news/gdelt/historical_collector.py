import os
import requests
import zipfile
import io
import csv
import pandas as pd
from datetime import datetime, timedelta, timezone
from newspaper import Article, Config
import concurrent.futures
import re
import random
from pymongo import MongoClient, UpdateOne, errors
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import threading
import psycopg2
import psycopg2.errors
from psycopg2.extras import RealDictCursor
import builtins
import signal
import traceback
import sys
import hashlib
from bs4 import BeautifulSoup
import socket
import platform

# ============================
# Enable SLM filter
# ============================
import argparse

# ============================
# Argument parsing: supports dynamic symbol and target table specification
# ============================
parser = argparse.ArgumentParser(description="GDELT Historical News Collector")
parser.add_argument("--symbols", type=str, help="Comma-separated symbols to track (e.g. TSM,ASML)")
parser.add_argument("--dst_collection", type=str, help="Target MongoDB collection name")
args, unknown = parser.parse_known_args()

# ============================
# Enable SLM filter
# ============================
os.environ["USE_SLM_FILTER"] = "true"  # Enable SLM smart filtering
# Disable verbose rule logging by default to avoid flooding progress output
RULE_EVENT_LOGS = os.getenv("RULE_EVENT_LOGS", "true").lower() == "true"
if RULE_EVENT_LOGS:
    os.environ["RULE_VERBOSE"] = "true"
    os.environ["SLM_LOG_INTERCEPTIONS"] = "true"
else:
    os.environ["RULE_VERBOSE"] = "false"
    os.environ["SLM_LOG_INTERCEPTIONS"] = "false"

# Ensure this file's own directory is importable regardless of how this
# module is invoked (direct script run already gets this from Python
# automatically; being imported via its full package path, e.g.
# `from collectors.news.gdelt.historical_collector import ...`, does not).
_GDELT_DIR = os.path.dirname(os.path.abspath(__file__))
if _GDELT_DIR not in sys.path:
    sys.path.insert(0, _GDELT_DIR)

from special_rules import RuleManager

# Unified log prefix: all print calls automatically include thread name
_ORIGINAL_PRINT = builtins.print
WORKER_BATCH_CONTEXT = {}


def _get_slm_stats_suffix(thread_name):
    return ""


def _thread_print(*args, **kwargs):
    thread_name = threading.current_thread().name
    suffix = _get_slm_stats_suffix(thread_name)
    if args and isinstance(args[0], str) and args[0].startswith("["):
        rendered = list(args)
        rendered[0] = f"{rendered[0]}{suffix}"
        _ORIGINAL_PRINT(*rendered, **kwargs)
        return
    _ORIGINAL_PRINT(f"[{thread_name}]{suffix}", *args, **kwargs)

builtins.print = _thread_print

# ============================
# Global configuration
# ============================
_rule_manager = None
_rule_manager_lock = threading.Lock()


def get_rule_manager():
    global _rule_manager
    if _rule_manager is None:
        with _rule_manager_lock:
            if _rule_manager is None:
                _rule_manager = RuleManager()
    return _rule_manager


MONGO_URI = os.getenv("MONGO_URI", "mongodb://root:root@127.0.0.1:37018/")
DB_NAME = "quant_data"
SRC_COLLECTION = "stock_universe"

# Dynamically determine target collection: CLI arg > env var > default news_articles
DST_COLLECTION = args.dst_collection or os.getenv("DST_COLLECTION", "news_articles")

# Filter stock list
TARGET_SYMBOLS_LIMIT = None
if args.symbols:
    TARGET_SYMBOLS_LIMIT = [s.strip().upper() for s in args.symbols.split(",")]
elif os.getenv("TARGET_SYMBOLS"):
    TARGET_SYMBOLS_LIMIT = [s.strip().upper() for s in os.getenv("TARGET_SYMBOLS").split(",")]

YEARS_BACK = 11  # Extended range to ensure coverage from 2016-01-01
START_DATE_STR = os.getenv("START_DATE", "2016-01-01")  # Pin cache start date
MAX_FILES = None  # Full set
TEST_MODE = False  # Production mode
VERIFY_MODE = os.getenv("VERIFY_MODE", "false").lower() == "true"  # Reopen 'done' batches with gaps; skip collection
CACHE_DIR  = os.getenv("GDELT_CACHE_DIR",  "/Volumes/Data4T/docker-volumes/gdelt_cache")
CACHE_DIR2 = os.getenv("GDELT_CACHE_DIR2", "/Volumes/Data4T/docker-volumes/gdelt_cache")
FILES_DIR  = os.path.join(CACHE_DIR,  "files")   # Even batches
FILES_DIR2 = os.path.join(CACHE_DIR2, "files")   # Odd batches
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(FILES_DIR, exist_ok=True)
try:
    os.makedirs(FILES_DIR2, exist_ok=True)
except OSError:
    pass  # Does not affect startup if Data6T is not mounted or lacks permissions

BASE_URL = "http://data.gdeltproject.org/gdeltv2"
MASTER_FILE = os.path.join(CACHE_DIR, "masterfilelist.txt")

# Get system short identifier
def get_system_label():
    sys_name = platform.system().lower()
    if 'darwin' in sys_name: return 'mac'
    if 'win' in sys_name: return 'win'
    return sys_name

_HOSTNAME = socket.gethostname().split('.')[0]
HOST_ID = f"{get_system_label()}-{_HOSTNAME}"

# User-Agent configuration
user_agent = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15"
)
config = Config()
config.browser_user_agent = user_agent
ARTICLE_REQUEST_TIMEOUT = int(os.getenv("ARTICLE_REQUEST_TIMEOUT", "15"))
config.request_timeout = ARTICLE_REQUEST_TIMEOUT
config.language = "en"

FETCH_WORKERS = int(os.getenv("FETCH_WORKERS", "3"))
PARSE_WORKERS = int(os.getenv("PARSE_WORKERS", "2"))
FETCH_TASK_TIMEOUT = int(os.getenv("FETCH_TASK_TIMEOUT", "45"))
PARSE_POOL_MAX_TASKS_PER_CHILD = int(os.getenv("PARSE_POOL_MAX_TASKS_PER_CHILD", "100"))
SCAN_WORKERS = int(os.getenv("SCAN_WORKERS", "2"))
SCAN_PROGRESS_EVERY_FILES = int(os.getenv("SCAN_PROGRESS_EVERY_FILES", "100"))
SCAN_RULE_PROGRESS_EVERY_RECORDS = int(os.getenv("SCAN_RULE_PROGRESS_EVERY_RECORDS", "0"))
STUCK_URLS_FILE = os.path.join(CACHE_DIR, "stuck_urls.txt")

# Debug switch: controls logging only, does not affect business logic
DEBUG_TASK_TRACE = os.getenv("DEBUG_TASK_TRACE", "false").lower() == "true"
# The batch queue lives in PostgreSQL since 2026-10-31 (was MySQL); the USE_MYSQL_* / MYSQL_* names
# are still read so older launchers keep working.
USE_MYSQL_BATCH_QUEUE = os.getenv("USE_DB_BATCH_QUEUE", os.getenv("USE_MYSQL_BATCH_QUEUE", "false")).lower() == "true"
BATCH_WORKERS = int(os.getenv("BATCH_WORKERS", "2"))
RUNNING_RECLAIM_MINUTES = int(os.getenv("RUNNING_RECLAIM_MINUTES", "720"))
RESET_ALL_RUNNING_ON_START = os.getenv("RESET_ALL_RUNNING_ON_START", "true").lower() == "true"
STARTUP_PREDOWNLOAD_ENABLED = os.getenv("STARTUP_PREDOWNLOAD_ENABLED", "true").lower() == "true"
STARTUP_PREDOWNLOAD_RECENT_FILES = int(os.getenv("STARTUP_PREDOWNLOAD_RECENT_FILES", "288"))
QUEUE_INSTANCE_ID = os.getenv("QUEUE_INSTANCE_ID", HOST_ID)
QUEUE_HEARTBEAT_SECONDS = int(os.getenv("QUEUE_HEARTBEAT_SECONDS", "30"))

TASKDB_HOST = os.getenv("TASKDB_HOST", "127.0.0.1")
TASKDB_PORT = int(os.getenv("TASKDB_PORT", "25432"))
TASKDB_USER = os.getenv("TASKDB_USER", "workflow")
TASKDB_PASSWORD = os.getenv("TASKDB_PASSWORD", "")
TASKDB_NAME = os.getenv("TASKDB_NAME", "workflow")
MYSQL_TASK_TABLE = os.getenv("TASK_TABLE", os.getenv("MYSQL_TASK_TABLE", "gdelt_batch_tasks"))
BATCH_SIZE = 100  # Process 100 GKG files per batch, one-to-one correspondence with the queue's batch_id

# ── GKG MongoDB index ─────────────────────────────────────────────────────────
# New files are downloaded to Data4T temp dir, parsed, imported to MongoDB,
# then deleted. Historical matching reads from gkg_index instead of CSV files.
GKG_MONGO_COL  = "gkg_index"
GKG_PROG_COL   = "gkg_import_progress"
GKG_TMP_DIR    = os.getenv("GKG_TMP_DIR", "/Volumes/Data4T/gdelt_tmp")
USE_GKG_MONGO  = os.getenv("USE_GKG_MONGO", "true").lower() == "true"
os.makedirs(GKG_TMP_DIR, exist_ok=True)

_GKG_XML_RE = re.compile(r"(?is)<[^>]+>")
_GKG_URL_RE = re.compile(r"https?://\S+|\b(?:www\.)?[a-z0-9.-]+\.[a-z]{2,}(?:/\S*)?\b", re.I)
_GKG_WS_RE  = re.compile(r"\s+")
_GKG_ENTITY_COLS = [7, 9, 11, 23, 24, 26, 28]

def _gkg_strip(text: str) -> str:
    text = re.sub(r"(?is)<PAGE_LINKS>.*?</PAGE_LINKS>", " ", text)
    text = _GKG_XML_RE.sub(" ", text)
    text = _GKG_URL_RE.sub(" ", text)
    return _GKG_WS_RE.sub(" ", text).strip()

def _gkg_ts(filename: str) -> str:
    base = os.path.basename(filename)
    return base[:14] if len(base) >= 14 and base[:14].isdigit() else base[:8]

def _gkg_parse_rows(path: str) -> list[dict]:
    """Parse one GKG CSV → list of {ts, url, raw} dicts."""
    ts = _gkg_ts(path)
    docs = []
    try:
        with open(path, encoding="ISO-8859-1", errors="replace", newline="") as fh:
            import csv as _csv
            _csv.field_size_limit(10 * 1024 * 1024)
            reader = _csv.reader(fh, delimiter="\t", quoting=_csv.QUOTE_NONE)
            for row in reader:
                if len(row) <= 4:
                    continue
                col26 = row[26] if len(row) > 26 else ""
                if "<PAGE_LINKS>" in col26:
                    m = re.search(r"<PAGE_LINKS>(.*?)</PAGE_LINKS>", col26, re.S)
                    url = (m.group(1).split(";")[0] if m else "").strip()
                    raw = _gkg_strip(col26)
                else:
                    url = row[4].strip()
                    parts = [row[c] for c in _GKG_ENTITY_COLS if c < len(row) and row[c]]
                    raw = _gkg_strip(" ".join(parts))
                if url.startswith("http"):
                    docs.append({"ts": ts, "url": url, "raw": raw})
    except Exception as e:
        print(f"⚠️ GKG parse error {path}: {e}")
    return docs

def _gkg_import_csv(path: str, gkg_col) -> int:
    """Import one CSV file into gkg_index. Returns number of records inserted."""
    docs = _gkg_parse_rows(path)
    if not docs:
        return 0
    ops = [
        UpdateOne({"url": d["url"]}, {"$setOnInsert": d}, upsert=True)
        for d in docs
    ]
    try:
        res = gkg_col.bulk_write(ops, ordered=False)
        return res.upserted_count
    except errors.BulkWriteError:
        return 0

def _gkg_in_mongo(ts: str, gkg_col) -> bool:
    """Return True if records with this timestamp already exist in gkg_index."""
    return gkg_col.count_documents({"ts": ts}, limit=1) > 0

def _gkg_query_rows(ts: str, gkg_col) -> list[dict]:
    """Query gkg_index for a timestamp, return rows compatible with process_file_task."""
    docs = list(gkg_col.find({"ts": ts}, {"url": 1, "raw": 1, "_id": 0}))
    return [{"URL": d["url"], "Raw": d.get("raw", ""), "Title": "", "Date": ts[:8]} for d in docs]

def _gkg_ensure_indexes(gkg_col) -> None:
    # Index detection by field: skip if any index already exists to avoid deadlock on a 675M-row collection
    # caused by index name mismatch (gkg_ts vs ts_1) triggering conflict/rebuild.
    existing_keys = {
        tuple(spec["key"][0]) for spec in gkg_col.index_information().values()
        if spec.get("key")
    }
    if ("url", 1) not in existing_keys:
        gkg_col.create_index("url", background=True)  # Non-unique: url has many duplicates
    if ("ts", 1) not in existing_keys:
        gkg_col.create_index("ts", background=True)

# filename → batch_id mapping, populated by get_gkg_file_urls() at startup
_filename_to_batch: dict = {}
_cache_fallback_warned = {"empty_batch_map": False, "year_fallback": False}
# Cached sorted URL list built from masterfilelist for fallback batch lookup
_masterfilelist_urls_cache: list = []

SHUTDOWN_EVENT = threading.Event()
SHUTDOWN_REASON = {"reason": None}


def _mark_shutdown(reason):
    if not SHUTDOWN_EVENT.is_set():
        SHUTDOWN_REASON["reason"] = reason
        SHUTDOWN_EVENT.set()
        print(f"⚠️ Shutdown requested: {reason}")


def _signal_handler(sig, _frame):
    _mark_shutdown(f"signal={sig}")


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


def load_stuck_urls():
    """Load historical timeout URL blacklist to avoid repeated hangs."""
    if not os.path.exists(STUCK_URLS_FILE):
        return set()
    try:
        with open(STUCK_URLS_FILE, "r", encoding="utf-8") as f:
            return {line.strip() for line in f if line.strip()}
    except Exception:
        return set()


def append_stuck_urls(urls):
    """Append stuck URLs from the current batch to the blacklist."""
    if not urls:
        return
    try:
        with open(STUCK_URLS_FILE, "a", encoding="utf-8") as f:
            for u in sorted(set(urls)):
                f.write(u + "\n")
    except Exception:
        pass


def enqueue_retry_urls(timed_out_matches, dst_collection):
    """Write timed-out fetch tasks to the MongoDB retry queue for later retry."""
    if not timed_out_matches:
        return
    try:
        db = get_db()
        col = db["url_retry_queue"]
        col.create_index([("url", 1), ("symbol", 1)], unique=True, name="url_1_symbol_1")
        now = datetime.now(timezone.utc).isoformat()
        ops = []
        for m in timed_out_matches:
            row = m.get("row", {})
            company = m.get("company", {})
            url = row.get("URL", "")
            if not url:
                continue
            ops.append(UpdateOne(
                {"url": url, "symbol": company.get("symbol", "")},
                {"$setOnInsert": {
                    "url": url,
                    "symbol": company.get("symbol", ""),
                    "company_name": company.get("name", ""),
                    "title": row.get("Title", ""),
                    "date": row.get("Date", ""),
                    "timestamp": row.get("Timestamp", ""),
                    "publishedAt": row.get("PublishedAt"),
                    "dst_collection": dst_collection,
                    "retry_count": 0,
                    "max_retries": 3,
                    "status": "pending",
                    "added_at": now,
                    "last_timeout_at": now,
                }},
                upsert=True,
            ))
        if ops:
            col.bulk_write(ops, ordered=False)
            print(f"📥 Enqueued {len(ops)} timeout URLs for later retry")
    except Exception as e:
        print(f"⚠️ Failed to enqueue retry URLs: {e}")


def get_mysql_conn():
    """The batch-queue database (PostgreSQL workflow DB since 2026-10-31; the name is kept for callers)."""
    return psycopg2.connect(
        host=TASKDB_HOST,
        port=TASKDB_PORT,
        user=TASKDB_USER,
        password=TASKDB_PASSWORD,
        dbname=TASKDB_NAME,
    )


def _build_article_base_data(row, company):
    return {
        "symbol": company["symbol"],
        "name": company["name"],
        "date": row.get("Date", ""),
        "timestamp": row.get("Timestamp", ""),
        "publishedAt": row.get("PublishedAt", None),
        "url": str(row["URL"]),
        "source": {"platform": "gdelt"},
        "collectedAt": datetime.now(timezone.utc).isoformat(),
        "missing_fields": [],
        "data_quality": "url_only",
    }


def _normalize_publish_date(base_data, publish_date):
    if not publish_date:
        return
    try:
        article_publish_date = publish_date.strftime("%Y%m%d%H%M%S")
        if len(article_publish_date) == 14 and article_publish_date.isdigit():
            time_part = article_publish_date[8:]
            if time_part != "000000":
                base_data["date"] = article_publish_date
                base_data["timestamp"] = article_publish_date
                base_data["publishedAt"] = publish_date.isoformat()
    except Exception:
        pass


def _is_junk_page(title, content):
    junk_indicators = [
        "necessary cookies", "functional cookies", "analytical cookies",
        "confirm you are a human", "not a bot", "captcha test",
        "page was not found", "404 not found", "access denied",
        "pilihan situs bandar", "togel online", "slot gacor", "toto macau",
        "before you continue to youtube", "before you continue to google",
    ]
    content_lower = (content or "").lower()
    title_lower = (title or "").lower()
    return any(indicator in content_lower for indicator in junk_indicators) or any(
        indicator in title_lower
        for indicator in ["before you continue to youtube", "before you continue to google"]
    )


def _finalize_article_result(base_data, title_candidate, content, note=None):
    final_title = (title_candidate or "").strip() or "No Title"
    is_placeholder = final_title.lower().startswith("news about ")
    content = (content or "").strip()
    symbol = base_data["symbol"]
    article_for_rules = {
        "title": final_title,
        "content": content,
        "date": base_data.get("date", ""),
        "url": base_data["url"],
    }

    if _is_junk_page(final_title, content):
        return None

    rule_manager = get_rule_manager()

    if len(content) >= 60:
        if not rule_manager.should_include(symbol, article_for_rules):
            return None
        base_data.update({
            "title": final_title,
            "content": content,
            "data_quality": "full",
            "content_length": len(content),
        })
        if note:
            base_data["note"] = note
        return base_data

    if final_title != "No Title":
        if is_placeholder:
            return None
        article_for_rules["content"] = ""
        if not rule_manager.should_include(symbol, article_for_rules):
            return None
        base_data.update({
            "title": final_title,
            "content": "",
            "data_quality": "title_only",
            "content_length": 0,
            "note": note or "Title extracted, content unavailable",
        })
        return base_data

    base_data.update({
        "title": "No Title",
        "content": "",
        "content_length": 0,
        "data_quality": "url_only",
    })
    if note:
        base_data["note"] = note
    return base_data


def _extract_text_with_bs4(html):
    if not html:
        return "", ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "header", "footer", "nav", "form"]):
        tag.decompose()
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    body = soup.body or soup
    text = body.get_text("\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return title, "\n".join(lines)


def _normalize_lang_hint(value):
    if not value:
        return ""
    value = str(value).strip().lower().replace("_", "-")
    if "," in value:
        value = value.split(",", 1)[0].strip()
    if ";" in value:
        value = value.split(";", 1)[0].strip()
    return value


def _extract_html_language_hints(html):
    if not html:
        return []
    hints = []
    try:
        soup = BeautifulSoup(html, "html.parser")
        html_tag = soup.find("html")
        if html_tag:
            hints.extend(
                [
                    html_tag.get("lang"),
                    html_tag.get("xml:lang"),
                ]
            )
        for meta in soup.find_all("meta"):
            hints.extend(
                [
                    meta.get("lang"),
                    meta.get("content-language"),
                ]
            )
            http_equiv = (meta.get("http-equiv") or "").strip().lower()
            if http_equiv == "content-language":
                hints.append(meta.get("content"))
    except Exception:
        return []
    normalized = []
    for hint in hints:
        norm = _normalize_lang_hint(hint)
        if norm:
            normalized.append(norm)
    return normalized


def _is_english_hint(lang_hint):
    return bool(lang_hint) and lang_hint.startswith("en")


def _looks_like_english_text(text):
    if not text:
        return False
    sample = text[:4000]
    letters = [ch for ch in sample if ch.isalpha()]
    if letters:
        ascii_ratio = sum(("a" <= ch.lower() <= "z") for ch in letters) / len(letters)
        if ascii_ratio < 0.85:
            return False
    words = re.findall(r"[a-z']+", sample.lower())
    if len(words) < 20:
        return True
    english_markers = {
        "the", "and", "for", "with", "from", "that", "this", "will", "said",
        "have", "has", "was", "were", "are", "is", "be", "as", "at", "by",
        "on", "of", "to", "in", "after", "before", "about", "into", "over",
    }
    marker_hits = sum(word in english_markers for word in words[:200])
    return (marker_hits / min(len(words), 200)) >= 0.04


def _should_keep_english_only(html="", title="", content=""):
    lang_hints = _extract_html_language_hints(html) if html else []
    if lang_hints and not any(_is_english_hint(hint) for hint in lang_hints):
        return False
    text_sample = "\n".join(part for part in [title, content] if part).strip()
    if not text_sample:
        return not lang_hints or any(_is_english_hint(hint) for hint in lang_hints)
    return _looks_like_english_text(text_sample)


def _fetch_html_with_requests(url):
    with requests.get(
        url,
        headers={"User-Agent": user_agent},
        timeout=(5, ARTICLE_REQUEST_TIMEOUT),
        stream=True,
    ) as resp:
        resp.raise_for_status()
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if ctype and not any(k in ctype for k in ("html", "xml", "text", "json")):
            return ""
        chunks, size, t0 = [], 0, time.time()
        for chunk in resp.iter_content(chunk_size=32768):
            if chunk:
                chunks.append(chunk)
                size += len(chunk)
            if size > 1_500_000 or time.time() - t0 > ARTICLE_REQUEST_TIMEOUT:
                break
        raw = b"".join(chunks)
        return raw.decode(resp.encoding or "utf-8", errors="replace")


# lxml's HTML parser is not safe across threads: on 2026-11-20 "pointer being freed was not allocated" in
# lxml.etree._fixHtmlDictNames (lxml 6.0.2, libxml2 2.14.6) aborted the universe fetch, which downloads in
# threads (backfill_symbol_news.fetch_stage). One parse at a time; the download stays parallel.
_PARSE_LOCK = threading.Lock()


def _extract_article_payload(row, company, debug_trace=False):
    url = str(row["URL"])
    title = row.get("Title", "")
    base_data = _build_article_base_data(row, company)
    task_id = f"{company['symbol']}|{url}"
    t0 = time.time()

    try:
        if debug_trace:
            print(f"🧭 TASK START {task_id}")
        art = Article(url, config=config)
        html = _fetch_html_with_requests(url)
        if not _should_keep_english_only(html=html, title=title, content=""):
            return None
        art.set_html(html)
        if debug_trace:
            print(f"🧭 TASK {task_id} -> download done {time.time() - t0:.2f}s")
        with _PARSE_LOCK:
            art.parse()
        _normalize_publish_date(base_data, art.publish_date)
        final_title = (art.title or "").strip() or title
        if not _should_keep_english_only(html=html, title=final_title, content=art.text):
            return None
        result = _finalize_article_result(
            base_data,
            final_title,
            art.text,
            note=None,
        )
        if result:
            return result

        # Content filtered by rules or junk page detection is discarded; no fallback
        return None
    except Exception as err:
        try:
            html = ""
            if "art" in locals() and getattr(art, "html", None):
                html = art.html
            if not html:
                html = _fetch_html_with_requests(url)
            fallback_title, fallback_content = _extract_text_with_bs4(html)
            if not _should_keep_english_only(html=html, title=fallback_title or title, content=fallback_content):
                return None
            return _finalize_article_result(
                base_data,
                fallback_title or title,
                fallback_content,
                note=f"bs4_fallback_after_{type(err).__name__}",
            )
        except Exception:
            if title:
                return _finalize_article_result(
                    base_data,
                    title,
                    "",
                    note=f"Content extraction failed after {type(err).__name__}",
                )
            return None
        finally:
            if debug_trace:
                print(
                    f"🧭 TASK END {task_id} total={time.time() - t0:.2f}s "
                    f"fallback_from={type(err).__name__}"
                )


def ensure_task_table():
    conn = get_mysql_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {MYSQL_TASK_TABLE} (
              batch_id integer PRIMARY KEY,
              batch_sig varchar(64),
              status varchar(16) NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','running','done','failed')),
              owner varchar(64),
              owner_host varchar(128),
              retries integer NOT NULL DEFAULT 0,
              last_error text,
              started_at timestamp,
              finished_at timestamp,
              completed_by_host varchar(128),
              updated_at timestamp NOT NULL DEFAULT now()
            )
            """
        )
        cur.execute(f"CREATE INDEX IF NOT EXISTS {MYSQL_TASK_TABLE}_status_batch ON {MYSQL_TASK_TABLE} (status, batch_id)")
        for col, ddl in (("owner_host", "varchar(128)"), ("batch_sig", "varchar(64)"), ("completed_by_host", "varchar(128)")):
            cur.execute(f"ALTER TABLE {MYSQL_TASK_TABLE} ADD COLUMN IF NOT EXISTS {col} {ddl}")
        conn.commit()
    finally:
        conn.close()


def requeue_host_running_batches():
    """On startup, reset running batches from this host back to pending to avoid task deadlock after crash or forced shutdown."""
    conn = get_mysql_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            UPDATE {MYSQL_TASK_TABLE}
            SET status='pending', owner=NULL, owner_host=NULL, updated_at=NOW(),
                last_error='requeued on host restart'
            WHERE status='running' AND owner_host=%s
            """,
            (HOST_ID,),
        )
        affected = cur.rowcount
        conn.commit()
        if affected:
            print(f"🔁 Requeued {affected} stale running batch(es) from previous run on {HOST_ID}")
    finally:
        conn.close()


def build_batch_signatures(urls, batch_size):
    signatures = []
    total_batches = (len(urls) + batch_size - 1) // batch_size
    for batch_idx in range(1, total_batches + 1):
        i = (batch_idx - 1) * batch_size
        batch_urls = urls[i : i + batch_size]
        if not batch_urls:
            continue
        digest = hashlib.sha1("\n".join(batch_urls).encode("utf-8")).hexdigest()
        signatures.append((batch_idx, digest))
    return signatures


def seed_tasks(total_batches, resume_batch, batch_signatures):
    """Seed tasks to ensure all batches spanning 10 years are present in the table."""
    conn = get_mysql_conn()
    try:
        cur = conn.cursor()
        # Bulk check and insert. With ~350K files, total batches should be around 3500.
        print(f"🌱 Seeding {total_batches} batches into {MYSQL_TASK_TABLE}...")

        # Chunked insert for better performance
        chunk_size = 500
        for i in range(0, total_batches, chunk_size):
            chunk = [(b_id, 'pending') for b_id in range(i + 1, min(i + chunk_size + 1, total_batches + 1))]
            cur.executemany(
                f"INSERT INTO {MYSQL_TASK_TABLE} (batch_id, status) VALUES (%s, %s) ON CONFLICT (batch_id) DO NOTHING",
                chunk
            )
        
        # Signatures: set where missing, and REOPEN batches whose file list changed.
        # The last batch is usually partial; files GDELT publishes after a run land in it while
        # it is already 'done'. Without this check those files reached gkg_index (startup
        # predownload) but never went through rules / SLM / article fetch, so they produced no
        # articles — invisible for a run every few weeks, but most of each day's news for a
        # daily schedule. Found 2026-10-08: batches 2939 and 3014 had stale signatures.
        cur.execute(f"SELECT batch_id, batch_sig, status FROM {MYSQL_TASK_TABLE}")
        stored = {row[0]: (row[1], row[2]) for row in cur.fetchall()}
        reopened = []
        for batch_id, batch_sig in batch_signatures:
            old_sig, status = stored.get(batch_id, (None, None))
            if old_sig is None:
                cur.execute(
                    f"UPDATE {MYSQL_TASK_TABLE} SET batch_sig=%s WHERE batch_id=%s AND batch_sig IS NULL",
                    (batch_sig, batch_id)
                )
            elif old_sig != batch_sig:
                cur.execute(
                    f"UPDATE {MYSQL_TASK_TABLE} SET batch_sig=%s, status='pending', retries=0, "
                    f"last_error='reopened: batch file list changed since it was processed' WHERE batch_id=%s",
                    (batch_sig, batch_id)
                )
                if status == 'done':
                    reopened.append(batch_id)
        if reopened:
            print(f"🔁 Reopened {len(reopened)} batch(es) whose file list grew since processing: {reopened[:20]}")

        conn.commit()
    finally:
        conn.close()


def claim_next_batch(owner):
    """Claim the next pending task. Includes deadlock protection and HOST_ID binding for distributed use."""
    max_attempts = 10
    for attempt in range(1, max_attempts + 1):
        conn = get_mysql_conn()
        try:
            cur = conn.cursor(cursor_factory=RealDictCursor)
            
            # Find next available task: supports claiming pending, failed, or stale running batches
            cur.execute(
                f"""
                SELECT batch_id
                FROM {MYSQL_TASK_TABLE}
                WHERE status IN ('pending', 'failed')
                   OR (status='running' AND updated_at < (NOW() - make_interval(mins => %s)))
                ORDER BY batch_id ASC
                LIMIT 1
                FOR UPDATE SKIP LOCKED
                """,
                (RUNNING_RECLAIM_MINUTES,),
            )
            row = cur.fetchone()
            if not row:
                conn.commit()
                return None
                
            batch_id = int(row["batch_id"])
            # Critical: update owner and owner_host to identify current worker
            cur.execute(
                f"""
                UPDATE {MYSQL_TASK_TABLE}
                SET status='running', owner=%s, owner_host=%s, started_at=NOW(), updated_at=NOW(), last_error=NULL
                WHERE batch_id=%s
                """,
                (owner, HOST_ID, batch_id),
            )
            conn.commit()
            return batch_id
        except (psycopg2.errors.DeadlockDetected, psycopg2.errors.LockNotAvailable,
                psycopg2.errors.SerializationFailure):
            conn.rollback()
            time.sleep(0.5 * attempt)
            continue
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    return None


def mark_batch_done(batch_id):
    conn = get_mysql_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            UPDATE {MYSQL_TASK_TABLE}
            SET status='done', owner=NULL, owner_host=NULL,
                completed_by_host=%s, finished_at=NOW(), updated_at=NOW(), last_error=NULL
            WHERE batch_id=%s
            """,
            (HOST_ID, batch_id),
        )
        conn.commit()
    finally:
        conn.close()


def mark_batch_failed(batch_id, err_msg):
    conn = get_mysql_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            UPDATE {MYSQL_TASK_TABLE}
            SET retries=retries+1,
                status=CASE WHEN retries+1 >= 3 THEN 'failed' ELSE 'pending' END,
                owner=NULL,
                owner_host=NULL,
                updated_at=NOW(),
                last_error=%s
            WHERE batch_id=%s
            """,
            (str(err_msg)[:1000], batch_id),
        )
        conn.commit()
    finally:
        conn.close()


def requeue_batch(batch_id, reason):
    """Put the current batch back to pending to prevent task loss on abnormal exit."""
    conn = get_mysql_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            UPDATE {MYSQL_TASK_TABLE}
            SET status='pending',
                owner=NULL,
                owner_host=NULL,
                updated_at=NOW(),
                last_error=%s
            WHERE batch_id=%s
            """,
            (str(reason)[:1000], batch_id),
        )
        conn.commit()
    finally:
        conn.close()


def heartbeat_batch(batch_id, owner):
    conn = get_mysql_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            UPDATE {MYSQL_TASK_TABLE}
            SET updated_at=NOW()
            WHERE batch_id=%s
              AND status='running'
              AND owner=%s
              AND owner_host=%s
            """,
            (batch_id, owner, HOST_ID),
        )
        conn.commit()
    finally:
        conn.close()


# ============================
# MongoDB operations
# ============================
def get_db():
    client = MongoClient(MONGO_URI)
    return client[DB_NAME]


def get_gkg_col():
    """Return gkg_index collection and ensure indexes are set up."""
    db = get_db()
    col = db[GKG_MONGO_COL]
    _gkg_ensure_indexes(col)
    return col


def load_companies():
    db = get_db()
    col = db[SRC_COLLECTION]
    
    query = {}
    if TARGET_SYMBOLS_LIMIT:
        query["symbol"] = {"$in": TARGET_SYMBOLS_LIMIT}
        print(f"🎯 Filtering active: Only collecting for {TARGET_SYMBOLS_LIMIT}")
    elif os.getenv("GDELT_INCLUDE_EXTENDED", "0") != "1":
        query["tier"] = {"$ne": "extended"}

    data = list(col.find(query, {"_id": 0, "symbol": 1, "name": 1, "related_keywords": 1}))
    print(f"✅ Loaded {len(data)} companies from {SRC_COLLECTION}")
    return data


def ensure_index():
    """One row per (URL, company): an article about two companies is stored for each (2026-11-10, the user's
    plan B; before, url alone was unique and the second company lost the article)."""
    db = get_db()
    col = db[DST_COLLECTION]
    try:
        col.create_index([("url", 1), ("symbol", 1)], unique=True, name="url_1_symbol_1")
        col.create_index("url", name="url_1")
        print("✅ MongoDB indexes on (url, symbol) unique and url")
    except errors.OperationFailure as e:
        print(f"ℹ️ Index setup skipped: {e}")


# ============================
# masterfilelist cache
# ============================
def _masterfilelist_latest_ts(path):
    """Return the newest GKG timestamp in a masterfilelist file, or None."""
    try:
        with open(path, "r") as f:
            lines = f.readlines()
        for line in reversed(lines):
            if ".gkg.csv.zip" not in line:
                continue
            ts = parse_gdelt_timestamp(os.path.basename(line.split()[-1]))
            if ts:
                return ts["datetime"]
    except Exception:
        return None
    return None


# Hourly runs (gdelt_hourly DAG, 2026-11-10) fetch only what GDELT appended to masterfilelist.txt since
# the cached copy, by HTTP Range: ~10 KB an hour instead of the whole ~130 MB file. The file is
# append-only; anything unexpected (no 206, a shorter remote file, a tail that does not parse) falls
# back to the full download below.
MASTER_INCREMENTAL = os.getenv("GDELT_MASTER_INCREMENTAL", "false").lower() == "true"
_MASTER_LINE = re.compile(rb"^\d+ [0-9a-f]{32} https?://\S+$")


def _append_masterfilelist_tail():
    if not os.path.exists(MASTER_FILE):
        return False
    size = os.path.getsize(MASTER_FILE)
    with open(MASTER_FILE, "rb") as f:
        f.seek(max(0, size - 1))
        if f.read(1) != b"\n":
            return False
    try:
        r = requests.get(f"{BASE_URL}/masterfilelist.txt", headers={"Range": f"bytes={size}-"}, timeout=120)
    except Exception as e:
        print(f"⚠️ masterfilelist tail request failed: {e}")
        return False
    if r.status_code == 416:
        print("📄 masterfilelist: nothing new since the cached copy")
        return True
    if r.status_code != 206:
        return False
    total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1]
    if not total.isdigit() or int(total) < size:
        return False
    tail = r.content[: r.content.rfind(b"\n") + 1]   # a half-written last line waits for the next run
    lines = [l for l in tail.split(b"\n") if l.strip()]
    if any(not _MASTER_LINE.match(l.strip()) for l in lines):
        print("⚠️ masterfilelist tail does not parse; downloading the whole file")
        return False
    with open(MASTER_FILE, "ab") as f:
        f.write(tail)
    print(f"📄 masterfilelist: appended {len(lines)} new entries ({len(tail)} bytes)")
    return True


def load_masterfilelist(max_attempts=3, max_stale_days=7):
    if MASTER_INCREMENTAL and _append_masterfilelist_tail():
        with open(MASTER_FILE, "r") as f:
            return f.readlines()
    # Download to a temp file and atomically replace: a mid-transfer connection
    # reset must never leave a truncated masterfilelist as the cache.
    tmp_file = MASTER_FILE + ".tmp"
    for attempt in range(1, max_attempts + 1):
        print(f"⬇️ Refreshing masterfilelist.txt from GDELT (attempt {attempt}/{max_attempts})...")
        try:
            with requests.get(f"{BASE_URL}/masterfilelist.txt", stream=True, timeout=1800) as r:
                r.raise_for_status()
                with open(tmp_file, "wb") as f:
                    for chunk in r.iter_content(8192):
                        f.write(chunk)
            os.replace(tmp_file, MASTER_FILE)
            break
        except Exception as e:
            print(f"⚠️ Refresh masterfilelist failed (attempt {attempt}/{max_attempts}): {e}")
            if os.path.exists(tmp_file):
                os.remove(tmp_file)
    else:
        if not os.path.exists(MASTER_FILE):
            raise RuntimeError("masterfilelist.txt download failed and no cached copy exists")
        latest = _masterfilelist_latest_ts(MASTER_FILE)
        age_days = (datetime.utcnow() - latest).days if latest else None
        if latest is None or age_days > max_stale_days:
            raise RuntimeError(
                f"masterfilelist.txt download failed and cached copy is stale "
                f"(newest entry: {latest}, {age_days} days old) — refusing to run on an outdated file list"
            )
        print(
            f"⚠️ Using cached masterfilelist ({os.path.getsize(MASTER_FILE)/1e6:.1f} MB, "
            f"newest entry {latest}, {age_days} days old)"
        )
    with open(MASTER_FILE, "r") as f:
        return f.readlines()



# ============================
# Timestamp parsing utilities
# ============================
def parse_gdelt_timestamp(filename_or_timestamp):
    """
    Parse a GDELT timestamp.
    Input: filename (e.g. '20210125184500.gkg.csv.zip') or timestamp string (e.g. '20210125184500')
    Output: {
        'timestamp_str': '20210125184500',  # raw string
        'date_str': '20210125',              # date string (YYYYMMDD)
        'datetime': datetime(2021, 1, 25, 18, 45, 0),  # Python datetime object
        'iso': '2021-01-25T18:45:00Z'        # ISO 8601 format
    }
    """
    # Extract timestamp from filename
    if '.' in filename_or_timestamp:
        timestamp_str = os.path.basename(filename_or_timestamp).split('.')[0]
    else:
        timestamp_str = filename_or_timestamp

    # Handle different timestamp lengths
    if len(timestamp_str) >= 14:
        # Full timestamp: YYYYMMDDHHMMSS
        dt = datetime.strptime(timestamp_str[:14], "%Y%m%d%H%M%S")
        date_str = timestamp_str[:8]
    elif len(timestamp_str) >= 8:
        # Date only: YYYYMMDD
        dt = datetime.strptime(timestamp_str[:8], "%Y%m%d")
        date_str = timestamp_str[:8]
        timestamp_str = date_str + "000000"  # Pad to full format
    else:
        # Invalid format, return None
        return None
    
    return {
        'timestamp_str': timestamp_str[:14],
        'date_str': date_str,
        'datetime': dt,
        'iso': dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    }

# ============================
# Parallel batch download (auto-skips already cached files)
# ============================
def download_with_retry(url, retries=3, backoff=3):
    """Download a single file with retry logic."""
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            size_mb = len(r.content) / 1e6
            print(f"✅ Downloaded {os.path.basename(url)} ({size_mb:.2f} MB)")
            return r.content
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                print(f"⚠️ File missing on server (404): {url} -> Skipping")
                return None
            wait = backoff * (attempt + 1)
            print(f"⚠️ Download failed {attempt+1}/{retries} for {url}: {e} -> retrying in {wait}s")
            time.sleep(wait)
        except Exception as e:
            wait = backoff * (attempt + 1)
            print(f"⚠️ Download failed {attempt+1}/{retries} for {url}: {e} -> retrying in {wait}s")
            time.sleep(wait)
    print(f"❌ Permanent failure downloading {url}")
    return None


def batch_download_files(urls, batch_size=20, worker_name=None, gkg_col=None):
    """Download GDELT files in parallel; already-cached files are skipped automatically.

    If USE_GKG_MONGO=true: new files are downloaded to GKG_TMP_DIR (Data4T), extracted, imported to MongoDB, then the csv is deleted.
    Otherwise: use the old logic and save to Data24T/Data6T batch directories.
    """
    def _already_have(url):
        filename = os.path.basename(url)
        if USE_GKG_MONGO and gkg_col is not None:
            ts = _gkg_ts(filename)
            return _gkg_in_mongo(ts, gkg_col)
        return _file_cached(url)

    to_download = [url for url in urls if not _already_have(url)]
    skipped = len(urls) - len(to_download)
    print(f"📂 Already have (cached/mongo): {skipped}")
    print(f"⬇️ Need to download: {len(to_download)} files\n")

    for i in range(0, len(to_download), 60):
        if SHUTDOWN_EVENT.is_set():
            print("⚠️ Skip download batch because shutdown is in progress")
            return
        batch = to_download[i:i + 60]
        print(f"🚀 Batch {i//batch_size + 1}: downloading {len(batch)} files...")

        prefix = f"{worker_name}-download" if worker_name else f"{threading.current_thread().name}-download"
        with ThreadPoolExecutor(max_workers=10, thread_name_prefix=prefix) as executor:
            futures = {executor.submit(download_with_retry, url): url for url in batch}
            for future in as_completed(futures):
                url = futures[future]
                try:
                    content = future.result()
                    if content:
                        filename = os.path.basename(url)
                        if USE_GKG_MONGO and gkg_col is not None:
                            # New path: save to Data4T tmp, import to MongoDB, delete csv
                            save_dir = GKG_TMP_DIR
                        else:
                            batch_dir = _batch_dir_for_file(filename)
                            save_dir = batch_dir if batch_dir else os.path.join(FILES_DIR, filename[:4])
                        os.makedirs(save_dir, exist_ok=True)
                        zip_path = os.path.join(save_dir, filename)
                        with open(zip_path, "wb") as f:
                            f.write(content)
                        _extract_and_delete_zip(zip_path, gkg_col=gkg_col if USE_GKG_MONGO else None)
                except Exception as e:
                    print(f"❌ Unexpected error for {url}: {e}")

        print(f"✅ Batch {i//batch_size + 1} complete. Sleeping 0.5s before next batch.\n")
        time.sleep(0.5)

    print("🎯 All downloads finished.")


def get_latest_cached_gkg_timestamp():
    """Return the timestamp of the most recently cached GKG file by scanning masterfilelist in reverse to avoid traversing 300K file directories."""
    if not os.path.exists(MASTER_FILE):
        return None
    try:
        with open(MASTER_FILE, "r") as f:
            lines = f.readlines()
        # masterfilelist is in chronological order; scan from the end for the most recently cached file
        for line in reversed(lines):
            if ".gkg.csv.zip" not in line:
                continue
            url = line.split()[-1]
            name = os.path.basename(url)
            if not _file_cached(name):
                continue
            ts = parse_gdelt_timestamp(name)
            if ts:
                return ts["datetime"]
    except Exception:
        return None
    return None


def verify_and_reopen_incomplete_batches(urls):
    """Self-healing pass: 'done' batches are never reclaimed by claim_next_batch(),
    so a batch that finished with a handful of individual file failures (transient
    404/timeout during its one download attempt) stays silently incomplete forever.
    Re-derive each done batch's expected file timestamps from the current URL list
    (same deterministic slicing seed_tasks used) and check them against gkg_index;
    reopen (status='pending') any batch missing files so the normal queue reprocesses
    it — batch_download_files() already skips files that ARE present, so reopening
    is safe and does not re-download or re-insert anything already complete.
    """
    if not USE_MYSQL_BATCH_QUEUE or not USE_GKG_MONGO:
        print("⚠️ Batch verification requires USE_MYSQL_BATCH_QUEUE=true and USE_GKG_MONGO=true — skipping")
        return

    gkg_col = get_gkg_col()
    conn = get_mysql_conn()
    try:
        cur = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute(f"SELECT batch_id FROM {MYSQL_TASK_TABLE} WHERE status='done' ORDER BY batch_id")
        done_batch_ids = [row["batch_id"] for row in cur.fetchall()]
    finally:
        conn.close()

    print(f"🔍 Verifying {len(done_batch_ids)} 'done' batches against gkg_index ({len(urls)} URLs in current list)...")

    reopened = 0
    checked = 0
    total_missing_files = 0
    for batch_id in done_batch_ids:
        if SHUTDOWN_EVENT.is_set():
            print("⚠️ Verification interrupted by shutdown")
            break
        start = (batch_id - 1) * BATCH_SIZE
        batch_urls = urls[start : start + BATCH_SIZE]
        if not batch_urls:
            continue
        expected_ts = {_gkg_ts(os.path.basename(u)) for u in batch_urls}
        have_ts = set(gkg_col.distinct("ts", {"ts": {"$in": list(expected_ts)}}))
        missing = expected_ts - have_ts
        checked += 1
        if missing:
            _reopen_batch(batch_id, len(missing))
            reopened += 1
            total_missing_files += len(missing)
        if checked % 500 == 0:
            print(f"  ...checked {checked}/{len(done_batch_ids)}, reopened so far: {reopened}")

    print(
        f"✅ Verification complete: {checked} batches checked, {reopened} reopened "
        f"({total_missing_files} files will be re-fetched by the next claim_next_batch pass)"
    )


def _reopen_batch(batch_id: int, missing_count: int) -> None:
    conn = get_mysql_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            UPDATE {MYSQL_TASK_TABLE}
            SET status='pending', owner=NULL, owner_host=NULL, last_error=%s, updated_at=NOW()
            WHERE batch_id=%s
            """,
            (f"reopened by verify pass: {missing_count} file(s) missing from gkg_index", batch_id),
        )
        conn.commit()
    finally:
        conn.close()


def predownload_recent_missing_files(urls):
    """On startup, download from the latest local cache up to today to fill any gaps in recent GKG files."""
    if not STARTUP_PREDOWNLOAD_ENABLED or not urls:
        return

    gkg = None
    if USE_GKG_MONGO:
        try:
            gkg = get_gkg_col()
        except Exception as e:
            print(f"⚠️ Startup predownload: gkg_index unavailable ({e}), falling back to file-cache check only")

    latest_cached_dt = get_latest_cached_gkg_timestamp()
    if latest_cached_dt is None and gkg is not None:
        # Cache files are deleted after Mongo import, so use the newest ingested
        # timestamp instead of falling back to a blind "latest N files" window.
        doc = gkg.find_one(sort=[("ts", -1)], projection={"ts": 1, "_id": 0})
        if doc and doc.get("ts"):
            try:
                latest_cached_dt = datetime.strptime(doc["ts"], "%Y%m%d%H%M%S")
            except ValueError:
                pass

    if latest_cached_dt is None:
        lookback = max(1, STARTUP_PREDOWNLOAD_RECENT_FILES)
        candidate_urls = urls[-lookback:]
        mode_desc = f"no local cache, fallback to latest {lookback} files"
    else:
        candidate_urls = []
        for url in urls:
            ts = parse_gdelt_timestamp(os.path.basename(url))
            if not ts:
                continue
            if ts["datetime"] > latest_cached_dt:
                candidate_urls.append(url)
        mode_desc = f"latest cached/ingested at {latest_cached_dt.strftime('%Y-%m-%d %H:%M:%S')}"

    def _have(url):
        if _file_cached(url):
            return True
        if gkg is not None:
            return _gkg_in_mongo(_gkg_ts(os.path.basename(url)), gkg)
        return False

    missing = [url for url in candidate_urls if not _have(url)]
    if not missing:
        print(f"📦 Startup predownload: nothing missing to catch up ({mode_desc})")
        return
    print(
        f"📦 Startup predownload: caching {len(missing)}/{len(candidate_urls)} files "
        f"before workers start ({mode_desc})"
    )
    batch_download_files(missing, batch_size=50, worker_name="startup-cache", gkg_col=gkg)


# ============================
# Fetch file URLs within time range
# ============================
def get_gkg_file_urls(years_back, max_files=None):
    lines = load_masterfilelist()
    urls = []
    
    # Force collection starting from 2018-01-01 (2016-2017 intentionally skipped: too old,
    # low value for news-driven models; batch_id 1 now corresponds to 2018-01-01)
    start_dt = datetime(2018, 1, 1)
    end_dt = datetime.utcnow()

    print(f"📅 Generating URL list from 2018-01-01 to {end_dt.date()}...")
    
    for line in lines:
        if ".gkg.csv.zip" not in line:
            continue
        url = line.split()[-1]
        ts_str = os.path.basename(url).split(".")[0]
        try:
            ts = datetime.strptime(ts_str, "%Y%m%d%H%M%S")
            if start_dt <= ts <= end_dt:
                urls.append(url)
        except:
            continue
    
    # ⚠️ Critical fix: must sort in ascending order, otherwise processing runs from 2026 backwards, causing cache misses
    urls.sort()

    if max_files:
        urls = urls[:max_files]

    _rebuild_filename_to_batch(urls)

    if urls:
        print(f"✅ Sorted {len(urls)} GKG files chronologically starting from 2018.")

    return urls


def _rebuild_filename_to_batch(urls):
    """Rebuild filename -> batch_id mapping for the current process."""
    global _filename_to_batch
    _filename_to_batch = {}
    for i, url in enumerate(urls):
        batch_id = i // BATCH_SIZE + 1
        fname = os.path.basename(url)
        _filename_to_batch[fname] = batch_id
        _filename_to_batch[_csv_name(fname)] = batch_id


# ============================
# Clean company name
# ============================
def clean_company_name(name):
    if not name:
        return ""
    name = re.sub(r"[,\.\n\r\t]", " ", name)
    name = re.sub(r"\s+", " ", name)
    name = re.sub(r"\b(Inc|Corporation|Corp|Ltd|LLC|PLC|Group|Co|Company)\b", "", name, flags=re.I)
    return name.strip()


def strip_urls_and_xml(text):
    """Remove XML tags, PAGE_LINKS, and bare URLs to prevent platform domain names from triggering keyword matches."""
    if not isinstance(text, str) or not text:
        return ""
    text = re.sub(r"(?is)<PAGE_LINKS>.*?</PAGE_LINKS>", " ", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\b(?:www\.)?[a-z0-9.-]+\.[a-z]{2,}(?:/\S*)?\b", " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def read_gkg_tsv(file_obj):
    """Read GKG using pandas Python engine to avoid the unstable C parser under multithreading."""
    return pd.read_csv(
        file_obj,
        sep="\t",
        header=None,
        encoding="ISO-8859-1",
        on_bad_lines="skip",
        engine="python",
        dtype=str,
        keep_default_na=False,
        quoting=csv.QUOTE_NONE,
    )


def _csv_name(filename):
    """Convert a .gkg.csv.zip filename to the extracted .gkg.csv filename."""
    return filename[:-4] if filename.endswith(".zip") else filename


def _batch_root(batch_id):
    """Return the files root directory for the given batch based on even/odd batch ID."""
    return FILES_DIR2 if batch_id % 2 == 1 else FILES_DIR


def _batch_dir_for_file(filename):
    """Return the batch directory path for the file; odd batches go to Data6T, even batches to Data24T."""
    name = os.path.basename(filename)
    batch_id = _filename_to_batch.get(name) or _filename_to_batch.get(_csv_name(name))
    if batch_id:
        return os.path.join(_batch_root(batch_id), str(batch_id))
    return None


def _file_cached(url_or_filename):
    """Check if the file is already cached; prioritize batch subdirectory, with fallback to year dir and flat structure."""
    name = os.path.basename(url_or_filename)
    csv_name_ = _csv_name(name)

    batch_dir = _batch_dir_for_file(name)
    year_dir = os.path.join(FILES_DIR, name[:4])

    if not _filename_to_batch and not _cache_fallback_warned["empty_batch_map"]:
        _cache_fallback_warned["empty_batch_map"] = True
        print("⚠️ _filename_to_batch is empty in this process; cache lookup will fall back to year_dir/files_dir")
    if batch_dir is None and not _cache_fallback_warned["year_fallback"]:
        _cache_fallback_warned["year_fallback"] = True
        print(f"⚠️ Cache lookup fallback hit for {name}; batch_dir unresolved, checking year_dir={year_dir}")

    for base in filter(None, (batch_dir, year_dir, FILES_DIR)):
        if os.path.exists(os.path.join(base, csv_name_)):
            return True
        if os.path.exists(os.path.join(base, name)):
            return True
    return False


def _read_cached_file(filename):
    """Read an already-cached GKG file; prioritize batch subdirectory, with fallback to year dir and flat structure."""
    name = os.path.basename(filename)
    csv_name_ = _csv_name(name)

    batch_dir = _batch_dir_for_file(name)
    year_dir = os.path.join(FILES_DIR, name[:4])

    for base in filter(None, (batch_dir, year_dir, FILES_DIR)):
        csv_path = os.path.join(base, csv_name_)
        if os.path.exists(csv_path):
            return read_gkg_tsv(csv_path)
        zip_path = os.path.join(base, name)
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path) as z:
                with z.open(z.namelist()[0]) as f:
                    return read_gkg_tsv(f)
    return None


def _extract_and_delete_zip(zip_path, gkg_col=None):
    """Extract a zip file to the same-named .csv.
    If gkg_col is provided, import to MongoDB after extraction then delete the csv; otherwise keep the csv (legacy behavior).
    """
    csv_path = zip_path[:-4]  # remove .zip
    try:
        with zipfile.ZipFile(zip_path) as z:
            inner = z.namelist()[0]
            with z.open(inner) as src, open(csv_path, "wb") as dst:
                dst.write(src.read())
        os.remove(zip_path)
        if gkg_col is not None and USE_GKG_MONGO:
            try:
                n = _gkg_import_csv(csv_path, gkg_col)
                print(f"📥 Imported {n} records from {os.path.basename(csv_path)} → MongoDB")
            except Exception as e:
                print(f"⚠️ MongoDB import failed for {csv_path}: {e}")
            finally:
                try:
                    os.remove(csv_path)
                except OSError:
                    pass
    except Exception as e:
        print(f"⚠️ Extract failed for {zip_path}: {e}")


# Global deduplication to prevent the same URL from being processed multiple times in one run
processed_urls = set()

# ============================
# Parse GDELT files (core optimized version: file-driven loop)
# ============================
def process_single_file(url, companies, rule_manager, avg_date, gkg_col=None):
    """Thread function for processing a single GKG file."""
    filename = os.path.basename(url)
    ts = _gkg_ts(filename)

    # Try MongoDB first, fall back to local CSV
    if USE_GKG_MONGO and gkg_col is not None and _gkg_in_mongo(ts, gkg_col):
        rows = _gkg_query_rows(ts, gkg_col)
        if not rows:
            return []
        import pandas as _pd
        df = _pd.DataFrame(rows)
        df["Date"] = ts[:8]
        df = df[df["URL"].str.startswith("http", na=False)]
        matches = []
        for _, row in df.iterrows():
            for company in companies:
                symbol = company["symbol"]
                keywords = rule_manager.get_keywords(symbol, avg_date)
                pattern = "|".join(r"\b" + re.escape(str(k)) + r"\b" for k in keywords if len(str(k)) > 1)
                combined = f"{row.get('Title','')} {row.get('Raw','')}"
                if re.search(pattern, combined, re.IGNORECASE):
                    article_data = {"title": row.get("Title",""), "content": row.get("Raw",""), "date": row["Date"],
                                    "url": row["URL"]}    # domain_kill needs it (the CSV path already passed it)
                    if rule_manager.should_include(symbol, article_data):
                        matches.append({"row": {"URL": row["URL"], "Title": row.get("Title",""), "Date": row["Date"]}, "company": company})
        return matches

    if not _file_cached(filename):
        return []

    matches = []
    try:
        df = _read_cached_file(filename)
        if df is None or df.empty:
            return []

        # Detect and extract format
        has_xml_column = (26 in df.columns) and (df[26].notna().any())
        if has_xml_column:
            df["URL"] = df[26].astype(str).str.extract(r"(?s)<PAGE_LINKS>(.*?)</PAGE_LINKS>", expand=False).fillna("").str.split(";").str[0]
            df["Title"] = df[26].astype(str).str.extract(r"(?s)<PAGE_TITLE>(.*?)</PAGE_TITLE>", expand=False).fillna("")
            df["Raw"] = df[26].astype(str).map(strip_urls_and_xml)
        else:
            df["URL"] = df[4].astype(str) if 4 in df.columns else ""
            df["Title"] = ""
            context_cols = [22, 26, 28] if any(c in df.columns for c in [22, 26, 28]) else []
            raw_text = df[context_cols].fillna("").agg(" ".join, axis=1) if context_cols else ""
            df["Raw"] = raw_text.map(strip_urls_and_xml) if hasattr(raw_text, "map") else ""

        df["Date"] = filename[:8]
        df = df[df["URL"].str.startswith(("http"), na=False)]
        
        if df.empty:
            return []

        # Pre-build keyword list
        for company in companies:
            symbol = company['symbol']
            keywords = rule_manager.get_keywords(symbol, avg_date)
            # Simple match: content just needs to contain any keyword
            pattern = "|".join(r"\b" + re.escape(str(k)) + r"\b" for k in keywords if len(str(k)) > 1)

            # Use a faster search approach
            mask = df["Title"].str.contains(pattern, case=False, na=False, regex=True) | \
                   df["Raw"].str.contains(pattern, case=False, na=False, regex=True)

            matched_df = df[mask]
            for _, row in matched_df.iterrows():
                final_url = str(row["URL"])
                # Re-verify
                article_data = {"title": row["Title"], "content": row["Raw"], "date": row["Date"]}
                if rule_manager.should_include(symbol, article_data):
                    matches.append({
                        "row": {"URL": final_url, "Title": row["Title"] or f"News about {symbol}", "Date": row["Date"]},
                        "company": company
                    })
    except:
        pass
    return matches

# Headline check (2026-11-04): a company is matched only when one of its own keywords is in the headline or the
# URL slug (special_rules/headline.py, the same check the universe backfill uses: sponsor venues and
# research-report spam do not count), not only somewhere in GDELT's organisation/name lists. Without it, Oracle Park, Schwab-sponsored golf and
# market wraps that list Morgan Stanley were stored as company news (rule check: 0.82 -> 0.96 precision, ~18% of
# relevant rows lost - those naming the company only in the body). CORE_TITLE_GATE=0 turns it off.
CORE_TITLE_GATE = os.getenv("CORE_TITLE_GATE", "1") == "1"

from special_rules.headline import short_names as _short_names, title_gate as _title_gate


def process_file_task(url, rule_manager, ac, all_keywords_map, symbol_to_company, progress_lock, progress, worker_name=None, gkg_col=None):
    filename = os.path.basename(url)
    ts = _gkg_ts(filename)

    # Build DataFrame from MongoDB if available, otherwise fall back to local CSV
    _mongo_rows = None
    if USE_GKG_MONGO and gkg_col is not None and _gkg_in_mongo(ts, gkg_col):
        _mongo_rows = _gkg_query_rows(ts, gkg_col)

    if _mongo_rows is None and not _file_cached(filename):
        return {"matches": [], "rows": 0, "candidates": 0, "sample": "", "filename": filename}

    try:
        t_start = time.time()
        if _mongo_rows is not None:
            import pandas as _pd
            df = _pd.DataFrame(_mongo_rows).rename(columns={"URL": "URL", "Raw": "Raw", "Title": "Title"})
            df["Date"] = ts[:8]
            has_xml = False
        else:
            df = _read_cached_file(filename)
            has_xml = (26 in df.columns) and (df[26].notna().any()) and ("<PAGE_LINKS>" in str(df.iloc[0].get(26, "")))
        t_parse = time.time()

        if df is None or df.empty:
            return {"matches": [], "rows": 0, "candidates": 0, "sample": "", "filename": filename}

        # Detect format (only needed for local CSV path; MongoDB path already has URL/Raw/Title in df)
        if _mongo_rows is None:
            if has_xml:
                df["URL"] = df[26].astype(str).str.extract(r"(?s)<PAGE_LINKS>(.*?)</PAGE_LINKS>", expand=False).fillna("").str.split(";").str[0]
                df["Title"] = df[26].astype(str).str.extract(r"(?s)<PAGE_TITLE>(.*?)</PAGE_TITLE>", expand=False).fillna("")
                df["Raw"] = df[26].astype(str).map(strip_urls_and_xml)
            else:
                df["URL"] = df[4].astype(str) if 4 in df.columns else ""
                df["Title"] = ""
                entity_cols = [7, 9, 11, 23, 24, 26, 28]
                found_cols = [c for c in entity_cols if c in df.columns]
                df["Raw"] = df[found_cols].fillna("").agg(" ".join, axis=1).map(strip_urls_and_xml)

        df = df[df["URL"].str.startswith("http", na=False)]
        social_domains = r"(?:instagram\.com|facebook\.com|twitter\.com|x\.com|tiktok\.com|linkedin\.com)/(?!.*\b(?:news|blog|article|press)\b)"
        df = df[~df["URL"].str.contains(social_domains, case=False, na=False, regex=True)]
        
        if df.empty: return {"matches": [], "rows": 0, "candidates": 0, "sample": "", "filename": filename}

        combined_text = (df["Title"].fillna("") + " " + df["Raw"].fillna("")).str.lower()
        t_combine = time.time()
        texts = combined_text.tolist()
        import numpy as np
        mask_arr = np.fromiter((next(ac.iter(t), None) is not None for t in texts), dtype=bool, count=len(texts))
        matched_df = df[mask_arr]
        t_regex = time.time()
        file_matches = []
        sample_text = ""
        if not matched_df.empty:
            srow = matched_df.iloc[0]
            sample_text = f"title='{str(srow.get('Title', ''))[:50]}' url='{str(srow.get('URL', ''))[:80]}'"

        if progress_lock:
            with progress_lock:
                progress["rules_total_discovered"] += len(matched_df)

        t_iter = t_rule_check = 0.0
        _rule_calls = _slm_req_before = _slm_elapsed_ms_before = 0
        try:
            from special_rules.slm_filter import get_slm_stats
            _slm_stats_before = get_slm_stats()
            _slm_req_before = _slm_stats_before.get("requests", 0)
            _slm_elapsed_ms_before = _slm_stats_before.get("elapsed_ms", 0)
        except Exception:
            pass

        for idx, row in matched_df.iterrows():
            _t0 = time.time()
            row_text = combined_text.loc[idx]
            hit_terms = {}
            for _, kw in ac.iter(row_text):
                for s in all_keywords_map.get(kw, []):
                    hit_terms.setdefault(s, set()).add(kw)
            hit_symbols = set(hit_terms)
            t_iter += time.time() - _t0

            for sym in hit_symbols:
                if CORE_TITLE_GATE and not _title_gate(list(hit_terms[sym]) + _short_names(rule_manager.company_configs.get(sym, {})),
                                                     row["Raw"], row["URL"], title=row["Title"]):
                    continue
                time_info = parse_gdelt_timestamp(filename)
                article_data = {
                    "title": row["Title"], "content": row["Raw"],
                    "date": time_info['date_str'] if time_info else filename[:8],
                    "source_file": filename, "url": row["URL"],
                }
                _t1 = time.time()
                if rule_manager.should_include(sym, article_data):
                    file_matches.append({
                        "row": {
                            "URL": row["URL"], "Title": row["Title"] or f"News about {sym}",
                            "Date": time_info['date_str'] if time_info else filename[:8],
                            "Timestamp": time_info['timestamp_str'] if time_info else filename[:14],
                            "PublishedAt": time_info['iso'] if time_info else None
                        },
                        "company": symbol_to_company.get(sym)
                    })
                t_rule_check += time.time() - _t1
                _rule_calls += 1

            if progress_lock:
                with progress_lock:
                    progress["rules_processed"] += 1
                    if SCAN_RULE_PROGRESS_EVERY_RECORDS > 0 and progress["rules_processed"] % SCAN_RULE_PROGRESS_EVERY_RECORDS == 0:
                        worker = worker_name or threading.current_thread().name
                        print(f"[{worker}] 🧪 Rule check progress: {progress['rules_processed']} records")

        _slm_req_this_file = 0
        _slm_elapsed_this_file = 0.0
        try:
            from special_rules.slm_filter import get_slm_stats
            _slm_stats_after = get_slm_stats()
            _slm_req_this_file = _slm_stats_after.get("requests", 0) - _slm_req_before
            _slm_elapsed_this_file = (_slm_stats_after.get("elapsed_ms", 0) - _slm_elapsed_ms_before) / 1000.0
        except Exception:
            pass

        t_rules = time.time()
        return {
            "matches": file_matches, "rows": len(df), "candidates": len(matched_df),
            "sample": sample_text, "filename": filename,
            "timings": {
                "total": t_rules - t_start, "parse": t_parse - t_start,
                "combine": t_combine - t_parse, "regex": t_regex - t_combine,
                "rules": t_rules - t_regex,
                "rules_iter": t_iter, "rules_check": t_rule_check,
                "slm_elapsed": _slm_elapsed_this_file,
                "rule_calls": _rule_calls, "slm_reqs": _slm_req_this_file,
            },
        }
    except Exception as e:
        print(f"❌ Error processing {filename}: {e}")
        return {"matches": [], "rows": 0, "candidates": 0, "sample": "", "error": str(e), "filename": filename}

def process_batch_files(batch_urls, companies, worker_name=None):
    """Process a batch of GKG files in parallel, efficiently matching all companies."""
    import numpy as np
    _batch_start = time.time()
    rule_manager = get_rule_manager()

    # 1. Compute average date
    batch_dates = []
    for url in batch_urls:
        try: batch_dates.append(datetime.strptime(os.path.basename(url)[:8], "%Y%m%d"))
        except: pass
    avg_date = datetime.now(timezone.utc).replace(tzinfo=None)
    if batch_dates:
        avg_date = min(batch_dates) + (max(batch_dates) - min(batch_dates)) / 2
    avg_date = avg_date.replace(tzinfo=None)

    # 2. Pre-build global keyword map → Aho-Corasick automaton
    import ahocorasick
    all_keywords_map = {}
    ac = ahocorasick.Automaton()
    for company in companies:
        symbol = company['symbol']
        keywords = rule_manager.get_keywords(symbol, avg_date)
        if not keywords:
            keywords = [company.get('cleaned_name', symbol)]
        for k in keywords:
            if not isinstance(k, str) or len(k) <= 1: continue
            k_lower = k.lower()
            if k_lower not in all_keywords_map:
                all_keywords_map[k_lower] = []
                ac.add_word(k_lower, k_lower)
            all_keywords_map[k_lower].append(symbol)

    if not all_keywords_map: return []
    if SHUTDOWN_EVENT.is_set(): return []
    ac.make_automaton()

    print(f"📂 Scanning {len(batch_urls)} files in parallel (Aho-Corasick)...")
    
    all_combined_matches = []
    total_files = len(batch_urls)
    progress_lock = threading.Lock()
    progress = {
        "files_done": 0,
        "rows_scanned": 0,
        "candidates": 0,
        "accepted": 0,
        "rules_total_discovered": 0,
        "rules_processed": 0,
    }
    symbol_to_company = {c['symbol']: c for c in companies}

    prefix = f"{worker_name}-scan" if worker_name else f"{threading.current_thread().name}-scan"

    SCAN_FILE_PROGRESS_INTERVAL = int(os.getenv("SCAN_FILE_PROGRESS_INTERVAL", "10"))
    _last_progress_time = [time.time()]

    _gkg_col = get_gkg_col() if USE_GKG_MONGO else None
    with ThreadPoolExecutor(max_workers=SCAN_WORKERS, thread_name_prefix=prefix) as executor:
        futures = [executor.submit(
            process_file_task,
            url,
            rule_manager,
            ac,
            all_keywords_map,
            symbol_to_company,
            progress_lock,
            progress,
            worker_name,
            _gkg_col,
        ) for url in batch_urls]
        
        _acc = {"total": 0.0, "parse": 0.0, "combine": 0.0, "regex": 0.0,
                "rules": 0.0, "rules_iter": 0.0, "rules_check": 0.0,
                "slm_elapsed": 0.0, "rule_calls": 0, "slm_reqs": 0}

        for future in as_completed(futures):
            res = future.result()
            all_combined_matches.extend(res["matches"])
            with progress_lock:
                progress["files_done"] += 1
                progress["rows_scanned"] += res["rows"]
                progress["candidates"] += res["candidates"]
                progress["accepted"] += len(res["matches"])
                t = res.get("timings", {})
                for k in _acc:
                    _acc[k] += t.get(k, 0)
                done = progress["files_done"]
                worker = worker_name or threading.current_thread().name
                if done % SCAN_FILE_PROGRESS_INTERVAL == 0 or done == total_files:
                    now = time.time()
                    interval = now - _last_progress_time[0]
                    _last_progress_time[0] = now
                    _check_pure = _acc['rules_check'] - _acc['slm_elapsed']
                    print(
                        f"[{worker}] 🔍 Scan {done}/{total_files} "
                        f"rows={progress['rows_scanned']}, candidates={progress['candidates']}, accepted={progress['accepted']} | "
                        f"wall={interval:.1f}s cpu_sum={_acc['total']:.1f}s "
                        f"(parse={_acc['parse']:.1f}s, combine={_acc['combine']:.1f}s, "
                        f"regex={_acc['regex']:.1f}s, rules={_acc['rules']:.1f}s "
                        f"[iter={_acc['rules_iter']:.1f}s, check={_acc['rules_check']:.1f}s"
                        f"(pure={_check_pure:.1f}s, slm={_acc['slm_elapsed']:.1f}s), "
                        f"calls={_acc['rule_calls']}, slm_reqs={_acc['slm_reqs']}])"
                    )
                    for k in _acc:
                        _acc[k] = 0

    # Deduplicate
    seen = set()
    final_output = []
    for m in all_combined_matches:
        key = (m['row']['URL'], m['company']['symbol'])
        if key not in seen:
            seen.add(key)
            final_output.append(m)

    _batch_elapsed = time.time() - _batch_start
    w = worker_name or threading.current_thread().name
    print(f"[{w}] ✅ Scan complete: {len(final_output)} matched, {len(batch_urls)} files, total={_batch_elapsed:.1f}s")
    if progress["rules_total_discovered"] > 0:
        print(
            f"🧪 Rule check done: {progress['rules_processed']}/{progress['rules_total_discovered']} records"
        )

    # Print per-step filter summary
    from special_rules.ambiguous_names import print_filter_summary
    print_filter_summary(w)

    return final_output



# ============================
# Fetch article content
# ============================
def fetch_article(row, company):
    return _extract_article_payload(row, company, debug_trace=DEBUG_TASK_TRACE)


def build_title_only_fallback(row, company, note):
    base_data = _build_article_base_data(row, company)
    title = row.get("Title", "")
    return _finalize_article_result(base_data, title, "", note=note)


def build_parse_executor():
    kwargs = {
        "max_workers": PARSE_WORKERS,
        "mp_context": multiprocessing.get_context("spawn"),
    }
    if sys.version_info >= (3, 11):
        kwargs["max_tasks_per_child"] = PARSE_POOL_MAX_TASKS_PER_CHILD
    return ProcessPoolExecutor(**kwargs)


def process_one_batch(
    batch_idx,
    total_batches,
    batch_urls,
    valid_companies,
    dst_col,
    stuck_urls,
    stuck_urls_lock,
):
    worker = threading.current_thread().name
    log_prefix = f"[{worker}][batch-{batch_idx}]"
    def wlog(msg):
        print(f"{log_prefix} {msg}")

    wlog(f"🚀 Processing File Batch {batch_idx}/{total_batches}...")

    # Download current batch files in real time (when USE_GKG_MONGO=true, save to Data4T and import to MongoDB)
    gkg_col = get_gkg_col() if USE_GKG_MONGO else None
    batch_download_files(batch_urls, batch_size=20, worker_name=worker, gkg_col=gkg_col)

    # A. In-memory matching
    matches = process_batch_files(batch_urls, valid_companies, worker_name=worker)
    if not matches:
        return 0

    # C. DB-level deduplication: check if URLs already exist before fetching
    all_batch_urls = list(set(m["row"]["URL"] for m in matches))
    # per (url, company) since 2026-11-10: another company's copy of the URL does not make this one stored
    existing_urls_cursor = dst_col.find({"url": {"$in": all_batch_urls}}, {"url": 1, "symbol": 1})
    existing_urls = set((doc["url"], doc.get("symbol")) for doc in existing_urls_cursor)

    filtered_matches = [m for m in matches
                        if (m["row"]["URL"], (m.get("company") or {}).get("symbol")) not in existing_urls]
    skipped_db = len(matches) - len(filtered_matches)
    if skipped_db > 0:
        wlog(f"⏭️ Database Deduplication: Skipped {skipped_db} articles already in {DST_COLLECTION}")

    matches = filtered_matches
    if not matches:
        return 0

    wlog(f"📰 Globally crawling {len(matches)} identified articles in parallel...")
    with stuck_urls_lock:
        before_stuck_filter = len(matches)
        matches = [m for m in matches if m["row"]["URL"] not in stuck_urls]
    if before_stuck_filter != len(matches):
        wlog(f"⏭️ Stuck URL skip: {before_stuck_filter - len(matches)}")
    if not matches:
        return 0
    if SHUTDOWN_EVENT.is_set():
        wlog("⚠️ Skip fetch stage because shutdown is in progress")
        return 0

    # Run content fetching in subprocess pool to prevent lxml/newspaper3k native crashes from killing the main process.
    final_results = []
    executor = build_parse_executor()
    timed_out = False
    pool_broken = False
    fetch_stage_start = time.time()
    try:
        matches_iter = iter(matches)
        future_to_meta = {}
        future_to_match = {}
        future_start_ts = {}
        pending = set()
        timed_out_matches = []
        timed_out_urls = []
        total_task_elapsed = 0.0
        total_task_count = 0
        total_timeout_count = 0

        def log_fetch_progress():
            elapsed = time.time() - fetch_stage_start
            rate = completed / elapsed if elapsed > 0 else 0
            avg_task = (total_task_elapsed / total_task_count) if total_task_count > 0 else 0
            remaining = max(len(matches) - completed, 0)
            eta_seconds = (remaining / rate) if rate > 0 else 0
            eta_minutes = eta_seconds / 60 if eta_seconds > 0 else 0
            wlog(
                f"⏳ {completed}/{len(matches)} articles processed in parallel pool... "
                f"(elapsed={elapsed:.1f}s, rate={rate:.2f}/s, avg_task={avg_task:.2f}s, "
                f"pending={len(pending)}, timeouts={total_timeout_count}, eta={eta_minutes:.1f}m)"
            )

        def submit_next_task():
            try:
                m = next(matches_iter)
            except StopIteration:
                return False
            fut = executor.submit(fetch_article, m["row"], m["company"])
            future_to_meta[fut] = f"{m['company']['symbol']}|{m['row']['URL']}"
            future_to_match[fut] = m
            future_start_ts[fut] = time.time()
            pending.add(fut)
            return True

        init_n = min(FETCH_WORKERS, len(matches))
        for _ in range(init_n):
            submit_next_task()

        completed = 0
        last_heartbeat = time.time()
        while pending:
            done_now, _ = concurrent.futures.wait(
                pending, timeout=1, return_when=concurrent.futures.FIRST_COMPLETED
            )

            for future in done_now:
                pending.discard(future)
                try:
                    res = future.result()
                    if res:
                        final_results.append(res)
                except BrokenProcessPool as e:
                    pool_broken = True
                    timed_out = True
                    meta = future_to_meta.get(future, "unknown")
                    wlog(f"⚠️ Parse pool crashed on {meta}: {e}")
                    fallback_match = future_to_match.get(future)
                    if fallback_match:
                        fallback = build_title_only_fallback(
                            fallback_match["row"],
                            fallback_match["company"],
                            note="process_pool_crash_fallback",
                        )
                        if fallback:
                            final_results.append(fallback)
                    remaining_matches = [future_to_match.get(pf) for pf in list(pending)]
                    for pending_match in remaining_matches:
                        if not pending_match:
                            continue
                        fallback = build_title_only_fallback(
                            pending_match["row"],
                            pending_match["company"],
                            note="process_pool_crash_fallback",
                        )
                        if fallback:
                            final_results.append(fallback)
                    pending.clear()
                except Exception as e:
                    if DEBUG_TASK_TRACE:
                        meta = future_to_meta.get(future, "unknown")
                        wlog(f"⚠️ FUTURE ERROR {meta}: {type(e).__name__}: {e}")
                finally:
                    task_started_at = future_start_ts.get(future)
                    if task_started_at is not None:
                        total_task_elapsed += max(time.time() - task_started_at, 0)
                        total_task_count += 1
                    future_to_meta.pop(future, None)
                    future_to_match.pop(future, None)
                    future_start_ts.pop(future, None)
                    completed += 1
                    if completed % 10 == 0 or completed == len(matches):
                        log_fetch_progress()
                    if not SHUTDOWN_EVENT.is_set() and not pool_broken:
                        submit_next_task()

            if pool_broken:
                completed = len(matches)
                break

            # Single URL timeout: skip only the stuck task, do not terminate the whole batch
            now = time.time()
            stale = [
                f for f in list(pending)
                if now - future_start_ts.get(f, now) > FETCH_TASK_TIMEOUT
            ]
            if stale:
                timed_out = True
                total_timeout_count += len(stale)
                stale_metas = [future_to_meta.get(sf, "unknown") for sf in stale]
                for sf in stale:
                    task_started_at = future_start_ts.get(sf)
                    if task_started_at is not None:
                        total_task_elapsed += max(now - task_started_at, 0)
                        total_task_count += 1
                    pending.discard(sf)
                    sf.cancel()
                    meta = future_to_meta.get(sf, "")
                    if "|" in meta:
                        timed_out_urls.append(meta.split("|", 1)[1])
                    future_to_meta.pop(sf, None)
                    pending_match = future_to_match.pop(sf, None)
                    if pending_match:
                        timed_out_matches.append(pending_match)
                        fallback = build_title_only_fallback(
                            pending_match["row"],
                            pending_match["company"],
                            note=f"fetch_timeout_{FETCH_TASK_TIMEOUT}s_fallback",
                        )
                        if fallback:
                            final_results.append(fallback)
                    future_start_ts.pop(sf, None)
                for meta in stale_metas[:10]:
                    wlog(f"   • stuck: {meta}")
                wlog(f"⚠️ FETCH TASK TIMEOUT ({FETCH_TASK_TIMEOUT}s): skipped {len(stale)} stuck URLs in this round.")
                completed += len(stale)
                if completed % 10 == 0 or completed == len(matches):
                    log_fetch_progress()
                if not SHUTDOWN_EVENT.is_set():
                    for _ in stale:
                        if not submit_next_task():
                            break

            if DEBUG_TASK_TRACE and time.time() - last_heartbeat >= 30:
                wlog(f"💓 HEARTBEAT done={completed}/{len(matches)} pending={len(pending)}")
                for pf in list(pending)[:5]:
                    wlog(f"   • pending: {future_to_meta.get(pf, 'unknown')}")
                last_heartbeat = time.time()

        if timed_out_urls:
            append_stuck_urls(timed_out_urls)
            with stuck_urls_lock:
                stuck_urls.update(timed_out_urls)
            wlog(f"⛔ Added {len(set(timed_out_urls))} URLs to stuck blacklist")
            enqueue_retry_urls(timed_out_matches, DST_COLLECTION)
    finally:
        if timed_out:
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            executor.shutdown(wait=True)

    results = final_results
    wlog(f"✅ {len(results)}/{len(matches)} articles successfully crawled in global pool")

    # D. Insert to database
    inserted_count = 0
    if results:
        quality_rank = {"full": 3, "title_only": 2, "url_only": 1}
        quality_stats = {"full": 0, "title_only": 0, "url_only": 0}
        deduped_results = {}
        for art in results:
            quality = art.get("data_quality", "unknown")
            quality_stats[quality] = quality_stats.get(quality, 0) + 1
            url = art.get("url")
            if not url:
                continue
            key = (url, art.get("symbol"))             # one row per company named (plan B, 2026-11-10)
            existing = deduped_results.get(key)
            if existing is None:
                deduped_results[key] = art
                continue
            existing_rank = quality_rank.get(existing.get("data_quality", "url_only"), 0)
            current_rank = quality_rank.get(art.get("data_quality", "url_only"), 0)
            if current_rank > existing_rank:
                deduped_results[key] = art

        bulk_start = time.time()
        ops = [
            UpdateOne(
                {"url": art["url"], "symbol": art.get("symbol")},
                {"$setOnInsert": art},
                upsert=True,
            )
            for art in deduped_results.values()
        ]
        if ops:
            try:
                bulk_result = dst_col.bulk_write(ops, ordered=False)
                inserted_count = int(getattr(bulk_result, "upserted_count", 0) or 0)
            except errors.BulkWriteError as e:
                details = getattr(e, "details", {}) or {}
                inserted_count = int(details.get("nUpserted", 0) or 0)
                write_errors = details.get("writeErrors", [])
                non_dup_errors = [we for we in write_errors if we.get("code") != 11000]
                if non_dup_errors:
                    wlog(f"⚠️ Bulk write had {len(non_dup_errors)} non-duplicate errors")
            except Exception as e:
                wlog(f"⚠️ Bulk write failed: {type(e).__name__}: {e}")
        bulk_elapsed = time.time() - bulk_start

        wlog(
            f"💾 Batch saved: {inserted_count}/{len(deduped_results)} new articles "
            f"(bulk_upsert_time={bulk_elapsed:.2f}s, raw_results={len(results)})"
        )
        wlog("📊 Data Quality Distribution:")
        total_res = len(results)
        wlog(f"  • Full (Content matched): {quality_stats.get('full', 0)} ({quality_stats.get('full', 0)/total_res*100:.1f}%)")
        wlog(f"  • Title Only: {quality_stats.get('title_only', 0)} ({quality_stats.get('title_only', 0)/total_res*100:.1f}%)")
        wlog(f"  • URL Only/Unknown: {quality_stats.get('url_only', 0)} ({quality_stats.get('url_only', 0)/total_res*100:.1f}%)")

    return inserted_count


# ============================
# Multi-process batch worker (module-level, picklable)
# ============================
def _run_batch_worker(worker_id, shutdown_event, urls, valid_companies, total_batches, stuck_urls_initial, shared_inserted=None):
    global SHUTDOWN_EVENT
    SHUTDOWN_EVENT = shutdown_event  # Share the same Event across all functions in this process

    # Unbuffered output in subprocess
    import sys
    sys.stdout.reconfigure(line_buffering=True)

    # Spawned subprocesses do not inherit module-level mappings from the parent; must rebuild here
    _rebuild_filename_to_batch(urls)

    db = get_db()
    dst_col = db[DST_COLLECTION]
    stuck_urls = set(stuck_urls_initial)
    stuck_urls_lock = threading.Lock()

    worker_name = f"{HOST_ID}-worker{worker_id}"
    owner = worker_name
    # Set main thread name so scan logs display the correct worker identifier
    threading.current_thread().name = worker_name
    total_inserted = 0
    print(f"🚀 Started on {platform.system()} as {owner}", flush=True)

    while not SHUTDOWN_EVENT.is_set():
        batch_idx = claim_next_batch(owner)
        if batch_idx is None:
            break
        WORKER_BATCH_CONTEXT[worker_name] = batch_idx
        i = (batch_idx - 1) * BATCH_SIZE
        batch_urls = urls[i: i + BATCH_SIZE]
        heartbeat_stop = threading.Event()

        def heartbeat_loop(b=batch_idx):
            while not heartbeat_stop.wait(QUEUE_HEARTBEAT_SECONDS):
                try:
                    heartbeat_batch(b, owner)
                except Exception as hb_err:
                    print(f"[{owner}] ⚠️ heartbeat failed for batch {b}: {hb_err}")

        heartbeat_thread = threading.Thread(target=heartbeat_loop, name=f"{worker_name}-heartbeat", daemon=True)
        heartbeat_thread.start()
        _batch_t0 = time.time()
        try:
            inserted = process_one_batch(
                batch_idx=batch_idx,
                total_batches=total_batches,
                batch_urls=batch_urls,
                valid_companies=valid_companies,
                dst_col=dst_col,
                stuck_urls=stuck_urls,
                stuck_urls_lock=stuck_urls_lock,
            )
            total_inserted += inserted
            mark_batch_done(batch_idx)
            _batch_elapsed = time.time() - _batch_t0
            print(f"[{owner}] 📈 batch {batch_idx}/{total_batches} done, elapsed={_batch_elapsed:.1f}s, inserted={inserted}, total={total_inserted}")
        except Exception as e:
            print(f"❌ [{owner}] failed on batch {batch_idx}: {e}")
            if "interpreter shutdown" in str(e).lower():
                _mark_shutdown(f"{owner} got interpreter shutdown")
                try:
                    requeue_batch(batch_idx, f"shutdown_requeue: {e}")
                    print(f"🔁 requeued batch {batch_idx} to pending")
                except Exception as requeue_err:
                    print(f"⚠️ requeue failed for batch {batch_idx}: {requeue_err}")
                break
            mark_batch_failed(batch_idx, e)
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=1)
            WORKER_BATCH_CONTEXT.pop(worker_name, None)

    if shared_inserted is not None:
        with shared_inserted.get_lock():
            shared_inserted.value += total_inserted
    print(f"✅ worker{worker_id} finished. total_inserted={total_inserted}")


# ============================
# Main logic
# ============================
if __name__ == "__main__":
    if VERIFY_MODE:
        print("🔍 VERIFY_MODE: checking 'done' batches for internal gaps (no collection will run)\n")
        _verify_urls = get_gkg_file_urls(YEARS_BACK, MAX_FILES)
        verify_and_reopen_incomplete_batches(_verify_urls)
        raise SystemExit(0)

    # Auto-adjust time range: test mode uses the earliest 2 days of data, production mode collects 10 years
    if TEST_MODE:
        # Test mode: fetch approximately 1 day of data
        actual_years_back = None # Triggers earliest-file logic
        actual_max_files = 100    # Approximately 1.05 days of data (96 files/day)
        mode_str = "TEST (approx 1 day, 2 batches)"
    else:
        actual_years_back = YEARS_BACK
        actual_max_files = MAX_FILES
        mode_str = f"PRODUCTION ({YEARS_BACK} years, all batches)"
    
    print(f"🕒 Running OPTIMIZED GDELT extraction - Mode: {mode_str}\n")
    print(
        f"⚙️ Runtime config: scan_workers={SCAN_WORKERS}, fetch_workers={FETCH_WORKERS}, "
        f"parse_workers={PARSE_WORKERS}, article_timeout={ARTICLE_REQUEST_TIMEOUT}s, "
        f"fetch_task_timeout={FETCH_TASK_TIMEOUT}s"
    )

    ensure_index()
    urls = get_gkg_file_urls(actual_years_back, actual_max_files)
    predownload_recent_missing_files(urls)
    
    # 2. Prepare company data
    companies = load_companies()

    # Pre-process company names to avoid redundant computation
    valid_companies = []
    for c in companies:
        c['cleaned_name'] = clean_company_name(c.get('name', ''))
        if c['cleaned_name']:
            valid_companies.append(c)
    
    print(f"🏢 Prepared {len(valid_companies)} companies for matching (all stocks).")
    
    # 3. Process files in batches (File-First Loop)
    total_inserted = 0
    stuck_urls = load_stuck_urls()
    print(f"⛔ Loaded {len(stuck_urls)} historical stuck URLs")

    if TEST_MODE:
        print(f"🧪 TEST MODE: Starting from batch 1")

    # Iterate URLs in batches
    total_batches = (len(urls) + BATCH_SIZE - 1) // BATCH_SIZE
    total_files = len(urls)
    print(f"📌 Global scan target: files={total_files}, batches={total_batches}, batch_size={BATCH_SIZE}")

    # else branch (non-MySQL queue mode): still uses single process; keep these variables
    db = get_db()
    dst_col = db[DST_COLLECTION]
    stuck_urls_lock = threading.Lock()
    progress_lock = threading.Lock()
    progress_state = {
        "scanned_files": 0,
        "done_batches": 0,
    }

    if USE_MYSQL_BATCH_QUEUE:
        print(f"🗂️ MySQL queue mode enabled: workers={BATCH_WORKERS}")
        ensure_task_table()
        requeue_host_running_batches()
        queue_resume_batch = 1
        print("🧭 Queue resume source: MySQL task table only")
        batch_signatures = build_batch_signatures(urls, BATCH_SIZE)
        seed_tasks(total_batches, queue_resume_batch, batch_signatures)

        # Replace module-level threading.Event with multiprocessing.Event so child processes can share it
        mp_shutdown = multiprocessing.Event()
        SHUTDOWN_EVENT = mp_shutdown  # _mark_shutdown in the main process also uses this
        mp_inserted = multiprocessing.Value("i", 0)  # Aggregate per-worker insert counts across processes

        workers = []
        for wid in range(1, BATCH_WORKERS + 1):
            p = multiprocessing.Process(
                target=_run_batch_worker,
                args=(wid, mp_shutdown, urls, valid_companies, total_batches, stuck_urls, mp_inserted),
                name=f"{HOST_ID}-worker{wid}",
                daemon=False,
            )
            workers.append(p)
            p.start()
        try:
            for p in workers:
                p.join()
        except KeyboardInterrupt:
            _mark_shutdown("KeyboardInterrupt in main join")
            for p in workers:
                p.join(timeout=5)
    else:
        for i in range(0, len(urls), BATCH_SIZE):
            batch_idx = (i // BATCH_SIZE) + 1

            batch_urls = urls[i : i + BATCH_SIZE]
            inserted = process_one_batch(
                batch_idx=batch_idx,
                total_batches=total_batches,
                batch_urls=batch_urls,
                valid_companies=valid_companies,
                dst_col=dst_col,
                stuck_urls=stuck_urls,
                stuck_urls_lock=stuck_urls_lock,
            )
            total_inserted += inserted
            with progress_lock:
                progress_state["scanned_files"] += len(batch_urls)
                progress_state["done_batches"] += 1
                pct = (progress_state["scanned_files"] / total_files * 100) if total_files else 0
                print(
                    f"[MainThread] 📈 Global progress: "
                    f"batches={progress_state['done_batches']}/{total_batches}, "
                    f"files={progress_state['scanned_files']}/{total_files} ({pct:.2f}%)"
                )

            if TEST_MODE and batch_idx * BATCH_SIZE >= len(urls):
                print(f"\n🧪 TEST MODE complete. Results saved in '{DST_COLLECTION}'.")
                break

            import gc
            gc.collect()

    if SHUTDOWN_EVENT.is_set():
        print(f"\n⚠️ Exiting with shutdown flag. reason={SHUTDOWN_REASON.get('reason')}")
    print(f"\n🏁 All done! Processed {len(urls)} files. Total articles inserted: {total_inserted}")
