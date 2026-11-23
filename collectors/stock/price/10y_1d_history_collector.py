import argparse
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne, errors

# =========================================================
# 1. Load env & Mongo connection
# =========================================================

CURRENT = Path(__file__).resolve()
ROOT = CURRENT.parents[3]
GLOBAL_ENV = ROOT / ".env"

load_dotenv(GLOBAL_ENV, override=False)
print(f"Loaded GLOBAL .env: {GLOBAL_ENV}")

MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise RuntimeError("Missing MONGO_URI")
LOCAL_MONGO_URI = os.getenv("LOCAL_MONGO_URI", "mongodb://root:root@127.0.0.1:37018/?authSource=admin")

BENCHMARKS = ["SPY", "QQQ"]
DEFAULT_PARQUET_DIR = Path(os.getenv("UNIVERSE_BARS_DIR", "/Volumes/Data4T/universe/bars"))
BATCH_SIZE = int(os.getenv("PRICE_BATCH_SIZE", "50"))

_CLIENT: MongoClient | None = None


def get_client() -> MongoClient:
    """Return a shared MongoClient, falling back from container hostname to localhost."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    try:
        c = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        c.admin.command("ping")
        _CLIENT = c
        return _CLIENT
    except Exception:
        parsed = urlparse(MONGO_URI)
        if parsed.hostname in {"mongo6", "mongodb", "mongo"}:
            fb = urlparse(LOCAL_MONGO_URI)
            alt = urlunparse((parsed.scheme or fb.scheme, fb.netloc, parsed.path or fb.path,
                              parsed.params, fb.query, parsed.fragment))
            c = MongoClient(alt, serverSelectionTimeoutMS=5000)
            c.admin.command("ping")
            _CLIENT = c
            return _CLIENT
        raise


# =========================================================
# 2. Load stock universe & symbol helpers
# =========================================================

def to_yf_symbol(symbol: str) -> str:
    """Convert canonical symbol (e.g. BRK.B) to Yahoo Finance ticker format (BRK-B)."""
    return symbol.strip().upper().replace(".", "-")


def _midnight_utc_iso(ts) -> str:
    d = pd.Timestamp(ts).date()
    return datetime(d.year, d.month, d.day, tzinfo=UTC).isoformat()


def load_stock_universe() -> list[str]:
    col = get_client()["quant_data"]["stock_universe"]
    symbols = [s["symbol"] for s in col.find({}, {"symbol": 1, "_id": 0}) if s.get("symbol")]
    # Benchmarks kept beside the universe (2026-11-15): N.6 scores news judgments by the excess return over
    # SPY between the same open / close bars as the stock's.
    symbols += [b for b in BENCHMARKS if b not in symbols]
    sym_filter = os.getenv("SYMBOLS_FILTER", "")
    if sym_filter:
        allowed = {s.strip().upper() for s in sym_filter.split(",") if s.strip()}
        symbols = [s for s in symbols if s in allowed]
    print(f"Loaded {len(symbols)} stock symbols")
    return symbols


# =========================================================
# 3. Safe scalar & DataFrame parsing
# =========================================================

def val(x):
    """Return scalar float/int regardless of MultiIndex."""
    if isinstance(x, pd.Series):
        return float(x.iloc[0])
    return float(x)


def df_to_records(symbol: str, df: pd.DataFrame, collected_at: str | None = None) -> list[dict]:
    """Convert an OHLCV DataFrame for one symbol into normalized MongoDB history records."""
    if df is None or df.empty:
        return []
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    if len(needed) < 5:
        return []
    df = df[needed].dropna()
    now_iso = collected_at or datetime.now(UTC).isoformat()
    records = []
    for ts, row in df.iterrows():
        try:
            records.append({
                "symbol": symbol,
                "timestamp": _midnight_utc_iso(ts),
                "open": val(row["Open"]),
                "high": val(row["High"]),
                "low": val(row["Low"]),
                "close": val(row["Close"]),
                "volume": int(val(row["Volume"])),
                "interval": "1d",
                "source": "yahoo",
                "collectedAt": now_iso,
            })
        except Exception as e:
            print(f"⚠️ Row parse error for {symbol}: {e}")
    return records


def extract_batch_frames(df: pd.DataFrame, yf_to_canonical: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Split a `yf.download` DataFrame (single or multi-ticker) by canonical symbol."""
    if df is None or df.empty:
        return {}
    out: dict[str, pd.DataFrame] = {}
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = set(df.columns.get_level_values(0))
        lvl1 = set(df.columns.get_level_values(1))
        for yf_sym, canon in yf_to_canonical.items():
            if yf_sym in lvl0:
                out[canon] = df[yf_sym]
            elif yf_sym in lvl1:
                out[canon] = df.xs(yf_sym, axis=1, level=1)
    elif len(yf_to_canonical) == 1:
        canon = next(iter(yf_to_canonical.values()))
        out[canon] = df
    return out


# =========================================================
# 4. Fetch 1D history (single & batched)
# =========================================================

def fetch_daily_history(symbol, period="10y", interval="1d"):
    import yfinance as yf

    try:
        df = yf.download(
            to_yf_symbol(symbol),
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as e:
        print(f"❌ {symbol} download failed: {e}")
        return []

    if df is None or df.empty:
        print(f"⚠️ No data for {symbol}")
        return []
    return df_to_records(symbol, df)


def fetch_batch_history(symbols: list[str], period: str = "1mo", interval: str = "1d") -> list[dict]:
    """Fetch a batch of symbols via a single `yf.download` call, with single-symbol fallback."""
    if not symbols:
        return []
    import yfinance as yf

    yf_to_canon = {to_yf_symbol(s): s for s in symbols}
    try:
        df = yf.download(
            list(yf_to_canon.keys()),
            period=period,
            interval=interval,
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
        frames = extract_batch_frames(df, yf_to_canon)
        records: list[dict] = []
        now_iso = datetime.now(UTC).isoformat()
        for canon in symbols:
            sub = frames.get(canon)
            if sub is not None and not sub.empty:
                records.extend(df_to_records(canon, sub, collected_at=now_iso))
        return records
    except Exception as e:
        print(f"⚠️ Batch download failed ({e}); falling back to sequential fetch for {len(symbols)} symbols")
        records = []
        for sym in symbols:
            records.extend(fetch_daily_history(sym, period=period, interval=interval))
        return records


# =========================================================
# 5. Save to MongoDB (idempotent bulk upsert)
# =========================================================

def save_history(records: list[dict], overwrite: bool = True) -> int:
    if not records:
        return 0
    col = get_client()["quant_data"]["stock_prices_history"]
    try:
        col.create_index([("symbol", 1), ("timestamp", 1)], unique=True, sparse=True)
    except Exception:
        pass

    op_key = "$set" if overwrite else "$setOnInsert"
    changed = 0
    for i in range(0, len(records), 2000):
        chunk = records[i: i + 2000]
        ops = [
            UpdateOne(
                {"symbol": rec["symbol"], "timestamp": rec["timestamp"]},
                {op_key: rec},
                upsert=True,
            )
            for rec in chunk
        ]
        res = col.bulk_write(ops, ordered=False)
        changed += (res.upserted_count + res.modified_count) if overwrite else res.upserted_count
    return changed


def seed_from_parquet(symbols: list[str], parquet_dir: Path = DEFAULT_PARQUET_DIR) -> int:
    """Bulk-seed historical daily bars from local Parquet files for symbols missing recent history."""
    if not parquet_dir.exists():
        print(f"⚠️ Parquet seed dir missing: {parquet_dir}")
        return 0

    col = get_client()["quant_data"]["stock_prices_history"]
    latest_by_sym = {
        r["_id"]: (r["max_ts"], r["cnt"])
        for r in col.aggregate([{"$group": {"_id": "$symbol", "max_ts": {"$max": "$timestamp"}, "cnt": {"$sum": 1}}}])
    }
    needed = [
        sym for sym in symbols
        if sym not in latest_by_sym
        or latest_by_sym[sym][1] < 250
        or (latest_by_sym[sym][0] or "") < "2026-11-01"
    ]
    print(f"=== Parquet seed: {len(needed)}/{len(symbols)} symbols need historical bars from {parquet_dir} ===")

    total = 0
    for sym in needed:
        p = parquet_dir / f"{to_yf_symbol(sym)}.daily.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        recs = df_to_records(sym, df)
        added = save_history(recs, overwrite=False)
        total += added
    print(f"Parquet seed inserted {total:,} records")
    return total


# =========================================================
# 6. Main collector
# =========================================================

def collect_history_all(
    period: str | None = None,
    seed_parquet_dir: Path | None = None,
    skip_yf: bool = False,
) -> int:
    symbols = load_stock_universe()

    if seed_parquet_dir is not None:
        seed_from_parquet(symbols, seed_parquet_dir)

    if skip_yf:
        return 0

    period = period or os.getenv("PRICE_HISTORY_PERIOD", "1mo")
    sleep_s = float(os.getenv("PRICE_HISTORY_SLEEP", "0.5"))
    print(f"\n=== Task: batched 1d history (period={period}, symbols={len(symbols)}, batch={BATCH_SIZE}) ===")

    total = 0
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i: i + BATCH_SIZE]
        recs = fetch_batch_history(batch, period=period)
        count = save_history(recs)
        total += count
        print(f"Batch {i // BATCH_SIZE + 1} ({len(batch)} syms): inserted {count} new bars")
        if i + BATCH_SIZE < len(symbols) and sleep_s > 0:
            time.sleep(sleep_s)

    print(f"\n=== DONE: Inserted {total} records ===")
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect daily stock price history for stock_universe + SPY.")
    ap.add_argument("--seed-parquet", nargs="?", const=str(DEFAULT_PARQUET_DIR), default=None,
                    help="Seed historical bars from local Parquet files before incremental fetch.")
    ap.add_argument("--period", default=None, help="Override yfinance download period (default: 1mo).")
    ap.add_argument("--skip-yf", action="store_true", help="Only run --seed-parquet without hitting Yahoo Finance.")
    args = ap.parse_args()
    seed_dir = Path(args.seed_parquet) if args.seed_parquet else None
    collect_history_all(period=args.period, seed_parquet_dir=seed_dir, skip_yf=args.skip_yf)


if __name__ == "__main__":
    main()
