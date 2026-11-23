#!/usr/bin/env python3
"""Synchronize MongoDB `stock_universe` to the tiered 593-stock universe (103 core + 490 extended).

Idempotent:
- Tags all existing `core` symbols with `tier = "core"` without overwriting their metadata.
- Loads the 490 extended company rules (`universe_rules/company_rules/*.json`) and membership
  index tags (`/Volumes/Data4T/universe/membership.parquet`), skipping any `core` symbol.
- Ensures a unique index on `symbol` and upserts `tier = "extended"` entries.

Usage:
    .venv311/bin/python tools/sync_universe_593.py --dry-run
    .venv311/bin/python tools/sync_universe_593.py
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)

DEFAULT_RULES_DIR = ROOT / "collectors" / "news" / "gdelt" / "universe_rules" / "company_rules"
DEFAULT_NAMES_FILE = DEFAULT_RULES_DIR.parent / "names.json"
DEFAULT_MEMBERSHIP = Path("/Volumes/Data4T/universe/membership.parquet")
LOCAL_MONGO_URI = os.getenv("LOCAL_MONGO_URI", "mongodb://root:root@127.0.0.1:37018/?authSource=admin")


def resolve_mongo_client() -> MongoClient:
    """Connect to MongoDB, falling back from container hostname `mongo6` to host loopback."""
    uri = os.getenv("MONGO_URI") or LOCAL_MONGO_URI
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        return client
    except Exception:
        parsed = urlparse(uri)
        if parsed.hostname in {"mongo6", "mongodb", "mongo"}:
            fb = urlparse(LOCAL_MONGO_URI)
            alt = urlunparse((parsed.scheme or fb.scheme, fb.netloc, parsed.path or fb.path,
                              parsed.params, fb.query, parsed.fragment))
            client = MongoClient(alt, serverSelectionTimeoutMS=5000)
            client.admin.command("ping")
            return client
        raise


def load_index_map(membership_path: Path) -> dict[str, str]:
    """Return {ticker: index_name} from membership.parquet if available."""
    if not membership_path.exists():
        return {}
    import pandas as pd

    df = pd.read_parquet(membership_path, columns=["ticker", "index"])
    out: dict[str, str] = {}
    for _, row in df.iterrows():
        t = str(row["ticker"]).strip().upper().replace(".", "-")
        idx = str(row.get("index") or "extended").strip()
        if t and (t not in out or idx == "SP500"):
            out[t] = idx
    return out


def load_sector_map(names_path: Path = DEFAULT_NAMES_FILE) -> dict[str, str]:
    """Return {normalized_symbol: sector} from names.json if available."""
    if not names_path.exists():
        return {}
    raw = json.loads(names_path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for key, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        sym = str(key).strip().upper().replace(".", "-")
        sector = str(entry.get("sector") or "").strip()
        if sym and sector:
            out[sym] = sector
    return out


def build_extended_docs(
    rules_dir: Path,
    core_symbols: set[str],
    index_map: dict[str, str] | None = None,
    sector_map: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build normalized extended-tier universe docs from rule JSON files."""
    index_map = index_map or {}
    sector_map = sector_map or {}
    docs: list[dict[str, Any]] = []
    for path in sorted(rules_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        sym = str(payload.get("symbol") or path.stem).strip().upper()
        if not sym or sym in core_symbols:
            continue
        sector = (
            sector_map.get(sym)
            or sector_map.get(sym.replace(".", "-"))
            or str(payload.get("sector") or "").strip()
            or "Unknown"
        )
        docs.append({
            "symbol": sym,
            "name": str(payload.get("name") or sym).strip(),
            "sector": sector,
            "index": index_map.get(sym, "extended"),
            "tier": "extended",
        })
    return docs


def sync_universe(
    db,
    rules_dir: Path = DEFAULT_RULES_DIR,
    membership_path: Path = DEFAULT_MEMBERSHIP,
    names_path: Path = DEFAULT_NAMES_FILE,
    dry_run: bool = False,
) -> dict[str, int]:
    """Ensure `stock_universe` holds core (103) + extended (490) with unique `symbol` index."""
    col = db["stock_universe"]
    if not dry_run:
        col.create_index([("symbol", 1)], unique=True)

    # Existing docs without explicit tier="extended" belong to the core pool.
    existing_docs = list(col.find({}, {"symbol": 1, "tier": 1, "_id": 0}))
    core_syms = {d["symbol"] for d in existing_docs if d.get("tier") != "extended" and d.get("symbol")}
    missing_core_tier = [d["symbol"] for d in existing_docs if d.get("tier") is None and d.get("symbol")]

    index_map = load_index_map(membership_path)
    sector_map = load_sector_map(names_path)
    extended_docs = build_extended_docs(rules_dir, core_syms, index_map, sector_map)
    now_iso = datetime.now(UTC).isoformat()

    if not dry_run:
        if missing_core_tier:
            col.update_many({"symbol": {"$in": missing_core_tier}}, {"$set": {"tier": "core"}})
        ops = []
        for doc in extended_docs:
            set_fields = {
                "name": doc["name"],
                "index": doc["index"],
                "tier": "extended",
                "updatedAt": now_iso,
            }
            insert_fields = {"symbol": doc["symbol"]}
            if doc["sector"] != "Unknown":
                set_fields["sector"] = doc["sector"]
            else:
                insert_fields["sector"] = "Unknown"
            ops.append(
                UpdateOne(
                    {"symbol": doc["symbol"]},
                    {"$set": set_fields, "$setOnInsert": insert_fields},
                    upsert=True,
                )
            )
        if ops:
            col.bulk_write(ops, ordered=False)

    after_core = len(core_syms) if dry_run else col.count_documents({"tier": "core"})
    after_ext = len(extended_docs) if dry_run else col.count_documents({"tier": "extended"})
    return {
        "core": after_core,
        "extended": after_ext,
        "total": after_core + after_ext,
        "core_tagged": len(missing_core_tier),
        "extended_upserts": len(extended_docs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync MongoDB stock_universe to tiered 593 symbols.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rules-dir", type=Path, default=DEFAULT_RULES_DIR)
    ap.add_argument("--membership", type=Path, default=DEFAULT_MEMBERSHIP)
    ap.add_argument("--names-file", type=Path, default=DEFAULT_NAMES_FILE)
    args = ap.parse_args()

    client = resolve_mongo_client()
    res = sync_universe(
        client["quant_data"],
        args.rules_dir,
        args.membership,
        names_path=args.names_file,
        dry_run=args.dry_run,
    )
    prefix = "[DRY RUN] " if args.dry_run else ""
    print(f"{prefix}stock_universe sync: {json.dumps(res)}")


if __name__ == "__main__":
    main()
