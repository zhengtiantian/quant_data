"""Daily advice per holding from learned models (PROJECT_PLAN Q.16, 2026-11-02).

What the user asked for: advice on the action that a model produces every day, several times a day,
from price, events and news, over the horizons they hold for (1-5 days, 2-4 weeks, and months when a
position is deep under water), starting with INTC. Not hand rules: the models learn from 102 stocks'
daily history (2016-2026) what followed each kind of day, and the advice is what they predict.

  build    one row per stock and session: ~35 features known at that close (returns, trend, drawdown,
           volatility, the last large drop, the earnings cycle from the report dates, peers (a chip basket),
           SPY, VIX, and the news store's daily sentiment / volume / negative-event counts), and labels:
           the return from the next open to the close 5, 20 and 60 sessions later, and the lowest low
           on the way
  train    per horizon, walk-forward by year (train on earlier years with an embargo, test the next,
           2019-2026): LightGBM quantile models (10th / 50th / 90th percentile of the return) and a
           classifier for P(up); an MLP (neural network) on the same features as challenger. Reported:
           rank IC, calibration of P(up), coverage of the 10th percentile, and the decision test (do days
           the model calls "reduce" go on to do worse than days it calls "hold", and "add" better?).
           Then the final models on every labelled day
  predict  today's features for the given symbols (fresh bars from yfinance, news features from the
           store) -> /Volumes/Data4T/daily_advice/latest.json, read by quant_ai's daily action

Usage: .venv311/bin/python research/models/daily_advice.py build|train|predict [SYMBOLS...]
"""

from __future__ import annotations

import json
import math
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
# The stocks to advise on are the ones held now, read from quant_ai (its database is the record of the
# portfolio); the list was hard-coded in the DAG until 2026-11-21 and drifted from the real holdings.
QUANT_AI_SYMBOLS = os.getenv("QUANT_AI_SYMBOLS_URL", "http://127.0.0.1:18000/api/markets/portfolio/symbols")
FEATURES_PARQUET = Path("/Volumes/Data4T/factor_lab/features.parquet")
HORIZONS = (5, 20, 60)
QUANTILES = (0.1, 0.5, 0.9)
FIRST_TEST_YEAR = 2019
SEED = 7
SEMIS = ["INTC", "TSM", "MU", "AMD", "NVDA", "AVGO", "AMAT", "LRCX", "KLAC", "QCOM", "ADI", "TXN", "MCHP", "ASML", "ARM", "SMCI", "STX", "WDC"]
NEWS_COLS = ["avg_sentiment_3d", "avg_sentiment_5d", "sentiment_shift_5d", "news_count_5d", "news_burst_20d",
             "negative_event_count_5d", "high_signal_count_3d"]
# What each feature means, for the explanation on the page
LABELS = {
    "r1": ("today's move", "当天涨跌"), "r5": ("5-day move", "5 天涨跌"), "r20": ("20-day move", "20 天涨跌"),
    "r60": ("60-day move", "60 天涨跌"), "dist_sma20": ("vs 20-day average", "相对 20 日均线"),
    "dist_sma50": ("vs 50-day average", "相对 50 日均线"), "dist_sma200": ("vs 200-day average", "相对 200 日均线"),
    "dd_60": ("below the 60-day high", "距 60 日高点"), "dd_252": ("below the 1-year high", "距一年高点"),
    "up_60low": ("above the 60-day low", "距 60 日低点"), "atr_pct": ("daily range (ATR)", "日波动幅度（ATR）"),
    "vol20": ("20-day volatility", "20 日波动率"), "vol_ratio": ("volatility now vs 3 months", "近期波动 / 3 个月波动"),
    "rsi14": ("RSI", "RSI"), "gap": ("opening gap", "开盘跳空"), "close_loc": ("close within the day's range", "收盘在当日区间的位置"),
    "volu_ratio": ("volume vs 20-day average", "成交量 / 20 日均量"), "down_streak": ("down days in a row", "连跌天数"),
    "drop_atr": ("today's drop in ATR", "当天跌幅（ATR 倍数）"), "since_bigdrop": ("sessions since a large drop", "距上次大跌的交易日"),
    "bigdrop_atr": ("size of the last large drop", "上次大跌的幅度"), "since_report": ("sessions since the report", "财报后第几个交易日"),
    "report_ret": ("move on the last report", "上次财报当天涨跌"), "to_report": ("days to the next report", "距下次财报天数"),
    "spy_r5": ("S&P 500, 5 days", "标普 500 近 5 天"), "spy_r20": ("S&P 500, 20 days", "标普 500 近 20 天"),
    "semi_r5": ("chip stocks, 5 days", "芯片股近 5 天"), "semi_r20": ("chip stocks, 20 days", "芯片股近 20 天"),
    "rel_semi20": ("vs chip stocks, 20 days", "相对芯片股（20 天）"), "vix": ("VIX", "VIX"), "vix_pct": ("VIX percentile", "VIX 百分位"),
    "avg_sentiment_3d": ("news sentiment, 3 days", "新闻情绪（3 天）"), "avg_sentiment_5d": ("news sentiment, 5 days", "新闻情绪（5 天）"),
    "sentiment_shift_5d": ("change in news sentiment", "新闻情绪变化"), "news_count_5d": ("news volume, 5 days", "新闻量（5 天）"),
    "news_burst_20d": ("news burst", "新闻爆发度"), "negative_event_count_5d": ("negative events, 5 days", "负面事件数（5 天）"),
    "high_signal_count_3d": ("high-impact news, 3 days", "高影响新闻（3 天）"),
}
FEATS = list(LABELS)


# ------------------------------------------------------------------ data

def _daily(sym: str) -> pd.DataFrame:
    d = pd.read_parquet(EP_DIR / f"{sym}.daily.parquet")[["Open", "High", "Low", "Close", "Volume"]]
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    return d[~d.index.duplicated()].sort_index().dropna()


def symbols() -> list:
    return sorted(p.name.split(".")[0] for p in EP_DIR.glob("*.daily.parquet") if not p.name.startswith("SPY."))


def report_days(sym: str):
    """(sessions holding a report's reaction, scheduled future report dates) from the earnings file."""
    try:
        rows = json.loads((EP_DIR / f"{sym}.earnings.json").read_text())
    except FileNotFoundError:
        return [], []
    past, future = [], []
    for r in rows:
        t = pd.Timestamp(r["time"])
        if t.tzinfo is None:
            continue
        local = t.tz_convert("America/New_York")
        day = local.tz_localize(None).normalize()
        (future if r.get("eps") is None else past).append((day, local.hour >= 16))
    return past, sorted(d for d, _ in future)


def features(d: pd.DataFrame, spy: pd.Series, semi: pd.Series, past_reports, future_reports, news: pd.DataFrame | None,
             macro: pd.DataFrame | None) -> pd.DataFrame:
    c, o, h, l, v = d.Close, d.Open, d.High, d.Low, d.Volume
    pc = c.shift()
    ret = c.pct_change()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    f = pd.DataFrame(index=d.index)
    for n in (1, 5, 20, 60):
        f[f"r{n}"] = (c / c.shift(n) - 1) * 100
    for n in (20, 50, 200):
        f[f"dist_sma{n}"] = (c / c.rolling(n).mean() - 1) * 100
    f["dd_60"] = (c / c.rolling(60).max() - 1) * 100
    f["dd_252"] = (c / c.rolling(252, min_periods=120).max() - 1) * 100
    f["up_60low"] = (c / c.rolling(60).min() - 1) * 100
    f["atr_pct"] = atr / c * 100
    f["vol20"] = ret.rolling(20).std() * 100
    f["vol_ratio"] = ret.rolling(20).std() / ret.rolling(60).std()
    up, dn = ret.clip(lower=0).rolling(14).mean(), (-ret.clip(upper=0)).rolling(14).mean()
    f["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    f["gap"] = (o / pc - 1) * 100
    f["close_loc"] = ((c - l) / (h - l)).where(h > l, 0.5)
    f["volu_ratio"] = v / v.rolling(20).mean().shift()
    down = (ret < 0).astype(int)
    f["down_streak"] = down.groupby((down == 0).cumsum()).cumsum()
    drop = (pc - c) / atr.shift()
    f["drop_atr"] = drop
    big = drop >= 2
    last_big = pd.Series(np.where(big, np.arange(len(d)), np.nan), index=d.index).ffill()
    f["since_bigdrop"] = (np.arange(len(d)) - last_big).clip(upper=250).fillna(250)
    f["bigdrop_atr"] = pd.Series(np.where(big, drop, np.nan), index=d.index).ffill().fillna(0)
    # the earnings cycle: sessions since the last report's reaction, its move, days to the next report
    sess = []
    for day, after_close in past_reports:
        pos = d.index.searchsorted(day)
        if after_close and pos < len(d) and d.index[pos] == day:
            pos += 1
        if pos < len(d):
            sess.append(pos)
    mark = np.full(len(d), np.nan)
    rep_ret = np.full(len(d), np.nan)
    for p in sess:
        mark[p] = p
        rep_ret[p] = ret.iloc[p] * 100
    f["since_report"] = (np.arange(len(d)) - pd.Series(mark).ffill().values).clip(max=120)
    f["report_ret"] = pd.Series(rep_ret).ffill().values
    all_days = sorted({d.index[min(p, len(d) - 1)] for p in sess} | set(future_reports))
    nxt = pd.Series(pd.NaT, index=d.index)
    j = 0
    for i, t in enumerate(d.index):
        while j < len(all_days) and all_days[j] <= t:
            j += 1
        nxt.iloc[i] = all_days[j] if j < len(all_days) else pd.NaT
    f["to_report"] = ((nxt - d.index.to_series()).dt.days).clip(upper=120)
    f["spy_r5"] = (spy / spy.shift(5) - 1).reindex(d.index) * 100
    f["spy_r20"] = (spy / spy.shift(20) - 1).reindex(d.index) * 100
    f["semi_r5"] = ((1 + semi).rolling(5).apply(np.prod, raw=True) - 1).reindex(d.index) * 100
    f["semi_r20"] = ((1 + semi).rolling(20).apply(np.prod, raw=True) - 1).reindex(d.index) * 100
    f["rel_semi20"] = f["r20"] - f["semi_r20"]
    if macro is not None:
        f["vix"] = macro["macro_vix"].reindex(d.index).ffill()
        f["vix_pct"] = macro["macro_vix_pctile_252d"].reindex(d.index).ffill()
    else:
        f["vix"] = f["vix_pct"] = np.nan
    for col in NEWS_COLS:
        f[col] = news[col].reindex(d.index) if news is not None and col in news else np.nan
    for col in ("news_count_5d", "negative_event_count_5d", "high_signal_count_3d"):
        f[col] = np.log1p(f[col])
    return f[FEATS]


def labels(d: pd.DataFrame) -> pd.DataFrame:
    o1 = d.Open.shift(-1)                       # decided at the close, done at the next open
    lab = pd.DataFrame(index=d.index)
    for hz in HORIZONS:
        lab[f"y{hz}"] = (d.Close.shift(-hz) / o1 - 1) * 100
        low = d.Low[::-1].rolling(hz, min_periods=hz).min()[::-1].shift(-1)
        lab[f"mdd{hz}"] = (low / o1 - 1) * 100
    return lab


def point_in_time(df: pd.DataFrame) -> pd.DataFrame:
    """With UNIVERSE_MEMBERSHIP set (research/universe/build_universe.py), keep a stock's day only while
    it was in the index then: the universe the user faced on that day, not today's survivors."""
    path = os.getenv("UNIVERSE_MEMBERSHIP")
    if not path:
        return df
    m = pd.read_parquet(path)
    # renamed tickers: the old name's membership belongs to the bars stored under the new one
    renames = {"FB": "META", "ANTM": "ELV", "ABC": "COR", "BLL": "BALL", "CDAY": "DAY", "COG": "CTRA", "PEAK": "DOC", "HCP": "DOC",
               "FLT": "CPAY", "WLTW": "WTW", "RE": "EG", "FISV": "FI", "DISCA": "WBD", "CBS": "PARA", "VIAC": "PARA", "PKI": "RVTY",
               "SYMC": "GEN", "NLOK": "GEN", "GPS": "GAP", "ADS": "BFH", "KORS": "CPRI", "TSO": "ANDV", "HRS": "LHX", "UTX": "RTX"}
    m["symbol"] = m.ticker.replace(renames).str.replace(".", "-", regex=False)
    keep = np.zeros(len(df), bool)
    for sym, iv in m.groupby("symbol"):
        rows = (df.symbol == sym).values
        if not rows.any():
            continue
        d = df.date.values
        inside = np.zeros(len(df), bool)
        for st, en in zip(iv.start, iv.end):
            inside |= (d >= np.datetime64(st)) & ((d < np.datetime64(en)) if pd.notna(en) else True)
        keep |= rows & inside
    print(f"point in time: {keep.sum():,} of {len(df):,} stock-days were index members on the day")
    return df[keep].reset_index(drop=True)


def news_frame() -> dict:
    f = pd.read_parquet(FEATURES_PARQUET, columns=["trade_date", "symbol"] + NEWS_COLS + ["macro_vix", "macro_vix_pctile_252d"])
    f = f[f.trade_date.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)].copy()
    f["date"] = pd.to_datetime(f.trade_date)
    f = f.sort_values("date").drop_duplicates(["symbol", "date"], keep="last")      # a day can be stored twice
    macro = f[f.symbol == "AAPL"].set_index("date")[["macro_vix", "macro_vix_pctile_252d"]].sort_index()
    by = {s: g.set_index("date")[NEWS_COLS].sort_index() for s, g in f.groupby("symbol")}
    return by, macro


def semi_returns(daily: dict) -> pd.Series:
    rets = pd.DataFrame({s: daily[s].Close.pct_change() for s in SEMIS if s in daily})
    return rets.mean(axis=1)


def build() -> pd.DataFrame:
    syms = symbols()
    daily = {s: _daily(s) for s in syms}
    spy = _daily("SPY").Close
    semi = semi_returns(daily)
    news, macro = news_frame()
    parts = []
    for s in syms:
        d = daily[s]
        if len(d) < 300:
            continue
        past, future = report_days(s)
        f = features(d, spy, semi, past, future, news.get(s), macro)
        x = f.join(labels(d))
        x["symbol"], x["date"] = s, x.index
        parts.append(x[x.index >= "2016-01-01"])
    df = pd.concat(parts, ignore_index=True)
    df = point_in_time(df)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "dataset.parquet")
    print(f"dataset: {len(df):,} stock-days, {df.symbol.nunique()} stocks, {df.date.min().date()}..{df.date.max().date()}")
    return df


# ------------------------------------------------------------------ models

def _lgb(objective, alpha=None):
    import lightgbm as lgb
    kw = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, verbose=-1)
    if objective == "binary":
        return lgb.LGBMClassifier(**kw)
    return lgb.LGBMRegressor(objective="quantile", alpha=alpha, **kw)


def advice_from(p_up20: float, q50_20: float, q10_20: float, p_up5: float, thr: dict) -> str:
    """The model's call: reduce when the 20-day odds and median both point down, add when both point up
    with a bounded downside; otherwise hold. Thresholds are set in train() from the walk-forward."""
    if p_up20 <= thr["reduce_p"] and q50_20 < 0:
        return "reduce"
    if p_up20 >= thr["add_p"] and q50_20 > 0 and q10_20 > thr["add_q10"]:
        return "add"
    return "hold"


def train() -> dict:
    from scipy.stats import spearmanr
    df = pd.read_parquet(OUT / "dataset.parquet")
    df[FEATS] = df[FEATS].replace([np.inf, -np.inf], np.nan)          # a zero-volume stretch divides by zero
    df["year"] = df.date.dt.year
    preds = []
    for y in range(FIRST_TEST_YEAR, int(df.year.max()) + 1):
        te = df[df.year == y].copy()
        if te.empty:
            continue
        for hz in HORIZONS:
            embargo = pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=int(hz * 1.5))
            tr = df[(df.date < embargo) & df[f"y{hz}"].notna()]
            m = _lgb("binary").fit(tr[FEATS], (tr[f"y{hz}"] > 0).astype(int))
            te[f"p_up{hz}"] = m.predict_proba(te[FEATS])[:, 1]
            for q in QUANTILES:
                mq = _lgb("quantile", q).fit(tr[FEATS], tr[f"y{hz}"])
                te[f"q{int(q * 100)}_{hz}"] = mq.predict(te[FEATS])
            if hz == 20:                                         # the neural-network challenger
                from sklearn.neural_network import MLPRegressor
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler
                from sklearn.impute import SimpleImputer
                sub = tr.sample(min(len(tr), 120000), random_state=SEED)
                mlp = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=60, random_state=SEED))
                mlp.fit(sub[FEATS], sub["y20"].clip(-60, 60))
                te["mlp_20"] = mlp.predict(te[FEATS])
        preds.append(te)
        print(f"  walk-forward {y}: {len(te):,} test days", flush=True)
    pr = pd.concat(preds, ignore_index=True)
    pr.to_parquet(OUT / "walkforward.parquet")

    rep = {"test_years": f"{FIRST_TEST_YEAR}-{int(df.year.max())}", "test_days": int(len(pr)), "horizons": {}}
    for hz in HORIZONS:
        s = pr.dropna(subset=[f"y{hz}"])
        ic = s.groupby("date").apply(lambda g: spearmanr(g[f"q50_{hz}"], g[f"y{hz}"])[0] if len(g) > 10 else np.nan).dropna()
        ic_n = ic.iloc[::hz]                                      # non-overlapping dates for the t-stat
        s["bin"] = pd.qcut(s[f"p_up{hz}"], 5, labels=False, duplicates="drop")
        cal = [{"pred": round(g[f"p_up{hz}"].mean() * 100, 1), "actual": round((g[f"y{hz}"] > 0).mean() * 100, 1), "n": len(g)}
               for _, g in s.groupby("bin")]
        rep["horizons"][hz] = {"ic": round(float(ic.mean()), 4), "ic_t": round(float(ic_n.mean() / (ic_n.std() / math.sqrt(len(ic_n)))), 2),
                               "q10_breached_pct": round(float((s[f"y{hz}"] < s[f"q10_{hz}"]).mean() * 100), 1),
                               "q90_exceeded_pct": round(float((s[f"y{hz}"] > s[f"q90_{hz}"]).mean() * 100), 1),
                               "base_up_pct": round(float((s[f"y{hz}"] > 0).mean() * 100), 1), "calibration": cal}
        if hz == 20:
            mic = s.groupby("date").apply(lambda g: spearmanr(g["mlp_20"], g["y20"])[0] if len(g) > 10 else np.nan).dropna()
            mn = mic.iloc[::20]
            rep["horizons"][hz]["mlp_ic"] = round(float(mic.mean()), 4)
            rep["horizons"][hz]["mlp_ic_t"] = round(float(mn.mean() / (mn.std() / math.sqrt(len(mn)))), 2)

    # the decision test: thresholds from the test years before 2023, judged on 2023 on (one look)
    s = pr.dropna(subset=["y20", "y5"]).copy()
    early, late = s[s.date < "2023-01-01"], s[s.date >= "2023-01-01"]
    thr = {"reduce_p": float(early.p_up20.quantile(0.15)), "add_p": float(early.p_up20.quantile(0.85)),
           "add_q10": float(early.q10_20.quantile(0.30))}
    s["call"] = [advice_from(a, b, c, e, thr) for a, b, c, e in zip(s.p_up20, s.q50_20, s.q10_20, s.p_up5)]

    def bucket(g):
        days = g.groupby("date")["y20"].mean()
        return {"days": int(len(g)), "mean20": round(float(g.y20.mean()), 2), "up20": round(float((g.y20 > 0).mean() * 100), 1),
                "mean5": round(float(g.y5.mean()), 2), "mdd20": round(float(g.mdd20.mean()), 2)}
    out = {}
    for period, part in (("2019-2022", s[s.date < "2023-01-01"]), ("2023-2026 (held out for thresholds)", s[s.date >= "2023-01-01"])):
        out[period] = {k: bucket(part[part.call == k]) for k in ("reduce", "hold", "add")}
        r, h_ = part[part.call == "reduce"].y20, part[part.call == "hold"].y20
        out[period]["reduce_minus_hold_t"] = round(float((r.mean() - h_.mean()) / math.sqrt(r.var() / len(r) + h_.var() / len(h_))), 2)
        a_ = part[part.call == "add"].y20
        out[period]["add_minus_hold_t"] = round(float((a_.mean() - h_.mean()) / math.sqrt(a_.var() / len(a_) + h_.var() / len(h_))), 2)
    deep = s[s.dd_252 <= -30]                                    # INTC's kind of day: 30%+ below the year's high
    out["deep_drawdown_days"] = {k: bucket(deep[deep.call == k]) for k in ("reduce", "hold", "add") if (deep.call == k).any()}
    rep["decision"] = {"thresholds": {k: round(v, 3) for k, v in thr.items()}, **out}

    rep["calibration"] = calib = calibrate(pr)
    rep["direction_reliable"] = reliable = _reliable(rep["decision"])

    # final models on every labelled day
    import joblib
    final = {}
    for hz in HORIZONS:
        tr = df[df[f"y{hz}"].notna()]
        final[f"p_up{hz}"] = _lgb("binary").fit(tr[FEATS], (tr[f"y{hz}"] > 0).astype(int))
        for q in QUANTILES:
            final[f"q{int(q * 100)}_{hz}"] = _lgb("quantile", q).fit(tr[FEATS], tr[f"y{hz}"])
    joblib.dump({"models": final, "features": FEATS, "thresholds": thr, "calibration": calib, "direction_reliable": reliable,
                 "trained_at": datetime.now(timezone.utc).isoformat(),
                 "trained_through": str(df.date.max().date())}, OUT / "models.joblib")
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    return rep


def calibrate(pr: pd.DataFrame) -> dict:
    """The raw models are over-confident (P(up) 84% came true 62% of the time; the 10th percentile was
    breached ~20%, not 10%). From the walk-forward predictions: P(up) mapped through an isotonic fit to
    what happened, and each quantile's distance from the median scaled so it is breached as often as
    its level says (10% / 90%)."""
    from sklearn.isotonic import IsotonicRegression
    out = {}
    for hz in HORIZONS:
        s = pr.dropna(subset=[f"y{hz}"])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(s[f"p_up{hz}"], (s[f"y{hz}"] > 0).astype(float))
        grid = np.linspace(0, 1, 101)
        lo_gap = (s[f"q50_{hz}"] - s[f"q10_{hz}"]).clip(lower=0.1)
        hi_gap = (s[f"q90_{hz}"] - s[f"q50_{hz}"]).clip(lower=0.1)
        k10 = float(np.quantile((s[f"q50_{hz}"] - s[f"y{hz}"]) / lo_gap, 0.90))   # P(y < q50 - k10 * gap) = 10%
        k90 = float(np.quantile((s[f"y{hz}"] - s[f"q50_{hz}"]) / hi_gap, 0.90))
        out[str(hz)] = {"p_grid": [round(float(v), 4) for v in iso.predict(grid)], "k10": round(k10, 3), "k90": round(k90, 3)}
    return out


def _reliable(decision: dict) -> bool:
    """A direction call is shown only when, in the years its thresholds did not see (2023-2026),
    "reduce" days did significantly worse than "hold" days and "add" days significantly better, each
    on at least 200 days. 2026-11-02: neither held (reduce did better than hold), so the action says hold."""
    late = decision.get("2023-2026 (held out for thresholds)") or {}
    return (late.get("reduce_minus_hold_t", 0) <= -2 and late.get("add_minus_hold_t", 0) >= 2
            and (late.get("reduce") or {}).get("days", 0) >= 200 and (late.get("add") or {}).get("days", 0) >= 200)


def _apply_calibration(raw: dict, cal: dict) -> dict:
    p = cal["p_grid"][int(round(min(max(raw["p_up_raw"], 0.0), 1.0) * 100))] * 100
    lo = raw["q50"] - cal["k10"] * max(raw["q50"] - raw["q10_raw"], 0.1)
    hi = raw["q50"] + cal["k90"] * max(raw["q90_raw"] - raw["q50"], 0.1)
    return {"p_up": round(p, 1), "q10": round(lo, 2), "q50": raw["q50"], "q90": round(hi, 2)}


# ------------------------------------------------------------------ today

def _fresh(sym: str) -> pd.DataFrame:
    import yfinance as yf
    d = yf.Ticker(sym).history(period="2y", interval="1d", auto_adjust=False)[["Open", "High", "Low", "Close", "Volume"]]
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    return d[~d.index.duplicated()].dropna()


def _latest_news(sym: str) -> pd.DataFrame | None:
    """The news features for the last days from the live store (the parquet is a snapshot)."""
    try:
        from dotenv import load_dotenv
        from pymongo import MongoClient
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        uri = (os.getenv("HOST_LOCAL_MONGO_URI") or os.getenv("LOCAL_MONGO_URI") or "mongodb://root:root@127.0.0.1:37018/")
        col = MongoClient(uri.replace("host.docker.internal", "127.0.0.1"), serverSelectionTimeoutMS=4000)["quant_data"]["daily_symbol_features"]
        rows = list(col.find({"symbol": sym, "trade_date": {"$type": "string", "$regex": "^20"}}, {"_id": 0, "trade_date": 1, **{c: 1 for c in NEWS_COLS}},
                             sort=[("trade_date", -1)], limit=30))
        if not rows:
            return None
        f = pd.DataFrame(rows)
        f.index = pd.to_datetime(f.pop("trade_date"))
        return f[~f.index.duplicated(keep="first")].sort_index()
    except Exception:  # noqa: BLE001 - no store: the news features stay missing, which the models handle
        return None


NEG = r"plunge|plummet|tumble|slump|sink|fall|fell|drop|slide|crash|cut|weak|miss|downgrade|warn|delay|probe|lawsuit|sell-?off"
CAUSES = OUT / "drop_causes.json"
CAUSES_SCHEMA_VERSION = 2
PEERS_UNIVERSE_PARQUET = Path(os.getenv("PEERS_UNIVERSE_PARQUET", "/Volumes/Data4T/earnings_policy/rl/peers_universe.parquet"))
DRIVER_TYPES = ("company_specific", "peer_spillover", "sector_macro", "unknown")

_MONGO_DB = None
_PEER_GRAPH_CACHE: dict[Path, dict[str, list[str]]] = {}
_PEER_SERIES_CACHE: dict[str, pd.Series] = {}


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
            # An empty think block first, or qwen writes minutes of reasoning before the answer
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
    for i in sorted(sorted(big, key=lambda i: ret.iloc[i])[:3]):            # the three largest, in date order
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
    """Fresh 60-session macro baseline (10Y/2Y Treasury yields, DXY, HYG/IEF credit) for quant_ai's weather banner."""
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


def _news_study() -> dict:
    """The event study's lines the action quotes (news_events.py study)."""
    try:
        rep = json.loads((OUT / "news_study.json").read_text())
    except (OSError, ValueError):
        return {}
    keep = ("guidance cut", "bad earnings news", "upgrade", "fell 5%+ without bad news", "bad news + fell 5%+ that day")
    return {k: {h: rep[k].get(h) for h in ("days", "5d_vs_all", "20d_vs_all", "60d_vs_all")} for k in keep if k in rep}


def _calendar_study() -> dict:
    """The scheduled-event effects the action quotes (calendar_events.py study)."""
    try:
        rep = json.loads((OUT / "calendar_study.json").read_text())
    except (OSError, ValueError):
        return {}
    s, a, k = rep.get("spy_session_return", {}), rep.get("spy_next5_when_ahead", {}), rep.get("stock_excess_by_days_to_report", {})
    return {"fomc_ahead_5d": a.get("FOMC within 5 sessions"), "no_fomc_5d": a.get("no FOMC within 5"),
            "opex_week": (s.get("options-expiration week") or {}).get("vs_other_days"),
            "pre_holiday": (s.get("eve of a holiday") or {}).get("vs_other_days"),
            "day_before_report": k.get("1 days before the report")}


def held_symbols() -> list:
    """The stocks held now (quant_ai /portfolio/symbols). When quant_ai does not answer, the symbols of
    the last run's latest.json, so a quant_ai restart does not cost a run."""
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


def _predict_one(s: str, peers: dict, spy, semi, macro, models, thr, bundle) -> dict:
    """The advice for one stock: its forecasts, the call, recent drops with their causes, the barriers."""
    d = peers.get(s) if s in peers else _fresh(s)
    past, future = report_days(s)
    f = features(d, spy, semi, past, future, _latest_news(s), macro)
    x = f.iloc[[-1]]
    res = {"as_of": str(d.index[-1].date()), "close": round(float(d.Close.iloc[-1]), 2), "horizons": {}}
    raw = {}
    for hz in HORIZONS:
        r = {"p_up_raw": float(models[f"p_up{hz}"].predict_proba(x)[0, 1]),
             "q10_raw": float(models[f"q10_{hz}"].predict(x)[0]), "q50": round(float(models[f"q50_{hz}"].predict(x)[0]), 2),
             "q90_raw": float(models[f"q90_{hz}"].predict(x)[0])}
        raw[hz] = r
        res["horizons"][hz] = _apply_calibration(r, bundle["calibration"][str(hz)])
    h20 = raw[20]
    model_call = advice_from(h20["p_up_raw"], h20["q50"], h20["q10_raw"], raw[5]["p_up_raw"], thr)
    res["model_call"] = model_call
    res["call"] = model_call if bundle.get("direction_reliable") else "hold"
    res["direction_reliable"] = bool(bundle.get("direction_reliable"))
    res["events"] = recent_events(s, d, spy=spy, semi=semi, peers=peers, past_reports=past)
    try:                                             # Q.16.7: the barriers, aimed at getting out of a losing holding
        import barrier_model
        res["barrier"] = barrier_model.live(s, d, f)
    except Exception as e:  # noqa: BLE001 - the rest of the advice stands without it
        res["barrier_error"] = f"{type(e).__name__}: {e}"
    return res


def predict(syms: list) -> dict:
    import joblib
    bundle = joblib.load(OUT / "models.joblib")
    models, thr = bundle["models"], bundle["thresholds"]
    rep = json.loads((OUT / "report.json").read_text())
    spy = _fresh("SPY").Close
    peers = {s: _fresh(s) for s in SEMIS}
    semi = semi_returns(peers)
    _, macro = news_frame()
    try:
        vix = _fresh("^VIX").Close
        hist = vix.rolling(252, min_periods=60).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)
        macro = pd.DataFrame({"macro_vix": vix, "macro_vix_pctile_252d": hist})
    except Exception:  # noqa: BLE001
        pass
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "trained_through": bundle["trained_through"],
           "direction_reliable": bool(bundle.get("direction_reliable")),
           "model_quality": {str(h): {k: rep["horizons"][str(h)].get(k) for k in ("ic", "ic_t", "q10_breached_pct", "base_up_pct")}
                             for h in HORIZONS},
           "decision_test": rep.get("decision"), "symbols": {},
           "macro": _macro_snapshot(),
           "news_study": _news_study(), "calendar_study": _calendar_study(), "errors": {}}
    for s in syms:
        try:
            out["symbols"][s] = _predict_one(s, peers, spy, semi, macro, models, thr, bundle)
        except Exception as e:  # noqa: BLE001 - one stock (a listing too young for the features) leaves the others
            out["errors"][s] = f"{type(e).__name__}: {e}"[:300]
            print(f"{s}: no advice ({out['errors'][s]})", file=sys.stderr)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latest.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out["symbols"], indent=1, default=str))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "predict"
    if cmd == "build":
        build()
    elif cmd == "train":
        train()
    elif cmd == "calibrate":                     # recalibrate the saved models from the saved walk-forward
        import joblib
        b = joblib.load(OUT / "models.joblib")
        rep = json.loads((OUT / "report.json").read_text())
        b["calibration"] = rep["calibration"] = calibrate(pd.read_parquet(OUT / "walkforward.parquet"))
        b["direction_reliable"] = rep["direction_reliable"] = _reliable(rep["decision"])
        joblib.dump(b, OUT / "models.joblib")
        (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
        print({h: {k: v for k, v in c.items() if k != "p_grid"} for h, c in rep["calibration"].items()}, "direction_reliable:", rep["direction_reliable"])
    else:
        syms = sys.argv[2:] or held_symbols()
        if not syms:
            sys.exit("No holdings to advise on (quant_ai lists none and there is no earlier run)")
        predict(syms)
