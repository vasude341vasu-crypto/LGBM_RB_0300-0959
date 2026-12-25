"""
Standalone ablation experiment testing each of the 4 research recommendations
SEPARATELY (and then combining only what helps), without modifying any
production code or saved models.

Recommendations tested:
  Baseline : Current 27 features, all 37 symbols (with `symbol` categorical)
  Rec 4    : Drop `symbol` categorical / strongly regularize `symbol`
  Rec 1    : Replace trailing `tv_ratio` with causal Time-of-Day RVOL features
  Rec 2    : Add causal Volatility Compression (NR/Stretch/Range-rank),
             Intraday VWAP & breakout micro-structure, HTF trend/vol regime,
             and Cross-Market (US500 / USD basket) features (tested per-group & combined)
  Rec 3    : Focus universe on trending asset classes (Non-FX, Indices+Metals+Energy,
             Indices+Metals, Indices-only, FX-only, and Train-All -> Trade-Non-FX)

Evaluation protocol (strictly causal, zero look-ahead):
  1) 60/20/20 chronological Train / Val / Test with 1-day embargo (same as train.py)
  2) 4-fold Expanding Walk-Forward (same as research.py: train on past, inner 20% val
     for early-stopping + threshold, evaluate on next unseen block)

Writes full results to logs/experiment_recs_report.txt
"""
import json
import os
import time
import warnings
from collections import OrderedDict

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as C
from strategy import (
    FEATURES as BASE_FEATURES,
    TF_MINUTES,
    _hm,
    _simulate,
    add_indicators,
    asset_class,
    daily_stats,
)

warnings.filterwarnings("ignore")

ASSET_LEVELS = ["fx", "metal", "crypto", "index", "energy"]
CACHE_FILE = os.path.join(C.DATA_DIR, "experiment_recs_setups.pkl")
REPORT_FILE = os.path.join(C.LOG_DIR, "experiment_recs_report.txt")

R1_FEATURES = ["rvol_bar_tod", "rvol_range_14", "rvol_3bar_tod"]
R2A_COMP_FEATURES = [
    "rng_width_vs_14", "rng_pct_rank_20", "nr7_day", "nr4_range",
    "prev_nr_ratio", "stretch_ratio", "inside_prev_day",
]
R2B_VWAP_FEATURES = [
    "vwap_dist_dir", "vwap_slope_dir", "brk_wick_reject", "pre_brk_touches",
]
R2C_HTF_FEATURES = [
    "own_vol_regime", "htf_trend_20d", "htf_above_ma20",
]
R2D_XMARKET_FEATURES = [
    "us500_ret48", "us500_vol_regime", "usd_mom_dir",
]

USD_EXPOSURE = {
    "EURUSD": -1, "GBPUSD": -1, "AUDUSD": -1, "NZDUSD": -1,
    "XAUUSD": -1, "XAGUSD": -1, "BTCUSD": -1, "ETHUSD": -1,
    "USDJPY": +1, "USDCHF": +1, "USDCAD": +1,
}

LOG_LINES = []


def say(msg=""):
    print(msg, flush=True)
    LOG_LINES.append(str(msg))


# ------------------------------------------------------------------ data loading
def load_cached_frames():
    info = json.load(open(os.path.join(C.DATA_DIR, "points.json")))
    frames = {}
    for base, (broker, point) in info.items():
        p = os.path.join(C.DATA_DIR, f"{base}_{C.TIMEFRAME}.pkl")
        if os.path.exists(p):
            frames[base] = (pd.read_pickle(p), point)
    return frames


def build_cross_market_series(frames):
    """Build strictly causal cross-market M5 series indexed by bar OPEN time."""
    # 1) US500 48-bar normalized return + daily vol regime
    us500_df = frames["US500"][0].copy()
    c, h, l = us500_df["close"], us500_df["high"], us500_df["low"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr_m = tr.rolling(14).mean()
    us500_ret48 = ((c - c.shift(48)) / atr_m).rename("us500_ret48")

    u_day = us500_df.copy()
    u_day["date"] = u_day.index.normalize()
    ug = u_day.groupby("date")
    u_rng = (ug["high"].max() - ug["low"].min())
    u_rng.iloc[0] = np.nan
    u_atr14 = u_rng.rolling(14, min_periods=10).mean().shift(1)
    u_atr60 = u_rng.rolling(60, min_periods=20).mean().shift(1)
    us500_vol_reg = (u_atr14 / u_atr60).rename("us500_vol_regime")

    # 2) Synthetic USD basket 12-bar normalized momentum (equal-weight across 6 USD majors)
    basket_syms = [("EURUSD", -1), ("GBPUSD", -1), ("AUDUSD", -1),
                   ("USDJPY", +1), ("USDCHF", +1), ("USDCAD", +1)]
    parts = []
    for sym, sign in basket_syms:
        if sym not in frames:
            continue
        df = frames[sym][0]
        sc = df["close"]
        sh, sl = df["high"], df["low"]
        spc = sc.shift(1)
        str_ = pd.concat([sh - sl, (sh - spc).abs(), (sl - spc).abs()], axis=1).max(axis=1)
        satr = str_.rolling(14).mean()
        parts.append((((sc - sc.shift(12)) / satr) * sign).rename(sym))
    usd_mom = pd.concat(parts, axis=1).sort_index().ffill(limit=6).mean(axis=1).rename("usd_mom")

    return {
        "us500_ret48": us500_ret48.dropna().sort_index(),
        "us500_vol_regime": us500_vol_reg.dropna().sort_index(),
        "usd_mom": usd_mom.dropna().sort_index(),
    }


def extract_symbol_setups(m5, symbol, point, xmarket, extra_tps=(1.5, 2.0)):
    """Compute baseline + all candidate features (strictly causal) for one symbol."""
    if m5 is None or len(m5) < 300:
        return pd.DataFrame()

    tfm = TF_MINUTES[C.TIMEFRAME]
    rs, re_, dl, ct = _hm(C.RANGE_START), _hm(C.RANGE_END), _hm(C.ENTRY_DEADLINE), _hm(C.CLOSE_TIME)
    expected = (re_ - rs) // tfm + 1

    df = add_indicators(m5)
    df["date"] = df.index.normalize()
    df["mins"] = df.index.hour * 60 + df.index.minute
    df["tv3"] = df["tick_volume"].rolling(3).sum()

    # Strictly causal Time-of-Day RVOL: per exact minute-of-day, rolling 14-day mean shifted by 1 day
    # Vectorized via (date x mins) pivot so it runs in milliseconds.
    piv_tv = df.pivot(index="date", columns="mins", values="tick_volume")
    piv_tv_ma = piv_tv.shift(1).rolling(14, min_periods=5).mean()
    piv_tv3 = df.pivot(index="date", columns="mins", values="tv3")
    piv_tv3_ma = piv_tv3.shift(1).rolling(14, min_periods=5).mean()
    mi = pd.MultiIndex.from_arrays([df["date"].values, df["mins"].values])
    df["tv_tod_ma14"] = piv_tv_ma.stack(dropna=False).reindex(mi).values
    df["tv3_tod_ma14"] = piv_tv3_ma.stack(dropna=False).reindex(mi).values

    # Strictly causal intraday VWAP (reset each server day, using tick_volume)
    tp_bar = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp_bar * df["tick_volume"]
    cum_pv = pv.groupby(df["date"]).cumsum()
    cum_tv = df["tick_volume"].groupby(df["date"]).cumsum().replace(0, np.nan)
    df["vwap"] = cum_pv / cum_tv
    df["vwap_prev6"] = df.groupby("date")["vwap"].shift(6)

    # Daily stats (all shifted to strictly prior days)
    daily = daily_stats(df)
    daily["atr_d60"] = daily["d_range"].rolling(60, min_periods=20).mean().shift(1)
    daily["own_vol_regime"] = daily["atr_d"] / daily["atr_d60"]
    daily["min_range_7"] = daily["d_range"].rolling(7, min_periods=7).min().shift(1)
    daily["nr7_day"] = (daily["prev_range"] <= daily["min_range_7"] + 1e-12).astype(float)
    daily.loc[daily["min_range_7"].isna(), "nr7_day"] = np.nan
    daily["prev_nr_ratio"] = daily["prev_range"] / daily["min_range_7"].replace(0, np.nan)

    # Crabel Stretch: 10-day SMA of min(|d_open - d_high|, |d_open - d_low|), shifted by 1
    d_stretch = np.minimum((daily["d_high"] - daily["d_open"]).abs(),
                           (daily["d_open"] - daily["d_low"]).abs())
    d_stretch.iloc[0] = np.nan
    daily["stretch10"] = d_stretch.rolling(10, min_periods=7).mean().shift(1)

    # Higher-timeframe daily trend (strictly prior days)
    daily["d_sma20"] = daily["d_close"].rolling(20, min_periods=14).mean().shift(1)
    daily["htf_ret20"] = daily["d_close"].shift(1) - daily["d_close"].shift(21)

    # Pre-compute daily 03:00-09:59 range width & total range tick volume (causal once 09:59 ends)
    in_rng = df[(df["mins"] >= rs) & (df["mins"] <= re_)]
    rg = in_rng.groupby("date")
    rng_df = pd.DataFrame({
        "r_high": rg["high"].max(),
        "r_low": rg["low"].min(),
        "r_tv": rg["tick_volume"].sum(),
        "r_cnt": rg["close"].size(),
    }).reindex(daily.index)
    rng_df["r_width"] = rng_df["r_high"] - rng_df["r_low"]
    bad_rng = rng_df["r_cnt"].fillna(0) < C.MIN_RANGE_COVERAGE * expected
    rng_df.loc[bad_rng, ["r_width", "r_tv"]] = np.nan

    # Shifted 14-day averages of range width and range volume (prior days only!)
    rng_df["r_width_ma14"] = rng_df["r_width"].shift(1).rolling(14, min_periods=7).mean()
    rng_df["r_tv_ma14"] = rng_df["r_tv"].shift(1).rolling(14, min_periods=7).mean()
    # Today's range width rank among last 20 days (inclusive of today, causal after 09:59!)
    rng_df["r_width_rank20"] = rng_df["r_width"].rolling(20, min_periods=10).apply(
        lambda x: float(np.mean(x <= x[-1])), raw=True
    )
    # NR4 on the 03:00-09:59 range itself (today vs last 4 days including today)
    rng_df["r_min4"] = rng_df["r_width"].rolling(4, min_periods=4).min()
    rng_df["nr4_range"] = (rng_df["r_width"] <= rng_df["r_min4"] + 1e-12).astype(float)
    rng_df.loc[rng_df["r_min4"].isna(), "nr4_range"] = np.nan

    # Cross-market lookup arrays (asof <= t)
    u_ret_idx = xmarket["us500_ret48"].index.values
    u_ret_val = xmarket["us500_ret48"].values
    u_vol_ser = xmarket["us500_vol_regime"]
    usd_idx = xmarket["usd_mom"].index.values
    usd_val = xmarket["usd_mom"].values
    usd_sign = USD_EXPOSURE.get(symbol, 0)

    rows = []
    for date, g in df.groupby("date", sort=True):
        dd = daily.loc[date]
        rr = rng_df.loc[date]
        if not np.isfinite(dd["atr_d"]) or dd["atr_d"] <= 0 or not np.isfinite(dd["prev_close"]):
            continue
        rng = g[(g["mins"] >= rs) & (g["mins"] <= re_)]
        if len(rng) < C.MIN_RANGE_COVERAGE * expected:
            continue
        rh, rl = rng["high"].max(), rng["low"].min()
        width = rh - rl
        if width <= 0:
            continue
        post = g[(g["mins"] > re_) & (g["mins"] < dl)]
        brk = post[(post["close"] > rh) | (post["close"] < rl)]
        if brk.empty:
            continue
        t = brk.index[0]
        b = brk.iloc[0]
        direction = 1 if b["close"] > rh else -1
        level = rh if direction == 1 else rl
        stop = rl if direction == 1 else rh
        atr_d, atr_m = dd["atr_d"], b["atr_m"]
        if not np.isfinite(atr_m) or atr_m <= 0:
            continue
        risk_proxy = abs(b["close"] - stop)
        if risk_proxy <= 0:
            continue

        r_open_pos = (rng["open"].iloc[0] - rl) / width
        r_close_pos = (rng["close"].iloc[-1] - rl) / width
        if direction == -1:
            r_open_pos, r_close_pos = 1 - r_open_pos, 1 - r_close_pos
        mid = (rh + rl) / 2.0
        dist_prev_ext = ((b["close"] - dd["prev_high"]) if direction == 1
                         else (dd["prev_low"] - b["close"])) / atr_d

        # Labels (TP=None + extra TPs)
        after = g[g.index > t]
        if after.empty:
            continue
        sim = _simulate(after, direction, rh, rl, point, ct, None)
        if sim is None:
            continue
        entry, sl, exit_px, reason = sim
        r_none = (exit_px - entry) * direction / abs(entry - sl)

        # --- R1: Time-of-day RVOL ---
        rvol_bar_tod = b["tick_volume"] / b["tv_tod_ma14"] if (np.isfinite(b["tv_tod_ma14"]) and b["tv_tod_ma14"] > 0) else np.nan
        rvol_3bar_tod = b["tv3"] / b["tv3_tod_ma14"] if (np.isfinite(b["tv3_tod_ma14"]) and b["tv3_tod_ma14"] > 0) else np.nan
        rvol_range_14 = rr["r_tv"] / rr["r_tv_ma14"] if (np.isfinite(rr["r_tv_ma14"]) and rr["r_tv_ma14"] > 0) else np.nan

        # --- R2a: Multi-day compression & Crabel ---
        rng_width_vs_14 = width / rr["r_width_ma14"] if (np.isfinite(rr["r_width_ma14"]) and rr["r_width_ma14"] > 0) else np.nan
        stretch_ratio = ((b["close"] - rng["open"].iloc[0]) * direction / dd["stretch10"]
                         if (np.isfinite(dd["stretch10"]) and dd["stretch10"] > 0) else np.nan)
        inside_prev_day = float(rl >= dd["prev_low"] and rh <= dd["prev_high"]) if np.isfinite(dd["prev_low"]) else np.nan

        # --- R2b: Intraday VWAP & breakout bar micro-structure ---
        vwap_dist_dir = (b["close"] - b["vwap"]) / atr_m * direction if np.isfinite(b["vwap"]) else np.nan
        vwap_slope_dir = ((b["vwap"] - b["vwap_prev6"]) / atr_m * direction
                          if (np.isfinite(b["vwap"]) and np.isfinite(b["vwap_prev6"])) else np.nan)
        bar_hl = b["high"] - b["low"]
        if bar_hl > 0:
            brk_wick_reject = ((b["high"] - b["close"]) / bar_hl if direction == 1
                               else (b["close"] - b["low"]) / bar_hl)
        else:
            brk_wick_reject = 0.0
        pre = g[(g["mins"] >= rs) & (g.index < t)]
        zone = 0.10 * width
        if direction == 1:
            pre_brk_touches = float((pre["high"] >= rh - zone).sum())
        else:
            pre_brk_touches = float((pre["low"] <= rl + zone).sum())

        # --- R2c: Single-symbol HTF regime ---
        htf_trend_20d = dd["htf_ret20"] / atr_d * direction if np.isfinite(dd["htf_ret20"]) else np.nan
        htf_above_ma20 = (dd["prev_close"] - dd["d_sma20"]) / atr_d * direction if np.isfinite(dd["d_sma20"]) else np.nan

        # --- R2d: Cross-market (strictly <= t) ---
        t64 = np.datetime64(t)
        iu = np.searchsorted(u_ret_idx, t64, side="right") - 1
        us500_ret48_v = float(u_ret_val[iu]) * direction if iu >= 0 else np.nan
        # US500 daily vol regime as of today's date (already shifted by 1 day)
        us500_vol_v = float(u_vol_ser.asof(date)) if len(u_vol_ser) else np.nan
        id_ = np.searchsorted(usd_idx, t64, side="right") - 1
        if id_ >= 0 and usd_sign != 0:
            usd_mom_dir_v = float(usd_val[id_]) * usd_sign * direction
        else:
            usd_mom_dir_v = 0.0

        row = {
            "date": date, "time": t, "symbol": symbol, "asset_class": asset_class(symbol),
            "direction": direction,
            # Baseline 24 numeric features
            "range_width_atr": width / atr_d,
            "range_width_pct": width / mid * 100.0,
            "risk_atr": risk_proxy / atr_d,
            "brk_dist": (b["close"] - level) * direction / width,
            "brk_body": (b["close"] - b["open"]) * direction / width,
            "brk_bar_size": (b["high"] - b["low"]) / atr_m,
            "brk_minutes": int(b["mins"] - (re_ + 1)),
            "mins_to_close": int(ct - b["mins"]),
            "dow": int(t.dayofweek),
            "tv_ratio": b["tick_volume"] / b["tv_ma48"] if b["tv_ma48"] > 0 else np.nan,
            "rsi_dir": (b["rsi"] - 50.0) * direction,
            "ret12_dir": b["mom12"] / atr_m * direction,
            "ret48_dir": b["mom48"] / atr_m * direction,
            "ema50_dist": (b["close"] - b["ema50"]) / atr_m * direction,
            "ema200_dist": (b["close"] - b["ema200"]) / atr_m * direction,
            "ema50_slope": (b["ema50"] - b["ema50_prev12"]) / atr_m * direction,
            "vol24": b["vol24"],
            "prev_ret": (dd["prev_close"] - dd["prev_open"]) / atr_d * direction,
            "prev_range_atr": dd["prev_range"] / atr_d,
            "mid_vs_prev_close": (mid - dd["prev_close"]) / atr_d * direction,
            "dist_prev_extreme": dist_prev_ext,
            "range_open_pos": r_open_pos,
            "range_close_pos": r_close_pos,
            "spread_risk": b["spread"] * point / risk_proxy,
            # R1: Time-of-day RVOL
            "rvol_bar_tod": rvol_bar_tod,
            "rvol_range_14": rvol_range_14,
            "rvol_3bar_tod": rvol_3bar_tod,
            # R2a: Compression & Crabel
            "rng_width_vs_14": rng_width_vs_14,
            "rng_pct_rank_20": rr["r_width_rank20"],
            "nr7_day": dd["nr7_day"],
            "nr4_range": rr["nr4_range"],
            "prev_nr_ratio": dd["prev_nr_ratio"],
            "stretch_ratio": stretch_ratio,
            "inside_prev_day": inside_prev_day,
            # R2b: VWAP & micro
            "vwap_dist_dir": vwap_dist_dir,
            "vwap_slope_dir": vwap_slope_dir,
            "brk_wick_reject": brk_wick_reject,
            "pre_brk_touches": pre_brk_touches,
            # R2c: Single-symbol HTF regime
            "own_vol_regime": dd["own_vol_regime"],
            "htf_trend_20d": htf_trend_20d,
            "htf_above_ma20": htf_above_ma20,
            # R2d: Cross-market
            "us500_ret48": us500_ret48_v,
            "us500_vol_regime": us500_vol_v,
            "usd_mom_dir": usd_mom_dir_v,
            # Labels
            "R_none": r_none,
        }
        for tp in extra_tps:
            sim2 = _simulate(after, direction, rh, rl, point, ct, tp)
            if sim2 is not None:
                e2, s2, x2, _ = sim2
                row[f"R_tp{tp:g}"] = (x2 - e2) * direction / abs(e2 - s2)
            else:
                row[f"R_tp{tp:g}"] = np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def build_all_setups(force=False):
    if not force and os.path.exists(CACHE_FILE):
        return pd.read_pickle(CACHE_FILE)
    t0 = time.time()
    frames = load_cached_frames()
    xmarket = build_cross_market_series(frames)
    parts = []
    for idx_s, (base, (df, point)) in enumerate(frames.items(), 1):
        s = extract_symbol_setups(df, base, point, xmarket)
        if len(s):
            parts.append(s)
        if idx_s % 10 == 0 or idx_s == len(frames):
            print(f"  extracted {idx_s}/{len(frames)} symbols ({time.time()-t0:.1f}s)...", flush=True)
    data = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
    data.to_pickle(CACHE_FILE)
    say(f"Built {len(data):,} enriched setups across {data.symbol.nunique()} symbols in {time.time()-t0:.1f}s")
    return data


# ------------------------------------------------------------------ evaluation helpers
def make_X(df, feats, symbol_cats):
    X = df[feats].copy()
    cats = []
    if "symbol" in feats:
        X["symbol"] = pd.Categorical(X["symbol"], categories=symbol_cats)
        cats.append("symbol")
    if "asset_class" in feats:
        X["asset_class"] = pd.Categorical(X["asset_class"], categories=ASSET_LEVELS)
        cats.append("asset_class")
    for c in feats:
        if c not in ("symbol", "asset_class"):
            X[c] = X[c].astype(float)
    return X, cats


def trade_stats(R):
    R = pd.Series(R).dropna()
    n = len(R)
    if n == 0:
        return dict(n=0, win=np.nan, avgR=np.nan, totR=0.0, pf=np.nan, ci=np.nan)
    g = float(R[R > 0].sum())
    l = float(-R[R < 0].sum())
    return dict(
        n=n,
        win=float((R > 0).mean()),
        avgR=float(R.mean()),
        totR=float(R.sum()),
        pf=(g / l) if l > 0 else np.inf,
        ci=(1.96 * float(R.std(ddof=1)) / np.sqrt(n)) if n > 1 else np.nan,
    )


def pick_threshold(p, R, min_trades=None):
    if min_trades is None:
        min_trades = C.MIN_VAL_TRADES
    best_th, best_score = 0.50, -np.inf
    for th in np.arange(0.40, 0.751, 0.01):
        m = p >= th
        if m.sum() < min_trades:
            continue
        score = R[m].mean() * np.sqrt(m.sum())
        if score > best_score:
            best_th, best_score = th, score
    return round(float(best_th), 2)


def eval_holdout_60_20_20(data, feats, r_col="R_none", lgbm_override=None,
                          train_mask=None, eval_mask=None, min_val_trades=None):
    """Exact train.py 60/20/20 split with 1-day embargo."""
    d = data[data[r_col].notna()].copy()
    d["y"] = (d[r_col] > C.LABEL_MIN_R).astype(int)
    dates = np.sort(d["date"].unique())
    d1 = dates[int(len(dates) * C.TRAIN_FRAC)]
    d2 = dates[int(len(dates) * (C.TRAIN_FRAC + C.VAL_FRAC))]

    tr_m = (d.date < d1 - np.timedelta64(1, "D")).values
    va_m = ((d.date >= d1) & (d.date < d2 - np.timedelta64(1, "D"))).values
    te_m = (d.date >= d2).values

    if train_mask is not None:
        tm = train_mask.reindex(d.index).values
        tr_m = tr_m & tm
    if eval_mask is not None:
        em = eval_mask.reindex(d.index).values
        va_m = va_m & em
        te_m = te_m & em

    cats_all = list(C.SYMBOLS_TO_TRAIN)
    Xtr, cat_cols = make_X(d[tr_m], feats, cats_all)
    Xva, _ = make_X(d[va_m], feats, cats_all)
    Xte, _ = make_X(d[te_m], feats, cats_all)

    params = dict(C.LGBM_PARAMS)
    if lgbm_override:
        params.update(lgbm_override)

    dtr = lgb.Dataset(Xtr, d.loc[tr_m, "y"], categorical_feature=cat_cols, free_raw_data=False)
    dva = lgb.Dataset(Xva, d.loc[va_m, "y"], categorical_feature=cat_cols, reference=dtr)
    model = lgb.train(
        params, dtr, C.NUM_BOOST_ROUND, valid_sets=[dva],
        callbacks=[lgb.early_stopping(C.EARLY_STOPPING, verbose=False)],
    )
    it = max(model.best_iteration, 50)
    pva = model.predict(Xva, num_iteration=it)
    pte = model.predict(Xte, num_iteration=it)

    mt = min_val_trades if min_val_trades is not None else min(C.MIN_VAL_TRADES, max(15, int(va_m.sum() * 0.05)))
    th = pick_threshold(pva, d.loc[va_m, r_col].values, min_trades=mt)
    auc_va = roc_auc_score(d.loc[va_m, "y"], pva) if d.loc[va_m, "y"].nunique() > 1 else np.nan
    auc_te = roc_auc_score(d.loc[te_m, "y"], pte) if d.loc[te_m, "y"].nunique() > 1 else np.nan

    R_te = d.loc[te_m, r_col].values
    st_all = trade_stats(R_te)
    st_mod = trade_stats(R_te[pte >= th])
    st_val = trade_stats(d.loc[va_m, r_col].values[pva >= th])
    imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
    return dict(
        auc_val=auc_va, auc_test=auc_te, th=th, best_iter=it,
        val=st_val, test_all=st_all, test_mod=st_mod, top_imp=imp.head(6),
    )


def eval_walk_forward(data, feats, r_col="R_none", folds=4, start_frac=0.5,
                      lgbm_override=None, train_mask=None, eval_mask=None, min_val_trades=None):
    """Expanding 4-fold walk-forward (strictly OOS, inner 20% val for early stop + threshold)."""
    d = data[data[r_col].notna()].copy()
    d["y"] = (d[r_col] > C.LABEL_MIN_R).astype(int)
    dates = np.sort(d["date"].unique())
    edges = [dates[int(len(dates) * (start_frac + i * (1.0 - start_frac) / folds))] for i in range(folds)] + [None]
    cats_all = list(C.SYMBOLS_TO_TRAIN)
    params = dict(C.LGBM_PARAMS)
    if lgbm_override:
        params.update(lgbm_override)

    tm_all = train_mask.reindex(d.index).values if train_mask is not None else np.ones(len(d), bool)
    em_all = eval_mask.reindex(d.index).values if eval_mask is not None else np.ones(len(d), bool)

    oos_parts = []
    aucs = []
    for k in range(folds):
        lo, hi = edges[k], edges[k + 1]
        past = (d.date < lo).values
        pdates = np.sort(d.loc[past, "date"].unique())
        vcut = pdates[int(len(pdates) * 0.8)]
        tr = past & (d.date < vcut - np.timedelta64(1, "D")).values & tm_all
        va = past & (d.date >= vcut).values & em_all
        te = (d.date >= lo).values & ((d.date < hi).values if hi is not None else True) & em_all

        Xtr, cat_cols = make_X(d[tr], feats, cats_all)
        Xva, _ = make_X(d[va], feats, cats_all)
        Xte, _ = make_X(d[te], feats, cats_all)

        dtr = lgb.Dataset(Xtr, d.loc[tr, "y"], categorical_feature=cat_cols, free_raw_data=False)
        dva = lgb.Dataset(Xva, d.loc[va, "y"], categorical_feature=cat_cols, reference=dtr)
        m = lgb.train(
            params, dtr, C.NUM_BOOST_ROUND, valid_sets=[dva],
            callbacks=[lgb.early_stopping(C.EARLY_STOPPING, verbose=False)],
        )
        it = max(m.best_iteration, 50)
        pva = m.predict(Xva, num_iteration=it)
        pte = m.predict(Xte, num_iteration=it)
        if d.loc[te, "y"].nunique() > 1:
            aucs.append(roc_auc_score(d.loc[te, "y"], pte))

        mt = min_val_trades if min_val_trades is not None else min(C.MIN_VAL_TRADES, max(15, int(va.sum() * 0.05)))
        th = pick_threshold(pva, d.loc[va, r_col].values, min_trades=mt)
        blk = d.loc[te, ["date", "symbol", "asset_class", r_col]].copy()
        blk["p"] = pte
        blk["th"] = th
        blk["fold"] = k
        oos_parts.append(blk)

    oos = pd.concat(oos_parts, ignore_index=True)
    filt = oos[oos["p"] >= oos["th"]]
    blk_str = "  ".join(
        f"b{k+1}:{g[r_col].mean():+.2f}R/{len(g)}" if len(g) else f"b{k+1}:-/0"
        for k, g in [(f, filt[filt.fold == f]) for f in range(folds)]
    )
    pos_blks = sum(1 for f in range(folds) if len(filt[filt.fold == f]) > 0 and filt[filt.fold == f][r_col].mean() > 0)
    return dict(
        auc=float(np.mean(aucs)) if aucs else np.nan,
        all=trade_stats(oos[r_col]),
        mod=trade_stats(filt[r_col]),
        blocks=blk_str,
        pos_blks=pos_blks,
        oos=oos,
        filt=filt,
    )


def fmt_st(st):
    if st["n"] == 0:
        return "    0 tr    n/a                 "
    return f"{st['n']:5d} tr  {st['avgR']:+.3f}R ±{st['ci']:.3f}  tot {st['totR']:+6.1f}R  PF {st['pf']:4.2f}  win {st['win']*100:4.1f}%"


def run_exp(name, data, feats, r_col="R_none", lgbm_override=None, train_mask=None, eval_mask=None):
    ho = eval_holdout_60_20_20(data, feats, r_col=r_col, lgbm_override=lgbm_override,
                               train_mask=train_mask, eval_mask=eval_mask)
    wf = eval_walk_forward(data, feats, r_col=r_col, lgbm_override=lgbm_override,
                           train_mask=train_mask, eval_mask=eval_mask)
    say(f"\n[{name}]  (n_feat={len(feats)}, r={r_col})")
    say(f"  60/20/20 TEST  AUC={ho['auc_test']:.3f} (val {ho['auc_val']:.3f}, th={ho['th']:.2f}) | "
        f"ALL: {fmt_st(ho['test_all'])}")
    say(f"                                                | MOD: {fmt_st(ho['test_mod'])}")
    say(f"  4-FOLD WF OOS  AUC={wf['auc']:.3f}             | ALL: {fmt_st(wf['all'])}")
    say(f"                                                | MOD: {fmt_st(wf['mod'])}")
    say(f"                 WF blocks ({wf['pos_blks']}/4 +): {wf['blocks']}")
    top = ", ".join(f"{k}:{v:.0f}" for k, v in ho["top_imp"].items())
    say(f"                 Top gain: {top}")
    return dict(name=name, ho=ho, wf=wf)


def main():
    say("=== Standalone Ablation Experiment: Testing Each Recommendation Separately ===")
    data = build_all_setups(force=False)
    say(f"Date range: {data.date.min().date()} -> {data.date.max().date()}  |  Total setups: {len(data):,}")

    base_with_sym = list(BASE_FEATURES)
    base_no_sym = [f for f in BASE_FEATURES if f != "symbol"]
    base_no_tv = [f for f in base_no_sym if f != "tv_ratio"]

    results = []

    # ------------------------------------------------------------------
    # PART A: BASELINE + REC 4 (Drop / Regularize `symbol`)
    # ------------------------------------------------------------------
    say("\n" + "=" * 86)
    say("PART A — BASELINE vs REC 4 (Drop or regularize `symbol` categorical feature)")
    say("=" * 86)
    results.append(run_exp("0. Baseline (27f, with symbol, all 37 syms)", data, base_with_sym))
    results.append(run_exp("R4a. Drop `symbol` (26f, all 37 syms)", data, base_no_sym))
    results.append(run_exp(
        "R4b. Regularize `symbol` (cat_smooth=50, cat_l2=50, min_group=200)",
        data, base_with_sym,
        lgbm_override=dict(cat_smooth=50.0, cat_l2=50.0, min_data_per_group=200, max_cat_to_onehot=4),
    ))

    # ------------------------------------------------------------------
    # PART B: REC 1 (Time-of-Day RVOL replacing tv_ratio)
    # ------------------------------------------------------------------
    say("\n" + "=" * 86)
    say("PART B — REC 1 (Time-of-Day RVOL: rvol_bar_tod, rvol_range_14, rvol_3bar_tod)")
    say("=" * 86)
    r1_with_sym = [f for f in base_with_sym if f != "tv_ratio"] + R1_FEATURES
    r1_no_sym = base_no_tv + R1_FEATURES
    results.append(run_exp("R1a. TOD-RVOL only (replaces tv_ratio, WITH symbol)", data, r1_with_sym))
    results.append(run_exp("R1b. TOD-RVOL + Drop symbol", data, r1_no_sym))

    # ------------------------------------------------------------------
    # PART C: REC 2 (Compression / VWAP / HTF Regime / Cross-Market — each tested alone!)
    # ------------------------------------------------------------------
    say("\n" + "=" * 86)
    say("PART C — REC 2 (Volatility compression, VWAP, HTF regime, Cross-market — separately)")
    say("=" * 86)
    # Tested on top of clean base_no_sym so `symbol` memorization doesn't mask feature effects
    results.append(run_exp("R2a. + Compression & Crabel NR/Stretch (no_sym)", data, base_no_sym + R2A_COMP_FEATURES))
    results.append(run_exp("R2b. + Intraday VWAP & Wick/Touches (no_sym)", data, base_no_sym + R2B_VWAP_FEATURES))
    results.append(run_exp("R2c. + Single-symbol HTF Trend/Vol Regime (no_sym)", data, base_no_sym + R2C_HTF_FEATURES))
    results.append(run_exp("R2d. + Cross-Market US500 & USD Basket (no_sym)", data, base_no_sym + R2D_XMARKET_FEATURES))
    r2_all = base_no_sym + R2A_COMP_FEATURES + R2B_VWAP_FEATURES + R2C_HTF_FEATURES + R2D_XMARKET_FEATURES
    results.append(run_exp("R2_all. All Rec 2 feature groups combined (no_sym)", data, r2_all))

    # ------------------------------------------------------------------
    # PART D: REC 3 (Universe focus: trending asset classes vs FX)
    # ------------------------------------------------------------------
    say("\n" + "=" * 86)
    say("PART D — REC 3 (Universe focus: Non-FX, Indices+Metals+Energy, Indices+Metals, Indices, FX)")
    say("=" * 86)
    m_nonfx = data["asset_class"] != "fx"
    m_ime = data["asset_class"].isin(["index", "metal", "energy"])
    m_im = data["asset_class"].isin(["index", "metal"])
    m_idx = data["asset_class"] == "index"
    m_fx = data["asset_class"] == "fx"

    # First print raw baseline per asset class across full sample & WF OOS period
    say("\n  Raw unfiltered baseline by asset class (2nd half of dates = WF OOS window):")
    dates_all = np.sort(data["date"].unique())
    wf_start = dates_all[int(len(dates_all) * 0.5)]
    oos_slice = data[data.date >= wf_start]
    for ac in ASSET_LEVELS:
        st_full = trade_stats(data.loc[data.asset_class == ac, "R_none"])
        st_wf = trade_stats(oos_slice.loc[oos_slice.asset_class == ac, "R_none"])
        say(f"    {ac:7s}  FULL: {fmt_st(st_full)}  |  WF-half: {fmt_st(st_wf)}")

    results.append(run_exp("R3a. Non-FX 10 syms (train+eval Non-FX, no_sym)", data, base_no_sym, train_mask=m_nonfx, eval_mask=m_nonfx))
    results.append(run_exp("R3b. Indices+Metals+Energy 8 syms (train+eval, no_sym)", data, base_no_sym, train_mask=m_ime, eval_mask=m_ime))
    results.append(run_exp("R3c. Indices+Metals 6 syms (train+eval, no_sym)", data, base_no_sym, train_mask=m_im, eval_mask=m_im))
    results.append(run_exp("R3d. Indices only 4 syms (train+eval, no_sym)", data, base_no_sym, train_mask=m_idx, eval_mask=m_idx))
    results.append(run_exp("R3e. FX only 27 syms (train+eval, no_sym)", data, base_no_sym, train_mask=m_fx, eval_mask=m_fx))
    results.append(run_exp("R3f. Train ALL 37 -> Trade Non-FX 10 (no_sym)", data, base_no_sym, train_mask=None, eval_mask=m_nonfx))
    results.append(run_exp("R3g. Train ALL 37 -> Trade Ind+Met+Eng 8 (no_sym)", data, base_no_sym, train_mask=None, eval_mask=m_ime))

    # ------------------------------------------------------------------
    # PART E: CLEAN COMBINATIONS (only combining the best signals + TP check)
    # ------------------------------------------------------------------
    say("\n" + "=" * 86)
    say("PART E — COMBINED CONFIGS (All new features + Non-FX / Ind+Met+Eng, and TP_R=1.5 / 2.0)")
    say("=" * 86)
    all_new_no_sym = base_no_tv + R1_FEATURES + R2A_COMP_FEATURES + R2B_VWAP_FEATURES + R2C_HTF_FEATURES + R2D_XMARKET_FEATURES
    # Also a lean feature set (base_no_tv + R1 + HTF + VWAP + key compression) to check overfitting
    lean_feats = base_no_tv + ["rvol_bar_tod", "rvol_range_14", "rng_width_vs_14", "rng_pct_rank_20",
                               "inside_prev_day", "vwap_dist_dir", "brk_wick_reject",
                               "own_vol_regime", "htf_trend_20d", "htf_above_ma20"]

    results.append(run_exp("C1. All new feats (no_sym) on ALL 37 syms", data, all_new_no_sym))
    results.append(run_exp("C2. Lean new feats (no_sym) on ALL 37 syms", data, lean_feats))
    results.append(run_exp("C3. All new feats (no_sym) train+eval Ind+Met+Eng 8", data, all_new_no_sym, train_mask=m_ime, eval_mask=m_ime))
    results.append(run_exp("C4. Lean new feats (no_sym) train+eval Ind+Met+Eng 8", data, lean_feats, train_mask=m_ime, eval_mask=m_ime))
    results.append(run_exp("C5. Lean new feats (no_sym) train ALL -> trade Ind+Met+Eng 8", data, lean_feats, train_mask=None, eval_mask=m_ime))
    results.append(run_exp("C6. Lean new feats (no_sym) train+eval Non-FX 10", data, lean_feats, train_mask=m_nonfx, eval_mask=m_nonfx))
    results.append(run_exp("C7. Lean new feats (no_sym) train ALL -> trade Non-FX 10", data, lean_feats, train_mask=None, eval_mask=m_nonfx))

    # Check TP=1.5R and TP=2.0R on the strongest lean setups
    results.append(run_exp("C8. Lean new feats (no_sym) Ind+Met+Eng 8, TP=1.5R", data, lean_feats, r_col="R_tp1.5", train_mask=m_ime, eval_mask=m_ime))
    results.append(run_exp("C9. Lean new feats (no_sym) Ind+Met+Eng 8, TP=2.0R", data, lean_feats, r_col="R_tp2", train_mask=m_ime, eval_mask=m_ime))
    results.append(run_exp("C10. Lean new feats (no_sym) ALL 37 -> trade Ind+Met+Eng 8, TP=2.0R", data, lean_feats, r_col="R_tp2", train_mask=None, eval_mask=m_ime))

    # ------------------------------------------------------------------
    # SUMMARY TABLE sorted by 4-fold WF OOS avgR
    # ------------------------------------------------------------------
    say("\n" + "=" * 116)
    say("SUMMARY COMPARISON (4-fold Walk-Forward OOS = primary unbiased benchmark)")
    say("=" * 116)
    say(f"{'Experiment':<56s} | {'WF AUC':>6s} {'WF tr':>5s} {'WF win':>6s} {'WF avgR':>8s} {'WF totR':>8s} {'WF PF':>5s} {'Blk+':>4s} | {'60/20/20 avgR':>13s}")
    say("-" * 116)
    for r in results:
        w = r["wf"]
        wm = w["mod"]
        hm = r["ho"]["test_mod"]
        win_s = f"{wm['win']*100:5.1f}%" if np.isfinite(wm["win"]) else "   n/a"
        avg_s = f"{wm['avgR']:+7.3f}R" if np.isfinite(wm["avgR"]) else "     n/a"
        pf_s = f"{wm['pf']:5.2f}" if np.isfinite(wm["pf"]) else "  n/a"
        ho_s = f"{hm['avgR']:+.3f}R/{hm['n']:3d}" if np.isfinite(hm["avgR"]) else "n/a"
        say(f"{r['name'][:56]:<56s} | {w['auc']:6.3f} {wm['n']:5d} {win_s} {avg_s} {wm['totR']:+7.1f}R {pf_s} {w['pos_blks']}/4 | {ho_s:>13s}")

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    say(f"\nSaved full report -> {REPORT_FILE}")


if __name__ == "__main__":
    main()
