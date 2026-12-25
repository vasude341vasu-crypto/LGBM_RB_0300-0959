"""
Range breakout setups, causal features and labels (C4: 35 lean + TOD-RVOL features, no `symbol`).

The SAME function (find_setups) is used by train.py and live_bot.py, so the model sees
exactly the same features in live trading as it saw in training (no look-ahead):

  * Range   = high/low of bars opening RANGE_START..RANGE_END (server time)
  * Trigger = first bar after the range that CLOSES above range high (BUY) or below range low (SELL)
              before ENTRY_DEADLINE. One setup per symbol per day.
  * Features use only the trigger bar and earlier bars, plus PREVIOUS days' daily stats.
  * Label   = simulated trade: enter at next bar open (ask for buys), SL at the opposite side of
              the range, exit at CLOSE_TIME (or TP_R if set). Uses the future -> training only.
"""
import numpy as np
import pandas as pd

import config as C

TF_MINUTES = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60}

FEATURES = [
    "asset_class", "direction",
    "range_width_atr", "range_width_pct", "risk_atr", "brk_dist", "brk_body", "brk_bar_size",
    "brk_minutes", "mins_to_close", "dow", "rsi_dir",
    "ret12_dir", "ret48_dir", "ema50_dist", "ema200_dist", "ema50_slope", "vol24",
    "prev_ret", "prev_range_atr", "mid_vs_prev_close", "dist_prev_extreme",
    "range_open_pos", "range_close_pos", "spread_risk",
    "rvol_bar_tod", "rvol_range_14", "rng_width_vs_14", "rng_pct_rank_20",
    "inside_prev_day", "vwap_dist_dir", "brk_wick_reject",
    "own_vol_regime", "htf_trend_20d", "htf_above_ma20",
]
CATEGORICAL = ["asset_class"]
NUMERIC_FEATURES = [f for f in FEATURES if f not in CATEGORICAL]


def _hm(s):
    h, m = map(int, s.split(":"))
    return h * 60 + m


def asset_class(symbol):
    return C.ASSET_CLASS.get(symbol, "fx")


def add_indicators(df):
    """Bar indicators; value at bar t uses bars <= t (and prior days for TOD-RVOL) only."""
    df = df.copy()
    c, h, l = df["close"], df["high"], df["low"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr_m"] = tr.rolling(14).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    df["mom12"] = c - c.shift(12)
    df["mom48"] = c - c.shift(48)
    df["ema50_prev12"] = df["ema50"].shift(12)
    df["vol24"] = np.log(c).diff().rolling(24).std() * 100

    df["date"] = df.index.normalize()
    df["mins"] = df.index.hour * 60 + df.index.minute

    # Time-of-day RVOL denominator: mean tick_volume at exact same minute over prior 14 trading days
    piv_tv = df.pivot(index="date", columns="mins", values="tick_volume")
    piv_tv_ma = piv_tv.shift(1).rolling(14, min_periods=5).mean()
    mi = pd.MultiIndex.from_arrays([df["date"].values, df["mins"].values])
    df["tv_tod_ma14"] = piv_tv_ma.stack(future_stack=True).reindex(mi).values

    # Intraday VWAP (reset each server day, using tick_volume as volume weight)
    tp_bar = (h + l + c) / 3.0
    cum_pv = (tp_bar * df["tick_volume"]).groupby(df["date"]).cumsum()
    cum_tv = df["tick_volume"].groupby(df["date"]).cumsum().replace(0, np.nan)
    df["vwap"] = cum_pv / cum_tv
    return df


def daily_stats(df):
    """Per-server-date stats. Everything used as a feature is shifted to PREVIOUS days."""
    g = df.groupby("date")
    d = pd.DataFrame({
        "d_open": g["open"].first(), "d_high": g["high"].max(),
        "d_low": g["low"].min(), "d_close": g["close"].last(), "n": g["close"].size(),
    })
    d["d_range"] = d["d_high"] - d["d_low"]
    d.iloc[0, d.columns.get_loc("d_range")] = np.nan      # first day is usually partial
    d["atr_d"] = d["d_range"].rolling(14, min_periods=10).mean().shift(1)
    d["atr_d60"] = d["d_range"].rolling(60, min_periods=20).mean().shift(1)
    d["own_vol_regime"] = d["atr_d"] / d["atr_d60"].replace(0, np.nan)
    d["prev_open"] = d["d_open"].shift(1)
    d["prev_close"] = d["d_close"].shift(1)
    d["prev_high"] = d["d_high"].shift(1)
    d["prev_low"] = d["d_low"].shift(1)
    d["prev_range"] = d["d_range"].shift(1)
    d["d_sma20"] = d["d_close"].rolling(20, min_periods=14).mean().shift(1)
    d["htf_ret20"] = d["d_close"].shift(1) - d["d_close"].shift(21)
    return d


def range_history(df, daily_index, rs, re_, expected):
    """Per-day 03:00-09:59 range width & total tick_volume, plus causal rolling stats."""
    in_rng = df[(df["mins"] >= rs) & (df["mins"] <= re_)]
    rg = in_rng.groupby("date")
    r = pd.DataFrame({
        "r_high": rg["high"].max(),
        "r_low": rg["low"].min(),
        "r_tv": rg["tick_volume"].sum(),
        "r_cnt": rg["close"].size(),
    }).reindex(daily_index)
    r["r_width"] = r["r_high"] - r["r_low"]
    bad = (r["r_cnt"].fillna(0) < C.MIN_RANGE_COVERAGE * expected) | (r["r_width"].fillna(0) <= 0)
    r.loc[bad, ["r_width", "r_tv"]] = np.nan

    r["r_width_ma14"] = r["r_width"].shift(1).rolling(14, min_periods=7).mean()
    r["r_tv_ma14"] = r["r_tv"].shift(1).rolling(14, min_periods=7).mean()

    # Exact valid-only percentile rank over last 20 days (matches MQL5 bit-for-bit)
    w = r["r_width"].values
    ranks = np.full(len(w), np.nan, dtype=float)
    for k in range(len(w)):
        if not np.isfinite(w[k]):
            continue
        win = w[max(0, k - 19):k + 1]
        valid = win[np.isfinite(win)]
        if len(valid) >= 10:
            ranks[k] = float(np.mean(valid <= w[k]))
    r["r_width_rank20"] = ranks
    return r


def _simulate(after, direction, rh, rl, point, ct, tp_r=None):
    """Simulate the trade on bars after the trigger. Returns (entry, sl, exit, reason) or None.
    tp_r: take-profit in R multiples of the actual entry-to-stop distance (None = time exit only)."""
    o = after["open"].values
    hi = after["high"].values
    lo = after["low"].values
    cl = after["close"].values
    sp = after["spread"].values * point
    mins = after["mins"].values

    if direction == 1:
        entry = o[0] + sp[0]                 # buy at ask
        sl = rl
    else:
        entry = o[0]                         # sell at bid
        sl = rh
    risk = (entry - sl) * direction
    if risk <= 0:
        return None
    tp = entry + direction * tp_r * risk if tp_r else None

    for i in range(len(o)):
        if mins[i] >= ct:                    # time exit at the open of the CLOSE_TIME bar
            px = o[i] if direction == 1 else o[i] + sp[i]
            return entry, sl, px, "time"
        if direction == 1:
            if lo[i] <= sl:                  # conservative: SL before TP in the same bar
                return entry, sl, min(o[i], sl), "sl"
            if tp is not None and hi[i] >= tp:
                return entry, sl, max(o[i], tp), "tp"
        else:
            if hi[i] + sp[i] >= sl:
                return entry, sl, max(o[i] + sp[i], sl), "sl"
            if tp is not None and lo[i] + sp[i] <= tp:
                return entry, sl, min(o[i] + sp[i], tp), "tp"
    # no CLOSE_TIME bar today (market closed earlier) -> last close of the day
    px = cl[-1] if direction == 1 else cl[-1] + sp[-1]
    return entry, sl, px, "eod"


def find_setups(m5, symbol, point, label=True, tf="M5", tp_r="config", extra_tps=(), extra_labels=None):
    """
    m5: DataFrame indexed by bar OPEN time (server time) with open/high/low/close/tick_volume/spread.
    Returns one row per day with a breakout: features (+ label columns if label=True).
    tp_r: take-profit used for the R / y label ("config" = config.TP_R, None = no TP).
    extra_tps: more TP levels to simulate in the same pass -> columns R_tp<x> (used by the TP sweep).
    extra_labels: optional fn(after_bars, row, point) -> dict of extra label columns (research only).
    """
    if tp_r == "config":
        tp_r = C.TP_R
    if m5 is None or len(m5) < 300:
        return pd.DataFrame()
    tfm = TF_MINUTES[tf]
    rs, re_, dl, ct = _hm(C.RANGE_START), _hm(C.RANGE_END), _hm(C.ENTRY_DEADLINE), _hm(C.CLOSE_TIME)
    expected = (re_ - rs) // tfm + 1

    df = add_indicators(m5)
    daily = daily_stats(df)
    rng_hist = range_history(df, daily.index, rs, re_, expected)

    rows = []
    for date, g in df.groupby("date", sort=True):
        dd = daily.loc[date]
        rr = rng_hist.loc[date]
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
        risk_proxy = abs(b["close"] - stop)          # decision-time proxy (trigger close)
        if risk_proxy <= 0:
            continue
        r_open_pos = (rng["open"].iloc[0] - rl) / width
        r_close_pos = (rng["close"].iloc[-1] - rl) / width
        if direction == -1:
            r_open_pos, r_close_pos = 1 - r_open_pos, 1 - r_close_pos
        mid = (rh + rl) / 2.0
        dist_prev_ext = ((b["close"] - dd["prev_high"]) if direction == 1
                         else (dd["prev_low"] - b["close"])) / atr_d

        # C4 lean + TOD-RVOL features
        rvol_bar_tod = (b["tick_volume"] / b["tv_tod_ma14"]
                        if (np.isfinite(b["tv_tod_ma14"]) and b["tv_tod_ma14"] > 0) else np.nan)
        rvol_range_14 = (rr["r_tv"] / rr["r_tv_ma14"]
                         if (np.isfinite(rr["r_tv_ma14"]) and rr["r_tv_ma14"] > 0) else np.nan)
        rng_width_vs_14 = (width / rr["r_width_ma14"]
                           if (np.isfinite(rr["r_width_ma14"]) and rr["r_width_ma14"] > 0) else np.nan)
        inside_prev_day = float(rl >= dd["prev_low"] and rh <= dd["prev_high"])
        vwap_dist_dir = (b["close"] - b["vwap"]) / atr_m * direction if np.isfinite(b["vwap"]) else np.nan
        bar_hl = b["high"] - b["low"]
        if bar_hl > 0:
            brk_wick_reject = ((b["high"] - b["close"]) / bar_hl if direction == 1
                               else (b["close"] - b["low"]) / bar_hl)
        else:
            brk_wick_reject = 0.0
        htf_trend_20d = dd["htf_ret20"] / atr_d * direction if np.isfinite(dd["htf_ret20"]) else np.nan
        htf_above_ma20 = (dd["prev_close"] - dd["d_sma20"]) / atr_d * direction if np.isfinite(dd["d_sma20"]) else np.nan

        row = {
            "date": date, "time": t, "symbol": symbol, "asset_class": asset_class(symbol),
            "direction": direction, "range_high": rh, "range_low": rl,
            "range_width_atr": width / atr_d,
            "range_width_pct": width / mid * 100.0,
            "risk_atr": risk_proxy / atr_d,
            "brk_dist": (b["close"] - level) * direction / width,
            "brk_body": (b["close"] - b["open"]) * direction / width,
            "brk_bar_size": (b["high"] - b["low"]) / atr_m,
            "brk_minutes": int(b["mins"] - (re_ + 1)),
            "mins_to_close": int(ct - b["mins"]),
            "dow": int(t.dayofweek),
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
            "rvol_bar_tod": rvol_bar_tod,
            "rvol_range_14": rvol_range_14,
            "rng_width_vs_14": rng_width_vs_14,
            "rng_pct_rank_20": rr["r_width_rank20"],
            "inside_prev_day": inside_prev_day,
            "vwap_dist_dir": vwap_dist_dir,
            "brk_wick_reject": brk_wick_reject,
            "own_vol_regime": dd["own_vol_regime"],
            "htf_trend_20d": htf_trend_20d,
            "htf_above_ma20": htf_above_ma20,
        }
        # Match MQL5: require every numeric feature to be finite (drops only initial ~21d warm-up)
        if not all(np.isfinite(row[f]) for f in NUMERIC_FEATURES):
            continue

        if label:
            after = g[g.index > t]
            if after.empty:
                continue
            sim = _simulate(after, direction, rh, rl, point, ct, tp_r)
            if sim is None:
                continue
            entry, sl, exit_px, reason = sim
            r_mult = (exit_px - entry) * direction / abs(entry - sl)
            row.update({"entry": entry, "sl": sl, "exit": exit_px, "exit_reason": reason,
                        "R": r_mult, "y": int(r_mult > C.LABEL_MIN_R)})
            for x in extra_tps:
                sim2 = _simulate(after, direction, rh, rl, point, ct, x)
                if sim2 is not None:
                    e2, s2, x2, why2 = sim2
                    row[tp_col(x)] = (x2 - e2) * direction / abs(e2 - s2)
                    row[tp_col(x) + "_why"] = why2
            if extra_labels is not None:
                row.update(extra_labels(after, row, point))
        rows.append(row)

    return pd.DataFrame(rows)


def tp_col(x):
    """Column name for a TP level in the sweep (None -> R_tpnone)."""
    return "R_tpnone" if not x else f"R_tp{x:g}"


def to_model_frame(setups, symbol_categories=None):
    """Select FEATURES in fixed order with fixed category levels (identical in train and live)."""
    X = setups[FEATURES].copy()
    if "symbol" in X.columns and symbol_categories is not None:
        X["symbol"] = pd.Categorical(X["symbol"], categories=symbol_categories)
    if "asset_class" in X.columns:
        X["asset_class"] = pd.Categorical(X["asset_class"],
                                          categories=["fx", "metal", "crypto", "index", "energy"])
    for col in FEATURES:
        if col not in CATEGORICAL:
            X[col] = X[col].astype(float)
    return X
