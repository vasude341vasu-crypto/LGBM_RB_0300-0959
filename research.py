"""
Research: does anything give this range-breakout a robust edge?

  python research.py            (uses data/*.pkl from train.py; ~10 min the first time, then cached)

Honest protocol - three time blocks, same split as train.py:
  TRAIN (first 60% of dates) : fit things (models, which symbols/classes to keep, filter cut-offs)
  VAL   (next 20%)           : choose between configurations
  TEST  (last 20%)           : reported once for the chosen configuration(s); never used to choose
Writes logs/research_report.txt and logs/research_grid.csv
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import config as C
from strategy import FEATURES, CATEGORICAL, _hm, find_setups, to_model_frame, tp_col

TPS = [None, 1.0, 1.5, 2.0]
DL, CT = _hm(C.ENTRY_DEADLINE), _hm(C.CLOSE_TIME)
CACHE = os.path.join(C.DATA_DIR, "research_setups.pkl")
OUT = []


def say(msg=""):
    print(msg)
    OUT.append(str(msg))


# ------------------------------------------------------------------ retest-entry simulation
def _sim(o, hi, lo, cl, sp, mins, start, d, entry, sl, tp_r):
    risk = (entry - sl) * d
    if risk <= 0:
        return np.nan
    tp = entry + d * tp_r * risk if tp_r else None
    for i in range(start, len(o)):
        if mins[i] >= CT:
            px = o[i] if d == 1 else o[i] + sp[i]
            return (px - entry) * d / risk
        first = i == start                      # fill bar: only adverse moves AFTER the fill price count
        if d == 1:
            if lo[i] <= sl:                       # gap through the stop -> filled at the open
                px = sl if first else min(o[i], sl)
                return (px - entry) / risk
            if tp is not None and hi[i] >= tp and not first:
                return (max(o[i], tp) - entry) / risk
        else:
            if hi[i] + sp[i] >= sl:
                px = sl if first else max(o[i] + sp[i], sl)
                return (entry - px) / risk
            if tp is not None and lo[i] + sp[i] <= tp and not first:
                return (entry - min(o[i] + sp[i], tp)) / risk
    px = cl[-1] if d == 1 else cl[-1] + sp[-1]
    return (px - entry) * d / risk


def retest_labels(after, row, point):
    """Limit order back at the broken range edge, valid until ENTRY_DEADLINE. SL = opposite side."""
    d = row["direction"]
    rh, rl = row["range_high"], row["range_low"]
    lvl, sl = (rh, rl) if d == 1 else (rl, rh)
    o, hi, lo, cl = (after[k].values for k in ("open", "high", "low", "close"))
    sp = after["spread"].values * point
    mins = after["mins"].values
    fill, entry = None, None
    for i in range(len(o)):
        if mins[i] >= DL:
            break
        if d == 1 and lo[i] + sp[i] <= lvl:          # buy limit fills when ask <= level
            fill, entry = i, min(o[i] + sp[i], lvl)
            break
        if d == -1 and hi[i] >= lvl:                  # sell limit fills when bid >= level
            fill, entry = i, max(o[i], lvl)
            break
    res = {}
    for tp in TPS:
        key = "RT_" + tp_col(tp)
        res[key] = np.nan if fill is None else _sim(o, hi, lo, cl, sp, mins, fill, d, entry, sl, tp)
    return res


def build():
    if os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    info = json.load(open(os.path.join(C.DATA_DIR, "points.json")))
    parts = []
    for base, (broker, point) in info.items():
        p = os.path.join(C.DATA_DIR, f"{base}_{C.TIMEFRAME}.pkl")
        if not os.path.exists(p):
            continue
        s = find_setups(pd.read_pickle(p), base, point, label=True, tf=C.TIMEFRAME,
                        extra_tps=TPS, extra_labels=retest_labels)
        print(f"  {base:7s} {len(s)} setups, retest filled {s['RT_R_tpnone'].notna().mean():.0%}", flush=True)
        parts.append(s)
    data = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
    data.to_pickle(CACHE)
    return data


# ------------------------------------------------------------------ helpers
def stats(R):
    R = pd.Series(R).dropna()
    if len(R) == 0:
        return dict(n=0, avgR=np.nan, pf=np.nan, win=np.nan, ci=np.nan)
    g, l = R[R > 0].sum(), -R[R < 0].sum()
    return dict(n=len(R), avgR=R.mean(), pf=g / l if l > 0 else np.inf, win=(R > 0).mean(),
                ci=1.96 * R.std(ddof=1) / np.sqrt(len(R)) if len(R) > 1 else np.nan)


def fmt(st):
    if st["n"] == 0:
        return "   0 trades"
    return f"{st['n']:5d} tr  {st['avgR']:+.3f}R ±{st['ci']:.3f}  PF {st['pf']:.2f}  win {st['win']:.0%}"


def split(data):
    dates = np.sort(data["date"].unique())
    d1 = dates[int(len(dates) * C.TRAIN_FRAC)]
    d2 = dates[int(len(dates) * (C.TRAIN_FRAC + C.VAL_FRAC))]
    per = np.where(data.date < d1, "train", np.where(data.date < d2, "val", "test"))
    return pd.Series(per, index=data.index), d1, d2


# ------------------------------------------------------------------ experiments
def rule_grid(data, per):
    """Rule-based configs (no model). Universe + filter cut-offs fitted on TRAIN only."""
    tr = per == "train"
    med_w = data.loc[tr, "range_width_atr"].median()
    filters = {
        "all": np.ones(len(data), bool),
        "narrow_range": (data.range_width_atr <= med_w).values,
        "wide_range": (data.range_width_atr > med_w).values,
        "early_10-13": (data.brk_minutes < 180).values,
        "late_13-20": (data.brk_minutes >= 180).values,
        "narrow+early": ((data.range_width_atr <= med_w) & (data.brk_minutes < 180)).values,
    }
    rows = []
    for entry in ("breakout", "retest"):
        for tp in TPS:
            col = ("RT_" if entry == "retest" else "") + tp_col(tp)
            for fname, fmask in filters.items():
                for uni in ("all_symbols", "classes>0_on_train", "symbols>0_on_train"):
                    m = fmask & data[col].notna().values
                    if uni == "classes>0_on_train":
                        g = data[m & tr.values].groupby("asset_class")[col].mean()
                        m &= data.asset_class.isin(g[g > 0].index).values
                    elif uni == "symbols>0_on_train":
                        g = data[m & tr.values].groupby("symbol")[col].agg(["mean", "size"])
                        keep = g[(g["mean"] > 0) & (g["size"] >= 30)].index
                        m &= data.symbol.isin(keep).values
                    r = {"entry": entry, "TP": "none" if tp is None else tp, "filter": fname, "universe": uni}
                    for pname in ("train", "val", "test"):
                        st = stats(data.loc[m & (per == pname).values, col])
                        r.update({f"{pname}_n": st["n"], f"{pname}_avgR": st["avgR"],
                                  f"{pname}_pf": st["pf"], f"{pname}_ci": st["ci"]})
                    rows.append(r)
    return pd.DataFrame(rows), med_w


def model_no_symbol(data, per, col, label):
    """LightGBM without the symbol feature; threshold chosen on VAL; TEST reported."""
    feats = [f for f in FEATURES if f != "symbol"]
    d = data[data[col].notna()].copy()
    p = per[d.index]
    d["y"] = (d[col] > C.LABEL_MIN_R).astype(int)
    X = to_model_frame(d, list(C.SYMBOLS_TO_TRAIN))[feats]
    tr, va, te = (p == "train").values, (p == "val").values, (p == "test").values
    dtr = lgb.Dataset(X[tr], d.y[tr], categorical_feature=["asset_class"])
    dva = lgb.Dataset(X[va], d.y[va], categorical_feature=["asset_class"], reference=dtr)
    mdl = lgb.train(C.LGBM_PARAMS, dtr, C.NUM_BOOST_ROUND, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(C.EARLY_STOPPING, verbose=False)])
    it = max(mdl.best_iteration, 50)
    pva, pte = mdl.predict(X[va], num_iteration=it), mdl.predict(X[te], num_iteration=it)
    Rva, Rte = d.loc[va, col].values, d.loc[te, col].values
    best, th = -np.inf, 0.5
    for t in np.arange(0.40, 0.751, 0.01):
        k = pva >= t
        if k.sum() >= C.MIN_VAL_TRADES and Rva[k].mean() * np.sqrt(k.sum()) > best:
            best, th = Rva[k].mean() * np.sqrt(k.sum()), round(t, 2)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(d.y[te], pte)
    return dict(label=label, threshold=th, auc_test=auc, val=stats(Rva[pva >= th]),
                test_all=stats(Rte), test=stats(Rte[pte >= th]))


def main():
    say("=== Range-breakout research ===")
    data = build()
    per, d1, d2 = split(data)
    say(f"{len(data)} setups, {data.symbol.nunique()} symbols. TRAIN < {pd.Timestamp(d1).date()} <= VAL < "
        f"{pd.Timestamp(d2).date()} <= TEST")
    say(f"Retest limit filled on {data['RT_R_tpnone'].notna().mean():.0%} of breakout days")

    # ---------- 1. model without symbol
    say("\n--- 1. LightGBM WITHOUT the symbol feature (threshold chosen on VAL) ---")
    for entry in ("breakout", "retest"):
        for tp in TPS:
            col = ("RT_" if entry == "retest" else "") + tp_col(tp)
            r = model_no_symbol(data, per, col, f"{entry}, TP {tp or 'none'}")
            say(f"{r['label']:22s} AUC test {r['auc_test']:.3f} | th {r['threshold']:.2f} | "
                f"VAL model {fmt(r['val'])}\n{'':22s} TEST all {fmt(r['test_all'])}\n"
                f"{'':22s} TEST model {fmt(r['test'])}")

    # ---------- 2+3. rule-based grid
    grid, med_w = rule_grid(data, per)
    grid.to_csv(os.path.join(C.LOG_DIR, "research_grid.csv"), index=False)
    say(f"\n--- 2+3. Rule-based configs (no model): {len(grid)} combinations of entry x TP x filter x universe ---")
    say(f"(narrow range = range width <= {med_w:.2f} x daily ATR, the TRAIN median)")
    say("Selection rule: positive on TRAIN, >=150 VAL trades, ranked by VAL avg R. TEST shown for the top 5 only.")
    cand = grid[(grid.train_avgR > 0) & (grid.val_n >= 150)].sort_values("val_avgR", ascending=False)
    cols = ["entry", "TP", "filter", "universe", "train_n", "train_avgR", "val_n", "val_avgR",
            "test_n", "test_avgR", "test_ci", "test_pf"]
    say(cand[cols].head(5).round(3).to_string(index=False) if len(cand) else "No configuration qualifies.")
    say(f"\nConfigs positive on TRAIN and VAL: {((grid.train_avgR > 0) & (grid.val_avgR > 0)).sum()} of {len(grid)}; "
        f"of those also positive on TEST: {((grid.train_avgR > 0) & (grid.val_avgR > 0) & (grid.test_avgR > 0)).sum()}")
    base = grid[(grid.entry == "breakout") & (grid.TP == "none") & (grid["filter"] == "all") &
                (grid.universe == "all_symbols")].iloc[0]
    say(f"Reference (all breakouts, no TP): train {base.train_avgR:+.3f}R, val {base.val_avgR:+.3f}R, "
        f"test {base.test_avgR:+.3f}R")

    # per asset class, per period, for the plain setup
    say("\n--- Avg R by asset class and period (breakout entry, no TP) ---")
    t = data.assign(per=per).pivot_table(index="asset_class", columns="per", values="R_tpnone",
                                         aggfunc=["mean", "size"])
    say(t.round(3).to_string())
    open(os.path.join(C.LOG_DIR, "research_report.txt"), "w").write("\n".join(OUT))
    say("\nSaved logs/research_report.txt and logs/research_grid.csv")


if __name__ == "__main__" and "--robust" not in sys.argv:
    main()


# ------------------------------------------------------------------ walk-forward robustness check
def walk_forward(data, col, folds=4, start_frac=0.5):
    """Expanding window: retrain on all dates before each block (inner last 20% = val for early stop +
    threshold), then trade the next unseen block. Returns concatenated out-of-sample trades."""
    feats = [f for f in FEATURES if f != "symbol"]
    d = data[data[col].notna()].copy()
    d["y"] = (d[col] > C.LABEL_MIN_R).astype(int)
    X = to_model_frame(d, list(C.SYMBOLS_TO_TRAIN))[feats]
    dates = np.sort(d["date"].unique())
    edges = [dates[int(len(dates) * (start_frac + i * (1 - start_frac) / folds))] for i in range(folds)] + [None]
    oos = []
    for k in range(folds):
        lo, hi = edges[k], edges[k + 1]
        past = d.date < lo
        pdates = np.sort(d.loc[past, "date"].unique())
        vcut = pdates[int(len(pdates) * 0.8)]
        tr, va = past & (d.date < vcut), past & (d.date >= vcut)
        te = (d.date >= lo) & ((d.date < hi) if hi is not None else True)
        dtr = lgb.Dataset(X[tr], d.y[tr], categorical_feature=["asset_class"])
        dva = lgb.Dataset(X[va], d.y[va], categorical_feature=["asset_class"], reference=dtr)
        m = lgb.train(C.LGBM_PARAMS, dtr, C.NUM_BOOST_ROUND, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(C.EARLY_STOPPING, verbose=False)])
        it = max(m.best_iteration, 50)
        pva = m.predict(X[va], num_iteration=it)
        Rva = d.loc[va, col].values
        best, th = -np.inf, 0.5
        for t in np.arange(0.40, 0.751, 0.01):
            kk = pva >= t
            if kk.sum() >= C.MIN_VAL_TRADES and Rva[kk].mean() * np.sqrt(kk.sum()) > best:
                best, th = Rva[kk].mean() * np.sqrt(kk.sum()), t
        pte = m.predict(X[te], num_iteration=it)
        blk = d.loc[te, ["date", "symbol", "asset_class", col]].assign(p=pte, th=th, fold=k)
        oos.append(blk)
    return pd.concat(oos)


def robustness(data):
    say("\n--- 4. Walk-forward (4 retrains, each trades only the next unseen block; no-symbol model) ---")
    for entry, tp in (("breakout", None), ("retest", None), ("retest", 1.5), ("retest", 2.0)):
        col = ("RT_" if entry == "retest" else "") + tp_col(tp)
        o = walk_forward(data, col)
        f = o[o.p >= o.th]
        say(f"{entry:8s} TP {str(tp or 'none'):4s}  all {fmt(stats(o[col]))}")
        say(f"{'':17s} model {fmt(stats(f[col]))}")
        per_fold = "  ".join(f"blk{k + 1} {g[col].mean():+.2f}R/{len(g)}" for k, g in f.groupby('fold'))
        per_cls = "  ".join(f"{c} {g[col].mean():+.2f}/{len(g)}" for c, g in f.groupby('asset_class'))
        say(f"{'':17s} by block: {per_fold}")
        say(f"{'':17s} by class: {per_cls}")


if __name__ == "__main__" and "--robust" in sys.argv:
    OUT.clear()
    _data = build()
    robustness(_data)
    open(os.path.join(C.LOG_DIR, "research_report.txt"), "a").write("\n" + "\n".join(OUT))
