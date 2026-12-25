"""
Train one pooled LightGBM model over all symbols for the range-breakout filter.

  python train.py            -> download/refresh history from MT5, build setups, train, save model
  python train.py --cached   -> reuse data/*.pkl (no MT5 needed)
  python train.py --cached --tp-sweep none,1,1.5,2,3
                             -> compare take-profit levels (does NOT replace the saved model)
"""
import argparse
import json
import os
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd

import config as C
from strategy import FEATURES, CATEGORICAL, find_setups, to_model_frame, tp_col


def trade_stats(df):
    if len(df) == 0:
        return dict(trades=0, win_rate=np.nan, avg_R=np.nan, total_R=0.0, profit_factor=np.nan)
    gains, losses = df.loc[df.R > 0, "R"].sum(), -df.loc[df.R < 0, "R"].sum()
    return dict(trades=int(len(df)), win_rate=round(float((df.R > 0).mean()), 3),
                avg_R=round(float(df.R.mean()), 3), total_R=round(float(df.R.sum()), 1),
                profit_factor=round(float(gains / losses), 2) if losses > 0 else np.inf)


def load_data(cached):
    """Returns {base_symbol: (m5_df, point)} and the broker symbol map."""
    frames, sym_map = {}, {}
    if cached:
        info = json.load(open(os.path.join(C.DATA_DIR, "points.json")))
        for base in C.SYMBOLS_TO_TRAIN:
            if base not in info:
                continue
            broker, point = info[base]
            p = os.path.join(C.DATA_DIR, f"{base}_{C.TIMEFRAME}.pkl")
            if os.path.exists(p):
                frames[base] = (pd.read_pickle(p), point)
                sym_map[base] = broker
        return frames, sym_map

    import mt5_utils as U
    import MetaTrader5 as mt5
    U.connect()
    sym_map = U.resolve_all(C.SYMBOLS_TO_TRAIN)
    points = {}
    for base, broker in sym_map.items():
        print(f"  downloading {base} ({broker}) ...", end=" ", flush=True)
        df = U.fetch_history(broker, C.HISTORY_YEARS, C.TIMEFRAME)
        if df is None or len(df) < 5000:
            print("not enough data, skipped")
            continue
        point = mt5.symbol_info(broker).point
        df.to_pickle(os.path.join(C.DATA_DIR, f"{base}_{C.TIMEFRAME}.pkl"))
        frames[base] = (df, point)
        points[base] = (broker, point)
        print(f"{len(df):,} bars  {df.index[0].date()} -> {df.index[-1].date()}")
    json.dump(points, open(os.path.join(C.DATA_DIR, "points.json"), "w"), indent=1)
    mt5.shutdown()
    return frames, sym_map


def build_dataset(frames, extra_tps=()):
    parts = []
    for base, (df, point) in frames.items():
        s = find_setups(df, base, point, label=True, tf=C.TIMEFRAME, extra_tps=extra_tps)
        if len(s):
            parts.append(s)
            print(f"  {base:7s} setups={len(s):4d}  base win={s.y.mean():.2f}  avgR={s.R.mean():+.3f}")
    if not parts:
        raise SystemExit("No setups built - check data.")
    return pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)


def pick_threshold(p, R):
    best_th, best_score = 0.5, -np.inf
    for th in np.arange(0.40, 0.751, 0.01):
        m = p >= th
        if m.sum() < C.MIN_VAL_TRADES:
            continue
        score = R[m].mean() * np.sqrt(m.sum())          # reward edge AND sample size
        if score > best_score:
            best_th, best_score = th, score
    return round(float(best_th), 2)


def pick_threshold_general(scores, R):
    """Selective quantile threshold search (filters out at least bottom 50% on validation)."""
    scores = np.asarray(scores, dtype=float)
    R = np.asarray(R, dtype=float)
    cands = np.unique(np.quantile(scores, np.linspace(0.50, 0.85, 36)))
    best_th, best_score = float(cands[0]), -np.inf
    for th in cands:
        m = scores >= th
        cnt = int(m.sum())
        if cnt < C.MIN_VAL_TRADES:
            continue
        score = float(R[m].mean()) * np.sqrt(cnt)
        if score > best_score:
            best_th, best_score = float(th), score
    return round(float(best_th), 4)


def fit_and_evaluate(data, symbol_categories, out_dir=C.MODEL_DIR, log=print, weight_mode=None):
    dates = np.sort(data["date"].unique())
    d1 = dates[int(len(dates) * C.TRAIN_FRAC)]
    d2 = dates[int(len(dates) * (C.TRAIN_FRAC + C.VAL_FRAC))]
    # 1-day embargo between blocks (labels never cross a day, so this is enough)
    tr = data[data.date < d1 - np.timedelta64(1, "D")]
    va = data[(data.date >= d1) & (data.date < d2 - np.timedelta64(1, "D"))]
    te = data[data.date >= d2]
    tag = "Return-Weighted Binary log(1+|R|)" if weight_mode == "log1p_abs_r" else "C4 Binary (y = R > 0)"
    sfx = "_wt" if weight_mode == "log1p_abs_r" else ""
    log(f"\n--- Training {tag} ---")
    log(f"Split by date: train {len(tr)} | val {len(va)} | test {len(te)} setups")
    log(f"  train < {pd.Timestamp(d1).date()} <= val < {pd.Timestamp(d2).date()} <= test")

    w_tr = np.log1p(np.abs(tr.R.values)) if weight_mode == "log1p_abs_r" else None
    w_va = np.log1p(np.abs(va.R.values)) if weight_mode == "log1p_abs_r" else None
    w_all = np.log1p(np.abs(data.R.values)) if weight_mode == "log1p_abs_r" else None

    Xtr, Xva, Xte = (to_model_frame(x, symbol_categories) for x in (tr, va, te))
    dtr = lgb.Dataset(Xtr, tr.y, weight=w_tr, categorical_feature=CATEGORICAL, free_raw_data=False)
    dva = lgb.Dataset(Xva, va.y, weight=w_va, categorical_feature=CATEGORICAL, reference=dtr)
    model = lgb.train(C.LGBM_PARAMS, dtr, C.NUM_BOOST_ROUND, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(C.EARLY_STOPPING, verbose=False)])
    best_iter = max(model.best_iteration, 50)
    # LightGBM v4 early_stopping truncates booster to best_iteration; ensure weighted OOS has full best_iter trees
    if weight_mode == "log1p_abs_r" and model.num_trees() < best_iter:
        model = lgb.train(C.LGBM_PARAMS, dtr, best_iter)

    pva = model.predict(Xva, num_iteration=best_iter)
    th = pick_threshold_general(pva, va.R.values) if weight_mode == "log1p_abs_r" else pick_threshold(pva, va.R.values)
    pte = model.predict(Xte, num_iteration=best_iter)

    from sklearn.metrics import roc_auc_score
    auc_va = roc_auc_score(va.y, pva) if va.y.nunique() > 1 else np.nan
    auc_te = roc_auc_score(te.y, pte) if te.y.nunique() > 1 else np.nan

    te = te.assign(p=pte)
    metrics = {
        "best_iteration": int(best_iter), "threshold": th,
        "auc_val": round(float(auc_va), 3), "auc_test": round(float(auc_te), 3),
        "test_all_breakouts": trade_stats(te), "test_model_filtered": trade_stats(te[te.p >= th]),
        "val_all_breakouts": trade_stats(va), "val_model_filtered": trade_stats(va[pva >= th]),
    }
    log(f"\nBest iteration {best_iter}, threshold {th}, AUC val {auc_va:.3f} test {auc_te:.3f}")
    log("TEST (unseen period)")
    log(f"  all breakouts : {metrics['test_all_breakouts']}")
    log(f"  model filtered: {metrics['test_model_filtered']}")

    per_sym = []
    for s, g in te.groupby("symbol"):
        a, f = trade_stats(g), trade_stats(g[g.p >= th])
        per_sym.append({"symbol": s, "all_trades": a["trades"], "all_avgR": a["avg_R"],
                        "filt_trades": f["trades"], "filt_win": f["win_rate"], "filt_avgR": f["avg_R"],
                        "filt_totalR": f["total_R"]})
    per_sym = pd.DataFrame(per_sym).sort_values("filt_totalR", ascending=False)
    log("\nPer-symbol TEST results:\n" + per_sym.to_string(index=False))
    per_sym.to_csv(os.path.join(out_dir, f"test_per_symbol{sfx}.csv"), index=False)
    te.to_csv(os.path.join(out_dir, f"test_predictions{sfx}.csv"), index=False)

    # final model: refit on ALL data, iterations scaled to the larger sample
    n_final = int(best_iter * len(data) / max(len(tr), 1))
    Xall = to_model_frame(data, symbol_categories)
    final = lgb.train(C.LGBM_PARAMS, lgb.Dataset(Xall, data.y, weight=w_all, categorical_feature=CATEGORICAL),
                      n_final)
    imp = pd.DataFrame({"feature": FEATURES,
                        "gain": final.feature_importance("gain")}).sort_values("gain", ascending=False)
    imp.to_csv(os.path.join(out_dir, f"feature_importance{sfx}.csv"), index=False)
    log("\nTop features:\n" + imp.head(12).to_string(index=False))
    metrics["final_iterations"] = n_final
    metrics["val_start"] = str(pd.Timestamp(d1).date())
    metrics["oos_start"] = str(pd.Timestamp(d2).date())
    metrics["train_end"] = str(pd.Timestamp(dates[-1]).date())
    return final, model, metrics


def run_tp_sweep(frames, tps):
    """Train one model per TP level on identical setups/splits; report validation and test results."""
    print(f"\nTP sweep over {['none' if t is None else t for t in tps]} (R measured to the range-side stop)")
    data = build_dataset(frames, extra_tps=tps)
    rows = []
    for tp in tps:
        d = data.copy()
        d["R"] = d[tp_col(tp)]
        d["y"] = (d["R"] > C.LABEL_MIN_R).astype(int)
        name = "none" if tp is None else f"{tp:g}"
        out = os.path.join(C.MODEL_DIR, "tp_sweep", f"tp_{name}")
        os.makedirs(out, exist_ok=True)
        _, _, m = fit_and_evaluate(d, list(C.SYMBOLS_TO_TRAIN), out_dir=out, log=lambda *a: None)
        reasons = d[tp_col(tp) + "_why"].value_counts(normalize=True)
        rows.append({
            "TP_R": name, "tp_hit%": round(100 * reasons.get("tp", 0), 1),
            "sl_hit%": round(100 * reasons.get("sl", 0), 1),
            "threshold": m["threshold"], "auc_test": m["auc_test"],
            "val_all_avgR": m["val_all_breakouts"]["avg_R"],
            "val_model_trades": m["val_model_filtered"]["trades"],
            "val_model_avgR": m["val_model_filtered"]["avg_R"],
            "test_all_trades": m["test_all_breakouts"]["trades"],
            "test_all_avgR": m["test_all_breakouts"]["avg_R"], "test_all_PF": m["test_all_breakouts"]["profit_factor"],
            "test_model_trades": m["test_model_filtered"]["trades"],
            "test_model_win": m["test_model_filtered"]["win_rate"],
            "test_model_avgR": m["test_model_filtered"]["avg_R"],
            "test_model_totalR": m["test_model_filtered"]["total_R"],
            "test_model_PF": m["test_model_filtered"]["profit_factor"],
        })
        print(f"  TP {name:>4}: AUC test {m['auc_test']:.3f} | test all {m['test_all_breakouts']['avg_R']:+.3f}R | "
              f"model {m['test_model_filtered']['trades']} trades {m['test_model_filtered']['avg_R']:+.3f}R")
    res = pd.DataFrame(rows)
    path = os.path.join(C.LOG_DIR, "tp_sweep.csv")
    res.to_csv(path, index=False)
    print("\n" + res.to_string(index=False))
    best = res.loc[res["val_model_avgR"].fillna(-9).idxmax(), "TP_R"]
    print(f"\nBest on VALIDATION (choose by this, not by test): TP_R = {best}")
    print(f"Saved {path}. To use it: set TP_R in config.py, run train.py --cached, then 4_convert_to_onnx.bat.")
    return res


def parse_end_date(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "latest", "all"):
        return None
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%Y.%m.%d"):
        try:
            return pd.Timestamp(datetime.strptime(s, fmt).date())
        except ValueError:
            pass
    return pd.Timestamp(s).normalize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true", help="use data/*.pkl, skip MT5 download")
    ap.add_argument("--end-date", default=None,
                    help="inclusive training end date (YYYY-MM-DD or DD.MM.YYYY, or 'latest' for all bars)")
    ap.add_argument("--no-onnx", action="store_true", help="skip automatic ONNX export after training")
    ap.add_argument("--tp-sweep", default="", help="comma list of TP_R values to compare, e.g. none,1,1.5,2,3")
    args = ap.parse_args()
    if args.tp_sweep:
        tps = [None if t.strip().lower() in ("none", "0", "") else float(t) for t in args.tp_sweep.split(",")]
        frames, _ = load_data(args.cached)
        run_tp_sweep(frames, tps)
        return

    lines = []
    def log(msg=""):
        print(msg)
        lines.append(str(msg))

    end_dt = parse_end_date(args.end_date if args.end_date is not None else getattr(C, "TRAIN_END_DATE", None))

    log(f"=== LGBM range breakout training {datetime.now():%Y-%m-%d %H:%M} ===")
    log(f"Range {C.RANGE_START}-{C.RANGE_END}, entries until {C.ENTRY_DEADLINE}, "
        f"close {C.CLOSE_TIME} (server time), TF {C.TIMEFRAME}, TP_R={C.TP_R}")
    frames, sym_map = load_data(args.cached)
    log(f"Symbols with data: {len(frames)}")
    data = build_dataset(frames)
    if end_dt is not None:
        before = len(data)
        data = data[data["date"] <= end_dt].reset_index(drop=True)
        log(f"Applied end-date cutoff <= {end_dt.date()}: kept {len(data)}/{before} setups")
    data.to_csv(os.path.join(C.DATA_DIR, "setups.csv"), index=False)
    log(f"Total setups: {len(data)}  (baseline win rate {data.y.mean():.3f}, avg R {data.R.mean():+.3f})")

    cats = list(C.SYMBOLS_TO_TRAIN)
    model, oos_model, metrics = fit_and_evaluate(data, cats, log=log)
    model.save_model(C.MODEL_FILE)
    oos_model.save_model(C.OOS_MODEL_FILE, num_iteration=metrics["best_iteration"])

    model_wt, oos_model_wt, metrics_wt = fit_and_evaluate(data, cats, log=log, weight_mode="log1p_abs_r")
    model_wt.save_model(C.MODEL_FILE_WT)
    oos_model_wt.save_model(C.OOS_MODEL_FILE_WT, num_iteration=metrics_wt["best_iteration"])

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "features": FEATURES, "symbol_categories": cats, "symbol_map": sym_map,
        "threshold": metrics["threshold"],
        "threshold_wt": metrics_wt["threshold"],
        "val_start": metrics["val_start"],
        "oos_start": metrics["oos_start"],
        "train_end": metrics["train_end"],
        "metrics": metrics,
        "metrics_wt": metrics_wt,
        "strategy": {k: getattr(C, k) for k in
                     ("TIMEFRAME", "RANGE_START", "RANGE_END", "ENTRY_DEADLINE", "CLOSE_TIME", "TP_R",
                      "LABEL_MIN_R", "MIN_RANGE_COVERAGE")},
    }
    json.dump(meta, open(C.META_FILE, "w"), indent=2, default=str)
    open(os.path.join(C.LOG_DIR, "training_report.txt"), "w").write("\n".join(lines))
    log(f"\nSaved live model    -> {C.MODEL_FILE}")
    log(f"Saved OOS  model    -> {C.OOS_MODEL_FILE}  (unseen test period >= {metrics['oos_start']})")
    log(f"Saved live WT model -> {C.MODEL_FILE_WT}")
    log(f"Saved OOS  WT model -> {C.OOS_MODEL_FILE_WT}  (unseen test period >= {metrics_wt['oos_start']})")
    if not args.no_onnx:
        log("\n--- Exporting ONNX models for MT5 EA ---")
        import to_onnx
        to_onnx.main()


if __name__ == "__main__":
    main()
