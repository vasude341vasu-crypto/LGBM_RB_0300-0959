"""
Check that the compiled EA computes the same features as training.

1. Attach LGBM_RB_ONNX to a chart with  InpParityDump = true  (InpTrade can be false).
   It writes MQL5\\Files\\LGBM_RB\\parity_features.csv on start.
2. Run:  python compare_parity.py
"""
import os
import sys

import numpy as np
import pandas as pd

import config as C
from strategy import FEATURES

EA_FILE = os.path.normpath(os.path.join(C.BASE_DIR, "..", "..", "Files", "LGBM_RB", "parity_features.csv"))
path = sys.argv[1] if len(sys.argv) > 1 else EA_FILE
if not os.path.exists(path):
    sys.exit(f"Not found: {path}\nRun the EA once with InpParityDump=true first.")

ea = pd.read_csv(path)
ea["time"] = pd.to_datetime(ea["time"], format="%Y.%m.%d %H:%M")
ea = ea.drop(columns=["symbol"], errors="ignore").rename(columns={"sym": "symbol"})
ref = pd.read_csv(os.path.join(C.DATA_DIR, "setups.csv"), parse_dates=["time"])
num = [f for f in FEATURES if f not in ("symbol", "asset_class")]

# ignore each symbol's first ~62 trading days (~90 calendar days) for 60-day vol-regime warm-up
ea = ea[ea["time"] >= ea.groupby("symbol")["time"].transform("min") + pd.Timedelta(days=90)]
m = ea.merge(ref[["symbol", "time"] + num], on=["symbol", "time"], suffixes=("_ea", "_py"))
if m.empty:
    sys.exit("No overlapping setups (setups.csv is older than the EA's bar window). Retrain, then re-run.")

print(f"EA setups (after warm-up): {len(ea)}   matched with training: {len(m)}")
rng = ea.groupby("symbol")["time"].agg(["min", "max"])
ref_in = ref[ref.symbol.isin(rng.index)]
ref_in = ref_in[(ref_in.time >= ref_in.symbol.map(rng["min"])) & (ref_in.time <= ref_in.symbol.map(rng["max"]))]
print(f"Training setups in the same period: {len(ref_in)}  (should equal matched count)")
worst = {f: float(np.nanmax(np.abs(m[f + "_ea"] - m[f + "_py"]))) for f in num}
bad = {f: v for f, v in worst.items() if v > 1e-6}
for f, v in sorted(worst.items(), key=lambda kv: -kv[1])[:8]:
    print(f"  {f:18s} max|diff| {v:.2e}")
print("PARITY OK" if not bad and len(m) == len(ref_in) else f"PARITY PROBLEM: {bad}")
