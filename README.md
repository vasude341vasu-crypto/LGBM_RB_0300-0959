# LGBM Range Breakout (MT5 · ThinkMarkets demo)

## Strategy (all times = MT5 server time, the clock in Market Watch)
- **Range:** high/low of the M5 bars from 03:00 to 09:59.
- **Trigger:** the first M5 bar after 10:00 that **closes** above the range high (BUY) or below the range low (SELL), before 20:00. One setup per symbol per day.
- **Filter:** a pooled LightGBM model across the 8 trending Non-FX symbols (`XAUUSD`, `XAGUSD`, `WTI`, `BRENT`, `GER40`, `US30`, `US500`, `NAS100`) using 35 causal features (C4: no `symbol` ID, time-of-day RVOL, range compression/percentile rank, intraday VWAP distance, breakout wick rejection, and higher-timeframe trend/volatility regime). A trade is taken only if the probability is at or above the threshold chosen on validation data.
- **Stop loss:** BUY → range low, SELL → range high.
- **Exit:** every bot trade is closed at **23:00**. An optional take-profit can be set with `TP_R` in `config.py`.
- **Size:** `RISK_PERCENT` of equity is risked at the stop (0.5% by default).

No look-ahead: training and live trading call the same `find_setups()` function. The model only sees the trigger bar and earlier bars, plus previous days' daily stats. The label (did the trade end above 0R after spread) uses future bars and is used for training only.

## Setup (one time)
1. In MT5, go to **Tools → Options → Charts → Max bars in chart = Unlimited**, then restart MT5. This allows up to 3 years of M5 history.
2. In **Tools → Options → Expert Advisors**, tick "Allow algorithmic trading". Then switch on the **Algo Trading** button in the toolbar.
3. Keep MT5 open and logged into demo account 149782. The scripts attach to the running terminal, so no password is stored in any file.
4. Double-click **1_install.bat** to install the Python packages (MetaTrader5, lightgbm, pandas, numpy, scikit-learn).

## Train
Double-click **2_train.bat**. It downloads history, builds setups, trains, and saves:
- `models/lgbm_range_breakout.txt` and `models/model_meta.json`, containing the model and its threshold
- `logs/training_report.txt`, with the test-period results: all breakouts compared with model-filtered trades
- `models/test_per_symbol.csv` and `models/feature_importance.csv`

To retrain later without downloading again, run `python train.py --cached`.

### Choosing the take-profit
Run `python train.py --cached --tp-sweep none,1,1.5,2,2.5,3` (or **5_tp_sweep.bat**). It trains one model per TP level on the same setups and splits, then writes `logs/tp_sweep.csv`. Your saved model is not replaced.
- Pick the TP using the **validation** columns. The test columns are only for an honest final check.
- Then set `TP_R` in `config.py`, run `python train.py --cached`, then 4_convert_to_onnx.bat, and recompile the EA.
- The live bot and the EA both use the TP the model was trained with (stored in the model metadata). It is placed as a real TP order at entry ± TP_R × stop distance.

## Run live (demo)
1. Double-click **3_run_live_bot.bat**. Leave the window open: it polls every 5 seconds.
2. **Safety net:** open MetaEditor, compile `RangeBreakoutGuard.mq5`, and attach it to any one chart. It closes the bot's positions (magic 20261026) at 23:00 server time even if Python has stopped.

Logs are written to:
- `logs/live_YYYYMMDD.log`, with every decision
- `logs/signals_YYYYMM.csv`, with the features used for each signal. Compare these against `data/setups.csv` to confirm live/training parity.

## Notes
- Broker symbol names (e.g. `NAS100`/`USTEC`/`US100.cash`, `US500`/`SPX500`/`US500.cash`, `GER40`/`DE40`/`DAX40`, `WTI`/`USOIL`/`XTIUSD`/`USOUSD`, `BRENT`/`UKOIL`/`XBRUSD`/`UKOUSD`, plus broker prefixes/suffixes like `.raw`, `m`, `.cash`, `#`) are auto-detected at startup in both Python and the MQL5 EA.
- If a broker uses a custom symbol name, override it in `SYMBOL_OVERRIDES` in `config.py` (Python) or in the EA's **Symbol mapping** inputs (`InpSymNAS100`, `InpSymSPX500`, `InpSymGER40`, `InpSymWTI`, `InpSymBRENT`, `InpSymbolSuffix`). Enter `-` to skip a symbol.
- Changing any range or time setting requires retraining. The bot warns you if the config differs from the trained model.
- Read the TEST section of the training report before trusting the model. If the model-filtered avg R is not clearly above the all-breakouts avg R, the filter adds no edge.
- Forward-test on demo for several weeks before considering real money.

## Standalone EA (ONNX, no Python while trading)
`LGBM_RB_ONNX.mq5` is a complete EA. The model is embedded in the compiled `.ex5`, so live trading needs no Python.
1. After training, run **4_convert_to_onnx.bat**. It writes `lgbm_rb.onnx` and `lgbm_rb_meta.mqh` (threshold, symbol map, session times) next to the EA. It also checks the ONNX output against LightGBM on every training setup.
2. Open `LGBM_RB_ONNX.mq5` in MetaEditor and press **F7** to compile.
3. Attach the EA to **one** chart (any symbol or timeframe). It trades all mapped symbols itself, closes its trades at 23:00, and replaces `live_bot.py` and `RangeBreakoutGuard`. **Do not run it together with live_bot.py.**
4. Optional parity check: attach the EA once with `InpParityDump = true` (and `InpTrade = false`), then run `python compare_parity.py`. It should print `PARITY OK`.
5. **Honest Out-of-Sample (OOS) Strategy Tester backtest:** set `InpUseOOSModel = true` (and keep `InpOOSOnlyTrades = true`). This loads `lgbm_rb_oos.onnx` (trained strictly before the test window) and blocks pre-OOS trades before `RB_OOS_START`. Set `InpUseOOSModel = false` for live/forward trading (loads `lgbm_rb.onnx`, trained on all history).

Each signal is logged with its features to `MQL5\Files\LGBM_RB\signals.csv`.
After every retrain: run 4_convert_to_onnx.bat, then recompile the EA.
