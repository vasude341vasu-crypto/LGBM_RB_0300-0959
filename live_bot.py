"""
Live LGBM range-breakout bot for MT5 (run with the MT5 terminal open and Algo Trading ON).

Every POLL_SECONDS:
  1. Close all bot positions at CLOSE_TIME (server time) - and any left over from a previous day.
  2. For each symbol, when a new bar has closed after RANGE_END, run the SAME find_setups() used in
     training on recent bars. If today's first breakout is the bar that just closed, score it with
     the LightGBM model and, if probability >= threshold, open a market order with
     SL = opposite side of the range, TP = entry +/- TP_R x stop distance (TP_R from the trained model)
     and lot size from RISK_PERCENT.
"""
import csv
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone

import lightgbm as lgb
import MetaTrader5 as mt5

import config as C
import mt5_utils as U
from strategy import FEATURES, TF_MINUTES, find_setups, to_model_frame, _hm

os.makedirs(C.LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(message)s",
    handlers=[logging.FileHandler(os.path.join(C.LOG_DIR, f"live_{datetime.now():%Y%m%d}.log")),
              logging.StreamHandler()])
log = logging.getLogger("bot")

RS, RE, DL, CT = _hm(C.RANGE_START), _hm(C.RANGE_END), _hm(C.ENTRY_DEADLINE), _hm(C.CLOSE_TIME)
TFM = TF_MINUTES[C.TIMEFRAME]


def server_dt(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).replace(tzinfo=None)


def log_signal(row):
    path = os.path.join(C.LOG_DIR, f"signals_{datetime.now():%Y%m}.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def traded_today(now):
    """Symbols the bot already entered today (survives restarts)."""
    day0 = datetime(now.year, now.month, now.day)
    deals = mt5.history_deals_get(day0 - timedelta(days=1), now + timedelta(days=1)) or []
    out = set()
    for d in deals:
        if d.magic == C.MAGIC and d.entry == mt5.DEAL_ENTRY_IN and server_dt(d.time).date() == now.date():
            out.add(d.symbol)
    return out


def time_exits(now):
    mins = now.hour * 60 + now.minute
    for p in U.bot_positions():
        opened = server_dt(p.time)
        if mins >= CT or opened.date() < now.date():
            res = U.close_position(p)
            ok = res is not None and res.retcode == mt5.TRADE_RETCODE_DONE
            status = "closed" if ok else "FAILED %s %s" % (getattr(res, "retcode", None), mt5.last_error())
            log.info(f"TIME EXIT {p.symbol} #{p.ticket} vol={p.volume} profit={p.profit:.2f} -> {status}")


def try_symbol(base, broker, now, model, meta, threshold, state, tp_r):
    mins = now.hour * 60 + now.minute
    if mins <= RE + TFM - 1 or mins >= DL + TFM or state["done"].get(base) == now.date():
        return
    df = U.fetch_recent(broker, C.LIVE_BARS, C.TIMEFRAME)
    if df is None or len(df) < 500:
        return
    df = df[df.index + timedelta(minutes=TFM) <= now]          # closed bars only
    last_closed = df.index[-1]
    if state["last_bar"].get(base) == last_closed:
        return
    state["last_bar"][base] = last_closed

    info = mt5.symbol_info(broker)
    setups = find_setups(df, base, info.point, label=False, tf=C.TIMEFRAME)
    today = setups[setups.date == datetime(now.year, now.month, now.day)] if len(setups) else setups
    if len(today) == 0:
        if mins >= DL:
            state["done"][base] = now.date()
        return
    s = today.iloc[0]
    state["done"][base] = now.date()                            # one decision per symbol per day
    if s.time != last_closed:
        log.info(f"{base}: breakout at {s.time} already passed (bot started late) - skip")
        return

    X = to_model_frame(today.iloc[[0]], meta["symbol_categories"])
    p = float(model.predict(X)[0])
    side = "BUY" if s.direction == 1 else "SELL"
    sl = s.range_low if s.direction == 1 else s.range_high
    tick = mt5.symbol_info_tick(broker)
    entry = tick.ask if s.direction == 1 else tick.bid
    risk_dist = (entry - sl) * s.direction
    spread = tick.ask - tick.bid
    decision, note = "SKIP", ""

    if p < threshold:
        note = f"p {p:.3f} < {threshold}"
    elif broker in {q.symbol for q in U.bot_positions()}:
        note = "position already open"
    elif len(U.bot_positions()) >= C.MAX_OPEN_TRADES:
        note = "max open trades"
    elif risk_dist <= info.trade_stops_level * info.point or risk_dist <= 0:
        note = "stop too close / price back inside range"
    elif spread / risk_dist > C.MAX_SPREAD_TO_RISK:
        note = f"spread {spread / risk_dist:.2%} of risk"
    else:
        acc = mt5.account_info()
        otype = mt5.ORDER_TYPE_BUY if s.direction == 1 else mt5.ORDER_TYPE_SELL
        lots = U.calc_lots(broker, otype, entry, sl, acc.equity * C.RISK_PERCENT / 100)
        if lots <= 0:
            note = "lot below broker minimum for this risk"
        else:
            tp = entry + s.direction * tp_r * risk_dist if tp_r else None
            res = U.send_market(broker, int(s.direction), lots, sl, f"LGBM RB p{p:.2f}", tp=tp)
            if res is not None and res.retcode == mt5.TRADE_RETCODE_DONE:
                decision, note = side, f"{lots} lots @ {res.price} SL {sl} TP {tp if tp else '-'}"
            else:
                decision = "ERROR"
                note = f"order failed {getattr(res, 'retcode', None)} {getattr(res, 'comment', '')} {mt5.last_error()}"

    log.info(f"{base:7s} {side} breakout {s.time:%H:%M}  p={p:.3f}  -> {decision} {note}")
    row = {"server_time": now.isoformat(timespec="seconds"), "symbol": base, "broker_symbol": broker,
           "bar_time": str(s.time), "side": side, "p": round(p, 4), "threshold": threshold,
           "decision": decision, "note": note}
    row.update({f: s[f] for f in FEATURES})                      # parity log
    log_signal(row)


def main():
    meta = json.load(open(C.META_FILE))
    model = lgb.Booster(model_file=C.MODEL_FILE)
    threshold = C.THRESHOLD_OVERRIDE or meta["threshold"]
    tp_r = meta["strategy"].get("TP_R")          # the TP the model was trained with
    for k, v in meta["strategy"].items():
        if getattr(C, k) != v:
            log.warning(f"config.{k}={getattr(C, k)} differs from training ({v}) - retrain!")

    U.connect()
    if not mt5.terminal_info().trade_allowed:
        log.warning("Algo Trading is OFF in the MT5 terminal - orders will be rejected. Turn it on.")
    sym_map = U.resolve_all(C.SYMBOLS_TO_TRAIN)
    clock = U.ServerClock(sym_map.values())
    now = clock.now()
    log.info(f"Bot started. Server time {now:%Y-%m-%d %H:%M}. {len(sym_map)} symbols, "
             f"threshold {threshold}, TP {tp_r or 'none'} R, risk {C.RISK_PERCENT}%/trade, magic {C.MAGIC}")
    state = {"done": {}, "last_bar": {}}
    already = traded_today(now)
    for b, s in sym_map.items():
        if s in already:
            state["done"][b] = now.date()

    while True:
        try:
            if mt5.terminal_info() is None:
                log.warning("Lost terminal connection, reconnecting...")
                U.connect()
            now = clock.now()
            time_exits(now)
            for base, broker in sym_map.items():
                try:
                    try_symbol(base, broker, now, model, meta, threshold, state, tp_r)
                except Exception as e:  # keep the loop alive per symbol
                    log.exception(f"{base}: {e}")
        except KeyboardInterrupt:
            break
        except Exception as e:
            log.exception(f"loop error: {e}")
        time.sleep(C.POLL_SECONDS)
    mt5.shutdown()


if __name__ == "__main__":
    main()
