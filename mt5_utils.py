"""MetaTrader 5 helpers: connect, resolve broker symbols, history, server time, orders."""
from collections import Counter
import math
import re
import time
from datetime import datetime, timedelta, timezone

import MetaTrader5 as mt5
import pandas as pd

import config as C

TF_MAP = {"M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
          "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1}

ALIASES = {
    "XAUUSD": ["GOLD"],
    "XAGUSD": ["SILVER"],
    "GER40": [
        "DE40", "DAX40", "DEU40", "GERMANY40", "DEU40IDXEUR", "EUGER40", "GDAXI", "FDAX",
        "GER30", "DE30", "DAX30", "DEU30", "GERMANY30", "DEU30IDXEUR", "DAX",
    ],
    "US30": [
        "DJ30", "WS30", "DOW30", "USA30", "DJI30", "USA30IDXUSD",
        "WALLST30", "WALLSTREET30", "USWALLST30", "USWALLSTREET30", "DJI", "DOW",
    ],
    "US500": [
        "SPX500", "SP500", "USA500", "USSPX500", "USA500IDXUSD", "ES500", "SPX",
    ],
    "NAS100": [
        "US100", "USTEC", "USTEC100", "USTECH", "USTECH100", "UST100", "UT100",
        "NDX100", "NQ100", "NSDQ100", "USA100", "TECH100", "NASDAQ100", "NASDAQ",
        "USNDAQ100", "NDAQ100", "USATECH", "USATECHIDXUSD", "NDX",
    ],
    "WTI": [
        "USOIL", "XTIUSD", "USOUSD", "WTIUSD", "WTICOUSD", "SPOTCRUDE",
        "WTIOIL", "OILWTI", "WTICRUDE", "CRUDEWTI", "USCRUDE", "CRUDEOIL",
        "LIGHTCMDUSD", "CRUDE", "OIL", "CL",
    ],
    "BRENT": [
        "UKOIL", "XBRUSD", "UKOUSD", "BRENTUSD", "BCOUSD", "SPOTBRENT",
        "BRENTOIL", "OILBRENT", "BRENTCRUDE", "CRUDEBRENT", "UKBRENT",
        "BRENTCMDUSD", "BRN",
    ],
    "BTCUSD": ["BTCUSDT", "BITCOIN"],
    "ETHUSD": ["ETHUSDT", "ETHEREUM"],
}

_FX_ANCHORS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD")
_SEPS = set("._-+#!* /")
_CASH_WORDS = {"CASH", "SPOT", "ROLL"}
_ATTACHED_WORDS = {
    "MINI", "MICRO", "CENT", "STD", "PRO", "RAW", "ECN", "ZERO", "PRIME",
    "PLUS", "VIP", "FT", "SB", "CFD", "USD", "EUR", "IDXUSD", "IDXEUR",
    "CMDUSD", "OIL", "CRUDE",
}
_SINGLE_SUFFIX_CHARS = set("MCRPEISABZXFKVUTO")
_EXCHANGE_SUFFIXES = {"N", "O", "L", "US", "UK", "DE", "PA", "HK", "TO", "AX", "NYSE", "NAS", "LSE"}
_STOCK_PATH_TOKENS = ("STOCK", "SHARE", "EQUIT", "ETF", "BOND", "NYSE", "LSE", "XETRA", "EURONEXT", "AMEX", "ARCA")
_NON_STOCK_PATH_TOKENS = (
    "IND", "ENERG", "OIL", "COMM", "METAL", "CRYPTO", "FOREX", "FX",
    "CURRENC", "MAJOR", "MINOR", "CROSS", "GOLD", "SILVER", "CRUDE",
)
_CORP_DESC_RE = re.compile(r"\b(INC|CORP|PLC|LTD|ETF|TRUST|HOLDINGS|OFFSHORE|COLGATE|SPIRAX|SHARES)\b")
_FUT_RE = re.compile(
    r"^(?:F|FUT(?:URE|URES)?|(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\d{2,4}|"
    r"[FGHJKMNQUVXZ]\d{1,2}|(?!24$)\d{2}(?:\d{2})?)$"
)
_FUT_ATTACHED_RE = re.compile(
    r"^(?:FUT(?:URE|URES)?|(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\d{2}|[FGHJKMNQUVXZ]\d{2})$"
)
_DISABLE_TOKENS = {"-", "OFF", "NONE", "SKIP"}
_CANONICAL_OVERRIDE_KEYS = {}
for _b, _als in ALIASES.items():
    _CANONICAL_OVERRIDE_KEYS[_b.upper()] = _b
    for _a in _als:
        _CANONICAL_OVERRIDE_KEYS.setdefault(_a.upper(), _b)


def _alnum(s):
    return "".join(ch for ch in s.upper() if ch.isalnum())


def _asset_class_for(base):
    return C.ASSET_CLASS.get(base, "fx")


def _wrap_entries(items):
    """Normalize string names or MT5 SymbolInfo objects into uniform dicts."""
    out = []
    for it in items:
        if isinstance(it, str):
            out.append({
                "name": it, "path": "", "desc": "", "trade_mode": None,
                "expiration_time": 0, "visible": False, "has_meta": False,
            })
        else:
            out.append({
                "name": it.name,
                "path": getattr(it, "path", "") or "",
                "desc": getattr(it, "description", "") or "",
                "trade_mode": getattr(it, "trade_mode", None),
                "expiration_time": getattr(it, "expiration_time", 0) or 0,
                "visible": bool(getattr(it, "visible", False)),
                "has_meta": True,
            })
    return out


def _folder_upper(path):
    if "\\" in path:
        return path.rsplit("\\", 1)[0].upper()
    return path.upper()


def _is_stock_entry(entry):
    folder = _folder_upper(entry["path"])
    if any(tok in folder for tok in _NON_STOCK_PATH_TOKENS):
        return False
    if any(tok in folder for tok in _STOCK_PATH_TOKENS):
        return True
    desc = entry["desc"].upper()
    if desc and _CORP_DESC_RE.search(desc):
        return True
    return False


def _in_expected_folder(base, entry):
    folder = _folder_upper(entry["path"])
    if not folder:
        return False
    ac = _asset_class_for(base)
    if ac == "index":
        return any(k in folder for k in ("IND", "IDX", "CASH", "CFD"))
    if ac == "energy":
        return any(k in folder for k in ("ENERG", "OIL", "COMM", "CRUDE", "SPOT", "CFD"))
    if ac == "metal":
        return any(k in folder for k in ("METAL", "GOLD", "SILVER", "COMM"))
    if ac == "crypto":
        return "CRYPTO" in folder
    return any(k in folder for k in ("FOREX", "FX", "MAJOR", "MINOR", "CROSS", "CURRENC"))


def _violates_cross_guard(base, name_up):
    if base == "WTI":
        return any(k in name_up for k in ("BRENT", "UKOIL", "UKO", "XBR", "BCO", "BRN"))
    if base == "BRENT":
        return any(k in name_up for k in ("WTI", "USOIL", "USO", "XTI", "CL-"))
    return False


def _is_futures_suffix(rest_up, det_suff_up):
    if det_suff_up and rest_up == det_suff_up:
        return False
    tok = rest_up.lstrip("._-+#!* /")
    if not tok:
        return False
    if rest_up[0] in _SEPS:
        return bool(_FUT_RE.match(tok))
    return bool(_FUT_ATTACHED_RE.match(tok))


def _strip_wrappers(name_up, det_pref_up):
    forms = []
    s = name_up.strip()
    if det_pref_up and s.startswith(det_pref_up):
        forms.append(s[len(det_pref_up):])
    # Strip common broker wrappers like [NQ100], #US100, .US500Cash
    stripped = s
    if stripped.startswith("[") and stripped.endswith("]") and len(stripped) > 2:
        stripped = stripped[1:-1]
    while stripped and stripped[0] in "#._-":
        stripped = stripped[1:]
    if stripped not in forms:
        forms.append(stripped)
    if s not in forms:
        forms.append(s)
    return forms


def _is_cash_token(tok):
    if tok in _CASH_WORDS:
        return True
    for w in _CASH_WORDS:
        if tok.startswith(w):
            tail = tok[len(w):]
            if len(tail) == 1 and tail in _SINGLE_SUFFIX_CHARS:
                return True
            if tail and tail[0] in _SEPS and len(tail) <= 5:
                return True
    return False


def _match_alias_score(name, alias, det_pref, det_suff, in_asset_folder):
    """Return (match_score, is_futures_name) or (None, False) if not a match."""
    up = name.upper().strip()
    alias_up = alias.upper()
    alias_alnum = _alnum(alias_up)
    det_pref_up = det_pref.upper()
    det_suff_up = det_suff.upper()
    det_suff_alnum = _alnum(det_suff_up)

    # Direct match with detected prefix + alias + detected suffix (highest priority when affixes exist)
    if (det_pref_up or det_suff_up) and up == det_pref_up + alias_up + det_suff_up:
        return 1000, False

    best = None
    best_fut = False
    for core in _strip_wrappers(up, det_pref_up):
        core_alnum = _alnum(core)
        # 1. Exact match (or exact after punctuation stripping, e.g. XTI/USD, S&P_500, OIL.WTI, [NQ100])
        if core == alias_up or core_alnum == alias_alnum:
            return 1000, False

        # 2. Prefix match on raw core
        if core.startswith(alias_up):
            rest = core[len(alias_up):]
            if not rest:
                return 1000, False
            if rest[0] in _SEPS:
                tok = rest[1:].strip()
                if tok == "":
                    sc, fut = 800, False
                elif det_suff_up and rest == det_suff_up:
                    sc, fut = 950, False
                elif tok in _EXCHANGE_SUFFIXES and not in_asset_folder and rest != det_suff_up:
                    continue
                elif _is_futures_suffix(rest, det_suff_up):
                    sc, fut = 500, True
                elif tok == "C" or _is_cash_token(tok):
                    sc, fut = 850, False
                elif len(tok) <= 8:
                    sc, fut = 800, False
                else:
                    continue
            else:
                # Attached (no separator) suffix
                if alias_up[-1].isdigit() and rest[0].isdigit():
                    continue
                if det_suff_up and rest == det_suff_up:
                    sc, fut = 950, False
                elif _is_cash_token(rest):
                    sc, fut = 850, False
                elif rest in _ATTACHED_WORDS:
                    sc, fut = 800, False
                elif (len(alias_up) >= 4 or alias_up == "WTI") and _is_futures_suffix(rest, det_suff_up):
                    sc, fut = 500, True
                elif len(rest) == 1 and rest in _SINGLE_SUFFIX_CHARS:
                    if len(alias_up) >= 4:
                        sc, fut = 800, False
                    elif alias_up == "WTI" and in_asset_folder and rest in set("MCIRPSAE"):
                        sc, fut = 800, False
                    else:
                        continue
                else:
                    continue
            if best is None or sc > best:
                best, best_fut = sc, fut
            continue

        # 3. Alphanumeric prefix match for names with internal separators + suffix (e.g. US_OIL.cash, S&P_500.cash)
        if core_alnum.startswith(alias_alnum):
            rest_a = core_alnum[len(alias_alnum):]
            if not rest_a:
                return 1000, False
            if alias_alnum[-1].isdigit() and rest_a[0].isdigit():
                continue
            if det_suff_alnum and rest_a == det_suff_alnum:
                sc, fut = 920, False
            elif _is_cash_token(rest_a):
                sc, fut = 850, False
            elif rest_a in _ATTACHED_WORDS:
                sc, fut = 790, False
            else:
                continue
            if best is None or sc > best:
                best, best_fut = sc, fut

    return best, best_fut


def _desc_fallback_match(base, entry):
    """Conservative description fallback ONLY when no alias matches."""
    desc = entry["desc"].upper()
    if not desc:
        return False
    if base == "NAS100":
        return ("NASDAQ" in desc and "100" in desc) or ("US TECH" in desc and "100" in desc) or ("USTECH" in desc and "100" in desc)
    if base == "US500":
        return any(k in desc for k in ("S&P 500", "S&P500", "STANDARD & POOR", "US 500"))
    if base == "GER40":
        return ("DAX" in desc and any(k in desc for k in ("40", "30", "GERMAN", "INDEX"))) or "GERMANY 40" in desc or "GERMAN 40" in desc
    if base == "US30":
        return any(k in desc for k in ("DOW JONES", "WALL STREET 30", "WALL ST 30"))
    if base == "WTI":
        return (("WTI" in desc and ("OIL" in desc or "CRUDE" in desc)) or "WEST TEXAS" in desc) and "BRENT" not in desc
    if base == "BRENT":
        return "BRENT" in desc and any(k in desc for k in ("OIL", "CRUDE", "UK")) and "WTI" not in desc
    return False


def _detect_broker_affixes(entries):
    pref_cfg = getattr(C, "SYMBOL_PREFIX", "") or ""
    suff_cfg = getattr(C, "SYMBOL_SUFFIX", "") or ""
    if pref_cfg or suff_cfg:
        return pref_cfg, suff_cfg

    counts_vis, counts_all = Counter(), Counter()
    now_ts = time.time()
    for e in entries:
        if e["has_meta"]:
            if e["trade_mode"] is not None and e["trade_mode"] != mt5.SYMBOL_TRADE_MODE_FULL:
                continue
            if e["expiration_time"] and e["expiration_time"] < now_ts:
                continue
        up = e["name"].upper()
        for anc in _FX_ANCHORS:
            idx = up.find(anc)
            if idx < 0:
                continue
            pref = e["name"][:idx]
            suff = e["name"][idx + len(anc):]
            if len(pref) > 3 or len(suff) > 6:
                continue
            if any(w in suff.upper() for w in ("CASH", "SPOT", "ROLL", "FUT")):
                continue
            if suff and not (suff[0] in _SEPS or suff.upper() in _ATTACHED_WORDS or (len(suff) == 1 and suff.upper() in _SINGLE_SUFFIX_CHARS)):
                continue
            counts_all[(pref, suff)] += 1
            if e["visible"]:
                counts_vis[(pref, suff)] += 1
            break

    for counts in (counts_vis, counts_all):
        if counts:
            (pref, suff), cnt = counts.most_common(1)[0]
            if cnt >= 2 or (counts is counts_vis and cnt >= 1):
                return pref, suff
    return "", ""


def _lookup_override(base):
    overrides = getattr(C, "SYMBOL_OVERRIDES", None) or {}
    base_up = base.upper()
    if base in overrides:
        return overrides[base]
    for k, v in overrides.items():
        ku = str(k).strip().upper()
        if ku == base_up or _CANONICAL_OVERRIDE_KEYS.get(ku) == base_up:
            return v
    return None


def _rank_candidates(base, entries, det_pref="", det_suff="", used=None):
    used_up = {u.upper() for u in (used or ())}
    ov = _lookup_override(base)
    if ov is not None:
        ov_s = str(ov).strip()
        if ov_s.upper() in _DISABLE_TOKENS:
            return []
        upper_map = {e["name"].upper(): e for e in entries}
        for cand in (ov_s, det_pref + ov_s + det_suff):
            e = upper_map.get(cand.upper())
            if e is not None and e["name"].upper() not in used_up:
                return [e["name"]]
        return []

    cands = [base] + ALIASES.get(base, [])
    now_ts = time.time()
    scored = []
    desc_scored = []

    for e in entries:
        name = e["name"]
        name_up = name.upper()
        if name_up in used_up:
            continue
        if e["has_meta"]:
            if e["trade_mode"] is not None and e["trade_mode"] != mt5.SYMBOL_TRADE_MODE_FULL:
                continue
            if e["expiration_time"] and e["expiration_time"] < now_ts:
                continue
            if _is_stock_entry(e):
                continue
        if _violates_cross_guard(base, name_up):
            continue

        in_folder = _in_expected_folder(base, e)
        best_match, best_fut, best_idx = None, False, 999
        for idx, alias in enumerate(cands):
            sc, is_fut = _match_alias_score(name, alias, det_pref, det_suff, in_folder)
            if sc is not None and (best_match is None or sc > best_match or (sc == best_match and idx < best_idx)):
                best_match, best_fut, best_idx = sc, is_fut, idx

        if best_match is None:
            if e["has_meta"] and _desc_fallback_match(base, e):
                score = 300
                score += 300 if e["expiration_time"] == 0 else -300
                if e["visible"]:
                    score += 120
                if in_folder:
                    score += 100
                score -= len(name)
                desc_scored.append((score, name))
            continue

        score = best_match
        if e["has_meta"]:
            score += 300 if e["expiration_time"] == 0 else -300
            if e["visible"]:
                score += 120
            if in_folder:
                score += 100
        if best_fut:
            score -= 200
        if det_pref or det_suff:
            pref_ok = (not det_pref) or name_up.startswith(det_pref.upper())
            suff_ok = (not det_suff) or name_up.endswith(det_suff.upper())
            if pref_ok and suff_ok:
                score += 250
        score += max(0, 40 - best_idx)
        score -= len(name)
        scored.append((score, name))

    pool = scored if scored else desc_scored
    pool.sort(key=lambda kv: (-kv[0], len(kv[1]), kv[1]))
    return [name for _, name in pool]


def connect():
    ok = mt5.initialize(path=C.MT5_TERMINAL_PATH) if C.MT5_TERMINAL_PATH else mt5.initialize()
    if not ok:
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()} - is the terminal installed/open?")
    acc = mt5.account_info()
    if acc is None or acc.login != C.MT5_LOGIN:
        if not C.MT5_PASSWORD:
            raise SystemExit(
                f"Terminal is logged into {getattr(acc, 'login', None)}, expected {C.MT5_LOGIN}. "
                "Log into the account in MT5, or set the MT5_PASSWORD environment variable.")
        if not mt5.login(C.MT5_LOGIN, password=C.MT5_PASSWORD, server=C.MT5_SERVER):
            raise SystemExit(f"MT5 login failed: {mt5.last_error()}")
        acc = mt5.account_info()
    print(f"Connected: {acc.login} @ {acc.server}  balance={acc.balance} {acc.currency}")
    return acc


def resolve_symbol(base, all_names=None, det_pref=None, det_suff=None, used=None):
    if all_names is None:
        raw = mt5.symbols_get() or []
    else:
        raw = all_names
    entries = _wrap_entries(raw)
    if det_pref is None or det_suff is None:
        dp, ds = _detect_broker_affixes(entries)
        det_pref = dp if det_pref is None else det_pref
        det_suff = ds if det_suff is None else det_suff
    ranked = _rank_candidates(base, entries, det_pref=det_pref, det_suff=det_suff, used=used)
    return ranked[0] if ranked else None


def resolve_all(bases):
    raw = mt5.symbols_get() or []
    entries = _wrap_entries(raw)
    det_pref, det_suff = _detect_broker_affixes(entries)
    if det_pref or det_suff:
        print(f"  [symbols] detected broker prefix='{det_pref}' suffix='{det_suff}'")

    vis_map = {e["name"]: e["visible"] for e in entries}
    out = {}
    used = set()
    # Resolve explicit overrides first so they reserve their broker symbols
    ordered = sorted(bases, key=lambda b: 0 if _lookup_override(b) is not None else 1)
    by_base = {}
    for b in ordered:
        ov = _lookup_override(b)
        if ov is not None and str(ov).strip().upper() in _DISABLE_TOKENS:
            print(f"  [skip] {b}: disabled in SYMBOL_OVERRIDES")
            continue
        ranked = _rank_candidates(b, entries, det_pref=det_pref, det_suff=det_suff, used=used)
        if not ranked:
            if ov is not None:
                print(f"  [skip] {b}: override symbol '{ov}' not found at broker")
            else:
                print(f"  [skip] {b}: not found at broker (add it to SYMBOL_OVERRIDES)")
            continue
        chosen = None
        for s in ranked:
            was_vis = vis_map.get(s, False)
            if not mt5.symbol_select(s, True):
                continue
            info = mt5.symbol_info(s)
            if info is not None and info.trade_mode != mt5.SYMBOL_TRADE_MODE_FULL:
                if not was_vis:
                    mt5.symbol_select(s, False)
                continue
            chosen = s
            break
        if chosen is None:
            print(f"  [skip] {b}: no tradable broker symbol among {ranked[:3]}")
            continue
        by_base[b] = chosen
        used.add(chosen)
        if chosen.upper() != b.upper():
            print(f"  [map]  {b:7s} -> {chosen}")

    for b in bases:
        if b in by_base:
            out[b] = by_base[b]
    return out


def rates_to_df(rates):
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")      # broker server time
    df = df.set_index("time")[["open", "high", "low", "close", "tick_volume", "spread"]]
    return df[~df.index.duplicated()].sort_index()


def fetch_history(symbol, years, tf="M5"):
    """Download history in 1-month chunks (lets MT5 page in old data)."""
    end = datetime.now() + timedelta(days=2)
    start = end - timedelta(days=int(365 * years))
    parts, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=31), end)
        for _ in range(3):
            r = mt5.copy_rates_range(symbol, TF_MAP[tf], cur, nxt)
            if r is not None:
                break
            time.sleep(0.5)
        df = rates_to_df(r)
        if df is not None:
            parts.append(df)
        cur = nxt
    if not parts:
        return None
    df = pd.concat(parts)
    return df[~df.index.duplicated()].sort_index()


def fetch_recent(symbol, bars, tf="M5"):
    return rates_to_df(mt5.copy_rates_from_pos(symbol, TF_MAP[tf], 0, bars))


class ServerClock:
    """Server time = local UTC clock + broker offset (estimated from fresh ticks)."""
    def __init__(self, symbols):
        self.symbols = list(symbols)
        self.offset = None
        self.last_cal = 0

    def calibrate(self):
        best = None
        for s in self.symbols:
            t = mt5.symbol_info_tick(s)
            if t and t.time and (best is None or t.time > best):
                best = t.time
        if best:
            raw = best - time.time()
            self.offset = round(raw / 1800) * 1800
        self.last_cal = time.time()

    def now(self):
        if self.offset is None or time.time() - self.last_cal > 600:
            self.calibrate()
        ts = time.time() + (self.offset or 0)
        return datetime.fromtimestamp(ts, timezone.utc).replace(tzinfo=None)


def filling_modes(info):
    modes = []
    if info.filling_mode & 1:
        modes.append(mt5.ORDER_FILLING_FOK)
    if info.filling_mode & 2:
        modes.append(mt5.ORDER_FILLING_IOC)
    modes.append(mt5.ORDER_FILLING_RETURN)
    return modes


def calc_lots(symbol, order_type, entry, sl, risk_money):
    info = mt5.symbol_info(symbol)
    loss = mt5.order_calc_profit(order_type, symbol, 1.0, entry, sl)
    if loss is None or loss >= 0:
        if info.trade_tick_size <= 0 or info.trade_tick_value <= 0:
            return 0.0
        loss = -abs(entry - sl) / info.trade_tick_size * info.trade_tick_value
    per_lot = abs(loss)
    if per_lot <= 0:
        return 0.0
    step = info.volume_step or 0.01
    lots = math.floor(risk_money / per_lot / step) * step
    if lots < info.volume_min:
        if C.ALLOW_MIN_LOT_OVER_RISK:
            lots = info.volume_min
        else:
            return 0.0
    lots = min(lots, info.volume_max)
    digits = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
    return round(lots, digits)


def _norm_price(info, px):
    ts = getattr(info, "trade_tick_size", 0.0) or 0.0
    if ts > 0:
        px = round(px / ts) * ts
    return round(px, info.digits)


def send_market(symbol, direction, lots, sl, comment, tp=None):
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    otype = mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL
    price = tick.ask if direction == 1 else tick.bid
    req = dict(action=mt5.TRADE_ACTION_DEAL, symbol=symbol, volume=lots, type=otype, price=price,
               sl=_norm_price(info, sl), deviation=C.DEVIATION_POINTS, magic=C.MAGIC,
               comment=comment[:31], type_time=mt5.ORDER_TIME_GTC)
    if tp:
        req["tp"] = _norm_price(info, tp)
    res = None
    for fm in filling_modes(info):
        req["type_filling"] = fm
        res = mt5.order_send(req)
        if res is not None and res.retcode == mt5.TRADE_RETCODE_DONE:
            return res
        if res is not None and res.retcode != mt5.TRADE_RETCODE_INVALID_FILL:
            break
    return res


def close_position(pos, comment="time exit"):
    info = mt5.symbol_info(pos.symbol)
    tick = mt5.symbol_info_tick(pos.symbol)
    if pos.type == mt5.POSITION_TYPE_BUY:
        otype, price = mt5.ORDER_TYPE_SELL, tick.bid
    else:
        otype, price = mt5.ORDER_TYPE_BUY, tick.ask
    req = dict(action=mt5.TRADE_ACTION_DEAL, symbol=pos.symbol, volume=pos.volume, type=otype,
               position=pos.ticket, price=price, deviation=C.DEVIATION_POINTS, magic=C.MAGIC,
               comment=comment, type_time=mt5.ORDER_TIME_GTC)
    res = None
    for fm in filling_modes(info):
        req["type_filling"] = fm
        res = mt5.order_send(req)
        if res is not None and res.retcode == mt5.TRADE_RETCODE_DONE:
            return res
        if res is not None and res.retcode != mt5.TRADE_RETCODE_INVALID_FILL:
            break
    return res


def bot_positions():
    return [p for p in (mt5.positions_get() or []) if p.magic == C.MAGIC]
