"""
LGBM Range Breakout - configuration
All times are MT5 SERVER time (ThinkMarkets server clock), not IST.
"""
import os

# ---------------------------------------------------------------- symbols
# C4 universe: 8 trending Non-FX symbols (Indices + Metals + Energy)
SYMBOLS_TO_TRAIN = ['XAUUSD', 'XAGUSD', 'WTI', 'BRENT', 'GER40', 'US30', 'US500', 'NAS100']

# If the broker uses a different name for a symbol, map it here, e.g.:
#   SYMBOL_OVERRIDES = {'NAS100': 'USTEC', 'US500': 'US500.cash', 'GER40': 'DE40', 'WTI': 'XTIUSD', 'BRENT': 'XBRUSD'}
# ('SPX500' is also accepted as a key for 'US500'; set a value to '-' or 'OFF' to disable a symbol.)
SYMBOL_OVERRIDES = {}
SYMBOL_PREFIX = ""   # Optional broker prefix (e.g. "#"), blank = auto-detect
SYMBOL_SUFFIX = ""   # Optional broker suffix (e.g. ".raw", "m"), blank = auto-detect

ASSET_CLASS = {
    'XAUUSD': 'metal', 'XAGUSD': 'metal',
    'BTCUSD': 'crypto', 'ETHUSD': 'crypto',
    'GER40': 'index', 'US30': 'index', 'US500': 'index', 'NAS100': 'index',
    'WTI': 'energy', 'BRENT': 'energy',
}  # everything else = 'fx'

# ---------------------------------------------------------------- MT5 account
MT5_LOGIN = 149782
MT5_SERVER = "ThinkMarkets-Demo"
# The password is NOT stored in this file. Easiest: keep the MT5 terminal open and logged in
# to this account - the scripts attach to it. Otherwise set an environment variable:
#   setx MT5_PASSWORD "your_password"     (then open a new command window)
MT5_PASSWORD = os.environ.get("MT5_PASSWORD", "")
MT5_TERMINAL_PATH = r"C:\Program Files\TF Global Markets MetaTrader 5 Terminal\terminal64.exe"

# ---------------------------------------------------------------- strategy (server time)
TIMEFRAME = "M5"            # bars used for the range, breakout detection and simulation
RANGE_START = "03:00"       # first bar of the range
RANGE_END = "09:59"         # last bar of the range (bars opening up to 09:59 are included)
ENTRY_DEADLINE = "20:00"    # no new breakout entries from this time on
CLOSE_TIME = "23:00"        # all bot trades are closed at this time
MIN_RANGE_COVERAGE = 0.8    # skip days where the range has < 80% of the expected bars
TP_R = None                 # take-profit in R multiples (e.g. 2.0). None = time exit only.
                            # Compare levels first: python train.py --cached --tp-sweep none,1,1.5,2,2.5,3
# Stop loss: BUY -> range low, SELL -> range high (opposite side of the range)

# ---------------------------------------------------------------- training
HISTORY_YEARS = 3           # history to download (set MT5 Options > Charts > Max bars = Unlimited)
TRAIN_END_DATE = "2026-12-24"  # inclusive cutoff "YYYY-MM-DD" (or "DD.MM.YYYY"), None = use all latest bars
LABEL_MIN_R = 0.0           # label = 1 if the trade made more than this many R (after spread)
TRAIN_FRAC = 0.6            # walk-forward split by date: 60% train / 20% validation / 20% test
VAL_FRAC = 0.2
MIN_VAL_TRADES = 80         # threshold search needs at least this many trades on validation
LGBM_PARAMS = dict(
    objective="binary", metric="binary_logloss", learning_rate=0.03,
    num_leaves=15, min_data_in_leaf=60, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42,
)
NUM_BOOST_ROUND = 3000
EARLY_STOPPING = 150

# ---------------------------------------------------------------- live trading
MAGIC = 20261026
RISK_PERCENT = 0.5          # % of equity risked per trade (distance to range-side stop)
MAX_OPEN_TRADES = 10        # across all symbols
MAX_SPREAD_TO_RISK = 0.15   # skip if current spread > 15% of the stop distance
ALLOW_MIN_LOT_OVER_RISK = False  # if the computed lot < broker minimum: skip (False) or trade min lot (True)
LIVE_BARS = 22000           # M5 bars pulled per symbol in live (~80 trading days, full 60d vol-regime warm-up)
POLL_SECONDS = 5
DEVIATION_POINTS = 30
THRESHOLD_OVERRIDE = None   # e.g. 0.55 to override the threshold chosen in training

# ---------------------------------------------------------------- paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")
MODEL_FILE = os.path.join(MODEL_DIR, "lgbm_range_breakout.txt")
OOS_MODEL_FILE = os.path.join(MODEL_DIR, "lgbm_range_breakout_oos.txt")
MODEL_FILE_WT = os.path.join(MODEL_DIR, "lgbm_range_breakout_wt.txt")
OOS_MODEL_FILE_WT = os.path.join(MODEL_DIR, "lgbm_range_breakout_wt_oos.txt")
META_FILE = os.path.join(MODEL_DIR, "model_meta.json")
for _d in (DATA_DIR, MODEL_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)
