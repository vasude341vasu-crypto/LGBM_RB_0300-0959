//+------------------------------------------------------------------+
//| LGBM_RB_ONNX.mq5                                                 |
//| Standalone MT5 EA - no Python needed.                            |
//|  Range  : M5 high/low of 03:00-09:59 (server time)               |
//|  Trigger: first M5 bar closing outside the range before 20:00    |
//|  Filter : embedded LightGBM model (ONNX), prob >= threshold      |
//|  SL     : BUY -> range low, SELL -> range high                   |
//|  TP     : entry +/- TP_R x stop distance (TP_R from training)    |
//|  Exit   : all EA positions closed at 23:00 server time           |
//| Trades every mapped symbol from ONE chart (any symbol/timeframe).|
//| Features are computed exactly like strategy.py (find_setups).    |
//+------------------------------------------------------------------+
#property copyright "LGBM Range Breakout"
#property version   "1.00"
#property description "Range 03:00-09:59 breakout filtered by a LightGBM ONNX model."
#property description "SL = opposite side of the range, all trades closed at 23:00 server time."

// ---- Model loading ------------------------------------------------------------------------
// Default: the model is loaded at start from  MQL5\Files\LGBM_RB\lgbm_rb.onnx  (to_onnx.py puts it
// there). This compiles with any MetaEditor. To embed the model inside the .ex5 instead, uncomment
// the next line and compile from the ThinkMarkets terminal's own MetaEditor (press F4 in that MT5).
//#define RB_EMBED_MODEL
#define RB_MODEL_FILE        "LGBM_RB\\lgbm_rb.onnx"
#define RB_MODEL_FILE_OOS    "LGBM_RB\\lgbm_rb_oos.onnx"
#define RB_MODEL_FILE_WT     "LGBM_RB\\lgbm_rb_wt.onnx"
#define RB_MODEL_FILE_WT_OOS "LGBM_RB\\lgbm_rb_wt_oos.onnx"
#define RB_RUNTIME_META_FILE "LGBM_RB\\lgbm_rb_runtime.txt"
#property tester_file "LGBM_RB\\lgbm_rb.onnx"        // copies live C4 Binary model to Strategy Tester agents
#property tester_file "LGBM_RB\\lgbm_rb_oos.onnx"    // copies OOS C4 Binary model to Strategy Tester agents
#property tester_file "LGBM_RB\\lgbm_rb_wt.onnx"     // copies live Return-Weighted model to Strategy Tester agents
#property tester_file "LGBM_RB\\lgbm_rb_wt_oos.onnx" // copies OOS Return-Weighted model to Strategy Tester agents
#property tester_file "LGBM_RB\\lgbm_rb_runtime.txt" // copies updated thresholds & dates to Strategy Tester agents
#ifdef RB_EMBED_MODEL
#resource "\\Experts\\LGBM_RB_0300-0959\\lgbm_rb.onnx"        as uchar ExtModel[]
#resource "\\Experts\\LGBM_RB_0300-0959\\lgbm_rb_oos.onnx"    as uchar ExtModelOOS[]
#resource "\\Experts\\LGBM_RB_0300-0959\\lgbm_rb_wt.onnx"     as uchar ExtModelWT[]
#resource "\\Experts\\LGBM_RB_0300-0959\\lgbm_rb_wt_oos.onnx" as uchar ExtModelWTOOS[]
#endif
#include <Trade\Trade.mqh>
#include "lgbm_rb_meta.mqh"
#ifndef RB_THRESHOLD_WT
#define RB_THRESHOLD_WT RB_THRESHOLD
#endif
#ifndef RB_TP_R
#define RB_TP_R 0        // older lgbm_rb_meta.mqh without take-profit -> no TP
#endif
#ifndef RB_OOS_START
#define RB_OOS_START D'1970.01.01 00:00'
#endif
#ifndef RB_TRAIN_END
#define RB_TRAIN_END D'1970.01.01 00:00'
#endif

enum ENUM_RB_MODEL
  {
   RB_MODEL_BINARY   = 0, // Current C4 Binary (y = R > 0)
   RB_MODEL_WEIGHTED = 1  // Return-Weighted Binary log(1+|R|) [Best ML]
  };

input group "Trading"
input ENUM_RB_MODEL InpModelMode   = RB_MODEL_BINARY; // Model switch
input bool   InpTrade              = true;     // Place trades (false = log signals only)
input double InpThreshold          = 0.0;      // Probability threshold (0 = value from training)
input double InpTP_R               = -1.0;     // Take-profit in R (-1 = value from training, 0 = no TP)
input double InpRiskPercent        = 0.5;      // Risk per trade, % of equity
input int    InpMaxOpenTrades      = 10;       // Max open EA positions (all symbols)
input double InpMaxSpreadToRisk    = 0.15;     // Skip if spread > this fraction of stop distance
input bool   InpAllowMinLotOverRisk= false;    // If lot < broker minimum: trade min lot (true) or skip
input long   InpMagic              = 20261026; // Magic number
input int    InpDeviation          = 30;       // Max slippage, points
input group "Symbol mapping (blank = auto-detect, '-' = skip)"
input string InpSymNAS100          = "";       // NAS100 (e.g. USTEC, US100.cash)
input string InpSymSPX500          = "";       // SPX500 / US500 (e.g. US500, US500.cash)
input string InpSymGER40           = "";       // GER40 (e.g. DE40, GER40.cash)
input string InpSymWTI             = "";       // WTI (e.g. USOIL, XTIUSD, USOUSD)
input string InpSymBRENT           = "";       // BRENT (e.g. UKOIL, XBRUSD, UKOUSD)
input string InpSymbolSuffix       = "";       // Optional broker suffix (e.g. .raw, m)
input group "Backtest / OOS"
input bool   InpUseOOSModel        = false;    // Backtest with OOS model (unseen >= RB_OOS_START; live = false)
input bool   InpOOSOnlyTrades      = true;     // When InpUseOOSModel=true: block trades before RB_OOS_START
input group "Data / diagnostics"
input int    InpLiveBars           = 22000;    // M5 bars loaded per symbol (same as Python LIVE_BARS)
input bool   InpLogFeatures        = true;     // Log every signal + features to MQL5\Files\LGBM_RB\signals.csv
input bool   InpParityDump         = false;    // On start: dump features of all past setups for compare_parity.py

#define FTOL 1e-12

struct DayInfo
  {
   datetime          date;
   int               first;
   int               last;
   double            o, h, l, c;
   double            rWidth;
   double            rTv;
   bool              rOk;
  };

struct Setup
  {
   datetime          time;     // breakout bar open time
   int               dir;      // +1 buy, -1 sell
   double            rh, rl;
   double            f[RB_NFEAT];
  };

CTrade   trade;
long     g_onnx = INVALID_HANDLE;
double   g_th = RB_THRESHOLD;
double   g_thBin = RB_THRESHOLD;
double   g_thWt = RB_THRESHOLD_WT;
datetime g_oosStart = RB_OOS_START;
datetime g_trainEnd = RB_TRAIN_END;
string   g_trainedAt = "";
double   g_tp = RB_TP_R;
string   g_sym[];
int      g_code[];
datetime g_lastBar[];
datetime g_doneDay[];
int      g_n = 0;
datetime g_lastFailLog = 0;

// per-call work buffers
MqlRates g_r[];
DayInfo  g_days[];
double   g_ema50[], g_ema200[], g_rsi[], g_tr[];
bool     g_rsiOk[];

//+------------------------------------------------------------------+
datetime DayStart(datetime t) { return (datetime)((long)t - ((long)t % 86400)); }
int      MinOfDay(datetime t) { return (int)(((long)t % 86400) / 60); }
int      PandasDow(datetime t) { MqlDateTime s; TimeToStruct(t, s); return (s.day_of_week + 6) % 7; }
bool     Ok(double x)         { return MathIsValidNumber(x); }

//+------------------------------------------------------------------+
//| Compact broker symbol resolver for trained symbols                |
//+------------------------------------------------------------------+
string StrUpper(string s) { StringToUpper(s); return(s); }
string StrTrim(string s)  { StringTrimLeft(s); StringTrimRight(s); return(s); }
bool   IsSepCh(ushort c)  { return(c=='.'||c=='_'||c=='-'||c=='+'||c=='#'||c=='!'||c==' '||c=='/'); }

string StrAlnum(const string up)
  {
   string out = "";
   for(int i = 0; i < StringLen(up); i++)
     {
      ushort c = StringGetCharacter(up, i);
      if((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) out += ShortToString(c);
     }
   return(out);
  }

string SymAliases(const string baseUp)
  {
   if(baseUp == "NAS100") return("US100,USTEC,USTEC100,USTECH,USTECH100,UST100,NDX100,NQ100,NSDQ100,USA100,TECH100,NASDAQ100,USNDAQ100,USATECH");
   if(baseUp == "US500")  return("SPX500,SP500,USA500,USSPX500,USA500IDXUSD,ES500,SPX");
   if(baseUp == "GER40")  return("DE40,DAX40,DEU40,GERMANY40,DEU40IDXEUR,GDAXI,FDAX,GER30,DE30,DAX30,DAX");
   if(baseUp == "US30")   return("DJ30,WS30,DOW30,USA30,DJI30,WALLST30,WALLSTREET30");
   if(baseUp == "WTI")    return("USOIL,XTIUSD,USOUSD,WTIUSD,WTICOUSD,SPOTCRUDE,WTIOIL,OILWTI,USCRUDE,CRUDEOIL,LIGHTCMDUSD,OIL");
   if(baseUp == "BRENT")  return("UKOIL,XBRUSD,UKOUSD,BRENTUSD,BCOUSD,SPOTBRENT,BRENTOIL,OILBRENT,UKBRENT,BRENTCMDUSD");
   if(baseUp == "XAUUSD") return("GOLD");
   if(baseUp == "XAGUSD") return("SILVER");
   if(baseUp == "BTCUSD") return("BTCUSDT,BITCOIN");
   if(baseUp == "ETHUSD") return("ETHUSDT,ETHEREUM");
   return("");
  }

string SymOverride(const string baseUp)
  {
   if(baseUp == "NAS100") return(StrTrim(InpSymNAS100));
   if(baseUp == "US500")  return(StrTrim(InpSymSPX500));
   if(baseUp == "GER40")  return(StrTrim(InpSymGER40));
   if(baseUp == "WTI")    return(StrTrim(InpSymWTI));
   if(baseUp == "BRENT")  return(StrTrim(InpSymBRENT));
   return("");
  }

string DetectSuffix(const string &selUp[])
  {
   string s = StrTrim(InpSymbolSuffix);
   if(s != "") return(StrUpper(s));
   string fx[8] = {"EURUSD","GBPUSD","USDJPY","USDCHF","AUDUSD","USDCAD","NZDUSD","XAUUSD"};
   string chartUp = StrUpper(_Symbol);
   for(int i = 0; i < 8; i++)
     {
      if(StringFind(chartUp, fx[i]) == 0 && StringLen(chartUp) > 6 && StringLen(chartUp) <= 11)
        {
         string sf = StringSubstr(chartUp, 6);
         if(StringFind(sf, "CASH") < 0 && StringFind(sf, "SPOT") < 0) return(sf);
        }
     }
   for(int j = 0; j < ArraySize(selUp); j++)
     {
      for(int i = 0; i < 8; i++)
        {
         if(StringFind(selUp[j], fx[i]) == 0 && StringLen(selUp[j]) > 6 && StringLen(selUp[j]) <= 11)
           {
            string sf = StringSubstr(selUp[j], 6);
            if(StringFind(sf, "CASH") < 0 && StringFind(sf, "SPOT") < 0) return(sf);
           }
        }
     }
   return("");
  }

bool AllDigits(const string s)
  {
   int n = StringLen(s);
   if(n == 0) return(false);
   for(int i = 0; i < n; i++)
     { ushort c = StringGetCharacter(s, i); if(c < '0' || c > '9') return(false); }
   return(true);
  }

bool IsFuturesTag(const string tok)
  {
   if(tok == "F" || tok == "FUT" || tok == "FUTURE" || tok == "FUTURES") return(true);
   int n = StringLen(tok);
   if(n >= 5 && n <= 7 && StringFind(",JAN,FEB,MAR,APR,MAY,JUN,JUL,AUG,SEP,OCT,NOV,DEC,", "," + StringSubstr(tok, 0, 3) + ",") >= 0)
      return(AllDigits(StringSubstr(tok, 3)));
   if(n >= 2 && n <= 3 && StringFind("FGHJKMNQUVXZ", StringSubstr(tok, 0, 1)) >= 0)
      return(AllDigits(StringSubstr(tok, 1)));
   if((n == 2 || n == 4) && tok != "24" && AllDigits(tok)) return(true);
   return(false);
  }

int MatchAlias(const string up, const string aliasUp, const string suffUp)
  {
   if(suffUp != "" && up == aliasUp + suffUp) return(1150);
   string core = up;
   int lc = StringLen(core);
   if(lc > 2 && StringGetCharacter(core, 0) == '[' && StringGetCharacter(core, lc - 1) == ']')
      core = StringSubstr(core, 1, lc - 2);
   while(StringLen(core) > 0 && (StringGetCharacter(core, 0) == '#' || StringGetCharacter(core, 0) == '.'))
      core = StringSubstr(core, 1);

   string alnum = StrAlnum(core), aAlnum = StrAlnum(aliasUp);
   if(core == aliasUp || alnum == aAlnum) return(1000);

   int la = StringLen(aliasUp);
   if(StringLen(core) > la && StringSubstr(core, 0, la) == aliasUp)
     {
      string rest = StringSubstr(core, la);
      ushort r0 = StringGetCharacter(rest, 0), aLast = StringGetCharacter(aliasUp, la - 1);
      if(IsSepCh(r0))
        {
         string tok = StringSubstr(rest, 1);
         if(tok == "") return(800);
         if(suffUp != "" && rest == suffUp) return(950);
         if(StringFind(",N,O,L,US,UK,DE,PA,HK,TO,AX,NYSE,NAS,LSE,", "," + tok + ",") >= 0) return(-1);
         if(IsFuturesTag(tok)) return(400);
         if(tok == "C" || StringFind(tok, "CASH") == 0 || StringFind(tok, "SPOT") == 0 || StringFind(tok, "ROLL") == 0)
            return(850);
         if(StringLen(tok) <= 6) return(800);
         return(-1);
        }
      if(aLast >= '0' && aLast <= '9' && r0 >= '0' && r0 <= '9') return(-1);
      if(suffUp != "" && rest == suffUp) return(950);
      if(StringFind(rest, "CASH") == 0 || StringFind(rest, "SPOT") == 0 || StringFind(rest, "ROLL") == 0)
         return(850);
      if(StringFind(",USD,EUR,MINI,MICRO,PRO,RAW,STD,ECN,FT,SB,CFD,OIL,CRUDE,", "," + rest + ",") >= 0)
         return(800);
      if(StringLen(rest) == 1 && StringFind("MCRPEISABZXF", rest) >= 0 && (la >= 4 || aliasUp == "WTI"))
         return(800);
      return(-1);
     }

   int laa = StringLen(aAlnum);
   if(StringLen(alnum) > laa && StringSubstr(alnum, 0, laa) == aAlnum)
     {
      string ra = StringSubstr(alnum, laa);
      ushort aLast = StringGetCharacter(aAlnum, laa - 1), r0 = StringGetCharacter(ra, 0);
      if(aLast >= '0' && aLast <= '9' && r0 >= '0' && r0 <= '9') return(-1);
      if(ra == "CASH" || ra == "SPOT" || ra == "ROLL") return(850);
      if(StringFind(",USD,EUR,RAW,PRO,STD,MINI,MICRO,", "," + ra + ",") >= 0) return(790);
     }
   return(-1);
  }

void ResolveAllSymbols()
  {
   datetime now = TimeTradeServer();
   if(now <= 0) now = TimeCurrent();
   if(now <= 0) now = TimeGMT();

   // Read ONLY symbol names (never call SymbolInfo* on unrelated symbols - avoids syncing shares in Tester)
   int nSel = SymbolsTotal(true);
   string selUp[];
   ArrayResize(selUp, nSel);
   for(int i = 0; i < nSel; i++) selUp[i] = StrUpper(SymbolName(i, true));
   string suffUp = DetectSuffix(selUp);

   int total = SymbolsTotal(false);
   string allName[], allUp[];
   bool   allSel[], used[];
   ArrayResize(allName, total); ArrayResize(allUp, total);
   ArrayResize(allSel, total);  ArrayResize(used, total);
   ArrayInitialize(used, false);
   for(int i = 0; i < total; i++)
     {
      allName[i] = SymbolName(i, false);
      allUp[i]   = StrUpper(allName[i]);
      bool inMw = false;
      for(int j = 0; j < nSel; j++) if(selUp[j] == allUp[i]) { inMw = true; break; }
      allSel[i] = inMw;
     }

   string resolved[RB_NSYM];
   for(int k = 0; k < RB_NSYM; k++) resolved[k] = "";

   for(int pass = 0; pass < 2; pass++)
     {
      for(int k = 0; k < RB_NSYM; k++)
        {
         string baseUp = StrUpper(RB_BASE[k]);
         string ov = SymOverride(baseUp);
         if((pass == 0 && ov == "") || (pass == 1 && ov != "")) continue;

         if(ov != "")
           {
            string ovUp = StrUpper(ov);
            if(ovUp == "-" || ovUp == "OFF" || ovUp == "NONE")
              { PrintFormat("[skip] %s: skipped by user input", RB_BASE[k]); continue; }
            int idx = -1;
            for(int i = 0; i < total; i++)
               if(!used[i] && (allUp[i] == ovUp || (suffUp != "" && allUp[i] == ovUp + suffUp))) { idx = i; break; }
            if(idx >= 0 && SymbolSelect(allName[idx], true))
              { used[idx] = true; resolved[k] = allName[idx]; PrintFormat("[map]  %-7s -> %s (override)", RB_BASE[k], resolved[k]); }
            else if(SymbolSelect(ov, true))
              { resolved[k] = ov; PrintFormat("[map]  %-7s -> %s (override)", RB_BASE[k], resolved[k]); }
            else
               PrintFormat("[skip] %s: override '%s' not found at broker", RB_BASE[k], ov);
            continue;
           }

         string aliases[];
         int na = 0;
         string brkUp = StrUpper(StrTrim(RB_BROKER[k]));
         if(brkUp != "" && brkUp != baseUp) { ArrayResize(aliases, na + 1, 16); aliases[na++] = brkUp; }
         ArrayResize(aliases, na + 1, 16); aliases[na++] = baseUp;
         string csv = SymAliases(baseUp);
         if(csv != "")
           {
            string pts[];
            int np = StringSplit(csv, ',', pts);
            for(int p = 0; p < np; p++)
              {
               bool dup = false;
               for(int j = 0; j < na; j++) if(aliases[j] == pts[p]) { dup = true; break; }
               if(!dup) { ArrayResize(aliases, na + 1, 16); aliases[na++] = pts[p]; }
              }
           }

         int candIdx[], candScore[], nc = 0;
         for(int i = 0; i < total; i++)
           {
            if(used[i]) continue;
            if(baseUp == "WTI" && (StringFind(allUp[i], "BRENT") >= 0 || StringFind(allUp[i], "UKOIL") >= 0 ||
                                   StringFind(allUp[i], "XBR") >= 0 || StringFind(allUp[i], "BCO") >= 0)) continue;
            if(baseUp == "BRENT" && (StringFind(allUp[i], "WTI") >= 0 || StringFind(allUp[i], "USOIL") >= 0 ||
                                     StringFind(allUp[i], "XTI") >= 0)) continue;

            int best = -1, bestA = 99;
            for(int a = 0; a < na; a++)
              {
               int sc = MatchAlias(allUp[i], aliases[a], suffUp);
               if(sc > best || (sc == best && a < bestA)) { best = sc; bestA = a; }
              }
            if(best < 0) continue;
            int sc = best + (allSel[i] ? 100 : 0) + MathMax(0, 30 - bestA) - StringLen(allName[i]);
            ArrayResize(candIdx, nc + 1, 8); ArrayResize(candScore, nc + 1, 8);
            candIdx[nc] = i; candScore[nc] = sc; nc++;
           }

         int chosen = -1;
         while(nc > 0 && chosen < 0)
           {
            int bestPos = 0;
            for(int c = 1; c < nc; c++)
               if(candScore[c] > candScore[bestPos]) bestPos = c;
            int idx = candIdx[bestPos];
            candIdx[bestPos] = candIdx[nc - 1]; candScore[bestPos] = candScore[nc - 1]; nc--;
            if(!SymbolSelect(allName[idx], true)) continue;
            long tm = 0, ex = 0;
            bool gotTm = SymbolInfoInteger(allName[idx], SYMBOL_TRADE_MODE, tm);
            SymbolInfoInteger(allName[idx], SYMBOL_EXPIRATION_TIME, ex);
            if((gotTm && tm != SYMBOL_TRADE_MODE_FULL) || (ex > 0 && now > 0 && ex < now))
              { if(!allSel[idx]) SymbolSelect(allName[idx], false); continue; }
            chosen = idx;
           }

         if(chosen >= 0)
           {
            used[chosen] = true;
            resolved[k] = allName[chosen];
            if(allUp[chosen] != baseUp || (brkUp != "" && allUp[chosen] != brkUp))
               PrintFormat("[map]  %-7s -> %s", RB_BASE[k], resolved[k]);
           }
         else
            PrintFormat("[skip] %s: not found at broker", RB_BASE[k]);
        }
     }

   ArrayResize(g_sym, RB_NSYM); ArrayResize(g_code, RB_NSYM);
   g_n = 0;
   for(int k = 0; k < RB_NSYM; k++)
     {
      if(resolved[k] == "") continue;
      g_sym[g_n] = resolved[k]; g_code[g_n] = k; g_n++;
     }
   ArrayResize(g_sym, g_n); ArrayResize(g_code, g_n);
  }

double NormPrice(const string sym, double px)
  {
   int dg = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   double ts = SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_SIZE);
   if(ts > 0.0) px = MathRound(px / ts) * ts;
   return(NormalizeDouble(px, dg));
  }

string ModelTag()
  {
   return((InpModelMode == RB_MODEL_WEIGHTED) ? "WEIGHTED" : "BINARY");
  }

void LoadRuntimeMeta()
  {
   g_thBin     = RB_THRESHOLD;
   g_thWt      = RB_THRESHOLD_WT;
   g_oosStart  = RB_OOS_START;
   g_trainEnd  = RB_TRAIN_END;
   g_trainedAt = "";
   int h = FileOpen(RB_RUNTIME_META_FILE, FILE_READ | FILE_TXT | FILE_ANSI | FILE_SHARE_READ);
   if(h == INVALID_HANDLE) return;
   while(!FileIsEnding(h))
     {
      string line = StrTrim(FileReadString(h));
      int eq = StringFind(line, "=");
      if(eq <= 0) continue;
      string k = StrTrim(StringSubstr(line, 0, eq));
      string v = StrTrim(StringSubstr(line, eq + 1));
      if(k == "threshold"    && StringToDouble(v) > 0.0) g_thBin = StringToDouble(v);
      else if(k == "threshold_wt" && StringToDouble(v) > 0.0) g_thWt = StringToDouble(v);
      else if(k == "oos_start" && v != "") g_oosStart = StringToTime(v);
      else if(k == "train_end" && v != "") g_trainEnd = StringToTime(v);
      else if(k == "trained_at") g_trainedAt = v;
     }
   FileClose(h);
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   LoadRuntimeMeta();
   bool isWt = (InpModelMode == RB_MODEL_WEIGHTED);
   string modelFile = isWt ? (InpUseOOSModel ? RB_MODEL_FILE_WT_OOS : RB_MODEL_FILE_WT)
                           : (InpUseOOSModel ? RB_MODEL_FILE_OOS    : RB_MODEL_FILE);
#ifdef RB_EMBED_MODEL
   if(isWt)
      g_onnx = InpUseOOSModel ? OnnxCreateFromBuffer(ExtModelWTOOS, ONNX_DEFAULT)
                              : OnnxCreateFromBuffer(ExtModelWT, ONNX_DEFAULT);
   else
      g_onnx = InpUseOOSModel ? OnnxCreateFromBuffer(ExtModelOOS, ONNX_DEFAULT)
                              : OnnxCreateFromBuffer(ExtModel, ONNX_DEFAULT);
#else
   g_onnx = OnnxCreate(modelFile, ONNX_DEFAULT);
#endif
   if(g_onnx == INVALID_HANDLE)
     {
      PrintFormat("Cannot load ONNX model (error %d). Expected file: MQL5\\Files\\%s - run train.py",
                  GetLastError(), modelFile);
      return(INIT_FAILED);
     }
   ulong in_shape[]  = {1, RB_NFEAT};
   ulong out_label[] = {1};
   ulong out_prob[]  = {1, 2};
   if(!OnnxSetInputShape(g_onnx, 0, in_shape) || !OnnxSetOutputShape(g_onnx, 0, out_label) ||
      !OnnxSetOutputShape(g_onnx, 1, out_prob))
     { Print("ONNX shape setup failed, error ", GetLastError()); return(INIT_FAILED); }

   double defTh = isWt ? g_thWt : g_thBin;
   g_th = (InpThreshold > 0.0) ? InpThreshold : defTh;
   g_tp = (InpTP_R >= 0.0) ? InpTP_R : RB_TP_R;
   if(g_tp != RB_TP_R)
      PrintFormat("NOTE: TP %.2fR differs from the %.2fR the model was trained with", g_tp, (double)RB_TP_R);
   trade.SetExpertMagicNumber(InpMagic);
   trade.SetDeviationInPoints(InpDeviation);

   ResolveAllSymbols();
   ArrayResize(g_lastBar, g_n); ArrayResize(g_doneDay, g_n);
   ArrayInitialize(g_lastBar, 0); ArrayInitialize(g_doneDay, 0);
   MarkTradedToday();

   if(InpUseOOSModel)
     {
      PrintFormat("OOS MODE [%s]: loaded %s (unseen >= %s, pre-OOS trades %s)",
                  ModelTag(), modelFile, TimeToString(g_oosStart, TIME_DATE),
                  InpOOSOnlyTrades ? "BLOCKED" : "ALLOWED");
      if(!MQLInfoInteger(MQL_TESTER))
         Print("NOTE: InpUseOOSModel=true is for historical OOS backtesting; use false for live trading.");
     }
   else if(MQLInfoInteger(MQL_TESTER) && TimeTradeServer() < g_trainEnd)
     {
      PrintFormat("WARNING: Backtesting with LIVE %s model (trained through %s) is IN-SAMPLE! Set InpUseOOSModel=true for honest OOS testing (>= %s).",
                  ModelTag(), TimeToString(g_trainEnd, TIME_DATE), TimeToString(g_oosStart, TIME_DATE));
     }

   if(!TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) && !MQLInfoInteger(MQL_TESTER))
      Print("WARNING: Algo Trading is OFF - turn it on or orders will be rejected.");
   PrintFormat("LGBM RB ONNX started [%s / %s]: %d symbols, threshold %.4f, TP %.2fR, risk %.2f%%, magic %I64d, trained %s, trading %s",
               ModelTag(), InpUseOOSModel ? "OOS" : "LIVE",
               g_n, g_th, g_tp, InpRiskPercent, InpMagic,
               (g_trainedAt != "") ? g_trainedAt : TimeToString(g_trainEnd, TIME_DATE),
               InpTrade ? "ON" : "OFF (signals only)");

   if(InpParityDump)
      ParityDump();
   EventSetTimer(1);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
   if(g_onnx != INVALID_HANDLE) OnnxRelease(g_onnx);
  }

void OnTimer()
  {
   TimeExits();
   for(int i = 0; i < g_n; i++)
      ProcessSymbol(i);
  }

void OnTick() {}

//+------------------------------------------------------------------+
//| Close EA positions at 23:00, or any left from a previous day      |
//+------------------------------------------------------------------+
void TimeExits()
  {
   datetime now = TimeTradeServer();
   int nowMin = MinOfDay(now);
   datetime today = DayStart(now);
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0 || PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      string sym = PositionGetString(POSITION_SYMBOL);
      datetime opened = (datetime)PositionGetInteger(POSITION_TIME);
      if(nowMin < RB_CLOSE_TIME && opened >= today) continue;
      double profit = PositionGetDouble(POSITION_PROFIT);
      if(trade.PositionClose(ticket))
         PrintFormat("TIME EXIT %s #%I64u profit %.2f", sym, ticket, profit);
      else if(now - g_lastFailLog > 60)
        {
         PrintFormat("TIME EXIT %s #%I64u failed: %u %s - retrying", sym, ticket,
                     trade.ResultRetcode(), trade.ResultRetcodeDescription());
         g_lastFailLog = now;
        }
     }
  }

void MarkTradedToday()
  {
   datetime now = TimeTradeServer();
   datetime today = DayStart(now);
   if(!HistorySelect(today, now + 86400)) return;
   for(int d = HistoryDealsTotal() - 1; d >= 0; d--)
     {
      ulong tk = HistoryDealGetTicket(d);
      if(HistoryDealGetInteger(tk, DEAL_MAGIC) != InpMagic) continue;
      if(HistoryDealGetInteger(tk, DEAL_ENTRY) != DEAL_ENTRY_IN) continue;
      string s = HistoryDealGetString(tk, DEAL_SYMBOL);
      for(int i = 0; i < g_n; i++)
         if(g_sym[i] == s) g_doneDay[i] = today;
     }
  }

//+------------------------------------------------------------------+
//| Data + indicators (identical to strategy.add_indicators)          |
//+------------------------------------------------------------------+
int LoadBars(const string sym)
  {
   ArraySetAsSeries(g_r, false);
   int n = CopyRates(sym, PERIOD_M5, 1, InpLiveBars, g_r);   // closed bars only, oldest first
   if(n < 300) return(0);
   ArrayResize(g_ema50, n); ArrayResize(g_ema200, n); ArrayResize(g_rsi, n);
   ArrayResize(g_rsiOk, n); ArrayResize(g_tr, n);
   double a50 = 2.0 / 51.0, a200 = 2.0 / 201.0, ar = 1.0 / 14.0, up = 0, dn = 0;
   for(int i = 0; i < n; i++)
     {
      double c = g_r[i].close;
      if(i == 0)
        {
         g_ema50[0] = c; g_ema200[0] = c;
         g_tr[0] = g_r[0].high - g_r[0].low;
         g_rsi[0] = 0; g_rsiOk[0] = false;
         continue;
        }
      g_ema50[i]  = a50 * c + (1.0 - a50) * g_ema50[i - 1];
      g_ema200[i] = a200 * c + (1.0 - a200) * g_ema200[i - 1];
      double pc = g_r[i - 1].close;
      g_tr[i] = MathMax(g_r[i].high - g_r[i].low,
                        MathMax(MathAbs(g_r[i].high - pc), MathAbs(g_r[i].low - pc)));
      double d = c - pc, u = MathMax(d, 0.0), w = MathMax(-d, 0.0);
      if(i == 1) { up = u; dn = w; }
      else       { up = ar * u + (1.0 - ar) * up; dn = ar * w + (1.0 - ar) * dn; }
      g_rsiOk[i] = (dn != 0.0);
      g_rsi[i] = g_rsiOk[i] ? 100.0 - 100.0 / (1.0 + up / dn) : 0.0;
     }
   // group bars by server date (strategy.daily_stats)
   ArrayResize(g_days, 0);
   int nd = 0;
   for(int i = 0; i < n; i++)
     {
      datetime ds = DayStart(g_r[i].time);
      if(nd == 0 || g_days[nd - 1].date != ds)
        {
         ArrayResize(g_days, nd + 1, 400);
         g_days[nd].date = ds; g_days[nd].first = i; g_days[nd].last = i;
         g_days[nd].o = g_r[i].open; g_days[nd].h = g_r[i].high;
         g_days[nd].l = g_r[i].low;  g_days[nd].c = g_r[i].close;
         nd++;
        }
      else
        {
         g_days[nd - 1].last = i;
         g_days[nd - 1].h = MathMax(g_days[nd - 1].h, g_r[i].high);
         g_days[nd - 1].l = MathMin(g_days[nd - 1].l, g_r[i].low);
         g_days[nd - 1].c = g_r[i].close;
        }
     }
   // per-day 03:00-09:59 range width & tick_volume (strategy.range_history)
   int expected = (RB_RANGE_END - RB_RANGE_START) / RB_TF_MINUTES + 1;
   for(int d = 0; d < nd; d++)
     {
      int rcnt = 0;
      double rh = -DBL_MAX, rl = DBL_MAX, rtv = 0.0;
      for(int i = g_days[d].first; i <= g_days[d].last; i++)
        {
         int m = MinOfDay(g_r[i].time);
         if(m < RB_RANGE_START || m > RB_RANGE_END) continue;
         rcnt++;
         rh = MathMax(rh, g_r[i].high);
         rl = MathMin(rl, g_r[i].low);
         rtv += (double)g_r[i].tick_volume;
        }
      double rw = (rcnt > 0) ? (rh - rl) : 0.0;
      g_days[d].rOk    = (rcnt >= RB_MIN_RANGE_COVERAGE * expected && rw > 0.0);
      g_days[d].rWidth = g_days[d].rOk ? rw : 0.0;
      g_days[d].rTv    = g_days[d].rOk ? rtv : 0.0;
     }
   return(n);
  }

// d_range of day k (day 0 = first loaded day, treated as partial -> invalid)
bool DayRange(int k, double &rng) { if(k < 1) return(false); rng = g_days[k].h - g_days[k].l; return(true); }

// rolling(14, min_periods=10).mean().shift(1) of d_range
bool AtrDaily(int k, double &atr)
  {
   double s = 0; int cnt = 0;
   for(int j = k - 14; j <= k - 1; j++)
     {
      double rr;
      if(j >= 0 && DayRange(j, rr)) { s += rr; cnt++; }
     }
   if(cnt < 10) return(false);
   atr = s / cnt;
   return(true);
  }

// rolling(60, min_periods=20).mean().shift(1) of d_range
bool AtrDaily60(int k, double &atr)
  {
   double s = 0; int cnt = 0;
   for(int j = k - 60; j <= k - 1; j++)
     {
      double rr;
      if(j >= 0 && DayRange(j, rr)) { s += rr; cnt++; }
     }
   if(cnt < 20) return(false);
   atr = s / cnt;
   return(true);
  }

// rolling(20, min_periods=14).mean().shift(1) of d_close
bool DailySma20(int k, double &sma)
  {
   double s = 0; int cnt = 0;
   for(int j = k - 20; j <= k - 1; j++)
     {
      if(j >= 0) { s += g_days[j].c; cnt++; }
     }
   if(cnt < 14) return(false);
   sma = s / cnt;
   return(true);
  }

//+------------------------------------------------------------------+
//| Setup for day k. Returns 1 = setup, 0 = no breakout (yet),        |
//| -1 = day not tradable (missing data / indicator warm-up)          |
//+------------------------------------------------------------------+
int ComputeDay(int k, int code, double point, Setup &s)
  {
   double atr_d, atr_d60, sma20;
   if(k < 21 || !AtrDaily(k, atr_d) || atr_d <= 0.0) return(-1);
   if(!AtrDaily60(k, atr_d60) || atr_d60 <= 0.0 || !DailySma20(k, sma20)) return(-1);
   DayInfo pd = g_days[k - 1];
   double prevRange;
   bool prevRangeOk = DayRange(k - 1, prevRange);
   if(!prevRangeOk || !g_days[k].rOk) return(-1);

   int first = g_days[k].first, last = g_days[k].last;
   int cnt = 0, rFirst = -1, rLast = -1;
   double rh = -DBL_MAX, rl = DBL_MAX;
   for(int i = first; i <= last; i++)
     {
      int m = MinOfDay(g_r[i].time);
      if(m < RB_RANGE_START || m > RB_RANGE_END) continue;
      if(rFirst < 0) rFirst = i;
      rLast = i; cnt++;
      rh = MathMax(rh, g_r[i].high); rl = MathMin(rl, g_r[i].low);
     }
   int expected = (RB_RANGE_END - RB_RANGE_START) / RB_TF_MINUTES + 1;
   if(cnt < RB_MIN_RANGE_COVERAGE * expected) return(-1);
   double width = rh - rl;
   if(width <= 0.0) return(-1);

   int b = -1;
   for(int i = first; i <= last; i++)
     {
      int m = MinOfDay(g_r[i].time);
      if(m <= RB_RANGE_END || m >= RB_ENTRY_DEADLINE) continue;
      if(g_r[i].close > rh || g_r[i].close < rl) { b = i; break; }
     }
   if(b < 0) return(0);

   // bar-level indicators at the breakout bar (need warm-up history)
   if(b < 48) return(-1);
   double atr_m = 0;
   for(int j = b - 13; j <= b; j++) atr_m += g_tr[j];
   atr_m /= 14.0;
   if(atr_m <= 0.0 || !g_rsiOk[b]) return(-1);
   double mom12 = g_r[b].close - g_r[b - 12].close;
   double mom48 = g_r[b].close - g_r[b - 48].close;
   double ema50prev = g_ema50[b - 12];
   double lr[24], mean = 0;
   for(int j = 0; j < 24; j++)
     {
      int ix = b - 23 + j;
      lr[j] = MathLog(g_r[ix].close) - MathLog(g_r[ix - 1].close);
      mean += lr[j];
     }
   mean /= 24.0;
   double ss = 0;
   for(int j = 0; j < 24; j++) ss += (lr[j] - mean) * (lr[j] - mean);
   double vol24 = MathSqrt(ss / 23.0) * 100.0;

   MqlRates br = g_r[b];
   int dir = (br.close > rh) ? 1 : -1;
   double level = (dir == 1) ? rh : rl;
   double stop  = (dir == 1) ? rl : rh;
   double riskp = MathAbs(br.close - stop);
   if(riskp <= 0.0) return(-1);
   double rop = (g_r[rFirst].open - rl) / width;
   double rcp = (g_r[rLast].close - rl) / width;
   if(dir == -1) { rop = 1.0 - rop; rcp = 1.0 - rcp; }
   double mid = (rh + rl) / 2.0;
   double dpe = ((dir == 1) ? (br.close - pd.h) : (pd.l - br.close)) / atr_d;
   int bm = MinOfDay(br.time);

   // C4: Time-of-day RVOL (prior 14 trading days at exact same minute-of-day, min 5)
   double tvTodSum = 0.0; int tvTodCnt = 0;
   for(int j = k - 14; j <= k - 1; j++)
     {
      if(j < 0) continue;
      for(int i = g_days[j].first; i <= g_days[j].last; i++)
        {
         int m = MinOfDay(g_r[i].time);
         if(m == bm) { tvTodSum += (double)g_r[i].tick_volume; tvTodCnt++; break; }
         if(m > bm) break;
        }
     }
   if(tvTodCnt < 5 || tvTodSum <= 0.0) return(-1);
   double rvol_bar_tod = (double)br.tick_volume / (tvTodSum / tvTodCnt);

   // C4: Range volume & width vs prior 14 days (min 7 valid) + 20-day percentile rank (min 10)
   double rwSum = 0.0, rtvSum = 0.0; int rHistCnt = 0;
   for(int j = k - 14; j <= k - 1; j++)
     {
      if(j >= 0 && g_days[j].rOk) { rwSum += g_days[j].rWidth; rtvSum += g_days[j].rTv; rHistCnt++; }
     }
   if(rHistCnt < 7 || rwSum <= 0.0 || rtvSum <= 0.0) return(-1);
   double rvol_range_14   = g_days[k].rTv / (rtvSum / rHistCnt);
   double rng_width_vs_14 = width / (rwSum / rHistCnt);

   int rkTot = 0, rkLe = 0;
   for(int j = k - 19; j <= k; j++)
     {
      if(j >= 0 && g_days[j].rOk)
        {
         rkTot++;
         if(g_days[j].rWidth <= width) rkLe++;
        }
     }
   if(rkTot < 10) return(-1);
   double rng_pct_rank_20 = (double)rkLe / rkTot;

   // C4: Inside previous day, intraday VWAP distance, breakout adverse wick, HTF regime
   double inside_prev_day = (rl >= pd.l && rh <= pd.h) ? 1.0 : 0.0;
   double cumPv = 0.0, cumTv = 0.0;
   for(int i = first; i <= b; i++)
     {
      double tv = (double)g_r[i].tick_volume;
      cumPv += ((g_r[i].high + g_r[i].low + g_r[i].close) / 3.0) * tv;
      cumTv += tv;
     }
   if(cumTv <= 0.0) return(-1);
   double vwap_dist_dir = (br.close - (cumPv / cumTv)) / atr_m * dir;
   double bar_hl = br.high - br.low;
   double brk_wick_reject = (bar_hl > 0.0) ? (((dir == 1) ? (br.high - br.close) : (br.close - br.low)) / bar_hl) : 0.0;
   double own_vol_regime = atr_d / atr_d60;
   double htf_trend_20d  = (g_days[k - 1].c - g_days[k - 21].c) / atr_d * dir;
   double htf_above_ma20 = (pd.c - sma20) / atr_d * dir;

   s.time = br.time; s.dir = dir; s.rh = rh; s.rl = rl;
   s.f[0]  = RB_ASSET[code];
   s.f[1]  = dir;
   s.f[2]  = width / atr_d;
   s.f[3]  = width / mid * 100.0;
   s.f[4]  = riskp / atr_d;
   s.f[5]  = (br.close - level) * dir / width;
   s.f[6]  = (br.close - br.open) * dir / width;
   s.f[7]  = (br.high - br.low) / atr_m;
   s.f[8]  = bm - (RB_RANGE_END + 1);
   s.f[9]  = RB_CLOSE_TIME - bm;
   s.f[10] = PandasDow(br.time);
   s.f[11] = (g_rsi[b] - 50.0) * dir;
   s.f[12] = mom12 / atr_m * dir;
   s.f[13] = mom48 / atr_m * dir;
   s.f[14] = (br.close - g_ema50[b]) / atr_m * dir;
   s.f[15] = (br.close - g_ema200[b]) / atr_m * dir;
   s.f[16] = (g_ema50[b] - ema50prev) / atr_m * dir;
   s.f[17] = vol24;
   s.f[18] = (pd.c - pd.o) / atr_d * dir;
   s.f[19] = prevRange / atr_d;
   s.f[20] = (mid - pd.c) / atr_d * dir;
   s.f[21] = dpe;
   s.f[22] = rop;
   s.f[23] = rcp;
   s.f[24] = br.spread * point / riskp;
   s.f[25] = rvol_bar_tod;
   s.f[26] = rvol_range_14;
   s.f[27] = rng_width_vs_14;
   s.f[28] = rng_pct_rank_20;
   s.f[29] = inside_prev_day;
   s.f[30] = vwap_dist_dir;
   s.f[31] = brk_wick_reject;
   s.f[32] = own_vol_regime;
   s.f[33] = htf_trend_20d;
   s.f[34] = htf_above_ma20;
   for(int j = 0; j < RB_NFEAT; j++)
      if(!Ok(s.f[j])) return(-1);
   return(1);
  }

//+------------------------------------------------------------------+
double Predict(const Setup &s)
  {
   matrixf x(1, RB_NFEAT);
   for(int j = 0; j < RB_NFEAT; j++) x[0][j] = (float)s.f[j];
   long  label[1];
   matrixf prob(1, 2);
   if(!OnnxRun(g_onnx, ONNX_NO_CONVERSION, x, label, prob))
     { Print("OnnxRun failed, error ", GetLastError()); return(-1.0); }
   return((double)prob[0][1]);
  }

//+------------------------------------------------------------------+
void ProcessSymbol(int i)
  {
   string sym = g_sym[i];
   datetime t0 = iTime(sym, PERIOD_M5, 0);
   if(t0 == 0 || t0 == g_lastBar[i]) return;
   datetime t1 = iTime(sym, PERIOD_M5, 1);              // the bar that just closed
   if(t1 == 0) return;
   datetime day = DayStart(t1);
   if(InpUseOOSModel && InpOOSOnlyTrades && t1 < g_oosStart)
     { g_lastBar[i] = t0; g_doneDay[i] = day; return; }
   int m1 = MinOfDay(t1);
   if(g_doneDay[i] == day || m1 <= RB_RANGE_END)        // done today / range still forming
     { g_lastBar[i] = t0; return; }
   if(m1 >= RB_ENTRY_DEADLINE) { g_lastBar[i] = t0; g_doneDay[i] = day; return; }

   int n = LoadBars(sym);
   if(n == 0 || g_r[n - 1].time != t1) return;          // history not synced yet -> retry next second
   g_lastBar[i] = t0;
   int k = ArraySize(g_days) - 1;
   if(g_days[k].date != day) return;
   Setup s;
   int code = g_code[i];
   int st = ComputeDay(k, code, SymbolInfoDouble(sym, SYMBOL_POINT), s);
   if(st == 0) return;                                  // no breakout yet
   g_doneDay[i] = day;                                  // one decision per symbol per day
   if(st < 0) { PrintFormat("%s: day not tradable (missing data/warm-up)", RB_BASE[code]); return; }
   if(s.time != t1)
     { PrintFormat("%s: breakout at %s already passed - skip", RB_BASE[code], TimeToString(s.time)); return; }

   double p = Predict(s);
   Decide(i, s, p);
  }

//+------------------------------------------------------------------+
int OpenEAPositions(const string sym, bool &hasSym)
  {
   int c = 0; hasSym = false;
   for(int j = PositionsTotal() - 1; j >= 0; j--)
     {
      ulong tk = PositionGetTicket(j);
      if(tk == 0 || PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      c++;
      if(PositionGetString(POSITION_SYMBOL) == sym) hasSym = true;
     }
   return(c);
  }

double CalcLots(const string sym, ENUM_ORDER_TYPE type, double entry, double sl, double riskMoney)
  {
   double loss = 0;
   if(!OrderCalcProfit(type, sym, 1.0, entry, sl, loss) || loss >= 0)
     {
      double tv = SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_VALUE);
      double ts = SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_SIZE);
      if(tv <= 0 || ts <= 0) return(0);
      loss = -MathAbs(entry - sl) / ts * tv;
     }
   double perLot = MathAbs(loss);
   if(perLot <= 0) return(0);
   double step = SymbolInfoDouble(sym, SYMBOL_VOLUME_STEP);
   double vmin = SymbolInfoDouble(sym, SYMBOL_VOLUME_MIN);
   double vmax = SymbolInfoDouble(sym, SYMBOL_VOLUME_MAX);
   if(step <= 0) step = 0.01;
   double lots = MathFloor(riskMoney / perLot / step) * step;
   if(lots < vmin)
     {
      if(!InpAllowMinLotOverRisk) return(0);
      lots = vmin;
     }
   lots = MathMin(lots, vmax);
   int digits = (int)MathMax(0, MathCeil(-MathLog10(step) - FTOL));
   return(NormalizeDouble(lots, digits));
  }

void Decide(int i, const Setup &s, double p)
  {
   string sym = g_sym[i];
   string base = RB_BASE[g_code[i]];
   string side = (s.dir == 1) ? "BUY" : "SELL";
   double sl = (s.dir == 1) ? s.rl : s.rh;
   double ask = SymbolInfoDouble(sym, SYMBOL_ASK), bid = SymbolInfoDouble(sym, SYMBOL_BID);
   double entry = (s.dir == 1) ? ask : bid;
   double riskDist = (entry - sl) * s.dir;
   double point = SymbolInfoDouble(sym, SYMBOL_POINT);
   double stopsLvl = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL) * point;
   bool hasSym;
   int nOpen = OpenEAPositions(sym, hasSym);
   string decision = "SKIP", note = "";

   if(p < 0)                                note = "inference error";
   else if(p < g_th)                        note = StringFormat("p %.3f < %.4f", p, g_th);
   else if(!InpTrade)                       { decision = "SIGNAL"; note = "trading disabled"; }
   else if(hasSym)                          note = "position already open";
   else if(nOpen >= InpMaxOpenTrades)        note = "max open trades";
   else if(riskDist <= 0 || riskDist <= stopsLvl || (g_tp > 0 && g_tp * riskDist <= stopsLvl))
      note = "stop/target too close or price back inside range";
   else if((ask - bid) / riskDist > InpMaxSpreadToRisk)
      note = StringFormat("spread %.1f%% of risk", 100.0 * (ask - bid) / riskDist);
   else
     {
      ENUM_ORDER_TYPE ot = (s.dir == 1) ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
      double lots = CalcLots(sym, ot, entry, sl, AccountInfoDouble(ACCOUNT_EQUITY) * InpRiskPercent / 100.0);
      if(lots <= 0) note = "lot below broker minimum for this risk";
      else
        {
         trade.SetTypeFillingBySymbol(sym);
         int dg = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
         string cm = (InpModelMode == RB_MODEL_WEIGHTED) ? StringFormat("LGBM RB WT p%.2f", p)
                                                         : StringFormat("LGBM RB p%.2f", p);
         double slNorm = NormPrice(sym, sl);
         double tp = (g_tp > 0) ? NormPrice(sym, entry + s.dir * g_tp * riskDist) : 0.0;
         bool ok = (s.dir == 1) ? trade.Buy(lots, sym, 0, slNorm, tp, cm)
                                : trade.Sell(lots, sym, 0, slNorm, tp, cm);
         if(ok && (trade.ResultRetcode() == TRADE_RETCODE_DONE || trade.ResultRetcode() == TRADE_RETCODE_PLACED))
           { decision = side; note = StringFormat("%.2f lots @ %s SL %s TP %s", lots,
                                    DoubleToString(trade.ResultPrice(), dg), DoubleToString(slNorm, dg),
                                    tp > 0 ? DoubleToString(tp, dg) : "-"); }
         else
           { decision = "ERROR"; note = StringFormat("order failed %u %s", trade.ResultRetcode(),
                                                     trade.ResultRetcodeDescription()); }
        }
     }
   PrintFormat("%-7s %s breakout %s p=%.3f -> %s %s", base, side, TimeToString(s.time, TIME_MINUTES),
               p, decision, note);
   if(InpLogFeatures)
      LogRow("LGBM_RB\\signals.csv", base, s, p, decision + " " + note);
  }

//+------------------------------------------------------------------+
void LogRow(const string file, const string base, const Setup &s, double p, const string note)
  {
   int h = FileOpen(file, FILE_READ | FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_SHARE_READ);
   if(h == INVALID_HANDLE) { Print("cannot open ", file, " error ", GetLastError()); return; }
   if(FileSize(h) == 0)
     {
      string hdr = "sym,time,p,note";
      for(int j = 0; j < RB_NFEAT; j++) hdr += "," + RB_FEAT_NAMES[j];
      FileWriteString(h, hdr + "\r\n");
     }
   FileSeek(h, 0, SEEK_END);
   string row = base + "," + TimeToString(s.time, TIME_DATE | TIME_MINUTES) + "," +
                DoubleToString(p, 6) + "," + note;
   for(int j = 0; j < RB_NFEAT; j++) row += "," + DoubleToString(s.f[j], 10);
   FileWriteString(h, row + "\r\n");
   FileClose(h);
  }

void ParityDump()
  {
   string file = "LGBM_RB\\parity_features.csv";
   FileDelete(file);
   int total = 0;
   for(int i = 0; i < g_n; i++)
     {
      int n = 0;
      for(int a = 0; a < 10 && n == 0; a++) { n = LoadBars(g_sym[i]); if(n == 0) Sleep(500); }
      if(n == 0) { PrintFormat("Parity dump: no history for %s", g_sym[i]); continue; }
      double point = SymbolInfoDouble(g_sym[i], SYMBOL_POINT);
      for(int k = 1; k < ArraySize(g_days); k++)
        {
         Setup s;
         if(ComputeDay(k, g_code[i], point, s) != 1) continue;
         LogRow(file, RB_BASE[g_code[i]], s, Predict(s), "parity");
         total++;
        }
     }
   PrintFormat("Parity dump: %d setups written to MQL5\\Files\\%s", total, file);
  }
//+------------------------------------------------------------------+
