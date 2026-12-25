//+------------------------------------------------------------------+
//| RangeBreakoutGuard.mq5                                           |
//| Safety net for the Python LGBM range-breakout bot:               |
//| closes every position with the bot's magic number at the daily   |
//| close time (server time), even if the Python script has stopped. |
//| Attach to ANY one chart, with Algo Trading enabled.              |
//+------------------------------------------------------------------+
#property copyright "LGBM Range Breakout"
#property version   "1.00"

#include <Trade\Trade.mqh>

input long InpMagic     = 20261026;   // must match MAGIC in config.py
input int  InpCloseHour = 23;         // server time
input int  InpCloseMin  = 0;

CTrade   trade;
datetime lastFailLog = 0;

int OnInit()
  {
   trade.SetExpertMagicNumber(InpMagic);
   EventSetTimer(5);
   PrintFormat("Guard active: closing magic %I64d positions at %02d:%02d server time",
               InpMagic, InpCloseHour, InpCloseMin);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { EventKillTimer(); }
void OnTimer()                  { CheckClose(); }
void OnTick()                   { CheckClose(); }

void CheckClose()
  {
   datetime now = TimeTradeServer();
   MqlDateTime t;
   TimeToStruct(now, t);
   int nowMin = t.hour * 60 + t.min;
   datetime dayStart = (datetime)((long)now - ((long)now % 86400));

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0)
         continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic)
         continue;
      string   sym    = PositionGetString(POSITION_SYMBOL);
      datetime opened = (datetime)PositionGetInteger(POSITION_TIME);
      bool expired = (nowMin >= InpCloseHour * 60 + InpCloseMin) || (opened < dayStart);
      if(!expired)
         continue;
      if(trade.PositionClose(ticket))
         PrintFormat("Guard: closed %s #%I64u (time exit)", sym, ticket);
      else if(now - lastFailLog > 60)
        {
         PrintFormat("Guard: close %s #%I64u failed, retcode %u (%s) - will retry",
                     sym, ticket, trade.ResultRetcode(), trade.ResultRetcodeDescription());
         lastFailLog = now;
        }
     }
  }
//+------------------------------------------------------------------+
