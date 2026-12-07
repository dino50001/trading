"""
AI paper-trading bot - "Core + AI picks" version.

How the money is split:
  CORE (65%)     Plain code, no AI. SPY, QQQ, gold, bonds and two steady sectors.
                 Trend rule: each one is only held while it's above its 200-day average.
                 If it falls 2% below, that slice goes to cash. This is the crash protection.
  AI PICKS (35%) The AI team picks individual stocks:
                 Researchers (cheap model) -> Risk Manager -> Portfolio Manager (smart model)
                 -> hard rules in code. Max 7% per stock, only buys stocks in an uptrend, and
                 no new buys while the whole market is below its 200-day average.
                 Every stock gets a real 10% trailing stop order at Alpaca.

When it runs (Cloudflare starts it every hour while the market is open):
  - Once a day (first run after 10:30am ET): AI decision + core rebalance.
  - Every other hour: quick safety check in code only (stops, leftovers). No AI = no cost.

PAPER TRADING ONLY (fake money). Set MOCK=1 to test with fake data and no API keys.
"""

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

# ============================================================
#  SETTINGS - edit these
# ============================================================
# Core: % of the account per ETF (code-run, trend rule). Adds up to 65%.
CORE = {"SPY": 0.25, "QQQ": 0.10, "GLD": 0.10, "TLT": 0.10, "XLV": 0.05, "XLP": 0.05}
AI_SLEEVE_PCT = 0.35          # the AI can use up to 35% of the account for stock picks

# Stocks the AI may pick from (not just tech on purpose)
WATCHLIST = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "AMD",
             "JPM", "V", "LLY", "COST", "XOM"]

RESEARCH_MODEL = os.getenv("RESEARCH_MODEL", "claude-haiku-5-5")   # researchers (cheap)
MANAGER_MODEL = os.getenv("MANAGER_MODEL", "claude-sonnet-5-5")    # risk + portfolio manager

MAX_STOCK_PCT = 0.07          # max 7% of the account in any one stock
TRAIL_PCT = 10.0              # trailing stop: sell if a stock drops 10% from its high
TREND_DAYS = 200              # the trend rule uses the 200-day average
TREND_EXIT_BUFFER = 0.02      # must fall 2% below the average to exit (stops flip-flopping)
CORE_BAND = 0.15              # only rebalance a core slice if it's off by more than 15%
MAX_AI_TRADES = 4             # max AI orders per day
CASH_RESERVE_PCT = 0.03       # always keep 3% cash
MIN_ORDER_USD = 50            # ignore tiny orders
AI_RUN_AFTER_ET = (10, 30)    # daily AI decision happens on the first run after 10:30am ET
AI_TRIES_PER_DAY = 2          # if the AI errors, retry once on the next hourly run
BENCHMARK = "SPY"
SECTORS = {"XLK": "tech", "XLF": "financials", "XLE": "energy", "XLV": "healthcare",
           "XLY": "consumer discretionary", "XLP": "consumer staples", "XLI": "industrials",
           "XLU": "utilities", "GLD": "gold", "TLT": "long-term bonds"}
MEMORY_RUNS = 5               # how many past AI decisions the managers remember
VERSION = 2                   # strategy version (journal entries from v1 aren't fed to the AI)

ET = ZoneInfo("America/New_York")
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")
MOCK = os.getenv("MOCK") == "1"
# ============================================================


def log(msg):
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


def is_core(t):
    return t in CORE


# ---------------------------------------------------------------- data store
def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f:
            return json.load(f)
    return {"start_equity": None, "equity_history": [], "trades": [], "positions": [],
            "last_run": None, "tokens": {"input": 0, "output": 0}, "runs": 0,
            "journal": [], "last_views": {}}


def save_data(data):
    data["trades"] = data["trades"][-500:]
    data["journal"] = data.get("journal", [])[-60:]
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)


# ---------------------------------------------------------------- indicators
def rsi(closes, period=14):
    if len(closes) <= period:
        return None
    gains, losses = [], []
    for a, b in zip(closes[-period - 1:-1], closes[-period:]):
        d = b - a
        gains.append(max(d, 0))
        losses.append(max(-d, 0))
    avg_l = sum(losses) / period
    if avg_l == 0:
        return 100.0
    rs = (sum(gains) / period) / avg_l
    return round(100 - 100 / (1 + rs), 1)


def pct(a, b):
    return round((a / b - 1) * 100, 2) if b else None


def stats_from_closes(closes):
    if len(closes) < 2:
        return {}
    last = closes[-1]
    rets = [closes[i] / closes[i - 1] - 1 for i in range(max(1, len(closes) - 20), len(closes))]
    mean = sum(rets) / len(rets)
    vol = (sum((r - mean) ** 2 for r in rets) / len(rets)) ** 0.5 * (252 ** 0.5) * 100
    sma = lambda n: round(sum(closes[-n:]) / n, 2) if len(closes) >= n else None
    return {
        "price": round(last, 2),
        "change_1d_pct": pct(last, closes[-2]),
        "change_5d_pct": pct(last, closes[-6]) if len(closes) > 5 else None,
        "change_20d_pct": pct(last, closes[-21]) if len(closes) > 20 else None,
        "change_60d_pct": pct(last, closes[-61]) if len(closes) > 60 else None,
        "sma20": sma(20),
        "sma50": sma(50),
        "sma200": sma(200),
        "rsi14": rsi(closes),
        "volatility_20d_annual_pct": round(vol, 1),
        "high_100d": round(max(closes[-100:]), 2),
        "low_100d": round(min(closes[-100:]), 2),
        "high_1y": round(max(closes[-252:]), 2),
    }


def trend_state(closes, prev_on):
    """Trend rule: on above the 200-day average, off 2% below it, no change in between."""
    if len(closes) < TREND_DAYS:
        return (True if prev_on is None else prev_on), None
    sma = sum(closes[-TREND_DAYS:]) / TREND_DAYS
    price = closes[-1]
    if price > sma:
        on = True
    elif price < sma * (1 - TREND_EXIT_BUFFER):
        on = False
    else:
        on = prev_on if prev_on is not None else price >= sma
    return on, round(sma, 2)


# ---------------------------------------------------------------- extra market info
def earnings_dates(tickers):
    """Next earnings date per stock (from Yahoo Finance). ETFs have none."""
    out = {}
    try:
        import yfinance as yf
    except Exception:
        return out
    today = datetime.now(timezone.utc).date()
    for t in tickers:
        try:
            cal = yf.Ticker(t).calendar or {}
            dates = cal.get("Earnings Date") or []
            nxt = min((d for d in dates if d >= today), default=None)
            if nxt:
                out[t] = {"date": str(nxt), "days_until": (nxt - today).days}
        except Exception:
            pass
    return out


def vix_level():
    """VIX 'fear index' (from Yahoo Finance). ~12-15 calm, 20+ nervous, 30+ panic."""
    try:
        import yfinance as yf
        h = yf.Ticker("^VIX").history(period="1mo")["Close"]
        return {"vix": round(float(h.iloc[-1]), 2), "vix_1mo_ago": round(float(h.iloc[0]), 2)}
    except Exception:
        return {}


def market_context(closes):
    """How each sector is doing, plus the VIX."""
    sectors = {}
    for etf, name in SECTORS.items():
        c = closes.get(etf, [])
        if len(c) > 21:
            sectors[f"{etf} ({name})"] = {"5d_pct": pct(c[-1], c[-6]), "20d_pct": pct(c[-1], c[-21]),
                                          "above_50d_avg": c[-1] > sum(c[-50:]) / min(50, len(c))}
    ctx = {"sectors": sectors}
    ctx.update(vix_level())
    return ctx


# ---------------------------------------------------------------- broker (Alpaca)
class Broker:
    def __init__(self):
        from alpaca.trading.client import TradingClient
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.historical.news import NewsClient
        key, secret = os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"]
        # paper=True is hard-coded on purpose. This bot never touches real money.
        self.trading = TradingClient(key, secret, paper=True)
        self.data = StockHistoricalDataClient(key, secret)
        self.news_client = NewsClient(key, secret)

    def market_open(self):
        return self.trading.get_clock().is_open

    def portfolio_history(self):
        """Account value over time, straight from Alpaca (for the dashboard chart)."""
        from alpaca.trading.requests import GetPortfolioHistoryRequest
        out = {}
        for key, period, tf in (("1D", "1D", "5Min"), ("1W", "1W", "1H"), ("1M", "1M", "1D"), ("ALL", "1A", "1D")):
            try:
                h = self.trading.get_portfolio_history(GetPortfolioHistoryRequest(period=period, timeframe=tf))
                out[key] = [[int(t), round(float(e), 2)] for t, e in zip(h.timestamp, h.equity) if e]
            except Exception as e:
                log(f"history {key} failed: {e}")
        return out

    def account(self):
        a = self.trading.get_account()
        return {"equity": float(a.equity), "cash": float(a.cash),
                "buying_power": float(a.buying_power)}

    def positions(self):
        out = []
        for p in self.trading.get_all_positions():
            out.append({"ticker": p.symbol, "qty": float(p.qty),
                        "market_value": float(p.market_value),
                        "avg_entry": float(p.avg_entry_price),
                        "unrealized_pl": float(p.unrealized_pl),
                        "unrealized_pl_pct": round(float(p.unrealized_plpc) * 100, 2)})
        return out

    def open_orders(self):
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus
        val = lambda x: str(getattr(x, "value", x) or "")
        num = lambda x: float(x) if x not in (None, "") else None
        out = []
        for o in self.trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)):
            out.append({"id": str(o.id), "ticker": o.symbol, "side": val(o.side),
                        "type": val(o.type or o.order_type), "qty": num(o.qty) or 0.0,
                        "stop_price": num(o.stop_price), "hwm": num(o.hwm),
                        "trail_percent": num(o.trail_percent)})
        return out

    def cancel(self, ids):
        for oid in ids:
            try:
                self.trading.cancel_order_by_id(oid)
            except Exception as e:
                log(f"cancel {oid} failed: {e}")
        # wait until they're really gone, so the shares are free to sell
        for _ in range(16):
            if not any(o["id"] in ids for o in self.open_orders()):
                return
            time.sleep(0.5)

    def closes(self, tickers):
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
        from alpaca.data.enums import DataFeed
        req = StockBarsRequest(symbol_or_symbols=tickers, timeframe=TimeFrame.Day,
                               start=datetime.now(timezone.utc) - timedelta(days=380),
                               feed=DataFeed.IEX)
        bars = self.data.get_stock_bars(req)
        return {t: [b.close for b in bars.data.get(t, [])] for t in tickers}

    def news(self, tickers):
        from alpaca.data.requests import NewsRequest
        out = {t: [] for t in tickers}
        try:
            req = NewsRequest(symbols=",".join(tickers), limit=50,
                              start=datetime.now(timezone.utc) - timedelta(days=3))
            ns = self.news_client.get_news(req)
            items = ns.data.get("news", []) if hasattr(ns, "data") else []
            for n in items:
                for s in n.symbols:
                    if s in out and len(out[s]) < 6:
                        out[s].append(n.headline)
        except Exception as e:
            log(f"news failed (continuing without it): {e}")
        return out

    def buy_usd(self, ticker, usd):
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        o = self.trading.submit_order(MarketOrderRequest(
            symbol=ticker, notional=round(usd, 2), side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
        return str(getattr(o.status, "value", o.status))

    def buy_shares(self, ticker, qty):
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        o = self.trading.submit_order(MarketOrderRequest(
            symbol=ticker, qty=int(qty), side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
        return str(getattr(o.status, "value", o.status))

    def sell(self, ticker, percent):
        from alpaca.trading.requests import ClosePositionRequest
        o = self.trading.close_position(ticker, ClosePositionRequest(percentage=str(round(percent, 2))))
        return str(getattr(getattr(o, "status", None), "value", getattr(o, "status", "submitted")))

    def trailing_stop(self, ticker, qty, trail_pct):
        from alpaca.trading.requests import TrailingStopOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        o = self.trading.submit_order(TrailingStopOrderRequest(
            symbol=ticker, qty=int(qty), side=OrderSide.SELL, time_in_force=TimeInForce.GTC,
            trail_percent=trail_pct))
        return str(getattr(o.status, "value", o.status))

    def settle(self):
        time.sleep(4)   # give market orders a moment to fill


class MockBroker:
    """Fake broker for testing without keys. Keeps track of cash, positions and orders.
    MOCK_SCENARIO=riskoff makes the market fall below its 200-day average."""
    def __init__(self):
        import random
        import zlib
        self.random, self.zlib = random, zlib
        self.scenario = os.getenv("MOCK_SCENARIO", "normal")
        self._series = {}
        self.cash = 23000.0
        self.orders, self.n = [], 0
        start = {"SPY": 20000, "QQQ": 12000, "AMZN": 10500, "AAPL": 9000, "MSFT": 9000,
                 "META": 8500, "GOOGL": 8000}
        self.pos = {}
        for t, v in start.items():
            px = self.price(t)
            entry = px * (1.15 if t == "META" else 0.97)   # META is down ~13% (tests the safety rule)
            self.pos[t] = {"qty": round(v / px, 4), "avg": entry}

    def series(self, t):
        if t not in self._series:
            r = self.random.Random(self.zlib.crc32(t.encode()))
            p, out = 100 + r.random() * 400, []
            down = (self.scenario == "riskoff" and t not in ("GLD", "TLT")) or t == "TLT"
            for i in range(260):
                drift = -0.004 if (down and i > 200) else 0.0012
                p *= 1 + r.gauss(drift, 0.012)
                out.append(round(p, 2))
            self._series[t] = out
        return self._series[t]

    def price(self, t): return self.series(t)[-1]
    def market_open(self): return True
    def portfolio_history(self):
        now = int(time.time())
        return {"1D": [[now - i * 300, 100000 + (i % 7) * 15] for i in range(60, 0, -1)]}

    def account(self):
        eq = self.cash + sum(p["qty"] * self.price(t) for t, p in self.pos.items())
        return {"equity": round(eq, 2), "cash": round(self.cash, 2), "buying_power": round(self.cash, 2)}

    def positions(self):
        out = []
        for t, p in self.pos.items():
            px = self.price(t)
            out.append({"ticker": t, "qty": round(p["qty"], 4), "market_value": round(p["qty"] * px, 2),
                        "avg_entry": round(p["avg"], 2), "unrealized_pl": round(p["qty"] * (px - p["avg"]), 2),
                        "unrealized_pl_pct": round((px / p["avg"] - 1) * 100, 2)})
        return out

    def open_orders(self): return [dict(o) for o in self.orders]
    def cancel(self, ids): self.orders = [o for o in self.orders if o["id"] not in ids]
    def closes(self, tickers): return {t: self.series(t) for t in tickers}
    def news(self, tickers): return {t: [f"{t} sample headline {i}" for i in range(2)] for t in tickers}

    def _held_for_orders(self, t):
        return sum(o["qty"] for o in self.orders if o["ticker"] == t and o["side"] == "sell")

    def buy_usd(self, t, usd):
        if usd > self.cash + 0.01: raise RuntimeError("insufficient cash")
        px = self.price(t); p = self.pos.setdefault(t, {"qty": 0.0, "avg": px})
        p["avg"] = (p["qty"] * p["avg"] + usd) / (p["qty"] + usd / px); p["qty"] += usd / px
        self.cash -= usd
        return "filled"

    def buy_shares(self, t, qty): return self.buy_usd(t, qty * self.price(t))

    def sell(self, t, percent):
        if t not in self.pos: raise RuntimeError("no position")
        if self._held_for_orders(t): raise RuntimeError("insufficient qty available (held for orders)")
        q = self.pos[t]["qty"] * percent / 100
        self.cash += q * self.price(t); self.pos[t]["qty"] -= q
        if self.pos[t]["qty"] < 1e-6: del self.pos[t]
        return "filled"

    def trailing_stop(self, t, qty, trail_pct):
        if qty + self._held_for_orders(t) > self.pos.get(t, {}).get("qty", 0) + 1e-9:
            raise RuntimeError("insufficient qty available")
        self.n += 1
        px = self.price(t)
        self.orders.append({"id": f"m{self.n}", "ticker": t, "side": "sell", "type": "trailing_stop",
                            "qty": float(qty), "stop_price": round(px * (1 - trail_pct / 100), 2),
                            "hwm": px, "trail_percent": trail_pct})
        return "new"

    def settle(self): pass


# ---------------------------------------------------------------- AI agents
class Agents:
    def __init__(self, data):
        self.data = data
        if not MOCK:
            import anthropic
            self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    def _call(self, model, system, prompt, tool, max_tokens=1500):
        """Ask the model to answer through a tool so we get clean JSON.
        (Newer models don't allow *forcing* a tool, so we ask nicely and
        fall back to reading JSON out of the text if needed.)"""
        if MOCK:
            return self._mock(tool["name"], prompt)
        system = (system + f"\n\nAlways give your final answer by calling the `{tool['name']}` "
                  "tool exactly once. Do not answer in plain text.")
        resp = self.client.messages.create(
            model=model, max_tokens=max(max_tokens, 4000), system=system,
            tools=[tool], tool_choice={"type": "auto"},
            messages=[{"role": "user", "content": prompt}])
        self.data["tokens"]["input"] += resp.usage.input_tokens
        self.data["tokens"]["output"] += resp.usage.output_tokens
        text = ""
        for block in resp.content:
            if block.type == "tool_use":
                return block.input
            if block.type == "text":
                text += block.text
        # fallback: model wrote JSON as text instead of calling the tool
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except ValueError:
                pass
        raise RuntimeError(f"model did not return a tool call (stop: {resp.stop_reason}): {text[:200]}")

    # --- Researcher: one per stock
    def research(self, ticker, stats, headlines, earnings=None, prev_view=None, market=None):
        tool = {"name": "report", "description": "Submit your research report.",
                "input_schema": {"type": "object", "properties": {
                    "signal": {"type": "string", "enum": ["bullish", "neutral", "bearish"]},
                    "confidence": {"type": "number", "description": "0 to 1"},
                    "thesis": {"type": "string", "description": "2-3 sentences"},
                    "key_risk": {"type": "string", "description": "1 sentence"}},
                    "required": ["signal", "confidence", "thesis", "key_risk"]}}
        system = ("You are an equity research analyst at a small trading desk. Be skeptical and "
                  "concrete. Base your view only on the data given. Neutral is a fine answer, and "
                  "most stocks on most days should be neutral.")
        prompt = (f"Ticker: {ticker}\nPrice stats (daily bars): {json.dumps(stats)}\n"
                  f"Recent headlines: {json.dumps(headlines)}\n"
                  f"Next earnings: {json.dumps(earnings) if earnings else 'none in calendar'}\n"
                  f"Market context: {json.dumps(market or {})}\n"
                  f"Your previous view on {ticker}: {json.dumps(prev_view) if prev_view else 'none yet'}\n\n"
                  "Give your view for the next 1-3 months. Trend matters: a stock below its 200-day "
                  "average is in a downtrend and the desk won't buy it. If you had a previous view, "
                  "only change it if something material changed (price broke a level, news, earnings) "
                  "and say what changed. Earnings within ~5 days means a big move either way: factor "
                  "that into confidence.")
        out = self._call(RESEARCH_MODEL, system, prompt, tool, 600)
        out["ticker"] = ticker
        return out

    # --- Risk Manager
    def risk(self, account, positions, reports, sleeve, regime, market=None, journal=None, earnings=None):
        tool = {"name": "risk_review", "description": "Submit risk review.",
                "input_schema": {"type": "object", "properties": {
                    "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                    "max_new_buys_usd": {"type": "number",
                                         "description": "Total $ of new stock buying allowed today"},
                    "avoid_tickers": {"type": "array", "items": {"type": "string"}},
                    "notes": {"type": "string"}},
                    "required": ["risk_level", "max_new_buys_usd", "avoid_tickers", "notes"]}}
        system = ("You are the risk manager for the stock-picking part of the account (the 'AI "
                  f"sleeve', max {AI_SLEEVE_PCT:.0%} of the account). The rest (core ETFs: "
                  f"{', '.join(CORE)}) is run by code with a 200-day trend rule; it's not your job "
                  f"but it's in the positions list. Every stock automatically gets a {TRAIL_PCT:.0f}% "
                  "trailing stop. Hard limits already enforced in code: max "
                  f"{MAX_STOCK_PCT:.0%} per stock, no new buys while SPY is below its 200-day "
                  "average, no buying stocks below their own 200-day average, max "
                  f"{MAX_AI_TRADES} trades per day. Your job: watch concentration (most tech stocks "
                  "move together), earnings risk, and overtrading. Allow buying when there are good "
                  "setups and room in the sleeve; 0 is fine when there aren't. Only put a ticker on "
                  "avoid_tickers for a real red flag.")
        prompt = (f"Account: {json.dumps(account)}\nPositions: {json.dumps(positions)}\n"
                  f"AI sleeve: {json.dumps(sleeve)}\nMarket trend: {json.dumps(regime)}\n"
                  f"Analyst reports: {json.dumps(reports)}\n"
                  f"Market context (sectors, VIX): {json.dumps(market or {})}\n"
                  f"Upcoming earnings: {json.dumps(earnings or {})}\n"
                  f"Your desk's recent days (oldest first): {json.dumps(journal or [])}\n\n"
                  "Set limits for today. Be consistent with recent days unless conditions changed.")
        return self._call(MANAGER_MODEL, system, prompt, tool, 800)

    # --- Portfolio Manager (final say)
    def decide(self, account, positions, reports, risk, recent_trades, sleeve, regime,
               market=None, journal=None, earnings=None):
        tool = {"name": "decide", "description": "Submit today's orders.",
                "input_schema": {"type": "object", "properties": {
                    "orders": {"type": "array", "items": {"type": "object", "properties": {
                        "action": {"type": "string", "enum": ["buy", "sell"]},
                        "ticker": {"type": "string"},
                        "amount_usd": {"type": "number", "description": "for buys"},
                        "sell_percent": {"type": "number", "description": "for sells, 1-100"},
                        "reason": {"type": "string"}},
                        "required": ["action", "ticker", "reason"]}},
                    "summary": {"type": "string", "description": "2-3 sentence summary of today"},
                    "plan": {"type": "string", "description": "your plan for the next few days, e.g. what would make you buy or sell"}},
                    "required": ["orders", "summary"]}}
        system = ("You are the portfolio manager for the stock-picking sleeve of the account (max "
                  f"{AI_SLEEVE_PCT:.0%}). The core ETFs are run by code, so don't trade them. Goal: "
                  "over months, pick stocks that beat SPY. In live AI trading contests, disciplined "
                  "low-frequency traders beat overtraders, and taking more risk did not mean more "
                  "return. So: hold a few high-conviction stocks (at most ~5, max "
                  f"{MAX_STOCK_PCT:.0%} of the account each), for weeks to months. Doing nothing is "
                  f"often the right call. A {TRAIL_PCT:.0f}% trailing stop already protects every "
                  "stock, so don't sell on normal dips; sell when the thesis breaks, to cut a big "
                  "position before risky earnings, or to switch into a clearly better idea. Code blocks "
                  "buys of stocks below their 200-day average, and all buys while SPY is below its "
                  "200-day average. Leaving sleeve money in cash is fine. "
                  f"Only trade these tickers: {', '.join(WATCHLIST)}. Long only, no shorting.")
        prompt = (f"Account: {json.dumps(account)}\nPositions: {json.dumps(positions)}\n"
                  f"AI sleeve: {json.dumps(sleeve)}\nMarket trend: {json.dumps(regime)}\n"
                  f"Analyst reports: {json.dumps(reports)}\nRisk manager: {json.dumps(risk)}\n"
                  f"Your last 10 trades: {json.dumps(recent_trades)}\n"
                  f"Market context (sectors, VIX): {json.dumps(market or {})}\n"
                  f"Upcoming earnings: {json.dumps(earnings or {})}\n"
                  f"Your recent days and plans (oldest first): {json.dumps(journal or [])}\n\n"
                  "Stick to your plan from recent days unless something material changed; don't "
                  "reverse a recent trade without a clear reason. What are today's orders?")
        return self._call(MANAGER_MODEL, system, prompt, tool, 1500)

    def _mock(self, name, prompt):
        if name == "report":
            return {"signal": "bullish", "confidence": 0.6, "thesis": "Mock thesis.",
                    "key_risk": "Mock risk."}
        if name == "risk_review":
            return {"risk_level": "medium", "max_new_buys_usd": 15000,
                    "avoid_tickers": ["TSLA"], "notes": "Mock: tech-heavy, keep size small."}
        return {"orders": [
            {"action": "buy", "ticker": "LLY", "amount_usd": 5000, "reason": "Mock buy"},
            {"action": "buy", "ticker": "TSLA", "amount_usd": 5000, "reason": "Should be blocked (avoid)"},
            {"action": "buy", "ticker": "JPM", "amount_usd": 50000, "reason": "Should be capped"},
            {"action": "buy", "ticker": "SPY", "amount_usd": 5000, "reason": "Core - should be blocked"},
            {"action": "sell", "ticker": "AAPL", "sell_percent": 50, "reason": "Mock trim"},
            {"action": "sell", "ticker": "NVDA", "sell_percent": 100, "reason": "Not held - blocked"},
            {"action": "buy", "ticker": "DOGE", "amount_usd": 100, "reason": "Not on list"}],
            "summary": "Mock run.", "plan": "Mock plan."}


# ---------------------------------------------------------------- code-only rules
def order(action, ticker, reason, sleeve, **kw):
    o = {"action": action, "ticker": ticker, "reason": reason, "sleeve": sleeve}
    o.update(kw)
    return o


def plan_safety(positions, open_orders):
    """Backup for the stop orders: catch anything that isn't protected."""
    stopped = {o["ticker"] for o in open_orders if o["side"] == "sell" and "stop" in o["type"]}
    out = []
    for p in positions:
        t = p["ticker"]
        if is_core(t) or t in stopped:
            continue
        if p["qty"] < 1:
            out.append(order("sell", t, "Cleanup: leftover piece of a share (too small for a stop order)",
                             "safety", sell_percent=100))
        elif p["unrealized_pl_pct"] <= -TRAIL_PCT:
            out.append(order("sell", t, f"Safety: down {abs(p['unrealized_pl_pct']):.1f}% with no stop in place",
                             "safety", sell_percent=100))
    return out


def plan_core(account, positions, trend):
    """Keep each core ETF near its target, or in cash if its trend is down."""
    eq = account["equity"]
    held = {p["ticker"]: p["market_value"] for p in positions}
    out = []
    for t, w in CORE.items():
        target = eq * w if trend[t]["on"] else 0.0
        have = held.get(t, 0.0)
        diff = target - have
        band = max(CORE_BAND * target, MIN_ORDER_USD)
        if target == 0 and have > 0:
            out.append(order("sell", t, f"Core: {t} is below its 200-day average, moving that slice to cash",
                             "core", sell_percent=100))
        elif have > 0 and diff < -band:
            out.append(order("sell", t, f"Core: trim back to its {w:.0%} target", "core",
                             sell_percent=round(min(100, -diff / have * 100), 2)))
        elif diff > band:
            why = "in an uptrend" if have == 0 else "top up"
            out.append(order("buy", t, f"Core: {t} {why}, back to its {w:.0%} target", "core",
                             amount_usd=round(diff, 2)))
    return out


def plan_trims(account, positions, skip):
    """Any single stock over the 7% limit gets trimmed back."""
    cap = account["equity"] * MAX_STOCK_PCT
    out = []
    for p in positions:
        t = p["ticker"]
        if is_core(t) or t in skip or p["market_value"] <= cap * 1.15:
            continue
        out.append(order("sell", t, f"Rule: over the {MAX_STOCK_PCT:.0%} per-stock limit, trimming back",
                         "rule", sell_percent=round((1 - cap / p["market_value"]) * 100, 2)))
    return out


def apply_rules(orders, account, positions, risk, stats, risk_on, sleeve_room, taken):
    """The AI proposes, these rules dispose. Returns (approved, rejected)."""
    held = {p["ticker"]: p["market_value"] for p in positions}
    equity = account["equity"]
    budget = min(max(0.0, sleeve_room), max(0.0, float(risk.get("max_new_buys_usd", 0) or 0)))
    avoid = {str(t).upper() for t in risk.get("avoid_tickers", [])}
    approved, rejected = [], []

    for o in sorted(orders, key=lambda o: o.get("action") != "sell"):   # sells first
        t = str(o.get("ticker", "")).upper()
        o["ticker"], o["sleeve"] = t, "ai"
        why = None
        if len(approved) >= MAX_AI_TRADES:
            why = "max trades per day reached"
        elif is_core(t):
            why = "core ETFs are run by code, not the AI"
        elif t in taken:
            why = "already handled by a safety rule this run"
        elif o.get("action") == "sell":
            p = float(o.get("sell_percent") or 0)
            if t not in held:
                why = "don't own it"
            elif not 1 <= p <= 100:
                why = "bad sell percent"
            else:
                o["sell_percent"] = p
        elif o.get("action") == "buy":
            st = stats.get(t, {})
            price = st.get("price")
            if t not in WATCHLIST:
                why = "not on watchlist"
            elif not risk_on:
                why = "market (SPY) is below its 200-day average: no new stock buys"
            elif t in avoid:
                why = "risk manager said avoid"
            elif not price:
                why = "no price data"
            elif st.get("sma200") and price < st["sma200"]:
                why = "stock is below its 200-day average (downtrend)"
            else:
                room = equity * MAX_STOCK_PCT - held.get(t, 0)
                amt = min(float(o.get("amount_usd") or 0), room, budget)
                shares = int(amt // price)
                if shares < 1 or shares * price < MIN_ORDER_USD:
                    why = "no room (7% stock limit / AI sleeve full / risk budget)"
                else:
                    if shares * price < float(o.get("amount_usd") or 0) - price:
                        o["capped_from"] = o.get("amount_usd")
                    o.update(shares=shares, price=price, amount_usd=round(shares * price, 2))
                    budget -= o["amount_usd"]
                    held[t] = held.get(t, 0) + o["amount_usd"]
        else:
            why = "unknown action"
        if why:
            o["rejected_because"] = why
            rejected.append(o)
        else:
            approved.append(o)
    return approved, rejected


def sync_stops(broker, positions, open_orders):
    """Make sure every stock has exactly one trailing stop for its whole shares."""
    ai_pos = {p["ticker"]: p for p in positions if not is_core(p["ticker"])}
    stops = {}
    for o in open_orders:
        if o["side"] == "sell" and "stop" in o["type"] and not is_core(o["ticker"]):
            stops.setdefault(o["ticker"], []).append(o)
    keep, notes = set(), []
    for t, ords in stops.items():
        want = int(math.floor(ai_pos[t]["qty"] + 1e-9)) if t in ai_pos else 0
        if want >= 1 and len(ords) == 1 and abs(ords[0]["qty"] - want) < 1e-6:
            keep.add(t)
        else:
            broker.cancel([o["id"] for o in ords])
            notes.append(f"reset stop {t}")
    for t, p in ai_pos.items():
        want = int(math.floor(p["qty"] + 1e-9))
        if t in keep or want < 1:
            continue
        try:
            st = broker.trailing_stop(t, want, TRAIL_PCT)
            notes.append(f"stop {t} x{want} ({st})")
        except Exception as e:
            notes.append(f"stop {t} failed: {str(e)[:120]}")
    for n in notes:
        log(n)
    return notes


def stops_for_dashboard(open_orders):
    return {o["ticker"]: {"qty": o["qty"], "trail_percent": o["trail_percent"],
                          "stop_price": o["stop_price"], "high": o["hwm"]}
            for o in open_orders if o["side"] == "sell" and "stop" in o["type"]}


def execute(broker, orders, open_orders, data, now):
    for o in orders:
        t = o["ticker"]
        try:
            if not is_core(t):   # stop orders lock the shares; cancel them first (re-added after)
                ids = [x["id"] for x in open_orders if x["ticker"] == t]
                if ids:
                    broker.cancel(ids)
                    open_orders[:] = [x for x in open_orders if x["ticker"] != t]
            if o["action"] == "buy":
                status = broker.buy_shares(t, o["shares"]) if o.get("shares") else broker.buy_usd(t, o["amount_usd"])
            else:
                status = broker.sell(t, o["sell_percent"])
        except Exception as e:
            status = f"error: {e}"[:200]
        o["status"], o["time"] = status, now.isoformat()
        data["trades"].append(o)
        log(f"{o['action'].upper()} {t} ({o['sleeve']}) -> {status}")


# ---------------------------------------------------------------- main
def main():
    now = datetime.now(timezone.utc)
    et = now.astimezone(ET)
    data = load_data()
    broker = MockBroker() if MOCK else Broker()
    log(f"start ({'MOCK' if MOCK else 'paper'})")

    account = broker.account()
    positions = broker.positions()
    tickers = list(dict.fromkeys(list(CORE) + WATCHLIST + [BENCHMARK] + list(SECTORS)))
    closes = broker.closes(tickers)
    spy_price = closes.get(BENCHMARK, [None])[-1] if closes.get(BENCHMARK) else None

    # equity history: one point per day (latest run wins)
    if data["start_equity"] is None:
        data["start_equity"] = account["equity"]
    today = now.strftime("%Y-%m-%d")
    data["equity_history"] = [h for h in data["equity_history"] if h["date"] != today]
    data["equity_history"].append({"date": today, "equity": account["equity"],
                                   "cash": account["cash"], "spy": spy_price})
    data["positions"] = positions
    data["runs"] = data.get("runs", 0) + 1
    data["history"] = broker.portfolio_history() or data.get("history", {})
    data["strategy"] = {"name": "Core + AI picks", "core": CORE, "ai_sleeve_pct": AI_SLEEVE_PCT,
                        "max_stock_pct": MAX_STOCK_PCT, "trail_pct": TRAIL_PCT,
                        "ai_run_after_et": "%d:%02d" % AI_RUN_AFTER_ET}

    is_open = broker.market_open()
    run = {"time": now.isoformat(), "market_open": is_open, "account": account}

    if not is_open and os.getenv("FORCE_RUN") != "1":
        log("market closed - updated equity, nothing else to do")
        run.update(kind="check", summary="Market closed. No trades.")
        data["last_run"] = run
        data["updated"] = now.isoformat()
        save_data(data)
        return

    # ---- trend rule (code only, free)
    prev = data.get("trend", {})
    trend = {}
    for t in CORE:
        c = closes.get(t, [])
        on, sma = trend_state(c, prev.get(t, {}).get("on"))
        trend[t] = {"on": on, "price": round(c[-1], 2) if c else None, "sma200": sma}
    risk_on = trend[BENCHMARK]["on"]
    regime = {"risk_on": risk_on, "spy": trend[BENCHMARK]["price"], "spy_sma200": trend[BENCHMARK]["sma200"],
              "meaning": "uptrend: stock buys allowed" if risk_on else "downtrend: no new stock buys"}
    data["trend"], data["regime"] = trend, dict(regime, time=now.isoformat())
    log("trend: " + ", ".join(t + (" up" if v["on"] else " DOWN") for t, v in trend.items()))

    # ---- is the daily AI decision due?
    today_et = et.date().isoformat()
    tries = data.get("ai_tries", {})
    tries_today = tries.get("n", 0) if tries.get("date") == today_et else 0
    mode = os.getenv("MODE", "")
    ai_due = mode == "ai" or os.getenv("FORCE_RUN") == "1" or (
        mode != "check" and data.get("last_ai_date") != today_et
        and (et.hour, et.minute) >= AI_RUN_AFTER_ET and tries_today < AI_TRIES_PER_DAY)
    run["kind"] = "ai" if ai_due else "check"
    log("daily AI decision" if ai_due else "hourly safety check (no AI)")

    open_orders = broker.open_orders()
    system_orders = plan_safety(positions, open_orders)
    taken = {o["ticker"] for o in system_orders}
    ai_approved, ai_rejected, ai_error, decision, risk, reports = [], [], None, {}, None, []
    market, earnings = {}, {}

    if ai_due:
        data["ai_tries"] = {"date": today_et, "n": tries_today + 1}
        core_orders = plan_core(account, positions, trend)
        trims = plan_trims(account, positions, taken)
        system_orders += core_orders + trims
        taken |= {o["ticker"] for o in trims}

        # what the AI sleeve looks like after the code's own trims
        ai_value = sum(p["market_value"] for p in positions if not is_core(p["ticker"]) and p["ticker"] not in taken)
        ai_value += sum(p["market_value"] * (1 - o["sell_percent"] / 100)
                        for o in trims for p in positions if p["ticker"] == o["ticker"])
        sleeve = {"max_usd": round(account["equity"] * AI_SLEEVE_PCT), "invested_usd": round(ai_value),
                  "room_usd": round(max(0, account["equity"] * AI_SLEEVE_PCT - ai_value)),
                  "max_per_stock_usd": round(account["equity"] * MAX_STOCK_PCT)}
        tagged = [dict(p, part="core (code)" if is_core(p["ticker"]) else "AI sleeve") for p in positions]

        try:
            agents = Agents(data)
            news = broker.news(WATCHLIST)
            stats = {t: stats_from_closes(closes.get(t, [])) for t in WATCHLIST}
            market = {} if MOCK else market_context(closes)
            earnings = {} if MOCK else earnings_dates(WATCHLIST)
            journal = [j for j in data.get("journal", []) if j.get("v") == VERSION][-MEMORY_RUNS:]
            views = data.get("last_views", {})
            log(f"market: VIX {market.get('vix')}, earnings: {earnings}")

            log(f"researchers analyzing {len(WATCHLIST)} stocks...")
            def safe_research(t):
                try:
                    return agents.research(t, stats[t], news.get(t, []), earnings.get(t), views.get(t), market)
                except Exception as e:
                    log(f"research failed for {t}: {e}")
                    return {"ticker": t, "signal": "neutral", "confidence": 0,
                            "thesis": "research failed", "key_risk": str(e)[:200]}
            with ThreadPoolExecutor(max_workers=5) as ex:
                reports = list(ex.map(safe_research, WATCHLIST))
            for r in reports:
                r["price"] = stats[r["ticker"]].get("price")
                r["above_200d"] = (stats[r["ticker"]].get("sma200") or 0) < (r["price"] or 0)
            if all(r.get("thesis") == "research failed" for r in reports):
                raise RuntimeError("every researcher failed: " + reports[0].get("key_risk", ""))

            log("risk manager reviewing...")
            risk = agents.risk(account, tagged, reports, sleeve, regime, market, journal, earnings)
            log("portfolio manager deciding...")
            recent = [t for t in data["trades"] if t.get("sleeve") == "ai"][-10:]
            decision = agents.decide(account, tagged, reports, risk, recent, sleeve, regime,
                                     market, journal, earnings)
            ai_approved, ai_rejected = apply_rules(decision.get("orders", []), account, positions, risk,
                                                   stats, risk_on, sleeve["room_usd"], taken)
            for o in ai_rejected:
                log(f"BLOCKED {o.get('action')} {o.get('ticker')}: {o['rejected_because']}")
        except Exception as e:
            ai_error = e
            log(f"AI step failed (core + safety still run): {e}")

    # ---- execute: sells first, then buys with whatever cash is left
    all_orders = system_orders + ai_approved
    sells = [o for o in all_orders if o["action"] == "sell"]
    buys = [o for o in all_orders if o["action"] == "buy"]
    execute(broker, sells, open_orders, data, now)
    if sells:
        broker.settle()
    acct = broker.account()
    spendable = max(0.0, acct["cash"] - acct["equity"] * CASH_RESERVE_PCT)
    final_buys = []
    for o in buys:   # core first (it's listed first), then AI
        if o.get("shares"):
            n = min(o["shares"], int(spendable // o["price"]))
            if n < 1:
                o["rejected_because"] = "not enough cash left"
                ai_rejected.append(o)
                continue
            o.update(shares=n, amount_usd=round(n * o["price"], 2))
        else:
            amt = min(o["amount_usd"], spendable)
            if amt < MIN_ORDER_USD:
                log(f"skip core buy {o['ticker']}: not enough cash")
                continue
            o["amount_usd"] = round(amt, 2)
        spendable -= o["amount_usd"]
        final_buys.append(o)
    execute(broker, final_buys, open_orders, data, now)
    if final_buys:
        broker.settle()

    # ---- stops: one trailing stop per stock, for its whole shares
    positions = broker.positions()
    stop_notes = sync_stops(broker, positions, broker.open_orders())
    data["stops"] = stops_for_dashboard(broker.open_orders())
    data["positions"] = positions
    acct = broker.account()
    data["equity_history"][-1].update(equity=acct["equity"], cash=acct["cash"])
    done = sells + final_buys

    # ---- save
    if ai_due:
        summary = decision.get("summary") or ""
        if ai_error:
            summary = f"AI error, only code rules ran today: {str(ai_error)[:300]}"
        last_ai = {"time": now.isoformat(), "summary": summary, "plan": decision.get("plan"),
                   "risk": risk, "market": market, "earnings": earnings, "research": reports,
                   "regime": regime, "approved": ai_approved, "rejected": ai_rejected,
                   "code_orders": [o for o in done if o["sleeve"] != "ai"]}
        data["last_ai"] = last_ai
        run.update({k: last_ai[k] for k in ("summary", "plan", "risk", "market", "earnings", "research")})
        if not ai_error:
            data["last_ai_date"] = today_et
            data.setdefault("journal", []).append({
                "v": VERSION, "time": now.isoformat(timespec="minutes"), "equity": account["equity"],
                "market_trend": "up" if risk_on else "down",
                "summary": decision.get("summary"), "plan": decision.get("plan"),
                "risk": {k: (risk or {}).get(k) for k in ("risk_level", "max_new_buys_usd", "avoid_tickers")},
                "orders": [f"{o['action']} {o['ticker']} " + (f"${o.get('amount_usd')}" if o["action"] == "buy"
                           else f"{o.get('sell_percent')}%") + f" ({o['sleeve']})" for o in done]})
            data.setdefault("last_views", {})
            for r in reports:
                if r.get("thesis") != "research failed":
                    data["last_views"][r["ticker"]] = {"time": now.isoformat(timespec="minutes"),
                                                       "signal": r.get("signal"), "confidence": r.get("confidence"),
                                                       "price": r.get("price"), "thesis": r.get("thesis")}
    else:
        run["summary"] = (f"Safety check: {len(data['stops'])} stops in place, "
                          + (f"{len(done)} trades." if done else "nothing to do."))
    run.update(orders=done, stops=stop_notes)
    data["last_run"] = run
    data["updated"] = now.isoformat()
    save_data(data)
    log(f"done ({run['kind']}). tokens so far: {data['tokens']}")
    if ai_error:
        raise ai_error


if __name__ == "__main__":
    try:
        main()
    except KeyError as e:
        sys.exit(f"Missing secret: {e}. Add it in GitHub > Settings > Secrets > Actions.")
