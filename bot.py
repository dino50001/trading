"""
AI paper-trading bot.

Team:
  - Researchers (cheap fast model): one per stock, read price data + news, give a signal
  - Risk Manager (smarter model): looks at the whole portfolio and sets limits
  - Portfolio Manager (smarter model): makes the final buy/sell calls
  - Hard rules in code: the AI can't break these no matter what it says

Runs on GitHub Actions on a schedule. PAPER TRADING ONLY (fake money).
Set MOCK=1 to test with fake data and no API keys.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

# ============================================================
#  SETTINGS - edit these
# ============================================================
WATCHLIST = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD"]

RESEARCH_MODEL = os.getenv("RESEARCH_MODEL", "claude-haiku-5-5")   # researchers (cheap)
MANAGER_MODEL = os.getenv("MANAGER_MODEL", "claude-sonnet-5-5")    # risk + portfolio manager

STYLE = os.getenv("STYLE", "aggressive")  # "aggressive" or "careful"

MAX_TRADES_PER_RUN = 6 if STYLE == "aggressive" else 4   # max orders per run
MAX_POSITION_PCT = 0.20       # no single stock over 20% of the account
CASH_RESERVE_PCT = 0.10       # always keep 10% cash
MIN_ORDER_USD = 5             # ignore tiny orders
BENCHMARK = "SPY"             # what we compare against
# Market context: sector ETFs the agents look at (not traded unless also in WATCHLIST)
SECTORS = {"XLK": "tech", "XLF": "financials", "XLE": "energy", "XLV": "healthcare",
           "XLY": "consumer discretionary", "XLP": "consumer staples", "XLI": "industrials",
           "XLU": "utilities", "GLD": "gold", "TLT": "long-term bonds"}
MEMORY_RUNS = 6               # how many past runs the managers remember

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")
MOCK = os.getenv("MOCK") == "1"
# ============================================================


def log(msg):
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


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
        "sma20": sma(20),
        "sma50": sma(50),
        "sma200": sma(200),
        "rsi14": rsi(closes),
        "volatility_20d_annual_pct": round(vol, 1),
        "high_100d": round(max(closes[-100:]), 2),
        "low_100d": round(min(closes[-100:]), 2),
        "high_1y": round(max(closes[-252:]), 2),
    }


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

    def buy(self, ticker, usd):
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        o = self.trading.submit_order(MarketOrderRequest(
            symbol=ticker, notional=round(usd, 2), side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY))
        return str(o.status)

    def sell(self, ticker, percent):
        from alpaca.trading.requests import ClosePositionRequest
        o = self.trading.close_position(ticker, ClosePositionRequest(percentage=str(round(percent, 2))))
        return str(getattr(o, "status", "submitted"))


class MockBroker:
    """Fake broker for testing without keys."""
    def __init__(self):
        import random
        self.r = random.Random(42)
        self._pos = {"AAPL": 1500.0, "NVDA": 2200.0}

    def market_open(self): return True
    def portfolio_history(self):
        import time
        now = int(time.time())
        return {"1D": [[now - i * 300, 100000 + (i % 7) * 15] for i in range(60, 0, -1)]}
    def account(self): return {"equity": 100000.0, "cash": 96300.0, "buying_power": 96300.0}

    def positions(self):
        return [{"ticker": t, "qty": round(v / 200, 3), "market_value": v, "avg_entry": 190.0,
                 "unrealized_pl": round(v * 0.03, 2), "unrealized_pl_pct": 3.0}
                for t, v in self._pos.items()]

    def closes(self, tickers):
        out = {}
        for t in tickers:
            p, series = 100 + self.r.random() * 400, []
            for _ in range(110):
                p *= 1 + self.r.gauss(0.0005, 0.018)
                series.append(round(p, 2))
            out[t] = series
        return out

    def news(self, tickers):
        return {t: [f"{t} sample headline {i}" for i in range(2)] for t in tickers}

    def buy(self, ticker, usd): return "mock_filled"
    def sell(self, ticker, percent): return "mock_filled"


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
                  "concrete. Base your view only on the data given. Neutral is a fine answer.")
        prompt = (f"Ticker: {ticker}\nPrice stats (daily bars): {json.dumps(stats)}\n"
                  f"Recent headlines: {json.dumps(headlines)}\n"
                  f"Next earnings: {json.dumps(earnings) if earnings else 'none in calendar (or ETF)'}\n"
                  f"Market context: {json.dumps(market or {})}\n"
                  f"Your previous view on {ticker}: {json.dumps(prev_view) if prev_view else 'none yet'}\n\n"
                  "Give your short-term (1-4 week) view. If you had a previous view, only change it if "
                  "something material changed (price broke a level, news, earnings) and say what changed. "
                  "Earnings within ~5 days means a big move either way: factor that into confidence.")
        out = self._call(RESEARCH_MODEL, system, prompt, tool, 600)
        out["ticker"] = ticker
        return out

    # --- Risk Manager
    def risk(self, account, positions, reports, market=None, journal=None, earnings=None):
        tool = {"name": "risk_review", "description": "Submit risk review.",
                "input_schema": {"type": "object", "properties": {
                    "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                    "max_new_buys_usd": {"type": "number",
                                         "description": "Total $ of new buying allowed this run"},
                    "avoid_tickers": {"type": "array", "items": {"type": "string"}},
                    "notes": {"type": "string"}},
                    "required": ["risk_level", "max_new_buys_usd", "avoid_tickers", "notes"]}}
        system = ("You are the risk manager. Your job is to stop the desk from blowing up: watch "
                  "concentration, overtrading, chasing, and correlated bets (most tech stocks move "
                  f"together). Hard limits already enforced in code: max {MAX_POSITION_PCT:.0%} per "
                  f"stock, keep {CASH_RESERVE_PCT:.0%} cash, max {MAX_TRADES_PER_RUN} trades per run.")
        if STYLE == "aggressive":
            system += (" This desk runs an AGGRESSIVE strategy. Your job is to stop blow-ups, not to "
                       "keep the desk in cash. When the account is mostly cash, allow meaningful new "
                       "buying (roughly 20-40% of equity per run). Only put a ticker on avoid_tickers "
                       "for an extreme red flag; ordinary weakness or a downtrend is not enough.")
        prompt = (f"Account: {json.dumps(account)}\nPositions: {json.dumps(positions)}\n"
                  f"Analyst reports: {json.dumps(reports)}\n"
                  f"Market context (sectors, VIX): {json.dumps(market or {})}\n"
                  f"Upcoming earnings: {json.dumps(earnings or {})}\n"
                  f"Your desk's recent runs (oldest first): {json.dumps(journal or [])}\n\n"
                  "Set limits for this run. Be consistent with recent runs unless conditions changed.")
        return self._call(MANAGER_MODEL, system, prompt, tool, 800)

    # --- Portfolio Manager (final say)
    def decide(self, account, positions, reports, risk, recent_trades, market=None, journal=None, earnings=None):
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
                    "plan": {"type": "string", "description": "your plan for the next few runs, e.g. what would make you buy or sell"}},
                    "required": ["orders", "summary"]}}
        if STYLE == "aggressive":
            system = ("You are the portfolio manager of an AGGRESSIVE, active desk. You get analyst "
                      "reports and the risk manager's limits, and make the final calls. Goal: beat "
                      "simply holding SPY. Sitting mostly in cash is a failure for this desk: aim to "
                      "be 60-90% invested. Act on neutral-to-bullish setups, buy dips in quality "
                      "names, and cut losers quickly (consider selling positions down more than ~5%). "
                      "Use most of the risk manager's budget when there are reasonable setups. "
                      f"Only trade these tickers: {', '.join(WATCHLIST)}. Long only, no shorting.")
        else:
            system = ("You are the portfolio manager. You get analyst reports and the risk manager's "
                      "limits, and make the final calls. Goal: beat simply holding SPY over months, "
                      "with lower drawdowns. Trading costs you edge, so doing nothing is often right. "
                      f"Only trade these tickers: {', '.join(WATCHLIST)}. Long only, no shorting.")
        prompt = (f"Account: {json.dumps(account)}\nPositions: {json.dumps(positions)}\n"
                  f"Analyst reports: {json.dumps(reports)}\nRisk manager: {json.dumps(risk)}\n"
                  f"Your last 10 trades: {json.dumps(recent_trades)}\n"
                  f"Market context (sectors, VIX): {json.dumps(market or {})}\n"
                  f"Upcoming earnings: {json.dumps(earnings or {})}\n"
                  f"Your recent runs and plans (oldest first): {json.dumps(journal or [])}\n\n"
                  "Stick to your plan from recent runs unless something material changed; don't "
                  "reverse a trade from the last day without a clear reason. Be careful holding big "
                  "positions into earnings. What are today's orders?")
        return self._call(MANAGER_MODEL, system, prompt, tool, 1500)

    def _mock(self, name, prompt):
        if name == "report":
            return {"signal": "bullish", "confidence": 0.6, "thesis": "Mock thesis.",
                    "key_risk": "Mock risk."}
        if name == "risk_review":
            return {"risk_level": "medium", "max_new_buys_usd": 15000,
                    "avoid_tickers": ["TSLA"], "notes": "Mock: tech-heavy, keep size small."}
        return {"orders": [
            {"action": "buy", "ticker": "MSFT", "amount_usd": 8000, "reason": "Mock buy"},
            {"action": "buy", "ticker": "TSLA", "amount_usd": 5000, "reason": "Should be blocked"},
            {"action": "buy", "ticker": "AMD", "amount_usd": 50000, "reason": "Should be capped"},
            {"action": "sell", "ticker": "NVDA", "sell_percent": 50, "reason": "Mock trim"},
            {"action": "sell", "ticker": "META", "sell_percent": 100, "reason": "Not held - blocked"},
            {"action": "buy", "ticker": "DOGE", "amount_usd": 100, "reason": "Not on list"}],
            "summary": "Mock run."}


# ---------------------------------------------------------------- hard rules
def apply_rules(orders, account, positions, risk):
    """The AI proposes, these rules dispose. Returns (approved, rejected)."""
    held = {p["ticker"]: p["market_value"] for p in positions}
    equity, cash = account["equity"], account["cash"]
    spendable = max(0.0, cash - equity * CASH_RESERVE_PCT)
    budget = min(spendable, max(0.0, float(risk.get("max_new_buys_usd", 0))))
    avoid = {t.upper() for t in risk.get("avoid_tickers", [])}
    approved, rejected = [], []

    # sells first, then buys
    for o in sorted(orders, key=lambda o: o.get("action") != "sell"):
        t = str(o.get("ticker", "")).upper()
        o["ticker"] = t
        why = None
        if len(approved) >= MAX_TRADES_PER_RUN:
            why = "max trades per run reached"
        elif t not in WATCHLIST:
            why = "not on watchlist"
        elif o.get("action") == "sell":
            p = float(o.get("sell_percent") or 0)
            if t not in held:
                why = "don't own it"
            elif not 1 <= p <= 100:
                why = "bad sell percent"
            else:
                o["sell_percent"] = p
        elif o.get("action") == "buy":
            if t in avoid:
                why = "risk manager said avoid"
            else:
                room = equity * MAX_POSITION_PCT - held.get(t, 0)
                amt = min(float(o.get("amount_usd") or 0), room, budget)
                if amt < MIN_ORDER_USD:
                    why = "no room (position cap / cash reserve / risk budget)"
                else:
                    if amt < float(o.get("amount_usd") or 0):
                        o["capped_from"] = o.get("amount_usd")
                    o["amount_usd"] = round(amt, 2)
                    budget -= amt
                    held[t] = held.get(t, 0) + amt
        else:
            why = "unknown action"
        if why:
            o["rejected_because"] = why
            rejected.append(o)
        else:
            approved.append(o)
    return approved, rejected


# ---------------------------------------------------------------- main
def main():
    now = datetime.now(timezone.utc)
    data = load_data()
    broker = MockBroker() if MOCK else Broker()
    log(f"start ({'MOCK' if MOCK else 'paper'})")

    account = broker.account()
    positions = broker.positions()
    closes = broker.closes(list(dict.fromkeys(WATCHLIST + [BENCHMARK] + list(SECTORS))))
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

    is_open = broker.market_open()
    run = {"time": now.isoformat(), "market_open": is_open, "account": account}

    if not is_open and os.getenv("FORCE_RUN") != "1":
        log("market closed - updated equity, skipping AI (saves money)")
        run["summary"] = "Market closed. No trades."
        data["last_run"] = run
        data["updated"] = now.isoformat()
        save_data(data)
        return

    agents = Agents(data)
    news = broker.news(WATCHLIST)
    stats = {t: stats_from_closes(closes.get(t, [])) for t in WATCHLIST}
    market = {} if MOCK else market_context(closes)
    earnings = {} if MOCK else earnings_dates(WATCHLIST)
    journal = data.get("journal", [])[-MEMORY_RUNS:]
    views = data.get("last_views", {})
    log(f"market: VIX {market.get('vix')}, {len(market.get('sectors', {}))} sectors, earnings: {earnings}")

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

    failed = sum(1 for r in reports if r.get("thesis") == "research failed")
    if failed == len(reports):
        raise RuntimeError("every researcher failed: " + reports[0].get("key_risk", ""))

    try:
        log("risk manager reviewing...")
        risk = agents.risk(account, positions, reports, market, journal, earnings)
        log("portfolio manager deciding...")
        recent = data["trades"][-10:]
        decision = agents.decide(account, positions, reports, risk, recent, market, journal, earnings)
    except Exception as e:
        # save what we have so the dashboard shows the problem, then fail the run
        run.update({"research": reports, "summary": f"AI error, no trades: {str(e)[:300]}"})
        data["last_run"] = run
        data["updated"] = now.isoformat()
        save_data(data)
        raise

    approved, rejected = apply_rules(decision.get("orders", []), account, positions, risk)

    for o in approved:
        try:
            if o["action"] == "buy":
                status = broker.buy(o["ticker"], o["amount_usd"])
            else:
                status = broker.sell(o["ticker"], o["sell_percent"])
        except Exception as e:
            status = f"error: {e}"[:200]
        o["status"] = status
        o["time"] = now.isoformat()
        data["trades"].append(o)
        log(f"{o['action'].upper()} {o['ticker']} -> {status}")
    for o in rejected:
        log(f"BLOCKED {o.get('action')} {o.get('ticker')}: {o['rejected_because']}")

    run.update({"research": reports, "risk": risk, "summary": decision.get("summary"),
                "plan": decision.get("plan"), "market": market, "earnings": earnings,
                "approved": approved, "rejected": rejected})
    # memory for next time
    data.setdefault("journal", []).append({
        "time": now.isoformat(timespec="minutes"), "equity": account["equity"],
        "summary": decision.get("summary"), "plan": decision.get("plan"),
        "risk": {k: risk.get(k) for k in ("risk_level", "max_new_buys_usd", "avoid_tickers")},
        "orders": [f"{o['action']} {o['ticker']} " + (f"${o.get('amount_usd')}" if o["action"] == "buy"
                   else f"{o.get('sell_percent')}%") for o in approved]})
    data.setdefault("last_views", {})
    for r in reports:
        if r.get("thesis") != "research failed":
            data["last_views"][r["ticker"]] = {"time": now.isoformat(timespec="minutes"),
                                               "signal": r.get("signal"), "confidence": r.get("confidence"),
                                               "price": r.get("price"), "thesis": r.get("thesis")}
    data["last_run"] = run
    data["updated"] = now.isoformat()
    save_data(data)
    log(f"done. tokens so far: {data['tokens']}")


if __name__ == "__main__":
    try:
        main()
    except KeyError as e:
        sys.exit(f"Missing secret: {e}. Add it in GitHub > Settings > Secrets > Actions.")
