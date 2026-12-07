# AI Trading Desk (paper money)

A team of Claude agents that paper trades stocks once a day on GitHub Actions and posts results to a dashboard.

**The team**
- **Researchers** (Claude Haiku): one per stock. They read price data and news and give bullish, neutral or bearish.
- **Risk Manager** (Claude Sonnet): looks at the whole account and sets a buying limit plus any stocks to avoid.
- **Portfolio Manager** (Claude Sonnet): makes the final buy and sell calls.
- **Hard rules in code**: paper only, watchlist only, max 20% in one stock, keep 10% cash, max 4 trades per run. The AI can't override these.

**Files**
- `bot.py`: the bot. Settings are at the top (watchlist, models, limits).
- `index.html`: the dashboard.
- `data.json`: created by the bot after each run (equity, trades, reports).
- `.github/workflows/trade.yml`: the schedule (weekdays around 9:45am NY time).

---

## Setup (works from a phone)

### 1. Get your keys
- **Alpaca:** at alpaca.markets, switch to the **Paper** account and click **Generate API Keys**. Save the key and the secret.
- **Anthropic:** at console.anthropic.com, open API Keys, create a key, and add a little credit under Billing ($5 is plenty to start).

### 2. Make the GitHub repo
1. On github.com, create a new repo (for example `ai-trading-desk`). Make it **Public** so the free dashboard works. Your keys stay hidden in Secrets either way.
2. Click **Add file → Upload files** and upload `bot.py`, `index.html`, `requirements.txt` and `README.md`, then commit.
3. Click **Add file → Create new file**. For the name, type exactly `.github/workflows/trade.yml` (the slashes create the folders). Paste in the contents of `trade.yml` and commit.

### 3. Add your keys as Secrets
Go to **Settings → Secrets and variables → Actions → New repository secret** and add three:

| Name | Value |
|---|---|
| `ALPACA_API_KEY` | your Alpaca paper key |
| `ALPACA_SECRET_KEY` | your Alpaca paper secret |
| `ANTHROPIC_API_KEY` | your Anthropic key |

### 4. Let the bot save results
Go to **Settings → Actions → General → Workflow permissions**, pick **Read and write permissions**, and save.

### 5. Turn on the dashboard
Go to **Settings → Pages → Build and deployment**, set Source to **Deploy from a branch**, then choose branch `main` and folder `/ (root)`. Save.
The dashboard will be at `https://YOUR-USERNAME.github.io/ai-trading-desk/`.

### 6. Test it
Go to **Actions → AI trading bot → Run workflow**. If the market is closed, tick **force run**; any orders wait for the next open.
A green check means it worked. Refresh the dashboard about a minute later.

After that it runs every weekday by itself.

---

## Changing things
- **Stocks:** edit `WATCHLIST` in `bot.py`.
- **Smarter or cheaper models:** edit `RESEARCH_MODEL` and `MANAGER_MODEL`.
- **Risk limits:** edit `MAX_POSITION_PCT`, `CASH_RESERVE_PCT` and `MAX_TRADES_PER_RUN`.
- **Schedule:** edit the `cron` line in `trade.yml`. It's in UTC time.
- **Pause it:** go to Actions → AI trading bot → ⋯ → Disable workflow.

## Test without any keys
```bash
pip install -r requirements.txt
MOCK=1 python bot.py
```

## Notes
- The bot uses `paper=True`, so it can't place real trades even with live keys.
- The number to watch is **Bot vs SPY** on the dashboard. If it can't beat just holding SPY after a few months, the AI isn't adding anything.
- AI costs are shown at the bottom of the dashboard. You can also check usage at console.anthropic.com.
