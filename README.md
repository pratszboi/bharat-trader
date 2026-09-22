# 🇮🇳 Bharat Trader

An India-only (NSE/BSE) **AI-assisted daily paper-trading system**. Every
trading day after market close it:

1. Pulls the day's data for a NIFTY-50 large-cap watchlist (yfinance)
2. Runs a multi-agent fan-out — **technical** + **fundamental** + **news/sentiment** agents
3. Adds an **event-study bias** ("last time this kind of news hit, the stock did X vs NIFTY")
4. Merges everything with a **fixed, deterministic weighted score** → ranked BUY/SELL/HOLD
5. Asks an LLM for a **second opinion only** (advisory — never touches orders)
6. Applies risk gates (regime filter, position caps, daily loss kill-switch) and
   rebalances a **₹1,00,000 virtual portfolio** with a realistic Indian cost model
7. Sends you a **daily report on Telegram** (or email)

> ⚠️ **Paper trading for research only — not financial advice.** Nothing here
> places real orders. Backtests and paper results do not predict real returns.

## How the pieces fit

```
GitHub Actions (Mon–Fri 10:30 UTC = 16:00 IST)
        │
        ▼
src/engine/run.py
  ├─ src/data/market.py      yfinance: NSE prices, fundamentals, ^NSEI, ^INDIAVIX
  ├─ src/data/news.py        Google News RSS (India edition) → Indian outlet allowlist
  ├─ src/agents/technical.py SMA/EMA/RSI/MACD/ATR + Supertrend/ADX/CMF/Bollinger/Stoch/rVol/Chandelier in pure pandas → score ±100
  ├─ src/agents/fundamental.py  yfinance info (P/E, ROE, margins, D/E) → score ±100
  ├─ src/agents/news_agent.py   deterministic lexicon sentiment → score ±100
  ├─ src/agents/event_study.py  news→price attribution vs NIFTY → bias ±100
  ├─ src/agents/scorer.py    DETERMINISTIC 35/30/20/15 weighted composite
  ├─ src/agents/advisor.py   LLM second opinion (advisory only, top-3)
  ├─ src/llm/client.py       Groq → Gemini → deterministic fallback, ≤15 calls/run
  ├─ src/risk/guards.py      regime filter, ATR sizing, -3% kill-switch
  ├─ src/broker/paper.py     virtual ₹1L portfolio + Indian cost model
  ├─ src/store/state.py      data/state.json (cash, positions, trades, events)
  └─ src/notify/             Telegram / email daily report
```

**The golden rule:** the deterministic score decides; the LLM only comments.
With no API keys set, the system runs 100% deterministically.

## Setup (about 15 minutes, mostly waiting on websites)

### 1. Create a PRIVATE GitHub repo and push this code

Keep it **Private** — `data/state.json` will contain your portfolio history.

```bash
cd bharat-trader
git init && git add . && git commit -m "bharat trader v1"
gh repo create bharat-trader --private --source=. --push
```

### 2. Get a free LLM key (pick at least one; both is best)

**Groq (primary)** — free tier, very generous:
1. Go to https://console.groq.com → sign up / log in
2. **API Keys** → **Create API Key** → copy it (starts with `gsk_`)

**Gemini (fallback)** — free tier:
1. Go to https://aistudio.google.com → sign in
2. **Get API Key** → **Create API key** → copy it

Token safety is built in: max **15 LLM calls per run**, short prompts
(~600 tokens each ≈ 9k tokens/day — far below free-tier limits), temperature 0,
Groq tried first, Gemini on failure, deterministic-only if both fail.
Usage is logged to `data/state.json` and printed in every daily report.

### 3. Set up Telegram notifications (recommended — easiest)

1. On Telegram, message **@BotFather** → send `/newbot` → follow the prompts →
   copy the bot **token**
2. Message **@userinfobot** → it replies with your numeric **chat id**
3. Message **your new bot** once (tap Start) so it can message you

No Telegram? Skip to the email fallback in step 5.

### 4. Add secrets to GitHub (this is the only manual wiring)

Repo → **Settings** → **Secrets and variables** → **Actions** →
**New repository secret**, add each:

| Secret | Value |
|---|---|
| `GROQ_API_KEY` | key from step 2 |
| `GEMINI_API_KEY` | key from step 2 |
| `TELEGRAM_BOT_TOKEN` | token from @BotFather |
| `TELEGRAM_CHAT_ID` | id from @userinfobot |

### 5. Email fallback (optional)

If you prefer email (or as backup), add: `SMTP_HOST`, `SMTP_PORT` (587),
`SMTP_USER`, `SMTP_PASS`, `SMTP_FROM`, `SMTP_TO`. For Gmail, create an
[App Password](https://myaccount.google.com/apppasswords) and use it as
`SMTP_PASS`.

### 6. Done — it runs itself

- **Automatic:** the daily workflow runs Mon–Fri at 10:30 UTC (16:00 IST),
  ~30 min after NSE close. Your laptop can stay off — GitHub's cloud runs it.
- **Intraday guardian:** a lightweight watchdog runs every 30 min during
  market hours (8:30–15:30 IST). It re-checks held positions against their
  Chandelier trailing stops and technical scores, and exits automatically
  in the paper portfolio if a stop is hit or the score collapses. Exit-only —
  it never opens positions and makes zero LLM calls. Quiet unless it acts.
- **Manual:** repo → **Actions** → **daily-paper-trade** (or
  **guardian-intraday-watch**) → **Run workflow**.
- **State:** after each run the workflow commits `data/state.json` back, so
  your virtual portfolio persists day to day. Watch it evolve in the repo.

## Run it locally

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in keys (never commit .env)
python -m src.engine.run --dry-run   # analysis only, no state/notify
python -m src.engine.run             # full local run
python -m pytest tests -q            # test suite
```

## Tuning

All behaviour lives in `config/settings.yaml`: starting capital, the
universe list (any `.NS`/`.BO` tickers), risk limits, scoring weights &
thresholds, LLM budget, the news outlet allowlist, and per-company keyword
lists used to match general RSS feeds against tickers.

## News sources

All news inputs are **keyless RSS feeds** — no API keys, no usage quotas:

- **Per-ticker Google News RSS** (India edition) — one query per stage-2
  stock (~top 15 + held), filtered through an Indian-outlet allowlist
  (Moneycontrol, Economic Times, Livemint, Business Standard, Financial
  Express, NDTV Profit; Reuters/Bloomberg as lower-weighted secondary).
- **General market RSS feeds** — fetched **once per run**, then filtered
  per ticker by whole-word company-name keyword matching
  (`company_keywords` in settings). Headlines are deduped against the
  Google News results by normalized title, keeping the publisher name.
  - Livemint Markets (`livemint.com/rss/markets`)
  - Hindu BusinessLine Markets
    (`thehindubusinessline.com/markets/feeder/default.rss`)
  - NDTV Profit Latest (`feeds.feedburner.com/ndtvprofit-latest`)

Dead feeds never break a run: each general feed records its own ok/failed
status in the API/data health section of the report. Verified 2026-09-21 —
**dropped candidates:** Moneycontrol `latestnews.xml` (stale, Apr 2024),
`marketnews.xml`/`stocks.xml` (503), `economy.xml` (502); Economic Times
markets RSS (bot-blocked, returns an HTML error page); Business Standard
markets RSS (403 bot-block); Financial Express (no native RSS — page
redirects to HTML). These can be
re-added in `src/data/news.py: GENERAL_FEEDS` if they come back to life.

## Cost model (per paper order)

`min(₹20, 0.1%)` brokerage + STT 0.1% (sell) + stamp duty 0.015% (buy) +
exchange txn 0.00345% + SEBI ₹10/crore + 18% GST on brokerage+txn.
Delivery only — no leverage.

## Disclaimer

This is a research/education project. Paper-trading results are simulated
and prove nothing about future performance. Do not trade real money based
on its output. The authors are not SEBI-registered investment advisers.
