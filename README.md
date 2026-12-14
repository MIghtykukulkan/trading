# Local Trading Master

A local, paper-only trading research system. The Master LangGraph agent
coordinates NIFTY 100 stock selection, intraday paper execution, public market
research, and persistent learning memory. **It does not submit real orders.**

## What the daily paper session does

Start the session from the dashboard on an NSE weekday during **09:15–15:30
IST**. Keep the dashboard process and computer running. The Master:

1. Scans the NIFTY 100 using the latest *completed* daily candles and selects
   up to 25 stocks whose volume is at least 1.5× their preceding 20-session
   average and whose absolute move is at least 2%.
2. Polls 5-minute market-data candles for those candidates and simulates two
   isolated long-only strategies:
   - **ORB:** uses the 09:15–09:30 range, enters on a completed candle
     crossing above the range high, and sets the stop at the range low.
   - **VWAP reclaim:** enters on a completed bullish candle crossing from at
     or below session VWAP to above VWAP; the signal-candle low is the stop.
   Both target 2R by default and exit at the stop/target or during the closing
   part of the session. Each strategy can open at most one position per symbol
   per day.
3. Persists simulated entries, exits, and realized P&L in SQLite. The portfolio
   starts with ₹100,000 virtual capital, risks at most 1% of equity per trade,
   and allows at most five open positions. The simulation includes 0.1% costs
   per side; stop-first handling is used when a candle touches both stop and
   target.
4. Stores each closed simulated trade in local ChromaDB memory immediately,
   stores a daily observation at session end, and can ask the Trader sub-agent
   to reflect on the recorded paper results.

The Master uses no historical backtest results to open daily positions. The
older Kotegawa and ORB command-line modules remain in `strategies/paper/` but
are not exposed by the Master dashboard.

## Research and learning

- **Market news** and **intraday strategy research** use public Google News
  RSS search results restricted to selected Indian financial publishers,
  including LiveMint, BusinessLine, Economic Times, Moneycontrol, Financial
  Express, and CNBC-TV18.
- **NSE disclosures** use a separate query restricted to `nseindia.com`.
  Returned titles, dates, summaries, and source URLs are stored locally and
  cited in Master responses.
- Research descriptions and paper-session observations are embedded with the
  local Ollama `nomic-embed-text` model and persisted in `data/chroma/`.
- The SQLite ledger and Chroma data live under `data/`; they are ignored by
  Git. Breeze credentials are loaded from root `Secrets.json` and are never
  written to the research memory.
- The Master may create a **pending strategy proposal**. Proposals do not
  change behavior until approved in the dashboard. Approval can adjust target
  R (1.0–3.0), minimum relative volume (1.0–3.0×), or minimum absolute daily
  move (1.0–5.0%), or maximum VWAP entry extension (0.1–1.5%). The 1% risk
  and five-position limits are fixed.
- The Master summarizes and cites research; it does not download or execute
  internet code.

## Project layout

```text
master.py                         Master LangGraph agent and session controls
dashboard.py                      Master-only Streamlit UI
paper_engine.py                   Multi-strategy live-candle paper simulator
master_store.py                   SQLite ledger, reports, and proposals
research.py                       RSS ingestion and ChromaDB memory
nse_calendar.py                   NSE holiday checks, cache, and session gate
picker.py                         NIFTY 100 unusual-activity picker
trader.py                         Trader sub-agent and legacy strategy tools
broker_secrets.py                 Validates and loads Secrets.json
strategies/live/                  Isolated live ORB and VWAP-reclaim strategies
strategies/paper/                 Older standalone paper/backtest scripts
data/                             Ignored database, calendar cache, and memory
Secrets.json                      Local Breeze credentials; do not commit
```

## Setup

Use Python 3.10 or later. From the project directory:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create `Secrets.json` in the project root:

```json
{
  "API_KEY": "your-breeze-api-key",
  "API_SECRET": "your-breeze-api-secret",
  "SESSION_TOKEN": "your-breeze-session-token"
}
```

The file is excluded by `.gitignore`. Keep its values private. A valid Breeze
session and permission to retrieve market data are required for picker scans
and paper sessions. The system uses market-data endpoints only.

Install Ollama, start its local service, and pull the chat and embedding
models:

```powershell
$env:OLLAMA_MODEL = "llama3.1"
$env:OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
$env:OLLAMA_BASE_URL = "http://localhost:11434"
ollama pull llama3.1
ollama pull nomic-embed-text
```

The picker also downloads the official NIFTY 100 constituent list. Research
retrieval requires public internet access.

## Run the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

The dashboard is the sole interaction point:

- Start or stop the intraday paper session.
- Follow session progress, feed heartbeat/errors, candidate symbols,
  strategy-tagged trades, open positions, P&L, and drawdown.
- Compare results per strategy and per symbol, and download the complete
  trade history as CSV.
- Ask Master for market news, strategy research, prior memory, or a report.
- Review, approve, or reject pending strategy proposals.
- Use the **Agent orchestration** page to see the agents, local Ollama models,
  and the hand-off flow.

Starting is enabled only on verified NSE trading days from 09:15 to 15:30
IST. The dashboard retrieves the official NSE trading holiday feed and caches
it under `data/`; if the feed is unavailable, the session is blocked unless a
cache refreshed within the last seven days is available. The **Refresh NSE
holiday calendar** button reports whether the refresh actually succeeded. You chose
dashboard-controlled startup, so the session must be started manually each
trading day; no Windows Task Scheduler task is registered. **15:45 IST is only
an end-of-day reporting time** (the NSE cash session closes at 15:30 and the
buffer allows final data to settle); it is not the time to start paper trades.

## Run Master from the terminal

```powershell
.\.venv\Scripts\python.exe master.py
```

## Safety and limitations

- Paper trading only: there are no order-placement tools in the Master agent.
- An open paper session needs the dashboard process and computer to remain
  running. Stopping the session asks the simulator to close open positions
  using the latest available candles.
- Market-data APIs can be delayed, incomplete, rate-limited, or unavailable.
  Requests are retried and feed errors/last-data timestamps are shown in the
  session status; missing data is not treated as a successful trade. Stale
  running sessions are marked interrupted on application startup.
- The simulator uses candle-based fills and does not model queue position,
  partial fills, market impact, or all taxes and charges. Results are not
  predictions of real trading performance.
- News and strategy search results are external material. The agent stores
  citations and summaries only; it does not execute external code.

## Completed roadmap items

- Added independent live ORB and VWAP-reclaim paper strategies with a shared,
  fixed 1%-per-trade risk budget and five-position cap.
- Added the official NSE holiday-feed calendar gate, refresh control, cached
  fallback policy, feed heartbeat/error counters, retries, and stale-run
  detection.
- Added drawdown and per-strategy/per-symbol reports plus full CSV export.
- Expanded cited research sources and added an NSE-disclosures query.
- Added approval-gated VWAP entry-extension tuning and an Agent orchestration
  page showing components, local models, and their flow.

## Future plans

- Add sector and market-regime labels to reports so strategy results can be
  compared in context without automatically changing strategy behavior.
- Build durable restart/reconnect handling that reconciles missed candles and
  identifies any unrecovered simulated positions explicitly.
- Add configurable notification delivery for session start/stop, prolonged
  feed failures, and completed daily reports; notifications must never trigger
  trades or approve proposals.
- Add a user-reviewed corporate-action and event calendar to flag paper trades
  affected by splits, results, or other material events.
- Add authentication and access controls before exposing the dashboard beyond
  the local machine.
- on the orchestration page, allow user to pick available models
