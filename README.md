# Trading Master

Trading Master is a local, paper-only intraday research application for Indian
equities. It combines a LangGraph **Master** agent, a Streamlit dashboard,
NIFTY 100 activity screening, live-candle paper execution, cited public
research, and local learning memory.

> **Safety:** the application does not place real orders. Breeze is used for
> market-data and account-context features only.

## Features

- Dashboard-controlled paper sessions for verified NSE trading days.
- Two live-candle strategies:
  - opening-range breakout (ORB);
  - VWAP reclaim.
- Multiple NIFTY 100 pickers: balanced activity, volume surge, momentum
  leaders, and a ranked best-available fallback; the Master chooses a named
  picker for each scan/session.
- Model/provider configuration in the Agent orchestration page. Saved choices
  apply to the next run and no popup is shown when a session starts.
- Fixed 1% virtual equity risk per trade and five-open-position limit.
- SQLite trade ledger, session leases, progress, equity marks, proposals,
  research citations, model usage, and retryable memory outbox.
- ChromaDB vector memory with Ollama embeddings.
- Ollama, OpenAI, and OpenRouter chat-provider support.
- RSS market news, intraday strategy research, and NSE-disclosure retrieval.
- Approval-gated strategy parameter proposals.
- CSV export and strategy/symbol/mark-to-market performance reports.

## Quick start

Use Python 3.10 or later.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create `Secrets.json` in the project root:

```json
{
  "API_KEY": "your-breeze-api-key",
  "API_SECRET": "your-breeze-api-secret",
  "SESSION_TOKEN": "your-breeze-session-token",
  "OPENAI_API_KEY": "optional",
  "OPENROUTER_AI_API_KEY": "optional"
}
```

`Secrets.json` is intentionally ignored. The only required keys for Breeze
data access are `API_KEY`, `API_SECRET`, and `SESSION_TOKEN`.
`OPENROUTER_API_KEY` is also accepted as an alias for the OpenRouter key.

Start the dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Configure the Master and Trader providers/models on the **Agent
orchestration** page. Saving changes does not interrupt the current run and
the next chat/session will use them. Start a session only on a verified NSE
trading day between 09:15 and 15:30 IST. Keep the dashboard process and
computer running.

Run the Master as a terminal agent:

```powershell
.\.venv\Scripts\python.exe master.py
```

## Ollama setup

Install Ollama, start its service, and pull the chat and embedding models:

```powershell
ollama pull llama3.1
ollama pull nomic-embed-text
```

Optional environment variables:

```text
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1
OLLAMA_MASTER_MODEL=llama3.1
OLLAMA_TRADER_MODEL=llama3.1
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
MASTER_MODEL_PROVIDER=ollama
TRADER_MODEL_PROVIDER=ollama
MASTER_MODEL_NAME=
TRADER_MODEL_NAME=
```

OpenAI and OpenRouter selections send prompt and conversation context to the
selected external provider. Master models used for tool orchestration must
support tool calling.

## Run a paper session

1. Verify `Secrets.json`, Ollama/provider configuration, and the NSE calendar.
2. Open the dashboard and start the session.
3. Wait for the first completed 5-minute candle.
4. The picker compares same-day cumulative volume with the preceding sessions
   at the same time of day.
5. The paper engine polls selected symbols and processes ORB/VWAP signals.
6. Stop the session explicitly or let normal end-of-day handling complete it.

Default limits:

- virtual capital: ₹100,000;
- maximum risk: 1% of equity per trade;
- maximum open positions: 5;
- target: 2R;
- 0.1% modeled cost per side;
- candle ambiguity: stop-first when one candle touches both stop and target;
- maximum picker candidates: 25.

An open paper session depends on the dashboard process remaining alive.
Missing or stale candles are shown explicitly; they are not converted into
successful trades or zero prices.

## Project layout

```text
dashboard.py          Streamlit UI and dashboard session controls
master.py             LangGraph Master agent and tool definitions
trader.py             Trader sub-agent and legacy paper-strategy tools
paper_engine.py       Candle polling and paper-position lifecycle
picker.py             NIFTY 100 unusual-volume/activity scanner

breeze_client.py      Lazy Breeze client, API budget, and rate limiter
broker_secrets.py     Secrets.json validation and credential loading
market_time.py        UTC/NSE timestamp conversions
nse_calendar.py       NSE holiday feed, cache, and trading-day gate

master_store.py       SQLite schema, ledger, reports, leases, and outbox
research.py           RSS retrieval, research storage, and Chroma memory
model_providers.py    Ollama/OpenAI/OpenRouter models and usage callbacks
ollama_models.py      Local Ollama model discovery

strategies/live/      Live-candle ORB and VWAP-reclaim signal modules
strategies/paper/     Legacy standalone paper/backtest modules
tests/                Unit tests for market time, providers, picker,
                      calendar, paper engine, and related behavior
data/                 Runtime SQLite, calendar cache, picker cache, Chroma
logs/                 Optional runtime logs
Secrets.json          Local credentials (ignored)
README.md             User guide
ARCHITECTURE.md       Technical architecture and data-flow documentation
```

Runtime data, virtual environments, logs, caches, and credentials are ignored
by Git. Keep them outside source-control commits.

## Tests

Run the test suite from the project root:

```powershell
& '.\.venv\Scripts\python.exe' -m unittest discover -s tests -v
```

## Architecture and operations

See [ARCHITECTURE.md](ARCHITECTURE.md) for:

- component diagram;
- runtime data flow;
- SQLite and ChromaDB responsibilities;
- strategy and risk rules;
- Breeze/API throttling;
- security and privacy boundaries;
- restart/recovery behavior;
- known limitations.

## Known limitations

- Market-data APIs may be delayed, incomplete, or unavailable.
- Request counters are process-local, not account-wide.
- Independent processes sharing Breeze credentials can consume the same quota.
- Breeze timestamp behavior should be confirmed against the provider contract.
- Simulated fills do not model queue priority, partial fills, slippage,
  broker taxes, or every exchange charge.
- ChromaDB memory writes are separate from SQLite trade transactions and are
  recovered through the durable SQLite outbox.
- External news/research is stored and cited; downloaded code is never run.
- Internet-facing authentication and access control are not implemented.

## Planned work

- Optional sector and market-regime context for reports.
- Broker account "My Data" holdings/funds view.
- Configurable notifications that cannot trigger trades or approve proposals.
- Stronger restart/reconnect reconciliation for missed candles.
- Corporate-action and event annotations.
