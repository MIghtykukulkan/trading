# Trading Master Architecture

## System overview

Trading Master is a local Python application built around three execution
surfaces:

1. **Streamlit dashboard** - primary control plane and reporting UI.
2. **LangGraph agents** - Master orchestration and bounded Trader review.
3. **Paper engine** - deterministic candle processing and SQLite ledger updates.

The system uses Breeze for market data and session credentials. It uses LLM
providers for reasoning and Ollama embeddings for local vector memory. It is
paper-only: no order-placement API or broker-order tool is part of the runtime.

```mermaid
flowchart LR
    User[Operator] --> Dashboard[Streamlit dashboard]

    subgraph LocalApplication[Local Python application]
        Dashboard --> Master[Master LangGraph agent]
        Master --> Tools{Tool dispatcher}
        Tools --> Picker[Unusual activity picker]
        Tools --> Calendar[NSE calendar gate]
        Tools --> Research[RSS research]
        Tools --> Session[Paper session manager]
        Tools --> Reports[Ledger and analytics]
        Tools --> Proposal[Strategy proposal]

        Session --> Engine[Live paper engine]
        Engine --> ORB[ORB strategy]
        Engine --> VWAP[VWAP reclaim strategy]
        Engine --> SQLite[(SQLite master.sqlite3)]

        Picker --> Breeze[Breeze market-data client]
        Engine --> Breeze
        Calendar --> NSE[NSE holiday feed]
        Research --> News[Google News RSS]
        Research --> SQLite

        SQLite --> Outbox[Memory outbox]
        Outbox --> Chroma[(ChromaDB vector memory)]
        Reports --> Dashboard
        SQLite --> Dashboard
        Chroma --> Master
    end

    Master --> ChatProvider[Ollama / OpenAI / OpenRouter]
    Research --> Embeddings[Ollama embeddings]
    Embeddings --> Chroma
    Dashboard -->|approval| Proposal
    Proposal --> SQLite
```

## Core entry points

| Entry point | Responsibility |
|---|---|
| `dashboard.py` | Streamlit UI, model selection, session controls, reports, chat |
| `master.py` | Master LangGraph graph, tools, session thread, chat orchestration |
| `trader.py` | Trader sub-agent and legacy paper-strategy tools |
| `paper_engine.py` | Session lifecycle, candle polling, fills, risk, marks, reports |
| `picker.py` | Multiple NIFTY 100 pickers and ranked fallback, code/cache logic |
| `master_store.py` | SQLite schema and persistence APIs |
| `breeze_client.py` | Reusable Breeze client and process-local rate limits |
| `nse_calendar.py` | Holiday feed refresh and cached trading-day validation |
| `research.py` | RSS parsing, SQLite research records, Chroma embeddings |
| `model_providers.py` | Provider/model construction and token usage capture |

## Request flow

### Paper-session startup

```mermaid
sequenceDiagram
    participant O as Operator
    participant D as Dashboard
    participant M as Master session manager
    participant C as NSE calendar
    participant E as Paper engine
    participant B as Breeze
    participant S as SQLite

    O->>D: Start paper session
    D->>M: confirm_pending_action(start)
    M->>C: calendar_status(today)
    C-->>M: trading day / unavailable
    M->>E: run_live_paper_session(stop_event)
    E->>S: create_run and acquire lease
    E->>B: wait for first completed candle
    E->>B: scan candidates
    E->>S: save watchlist and session state

    loop Until stop or NSE close
        E->>B: fetch completed intraday bars
        E->>E: evaluate ORB and VWAP signals
        E->>S: open, mark, close, or recover positions
        E->>S: update heartbeat and equity snapshot
    end

    E->>S: complete run
    E->>S: enqueue daily learning event
```

The chat can create a pending start/stop action, but the action does not take
effect until the operator confirms it in the dashboard. A single-session SQLite
lease and heartbeat protect against concurrent dashboard owners.

Master and Trader provider/model selections are stored in Streamlit session
state and configured on the Agent orchestration page. They apply to the next
run; starting a paper session does not open a model-selection popup.

### Strategy evaluation

```mermaid
sequenceDiagram
    participant P as Picker
    participant E as Paper engine
    participant O as ORB module
    participant V as VWAP module
    participant S as SQLite

    P->>E: ranked candidate symbols
    loop Each polling cycle
        E->>E: filter completed 5-minute candles
        E->>O: find_entry(bars)
        O-->>E: entry / stop or no signal
        E->>V: find_entry(bars)
        V-->>E: entry / stop / VWAP or no signal
        E->>E: apply position, equity, and risk limits
        E->>S: open / mark / close trade
    end
```

ORB and VWAP reclaim are isolated modules. Each strategy can open at most one
position for a symbol/date combination. Both use the shared paper engine for
risk, quantity, cost, and lifecycle behavior.

### Research and memory

```mermaid
sequenceDiagram
    participant M as Master
    participant R as Research module
    participant RSS as Google News RSS
    participant S as SQLite
    participant E as Ollama embeddings
    participant C as ChromaDB

    M->>R: research kind
    R->>RSS: restricted query
    RSS-->>R: titles, summaries, links
    R->>S: save research_items
    R->>E: embed research text
    E-->>C: vectors and metadata
    R-->>M: cited items
    M->>C: similarity search
    C-->>M: documents and metadata
```

Closed-trade and daily-learning writes use the SQLite `memory_outbox`. Memory
processing is separate from the trade-close transaction. Failed events remain
queued and are retried with an attempt count and last error.

## Strategy rules

### NIFTY 100 picker

The picker compares same-day cumulative volume with the same candle position
from at least 10 preceding comparable sessions. Defaults require:

- relative volume at least 1.5x;
- absolute one-day move at least 2%;
- at most 25 selected symbols.

The Master can choose among four named selectors:

- `balanced_activity`: volume-confirmed movers with both default thresholds;
- `volume_surge`: strongest same-time cumulative volume surge;
- `momentum_leaders`: large same-day moves with at least normal volume;
- `best_available`: relaxed ranked fallback that considers all candidate rows
  when stricter selectors match nothing.

Approved proposals can change the relative-volume and absolute-move thresholds.
The picker caches the official constituent list for the session date and stock
code mappings for 30 days.

### ORB

- opening range: 09:15-09:30;
- entry: later completed candle closes above the opening-range high;
- prior candle must remain at or below the range high;
- entry cutoff: 14:00;
- stop: opening-range low.

### VWAP reclaim

- entry starts at 09:30;
- entry cutoff: 14:00;
- requires a completed bullish candle that crosses from at/below VWAP to above
  VWAP;
- stop: signal-candle low;
- entry extension above VWAP is capped by approval-gated settings.

### Shared paper-risk rules

- virtual capital: ₹100,000;
- maximum quantity risk: 1% of current equity per trade;
- maximum open positions: 5;
- target: 2R by default;
- default trade cost: 0.1% per side;
- candle exit ambiguity: stop first;
- closing-phase exits are evaluated using the latest available completed
  candles.

## SQLite model

The store is `data/master.sqlite3`. Tables include:

| Table | Purpose |
|---|---|
| `paper_runs` | Session status, progress, heartbeat, feed health |
| `paper_trades` | Strategy-tagged entry/exit ledger |
| `symbol_state` | Opening-range and run/symbol state |
| `position_marks` | Latest mark and unrealized P&L |
| `equity_snapshots` | Realized, unrealized, open-risk, and drawdown inputs |
| `session_lease` | Single active paper-session owner |
| `memory_outbox` | Durable Chroma write events |
| `learning_notes` | Daily and trade observations |
| `research_items` | Cited RSS research |
| `model_usage` | Provider/model input and output token totals |
| `strategy_proposals` | Pending, approved, and rejected tuning proposals |

Schema initialization is idempotent and includes small migrations for fields
added to existing databases. `master_store.py` owns database access.

## State and recovery

- Session startup creates a run and lease.
- A lease heartbeat renews while the paper-session thread is running.
- Startup interrupts stale runs when the application identifies them as
  abandoned.
- Stop requests set the engine stop event and request closing at latest
  available candles.
- Missing marks are preserved as incomplete/unmarked rather than treated as
  zero prices.
- Trade and memory writes are transactionally independent; the memory outbox
  is not part of the paper-trade close transaction.

## Breeze and API limits

The shared client:

- loads credentials from `Secrets.json`;
- creates a lazy Breeze session;
- reuses the client for matching credentials for six hours;
- hashes credentials for cache identity without persisting credentials.

The global historical-data limiter is configured for:

- 70 requests/minute;
- 4,500 requests/IST-day safety budget.

Picker concurrency is bounded to four workers. Live polling intervals scale
with watchlist size and target no more than approximately 10 market-data calls
per minute.

These counters are process-local. A restart or a second process can consume
additional account capacity. Parallel processes using shared credentials must
be avoided.

## LLM and provider boundaries

### Master

Uses LangGraph `StateGraph` with the tool node. The Master can:

- start/stop through a confirmation-gated tool;
- scan the market;
- retrieve news/disclosures/strategy research;
- read paper reports;
- search local memory;
- create bounded strategy proposals;
- ask the Trader sub-agent for a reflection.

### Trader

The Trader sub-agent receives the recorded paper ledger and is instructed to
mark interpretations as hypotheses. It has no trade-execution authority.

### Provider configuration

- Ollama runs locally and provides chat/model discovery.
- OpenAI and OpenRouter use API keys from `Secrets.json`.
- OpenRouter uses `https://openrouter.ai/api/v1`.
- Provider-reported token usage is aggregated in SQLite.
- Embedding usage is not tracked.
- Prompt/response content is not stored in the usage table.

## NSE time handling

The application sends Breeze request instants to UTC and converts response
candle timestamps to Asia/Kolkata (IST).

- timezone-aware values represent an instant;
- timezone-naive Breeze candle values are interpreted as NSE wall time;
- requests require timezone-aware Python datetime values.

The provider timestamp convention should be confirmed against the deployed
Breeze contract before live operational reliance.

## Security and privacy

- `Secrets.json` is excluded by Git and contains broker/API credentials.
- Credential values must not be written to SQLite, ChromaDB, logs, or reports.
- OpenAI/OpenRouter prompt/context is sent externally by explicit provider
  selection.
- The dashboard is local and has no authentication/access-control layer.
- Do not expose port 8501 beyond a trusted machine/network.
- Do not commit `.venv/`, `data/`, `logs/`, API logs, caches, or secrets.
- External RSS text is treated as untrusted content and is never executed.

## Testing

Tests are in `tests/` and use `unittest`.

Primary coverage areas:

- UTC/IST conversion;
- provider/model discovery and usage metadata;
- NSE calendar parsing/cache behavior;
- candle filtering and strategy signal behavior;
- paper risk, marks, trades, and analytics;
- SQLite outbox and stale runs;
- Breeze rate limiter and NIFTY picker performance.

Run:

```powershell
& '.\.venv\Scripts\python.exe' -m unittest discover -s tests -v
```

## Operational constraints

- NSE cash-session start: 09:15 IST.
- Dashboard start window: 09:15-15:30 IST.
- 15:45 is a reporting buffer, not a trade-start time.
- No Windows Task Scheduler registration is required or currently created.
- The dashboard process must remain alive for an open paper session.
- The calendar feed requires internet access, with a seven-day cached fallback
  policy for verified weekdays.
- The simulator does not model real broker fill quality or all taxes/charges.

## Extension guide

When adding a component:

1. Keep credential handling in `broker_secrets.py`.
2. Keep UTC/IST conversions in `market_time.py`.
3. Keep persistent schema changes in `master_store.py`.
4. Put deterministic live signal logic under `strategies/live/`.
5. Keep broker calls behind `breeze_client.py` or paper-engine integrations.
6. Add focused `unittest` coverage under `tests/`.
7. Update this document and `README.md` with any behavior, limit, or data-flow
   change.
