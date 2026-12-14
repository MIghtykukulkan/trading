"""LangGraph master agent for live paper trading, research, and local memory."""
import json
import os
import threading
from datetime import datetime, time as wall_time, timedelta, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from master_store import (
    analytics_report,
    approved_strategy_settings,
    create_proposal,
    get_run,
    initialize_store,
    interrupt_stale_runs,
    list_research_items,
    save_daily_learning,
    trade_report,
    update_run,
)
from paper_engine import run_live_paper_session
from picker import (
    PICKER_OPTIONS,
    list_market_pickers,
    scan_unusual_stocks,
)
from research import ingest_public_research, process_memory_outbox, recall
from trader import review_paper_results
from nse_calendar import calendar_status
from model_providers import ModelUsageCallback, build_chat_model


SYSTEM_PROMPT = (
    "You are Master, a LangGraph coordinator for a PAPER-ONLY Indian "
    "equity trading research system. Never submit, claim, or advise a live "
    "order. The daily session uses live market-data candles to simulate "
    "isolated ORB and VWAP-reclaim strategies; it is not a historical "
    "backtest. Paper capital is Rs 100,000, risk is capped at 1% equity per "
    "trade, and no more than five positions may be open. Store observations "
    "and research in local ChromaDB memory. Do not autonomously change "
    "strategy settings: submit a proposal and wait for dashboard approval. "
    "Approved settings may adjust target R (1.0–3.0), minimum relative "
    "volume (1.0–3.0), minimum absolute daily move (1.0–5.0), or VWAP "
    "maximum entry extension (0.1–1.5%). The 1% risk and five-position "
    "limits are fixed. For news, NSE disclosures, or strategy "
    "research, call the RSS research tools and cite the exact returned URLs "
    "and publication dates. Use list_market_pickers to inspect the available "
    "stock selectors, then choose the named picker that best fits the current "
    "session conditions. If balanced criteria return no picks, prefer "
    "best_available rather than inventing candidates. Never execute downloaded "
    "code. Be explicit when "
    "data is unavailable or a task fails. Starting or stopping a session "
    "only creates a pending dashboard request; do not claim the action is "
    "complete until the user confirms it there. Do not run or describe historical "
    "backtests unless the user specifically asks."
)
IST = timezone(timedelta(hours=5, minutes=30))


class PaperSessionManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._last_error: str | None = None
        self._pending_action: str | None = None
        self._pending_picker_name = "balanced_activity"

    def request_action(
        self,
        action: str,
        picker_name: str = "balanced_activity",
    ) -> str:
        if action not in {"start", "stop"}:
            raise ValueError(f"Unsupported session action: {action}")
        if picker_name not in PICKER_OPTIONS:
            raise ValueError(
                f"Unsupported picker '{picker_name}'. "
                f"Choose one of: {', '.join(PICKER_OPTIONS)}"
            )
        with self._lock:
            self._pending_action = action
            self._pending_picker_name = picker_name
        verb = "start" if action == "start" else "stop"
        return (
            f"Master requested to {verb} the paper session. Confirm or cancel "
            "this request in the dashboard before it takes effect."
        )

    def pending_action(self) -> str | None:
        with self._lock:
            return self._pending_action

    def pending_picker_name(self) -> str:
        with self._lock:
            return self._pending_picker_name

    def cancel_pending_action(self) -> None:
        with self._lock:
            self._pending_action = None
            self._pending_picker_name = "balanced_activity"

    def confirm_pending_action(self) -> str:
        with self._lock:
            action = self._pending_action
            picker_name = self._pending_picker_name
            self._pending_action = None
            self._pending_picker_name = "balanced_activity"
        if action == "start":
            return self.start(picker_name)
        if action == "stop":
            return self.stop()
        return "There is no pending paper-session action to confirm."

    def start(self, picker_name: str = "balanced_activity") -> str:
        if picker_name not in PICKER_OPTIONS:
            raise ValueError(f"Unsupported picker '{picker_name}'.")
        now = datetime.now(IST)
        calendar = calendar_status(now.date())
        if not calendar["available"]:
            return str(calendar["message"])
        if not calendar["trading_day"]:
            return f"Today is not an NSE trading day: {calendar.get('holiday') or 'weekend'}."
        if not (
            wall_time(9, 15) <= now.time().replace(tzinfo=None) <= wall_time(15, 30)
        ):
            return "Start the live paper session between 09:15 and 15:30 IST."
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return "A live paper session is already running."
            self._stop_event = threading.Event()
            self._last_error = None
            self._thread = threading.Thread(
                target=self._run,
                args=(self._stop_event, picker_name),
                name="master-paper-session",
                daemon=True,
            )
            self._thread.start()
        return "Live paper session started. Progress is visible on the dashboard."

    def stop(self) -> str:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return "No live paper session is running."
            if self._stop_event is not None:
                self._stop_event.set()
        return "Stop requested. The session will close open simulated positions using the latest available candles."

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def last_error(self) -> str | None:
        return self._last_error

    def _run(
        self,
        stop_event: threading.Event,
        picker_name: str = "balanced_activity",
    ) -> None:
        try:
            run_id = run_live_paper_session(
                stop_event,
                picker_name=picker_name,
            )
            run = get_run(run_id)
            if run is None:
                return
            session_trades = [
                trade
                for trade in trade_report()["trades"]
                if trade["session_date"] == run["session_date"]
            ]
            closed = [trade for trade in session_trades if trade["status"] == "closed"]
            open_count = sum(trade["status"] == "open" for trade in session_trades)
            session_pnl = sum(float(trade["realized_pnl"] or 0) for trade in closed)
            wins = sum(1 for trade in closed if float(trade["realized_pnl"] or 0) > 0)
            strategies = ", ".join(sorted({
                str(trade["strategy"]) for trade in session_trades
            })) or "none"
            facts = (
                f"Paper session {run['session_date']}: "
                f"{len(session_trades)} simulated trades, "
                f"{len(closed)} closed, {open_count} still open, {wins} wins, "
                f"{len(closed) - wins} losses, realized P&L Rs {session_pnl:.2f}. "
                f"Strategies: {strategies}, using picker candidates. "
                "This is observation, not proof of future performance."
            )
            save_daily_learning(run_id, run["session_date"], facts)
            memory_result = process_memory_outbox(limit=1000)
            if memory_result["errors"]:
                self._last_error = (
                    "Paper session completed; ChromaDB memory processing failed "
                    "and has been queued for retry: "
                    + "; ".join(memory_result["errors"])
                )
                update_run(
                    run_id,
                    status="completed_with_errors",
                    detail=self._last_error,
                    finished=True,
                )
        except Exception as error:
            self._last_error = str(error)


SESSION_MANAGER = PaperSessionManager()
initialize_store()
interrupt_stale_runs()


@tool
def start_live_paper_session(
    picker_name: str = "balanced_activity",
) -> str:
    """Request a paper session start with a named picker; dashboard confirmation is required."""
    return SESSION_MANAGER.request_action("start", picker_name)


@tool
def stop_live_paper_session() -> str:
    """Request a paper session stop; dashboard confirmation is required."""
    return SESSION_MANAGER.request_action("stop")


@tool
def get_paper_performance_report() -> str:
    """Return persistent paper trades, realized and unrealized results, and open positions."""
    return json.dumps(
        {"ledger": trade_report(), "analytics": analytics_report()},
        indent=2,
        default=str,
    )


@tool
def get_paper_analytics_report() -> str:
    """Return drawdown, profit factor, and per-strategy/per-stock paper results."""
    return json.dumps(analytics_report(), indent=2, default=str)


@tool
def scan_market_activity(picker_name: str = "balanced_activity") -> str:
    """Run a named NIFTY 100 picker against completed same-day intraday candles."""
    settings = approved_strategy_settings()
    return scan_unusual_stocks(
        min_relative_volume=settings["min_relative_volume"],
        min_absolute_move_pct=settings["min_absolute_move_pct"],
        picker_name=picker_name,
    )


@tool
def research_market_news() -> str:
    """Find recent Indian market news from RSS and store its citations in memory."""
    items = ingest_public_research("news")
    return _format_research_items(items)


@tool
def research_intraday_strategies() -> str:
    """Find public Indian-market intraday strategy articles; never download code."""
    items = ingest_public_research("strategy")
    return _format_research_items(items)


@tool
def research_nse_disclosures() -> str:
    """Find recent official NSE corporate disclosures and store their citations."""
    items = ingest_public_research("disclosures")
    return _format_research_items(items)


@tool
def refresh_nse_holiday_calendar() -> str:
    """Refresh the official NSE trading holiday calendar used to gate sessions."""
    status = calendar_status(datetime.now(IST).date(), force_refresh=True)
    if not status["available"] or status["stale"]:
        raise RuntimeError(str(status["message"]))
    return json.dumps(status, indent=2)


def _format_research_items(items: list[dict[str, Any]]) -> str:
    if not items:
        return "The RSS search returned no articles."
    lines = []
    for item in items[:10]:
        lines.append(
            f"- {item['title']} ({item['published_at'] or 'date unavailable'})\n"
            f"  {item['summary']}\n  Source: {item['url']}"
        )
    return "\n".join(lines)


@tool
def search_master_memory(query: str) -> str:
    """Search local ChromaDB for prior paper lessons and sourced research."""
    documents = recall(query)
    if not documents:
        return "No matching local memory was found."
    return "\n\n".join(
        f"{document.page_content}\nMetadata: {json.dumps(document.metadata)}"
        for document in documents
    )


@tool
def propose_strategy_adjustment(
    title: str,
    rationale: str,
    evidence: str,
    target_r_multiple: float | None = None,
    min_relative_volume: float | None = None,
    min_absolute_move_pct: float | None = None,
    vwap_max_extension_pct: float | None = None,
) -> str:
    """Create an approval-gated adjustment to supported picker or strategy settings."""
    parameters = {
        key: value
        for key, value in {
            "target_r_multiple": target_r_multiple,
            "min_relative_volume": min_relative_volume,
            "min_absolute_move_pct": min_absolute_move_pct,
            "vwap_max_extension_pct": vwap_max_extension_pct,
        }.items()
        if value is not None
    }
    if not parameters:
        raise ValueError("Specify at least one supported strategy parameter.")
    bounds = {
        "target_r_multiple": (1.0, 3.0),
        "min_relative_volume": (1.0, 3.0),
        "min_absolute_move_pct": (1.0, 5.0),
        "vwap_max_extension_pct": (0.1, 1.5),
    }
    for key, value in parameters.items():
        lower, upper = bounds[key]
        if not lower <= value <= upper:
            raise ValueError(f"{key} must be between {lower} and {upper}.")
    known_urls = {
        str(item["url"])
        for item in list_research_items(limit=100)
    }
    if not any(url in evidence for url in known_urls):
        raise ValueError("A proposal must cite a URL retrieved by the research tools.")
    proposal_id = create_proposal(
        title,
        rationale,
        evidence,
        parameters,
    )
    return (
        f"Created pending proposal #{proposal_id}. It will not affect paper "
        "sessions until you approve it in the dashboard."
    )


def _trader_review_tool(provider: str, model_name: str):
    @tool
    def ask_trader_to_review_paper_results(question: str) -> str:
        """Ask the Trader sub-agent to reflect on recorded paper-only facts."""
        report = json.dumps(trade_report(), indent=2, default=str)
        return review_paper_results(
            f"User question: {question}\n\nPaper ledger:\n{report}",
            provider=provider,
            model_name=model_name,
        )

    return ask_trader_to_review_paper_results


def build_graph(
    master_model: str | None = None,
    trader_model: str | None = None,
    master_provider: str | None = None,
    trader_provider: str | None = None,
):
    master_provider = master_provider or os.environ.get("MASTER_MODEL_PROVIDER", "ollama")
    trader_provider = trader_provider or os.environ.get("TRADER_MODEL_PROVIDER", "ollama")
    default_model = os.environ.get("OLLAMA_MODEL", "llama3.1")
    master_model = (
        master_model
        or os.environ.get("MASTER_MODEL_NAME")
        or os.environ.get("OLLAMA_MASTER_MODEL", default_model)
    )
    trader_model = (
        trader_model
        or os.environ.get("TRADER_MODEL_NAME")
        or os.environ.get("OLLAMA_TRADER_MODEL", default_model)
    )
    model = build_chat_model(master_provider, master_model)
    trader_review = _trader_review_tool(trader_provider, trader_model)
    usage_callback = ModelUsageCallback(master_provider, master_model)
    tools = [
        start_live_paper_session,
        stop_live_paper_session,
        get_paper_performance_report,
        get_paper_analytics_report,
        scan_market_activity,
        list_market_pickers,
        research_market_news,
        research_intraday_strategies,
        research_nse_disclosures,
        refresh_nse_holiday_calendar,
        search_master_memory,
        propose_strategy_adjustment,
        trader_review,
    ]
    model_with_tools = model.bind_tools(tools)

    def call_model(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        return {
            "messages": [
                model_with_tools.invoke(
                    messages,
                    config={"callbacks": [usage_callback]},
                )
            ]
        }

    workflow = StateGraph(MessagesState)
    workflow.add_node("master", call_model)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_edge(START, "master")
    workflow.add_conditional_edges("master", tools_condition)
    workflow.add_edge("tools", "master")
    return workflow.compile()


def main() -> None:
    graph = build_graph()
    print("Master paper-trading agent ready. Type 'exit' to quit.")
    while True:
        try:
            prompt = input("\nYou: ").strip()
        except EOFError:
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if not prompt:
            continue
        result = graph.invoke({"messages": [HumanMessage(content=prompt)]})
        print(f"\nMaster: {result['messages'][-1].content}")


if __name__ == "__main__":
    main()
