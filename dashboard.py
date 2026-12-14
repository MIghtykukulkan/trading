"""Master-only Streamlit control panel for live paper trading."""
import os
from datetime import datetime, time as wall_time, timedelta, timezone

import streamlit as st

from master import SESSION_MANAGER, build_graph
from master_store import (
    analytics_report,
    decide_proposal,
    export_trades_csv,
    latest_run,
    list_learning_notes,
    list_proposals,
    list_research_items,
    trade_report,
)
from nse_calendar import calendar_status


IST = timezone(timedelta(hours=5, minutes=30))


st.set_page_config(page_title="Trading Master", page_icon="📊", layout="wide")
st.title("Trading Master")
st.caption(
    "Live market data, simulated paper trades only — no real orders or "
    "historical backtest runs."
)

page = st.sidebar.radio("Page", ["Paper dashboard", "Agent orchestration"])
if page == "Agent orchestration":
    chat_model = os.environ.get("OLLAMA_MODEL", "llama3.1")
    embedding_model = os.environ.get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    st.header("Agents, models & orchestration")
    st.caption("All model calls use the configured local Ollama service.")

    st.subheader("Agents and components")
    st.dataframe(
        [
            {
                "Component": "Master",
                "Role": "LangGraph coordinator and dashboard chat",
                "Model": chat_model,
            },
            {
                "Component": "Picker",
                "Role": "NIFTY 100 volume/movement scanner tool",
                "Model": "No LLM",
            },
            {
                "Component": "Live paper engine",
                "Role": "Candle polling, risk checks, simulated position management",
                "Model": "No LLM",
            },
            {
                "Component": "ORB strategy",
                "Role": "Opening-range breakout signal module",
                "Model": "No LLM",
            },
            {
                "Component": "VWAP reclaim strategy",
                "Role": "Volume-weighted reclaim signal module",
                "Model": "No LLM",
            },
            {
                "Component": "Trader review",
                "Role": "Paper-results reflection sub-agent",
                "Model": chat_model,
            },
            {
                "Component": "Research memory",
                "Role": "ChromaDB embeddings and retrieval",
                "Model": embedding_model,
            },
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(f"Ollama endpoint: {ollama_url} · No OpenAI model is configured.")

    st.subheader("Orchestration flow")
    st.graphviz_chart(
        """
        digraph TradingMaster {
            rankdir=LR;
            graph [bgcolor="transparent"];
            node [shape=box, style="rounded,filled", fillcolor="#e8f0fe"];
            Master -> Picker [label="scan candidates"];
            Master -> "Research and news" [label="retrieve citations"];
            Master -> "SQLite and ChromaDB" [label="report / memory"];
            Master -> "Live paper engine" [label="start / stop"];
            "Live paper engine" -> ORB [label="completed candles"];
            "Live paper engine" -> "VWAP reclaim" [label="completed candles"];
            ORB -> "SQLite paper ledger" [label="simulated trades"];
            "VWAP reclaim" -> "SQLite paper ledger" [label="simulated trades"];
            "SQLite paper ledger" -> "Trader review" [label="recorded results"];
            "Trader review" -> Master [label="bounded reflection"];
            Master -> "Pending proposal" [label="approval-gated tuning"];
            "Pending proposal" -> "User approval" [label="dashboard"];
        }
        """
    )
    st.info(
        "The engine makes no broker order-placement calls. The picker provides "
        "candidate symbols; each paper strategy writes its own strategy-tagged "
        "trades. Parameter proposals do nothing until you approve them."
    )
    st.stop()

if "master_messages" not in st.session_state:
    st.session_state.master_messages = []

calendar = calendar_status(datetime.now(IST).date())


def _session_open() -> bool:
    now = datetime.now(IST)
    return (
        bool(calendar["available"])
        and bool(calendar["trading_day"])
        and wall_time(9, 15) <= now.time().replace(tzinfo=None) <= wall_time(15, 30)
    )

if st.sidebar.button("Refresh NSE holiday calendar", use_container_width=True):
    calendar = calendar_status(datetime.now(IST).date(), force_refresh=True)
    if calendar["available"] and not calendar["stale"]:
        st.sidebar.success("NSE holiday calendar refreshed.")
    elif calendar["available"]:
        st.sidebar.warning(str(calendar["message"]))
    else:
        st.sidebar.error(str(calendar["message"]))

if not calendar["available"]:
    st.error(str(calendar["message"]))
elif calendar["stale"]:
    st.warning(str(calendar["message"]))
elif calendar["holiday"]:
    st.info(f"NSE is closed today: {calendar['holiday']}.")
else:
    st.caption(f"NSE calendar: {calendar['message']}")

left, right = st.columns(2)
with left:
    if st.button(
        "Start live paper session",
        type="primary",
        disabled=SESSION_MANAGER.is_running() or not _session_open(),
        use_container_width=True,
    ):
        st.info(SESSION_MANAGER.start())
with right:
    if st.button(
        "Stop paper session",
        disabled=not SESSION_MANAGER.is_running(),
        use_container_width=True,
    ):
        st.info(SESSION_MANAGER.stop())

if not _session_open() and not SESSION_MANAGER.is_running():
    st.caption(
        "Start is enabled only on a verified NSE trading day from 09:15–15:30 IST."
    )


@st.fragment(run_every=5)
def render_live_report():
    run = latest_run()
    report = trade_report()
    analytics = analytics_report()

    st.subheader("Session status")
    if run is None:
        st.info("No paper session has been run yet.")
    else:
        st.write(
            f"**Run #{run['id']} · {run['session_date']} · {run['status']}**"
        )
        st.progress(
            int(run["progress"]),
            text=run["detail"] or "Waiting for progress",
        )
        if run["symbols"]:
            st.caption("Watchlist: " + ", ".join(run["symbols"]))
        health_col1, health_col2, health_col3 = st.columns(3)
        health_col1.caption(f"Last heartbeat: {run['last_heartbeat_at'] or 'not recorded'}")
        health_col2.caption(f"Last candles: {run['last_data_at'] or 'not recorded'}")
        health_col3.caption(
            f"Feed errors: {run['consecutive_errors']} consecutive / "
            f"{run['total_errors']} total"
        )
        if run["last_feed_error"]:
            st.warning(f"Latest market-data error: {run['last_feed_error']}")
    if SESSION_MANAGER.last_error():
        st.error(SESSION_MANAGER.last_error())

    st.subheader("Paper performance")
    realized = float(report["realized_pnl"] or 0)
    first, second, third, fourth, fifth = st.columns(5)
    first.metric("Realized P&L", f"₹{realized:,.2f}")
    second.metric("Closed trades", int(report["closed_count"] or 0))
    third.metric("Wins / losses", f"{int(report['wins'] or 0)} / {int(report['losses'] or 0)}")
    fourth.metric("Open positions", len(report["open_positions"]))
    fifth.metric("Max drawdown", f"₹{analytics['max_drawdown']:,.2f}")

    analytics_col1, analytics_col2 = st.columns(2)
    with analytics_col1:
        st.markdown("**By strategy**")
        if analytics["by_strategy"]:
            st.dataframe(
                [
                    {"strategy": name, **values}
                    for name, values in analytics["by_strategy"].items()
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("No closed simulated trades yet.")
    with analytics_col2:
        st.markdown("**By symbol**")
        if analytics["by_symbol"]:
            st.dataframe(
                [
                    {"symbol": name, **values}
                    for name, values in analytics["by_symbol"].items()
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("No closed simulated trades yet.")
    st.download_button(
        "Download complete trade history (CSV)",
        data=export_trades_csv(),
        file_name="paper_trades.csv",
        mime="text/csv",
    )

    if report["open_positions"]:
        st.markdown("**Open simulated positions**")
        st.dataframe(
            report["open_positions"],
            hide_index=True,
            use_container_width=True,
        )
    if report["trades"]:
        st.markdown("**Recent simulated trades**")
        st.dataframe(
            report["trades"],
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("Learning and research memory"):
        notes = list_learning_notes()
        if notes:
            for note in notes:
                st.markdown(
                    f"**{note['created_at']} · {note['category']}**\n\n"
                    f"{note['content']}"
                )
        else:
            st.caption("No learning notes stored yet.")
        research = list_research_items()
        if research:
            st.markdown("**Sourced research**")
            for item in research:
                st.markdown(
                    f"- [{item['title']}]({item['url']}) — "
                    f"{item['published_at'] or 'date unavailable'}"
                )

    st.subheader("Strategy proposals — approval required")
    proposals = list_proposals()
    if not proposals:
        st.caption("The master has not proposed a strategy adjustment.")
    for proposal in proposals:
        with st.container(border=True):
            st.markdown(
                f"**#{proposal['id']} · {proposal['title']} · "
                f"{proposal['status']}**"
            )
            st.write(proposal["rationale"])
            st.write(proposal["evidence"])
            st.json(proposal["parameters"])
            if proposal["status"] == "pending":
                approve_col, reject_col = st.columns(2)
                if approve_col.button(
                    "Approve",
                    key=f"approve_{proposal['id']}",
                ):
                    decide_proposal(proposal["id"], "approved")
                    st.rerun()
                if reject_col.button(
                    "Reject",
                    key=f"reject_{proposal['id']}",
                ):
                    decide_proposal(proposal["id"], "rejected")
                    st.rerun()


render_live_report()

st.divider()
st.subheader("Talk to Master")
for message in st.session_state.master_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input(
    "Ask for market news, strategy research, a paper-trade report, or start/stop the session"
)
if prompt:
    st.session_state.master_messages.append(
        {"role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        status = st.status("Master is working...", expanded=True)
        response_text = ""
        try:
            graph = build_graph()
            for update in graph.stream(
                {"messages": st.session_state.master_messages},
                stream_mode="updates",
            ):
                if "master" in update:
                    messages = update["master"].get("messages", [])
                    if messages:
                        message = messages[-1]
                        calls = getattr(message, "tool_calls", [])
                        if calls:
                            names = ", ".join(call["name"] for call in calls)
                            status.update(
                                label=f"Master is running: {names}",
                                state="running",
                            )
                        elif message.content:
                            response_text = str(message.content)
                elif "tools" in update:
                    status.update(
                        label="Tool step complete; Master is continuing",
                        state="running",
                    )
        except Exception as error:
            status.update(label="Master task failed", state="error")
            st.exception(error)
        else:
            status.update(label="Master response ready", state="complete")
            st.markdown(response_text)
            st.session_state.master_messages.append(
                {"role": "assistant", "content": response_text}
            )
