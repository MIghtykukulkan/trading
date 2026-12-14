import os
import subprocess
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from broker_secrets import load_breeze_secrets
from model_providers import ModelUsageCallback, build_chat_model
from picker import pick_unusual_stocks
from strategies.paper.kotegawa_paper import run_kotegawa_strategy
from strategies.paper.orb_paper import run_orb_strategy


ROOT = Path(__file__).resolve().parent
SCRIPT_TIMEOUT_SECONDS = 600
SCRIPT_FILES = {"myapp.py"}
SYSTEM_PROMPT = (
    "You are a trading research assistant. Use the Kotegawa and ORB "
    "paper strategy tools only when asked. To scan for today's unusual "
    "NIFTY 100 activity, call pick_unusual_stocks. If the user asks to run "
    "a strategy on the picks, pass the returned symbols to that strategy's "
    "symbols argument. If there are no picks, do not substitute the default "
    "strategy universe. These strategies return paper/backtest results and "
    "never place orders. The account snapshot prints sensitive financial "
    "data locally; its output is not sent back into this conversation."
)


def _run_script(filename: str) -> str:
    if filename not in SCRIPT_FILES:
        return f"ERROR: Script is not allowed: {filename}."
    try:
        load_breeze_secrets()
    except RuntimeError as error:
        return f"ERROR: {error}"

    script = ROOT / filename
    script_env = os.environ.copy()
    for name in ("BREEZE_API_KEY", "BREEZE_API_SECRET", "BREEZE_SESSION_TOKEN"):
        script_env.pop(name, None)
    for name in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENROUTER_AI_API_KEY",
    ):
        script_env.pop(name, None)
    script_env.pop("OPENAI_MODEL", None)
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=ROOT,
            env=script_env,
            timeout=SCRIPT_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"ERROR: {filename} timed out after {SCRIPT_TIMEOUT_SECONDS} seconds."
    if result.returncode:
        return (
            f"ERROR: {filename} exited with status {result.returncode}; "
            "see the local console output for details."
        )
    return f"{filename} completed; output was displayed locally."


@tool
def read_account_snapshot() -> str:
    """Run myapp.py; it prints broker account information to the local console."""
    return _run_script("myapp.py")


def build_graph(
    provider: str | None = None,
    model_name: str | None = None,
):
    provider = provider or os.environ.get("TRADER_MODEL_PROVIDER", "ollama")
    model_name = (
        model_name
        or os.environ.get("TRADER_MODEL_NAME")
        or os.environ.get("OLLAMA_TRADER_MODEL", os.environ.get("OLLAMA_MODEL", "llama3.1"))
    )
    model = build_chat_model(provider, model_name)
    usage_callback = ModelUsageCallback(provider, model_name)
    tools = [
        pick_unusual_stocks,
        run_kotegawa_strategy,
        run_orb_strategy,
        read_account_snapshot,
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
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")
    return workflow.compile()


def review_paper_results(
    report: str,
    model_name: str | None = None,
    provider: str | None = None,
) -> str:
    """Provide a bounded model reflection on observed paper results."""
    provider = provider or os.environ.get("TRADER_MODEL_PROVIDER", "ollama")
    model_name = (
        model_name
        or os.environ.get("TRADER_MODEL_NAME")
        or os.environ.get("OLLAMA_TRADER_MODEL", os.environ.get("OLLAMA_MODEL", "llama3.1"))
    )
    model = build_chat_model(provider, model_name)
    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "You are the trader sub-agent in a paper-only system. "
                    "Analyze only the supplied realized paper-trade facts. "
                    "Do not invent prices, trades, causes, or sources. Mark "
                    "any interpretation as a hypothesis, and do not recommend "
                    "real-money execution or unapproved parameter changes."
                )
            ),
            HumanMessage(content=report),
        ],
        config={"callbacks": [ModelUsageCallback(provider, model_name)]},
    )
    return str(response.content)


def main() -> None:
    graph = build_graph()

    print("Trading strategy agent ready. Type 'exit' to quit.")
    while True:
        try:
            prompt = input("\nYou: ").strip()
        except EOFError:
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if not prompt:
            continue
        response = graph.invoke(
            {"messages": [{"role": "user", "content": prompt}]}
        )
        print(f"\nAgent: {response['messages'][-1].content}")


if __name__ == "__main__":
    main()
