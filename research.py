"""Public RSS research ingestion and local ChromaDB memory."""
import hashlib
import os
import re
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from urllib.parse import quote
from urllib.error import URLError
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from master_store import (
    claim_memory_outbox,
    complete_memory_event,
    initialize_store,
    retry_memory_event,
    save_research_item,
)


ROOT = Path(__file__).resolve().parent
MEMORY_DIR = ROOT / "data" / "chroma"
COLLECTION_NAME = "trading_research"
USER_AGENT = "LocalTradingResearch/1.0"
TAG_PATTERN = re.compile(r"<[^>]+>")


def _feed_url(kind: str) -> str:
    if kind == "news":
        query = (
            "(NSE OR NIFTY OR Indian stock market) "
            "(site:nseindia.com OR site:livemint.com OR site:businessline.com "
            "OR site:economictimes.indiatimes.com OR site:moneycontrol.com "
            "OR site:financialexpress.com OR site:cnbctv18.com)"
        )
    elif kind == "strategy":
        query = (
            "(intraday trading strategy OR opening range breakout OR risk management) "
            "(India OR NSE OR NIFTY) "
            "(site:nseindia.com OR site:livemint.com OR site:businessline.com "
            "OR site:economictimes.indiatimes.com OR site:moneycontrol.com "
            "OR site:financialexpress.com)"
        )
    elif kind == "disclosures":
        query = (
            "(NSE corporate announcements OR exchange filing OR results OR "
            "bulk deals OR board meeting) site:nseindia.com"
        )
    else:
        raise ValueError("Research kind must be 'news', 'strategy', or 'disclosures'.")
    return (
        "https://news.google.com/rss/search?q="
        f"{quote(query)}&hl=en-IN&gl=IN&ceid=IN%3Aen"
    )


def _clean_markup(value: str) -> str:
    return unescape(TAG_PATTERN.sub(" ", value)).strip()


def _parse_feed(content: bytes) -> list[dict[str, str | None]]:
    root = ElementTree.fromstring(content)
    entries = root.findall("./channel/item")
    results: list[dict[str, str | None]] = []
    for entry in entries:
        title = entry.findtext("title")
        link = entry.findtext("link")
        description = entry.findtext("description") or ""
        published = entry.findtext("pubDate")
        if not title or not link:
            continue
        results.append(
            {
                "title": _clean_markup(title),
                "url": link.strip(),
                "summary": _clean_markup(description),
                "published_at": published.strip() if published else None,
            }
        )
    return results


def _vectorstore() -> Chroma:
    model = OllamaEmbeddings(
        model=os.environ.get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(MEMORY_DIR),
        embedding_function=model,
    )


def remember(
    text: str,
    *,
    category: str,
    metadata: dict[str, str] | None = None,
) -> None:
    if not text.strip():
        raise ValueError("Cannot store an empty memory.")
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    details = {"category": category, **(metadata or {})}
    document = Document(page_content=text, metadata=details)
    identifier = hashlib.sha256(
        (category + text + str(details.get("url", ""))).encode("utf-8")
    ).hexdigest()
    _vectorstore().add_documents([document], ids=[identifier])


def recall(query: str, limit: int = 5) -> list[Document]:
    if not query.strip():
        raise ValueError("Memory search query cannot be empty.")
    return _vectorstore().similarity_search(query, k=limit)


def ingest_public_research(kind: str) -> list[dict[str, str | None]]:
    initialize_store()
    url = _feed_url(kind)
    request = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=20) as response:
            items = _parse_feed(response.read())
    except (OSError, URLError, ElementTree.ParseError) as error:
        raise RuntimeError(f"Unable to retrieve {kind} RSS results.") from error

    for item in items:
        item["kind"] = kind
        item["source"] = (
            "Google News RSS; follow the linked NSE or publisher URL."
        )
        save_research_item(
            str(item["url"]),
            kind,
            str(item["title"]),
            str(item["summary"]),
            item["published_at"],
        )
        remember(
            (
                f"{item['title']}\n{item['summary']}\n"
                f"Published: {item['published_at'] or 'date unavailable'}\n"
                f"Source: {item['url']}"
            ),
            category=f"public_{kind}",
            metadata={
                "url": str(item["url"]),
                "published_at": str(item["published_at"] or ""),
                "title": str(item["title"]),
            },
        )
    return items


def remember_daily_learning(content: str, session_date: str) -> None:
    remember(
        content,
        category="daily_paper_learning",
        metadata={
            "session_date": session_date,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def remember_closed_trade(trade: dict[str, object]) -> None:
    content = (
        f"Closed paper trade: {trade['symbol']} ({trade['strategy']}), "
        f"entry {trade['entry_time']} at {float(trade['entry_price']):.2f}, "
        f"exit {trade['exit_time']} at {float(trade['exit_price']):.2f}, "
        f"quantity {trade['quantity']}, realized P&L "
        f"Rs {float(trade['realized_pnl'] or 0):.2f}, "
        f"exit reason {trade['exit_reason']}."
    )
    remember(
        content,
        category="closed_paper_trade",
        metadata={
            "session_date": str(trade["session_date"]),
            "symbol": str(trade["symbol"]),
            "trade_id": str(trade["id"]),
        },
    )


def process_memory_outbox(limit: int = 20) -> dict[str, object]:
    events = claim_memory_outbox(limit=limit)
    processed = 0
    errors: list[str] = []
    for event in events:
        try:
            if event["event_type"] == "closed_trade":
                remember_closed_trade(event["payload"])
            elif event["event_type"] == "daily_learning":
                payload = event["payload"]
                remember(
                    str(payload["content"]),
                    category="daily_paper_learning",
                    metadata=payload.get("metadata"),
                )
            else:
                raise ValueError(f"Unknown memory event type: {event['event_type']}")
        except Exception as error:
            retry_memory_event(int(event["id"]), str(error))
            errors.append(f"{event['event_key']}: {error}")
        else:
            complete_memory_event(int(event["id"]))
            processed += 1
    return {"processed": processed, "errors": errors, "remaining": len(events) - processed}
