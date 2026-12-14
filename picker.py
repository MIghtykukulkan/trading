"""Scan NIFTY 100 intraday candles for unusual same-day activity."""
from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time as wall_time, timedelta, timezone
from pathlib import Path
from threading import Lock, RLock
from typing import Any, Callable, Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen

import pandas as pd
from langchain_core.tools import tool

from breeze_client import (
    BREEZE_REQUEST_LIMITER,
    BreezeRequestBudgetExceeded,
    get_breeze_client,
)
from market_time import IST, to_breeze_timestamp, to_market_datetime


class _PickerBreezeClient(Protocol):
    def get_names(
        self,
        exchange_code: str,
        stock_code: str,
    ) -> dict[str, Any] | None: ...

    def get_historical_data_v2(
        self,
        interval: str,
        from_date: str,
        to_date: str,
        stock_code: str,
        exchange_code: str,
        product_type: str,
    ) -> Any | None: ...


NIFTY100_CSV_URL = (
    "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv"
)
PICKER_CACHE_PATH = Path(__file__).resolve().parent / "data" / "picker_cache.json"
VOLUME_LOOKBACK = 20
MIN_BASELINE_SESSIONS = 10
MIN_RELATIVE_VOLUME = 1.5
MIN_ABSOLUTE_MOVE_PCT = 2.0
MAX_PICKS = 25
BAR_MINUTES = 5
MARKET_OPEN = wall_time(9, 15)
MARKET_CLOSE = wall_time(15, 30)
STOCK_CODE_CACHE_TTL = timedelta(days=30)
MAX_HISTORY_WORKERS = 4
_CACHE_VERSION = 1
_CACHE_LOCK = RLock()
_GET_NAMES_LOCK = Lock()

PICKER_OPTIONS: dict[str, dict[str, Any]] = {
    "balanced_activity": {
        "description": "Volume-confirmed movers with unusual same-day activity.",
        "relative_volume_min": MIN_RELATIVE_VOLUME,
        "absolute_move_pct_min": MIN_ABSOLUTE_MOVE_PCT,
    },
    "volume_surge": {
        "description": "Stocks with the strongest same-time cumulative volume surge.",
        "relative_volume_min": 1.2,
        "absolute_move_pct_min": 0.5,
    },
    "momentum_leaders": {
        "description": "Large same-day moves confirmed by at least normal volume.",
        "relative_volume_min": 1.0,
        "absolute_move_pct_min": 2.5,
    },
    "best_available": {
        "description": "Relaxed ranking fallback that always considers ranked available candidates.",
        "relative_volume_min": 0.0,
        "absolute_move_pct_min": 0.0,
    },
}


def _read_picker_cache() -> dict[str, Any]:
    with _CACHE_LOCK:
        if not PICKER_CACHE_PATH.exists():
            return {"version": _CACHE_VERSION, "constituents": None, "stock_codes": {}}
        try:
            cache = json.loads(PICKER_CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"Unable to read picker cache at {PICKER_CACHE_PATH}."
            ) from error
        if (
            not isinstance(cache, dict)
            or cache.get("version") != _CACHE_VERSION
            or (
                cache.get("constituents") is not None
                and not isinstance(cache.get("constituents"), dict)
            )
            or not isinstance(cache.get("stock_codes"), dict)
            or not all(
                isinstance(symbol, str) and isinstance(entry, dict)
                for symbol, entry in cache.get("stock_codes", {}).items()
            )
        ):
            raise RuntimeError(f"Picker cache at {PICKER_CACHE_PATH} is invalid.")
        return cache


def _write_picker_cache(cache: dict[str, Any]) -> None:
    with _CACHE_LOCK:
        current = _read_picker_cache()
        incoming_constituents = cache.get("constituents")
        current_constituents = current.get("constituents")
        if incoming_constituents is not None:
            incoming_timestamp = _cache_timestamp(incoming_constituents)
            current_timestamp = _cache_timestamp(current_constituents)
            if (
                incoming_timestamp is not None
                and (
                    current_timestamp is None
                    or incoming_timestamp >= current_timestamp
                )
            ):
                current["constituents"] = incoming_constituents

        current_codes = current["stock_codes"]
        for symbol, entry in cache.get("stock_codes", {}).items():
            existing = current_codes.get(symbol)
            incoming_timestamp = _cache_timestamp(entry)
            existing_timestamp = _cache_timestamp(existing)
            if (
                incoming_timestamp is not None
                and (
                    existing_timestamp is None
                    or incoming_timestamp >= existing_timestamp
                )
            ):
                current_codes[symbol] = entry

        PICKER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=PICKER_CACHE_PATH.parent,
                prefix=f".{PICKER_CACHE_PATH.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                json.dump(current, temporary_file, indent=2)
            os.replace(temporary_path, PICKER_CACHE_PATH)
        except OSError as error:
            raise RuntimeError(
                f"Unable to write picker cache at {PICKER_CACHE_PATH}."
            ) from error
        finally:
            if temporary_path and os.path.exists(temporary_path):
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass


def _cache_timestamp(entry: object) -> datetime | None:
    if not isinstance(entry, dict):
        return None
    value = entry.get("fetched_at")
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise RuntimeError("Picker cache contains an invalid fetched_at timestamp.") from error
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise RuntimeError("Picker cache timestamps must include a timezone.")
    return timestamp.astimezone(timezone.utc)


def _nifty100_symbols(
    cache: dict[str, Any],
    scan_time: datetime,
) -> tuple[list[str], bool]:
    cached = cache.get("constituents")
    if (
        isinstance(cached, dict)
        and cached.get("session_date") == scan_time.date().isoformat()
        and (cached_timestamp := _cache_timestamp(cached)) is not None
        and cached_timestamp <= datetime.now(timezone.utc)
    ):
        symbols = cached.get("symbols")
        if isinstance(symbols, list) and symbols and all(
            isinstance(symbol, str) for symbol in symbols
        ):
            return symbols, True

    request = Request(
        NIFTY100_CSV_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    try:
        with urlopen(request, timeout=20) as response:
            content = response.read().decode("utf-8-sig")
    except (OSError, URLError, UnicodeDecodeError) as error:
        raise RuntimeError("Unable to download the official NIFTY 100 constituents.") from error

    reader = csv.DictReader(io.StringIO(content))
    symbol_field = next(
        (field for field in (reader.fieldnames or []) if field.strip().lower() == "symbol"),
        None,
    )
    if symbol_field is None:
        raise RuntimeError("The NIFTY 100 constituents file has no Symbol column.")

    symbols = sorted(
        {
            row[symbol_field].strip()
            for row in reader
            if row.get(symbol_field) and row[symbol_field].strip()
        }
    )
    if not symbols:
        raise RuntimeError("The NIFTY 100 constituents file contained no symbols.")
    cache["constituents"] = {
        "session_date": scan_time.date().isoformat(),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "symbols": symbols,
    }
    return symbols, False


def _resolve_stock_code(
    breeze: _PickerBreezeClient,
    symbol: str,
    cache: dict[str, Any],
    resolved_codes: dict[str, str],
) -> tuple[str, bool, float, float]:
    if symbol in resolved_codes:
        return resolved_codes[symbol], True, 0.0, 0.0

    cache_entry = cache["stock_codes"].get(symbol)
    cached_timestamp = _cache_timestamp(cache_entry)
    if (
        isinstance(cache_entry, dict)
        and cached_timestamp is not None
        and cached_timestamp <= datetime.now(timezone.utc)
        and datetime.now(timezone.utc) - cached_timestamp < STOCK_CODE_CACHE_TTL
        and isinstance(cache_entry.get("code"), str)
        and cache_entry["code"]
    ):
        code = cache_entry["code"]
        resolved_codes[symbol] = code
        return code, True, 0.0, 0.0

    resolution_started = time.perf_counter()
    with _GET_NAMES_LOCK:
        names = breeze.get_names(exchange_code="NSE", stock_code=symbol)
    resolution_seconds = time.perf_counter() - resolution_started
    if not isinstance(names, dict):
        raise RuntimeError("Breeze did not return stock-code details.")
    code = names.get("isec_stock_code")
    if not code:
        raise RuntimeError("Breeze did not return a stock code.")
    resolved_codes[symbol] = code
    cache["stock_codes"][symbol] = {
        "code": code,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    return code, False, resolution_seconds, 1.0


def _scan_symbol(
    breeze: _PickerBreezeClient,
    symbol: str,
    cache: dict[str, Any],
    resolved_codes: dict[str, str],
    from_time: datetime,
    scan_time: datetime,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "candidate": None,
        "reason": None,
        "failure": None,
        "scanned": False,
        "history_request_count": 0,
        "stock_code_cache_hit": False,
        "stock_code_resolution_seconds": 0.0,
        "stock_code_resolution_count": 0,
        "history_request_seconds": 0.0,
        "activity_processing_seconds": 0.0,
        "rate_limit_wait_seconds": 0.0,
    }
    try:
        stock_code, cache_hit, resolution_seconds, resolution_count = (
            _resolve_stock_code(breeze, symbol, cache, resolved_codes)
        )
        metrics["stock_code_cache_hit"] = cache_hit
        metrics["stock_code_resolution_seconds"] = resolution_seconds
        metrics["stock_code_resolution_count"] = resolution_count

        metrics["rate_limit_wait_seconds"] = BREEZE_REQUEST_LIMITER.acquire()
        request_started = time.perf_counter()
        metrics["history_request_count"] = 1
        response = breeze.get_historical_data_v2(
            interval="5minute",
            from_date=to_breeze_timestamp(from_time),
            to_date=to_breeze_timestamp(scan_time),
            stock_code=stock_code,
            exchange_code="NSE",
            product_type="cash",
        )
        metrics["history_request_seconds"] = time.perf_counter() - request_started
        if not isinstance(response, dict):
            raise RuntimeError("Breeze returned an invalid intraday-data response.")
        status = response.get("Status")
        if "Success" not in response or (
            status is not None and status not in (200, "200")
        ):
            raise RuntimeError("Breeze intraday-data request was unsuccessful.")
        metrics["scanned"] = True
        processing_started = time.perf_counter()
        candidate, reason = _activity_candidate(
            symbol,
            response.get("Success") or [],
            scan_time,
        )
        metrics["activity_processing_seconds"] = (
            time.perf_counter() - processing_started
        )
        metrics["candidate"] = candidate
        metrics["reason"] = reason
    except BreezeRequestBudgetExceeded:
        raise
    except Exception as error:
        metrics["failure"] = f"{symbol}: intraday scan failed: {error}"
    return metrics


def _completed_intraday_frame(
    rows: list[dict[str, object]],
    as_of: datetime,
) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    required = {"datetime", "close", "volume"}
    if frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame()

    frame["market_datetime"] = frame["datetime"].map(to_market_datetime)
    frame["date"] = frame["market_datetime"].map(
        lambda value: value.date().isoformat()
    )
    frame["time"] = frame["market_datetime"].map(
        lambda value: value.strftime("%H:%M")
    )
    frame["close"] = pd.to_numeric(frame["close"], errors="raise")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="raise")
    market_now = as_of.astimezone(IST)
    session_date = market_now.date().isoformat()
    frame = frame[
        (frame["time"] >= MARKET_OPEN.strftime("%H:%M"))
        & (frame["time"] < MARKET_CLOSE.strftime("%H:%M"))
        & (frame["date"] <= session_date)
    ].copy()
    frame = frame[
        frame["market_datetime"].map(
            lambda value: (
                value + timedelta(minutes=BAR_MINUTES)
            ) <= market_now
        )
    ]
    frame = frame.drop_duplicates("market_datetime").sort_values("market_datetime")
    return frame.reset_index(drop=True)


def _activity_candidate(
    symbol: str,
    rows: list[dict[str, object]],
    as_of: datetime,
) -> tuple[dict[str, object] | None, str | None]:
    market_now = as_of.astimezone(IST)
    session_date = market_now.date().isoformat()
    frame = _completed_intraday_frame(rows, market_now)
    if frame.empty:
        return None, "no completed intraday candles"

    today = frame[frame["date"] == session_date].copy()
    if today.empty:
        return None, "no completed candles for today"
    today_cumulative = today.groupby("date", sort=False)["volume"].cumsum()
    today["cumulative_volume"] = today_cumulative
    latest = today.iloc[-1]
    as_of_time = str(latest["time"])

    prior = frame[frame["date"] < session_date]
    prior_sessions = sorted(prior["date"].unique())[-VOLUME_LOOKBACK:]
    if len(prior_sessions) < MIN_BASELINE_SESSIONS:
        return (
            None,
            f"only {len(prior_sessions)} prior sessions; "
            f"{MIN_BASELINE_SESSIONS} required",
        )

    same_time_volumes: list[float] = []
    for day in prior_sessions:
        day_bars = prior[
            (prior["date"] == day) & (prior["time"] <= as_of_time)
        ]
        if not day_bars.empty:
            same_time_volumes.append(float(day_bars["volume"].sum()))
    if len(same_time_volumes) < MIN_BASELINE_SESSIONS:
        return (
            None,
            f"only {len(same_time_volumes)} sessions have comparable candles; "
            f"{MIN_BASELINE_SESSIONS} required",
        )

    average_volume = sum(same_time_volumes) / len(same_time_volumes)
    previous_session = prior[prior["date"] == prior_sessions[-1]]
    previous_close = float(previous_session.iloc[-1]["close"])
    current_close = float(latest["close"])
    current_volume = float(latest["cumulative_volume"])
    if average_volume <= 0 or previous_close <= 0 or current_close <= 0:
        return None, "invalid price or volume baseline"

    move_pct = (current_close / previous_close - 1) * 100
    return (
        {
            "symbol": symbol,
            "date": session_date,
            "as_of_time": as_of_time,
            "close": round(current_close, 2),
            "move_pct": round(move_pct, 2),
            "volume": int(current_volume),
            "relative_volume": round(current_volume / average_volume, 2),
            "baseline_sessions": len(same_time_volumes),
        },
        None,
    )


def _activity_candidates(
    rows: list[dict[str, object]],
    min_relative_volume: float = MIN_RELATIVE_VOLUME,
    min_absolute_move_pct: float = MIN_ABSOLUTE_MOVE_PCT,
) -> list[dict[str, object]]:
    qualified = [
        row
        for row in rows
        if row["relative_volume"] >= min_relative_volume
        and abs(row["move_pct"]) >= min_absolute_move_pct
    ]
    return sorted(
        qualified,
        key=lambda row: (
            row["relative_volume"] * abs(row["move_pct"]),
            row["symbol"],
        ),
        reverse=True,
    )[:MAX_PICKS]


def _picker_candidates(
    rows: list[dict[str, object]],
    picker_name: str,
) -> list[dict[str, object]]:
    if picker_name not in PICKER_OPTIONS:
        raise ValueError(
            f"Unsupported picker '{picker_name}'. "
            f"Choose one of: {', '.join(PICKER_OPTIONS)}"
        )
    option = PICKER_OPTIONS[picker_name]
    minimum_relative_volume = float(option["relative_volume_min"])
    minimum_absolute_move = float(option["absolute_move_pct_min"])
    qualified = [
        row
        for row in rows
        if float(row["relative_volume"]) >= minimum_relative_volume
        and abs(float(row["move_pct"])) >= minimum_absolute_move
    ]
    ranked = sorted(
        qualified,
        key=lambda row: (
            float(row["relative_volume"]) * max(abs(float(row["move_pct"])), 0.5),
            float(row["relative_volume"]),
            str(row["symbol"]),
        ),
        reverse=True,
    )
    if picker_name == "best_available":
        ranked = sorted(
            rows,
            key=lambda row: (
                float(row["relative_volume"]) * max(abs(float(row["move_pct"])), 0.5),
                float(row["relative_volume"]),
                str(row["symbol"]),
            ),
            reverse=True,
        )
    return ranked[:MAX_PICKS]


def scan_unusual_stocks(
    progress_callback: Callable[[int, int, str], None] | None = None,
    min_relative_volume: float = MIN_RELATIVE_VOLUME,
    min_absolute_move_pct: float = MIN_ABSOLUTE_MOVE_PCT,
    as_of: datetime | None = None,
    breeze_client: _PickerBreezeClient | None = None,
    stock_code_cache: dict[str, str] | None = None,
    picker_name: str = "balanced_activity",
) -> str:
    """Scan NIFTY 100 with a named ranking and volume/move fallback strategy."""
    if picker_name not in PICKER_OPTIONS:
        raise ValueError(
            f"Unsupported picker '{picker_name}'. "
            f"Choose one of: {', '.join(PICKER_OPTIONS)}"
        )
    if not 1.0 <= min_relative_volume <= 3.0:
        raise ValueError("min_relative_volume must be between 1.0 and 3.0.")
    if not 1.0 <= min_absolute_move_pct <= 5.0:
        raise ValueError("min_absolute_move_pct must be between 1.0 and 5.0.")

    provided_time = as_of or datetime.now(IST)
    if provided_time.tzinfo is None or provided_time.utcoffset() is None:
        raise ValueError("The picker scan time must be timezone-aware.")
    scan_time = provided_time.astimezone(IST)
    earliest_scan = datetime.combine(
        scan_time.date(),
        wall_time(9, 20),
        tzinfo=IST,
    )
    if scan_time < earliest_scan or scan_time.time().replace(tzinfo=None) > MARKET_CLOSE:
        raise RuntimeError(
            "Same-day activity scanning requires a completed NSE 5-minute candle "
            "during the 09:20–15:30 IST session."
        )

    scan_started = time.perf_counter()
    cache_started = time.perf_counter()
    cache = _read_picker_cache()
    cache_read_seconds = time.perf_counter() - cache_started

    constituent_started = time.perf_counter()
    symbols, constituent_cache_hit = _nifty100_symbols(cache, scan_time)
    constituent_fetch_seconds = time.perf_counter() - constituent_started

    client_started = time.perf_counter()
    breeze = breeze_client or get_breeze_client()
    client_initialization_seconds = time.perf_counter() - client_started
    from_time = datetime.combine(
        scan_time.date() - timedelta(days=40),
        MARKET_OPEN,
        tzinfo=IST,
    )
    candidates: list[dict[str, object]] = []
    failures: list[str] = []
    scanned = 0
    resolved_codes = stock_code_cache if stock_code_cache is not None else {}
    completed = 0
    results: dict[str, dict[str, Any]] = {}
    worker_count = min(MAX_HISTORY_WORKERS, len(symbols))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(
                _scan_symbol,
                breeze,
                symbol,
                cache,
                resolved_codes,
                from_time,
                scan_time,
            ): symbol
            for symbol in symbols
        }
        for future in as_completed(futures):
            symbol = futures[future]
            results[symbol] = future.result()
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, len(symbols), symbol)

    history_request_count = 0
    stock_code_cache_hits = 0
    stock_code_resolution_count = 0
    stock_code_resolution_seconds = 0.0
    history_request_seconds = 0.0
    activity_processing_seconds = 0.0
    rate_limit_wait_seconds = 0.0
    for symbol in symbols:
        result = results[symbol]
        scanned += int(result["scanned"])
        history_request_count += int(result["history_request_count"])
        stock_code_cache_hits += int(result["stock_code_cache_hit"])
        stock_code_resolution_count += int(result["stock_code_resolution_count"])
        stock_code_resolution_seconds += result["stock_code_resolution_seconds"]
        history_request_seconds += result["history_request_seconds"]
        activity_processing_seconds += result["activity_processing_seconds"]
        rate_limit_wait_seconds += result["rate_limit_wait_seconds"]
        if result["failure"]:
            failures.append(result["failure"])
        elif result["candidate"] is not None:
            candidates.append(result["candidate"])
        elif result["reason"]:
            failures.append(f"{symbol}: {result['reason']}")

    if picker_name == "balanced_activity":
        picks = _activity_candidates(
            candidates,
            min_relative_volume,
            min_absolute_move_pct,
        )
    else:
        picks = _picker_candidates(candidates, picker_name)
    cache_warning: str | None = None
    cache_write_started = time.perf_counter()
    try:
        _write_picker_cache(cache)
    except RuntimeError as error:
        cache_warning = str(error)
    cache_write_seconds = time.perf_counter() - cache_write_started
    performance: dict[str, Any] = {
        "duration_seconds": round(time.perf_counter() - scan_started, 3),
        "cache_read_seconds": round(cache_read_seconds, 3),
        "constituent_cache_hit": constituent_cache_hit,
        "constituent_fetch_seconds": round(constituent_fetch_seconds, 3),
        "client_initialization_seconds": round(client_initialization_seconds, 3),
        "stock_code_cache_hits": stock_code_cache_hits,
        "stock_code_resolutions": stock_code_resolution_count,
        "stock_code_resolution_seconds": round(stock_code_resolution_seconds, 3),
        "history_requests": history_request_count,
        "history_request_seconds": round(history_request_seconds, 3),
        "activity_processing_seconds": round(activity_processing_seconds, 3),
        "rate_limit_wait_seconds": round(rate_limit_wait_seconds, 3),
        "max_history_workers": worker_count,
        "history_request_limit_per_minute": (
            BREEZE_REQUEST_LIMITER.requests_per_minute
        ),
        "cache_write_seconds": round(cache_write_seconds, 3),
    }
    if cache_warning:
        performance["cache_warning"] = cache_warning
    return json.dumps(
        {
            "universe": "NIFTY 100",
            "picker": picker_name,
            "selection": PICKER_OPTIONS[picker_name]["description"],
            "as_of": scan_time.isoformat(timespec="seconds"),
            "criteria": {
                "volume_vs_same_time_average_min": min_relative_volume,
                "absolute_move_pct_min": min_absolute_move_pct,
                "baseline_sessions": VOLUME_LOOKBACK,
                "minimum_baseline_sessions": MIN_BASELINE_SESSIONS,
                "max_picks": MAX_PICKS,
            },
            "scanned": scanned,
            "failed_or_skipped": failures,
            "picks": picks,
            "performance": performance,
        },
        indent=2,
    )


@tool
def pick_unusual_stocks() -> str:
    """Find up to 25 NIFTY 100 stocks with unusual same-day activity."""
    return scan_unusual_stocks()


@tool
def list_market_pickers() -> str:
    """List available NIFTY 100 picker strategies and return their names."""
    return json.dumps(
        [
            {
                "name": name,
                "description": details["description"],
                "relative_volume_min": details["relative_volume_min"],
                "absolute_move_pct_min": details["absolute_move_pct_min"],
            }
            for name, details in PICKER_OPTIONS.items()
        ],
        indent=2,
    )


@tool
def scan_market_picker(picker_name: str) -> str:
    """Run one named NIFTY 100 picker strategy selected by the Master."""
    return scan_unusual_stocks(picker_name=picker_name)


if __name__ == "__main__":
    print(pick_unusual_stocks.invoke({}))
