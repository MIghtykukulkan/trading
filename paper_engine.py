"""Intraday strategy simulation backed by live candles; never places orders."""
from __future__ import annotations

import json
import math
import threading
import uuid
from datetime import datetime, time as wall_time, timedelta
from typing import TYPE_CHECKING, Callable

import pandas as pd

from breeze_client import (
    BREEZE_REQUEST_LIMITER,
    BreezeRequestBudgetExceeded,
    get_breeze_client,
)
from master_store import (
    add_trade,
    approved_strategy_settings,
    close_trade,
    create_run,
    get_trade,
    get_symbol_state,
    heartbeat_session_lease,
    open_trades,
    record_feed_result,
    save_symbol_state,
    set_run_symbols,
    save_position_mark,
    record_equity_snapshot,
    trade_report,
    trade_report,
    update_run,
)
from picker import scan_unusual_stocks
from nse_calendar import calendar_status
from market_time import IST, to_breeze_timestamp, to_market_datetime
from strategies.live import orb, vwap_reclaim

if TYPE_CHECKING:
    from breeze_connect import BreezeConnect


INITIAL_CAPITAL = 100_000.0
RISK_PER_TRADE = 0.01
MAX_OPEN_POSITIONS = 5
COST_PER_SIDE = 0.001
POLL_SECONDS = 60
TARGET_POLL_REQUESTS_PER_MINUTE = 10
BAR_MINUTES = 5
LEASE_SECONDS = 120
LEASE_HEARTBEAT_SECONDS = 20


def _breeze_client() -> BreezeConnect:
    return get_breeze_client()


def _completed_intraday_bars(
    rows: list[dict[str, object]],
    now: datetime,
    session_date: str,
) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    required = {"datetime", "open", "high", "low", "close"}
    if frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame()
    frame["market_datetime"] = frame["datetime"].map(to_market_datetime)
    frame["datetime"] = frame["market_datetime"].map(
        lambda value: value.isoformat(timespec="seconds")
    )
    frame["date"] = frame["market_datetime"].map(
        lambda value: value.date().isoformat()
    )
    frame["time"] = frame["market_datetime"].map(
        lambda value: value.strftime("%H:%M")
    )
    frame = frame[frame["date"] == session_date]
    frame = frame[
        (frame["time"] >= "09:15")
        & (frame["time"] < "15:30")
    ].copy()
    frame["bar_time"] = frame["time"].map(wall_time.fromisoformat)
    now_time = now.time().replace(tzinfo=None)
    frame = frame[
        frame["bar_time"].map(
            lambda value: (
                datetime.combine(now.date(), value)
                + timedelta(minutes=BAR_MINUTES)
            ).time()
            <= now_time
        )
    ]
    frame = frame.astype(
        {name: float for name in ("open", "high", "low", "close")}
    )
    return frame.drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)


def _fetch_today(
    breeze: BreezeConnect,
    symbol: str,
    code_cache: dict[str, str],
    now: datetime,
    session_date: str,
) -> pd.DataFrame:
    if symbol not in code_cache:
        names = breeze.get_names(exchange_code="NSE", stock_code=symbol)
        code = names.get("isec_stock_code")
        if not code:
            raise RuntimeError(f"Breeze did not return a stock code for {symbol}.")
        code_cache[symbol] = code

    start = datetime.combine(
        now.date(),
        wall_time(9, 15),
        tzinfo=IST,
    )
    BREEZE_REQUEST_LIMITER.acquire()
    response = breeze.get_historical_data_v2(
        interval="5minute",
        from_date=to_breeze_timestamp(start),
        to_date=to_breeze_timestamp(now),
        stock_code=code_cache[symbol],
        exchange_code="NSE",
        product_type="cash",
    )
    status = response.get("Status")
    if "Success" not in response or (
        status is not None and status not in (200, "200")
    ):
        raise RuntimeError(f"Breeze intraday-data request failed for {symbol}.")
    return _completed_intraday_bars(
        response.get("Success") or [],
        now,
        session_date,
    )


def _equity_and_cash() -> tuple[float, float]:
    report = trade_report()
    realized = float(report["realized_pnl"] or 0.0)
    positions = report["open_positions"]
    if any(position["unrealized_pnl"] is None for position in positions):
        return max(0.0, INITIAL_CAPITAL + realized), 0.0
    unrealized = sum(float(position["unrealized_pnl"]) for position in positions)
    equity = max(0.0, INITIAL_CAPITAL + realized + unrealized)
    committed = sum(
        float(position["entry_price"]) * int(position["quantity"])
        for position in positions
    )
    return equity, max(0.0, equity - committed)


def _mark_open_positions(
    latest_bars: dict[str, pd.DataFrame],
    fresh_symbols: set[str] | None = None,
) -> tuple[float, float, int]:
    report = trade_report()
    unrealized = 0.0
    open_risk = 0.0
    unmarked = 0
    positions = report["open_positions"]
    for position in positions:
        symbol = str(position["symbol"])
        bars = latest_bars.get(symbol)
        if (
            bars is None
            or bars.empty
            or (fresh_symbols is not None and symbol not in fresh_symbols)
        ):
            unmarked += 1
            continue
        bar = bars.iloc[-1]
        price = float(bar["close"])
        quantity = int(position["quantity"])
        entry = float(position["entry_price"])
        mark_time = str(bar["datetime"])
        mark_pnl = (
            (price - entry) * quantity
            - (price + entry) * quantity * COST_PER_SIDE
        )
        risk_to_stop = max(
            0.0,
            (price - float(position["stop_price"])) * quantity
            + (price + float(position["stop_price"]))
            * quantity
            * COST_PER_SIDE,
        )
        save_position_mark(
            int(position["id"]),
            mark_time,
            price,
            mark_pnl,
            risk_to_stop,
        )
        unrealized += mark_pnl
        open_risk += risk_to_stop
    return unrealized, open_risk, unmarked


def _record_portfolio_snapshot(
    run_id: int,
    measured_at: datetime,
    latest_bars: dict[str, pd.DataFrame],
    fresh_symbols: set[str] | None = None,
) -> None:
    report = trade_report()
    realized = float(report["realized_pnl"] or 0.0)
    unrealized, open_risk, unmarked = _mark_open_positions(
        latest_bars,
        fresh_symbols,
    )
    positions = report["open_positions"]
    record_equity_snapshot(
        run_id,
        measured_at.isoformat(timespec="seconds"),
        max(0.0, INITIAL_CAPITAL + realized + unrealized),
        realized,
        unrealized,
        open_risk,
        len(positions),
        unmarked,
    )


def _existing_trade(
    run_id: int,
    session_date: str,
    symbol: str,
    strategy: str,
) -> dict | None:
    for trade in open_trades():
        if (
            trade["session_date"] == session_date
            and trade["symbol"] == symbol
            and trade["strategy"] == strategy
        ):
            return trade
    return get_trade(run_id, session_date, symbol, strategy)


def _close_existing_trade(
    trade: dict,
    bar: object,
    exit_price: float,
    reason: str,
) -> None:
    exit_time = f"{trade['session_date']}T{bar.time}:00+05:30"
    close_trade(
        int(trade["id"]),
        exit_time,
        exit_price,
        reason,
        cost_rate=COST_PER_SIDE,
    )


def _manage_open_trade(
    trade: dict,
    bars: pd.DataFrame,
) -> None:
    entry_bar_time = str(trade["entry_time"])[11:16]
    after_entry = bars[bars["time"] > entry_bar_time]
    for bar in after_entry.itertuples():
        if bar.low <= trade["stop_price"]:
            _close_existing_trade(
                trade,
                bar,
                min(float(bar.open), float(trade["stop_price"])),
                "stop",
            )
            return
        if bar.high >= trade["target_price"]:
            _close_existing_trade(
                trade,
                bar,
                max(float(bar.open), float(trade["target_price"])),
                "target",
            )
            return
        if bar.time >= "15:10":
            _close_existing_trade(trade, bar, float(bar.close), "session_exit")
            return


def _open_signal(
    run_id: int,
    session_date: str,
    symbol: str,
    strategy: str,
    signal: dict,
) -> str | None:
    entry = float(signal["entry_price"])
    stop = float(signal["stop_price"])
    risk_per_share = entry - stop
    if stop <= 0 or risk_per_share <= 0:
        return None

    equity, cash = _equity_and_cash()
    risk_budget = equity * RISK_PER_TRADE
    risk_with_costs = risk_per_share + (entry + stop) * COST_PER_SIDE
    quantity = min(
        math.floor(risk_budget / risk_with_costs),
        math.floor(cash / entry),
    )
    if quantity <= 0:
        return None
    current_positions = open_trades()
    if any(position["session_date"] != session_date for position in current_positions):
        return None
    if len(current_positions) >= MAX_OPEN_POSITIONS:
        return None

    target = entry + (
        approved_strategy_settings()["target_r_multiple"] * risk_per_share
    )
    inserted = add_trade(
        run_id=run_id,
        session_date=session_date,
        symbol=symbol,
        strategy=strategy,
        entry_time=str(signal["entry_time"]),
        entry_price=entry,
        quantity=quantity,
        stop_price=stop,
        target_price=target,
    )
    if not inserted:
        return None
    opened_trade = get_trade(run_id, session_date, symbol, strategy)
    if opened_trade is None:
        raise RuntimeError("The newly recorded paper position could not be reloaded.")
    save_position_mark(
        int(opened_trade["id"]),
        str(signal["entry_time"]),
        entry,
        -(entry + entry) * quantity * COST_PER_SIDE,
        risk_per_share * quantity
        + (entry + stop) * quantity * COST_PER_SIDE,
    )
    return (
        f"Paper entry {symbol} ({strategy}): {quantity} shares at {entry:.2f}; "
        f"stop {stop:.2f}, target {target:.2f}."
    )


def _process_symbol(
    run_id: int,
    session_date: str,
    symbol: str,
    bars: pd.DataFrame,
    allow_before: datetime,
) -> str | None:
    if bars.empty:
        return None

    actions = []
    opening_range = orb.opening_range(bars)
    opening_high = opening_low = None
    if opening_range is not None:
        opening_high, opening_low = opening_range
        state = get_symbol_state(run_id, symbol)
        if state.get("opening_high") is None or state.get("opening_low") is None:
            save_symbol_state(run_id, symbol, opening_high, opening_low)
        else:
            opening_high = float(state["opening_high"])
            opening_low = float(state["opening_low"])

    for strategy_name, signal in (
        (
            orb.NAME,
            orb.find_entry(bars, opening_high, opening_low, allow_before)
            if opening_high is not None and opening_low is not None
            else None,
        ),
        (
            vwap_reclaim.NAME,
            vwap_reclaim.find_entry(
                bars,
                allow_before,
                approved_strategy_settings()["vwap_max_extension_pct"],
            ),
        ),
    ):
        existing = _existing_trade(run_id, session_date, symbol, strategy_name)
        if existing is not None:
            if existing["status"] == "open":
                _manage_open_trade(existing, bars)
            continue
        if signal is not None:
            action = _open_signal(
                run_id,
                session_date,
                symbol,
                strategy_name,
                signal,
            )
            if action:
                actions.append(action)
    return " ".join(actions) if actions else None


def _flatten_open_positions(
    session_date: str,
    latest_bars: dict[str, pd.DataFrame],
    reason: str,
) -> None:
    for trade in open_trades():
        if trade["session_date"] != session_date:
            continue
        bars = latest_bars.get(trade["symbol"])
        if bars is None or bars.empty:
            continue
        bar = bars.iloc[-1]
        close_trade(
            int(trade["id"]),
            f"{session_date}T{bar['time']}:00+05:30",
            float(bar["close"]),
            reason,
            cost_rate=COST_PER_SIDE,
        )


def _recover_stale_positions(
    breeze: BreezeConnect,
    session_date: str,
    now: datetime,
    code_cache: dict[str, str],
) -> list[str]:
    errors = []
    stale = [
        trade
        for trade in open_trades()
        if trade["session_date"] < session_date
    ]
    for trade in stale:
        symbol = str(trade["symbol"])
        try:
            if symbol not in code_cache:
                names = breeze.get_names(exchange_code="NSE", stock_code=symbol)
                code = names.get("isec_stock_code")
                if not code:
                    raise RuntimeError(f"Breeze did not return a stock code for {symbol}.")
                code_cache[symbol] = code
            BREEZE_REQUEST_LIMITER.acquire()
            response = breeze.get_historical_data_v2(
                interval="1day",
                from_date=to_breeze_timestamp(
                    datetime.combine(
                        (now - timedelta(days=10)).date(),
                        wall_time(12, 30),
                        tzinfo=IST,
                    )
                ),
                to_date=to_breeze_timestamp(
                    datetime.combine(
                        now.date(),
                        wall_time(12, 30),
                        tzinfo=IST,
                    )
                ),
                stock_code=code_cache[symbol],
                exchange_code="NSE",
                product_type="cash",
            )
            frame = pd.DataFrame(response.get("Success") or [])
            if frame.empty or not {"datetime", "close"}.issubset(frame.columns):
                raise RuntimeError(f"No daily closing candle was returned for {symbol}.")
            frame["market_datetime"] = frame["datetime"].map(to_market_datetime)
            frame["date"] = frame["market_datetime"].map(
                lambda value: value.date().isoformat()
            )
            frame["close"] = pd.to_numeric(frame["close"], errors="raise")
            frame = frame[frame["date"] < session_date].sort_values("date")
            if frame.empty:
                raise RuntimeError(f"No completed daily close was returned for {symbol}.")
            last = frame.iloc[-1]
            close_trade(
                int(trade["id"]),
                f"{last['date']}T15:30:00+05:30",
                float(last["close"]),
                "recovered_at_previous_close",
                cost_rate=COST_PER_SIDE,
            )
        except BreezeRequestBudgetExceeded:
            raise
        except Exception as error:
            errors.append(f"{symbol}: stale position recovery failed: {error}")
    return errors


def _wait(stop_event: threading.Event, seconds: int) -> None:
    stop_event.wait(seconds)


def _poll_interval_seconds(symbol_count: int) -> int:
    if symbol_count <= 0:
        return POLL_SECONDS
    rate_limited_interval = math.ceil(
        symbol_count * 60 / TARGET_POLL_REQUESTS_PER_MINUTE
    )
    return max(POLL_SECONDS, rate_limited_interval)


def run_live_paper_session(
    stop_event: threading.Event,
    progress_callback: Callable[[int, int, str], None] | None = None,
    picker_name: str = "balanced_activity",
) -> int:
    """Run a paper-only ORB session on the most recent picker candidates."""
    now = datetime.now(IST)
    calendar = calendar_status(now.date())
    if not calendar["available"]:
        raise RuntimeError(str(calendar["message"]))
    if not calendar["trading_day"]:
        reason = calendar.get("holiday") or "weekend"
        raise RuntimeError(f"The live paper session is unavailable: {reason}.")
    if now.time() > wall_time(15, 30):
        raise RuntimeError("The NSE session has ended for today.")
    if now.time() < wall_time(9, 15):
        raise RuntimeError("Start the paper session at or after 09:15 IST.")

    session_date = now.strftime("%Y-%m-%d")
    owner_id = uuid.uuid4().hex
    run_id = create_run(session_date, [], owner_id, LEASE_SECONDS)
    heartbeat_stop = threading.Event()
    lease_lost = threading.Event()

    def renew_lease() -> None:
        while not heartbeat_stop.wait(LEASE_HEARTBEAT_SECONDS):
            if not heartbeat_session_lease(run_id, owner_id, LEASE_SECONDS):
                lease_lost.set()
                stop_event.set()
                return

    heartbeat_thread = threading.Thread(
        target=renew_lease,
        name=f"paper-session-lease-{run_id}",
        daemon=True,
    )
    heartbeat_thread.start()
    failures: dict[str, str] = {}
    try:
        opening_bar_complete = datetime.combine(
            now.date(),
            wall_time(9, 20),
            tzinfo=IST,
        )
        while datetime.now(IST) < opening_bar_complete and not stop_event.is_set():
            update_run(
                run_id,
                detail="Waiting for the first completed 5-minute candle",
            )
            _wait(stop_event, 1)
        if stop_event.is_set():
            update_run(
                run_id,
                status="completed",
                progress=100,
                detail="Paper session stopped before the first completed candle.",
                finished=True,
            )
            return run_id

        update_run(
            run_id,
            detail=(
                f"Scanning NIFTY 100 with {picker_name} "
                "and approved picker settings"
            ),
        )
        code_cache: dict[str, str] = {}
        settings = approved_strategy_settings()
        picker_result = json.loads(
            scan_unusual_stocks(
                min_relative_volume=settings["min_relative_volume"],
                min_absolute_move_pct=settings["min_absolute_move_pct"],
                as_of=datetime.now(IST),
                stock_code_cache=code_cache,
                picker_name=picker_name,
                progress_callback=(
                    lambda done, total, symbol: update_run(
                        run_id,
                        progress=5 + 15 * done / max(total, 1),
                        detail=f"Picker: {symbol} ({done}/{total})",
                    )
                )
            )
        )
        for error in picker_result.get("failed_or_skipped", []):
            symbol, separator, detail = str(error).partition(":")
            failures[symbol if separator else error] = detail.strip() if separator else error
        symbols = [
            str(item["symbol"])
            for item in picker_result.get("picks", [])
            if item.get("symbol")
        ]
        symbols = sorted(
            set(symbols)
            | {
                str(trade["symbol"])
                for trade in open_trades()
                if trade["session_date"] == session_date
            }
        )
        set_run_symbols(run_id, symbols)
        started_at = datetime.fromisoformat(picker_result["as_of"]).astimezone(IST)
        breeze = _breeze_client()
        failures.update(
            {
                error.split(":", maxsplit=1)[0]: error
                for error in _recover_stale_positions(
                    breeze,
                    session_date,
                    datetime.now(IST),
                    code_cache,
                )
            }
        )
        if not symbols:
            _record_portfolio_snapshot(run_id, datetime.now(IST), {})
            final_status = "completed_with_errors" if failures else "completed"
            detail = (
                "No candidates met the picker criteria; no paper trades opened."
                if not failures
                else f"No candidates met the picker criteria. {next(reversed(failures.values()))}"
            )
            update_run(
                run_id,
                status=final_status,
                progress=100,
                detail=detail,
                finished=True,
            )
            return run_id

        latest_bars: dict[str, pd.DataFrame] = {}
        last_refreshed_symbols: set[str] = set()
        cycle = 0
        while not stop_event.is_set():
            cycle += 1
            refreshed_symbols: set[str] = set()
            cycle_now = datetime.now(IST)
            if cycle_now.time() > wall_time(15, 30):
                break
            for index, symbol in enumerate(symbols, start=1):
                if lease_lost.is_set():
                    raise RuntimeError(
                        "The paper session lost ownership of its database lease."
                    )
                market_progress = 20 + 70 * min(
                    (cycle_now.hour * 60 + cycle_now.minute - 555) / 375,
                    1,
                )
                update_run(
                    run_id,
                    progress=market_progress,
                    detail=f"Market cycle {cycle}: retrieving candles for {symbol} "
                    f"({index}/{len(symbols)})",
                )
                try:
                    fetch_error = None
                    for attempt in range(3):
                        try:
                            bars = _fetch_today(
                                breeze,
                                symbol,
                                code_cache,
                                cycle_now,
                                session_date,
                            )
                            fetch_error = None
                            break
                        except BreezeRequestBudgetExceeded:
                            raise
                        except Exception as error:
                            fetch_error = error
                            if attempt < 2:
                                _wait(stop_event, 2 ** attempt)
                    if fetch_error is not None:
                        raise RuntimeError(
                            f"Market-data request failed after 3 attempts: {fetch_error}"
                        ) from fetch_error
                    if lease_lost.is_set():
                        raise RuntimeError(
                            "The paper session lost ownership of its database lease."
                        )
                    latest_bars[symbol] = bars
                    if not bars.empty:
                        refreshed_symbols.add(symbol)
                    record_feed_result(
                        run_id,
                        has_data=not bars.empty,
                        data_at=(
                            str(bars.iloc[-1]["datetime"])
                            if not bars.empty
                            else None
                        ),
                    )
                    failures.pop(symbol, None)
                    action = _process_symbol(
                        run_id,
                        session_date,
                        symbol,
                        bars,
                        started_at,
                    )
                    if action:
                        update_run(
                            run_id,
                            detail=action,
                        )
                    _mark_open_positions(latest_bars, refreshed_symbols)
                except BreezeRequestBudgetExceeded:
                    raise
                except Exception as error:
                    failures[symbol] = str(error)
                    record_feed_result(run_id, error=str(error))
                if progress_callback is not None:
                    progress_callback(index, len(symbols), symbol)

            last_refreshed_symbols = refreshed_symbols
            _record_portfolio_snapshot(
                run_id,
                datetime.now(IST),
                latest_bars,
                refreshed_symbols,
            )
            if lease_lost.is_set():
                raise RuntimeError("The paper session lost ownership of its database lease.")
            if cycle_now.time() >= wall_time(15, 30):
                break
            _wait(stop_event, _poll_interval_seconds(len(symbols)))

        if lease_lost.is_set():
            raise RuntimeError("The paper session lost ownership of its database lease.")
        final_reason = "manual_stop" if stop_event.is_set() else "market_close"
        _flatten_open_positions(session_date, latest_bars, final_reason)
        _record_portfolio_snapshot(
            run_id,
            datetime.now(IST),
            latest_bars,
            last_refreshed_symbols,
        )
        if failures:
            last_symbol = list(failures)[-1]
            update_run(
                run_id,
                status="completed_with_errors",
                progress=100,
                detail=f"Session finished with {len(failures)} data or memory errors. "
                f"Last error: {last_symbol}: {failures[last_symbol]}",
                finished=True,
            )
        else:
            update_run(
                run_id,
                status="completed",
                progress=100,
                detail=f"Paper session completed after {cycle} data refresh cycle(s).",
                finished=True,
            )
        return run_id
    except Exception as error:
        update_run(
            run_id,
            status="failed",
            detail=f"Session failed: {error}",
            finished=True,
        )
        raise
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=LEASE_HEARTBEAT_SECONDS + 1)
