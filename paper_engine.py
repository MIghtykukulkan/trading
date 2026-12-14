"""Intraday strategy simulation backed by live candles; never places orders."""
import json
import math
import threading
from datetime import datetime, time as wall_time, timedelta, timezone
from typing import Callable

import pandas as pd
from breeze_connect import BreezeConnect

from broker_secrets import load_breeze_secrets
from master_store import (
    add_trade,
    approved_strategy_settings,
    close_trade,
    create_run,
    get_trade,
    get_trade_by_id,
    get_symbol_state,
    open_trades,
    record_feed_result,
    save_symbol_state,
    set_run_symbols,
    trade_report,
    update_run,
)
from picker import scan_unusual_stocks
from research import remember_closed_trade
from nse_calendar import calendar_status
from strategies.live import orb, vwap_reclaim


IST = timezone(timedelta(hours=5, minutes=30))
INITIAL_CAPITAL = 100_000.0
RISK_PER_TRADE = 0.01
MAX_OPEN_POSITIONS = 5
COST_PER_SIDE = 0.001
POLL_SECONDS = 60
BAR_MINUTES = 5


def _breeze_client() -> BreezeConnect:
    secrets = load_breeze_secrets()
    breeze = BreezeConnect(api_key=secrets["API_KEY"])
    breeze.generate_session(
        api_secret=secrets["API_SECRET"],
        session_token=secrets["SESSION_TOKEN"],
    )
    return breeze


def _completed_intraday_bars(
    rows: list[dict[str, object]],
    now: datetime,
    session_date: str,
) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    required = {"datetime", "open", "high", "low", "close"}
    if frame.empty or not required.issubset(frame.columns):
        return pd.DataFrame()
    frame["date"] = frame["datetime"].astype(str).str[:10]
    frame["time"] = frame["datetime"].astype(str).str[11:16]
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

    start = now.replace(hour=9, minute=15, second=0, microsecond=0)
    response = breeze.get_historical_data_v2(
        interval="5minute",
        from_date=start.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        to_date=now.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        stock_code=code_cache[symbol],
        exchange_code="NSE",
        product_type="cash",
    )
    if response.get("Status") not in (200, "200") and "Success" not in response:
        raise RuntimeError(f"Breeze intraday-data request failed for {symbol}.")
    return _completed_intraday_bars(
        response.get("Success") or [],
        now,
        session_date,
    )


def _equity_and_cash() -> tuple[float, float]:
    report = trade_report()
    realized = float(report["realized_pnl"] or 0.0)
    equity = max(0.0, INITIAL_CAPITAL + realized)
    committed = sum(
        float(position["entry_price"]) * int(position["quantity"])
        for position in report["open_positions"]
    )
    return equity, max(0.0, equity - committed)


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
    closed_trade = get_trade_by_id(int(trade["id"]))
    if closed_trade is not None:
        remember_closed_trade(closed_trade)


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
        closed_trade = get_trade_by_id(int(trade["id"]))
        if closed_trade is not None:
            remember_closed_trade(closed_trade)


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
            response = breeze.get_historical_data_v2(
                interval="1day",
                from_date=(now - timedelta(days=10)).strftime(
                    "%Y-%m-%dT07:00:00.000Z"
                ),
                to_date=now.strftime("%Y-%m-%dT07:00:00.000Z"),
                stock_code=code_cache[symbol],
                exchange_code="NSE",
                product_type="cash",
            )
            frame = pd.DataFrame(response.get("Success") or [])
            if frame.empty or not {"datetime", "close"}.issubset(frame.columns):
                raise RuntimeError(f"No daily closing candle was returned for {symbol}.")
            frame["date"] = frame["datetime"].astype(str).str[:10]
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
            closed_trade = get_trade_by_id(int(trade["id"]))
            if closed_trade is not None:
                remember_closed_trade(closed_trade)
        except Exception as error:
            errors.append(f"{symbol}: stale position recovery failed: {error}")
    return errors


def _wait(stop_event: threading.Event, seconds: int) -> None:
    stop_event.wait(seconds)


def run_live_paper_session(
    stop_event: threading.Event,
    progress_callback: Callable[[int, int, str], None] | None = None,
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
    run_id = create_run(session_date, [])
    failures: dict[str, str] = {}
    try:
        update_run(
            run_id,
            detail="Scanning completed NIFTY 100 candles with approved picker settings",
        )
        settings = approved_strategy_settings()
        picker_result = json.loads(
            scan_unusual_stocks(
                min_relative_volume=settings["min_relative_volume"],
                min_absolute_move_pct=settings["min_absolute_move_pct"],
                progress_callback=(
                    lambda done, total, symbol: update_run(
                        run_id,
                        progress=5 + 15 * done / max(total, 1),
                        detail=f"Picker: {symbol} ({done}/{total})",
                    )
                )
            )
        )
        symbols = [
            str(item["symbol"])
            for item in picker_result.get("picks", [])
            if item.get("symbol")
        ]
        set_run_symbols(run_id, symbols)
        breeze = _breeze_client()
        code_cache: dict[str, str] = {}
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

        started_at = now
        latest_bars: dict[str, pd.DataFrame] = {}
        cycle = 0
        while not stop_event.is_set():
            cycle += 1
            cycle_now = datetime.now(IST)
            if cycle_now.time() > wall_time(15, 30):
                break
            for index, symbol in enumerate(symbols, start=1):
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
                        except Exception as error:
                            fetch_error = error
                            if attempt < 2:
                                _wait(stop_event, 2 ** attempt)
                    if fetch_error is not None:
                        raise RuntimeError(
                            f"Market-data request failed after 3 attempts: {fetch_error}"
                        ) from fetch_error
                    latest_bars[symbol] = bars
                    record_feed_result(run_id, has_data=not bars.empty)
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
                except Exception as error:
                    failures[symbol] = str(error)
                    record_feed_result(run_id, error=str(error))
                if progress_callback is not None:
                    progress_callback(index, len(symbols), symbol)

            if cycle_now.time() >= wall_time(15, 30):
                break
            _wait(stop_event, POLL_SECONDS)

        final_reason = "manual_stop" if stop_event.is_set() else "market_close"
        _flatten_open_positions(session_date, latest_bars, final_reason)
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
