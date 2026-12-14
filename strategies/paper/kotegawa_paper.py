"""Kotegawa (BNF) style rebound, adapted for NSE. Places NO real orders."""
from datetime import datetime, timedelta, timezone
import time
from typing import Callable
import pandas as pd
from breeze_connect import BreezeConnect
from langchain_core.tools import tool

from broker_secrets import load_breeze_secrets

SYMBOLS = """RELIANCE HDFCBANK ICICIBANK INFY SBIN ITC LT AXISBANK
TATASTEEL JSWSTEEL HINDALCO VEDL ADANIENT ADANIPORTS BAJFINANCE MARUTI
M&M SUNPHARMA NTPC ONGC COALINDIA BEL PNB CANBK""".split()

PAPER_START = "2026-12-14"  # set once, then leave it alone
TRADE_VALUE = 20_000        # rupees per trade
ENTRY_DEV = -0.10           # buy when close is 10% below the 25-day average
STOP = 0.05
MAX_DAYS = 6
COST = 0.004                # per side; check your brokerage plan
IST = timezone(timedelta(hours=5, minutes=30))


def fetch(breeze, code):
    now = datetime.now(IST)
    fmt = "%Y-%m-%dT07:00:00.000Z"
    r = breeze.get_historical_data_v2(
        interval="1day", from_date=(now - timedelta(days=1400)).strftime(fmt),
        to_date=now.strftime(fmt), stock_code=code,
        exchange_code="NSE", product_type="cash")
    if not r.get("Success"):
        return None
    df = pd.DataFrame(r["Success"])
    df["date"] = df["datetime"].str[:10]
    df = df.astype({c: float for c in ["open", "high", "low", "close"]})
    df = df.sort_values("date")
    if (now.hour, now.minute) < (15, 45):
        df = df[df["date"] < now.strftime("%Y-%m-%d")]
    df = df.reset_index(drop=True)
    df["sma"] = df["close"].rolling(25).mean()
    df["dev"] = df["close"] / df["sma"] - 1
    # a 25%+ one-day move is probably a split or bonus: ignore that window
    jump = (df["close"].pct_change().abs() > 0.25).astype(int)
    df["clean"] = jump.rolling(25, min_periods=1).max() == 0
    return df


def simulate(df, start, end):
    """Signal at close, buy next open. Returns closed trades and open position."""
    trades, pos = [], None
    rows = list(df.itertuples())
    for prev, row in zip(rows, rows[1:]):
        if row.date >= end:
            break
        if pos is None:
            if prev.date >= start and prev.clean and prev.dev <= ENTRY_DEV:
                pos = {"date": row.date, "price": row.open, "days": 0}
            else:
                continue
        pos["days"] += 1
        stop = pos["price"] * (1 - STOP)
        exit_price = None
        if row.low <= stop:
            exit_price = min(row.open, stop)
        elif row.close >= row.sma * 0.98 or pos["days"] >= MAX_DAYS:
            exit_price = row.close       # rebound done, or it never came
        if exit_price:
            ret = exit_price / pos["price"] - 1
            net = TRADE_VALUE * (ret - COST * (2 + ret))
            trades.append((pos["date"], row.date, net))
            pos = None
    return trades, pos


def summary(title, trades):
    if not trades:
        return f"{title}: no closed trades"
    pnl = pd.Series([t[2] for t in sorted(trades, key=lambda t: t[1])])
    total = pd.concat([pd.Series([0.0]), pnl.cumsum()])
    return (
        f"{title}: trades {len(pnl)} | wins {(pnl > 0).mean():.0%} | "
        f"net Rs {pnl.sum():,.0f} | "
        f"worst drop Rs {(total.cummax() - total).max():,.0f}"
    )


def run_kotegawa_paper(
    symbols: list[str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> str:
    if symbols is None:
        symbols = SYMBOLS
    if not symbols:
        return "No symbols were provided; no strategy run was performed."

    secrets = load_breeze_secrets()
    breeze = BreezeConnect(api_key=secrets["API_KEY"])
    breeze.generate_session(
        api_secret=secrets["API_SECRET"],
        session_token=secrets["SESSION_TOKEN"],
    )
    back, paper, output = [], [], []
    for index, symbol in enumerate(symbols, start=1):
        try:
            code = breeze.get_names(exchange_code="NSE",
                                    stock_code=symbol)["isec_stock_code"]
            df = fetch(breeze, code)
        except Exception as e:
            output.append(f"skipped {symbol}: {e}")
        else:
            time.sleep(1)
            if df is None or len(df) < 30:
                output.append(f"skipped {symbol}: not enough data")
            else:
                back += simulate(df, "0000", PAPER_START)[0]
                closed, pos = simulate(df, PAPER_START, "9999")
                paper += closed
                last = df.iloc[-1]
                if pos:
                    output.append(
                        f"HOLDING {symbol}: bought {pos['date']} "
                        f"at {pos['price']:.2f}"
                    )
                elif last.date >= PAPER_START and last.clean and last.dev <= ENTRY_DEV:
                    output.append(
                        f"BUY NEXT SESSION {symbol}: "
                        f"{last.dev:.1%} from 25-day average"
                    )
        finally:
            if progress_callback is not None:
                progress_callback(index, len(symbols), symbol)
    output.extend((summary("Backtest", back), summary("Paper", paper)))
    return "\n".join(output)


@tool
def run_kotegawa_strategy(symbols: list[str] | None = None) -> str:
    """Run Kotegawa paper backtests for NSE tickers; places no orders.

    Args:
        symbols: NSE ticker symbols; defaults to the strategy's configured list.
    """
    return run_kotegawa_paper(symbols)


if __name__ == "__main__":
    print(run_kotegawa_strategy.invoke({}))