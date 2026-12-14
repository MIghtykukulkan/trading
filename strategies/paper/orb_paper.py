"""Opening range breakout: intraday backtest + paper trading. Places NO real orders."""
from datetime import datetime, timedelta, timezone
import time
from typing import Callable
import pandas as pd
from breeze_connect import BreezeConnect
from langchain_core.tools import tool

from broker_secrets import load_breeze_secrets

STOCKS = ["RELIND", "ICIBAN", "INFTEC"]   # ICICI stock codes
PAPER_START = "2026-12-14"                # set once, then leave it alone
CAPITAL = 100_000                         # per stock
RISK = 0.01                               # lose about 1% if the stop is hit
REWARD = 2                                # target = 2 x risk
COST = 0.001                              # per side; check your brokerage plan
DAYS = 180
IST = timezone(timedelta(hours=5, minutes=30))


def fetch(breeze, stock):
    now = datetime.now(IST)
    fmt = "%Y-%m-%dT%H:%M:%S.000Z"
    rows, start = [], now - timedelta(days=DAYS)
    while start < now:                    # small chunks: 1000-candle limit
        end = min(start + timedelta(days=10), now)
        r = breeze.get_historical_data_v2(
            interval="5minute", from_date=start.strftime(fmt),
            to_date=end.strftime(fmt), stock_code=stock,
            exchange_code="NSE", product_type="cash")
        if r.get("Status") != 200:
            raise RuntimeError(f"{stock}: historical-data request failed.")
        rows += r.get("Success") or []
        start = end
        time.sleep(1)
    if not rows:
        raise RuntimeError(f"{stock}: no historical data returned.")
    df = pd.DataFrame(rows).drop_duplicates("datetime").sort_values("datetime")
    df = df.astype({c: float for c in ["open", "high", "low", "close"]})
    df["date"] = df["datetime"].str[:10]
    df["time"] = df["datetime"].str[11:16]
    df = df[(df["time"] >= "09:15") & (df["time"] < "15:30")]
    if (now.hour, now.minute) < (15, 45):  # skip the unfinished day
        df = df[df["date"] < now.strftime("%Y-%m-%d")]
    return df


def trade_day(day):
    """Long only, one trade a day. Returns net profit in rupees, or None."""
    opening = day[day["time"] < "09:30"]
    rest = day[day["time"] >= "09:30"].reset_index(drop=True)
    if opening.empty or rest.empty:
        return None
    high, low = opening["high"].max(), opening["low"].min()
    signal = rest.index[(rest["close"] > high) & (rest["time"] < "14:00")]
    if len(signal) == 0 or signal[0] + 1 >= len(rest):
        return None
    after = rest.iloc[signal[0] + 1:]      # enter at the next candle's open
    entry = after["open"].iloc[0]
    if entry <= low:
        return None
    qty = int(min(CAPITAL * RISK / (entry - low), CAPITAL / entry))
    if qty == 0:
        return None
    target = entry + REWARD * (entry - low)
    for c in after.itertuples():
        if c.low <= low:                   # stop checked first (cautious)
            exit_price = min(c.open, low)
            break
        if c.high >= target:
            exit_price = target
            break
        if c.time >= "15:10":
            exit_price = c.close
            break
    else:
        exit_price = after["close"].iloc[-1]
    return qty * (exit_price - entry) - qty * (exit_price + entry) * COST


def report(title, df):
    results = [(d, trade_day(g)) for d, g in df.groupby("date")]
    pnl = pd.Series([p for _, p in results if p is not None], dtype=float)
    if pnl.empty:
        return f"  {title}: no trades"
    equity = pd.concat([pd.Series([0.0]), pnl.cumsum()])
    drawdown = (equity.cummax() - equity).max()
    return (
        f"  {title}: trades {len(pnl)} | wins {(pnl > 0).mean():.0%} | "
        f"net Rs {pnl.sum():,.0f} | worst drop Rs {drawdown:,.0f}"
    )


def run_orb_paper(
    symbols: list[str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> str:
    if symbols is None:
        symbols = STOCKS
    if not symbols:
        return "No symbols were provided; no strategy run was performed."

    secrets = load_breeze_secrets()
    breeze = BreezeConnect(api_key=secrets["API_KEY"])
    breeze.generate_session(
        api_secret=secrets["API_SECRET"],
        session_token=secrets["SESSION_TOKEN"],
    )
    output = []
    for index, symbol in enumerate(symbols, start=1):
        try:
            stock_code = (
                symbol
                if symbol in STOCKS
                else breeze.get_names(
                    exchange_code="NSE",
                    stock_code=symbol,
                )["isec_stock_code"]
            )
            df = fetch(breeze, stock_code)
            output.append(f"\n{symbol}")
            output.append(report("Backtest", df[df["date"] < PAPER_START]))
            output.append(report("Paper", df[df["date"] >= PAPER_START]))
        finally:
            if progress_callback is not None:
                progress_callback(index, len(symbols), symbol)
    return "\n".join(output)


@tool
def run_orb_strategy(symbols: list[str] | None = None) -> str:
    """Run opening-range paper backtests for NSE tickers; places no orders.

    Args:
        symbols: NSE ticker symbols; defaults to the strategy's configured list.
    """
    return run_orb_paper(symbols)


if __name__ == "__main__":
    print(run_orb_strategy.invoke({}))