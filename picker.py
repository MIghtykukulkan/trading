"""Scan NIFTY 100 constituents for unusually high volume and daily movement."""
import csv
import io
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Callable
from urllib.error import URLError
from urllib.request import Request, urlopen

import pandas as pd
from breeze_connect import BreezeConnect
from langchain_core.tools import tool

from broker_secrets import load_breeze_secrets


NIFTY100_CSV_URL = (
    "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv"
)
VOLUME_LOOKBACK = 20
MIN_RELATIVE_VOLUME = 1.5
MIN_ABSOLUTE_MOVE_PCT = 2.0
MAX_PICKS = 25
IST = timezone(timedelta(hours=5, minutes=30))


def _nifty100_symbols() -> list[str]:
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
    return symbols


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


def scan_unusual_stocks(
    progress_callback: Callable[[int, int, str], None] | None = None,
    min_relative_volume: float = MIN_RELATIVE_VOLUME,
    min_absolute_move_pct: float = MIN_ABSOLUTE_MOVE_PCT,
) -> str:
    """Scan NIFTY 100 and return up to 25 unusual-volume and movement candidates."""
    if not 1.0 <= min_relative_volume <= 3.0:
        raise ValueError("min_relative_volume must be between 1.0 and 3.0.")
    if not 1.0 <= min_absolute_move_pct <= 5.0:
        raise ValueError("min_absolute_move_pct must be between 1.0 and 5.0.")
    symbols = _nifty100_symbols()
    secrets = load_breeze_secrets()
    breeze = BreezeConnect(api_key=secrets["API_KEY"])
    breeze.generate_session(
        api_secret=secrets["API_SECRET"],
        session_token=secrets["SESSION_TOKEN"],
    )

    now = datetime.now(IST)
    date_format = "%Y-%m-%dT07:00:00.000Z"
    from_date = (now - timedelta(days=40)).strftime(date_format)
    to_date = now.strftime(date_format)
    candidates: list[dict[str, object]] = []
    failures: list[str] = []

    for index, symbol in enumerate(symbols, start=1):
        try:
            names = breeze.get_names(
                exchange_code="NSE",
                stock_code=symbol,
            )
            stock_code = names.get("isec_stock_code")
            if not stock_code:
                raise RuntimeError("Breeze did not return a stock code.")
            response = breeze.get_historical_data_v2(
                interval="1day",
                from_date=from_date,
                to_date=to_date,
                stock_code=stock_code,
                exchange_code="NSE",
                product_type="cash",
            )
            if response.get("Status") not in (200, "200") and "Success" not in response:
                raise RuntimeError("Breeze daily-data request was unsuccessful.")
            data = response.get("Success") or []
            if len(data) < VOLUME_LOOKBACK + 1:
                failures.append(f"{symbol}: insufficient daily history")
                continue

            frame = pd.DataFrame(data)
            if not {"datetime", "close", "volume"}.issubset(frame.columns):
                failures.append(f"{symbol}: missing close/volume fields")
                continue
            frame["date"] = frame["datetime"].str[:10]
            frame = frame.astype({"close": float, "volume": float})
            frame = frame.sort_values("date").reset_index(drop=True)
            if (now.hour, now.minute) < (15, 45):
                frame = frame[frame["date"] < now.strftime("%Y-%m-%d")]
                frame = frame.reset_index(drop=True)
            if len(frame) < VOLUME_LOOKBACK + 1:
                failures.append(f"{symbol}: insufficient completed daily history")
                continue

            latest = frame.iloc[-1]
            previous = frame.iloc[-VOLUME_LOOKBACK - 1 : -1]
            average_volume = previous["volume"].mean()
            latest_close = float(latest["close"])
            latest_volume = float(latest["volume"])
            previous_close = float(previous.iloc[-1]["close"])
            if (
                not pd.notna(average_volume)
                or not pd.notna(latest_close)
                or not pd.notna(latest_volume)
                or not pd.notna(previous_close)
                or average_volume <= 0
                or latest_close <= 0
                or previous_close <= 0
            ):
                failures.append(f"{symbol}: invalid price/volume data")
                continue

            move_pct = (latest_close / previous_close - 1) * 100
            candidates.append(
                {
                    "symbol": symbol,
                    "date": latest["date"],
                    "close": round(latest_close, 2),
                    "move_pct": round(float(move_pct), 2),
                    "volume": int(latest_volume),
                    "relative_volume": round(
                        latest_volume / average_volume, 2
                    ),
                }
            )
        except Exception as error:
            failures.append(f"{symbol}: market-data scan failed: {error}")
        finally:
            if progress_callback is not None:
                progress_callback(index, len(symbols), symbol)
            time.sleep(1)

    picks = _activity_candidates(
        candidates,
        min_relative_volume,
        min_absolute_move_pct,
    )
    result = {
        "universe": "NIFTY 100",
        "criteria": {
            "volume_vs_20_session_average_min": min_relative_volume,
            "absolute_daily_move_pct_min": min_absolute_move_pct,
            "max_picks": MAX_PICKS,
        },
        "scanned": len(symbols) - len(failures),
        "failed_or_skipped": failures,
        "picks": picks,
    }
    return json.dumps(result, indent=2)


@tool
def pick_unusual_stocks() -> str:
    """Scan NIFTY 100 and return up to 25 stocks with high volume and daily movement."""
    return scan_unusual_stocks()


if __name__ == "__main__":
    print(pick_unusual_stocks.invoke({}))
