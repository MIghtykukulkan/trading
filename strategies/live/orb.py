"""Opening-range breakout signals for the live paper engine."""
from datetime import datetime
from typing import Any

import pandas as pd


NAME = "live_orb"
OPENING_START = "09:15"
OPENING_END = "09:30"
ENTRY_CUTOFF = "14:00"


def opening_range(bars: pd.DataFrame) -> tuple[float, float] | None:
    opening = bars[
        (bars["time"] >= OPENING_START)
        & (bars["time"] < OPENING_END)
    ]
    if len(opening) < 3:
        return None
    return float(opening["high"].max()), float(opening["low"].min())


def find_entry(
    bars: pd.DataFrame,
    opening_high: float,
    opening_low: float,
    allow_before: datetime,
) -> dict[str, Any] | None:
    candidates = bars[bars["time"] >= OPENING_END].reset_index(drop=True)
    opening = bars[bars["time"] < OPENING_END]
    if opening.empty:
        return None

    for index, bar in candidates.iterrows():
        prior = candidates.iloc[index - 1] if index else opening.iloc[-1]
        bar_time = datetime.fromisoformat(
            f"{bar['date']}T{bar['time']}:00+05:30"
        )
        if bar_time < allow_before or bar["time"] >= ENTRY_CUTOFF:
            continue
        if prior["close"] <= opening_high < bar["close"]:
            entry_price = float(bar["close"])
            if entry_price <= opening_low:
                return None
            return {
                "entry_time": f"{bar['date']}T{bar['time']}:00+05:30",
                "entry_price": entry_price,
                "stop_price": opening_low,
            }
    return None
