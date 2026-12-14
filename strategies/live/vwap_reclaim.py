"""VWAP reclaim signals for the live paper engine."""
from datetime import datetime
from typing import Any

import pandas as pd


NAME = "vwap_reclaim"
ENTRY_START = "09:30"
ENTRY_CUTOFF = "14:00"


def find_entry(
    bars: pd.DataFrame,
    allow_before: datetime,
    max_extension_pct: float = 1.0,
) -> dict[str, Any] | None:
    if "volume" not in bars.columns:
        return None

    values = bars.copy()
    values["volume"] = pd.to_numeric(values["volume"], errors="coerce")
    values = values[values["volume"] > 0].copy()
    if len(values) < 2:
        return None
    typical_price = (values["high"] + values["low"] + values["close"]) / 3
    values["vwap"] = (
        (typical_price * values["volume"]).cumsum()
        / values["volume"].cumsum()
    )
    values = values.reset_index(drop=True)

    for index in range(1, len(values)):
        prior = values.iloc[index - 1]
        bar = values.iloc[index]
        if not ENTRY_START <= bar["time"] < ENTRY_CUTOFF:
            continue
        bar_time = datetime.fromisoformat(
            f"{bar['date']}T{bar['time']}:00+05:30"
        )
        if bar_time < allow_before:
            continue
        if (
            prior["close"] <= prior["vwap"]
            and bar["close"] > bar["vwap"]
            and bar["close"] > bar["open"]
        ):
            entry_price = float(bar["close"])
            stop_price = float(bar["low"])
            extension_pct = (entry_price / float(bar["vwap"]) - 1) * 100
            if entry_price <= stop_price or extension_pct > max_extension_pct:
                continue
            return {
                "entry_time": f"{bar['date']}T{bar['time']}:00+05:30",
                "entry_price": entry_price,
                "stop_price": stop_price,
                "signal_vwap": float(bar["vwap"]),
                "extension_pct": extension_pct,
            }
    return None
