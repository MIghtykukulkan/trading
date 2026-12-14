"""Explicit timestamp conversions for NSE market data."""
from datetime import datetime, timedelta, timezone


UTC = timezone.utc
IST = timezone(timedelta(hours=5, minutes=30))


def to_breeze_timestamp(value: datetime) -> str:
    """Format an aware instant as the UTC timestamp expected by Breeze."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Breeze timestamps must be timezone-aware.")
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def to_market_datetime(value: object) -> datetime:
    """Parse a Breeze candle timestamp and return it in the NSE timezone.

    Offset-aware values (including a trailing Z) are treated as instants.
    Offset-naive values are interpreted as NSE-local wall time, matching
    the cash-market candle convention used by the strategy layer.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        timestamp = value.strip()
        if not timestamp:
            raise ValueError("Candle timestamp cannot be empty.")
        if timestamp.endswith("Z"):
            timestamp = f"{timestamp[:-1]}+00:00"
        parsed = datetime.fromisoformat(timestamp)
    else:
        raise TypeError("Candle timestamp must be a datetime or ISO string.")

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=IST)
    return parsed.astimezone(IST)
