"""NSE trading-day checks using the exchange holiday feed and a local cache."""
import json
from datetime import date, datetime, timedelta, timezone
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import URLError
from urllib.request import HTTPCookieProcessor, Request, build_opener


ROOT = Path(__file__).resolve().parent
CACHE_PATH = ROOT / "data" / "nse_holidays.json"
HOLIDAY_API = "https://www.nseindia.com/api/holiday-master?type=trading"
FRESH_FOR = timedelta(hours=24)
MAX_CACHE_AGE = timedelta(days=7)


class CalendarUnavailable(RuntimeError):
    """Raised when an up-to-date NSE calendar cannot be verified."""


def _parse_trading_date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueError("NSE holiday has no trading date.")
    for pattern in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(value.strip(), pattern).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized NSE holiday date: {value}")


def _extract_holidays(payload: object, year: int) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise ValueError("NSE holiday response was not a JSON object.")
    events = payload.get("CM") or payload.get("Capital Market")
    if not isinstance(events, list):
        raise ValueError("NSE holiday response did not contain the CM calendar.")

    holidays: dict[str, str] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        holiday_date = _parse_trading_date(
            event.get("tradingDate") or event.get("date")
        )
        if holiday_date.year == year:
            holidays[holiday_date.isoformat()] = str(
                event.get("description") or event.get("tradingDate") or "NSE holiday"
            )
    return holidays


def _read_cache() -> dict[str, object] | None:
    if not CACHE_PATH.exists():
        return None
    try:
        value = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CalendarUnavailable(f"Could not read the NSE holiday cache: {error}") from error
    if not isinstance(value, dict):
        raise CalendarUnavailable("The NSE holiday cache has an invalid format.")
    return value


def _fetch_holidays(year: int) -> dict[str, str]:
    cookies = CookieJar()
    opener = build_opener(HTTPCookieProcessor(cookies))
    headers = {
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
        "User-Agent": "Mozilla/5.0",
    }
    try:
        with opener.open(
            Request("https://www.nseindia.com/", headers=headers),
            timeout=10,
        ):
            pass
        response = opener.open(
            Request(HOLIDAY_API, headers=headers),
            timeout=10,
        )
        with response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CalendarUnavailable(f"Unable to retrieve the NSE holiday calendar: {error}") from error
    return _extract_holidays(payload, year)


def _cache_age(cache: dict[str, object]) -> timedelta | None:
    fetched_at = cache.get("fetched_at")
    if not isinstance(fetched_at, str):
        return None
    try:
        fetched = datetime.fromisoformat(fetched_at)
    except ValueError:
        return None
    if fetched.tzinfo is None:
        fetched = fetched.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - fetched.astimezone(timezone.utc)


def _holidays_for(year: int, force_refresh: bool = False) -> tuple[dict[str, str], str, bool]:
    cache = _read_cache()
    cached_years = cache.get("holidays", {}) if cache else {}
    cached_holidays = cached_years.get(str(year)) if isinstance(cached_years, dict) else None
    age = _cache_age(cache) if cache else None
    has_year = isinstance(cached_holidays, dict)

    if not force_refresh and has_year and age is not None and age <= FRESH_FOR:
        return cached_holidays, str(cache.get("fetched_at", "")), False

    try:
        holidays = _fetch_holidays(year)
    except CalendarUnavailable as error:
        if has_year and age is not None and age <= MAX_CACHE_AGE:
            return cached_holidays, str(cache.get("fetched_at", "")), True
        raise CalendarUnavailable(
            f"{error} No current NSE holiday cache is available; session startup "
            "is blocked until the calendar can be refreshed."
        ) from error

    years = dict(cached_years) if isinstance(cached_years, dict) else {}
    years[str(year)] = holidays
    updated = {
        "source": HOLIDAY_API,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "holidays": years,
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = CACHE_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    temporary_path.replace(CACHE_PATH)
    return holidays, str(updated["fetched_at"]), False


def calendar_status(day: date | None = None, force_refresh: bool = False) -> dict[str, object]:
    """Return whether a day is an NSE session and the calendar's freshness."""
    day = day or date.today()
    if day.weekday() >= 5 and not force_refresh:
        return {
            "available": True,
            "trading_day": False,
            "holiday": None,
            "fetched_at": None,
            "stale": False,
            "message": "NSE is closed on weekends.",
        }
    try:
        holidays, fetched_at, stale = _holidays_for(day.year, force_refresh)
    except CalendarUnavailable as error:
        return {
            "available": False,
            "trading_day": False,
            "holiday": None,
            "fetched_at": None,
            "stale": True,
            "message": str(error),
        }

    if day.weekday() >= 5:
        message = (
            f"NSE is closed on weekends. Holiday calendar refreshed at {fetched_at}."
            if not stale
            else f"NSE is closed on weekends. Refresh unavailable; using cached holidays from {fetched_at}."
        )
        return {
            "available": True,
            "trading_day": False,
            "holiday": None,
            "fetched_at": fetched_at,
            "stale": stale,
            "message": message,
        }

    holiday = holidays.get(day.isoformat())
    trading_day = day.weekday() < 5 and holiday is None
    message = (
        f"NSE refresh unavailable; using cached holidays from {fetched_at}."
        if stale
        else "NSE holiday calendar is current."
    )
    return {
        "available": True,
        "trading_day": trading_day,
        "holiday": holiday,
        "fetched_at": fetched_at,
        "stale": stale,
        "message": message,
    }
