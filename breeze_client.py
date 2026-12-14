"""Shared, short-lived Breeze API client initialization."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from threading import Lock
import time
from typing import TYPE_CHECKING, Callable

from broker_secrets import load_breeze_secrets
from market_time import IST

if TYPE_CHECKING:
    from breeze_connect import BreezeConnect


class BreezeRequestBudgetExceeded(RuntimeError):
    """Raised when the process-local daily API request budget is exhausted."""


CLIENT_TTL = timedelta(hours=6)
_CLIENT_LOCK = Lock()
_CLIENT: BreezeConnect | None = None
_CLIENT_CREDENTIALS_HASH: bytes | None = None
_CLIENT_CREATED_AT: datetime | None = None


class RequestRateLimiter:
    def __init__(
        self,
        requests_per_minute: int,
        requests_per_day: int = 4500,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        day_provider: Callable[[], date] = lambda: datetime.now(IST).date(),
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be positive.")
        if requests_per_day < 1:
            raise ValueError("requests_per_day must be positive.")
        self._interval = 60.0 / requests_per_minute
        self._requests_per_day = requests_per_day
        self._clock = clock
        self._sleep = sleep
        self._day_provider = day_provider
        self._lock = Lock()
        self._next_request_at = 0.0
        self._current_date: date | None = None
        self._requests_today = 0

    @property
    def requests_per_minute(self) -> int:
        return round(60.0 / self._interval)

    @property
    def requests_per_day(self) -> int:
        return self._requests_per_day

    def acquire(self) -> float:
        with self._lock:
            today = self._day_provider()
            if today != self._current_date:
                self._current_date = today
                self._requests_today = 0
            if self._requests_today >= self._requests_per_day:
                raise BreezeRequestBudgetExceeded(
                    "The local Breeze safety budget of "
                    f"{self._requests_per_day} requests has been reached for {today}."
                )
            now = self._clock()
            scheduled_at = max(now, self._next_request_at)
            delay = scheduled_at - now
            if delay > 0:
                self._sleep(delay)
            self._next_request_at = scheduled_at + self._interval
            self._requests_today += 1
            return delay


MAX_BREEZE_REQUESTS_PER_MINUTE = 70
BREEZE_REQUEST_LIMITER = RequestRateLimiter(
    MAX_BREEZE_REQUESTS_PER_MINUTE
)


def _create_breeze_client(secrets: dict[str, str]) -> BreezeConnect:
    from breeze_connect import BreezeConnect

    client = BreezeConnect(api_key=secrets["API_KEY"])
    client.generate_session(
        api_secret=secrets["API_SECRET"],
        session_token=secrets["SESSION_TOKEN"],
    )
    return client


def get_breeze_client() -> BreezeConnect:
    secrets = load_breeze_secrets()
    credential_fingerprint = sha256(
        "\0".join(
            secrets[key] for key in ("API_KEY", "API_SECRET", "SESSION_TOKEN")
        ).encode("utf-8")
    ).digest()
    now = datetime.now(timezone.utc)

    global _CLIENT, _CLIENT_CREDENTIALS_HASH, _CLIENT_CREATED_AT
    with _CLIENT_LOCK:
        if (
            _CLIENT is not None
            and _CLIENT_CREDENTIALS_HASH == credential_fingerprint
            and _CLIENT_CREATED_AT is not None
            and now - _CLIENT_CREATED_AT < CLIENT_TTL
        ):
            return _CLIENT

        client = _create_breeze_client(secrets)
        _CLIENT = client
        _CLIENT_CREDENTIALS_HASH = credential_fingerprint
        _CLIENT_CREATED_AT = now
        return client
