import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import breeze_client
import picker
from market_time import IST


class _NoWaitLimiter:
    requests_per_minute = 70

    def acquire(self) -> float:
        return 0.0


class _FakeBreeze:
    def __init__(self) -> None:
        self.name_lookups: list[str] = []
        self.history_lookups: list[str] = []

    def get_names(self, exchange_code: str, stock_code: str) -> dict[str, str]:
        _ = exchange_code
        self.name_lookups.append(stock_code)
        return {"isec_stock_code": f"{stock_code}-CODE"}

    def get_historical_data_v2(
        self,
        interval: str,
        from_date: str,
        to_date: str,
        stock_code: str,
        exchange_code: str,
        product_type: str,
    ) -> dict[str, Any]:
        _ = interval, from_date, exchange_code, product_type
        self.history_lookups.append(stock_code)
        if stock_code == "BAD-CODE":
            raise RuntimeError("mock data request failure")
        as_of_date = datetime.fromisoformat(to_date.replace("Z", "+00:00"))
        session_date = as_of_date.astimezone(IST).date()
        rows: list[dict[str, object]] = []
        for days_ago in range(1, 11):
            day = (session_date - timedelta(days=days_ago)).isoformat()
            for bar_time in ("09:15", "09:20"):
                rows.append(
                    {
                        "datetime": f"{day}T{bar_time}:00+05:30",
                        "close": 100.0,
                        "volume": 10,
                    }
                )
        for bar_time, close in (("09:15", 101.0), ("09:20", 103.0)):
            rows.append(
                {
                    "datetime": (
                        f"{session_date.isoformat()}T{bar_time}:00+05:30"
                    ),
                    "close": close,
                    "volume": 100,
                }
            )
        return {"Status": 200, "Success": rows}


class PickerPerformanceTests(unittest.TestCase):
    def test_named_pickers_include_relaxed_fallback(self):
        rows = [
            {"symbol": "A", "relative_volume": 1.1, "move_pct": 1.0},
            {"symbol": "B", "relative_volume": 0.8, "move_pct": -0.5},
        ]

        self.assertEqual(
            set(picker.PICKER_OPTIONS),
            {
                "balanced_activity",
                "volume_surge",
                "momentum_leaders",
                "best_available",
            },
        )
        fallback = picker._picker_candidates(rows, "best_available")
        self.assertEqual([item["symbol"] for item in fallback], ["A", "B"])

    def test_volume_surge_picker_relaxes_move_requirement(self):
        rows = [
            {"symbol": "A", "relative_volume": 1.4, "move_pct": 0.6},
            {"symbol": "B", "relative_volume": 1.3, "move_pct": 4.0},
        ]

        picks = picker._picker_candidates(rows, "volume_surge")

        self.assertEqual([item["symbol"] for item in picks], ["B", "A"])

    def test_request_limiter_paces_calls(self):
        clock_value = [10.0]
        delays: list[float] = []

        def sleep(seconds: float) -> None:
            delays.append(seconds)
            clock_value[0] += seconds

        limiter = breeze_client.RequestRateLimiter(
            60,
            clock=lambda: clock_value[0],
            sleep=sleep,
        )

        self.assertEqual(limiter.acquire(), 0.0)
        self.assertEqual(limiter.acquire(), 1.0)
        self.assertEqual(limiter.acquire(), 1.0)
        self.assertEqual(delays, [1.0, 1.0])

    def test_request_limiter_enforces_daily_budget_and_resets_by_date(self):
        current_date = [date(2025, 2, 20)]
        limiter = breeze_client.RequestRateLimiter(
            70,
            requests_per_day=1,
            clock=lambda: 10.0,
            sleep=lambda _: None,
            day_provider=lambda: current_date[0],
        )

        limiter.acquire()
        with self.assertRaisesRegex(RuntimeError, "safety budget"):
            limiter.acquire()

        current_date[0] += timedelta(days=1)
        limiter.acquire()

    def test_nifty_constituents_are_cached_for_the_current_session_date(self):
        scan_time = datetime.now(IST)
        cache = {
            "constituents": {
                "session_date": scan_time.date().isoformat(),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "symbols": ["AAA", "BBB"],
            }
        }

        with patch.object(picker, "urlopen") as urlopen:
            symbols, cache_hit = picker._nifty100_symbols(cache, scan_time)

        self.assertEqual(symbols, ["AAA", "BBB"])
        self.assertTrue(cache_hit)
        urlopen.assert_not_called()

    def test_stock_code_cache_avoids_repeated_sdk_resolution(self):
        fetched_at = datetime.now(timezone.utc).isoformat()
        cache = {
            "stock_codes": {
                "AAA": {"code": "AAA-CODE", "fetched_at": fetched_at}
            }
        }
        resolved_codes: dict[str, str] = {}
        breeze = _FakeBreeze()

        code, cache_hit, resolution_seconds, resolution_count = (
            picker._resolve_stock_code(breeze, "AAA", cache, resolved_codes)
        )

        self.assertEqual(code, "AAA-CODE")
        self.assertTrue(cache_hit)
        self.assertEqual(resolution_seconds, 0.0)
        self.assertEqual(resolution_count, 0)
        self.assertEqual(resolved_codes, {"AAA": "AAA-CODE"})
        self.assertEqual(breeze.name_lookups, [])

    def test_scan_uses_bounded_workers_and_preserves_symbol_failures(self):
        symbols = ["AAA", "BBB", "BAD"]
        breeze = _FakeBreeze()
        resolved_codes: dict[str, str] = {}
        progress: list[tuple[int, int, str]] = []
        scan_time = datetime(2025, 2, 20, 9, 30, tzinfo=IST)
        cache = {"version": 1, "constituents": None, "stock_codes": {}}

        with (
            patch.object(picker, "_read_picker_cache", return_value=cache),
            patch.object(picker, "_write_picker_cache"),
            patch.object(
                picker,
                "_nifty100_symbols",
                return_value=(symbols, False),
            ),
            patch.object(picker, "BREEZE_REQUEST_LIMITER", _NoWaitLimiter()),
        ):
            result = json.loads(
                picker.scan_unusual_stocks(
                    progress_callback=lambda done, total, symbol: progress.append(
                        (done, total, symbol)
                    ),
                    as_of=scan_time,
                    breeze_client=breeze,
                    stock_code_cache=resolved_codes,
                )
            )

        self.assertEqual(result["scanned"], 2)
        self.assertEqual(
            {item["symbol"] for item in result["picks"]},
            {"AAA", "BBB"},
        )
        self.assertEqual(len(result["failed_or_skipped"]), 1)
        self.assertIn("BAD: intraday scan failed", result["failed_or_skipped"][0])
        self.assertEqual(result["performance"]["history_requests"], 3)
        self.assertEqual(result["performance"]["max_history_workers"], 3)
        self.assertEqual(len(progress), 3)
        self.assertEqual({item[2] for item in progress}, set(symbols))
        self.assertEqual(set(resolved_codes), set(symbols))

    def test_picker_cache_writes_atomically_and_merges_stock_codes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            cache_path = Path(temporary_directory) / "picker_cache.json"
            with patch.object(picker, "PICKER_CACHE_PATH", cache_path):
                picker._write_picker_cache(
                    {
                        "constituents": None,
                        "stock_codes": {
                            "AAA": {
                                "code": "AAA-CODE",
                                "fetched_at": datetime.now(timezone.utc).isoformat(),
                            }
                        },
                    }
                )
                saved = json.loads(cache_path.read_text(encoding="utf-8"))
                leftovers = list(Path(temporary_directory).glob("*.tmp"))

        self.assertEqual(saved["stock_codes"]["AAA"]["code"], "AAA-CODE")
        self.assertEqual(leftovers, [])

    def test_breeze_client_is_reused_for_matching_credentials(self):
        first_client = object()
        secrets = {
            "API_KEY": "key",
            "API_SECRET": "secret",
            "SESSION_TOKEN": "session",
        }
        with (
            patch.object(breeze_client, "_CLIENT", None),
            patch.object(breeze_client, "_CLIENT_CREDENTIALS_HASH", None),
            patch.object(breeze_client, "_CLIENT_CREATED_AT", None),
            patch.object(breeze_client, "load_breeze_secrets", return_value=secrets),
            patch.object(
                breeze_client,
                "_create_breeze_client",
                return_value=first_client,
            ) as create_client,
        ):
            first = breeze_client.get_breeze_client()
            second = breeze_client.get_breeze_client()

        self.assertIs(first, first_client)
        self.assertIs(second, first_client)
        create_client.assert_called_once_with(secrets)


if __name__ == "__main__":
    unittest.main()
