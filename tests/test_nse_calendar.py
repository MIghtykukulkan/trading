import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
import nse_calendar
from nse_calendar import CalendarUnavailable, calendar_status


UTC = timezone.utc


class NseCalendarTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.cache_path_patch = patch.object(
            nse_calendar,
            "CACHE_PATH",
            Path(self.temporary_directory.name) / "nse_holidays.json",
        )
        self.cache_path_patch.start()

    def tearDown(self):
        self.cache_path_patch.stop()
        self.temporary_directory.cleanup()

    def test_calendar_refresh_caches_nse_holidays(self):
        with patch.object(
            nse_calendar,
            "_fetch_holidays",
            return_value={"2026-01-26": "Republic Day"},
        ) as fetch:
            result = calendar_status(date(2026, 1, 26), force_refresh=True)

        self.assertTrue(result["available"])
        self.assertFalse(result["trading_day"])
        self.assertEqual(result["holiday"], "Republic Day")
        fetch.assert_called_once_with(2026)
        cached = json.loads(nse_calendar.CACHE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(cached["holidays"]["2026"]["2026-01-26"], "Republic Day")

    def test_calendar_fails_closed_without_a_current_cache(self):
        with patch.object(
            nse_calendar,
            "_fetch_holidays",
            side_effect=CalendarUnavailable("feed unavailable"),
        ):
            result = calendar_status(date(2026, 12, 14))

        self.assertFalse(result["available"])
        self.assertFalse(result["trading_day"])

    def test_calendar_uses_recent_stale_cache_with_warning(self):
        cache = {
            "fetched_at": (
                datetime.now(UTC) - timedelta(days=2)
            ).isoformat(),
            "holidays": {"2026": {"2026-12-15": "Holiday"}},
        }
        nse_calendar.CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
        with patch.object(
            nse_calendar,
            "_fetch_holidays",
            side_effect=CalendarUnavailable("feed unavailable"),
        ):
            result = calendar_status(date(2026, 12, 14))

        self.assertTrue(result["available"])
        self.assertTrue(result["trading_day"])
        self.assertTrue(result["stale"])

    def test_weekend_does_not_require_calendar_network(self):
        with patch.object(
            nse_calendar,
            "_fetch_holidays",
            side_effect=AssertionError("should not fetch"),
        ):
            result = calendar_status(date(2026, 12, 13))

        self.assertTrue(result["available"])
        self.assertFalse(result["trading_day"])


if __name__ == "__main__":
    unittest.main()
