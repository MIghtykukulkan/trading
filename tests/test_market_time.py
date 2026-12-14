import unittest
from datetime import datetime, timedelta, timezone

from market_time import IST, to_breeze_timestamp, to_market_datetime


class MarketTimeTests(unittest.TestCase):
    def test_market_time_is_converted_to_utc_for_breeze(self):
        value = datetime(2026, 12, 14, 9, 15, tzinfo=IST)

        self.assertEqual(
            to_breeze_timestamp(value),
            "2026-12-14T03:45:00.000Z",
        )

    def test_utc_response_is_converted_to_nse_local_time(self):
        value = to_market_datetime("2026-12-14T03:45:00.000Z")

        self.assertEqual(value.strftime("%Y-%m-%dT%H:%M:%S%z"), "2026-12-14T09:15:00+0530")

    def test_offset_naive_response_is_interpreted_as_nse_local_time(self):
        value = to_market_datetime("2026-12-14 09:15:00")

        self.assertEqual(value.strftime("%Y-%m-%dT%H:%M:%S%z"), "2026-12-14T09:15:00+0530")

    def test_non_utc_aware_response_preserves_the_instant(self):
        value = datetime(
            2026,
            12,
            14,
            9,
            15,
            tzinfo=timezone(timedelta(hours=5, minutes=30)),
        )

        self.assertEqual(to_market_datetime(value).hour, 9)

    def test_breeze_timestamp_rejects_naive_request_time(self):
        with self.assertRaises(ValueError):
            to_breeze_timestamp(datetime(2026, 12, 14, 9, 15))


if __name__ == "__main__":
    unittest.main()
