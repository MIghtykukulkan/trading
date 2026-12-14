import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import master_store
import paper_engine
from picker import _activity_candidates
from nse_calendar import _extract_holidays


IST = timezone(timedelta(hours=5, minutes=30))


def _bars(breakout: bool) -> pd.DataFrame:
    rows = [
        ("09:15", 98.0, 100.0, 95.0, 98.0),
        ("09:20", 98.0, 101.0, 96.0, 100.0),
        ("09:25", 100.0, 102.0, 97.0, 101.0),
        ("09:30", 101.0, 103.0, 100.0, 102.5 if breakout else 101.5),
    ]
    return pd.DataFrame(
        [
            {
                "datetime": f"2025-02-03T{bar_time}:00.000Z",
                "date": "2025-02-03",
                "time": bar_time,
                "open": opening,
                "high": high,
                "low": low,
                "close": close,
            }
            for bar_time, opening, high, low, close in rows
        ]
    )


def _vwap_bars() -> pd.DataFrame:
    rows = [
        ("09:15", 98.0, 100.0, 95.0, 98.0, 100),
        ("09:20", 98.0, 101.0, 96.0, 100.0, 100),
        ("09:25", 100.0, 102.0, 97.0, 101.0, 100),
        ("09:30", 101.0, 101.5, 98.0, 98.5, 100),
        ("09:35", 98.5, 101.0, 98.4, 100.5, 800),
    ]
    return pd.DataFrame(
        [
            {
                "datetime": f"2025-02-03T{bar_time}:00.000Z",
                "date": "2025-02-03",
                "time": bar_time,
                "open": opening,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
            for bar_time, opening, high, low, close, volume in rows
        ]
    )


class PaperEngineTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        data_dir = Path(self.temporary_directory.name)
        self.data_dir_patch = patch.object(master_store, "DATA_DIR", data_dir)
        self.database_patch = patch.object(
            master_store,
            "DATABASE_PATH",
            data_dir / "master.sqlite3",
        )
        self.data_dir_patch.start()
        self.database_patch.start()
        master_store.initialize_store()
        self.run_id = master_store.create_run("2025-02-03", ["TEST"])

    def tearDown(self):
        self.database_patch.stop()
        self.data_dir_patch.stop()
        self.temporary_directory.cleanup()

    def test_completed_candle_filter_excludes_partial_bar(self):
        bars = [
            {
                "datetime": f"2025-02-03T09:{minute}:00.000Z",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
            }
            for minute in ("15", "20")
        ]

        result = paper_engine._completed_intraday_bars(
            bars,
            datetime(2025, 2, 3, 9, 24, tzinfo=IST),
            "2025-02-03",
        )

        self.assertEqual(result["time"].tolist(), ["09:15"])

    def test_breakout_opens_one_risk_limited_paper_position(self):
        message = paper_engine._process_symbol(
            self.run_id,
            "2025-02-03",
            "TEST",
            _bars(breakout=True),
            datetime(2025, 2, 3, 9, 15, tzinfo=IST),
        )
        second_message = paper_engine._process_symbol(
            self.run_id,
            "2025-02-03",
            "TEST",
            _bars(breakout=True),
            datetime(2025, 2, 3, 9, 15, tzinfo=IST),
        )

        self.assertIn("Paper entry TEST", message)
        self.assertIsNone(second_message)
        trades = master_store.open_trades(self.run_id)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["entry_price"], 102.5)
        self.assertEqual(trades[0]["stop_price"], 95.0)
        self.assertEqual(trades[0]["quantity"], 129)

    def test_stop_closes_trade_and_records_realized_loss(self):
        with patch.object(paper_engine, "remember_closed_trade"):
            paper_engine._process_symbol(
                self.run_id,
                "2025-02-03",
                "TEST",
                _bars(breakout=True),
                datetime(2025, 2, 3, 9, 15, tzinfo=IST),
            )
            trade = master_store.open_trades(self.run_id)[0]
            paper_engine._manage_open_trade(
                trade,
                pd.concat(
                    [
                        _bars(breakout=True),
                        pd.DataFrame(
                            [
                                {
                                    "datetime": "2025-02-03T09:35:00.000Z",
                                    "date": "2025-02-03",
                                    "time": "09:35",
                                    "open": 96.0,
                                    "high": 97.0,
                                    "low": 94.0,
                                    "close": 95.5,
                                }
                            ]
                        ),
                    ],
                    ignore_index=True,
                ),
            )

        report = master_store.trade_report()
        self.assertEqual(report["closed_count"], 1)
        self.assertLess(report["realized_pnl"], 0)
        self.assertEqual(report["trades"][0]["exit_reason"], "stop")

    def test_vwap_reclaim_opens_a_separately_tagged_paper_trade(self):
        message = paper_engine._process_symbol(
            self.run_id,
            "2025-02-03",
            "TEST",
            _vwap_bars(),
            datetime(2025, 2, 3, 9, 15, tzinfo=IST),
        )

        self.assertIn("vwap_reclaim", message)
        trades = master_store.open_trades(self.run_id)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["strategy"], "vwap_reclaim")
        self.assertEqual(trades[0]["entry_price"], 100.5)

    def test_approved_vwap_extension_can_filter_a_signal(self):
        proposal_id = master_store.create_proposal(
            "Restrict VWAP extension",
            "Test only",
            "https://example.test/source",
            {"vwap_max_extension_pct": 0.1},
        )
        master_store.decide_proposal(proposal_id, "approved")

        message = paper_engine._process_symbol(
            self.run_id,
            "2025-02-03",
            "TEST",
            _vwap_bars(),
            datetime(2025, 2, 3, 9, 15, tzinfo=IST),
        )

        self.assertIsNone(message)
        self.assertEqual(master_store.open_trades(self.run_id), [])

    def test_analytics_groups_trades_and_exports_csv(self):
        for symbol, strategy, exit_price, exit_time in (
            ("TEST", "live_orb", 95.0, "2025-02-03T10:00:00+05:30"),
            ("NEXT", "vwap_reclaim", 110.0, "2025-02-03T11:00:00+05:30"),
        ):
            existing_trade = master_store.get_trade(
                self.run_id, "2025-02-03", symbol, strategy
            )
            self.assertIsNone(existing_trade)
            master_store.add_trade(
                run_id=self.run_id,
                session_date="2025-02-03",
                symbol=symbol,
                strategy=strategy,
                entry_time="2025-02-03T09:30:00+05:30",
                entry_price=100.0,
                quantity=10,
                stop_price=95.0,
                target_price=110.0,
            )
            trade = master_store.get_trade(
                self.run_id, "2025-02-03", symbol, strategy
            )
            master_store.close_trade(
                int(trade["id"]),
                exit_time,
                exit_price,
                "test",
            )

        report = master_store.analytics_report()
        self.assertEqual(report["trade_count"], 2)
        self.assertEqual(set(report["by_strategy"]), {"live_orb", "vwap_reclaim"})
        self.assertGreater(report["max_drawdown"], 0)
        self.assertIn("strategy", master_store.export_trades_csv().splitlines()[0])

    def test_approved_settings_change_only_supported_parameters(self):
        proposal_id = master_store.create_proposal(
            "Adjust picker",
            "Test only",
            "https://example.test/source",
            {
                "min_relative_volume": 2.0,
                "target_r_multiple": 2.5,
                "vwap_max_extension_pct": 1.3,
            },
        )

        self.assertEqual(master_store.approved_strategy_settings()["target_r_multiple"], 2.0)
        master_store.decide_proposal(proposal_id, "approved")
        settings = master_store.approved_strategy_settings()
        self.assertEqual(settings["min_relative_volume"], 2.0)
        self.assertEqual(settings["target_r_multiple"], 2.5)
        self.assertEqual(settings["vwap_max_extension_pct"], 1.3)

    def test_nse_calendar_parser_uses_capital_market_holidays(self):
        result = _extract_holidays(
            {
                "CM": [
                    {
                        "tradingDate": "26-Jan-2025",
                        "description": "Republic Day",
                    },
                    {
                        "tradingDate": "01-Jan-2026",
                        "description": "Next year",
                    },
                ]
            },
            2025,
        )

        self.assertEqual(result, {"2025-01-26": "Republic Day"})

    def test_feed_errors_and_stale_runs_are_persisted(self):
        master_store.record_feed_result(self.run_id, error="temporary timeout")
        run = master_store.latest_run()
        self.assertEqual(run["consecutive_errors"], 1)
        self.assertEqual(run["total_errors"], 1)
        self.assertEqual(run["last_feed_error"], "temporary timeout")

        with master_store._connect() as connection:
            connection.execute(
                "UPDATE paper_runs SET last_heartbeat_at = ? WHERE id = ?",
                ("2000-01-01T00:00:00+00:00", self.run_id),
            )
        self.assertEqual(master_store.interrupt_stale_runs(), 1)
        self.assertEqual(master_store.latest_run()["status"], "interrupted")

    def test_picker_obeys_provided_thresholds(self):
        rows = [
            {"symbol": "A", "relative_volume": 1.8, "move_pct": 2.5},
            {"symbol": "B", "relative_volume": 2.2, "move_pct": -3.0},
        ]

        result = _activity_candidates(
            rows,
            min_relative_volume=2.0,
            min_absolute_move_pct=2.0,
        )

        self.assertEqual([row["symbol"] for row in result], ["B"])


if __name__ == "__main__":
    unittest.main()
