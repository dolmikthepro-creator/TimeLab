from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from research import frozen_sweep_forward_monitor as monitor
from research import institutional_sweep_v2_test as study


class FrozenSweepForwardMonitorTests(unittest.TestCase):
    @staticmethod
    def h1_arrays(start: int, count: int, opens: list[float] | None = None, closes: list[float] | None = None):
        open_values = np.asarray(opens or [1.0] * count, dtype=np.float64)
        close_values = np.asarray(closes or [1.0] * count, dtype=np.float64)
        return {
            "time": np.asarray([start + hour * study.HOUR_MS for hour in range(count)], dtype=np.int64),
            "open": open_values,
            "high": np.maximum(open_values, close_values) + 0.01,
            "low": np.minimum(open_values, close_values) - 0.01,
            "close": close_values,
        }

    @staticmethod
    def signal(start: int, direction: int = 1):
        return {
            "signal_id": "EURUSD:2026-01-05:LOWER",
            "symbol": "EURUSD",
            "signal_date": "2026-01-05",
            "signal_time_ms": start - study.DAY_MS,
            "known_time_ms": start,
            "sweep": "LOWER" if direction > 0 else "UPPER",
            "direction": direction,
            "predicted_direction": "LONG" if direction > 0 else "SHORT",
            "prior_level": 1.0,
            "atr": 0.02,
            "news_context": "none",
        }

    def test_confirmation_uses_closed_opposite_bar_and_next_h1_open(self):
        start = study.parse_day("2026-01-06")
        opens = [1.0] * 12
        closes = [1.0] * 12
        # 07:00 UTC is bullish and closes back above a swept lower level.
        opens[7], closes[7] = 0.995, 1.005
        h1 = self.h1_arrays(start, 12, opens, closes)
        confirm, entry, observed = monitor.find_h1_reversal_confirmation(
            h1, self.signal(start, direction=1)
        )
        self.assertEqual(confirm, 7)
        self.assertEqual(entry, 8)
        self.assertEqual(observed, 12)

    def test_confirmation_does_not_enter_on_confirmation_bar(self):
        start = study.parse_day("2026-01-06")
        opens = [1.0] * 8
        closes = [1.0] * 8
        opens[7], closes[7] = 0.995, 1.005
        h1 = self.h1_arrays(start, 8, opens, closes)
        confirm, entry, _ = monitor.find_h1_reversal_confirmation(
            h1, self.signal(start, direction=1)
        )
        self.assertIsNone(confirm)
        self.assertIsNone(entry)

    def test_short_confirmation_close_quality_uses_distance_from_high(self):
        h1 = {
            "high": np.asarray([1.020]),
            "low": np.asarray([1.000]),
            "close": np.asarray([1.005]),
        }
        quality = monitor.confirmation_close_quality(h1, 0, direction=-1)
        self.assertAlmostEqual(quality, 0.75)

    def test_confirmation_quality_is_frozen_after_first_observation(self):
        h1 = {
            "high": np.asarray([1.020]),
            "low": np.asarray([1.000]),
            "close": np.asarray([1.005]),
        }
        quality = monitor.frozen_confirmation_close_quality(
            {"h1_close_quality": "0.61"}, h1, 0, direction=-1
        )
        self.assertEqual(quality, 0.61)

    def test_long_excursion_is_measured_without_stop_or_take_profit(self):
        start = study.parse_day("2026-01-06")
        h1 = {
            "time": np.asarray([start, start + study.HOUR_MS], dtype=np.int64),
            "open": np.asarray([1.00, 1.01]),
            "high": np.asarray([1.03, 1.04]),
            "low": np.asarray([0.99, 0.98]),
            "close": np.asarray([1.01, 1.02]),
        }
        row = monitor.excursion_row(
            self.signal(start, direction=1), h1, 0, "h1_reversal", 2, 0.0
        )
        self.assertEqual(row["complete"], 1)
        self.assertAlmostEqual(row["close_move_atr"], 1.0)
        self.assertAlmostEqual(row["mfe_atr"], 2.0)
        self.assertAlmostEqual(row["mae_atr"], 1.0)
        self.assertEqual(row["mfe_ge_1_5_atr"], 1)

    def test_incomplete_horizon_has_no_outcome_values(self):
        start = study.parse_day("2026-01-06")
        h1 = self.h1_arrays(start, 5)
        row = monitor.excursion_row(
            self.signal(start), h1, 0, "baseline_next_h1", 6, 1.5
        )
        self.assertEqual(row["complete"], 0)
        self.assertNotIn("mfe_atr", row)

    def test_timestamped_news_is_classified_relative_to_signal(self):
        start = study.parse_day("2026-01-06")
        signal = self.signal(start)
        event = monitor.NewsEvent(
            day="2026-01-05",
            currency="USD",
            impact="high",
            event="CPI",
            source="official",
            timestamp_ms=start - 6 * study.HOUR_MS,
        )
        context, count, details = monitor.classify_news(signal, start + 8 * study.HOUR_MS, [event], True)
        self.assertEqual(context, "during_signal_bar")
        self.assertEqual(count, 1)
        self.assertIn("USD:CPI", details)

    def test_news_loader_filters_low_impact_and_hashes_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.csv"
            path.write_text(
                "datetime_utc;date;currency;impact;event;source\n"
                "2026-01-05T13:30:00Z;;USD;high;CPI;BLS\n"
                ";2026-01-06;EUR;low;Minor;ECB\n",
                encoding="utf-8",
            )
            events, digest = monitor.load_news_events(path)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].currency, "USD")
        self.assertEqual(len(digest), 64)

    def test_journal_preserves_first_seen_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signals.csv"
            monitor.write_csv_atomic(
                path,
                [{"signal_id": "x", "first_seen_utc": "old", "status": "pending_h1"}],
                ["signal_id", "first_seen_utc", "status"],
            )
            rows = [{"signal_id": "x", "status": "confirmed_complete_48h"}]
            monitor.preserve_first_seen(rows, path, "new")
        self.assertEqual(rows[0]["first_seen_utc"], "old")
        self.assertEqual(rows[0]["last_updated_utc"], "new")

    def test_first_seen_d1_features_survive_broker_history_revision(self):
        current = {
            "signal_date": "2026-01-05",
            "atr": 0.03,
            "prior_level": 1.02,
            "atr_ratio100": 1.4,
            "trend_extension": 3.0,
            "status": "pending_h1",
        }
        previous = {
            "signal_date": "2026-01-05",
            "atr": "0.02",
            "prior_level": "1.0",
            "atr_ratio100": "1.1",
            "trend_extension": "1.5",
            "status": "awaiting_h1_data",
        }
        monitor.freeze_signal_features(current, previous)
        self.assertEqual(current["atr"], 0.02)
        self.assertEqual(current["prior_level"], 1.0)
        self.assertEqual(current["atr_ratio100"], 1.1)
        self.assertEqual(current["trend_extension"], 1.5)
        self.assertEqual(current["status"], "pending_h1")

    def test_wilson_interval_is_wide_for_ten_of_ten(self):
        low, high = monitor.wilson_interval(10, 10)
        self.assertLess(low, 80.0)
        self.assertAlmostEqual(high, 100.0)

    def test_grouped_summary_keeps_pairs_separate(self):
        rows = [
            {
                "symbol": "EURUSD",
                "news_context": "none",
                "entry_mode": "h1_reversal",
                "horizon_market_hours": 24,
                "complete": 1,
                "close_move_atr": 0.5,
                "close_net_atr": 0.48,
                "mfe_atr": 0.8,
                "mae_atr": 0.2,
            },
            {
                "symbol": "USDJPY",
                "news_context": "after_entry_24h",
                "entry_mode": "h1_reversal",
                "horizon_market_hours": 24,
                "complete": 1,
                "close_move_atr": -0.3,
                "close_net_atr": -0.32,
                "mfe_atr": 0.1,
                "mae_atr": 0.6,
            },
        ]
        groups = monitor.grouped_excursion_summaries(rows, "symbol")
        self.assertEqual([row["group"] for row in groups], ["EURUSD", "USDJPY"])
        self.assertEqual(groups[0]["direction_hit_pct"], 100.0)
        self.assertEqual(groups[1]["direction_hit_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
