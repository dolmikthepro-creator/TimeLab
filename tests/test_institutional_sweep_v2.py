from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research import institutional_sweep_v2_test as study
from research import spike_retrace_strategy_test as base


class InstitutionalSweepV2Tests(unittest.TestCase):
    def make_record(self, **updates):
        values = {
            "pair_id": 0,
            "symbol": "EURUSD",
            "split": 0,
            "spike_index": 20,
            "entry_index": 21,
            "spike_time": 1_700_000_000_000,
            "base_entry_time": 1_700_086_400_000,
            "planned_exit_time": 1_700_259_200_000,
            "sweep_side": 1,
            "reversal_direction": -1,
            "atr": 0.01,
            "prior_level": 1.10,
            "midpoint": 1.09,
            "overshoot_atr": 0.3,
            "wick_fraction": 0.5,
            "close_back_atr": 0.4,
            "range_atr": 1.2,
            "log_volume_ratio": 0.1,
            "trend_extension": 1.0,
            "broad_median": 0.0,
            "broad_breadth": 0.2,
        }
        values.update(updates)
        return study.SweepRecord(**values)

    def test_usd_orientation_is_consistent(self):
        self.assertEqual(study.USD_ORIENTATION["EURUSD"], -1.0)
        self.assertEqual(study.USD_ORIENTATION["USDJPY"], 1.0)
        # EURUSD down and USDJPY up both describe USD strength.
        self.assertGreater(study.USD_ORIENTATION["EURUSD"] * -0.5, 0.0)
        self.assertGreater(study.USD_ORIENTATION["USDJPY"] * 0.5, 0.0)

    def test_score_scaler_uses_train_only(self):
        train = [self.make_record(overshoot_atr=value) for value in (0.1, 0.2, 0.3, 0.4)]
        final = self.make_record(split=3, overshoot_atr=1000.0)
        scaler = study.fit_scaler(train + [final])
        self.assertAlmostEqual(scaler.center["overshoot_atr"], 0.25)
        study.assign_scores(train + [final], scaler)
        self.assertLess(max(record.score for record in train), final.score)

    def test_broad_filter_is_directional(self):
        quiet = self.make_record(broad_median=0.14, broad_breadth=1.0)
        narrow = self.make_record(broad_median=1.0, broad_breadth=0.5)
        broad = self.make_record(broad_median=0.15, broad_breadth=2.0 / 3.0)
        self.assertFalse(study.is_broad(quiet))
        self.assertFalse(study.is_broad(narrow))
        self.assertTrue(study.is_broad(broad))

    def test_news_calendar_accepts_only_high_impact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.csv"
            path.write_text(
                "date,currency,impact,event\n"
                "2026-01-01,USD,high,NFP\n"
                "2026-01-02,EUR,low,minor\n",
                encoding="utf-8",
            )
            blocked, digest = study.load_news_calendar(path)
        self.assertIn(("2026-01-01", "USD"), blocked)
        self.assertNotIn(("2026-01-02", "EUR"), blocked)
        self.assertEqual(len(digest), 64)

    def test_missing_post_cutoff_d1_is_aggregated_from_complete_h1_day(self):
        day = study.parse_day("2026-08-03")
        h1 = [
            {
                "time": day + hour * study.HOUR_MS,
                "open": 1.0 + hour * 0.001,
                "high": 1.01 + hour * 0.001,
                "low": 0.99 + hour * 0.001,
                "close": 1.005 + hour * 0.001,
                "volume": 10.0,
            }
            for hour in range(20)
        ]
        incomplete, incomplete_added = study.append_missing_d1_from_h1(
            [], h1[:-1], day
        )
        self.assertEqual(incomplete_added, 0)
        self.assertEqual(incomplete, [])
        merged, added = study.append_missing_d1_from_h1([], h1, day)
        self.assertEqual(added, 1)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["time"], day)
        self.assertAlmostEqual(merged[0]["volume"], 200.0)

    def test_filter_outcomes_uses_pair_and_base_entry(self):
        record = self.make_record(score=2.0)
        outcomes = base.OutcomeSet(
            r=np.asarray([0.5, -0.5]),
            cost_r=np.asarray([0.1, 0.1]),
            pair=np.asarray([0, 1], dtype=np.int8),
            entry_time=np.asarray([record.base_entry_time, record.base_entry_time]),
            exit_time=np.asarray([record.planned_exit_time, record.planned_exit_time]),
            ambiguous=np.zeros(2, dtype=np.int8),
        )
        selected = study.filter_outcomes(
            outcomes, {record.key: record}, lambda item: item is not None and item.score > 1.0
        )
        self.assertEqual(selected.r.tolist(), [0.5])

    def test_h1_confirmation_waits_for_d1_close_and_enters_next_bar(self):
        spike = study.parse_day("2026-01-05")
        times = np.asarray([
            study.parse_day("2026-01-05") + 7 * study.HOUR_MS,
            study.parse_day("2026-01-06") + 7 * study.HOUR_MS,
            study.parse_day("2026-01-06") + 8 * study.HOUR_MS,
        ], dtype=np.int64)
        bundle = SimpleNamespace(h1={
            "time": times,
            "open": np.asarray([1.11, 1.11, 1.10]),
            "close": np.asarray([1.09, 1.10, 1.09]),
        })
        record = self.make_record(
            spike_time=spike,
            planned_exit_time=study.parse_day("2026-01-08"),
            prior_level=1.12,
            midpoint=1.10,
        )
        entry = study.find_h1_entry(bundle, record, "reversal")
        self.assertEqual(entry, 2)
        self.assertEqual(int(times[entry]), study.parse_day("2026-01-06") + 8 * study.HOUR_MS)

    def test_currency_cap_rejects_third_same_usd_bet(self):
        start = 1_700_000_000_000
        outcomes = base.OutcomeSet(
            r=np.asarray([0.2, 0.2, 0.2]),
            cost_r=np.zeros(3),
            pair=np.asarray([0, 1, 5], dtype=np.int8),
            entry_time=np.asarray([start, start, start]),
            exit_time=np.asarray([start + study.DAY_MS] * 3),
            ambiguous=np.zeros(3, dtype=np.int8),
        )
        metadata = {
            (0, start): {"symbol": "EURUSD", "direction": 1, "score": 3.0},
            (1, start): {"symbol": "GBPUSD", "direction": 1, "score": 2.0},
            (5, start): {"symbol": "AUDUSD", "direction": 1, "score": 1.0},
        }
        periods = {pair_id: (start - 1, start + 2 * study.DAY_MS) for pair_id in study.base.LONG_HISTORY_PAIRS}
        summary, trades = study.portfolio_with_currency_cap(
            outcomes, metadata, periods, cap_fraction=0.01
        )
        self.assertEqual(summary["trades"], 2)
        self.assertEqual(summary["skipped_currency_cap"], 1)
        self.assertEqual([trade["symbol"] for trade in trades], ["EURUSD", "GBPUSD"])


if __name__ == "__main__":
    unittest.main()
