from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from research import institutional_sweep_v2_test as study
from research import sweep_improvement_search_v3 as search_v3


class SweepImprovementSearchV3Tests(unittest.TestCase):
    @staticmethod
    def record(start: int):
        return study.SweepRecord(
            pair_id=0,
            symbol="EURUSD",
            split=0,
            spike_index=0,
            entry_index=1,
            spike_time=start - study.DAY_MS,
            base_entry_time=start,
            planned_exit_time=start + 48 * study.HOUR_MS,
            sweep_side=-1,
            reversal_direction=1,
            atr=0.02,
            prior_level=1.0,
            midpoint=0.99,
            overshoot_atr=0.2,
            wick_fraction=0.45,
            close_back_atr=0.3,
            range_atr=1.4,
            log_volume_ratio=0.0,
            trend_extension=1.0,
            broad_median=0.0,
            broad_breadth=0.0,
        )

    @staticmethod
    def bundle(start: int, confirm_close: float = 1.006):
        count = 60
        opens = np.full(count, 1.001)
        closes = np.full(count, 1.001)
        opens[7], closes[7] = 0.998, confirm_close
        high = np.maximum(opens, closes) + 0.002
        low = np.minimum(opens, closes) - 0.002
        h1 = {
            "time": np.asarray([start + index * study.HOUR_MS for index in range(count)], dtype=np.int64),
            "open": opens,
            "high": high,
            "low": low,
            "close": closes,
            "volume_median_ratio": np.full(count, 1.2),
        }
        full_arrays = {"atr_ratio100": np.asarray([1.0])}
        return SimpleNamespace(h1=h1, full_arrays=full_arrays)

    def test_entry_is_next_bar_after_closed_confirmation(self):
        start = study.parse_day("2026-01-06")
        result = search_v3.entry_for_rule(
            self.bundle(start), self.record(start), search_v3.RULES[0]
        )
        self.assertIsNotNone(result)
        confirm, entry, _ = result
        self.assertEqual(confirm, 7)
        self.assertEqual(entry, 8)

    def test_stronger_body_rule_can_reject_weak_confirmation(self):
        start = study.parse_day("2026-01-06")
        weak = self.bundle(start, confirm_close=1.000)
        rule = next(item for item in search_v3.RULES if item.name == "body_d1_010")
        self.assertIsNone(search_v3.entry_for_rule(weak, self.record(start), rule))

    def test_d1_volume_filter_uses_frozen_signal_information(self):
        start = study.parse_day("2026-01-06")
        record = self.record(start)
        low_volume = next(item for item in search_v3.RULES if item.name == "d1_volume_150")
        self.assertFalse(search_v3.d1_rule_passes(low_volume, self.bundle(start), record))

    def test_selection_ignores_diagnostic_final_columns(self):
        rows = [
            {
                "variant": "a", "eligible": 1, "development_score": 0.2,
                "diagnostic_final_24h_mean_net_atr": -99.0,
            },
            {
                "variant": "b", "eligible": 1, "development_score": 0.1,
                "diagnostic_final_24h_mean_net_atr": 99.0,
            },
        ]
        self.assertEqual(search_v3.select_without_final(rows)["variant"], "a")

    def test_seen_forward_stops_before_clean_start(self):
        cutoff = study.parse_day("2026-07-15")
        clean = study.parse_day("2026-09-02")
        records = [
            SimpleNamespace(spike_time=cutoff),
            SimpleNamespace(spike_time=clean),
        ]
        kept = search_v3.old_forward_records(records, cutoff, clean)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].spike_time, cutoff)


if __name__ == "__main__":
    unittest.main()
