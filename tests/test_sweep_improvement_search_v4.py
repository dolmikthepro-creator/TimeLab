from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from research import institutional_sweep_v2_test as study
from research import sweep_improvement_search_v4 as search_v4
from research import sweep_improvement_v4_postcheck as postcheck


class SweepImprovementSearchV4Tests(unittest.TestCase):
    def test_declared_rule_set_is_fixed_and_unique(self):
        self.assertEqual(len(search_v4.RULES), 37)
        self.assertEqual(len({rule.name for rule in search_v4.RULES}), 37)

    def test_best_combination_includes_boundary_values(self):
        arrays = {
            "atr_ratio100": np.asarray([1.2]),
            "tr5_ratio20": np.asarray([0.9]),
            "prior_range5_atr": np.asarray([3.0]),
            "body_fraction": np.asarray([0.4]),
            "direction": np.asarray([1]),
            "streak": np.asarray([1]),
        }
        bundle = SimpleNamespace(full_arrays=arrays)
        record = SimpleNamespace(
            spike_index=0,
            trend_extension=2.0,
            sweep_side=1,
            broad_median=0.0,
            broad_breadth=0.5,
        )
        rule = next(rule for rule in search_v4.RULES if rule.name == "atr120_trend_0_2")
        self.assertTrue(search_v4.d1_rule_passes(rule, bundle, record))

    def test_compression_filter_rejects_wide_previous_bars(self):
        arrays = {
            "atr_ratio100": np.asarray([1.0]),
            "tr5_ratio20": np.asarray([1.01]),
            "prior_range5_atr": np.asarray([3.0]),
            "body_fraction": np.asarray([0.4]),
            "direction": np.asarray([1]),
            "streak": np.asarray([1]),
        }
        bundle = SimpleNamespace(full_arrays=arrays)
        record = SimpleNamespace(
            spike_index=0,
            trend_extension=1.0,
            sweep_side=1,
            broad_median=0.0,
            broad_breadth=0.5,
        )
        rule = next(rule for rule in search_v4.RULES if rule.name == "compression_tr5_le100")
        self.assertFalse(search_v4.d1_rule_passes(rule, bundle, record))

    def test_followthrough_enters_only_after_second_bar_closes(self):
        start = study.parse_day("2026-01-06")
        opens = np.asarray([0.99, 1.01, 1.02])
        closes = np.asarray([1.01, 1.02, 1.03])
        h1 = {
            "time": np.asarray([start + index * study.HOUR_MS for index in range(3)]),
            "open": opens,
            "close": closes,
            "high": np.maximum(opens, closes) + 0.001,
            "low": np.minimum(opens, closes) - 0.001,
        }
        bundle = SimpleNamespace(h1=h1)
        record = SimpleNamespace(
            prior_level=1.0,
            sweep_side=-1,
            reversal_direction=1,
            midpoint=1.005,
        )
        rule = search_v4.AdvancedRule("x", "x", "x", confirmation_mode="followthrough")
        final, entry = search_v4.sequence_confirmation(rule, bundle, record, 0)
        self.assertEqual(final, 1)
        self.assertEqual(entry, 2)

    def test_robust_candidate_has_priority_over_higher_nonrobust_score(self):
        robust = {
            "variant": "robust",
            "robust_eligible": 1,
            "eligible": 1,
            "development_score": 0.1,
        }
        nonrobust = {
            "variant": "fragile",
            "robust_eligible": 0,
            "eligible": 1,
            "development_score": 0.5,
        }
        selected, tier = search_v4.select_candidate([nonrobust, robust])
        self.assertEqual(selected["variant"], "robust")
        self.assertEqual(tier, "robust_leave_one_pair_out")

    def test_postcheck_removes_best_outlier_without_hiding_other_rows(self):
        rows = [
            {
                "close_atr": 1.0,
                "net_atr": 0.9,
                "double_cost_atr": 0.8,
                "symbol": "EURUSD",
                "signal_date": "2026-01-01",
            },
            {
                "close_atr": 20.0,
                "net_atr": 19.9,
                "double_cost_atr": 19.8,
                "symbol": "USDCHF",
                "signal_date": "2026-01-02",
            },
        ]
        result = postcheck.robust_metrics(rows)
        self.assertAlmostEqual(result["remove_best_mean_atr"], 0.9)
        self.assertAlmostEqual(result["clip1_mean_atr"], 0.95)

    def test_postcheck_equal_pair_weight_prevents_large_pair_domination(self):
        rows = [
            {
                "close_atr": 1.0,
                "net_atr": 1.0,
                "double_cost_atr": 1.0,
                "symbol": "EURUSD",
                "signal_date": "2026-01-01",
            },
            {
                "close_atr": 1.0,
                "net_atr": 1.0,
                "double_cost_atr": 1.0,
                "symbol": "EURUSD",
                "signal_date": "2026-01-02",
            },
            {
                "close_atr": -1.0,
                "net_atr": -1.0,
                "double_cost_atr": -1.0,
                "symbol": "USDJPY",
                "signal_date": "2026-01-03",
            },
        ]
        result = postcheck.robust_metrics(rows)
        self.assertAlmostEqual(result["mean_net_atr"], 1.0 / 3.0)
        self.assertAlmostEqual(result["equal_pair_mean_atr"], 0.0)


if __name__ == "__main__":
    unittest.main()
