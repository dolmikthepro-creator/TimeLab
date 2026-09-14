from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from research import institutional_sweep_v2_test as study
from research import sweep_improvement_search_v5 as v5


class SweepImprovementSearchV5Tests(unittest.TestCase):
    def test_rule_set_is_fixed_and_unique(self):
        self.assertEqual(len(v5.RULES), 49)
        self.assertEqual(len({rule.name for rule in v5.RULES}), 49)
        self.assertEqual(v5.RULES[0].name, "upper_base_v4")

    def test_condition_bounds_are_inclusive(self):
        features = {"value": 1.0, "weekday": 3}
        self.assertTrue(v5.condition_passes(v5.ge("value", 1.0), features))
        self.assertTrue(v5.condition_passes(v5.le("value", 1.0), features))
        self.assertTrue(v5.condition_passes(v5.between("value", 1.0, 2.0), features))
        self.assertTrue(v5.condition_passes(v5.one_of("weekday", 3, 4), features))

    def test_h4_quality_entry_waits_until_completed_h4(self):
        times = np.arange(5, dtype=np.int64) * study.HOUR_MS
        bundle = SimpleNamespace(h1={
            "time": times,
            "open": np.asarray([1.02, 1.01, 1.005, 1.000, 0.990]),
            "high": np.asarray([1.03, 1.02, 1.015, 1.010, 1.000]),
            "low": np.asarray([1.00, 0.995, 0.990, 0.980, 0.985]),
            "close": np.asarray([1.01, 1.005, 1.000, 0.990, 0.995]),
        })
        record = SimpleNamespace(
            prior_level=1.0,
            sweep_side=1,
            reversal_direction=-1,
            planned_exit_time=3 * study.DAY_MS,
            atr=0.05,
        )

        result = v5.h4_entry(bundle, record, first=1, mode="h4_quality60")

        self.assertIsNotNone(result)
        final, entry, features = result
        self.assertEqual(final, 3)
        self.assertEqual(entry, 4)
        self.assertGreaterEqual(features["h4_close_quality"], 0.60)

    def test_h4_entry_rejects_incomplete_four_hour_block(self):
        times = np.asarray([0, 1, 3, 4], dtype=np.int64) * study.HOUR_MS
        values = np.asarray([1.02, 1.01, 0.99, 0.98])
        bundle = SimpleNamespace(h1={
            "time": times,
            "open": values,
            "high": values + 0.01,
            "low": values - 0.01,
            "close": values - 0.005,
        })
        record = SimpleNamespace(
            prior_level=1.0,
            sweep_side=1,
            reversal_direction=-1,
            planned_exit_time=3 * study.DAY_MS,
            atr=0.05,
        )
        self.assertIsNone(v5.h4_entry(bundle, record, first=1, mode="h4_hold"))

    def test_select_candidate_uses_only_full_robust_upgrade(self):
        exploratory = {"variant": "high_score", "robust_upgrade": 0, "focused_sample_gate": 1, "development_score": 1.0}
        robust = {"variant": "robust", "robust_upgrade": 1, "focused_sample_gate": 1, "development_score": 0.2}
        baseline = {"variant": "upper_base_v4", "robust_upgrade": 0, "focused_sample_gate": 1, "development_score": 0.1}

        selected, tier = v5.select_candidate([exploratory, baseline, robust])

        self.assertEqual(selected["variant"], "robust")
        self.assertEqual(tier, "robust_upgrade")


if __name__ == "__main__":
    unittest.main()
