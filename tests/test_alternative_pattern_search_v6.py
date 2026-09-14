from __future__ import annotations

import unittest
import numpy as np

from research import alternative_pattern_search_v6 as v6
from research import alternative_patterns_v6_postcheck as postcheck


class AlternativePatternV6Tests(unittest.TestCase):
    def test_fixed_unique_rules(self):
        self.assertEqual(sum(map(len, v6.RULES.values())), 50)
        for rules in v6.RULES.values():
            self.assertEqual(len(rules), len({r.key for r in rules}))

    def test_same_hour_volume_is_causal(self):
        times = np.arange(24 * 25, dtype=np.int64) * v6.HOUR
        volume = np.full(len(times), 10.0)
        volume[24 * 21 + 21] = 50
        first = v6.same_hour_volume(times, volume)
        self.assertAlmostEqual(first[24 * 21 + 21], 5)
        volume[24 * 22:] = 100000
        second = v6.same_hour_volume(times, volume)
        np.testing.assert_allclose(first[:24 * 22], second[:24 * 22], equal_nan=True)

    def test_same_hour_does_not_use_other_hours(self):
        times = np.arange(24 * 23, dtype=np.int64) * v6.HOUR
        volume = np.full(len(times), 10.0)
        volume[(times // v6.HOUR) % 24 == 20] = 999
        values = v6.same_hour_volume(times, volume)
        self.assertAlmostEqual(values[24 * 21 + 21], 1)

    def test_split_purges_boundary_crossings(self):
        boundary = v6.BOUNDARIES[3]
        self.assertIsNone(v6.split_for_interval(boundary - v6.HOUR, boundary + v6.HOUR))
        self.assertEqual(v6.split_for_interval(boundary - v6.HOUR, boundary), 2)
        self.assertEqual(v6.split_for_interval(boundary, boundary + v6.HOUR), 3)

    def test_forward_cutoff_is_strict(self):
        self.assertEqual(v6.split_for_interval(v6.CUTOFF - v6.HOUR, v6.CUTOFF), 3)
        self.assertIsNone(v6.split_for_interval(v6.CUTOFF, v6.CUTOFF + v6.HOUR))
        self.assertIsNone(v6.split_for_interval(v6.CUTOFF - v6.HOUR, v6.CUTOFF + v6.HOUR))

    def test_h1_missing_entry_bar_rejected(self):
        t = v6.BOUNDARIES[3]
        a = {"time": np.asarray([t, t + 2 * v6.HOUR, t + 3 * v6.HOUR])}
        self.assertEqual(v6.candidate_indices(a, np.asarray([True, False, False]), "H1"), [])

    def test_d1_accepts_weekend_not_large_hole(self):
        t = v6.BOUNDARIES[3]
        a = {"time": t + np.asarray([0, 3, 4]) * v6.DAY}
        self.assertEqual(v6.candidate_indices(a, np.asarray([True, False, False]), "D1"), [(0, 2, 3)])
        a["time"][1:] += 8 * v6.DAY
        self.assertEqual(v6.candidate_indices(a, np.asarray([True, False, False]), "D1"), [])

    def test_nonoverlap_per_pair_allows_exit_reentry(self):
        events = [{"symbol": s, "entry_ms": entry, "exit_ms": exit_} for s, entry, exit_ in (("A", 10, 30), ("A", 20, 40), ("B", 20, 40), ("A", 30, 50))]
        result = v6.purge(events)
        self.assertEqual([(e["symbol"], e["entry_ms"]) for e in result], [("A", 10), ("B", 20), ("A", 30)])

    def test_return_direction_and_cost(self):
        self.assertEqual(v6.signed_return(1, 100, 102, 2, 1), (1, .005))
        self.assertEqual(v6.signed_return(-1, 100, 102, 2, 1), (-1, .005))

    def test_selection_ignores_oldtest_and_enforces_sample(self):
        a = {"variant": "H1:a", "tf": "H1", "sample_gate": 1, "development_floor2": .1, "net2_atr": .2, "n": 100, "OldTest_hit": 30}
        b = {**a, "variant": "H1:b", "development_floor2": .05, "OldTest_hit": 99}
        c = {**a, "variant": "H1:c", "sample_gate": 0, "development_floor2": 100}
        self.assertEqual(v6.select_development([a, b, c], "H1")["variant"], "H1:a")

    def test_bootstrap_keeps_zero_increment_for_identical_baseline(self):
        events = [{"month": m, "gross_atr": .2, "net_atr": .1} for m in ("2024-01", "2024-02", "2024-02")]
        stats = v6.cluster_bootstrap(events, ["2024-01", "2024-02"], np.random.default_rng(7), events)
        self.assertEqual(stats["delta_ci_lo"], 0)
        self.assertEqual(stats["delta_ci_hi"], 0)

    def test_stress_only_removes_positive_observations(self):
        events = [{"net_atr": value} for value in (-2, -1, .5, .1)]
        self.assertEqual([e["net_atr"] for e in postcheck.remove_best(events, 3)], [-2, -1])

    def test_baseline_stress_does_not_mutate_input(self):
        events = [{"net_atr": .5}, {"net_atr": .1}]
        postcheck.remove_best(events, 1)
        self.assertEqual(len(events), 2)


if __name__ == "__main__":
    unittest.main()
