import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from bridge import mt5_time_pattern_bridge as engine
from test_trend_following_and_modes import fixture

spec = importlib.util.spec_from_file_location('local_search_reference', Path(__file__).parent/'fixtures/local_search_reference.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


class SearchOptimizationTests(unittest.TestCase):
    def test_compact_patterns_equal_original_definitions_and_train_thresholds(self):
        bars = fixture()
        variants = [bars, [dict(b, open=100., high=100., low=100., close=100.) for b in bars[:100]]]
        for data in variants:
            prices = tuple(np.array([b[k] for b in data]) for k in ('open', 'high', 'low', 'close'))
            for n in (1, 2, 5, 15, 30):
                for train_end in (2, len(data)//2):
                    with self.subTest(length=len(data), n=n, train_end=train_end):
                        max_end = len(data)-5
                        expected_thresholds = engine.local_thresholds(data[:train_end], n)
                        thresholds, entries = engine.prepare_local_pattern_entries(prices, n, train_end, max_end)
                        self.assertEqual(thresholds, expected_thresholds)
                        expected = [(i, tuple(matches)) for i in range(n-1, max_end+1)
                                    if (matches := engine.local_pattern_matches(data, i, n, thresholds))]
                        self.assertEqual(list(entries), expected)

    def test_vector_statistics_match_sequential_arithmetic_exactly(self):
        rng = np.random.default_rng(441)
        for count in (1, 63, 64, 65, 300, 10000):
            for direction in ('LONG', 'SHORT'):
                for notional, cost in ((5000., .85), (1., 0.), (100000., 7.)):
                    returns = rng.normal(.0001, .003, count).tolist()
                    self.assertEqual(engine.sample_metrics(returns, direction, notional, cost),
                                     reference.sample_metrics(returns, direction, notional, cost))
        for values in ([0.]*100, [.01]*100, [-.01]*100, [.001, -.001]*100):
            self.assertEqual(engine.sample_metrics(values, 'LONG', 5000., 0.),
                             reference.sample_metrics(values, 'LONG', 5000., 0.))

    def test_shared_feature_descriptions_match_original(self):
        bars = fixture()
        expected, expected_bounds = reference.build_local_features(bars, 60, calibration_end=1000)
        actual, bounds = engine.build_local_features(bars, 60, calibration_end=1000)
        self.assertEqual((actual, bounds), (expected, expected_bounds))
        self.assertLess(len({id(x) for x in actual}), len(actual)//2)

    def test_full_search_candidates_scores_and_curves_equal_frozen_search(self):
        bars = fixture()
        settings = engine.read_settings(Path('tests/fixtures/smoke_settings.json'))
        settings.update(local_min_bars=1, local_max_bars=6, local_horizon_min_bars=1,
                        local_horizon_max_bars=4, row_limit=60)
        for policy in ('legacy_ranked', 'profitable_all_samples'):
            with self.subTest(policy=policy), patch.object(engine, 'SUPPRESS_PROGRESS', True):
                args = ('EURUSD', 'fixture', 'H1', bars, dict(settings, result_selection=policy))
                expected, expected_summary = reference.analyze_local_symbol(*args)
                actual, summary = engine.analyze_local_symbol(*args)
                self.assertEqual(len(actual), len(expected))
                self.assertGreater(len(actual), 1)
                self.assertEqual(summary, expected_summary)
                for before, after in zip(expected, actual):
                    self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
