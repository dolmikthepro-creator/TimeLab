import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from bridge import mt5_time_pattern_bridge as engine, saved_runs
from test_trend_following_and_modes import fixture


POLICY = {'result_selection': 'profitable_all_samples', 'row_limit': 600}


def positive_row(index=0, mode='local_nbar'):
    return dict(symbol='EURUSD', timeframe='H1', analysis_mode=mode,
                pattern_key=str(index), score=float(index), score_version=engine.research_score.VERSION,
                direction='LONG', window='fixture', in_rate=100., out_rate=100., validation_rate=100.,
                in_obs=1, validation_obs=1, out_obs=1,
                ev_in_usd=1., ev_validation_usd=2., ev_oos_usd=3.,
                _curve_points=[dict(date='2026-01-01', period='OOS', return_pct=.1,
                                    pnl_usd=3., cum_pnl_usd=3.)])


class ProfitableResultsTests(unittest.TestCase):
    def test_no_limit_or_sample_display_gate_across_modes(self):
        rows = [positive_row(i, mode) for mode in ('local_nbar', 'trend_following', 'pattern_search')
                for i in range(650)]
        settings = dict(POLICY, analysis_modes=['local_nbar', 'trend_following', 'pattern_search'],
                        min_display_trades_each_sample=10000)
        for balanced in (True, False):
            selected = engine.select_result_rows(rows, settings, balanced=balanced)
            self.assertEqual(len(selected), 1950)
            self.assertEqual([r['score'] for r in selected], sorted([r['score'] for r in rows], reverse=True))

    def test_all_three_evs_must_be_finite_strictly_positive_and_observed(self):
        row = positive_row()
        for key in ('ev_in_usd', 'ev_validation_usd', 'ev_oos_usd'):
            for value in (-1., 0., '', None, float('nan'), float('inf'), 'bad'):
                with self.subTest(key=key, value=value):
                    self.assertEqual(engine.filter_display_rows([dict(row, **{key: value})], POLICY), [])
        for key in ('in_obs', 'validation_obs', 'out_obs'):
            self.assertFalse(engine.row_has_positive_ev_on_all_samples(dict(row, **{key: 0})))

    def test_small_positive_ev_survives_rounding_and_csv_roundtrip(self):
        row = dict(positive_row(), ev_in_usd=0., ev_validation_usd=0., ev_oos_usd=0.,
                   _ev_samples=(.000001, .000002, .000003))
        self.assertTrue(engine.row_has_positive_ev_on_all_samples(row))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'results.csv'
            engine.write_results(path, [row])
            self.assertTrue(engine.row_has_positive_ev_on_all_samples(saved_runs.read_csv(path)[0]))

    def test_local_early_filter_matches_full_unlimited_catalogue(self):
        settings = engine.read_settings(Path('tests/fixtures/smoke_settings.json'))
        settings.update(row_limit=100000, min_display_trades_each_sample=0, require_nonnegative_ev=False)
        bars = fixture()
        with patch.object(engine, 'SUPPRESS_PROGRESS', True):
            reference, _ = engine.analyze_local_symbol('EURUSD', 'fixture', 'H1', bars, settings)
            actual, _ = engine.analyze_local_symbol('EURUSD', 'fixture', 'H1', bars,
                                                   dict(settings, **dict(POLICY, row_limit=1)))
        expected = [r for r in reference if engine.row_has_positive_ev_on_all_samples(r)]
        self.assertGreater(len(expected), 1)
        signature = lambda r: (r['pattern_key'], r['feature_suffix'], r['horizon_bars'], r['direction'])
        self.assertEqual({signature(r) for r in actual}, {signature(r) for r in expected})
        expected_by_key = {signature(r): r for r in expected}
        for row in actual:
            self.assertEqual(row['score'], expected_by_key[signature(row)]['score'])
            self.assertEqual(row['_curve_points'], expected_by_key[signature(row)]['_curve_points'])

    def test_history_and_progressive_curves_preserve_more_than_600_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            folder = data/'history'/'run'; folder.mkdir(parents=True)
            settings = json.loads(Path('tests/fixtures/smoke_settings.json').read_text())
            settings.update(POLICY, analysis_modes=['local_nbar', 'trend_following'])
            (folder/'settings.json').write_text(json.dumps(settings))
            stage_rows = []
            def analyze(tasks, *args):
                if stage_rows:
                    self.assertTrue(all('_curve_points' not in r for r in stage_rows[0]))
                    self.assertTrue((folder/'results.csv').is_file())
                mode = tasks[0][-1]
                rows = [positive_row(i, mode) for i in range(601)]
                rows.append(dict(positive_row(9999, mode), ev_oos_usd=-1))
                stage_rows.append(rows[:-1])
                return rows, ['fixture stage']
            with patch.object(engine, 'fetch_mt5_bars', return_value=({'EURUSD': []}, [])), \
                    patch.object(engine, 'analyze_loaded_symbols', side_effect=analyze), \
                    patch.object(engine, 'log'), patch.object(engine, 'progress'):
                self.assertEqual(saved_runs.run_saved(engine, 'analysis', folder, data), 0)
            rows = saved_runs.read_csv(folder/'results.csv')
            self.assertEqual(len(rows), 1202)
            self.assertEqual(json.loads((folder/'manifest.json').read_text())['rows'], 1202)
            self.assertEqual(len({r['curve_file'] for r in rows}), 1202)
            self.assertTrue(all(engine.row_has_positive_ev_on_all_samples(r) for r in rows))
            self.assertTrue(all(len(saved_runs.read_csv(Path(r['curve_file']))) == 1 for r in rows))

    @unittest.skipUnless(sys.platform == 'win32', 'NTFS compression is Windows-specific')
    def test_history_compression_is_inherited_and_lossless(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            if not saved_runs.enable_history_compression(folder):
                self.skipTest('Filesystem compression unavailable')
            curves = folder/'curves'; curves.mkdir()
            path = curves/'test.csv'
            data = b'2026-01-01;OOS;0.1234;1.5678;1000.3456\n' * 3000
            path.write_bytes(data)
            self.assertTrue(path.stat().st_file_attributes & 0x800)
            self.assertEqual(path.read_bytes(), data)

    def test_finished_stage_survives_later_stage_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            settings = json.loads(Path('tests/fixtures/smoke_settings.json').read_text())
            settings.update(POLICY, analysis_modes=['local_nbar', 'trend_following'])
            (folder/'settings.json').write_text(json.dumps(settings))
            with patch.object(engine, 'fetch_mt5_bars', return_value=({'EURUSD': []}, [])), \
                    patch.object(engine, 'analyze_loaded_symbols', side_effect=[([positive_row()], ['stage']), RuntimeError('later stage')]), \
                    patch.object(engine, 'log'), patch.object(engine, 'progress'):
                with self.assertRaisesRegex(RuntimeError, 'later stage'):
                    engine.run_analysis(folder/'settings.json', folder/'results.csv', folder/'summary.txt')
            rows = saved_runs.read_csv(folder/'results.csv')
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(saved_runs.read_csv(Path(rows[0]['curve_file']))), 1)


class BacktestPreparationTests(unittest.TestCase):
    def test_grid_results_match_uncached_simulation_for_both_exit_modes(self):
        bars = fixture()[:220]
        trades = [(i, i+5) for i in range(0, 213, 3)] + [(219, 250)]
        atr = engine.compute_atr_price_values(bars, 60)
        days = {engine.bar_day_minute(b)[0] for b in bars[30:180]}
        original = engine.simulate_candidate_period_details
        def uncached(*args, **kwargs):
            kwargs.pop('prepared_trades', None)
            return original(*args, **kwargs)
        for mode in ('fixed_tp', 'atr_trailing'):
            for direction in ('LONG', 'SHORT'):
                args = (trades, bars, atr, days, direction, [.25, 1., 3.], 5000., .85, mode)
                with patch.object(engine, 'simulate_candidate_period_details', side_effect=uncached):
                    expected = engine.optimize_robust_sl_tp(*args)
                actual = engine.optimize_robust_sl_tp(*args)
                self.assertIsNotNone(actual)
                self.assertEqual(actual, expected)

    def test_preparation_keeps_period_boundaries_and_prior_bar_atr(self):
        bars = fixture()[:100]
        atr = [None] * 10 + [2.] * 90
        day = engine.bar_day_minute(bars[25])[0]
        trades = [(0, 1), (9, 12), (23, 25), (25, 28), (46, 49), (99, 101)]
        self.assertEqual(engine.prepare_candidate_period_trades(trades, bars, atr, {day}), [(25, 28, 2.)])


if __name__ == '__main__':
    unittest.main()
