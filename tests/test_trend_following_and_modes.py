import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from bridge import mt5_time_pattern_bridge as bridge, trend_following_patterns as detector, research_score


def fixture():
    rng = np.random.default_rng(728)
    c = 100 + np.cumsum(rng.normal(.04, .4, 1800))
    o = np.r_[100., c[:-1]]
    return [dict(time=1704067200000+i*3600000, open=float(o[i]), close=float(c[i]),
                 high=float(max(o[i], c[i])+.2), low=float(min(o[i], c[i])-.2), volume=100.)
            for i in range(len(c))]


class TrendFollowingTests(unittest.TestCase):
    def test_prefix_invariance(self):
        bars = fixture()
        events = detector.detect(bars, 60)
        self.assertEqual({e['family'] for e in events}, set(detector.FAMILIES))
        for end in (80, 150, 350, 1000):
            self.assertEqual(detector.detect(bars[:end], 60), [e for e in events if e['signal_index'] < end])

    def test_long_short_symmetry(self):
        bars = fixture()
        mirror = [dict(b, open=300-b['open'], close=300-b['close'],
                       high=300-b['low'], low=300-b['high']) for b in bars]
        self.assertEqual([(e['signal_index'], e['family'], -e['prediction']) for e in detector.detect(bars,60)],
                         [(e['signal_index'], e['family'], e['prediction']) for e in detector.detect(mirror,60)])

    def test_missing_indicator_history_rejects_signal(self):
        bars = fixture()
        index = detector.detect(bars,60)[5]['signal_index']
        for b in bars[index-15:]:
            b['time'] += 3600000
        self.assertFalse(any(e['signal_index'] == index for e in detector.detect(bars,60)))

    def test_flat_and_short_history(self):
        bars = [dict(b, open=100, high=100, low=100, close=100) for b in fixture()]
        self.assertEqual(detector.detect(bars,60), [])
        self.assertEqual(detector.detect(bars[:50],60), [])

    def test_handler_and_trade_block(self):
        settings = bridge.read_settings(Path('tests/fixtures/smoke_settings.json'))
        with patch.object(bridge, 'SUPPRESS_PROGRESS', True):
            rows, _ = bridge.analyze_trend_following_symbol('EURUSD','fixture','H1',fixture(),settings)
        self.assertTrue(rows)
        self.assertEqual({r['direction'] for r in rows}, {'LONG','SHORT','BOTH'})
        self.assertTrue(all(r['analysis_mode'] == 'trend_following' and r['score_version'] == research_score.VERSION for r in rows))
        for row in rows:
            self.assertFalse(bridge.candidate_is_autotrade_eligible(dict(row, backtest_status='valid', backtest_strength='confirmed')))
        self.assertEqual(bridge.candidate_type(rows[0]), 'trend_following')


class ScoreTests(unittest.TestCase):
    def score(self, train, val, cost=0):
        return research_score.development_score(train, val, 'LONG', 1., cost)['score']

    def test_scale_invariance(self):
        data = np.tile([3., 1., -1., 2., -.5], 60)
        a = research_score.development_score(data, data, 'LONG', 1., .1)
        b = research_score.development_score(data, data, 'LONG', 1000., 100.)
        self.assertEqual(a['score'], b['score'])
        self.assertEqual(bridge.result_rank_key(a), bridge.result_rank_key(b))

    def test_test_and_win_rate_do_not_change_ranking(self):
        data = [3.,-1.,-1.]*100
        a = bridge.reliability_fields(data,data,[1.]*30,'LONG',1.,0.)
        b = bridge.reliability_fields(data,data,[-1e9]*50,'LONG',1.,0.)
        self.assertEqual(a['score'], b['score'])
        self.assertEqual(bridge.result_rank_key(dict(a,ev_in_usd=1)), bridge.result_rank_key(dict(b,ev_in_usd=1,validation_rate=99)))
        self.assertGreater(a['score'], 0)

    def test_sample_size_penalty(self):
        self.assertGreater(self.score([2.,-1.]*100,[2.,-1.]*100), self.score([2.,-1.]*5,[2.,-1.]*5))

    def test_clustering_penalty(self):
        stable = [2.,-1.]*100
        clustered = [2.]*100+[-1.]*100
        self.assertGreater(self.score(stable,stable), self.score(clustered,clustered))

    def test_outlier_and_cost_penalty(self):
        stable = [2.,-1.]*100
        lucky = [-1.]*199+[299.]
        self.assertGreater(self.score(stable,stable), self.score(lucky,lucky))
        self.assertGreater(self.score(stable,stable), self.score(stable,stable,.2))

    def test_missing_invalid_negative_zero_variance(self):
        self.assertEqual(self.score([], [1.]*100), 0)
        self.assertEqual(self.score([1.]*100, [float('nan')]*100), 0)
        self.assertEqual(self.score([1.]*100, [-1.]*100), 0)
        self.assertEqual(self.score([0.]*100, [0.]*100), 0)
        self.assertTrue(0 < self.score([1.]*100, [1.]*100) < 100)


class MultiModeTests(unittest.TestCase):
    def test_legacy_deduplication_and_invalid_settings(self):
        self.assertEqual(bridge.selected_analysis_modes({'analysis_mode':'ev_patterns'}), ['ev_patterns'])
        self.assertEqual(bridge.selected_analysis_modes({'analysis_modes':['ev_patterns','trend_following','ev_patterns']}), ['ev_patterns','trend_following'])
        for value in ([], 'ev_patterns', ['typo']):
            with self.assertRaises(ValueError):
                bridge.selected_analysis_modes({'analysis_modes': value})

    def test_timeframe_routing(self):
        modes = ['ev_patterns','trend_reversal','mtf_reversal','trend_following']
        self.assertEqual(bridge.modes_for_timeframe(modes,'M15',['H4']), ['mtf_reversal'])
        self.assertEqual(bridge.modes_for_timeframe(modes,'H1',['H4']), ['trend_reversal'])
        self.assertEqual(bridge.modes_for_timeframe(modes,'H4',['H4']), ['ev_patterns','trend_following'])

    def test_explicit_modes_override_legacy_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'settings.json'
            path.write_text(json.dumps({'analysis_mode':'time_windows', 'analysis_modes':['trend_following']}))
            settings = bridge.read_settings(path)
        self.assertEqual(settings['analysis_mode'], 'trend_following')
        row = dict(analysis_mode='trend_following',in_obs=1,ev_in_usd=-5)
        self.assertEqual(bridge.filter_display_rows([row],settings), [row])

    def test_local_truncation_uses_final_score(self):
        settings = bridge.read_settings(Path('tests/fixtures/smoke_settings.json'))
        settings.update(min_display_trades_each_sample=0, require_nonnegative_ev=False, row_limit=10000)
        with patch.object(bridge, 'SUPPRESS_PROGRESS', True):
            all_rows, _ = bridge.analyze_local_symbol('EURUSD','fixture','H1',fixture(),settings)
            limited, _ = bridge.analyze_local_symbol('EURUSD','fixture','H1',fixture(),dict(settings,row_limit=1))
        self.assertGreater(len(all_rows), 1)
        self.assertEqual(limited[0]['pattern_key'], max(all_rows,key=bridge.result_rank_key)['pattern_key'])
        self.assertEqual(limited[0]['score'], max(r['score'] for r in all_rows))
        self.assertTrue(limited[0]['_curve_points'])

    def test_mixed_display_gates(self):
        rows = [dict(analysis_mode=m,in_obs=1,validation_obs=1,ev_in_usd=-1,ev_validation_usd=-1)
                for m in ('time_windows','trend_following')]
        result = bridge.filter_display_rows(rows, {'analysis_modes':['time_windows','trend_following']})
        self.assertEqual(result, rows[1:])

    def test_worker_uses_payload_mode(self):
        with patch.object(bridge, 'analysis_function_for') as route:
            route.return_value.return_value = ([], 'ok')
            bridge.analyze_worker(('EURUSD','mt5','H1',[],{'analysis_mode':'pattern_search'},'trend_following'))
            self.assertEqual(route.return_value.call_args.args[4]['analysis_mode'], 'trend_following')

    def test_end_to_end_multiple_modes_one_load_per_timeframe(self):
        bars = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = json.loads(Path('tests/fixtures/smoke_settings.json').read_text())
            settings.update(symbols=['EURUSD','GBPUSD'], analysis_modes=['ev_patterns','trend_following','trend_reversal','mtf_reversal'], row_limit=200, max_workers=2)
            (root/'settings.json').write_text(json.dumps(settings))
            with patch.object(bridge,'fetch_mt5_bars',return_value=({'EURUSD':bars,'GBPUSD':bars},[])) as fetch, patch.object(bridge,'log'), patch.object(bridge,'progress'):
                status = bridge.run_analysis(root/'settings.json',root/'results.csv',root/'summary.txt')
            self.assertEqual(status, 0)
            self.assertEqual([c.args[1] for c in fetch.call_args_list], ['H1','M15'])
            with (root/'results.csv').open(encoding='utf-8-sig') as f:
                rows = list(csv.DictReader(f,delimiter=';'))
            self.assertTrue({'ev_patterns','trend_following'}.issubset({r['analysis_mode'] for r in rows}))
            self.assertTrue(all(r['score_version']==research_score.VERSION for r in rows))
            scores = [float(r['score']) for r in rows]
            self.assertEqual(scores, sorted(scores,reverse=True))
            self.assertTrue(all(Path(r['curve_file']).exists() for r in rows))


if __name__ == '__main__':
    unittest.main()
