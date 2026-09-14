import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bridge import saved_runs, mt5_time_pattern_bridge as engine


class SavedRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        self.folder = self.data/'history'/'2026-09-12_test'
        self.folder.mkdir(parents=True)
        self.settings = {'symbols':['EURUSD'], 'analysis_modes':['trend_following'], 'timeframes':['H1']}
        (self.folder/'settings.json').write_text(json.dumps(self.settings))

    def meta(self):
        return json.loads((self.folder/'manifest.json').read_text())

    def test_analysis_snapshot_and_existing_output_preserved(self):
        old = self.data/'latest_results.csv'
        old.write_text('previous result')
        def analyze(settings, results, summary):
            self.assertEqual(json.loads(settings.read_text())['cache_data_dir'], str(self.data.resolve()))
            engine.write_results(results, [{'symbol':'EURUSD','score':15}])
            summary.write_text('summary <script>unsafe</script>')
            print('saved output')
            return 0
        with patch.object(engine,'run_analysis',side_effect=analyze):
            self.assertEqual(saved_runs.run_saved(engine,'analysis',self.folder,self.data),0)
        self.assertEqual(self.meta()['status'],'complete')
        self.assertEqual(self.meta()['rows'],1)
        self.assertEqual(old.read_text(),'previous result')
        self.assertIn('saved output',(self.folder/'run.log').read_text(encoding='utf-8'))
        report=(self.folder/'report.html').read_text(encoding='utf-8')
        self.assertIn('&lt;script&gt;',report)
        self.assertNotIn('<script>',report)
        with self.assertRaises(FileExistsError):
            saved_runs.run_saved(engine,'analysis',self.folder,self.data)

    def test_error_is_saved_and_not_reported_as_success(self):
        with patch.object(engine,'run_analysis',side_effect=RuntimeError('test failure')):
            self.assertEqual(saved_runs.run_saved(engine,'analysis',self.folder,self.data),1)
        self.assertEqual(self.meta()['status'],'failed')
        self.assertIn('test failure',(self.folder/'run.log').read_text(encoding='utf-8'))
        self.assertTrue((self.folder/'report.html').is_file())

    def test_empty_run_is_distinct_from_failure(self):
        with patch.object(engine,'run_analysis',return_value=2):
            self.assertEqual(saved_runs.run_saved(engine,'analysis',self.folder,self.data),2)
        self.assertEqual(self.meta()['status'],'empty')

    def test_backtest_owns_its_basket_and_curves(self):
        curve=self.data/'curve.csv'; curve.write_text('original curve')
        candidate={'symbol':'EURUSD','curve_file':str(curve),'backtest_status':'before'}
        engine.write_basket(self.folder/'basket_input.json',[candidate])
        original=(self.folder/'basket_input.json').read_bytes()
        def backtest(settings,basket,output):
            candidates=engine.read_basket(basket)
            self.assertEqual(Path(candidates[0]['curve_file']).parent,self.folder/'curves')
            candidates[0]['backtest_status']='valid'
            engine.write_basket(basket,candidates)
            output.write_text('symbol;test_ev_usd\nEURUSD;42\n')
            engine.write_portfolio_backtest(output,[],engine.read_settings(settings))
            return 0
        with patch.object(engine,'backtest_basket',side_effect=backtest):
            self.assertEqual(saved_runs.run_saved(engine,'backtest',self.folder,self.data),0)
        self.assertEqual((self.folder/'basket_input.json').read_bytes(),original)
        curve.write_text('changed later')
        rows=saved_runs.read_csv(self.folder/'results.csv')
        self.assertEqual(rows[0]['backtest_status'],'valid')
        self.assertEqual(Path(rows[0]['curve_file']).read_text(),'original curve')
        self.assertIn('42',(self.folder/'report.html').read_text(encoding='utf-8'))
        self.assertIn('starting_equity_usd',(self.folder/'report.html').read_text(encoding='utf-8'))

    def test_legacy_import_once_and_curves_remain_readable(self):
        curve=self.data/'legacy_curve.csv';curve.write_text('legacy curve')
        engine.write_results(self.data/'latest_results.csv',[{'symbol':'EURUSD','curve_file':str(curve)}])
        (self.data/'latest_settings.json').write_text(json.dumps(self.settings))
        saved_runs.import_legacy(engine,self.data)
        marker=self.data/'history'/'legacy_imported.txt'
        imported=self.data/'history'/marker.read_text()
        rows=saved_runs.read_csv(imported/'results.csv')
        curve.write_text('overwritten')
        self.assertEqual(Path(rows[0]['curve_file']).read_text(),'legacy curve')
        count=len(list((self.data/'history').iterdir()))
        saved_runs.import_legacy(engine,self.data)
        self.assertEqual(len(list((self.data/'history').iterdir())),count)

    def test_missing_curve_is_not_left_as_a_stale_link(self):
        candidates=[{'curve_file':str(self.data/'missing.csv')}]
        saved_runs.snapshot_curves(candidates,self.folder)
        self.assertEqual(candidates[0]['curve_file'],'')

    def test_long_pattern_labels_do_not_create_long_curve_filenames(self):
        rows=[{'symbol':'EURUSD','timeframe':'H1','window':'длинное название '*100,'_curve_points':[]}]
        engine.write_curve_files(self.folder/'results.csv',rows)
        path=Path(rows[0]['curve_file'])
        self.assertLess(len(path.name),50)
        self.assertTrue(path.is_file())

    def test_legacy_backtest_import_without_research_or_guessed_candidates(self):
        (self.data/'basket_backtest.csv').write_text('symbol;test_ev_usd\nEURUSD;123\n')
        saved_runs.import_legacy(engine,self.data)
        marker=self.data/'history'/'legacy_backtest_imported.txt'
        folder=self.data/'history'/marker.read_text()
        self.assertEqual(json.loads((folder/'manifest.json').read_text())['kind'],'backtest')
        self.assertIn('123',(folder/'report.html').read_text(encoding='utf-8'))
        self.assertFalse((folder/'basket.json').exists())
        self.assertFalse((folder/'results.csv').exists())
        count=len(list((self.data/'history').iterdir()))
        saved_runs.import_legacy(engine,self.data)
        self.assertEqual(len(list((self.data/'history').iterdir())),count)

    def test_real_analysis_pipeline_saves_rows_and_curves_in_run(self):
        import math
        bars=[]
        for i in range(700):
            o=100+math.sin(i*.4)*2+i*.01
            c=100+math.sin((i+1)*.4)*2+(i+1)*.01
            bars.append(dict(time=1704067200000+i*3600000,open=o,close=c,high=max(o,c)+.2,low=min(o,c)-.2))
        settings=dict(self.settings, max_workers=1, local_horizon_min_bars=1, local_horizon_max_bars=1)
        (self.folder/'settings.json').write_text(json.dumps(settings))
        with patch.object(engine,'fetch_mt5_bars',return_value=({'EURUSD':bars},[])), patch.object(engine,'log'), patch.object(engine,'progress'):
            result=saved_runs.run_saved(engine,'analysis',self.folder,self.data)
        self.assertEqual(result,0)
        rows=saved_runs.read_csv(self.folder/'results.csv')
        self.assertGreater(len(rows),0)
        for row in rows:
            self.assertEqual(Path(row['curve_file']).parent,self.folder/'curves')
            self.assertTrue(Path(row['curve_file']).is_file())


if __name__=='__main__':
    unittest.main()
