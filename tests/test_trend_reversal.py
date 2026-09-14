import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bridge import trend_reversal_patterns as p, flag_patterns as common, mt5_time_pattern_bridge as bridge
from research import trend_reversal_engine as e, trend_reversal_study as study


def fixture(n=1200):
    rng=np.random.default_rng(919)
    steps=.16*np.sin(np.arange(n)/22)+rng.normal(0,.045,n)
    c=100+np.cumsum(steps); o=np.r_[100.,c[:-1]]
    return [{'time':study.timestamp('2025-08-25')+i*e.HOUR,'open':float(o[i]),'close':float(c[i]),
             'high':float(max(o[i],c[i])+.06),'low':float(min(o[i],c[i])-.06),'volume':100.} for i in range(n)]


class ReversalTests(unittest.TestCase):
    def test_prefix_causality_of_whole_sequences(self):
        bars=fixture(); all_events=p.detect(bars,60)
        self.assertTrue(all_events)
        for end in (160,250,500,899):
            self.assertEqual(p.detect(bars[:end],60),[x for x in all_events if x['signal_index']<end])

    def test_mirror_and_both_sides(self):
        bars=fixture(); mir=[{**b,'open':200-b['open'],'close':200-b['close'],'high':200-b['low'],'low':200-b['high']} for b in bars]
        left=[(x['signal_index'],x['family'],-x['prediction']) for x in p.detect(bars,60)]
        right=[(x['signal_index'],x['family'],x['prediction']) for x in p.detect(mir,60)]
        self.assertEqual(left,right); self.assertEqual({x[2] for x in left},{-1,1})

    def test_gap_and_unsupported_timeframe(self):
        bars=fixture(); a=common.arrays_from_bars(bars); event=p.episodes(a,24)[0]; i=event['trend_index']
        for b in bars[i:]: b['time']+=e.HOUR
        self.assertFalse(any(x['trend_index']==i for x in p.episodes(common.arrays_from_bars(bars),24)))
        self.assertEqual(p.detect(bars,240),[])

    def test_labels_cannot_change_signals(self):
        bars=fixture(); before=p.detect(bars,60)
        with patch.object(study,'outcome',return_value='reversal'):
            self.assertEqual(p.detect(bars,60),before)

    def test_failed_renewal_requires_three_separate_stages(self):
        bars=fixture(180); a=common.arrays_from_bars(bars); i=150
        a['close'][i:i+5]=[110,108.8,109.5,109.3,108.4]
        a['high'][i:i+5]=[110,109.8,109.7,109.6,109.4]
        a['low'][i:i+5]=[109.7,108.6,108.9,109.,108.3]
        event={'trend_index':i,'trend_side':1,'atr':1.,'extreme':110.}
        result=p.confirmations(a,event)
        self.assertEqual(result['failed_renewal'],i+4)
        a['high'][i+2]=110.2
        self.assertNotIn('failed_renewal',p.confirmations(a,event))

    def test_entry_after_signal_and_boundary_flatten(self):
        a=common.arrays_from_bars(fixture()); signal={'signal_index':173,'prediction':1}
        t,status=e.execute(a,signal,'EURUSD',{'contract_size':100000},1,study.END)
        self.assertEqual(status,'filled'); self.assertEqual(t['entry_raw'],a['time'][174])
        self.assertGreater(t['entry_raw'],t['signal_raw']); self.assertGreater(t['exit_raw'],t['entry_raw'])
        cut=study.timestamp('2025-08-26'); begin=cut-4*e.HOUR
        self.assertEqual(e.schedule(begin,1,cut),cut-2*e.HOUR)

    def test_friday_and_carry(self):
        begin=study.timestamp('2026-07-10T12:00:00')
        self.assertEqual(e.schedule(begin,1,study.END),study.timestamp('2026-07-10T22:00:00'))
        wed=study.timestamp('2026-07-08T12:00:00'); thu=study.timestamp('2026-07-09T01:00:00')
        self.assertEqual(e.carry_units(wed,thu),3)
        self.assertEqual(e.carry_units(wed,wed+e.HOUR),0)

    def test_mark_uses_open_not_unseen_close(self):
        a=common.arrays_from_bars(fixture()); a['close'][174]=1e9
        self.assertEqual(e.mark_bid({'a':a},int(a['time'][174])+1),a['open'][174])

    def test_same_bar_stop_wins(self):
        a=common.arrays_from_bars(fixture()); a['high'][174]=1000; a['low'][174]=1
        t,_=e.execute(a,{'signal_index':173,'prediction':1},'EURUSD',{'contract_size':100000},0,study.END)
        self.assertEqual(t['reason'],'SL'); self.assertTrue(t['ambiguous']); self.assertLess(t['pnl_per_lot'],0)

    def test_quote_conversion_and_stress_costs(self):
        a=common.arrays_from_bars(fixture()); sig={'signal_index':173,'prediction':-1}
        base,_=e.execute(a,sig,'USDJPY',{'contract_size':100000},0,study.END)
        stress,_=e.execute(a,sig,'USDJPY',{'contract_size':100000},0,study.END,True)
        self.assertAlmostEqual(base['notional_per_lot'],100000)
        self.assertLess(stress['entry_fill'],base['entry_fill'])
        self.assertEqual(e.spread(100,study.timestamp('2026-07-08T00:00:00')),0.1)

    def test_routing_and_autotrade_prohibition(self):
        self.assertIs(bridge.analysis_function_for('trend_reversal'),bridge.analyze_trend_reversal_symbol)
        forged={'analysis_mode':'trend_reversal','backtest_status':'valid','backtest_strength':'confirmed',
                'strategy_schema_version':bridge.STRATEGY_SCHEMA_VERSION,'backtest_signature':'abc','backtest_sl_atr':2,'backtest_tp_atr':6}
        self.assertFalse(bridge.candidate_is_autotrade_eligible(forged))
        self.assertEqual(bridge.candidate_type(forged),'trend_reversal')

    def test_app_catalog_and_ev_order(self):
        settings=bridge.read_settings(Path('tests/fixtures/smoke_settings.json'))
        with patch.object(bridge,'SUPPRESS_PROGRESS',True):
            rows,_=bridge.analyze_trend_reversal_symbol('EURUSD','fixture','H1',fixture(),settings)
        self.assertTrue(rows); self.assertTrue(all(r['analysis_mode']=='trend_reversal' and r['backtest_sl_atr']=='' for r in rows))
        self.assertTrue(any(r['direction']=='BOTH' for r in rows))
        r={'analysis_mode':'trend_reversal','in_obs':100,'validation_obs':30,'ev_in_usd':1,'ev_validation_usd':2,'validation_rate':20}
        self.assertEqual(bridge.result_rank_key(r),bridge.result_rank_key({**r,'validation_rate':90,'ev_oos_usd':1e9}))

    def test_rank_ignores_late(self):
        r={'enough':True,'floor':.1,'stress_r':.2,'n':200}
        self.assertEqual(study.rank_key(r),study.rank_key({**r,'late_ev':1e9}))


if __name__=='__main__': unittest.main()
