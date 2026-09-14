import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bridge import mtf_reversal_patterns as p, flag_patterns as common, mt5_time_pattern_bridge as bridge
from research import mtf_reversal_engine as e, mtf_reversal_study as s


def fixture(n=3600):
    rng=np.random.default_rng(90912)
    delta=.018*np.sin(np.arange(n)/95)+.014*np.sin(np.arange(n)/16)+rng.normal(0,.012,n)
    c=100+np.cumsum(delta);o=np.r_[100.,c[:-1]]
    return [{'time':s.timestamp('2025-08-25')+i*p.M15,'open':float(o[i]),'high':float(max(o[i],c[i])+.009),
             'low':float(min(o[i],c[i])-.009),'close':float(c[i]),'volume':100.} for i in range(n)]


class MultiTimeframeTests(unittest.TestCase):
    def test_complete_aggregation_only(self):
        bars=fixture(19); self.assertEqual(len(p.aggregate(bars,60)),4);self.assertEqual(len(p.aggregate(bars,240)),1)
        h=p.aggregate(bars,60)[0];self.assertEqual(h['open'],bars[0]['open']);self.assertEqual(h['close'],bars[3]['close'])
        missing=bars[:2]+bars[3:];self.assertEqual(len(p.aggregate(missing,60)),3)
        self.assertEqual(len(p.aggregate(missing,240)),0)

    def test_all_architecture_prefix_causality(self):
        bars=fixture(); events=p.detect(bars,15);self.assertTrue(events)
        for n in (255,1000,1779,2800):
            self.assertEqual(p.detect(bars[:n],15),[ev for ev in events if ev['signal_index']<n])

    def test_higher_close_time_and_shared_stop(self):
        data=p.prepare(fixture());events=p.events(data)
        self.assertTrue(any(x['context_close_raw'] is not None for x in events))
        for ev in events:
            self.assertGreaterEqual(ev['entry_raw'],ev['ready_raw'])
            if ev['context_close_raw'] is not None:self.assertLessEqual(ev['context_close_raw'],ev['entry_raw'])
        h1={x['setup_raw']:x['risk_atr'] for x in events if x['architecture']=='H1'}
        for ev in events:
            if ev['architecture']=='H1_to_M15' and ev['setup_raw'] in h1:self.assertEqual(ev['risk_atr'],h1[ev['setup_raw']])

    def test_mirror_symmetry(self):
        bars=fixture(2200);mir=[{**b,'open':200-b['open'],'close':200-b['close'],'high':200-b['low'],'low':200-b['high']} for b in bars]
        a=[(x['family'],x['entry_raw'],-x['prediction']) for x in p.detect(bars,15)]
        b=[(x['family'],x['entry_raw'],x['prediction']) for x in p.detect(mir,15)]
        self.assertEqual(a,b)

    def test_forming_higher_bar_is_unavailable(self):
        a=p.prepare(fixture(128))[240];start=int(a['time'][2])
        self.assertEqual(p.last_closed(a,240,start+3*p.HOUR),1)
        self.assertEqual(p.last_closed(a,240,start+4*p.HOUR),2)
        self.assertIsNone(p.last_closed(a,240,int(a['time'][-1])+10*p.HOUR))

    def test_lower_confirmation_waits_for_h1_close(self):
        data=p.prepare(fixture());evs=[x for x in p.events(data) if x['architecture']=='H1_to_M15' and x['mode']!='fade']
        self.assertTrue(evs)
        self.assertTrue(all(x['entry_raw']>=x['ready_raw']+p.M15 for x in evs))

    def test_native_route_and_unsupported_input(self):
        self.assertIs(bridge.analysis_function_for('mtf_reversal'),bridge.analyze_mtf_reversal_symbol)
        settings=bridge.read_settings(Path('tests/fixtures/smoke_settings.json'))
        self.assertEqual(bridge.analyze_mtf_reversal_symbol('EURUSD','fixture','H1',fixture(20),settings)[0],[])
        with patch.object(bridge,'SUPPRESS_PROGRESS',True):
            rows,_=bridge.analyze_mtf_reversal_symbol('EURUSD','fixture','M15',fixture(),settings)
        self.assertTrue(rows);self.assertTrue(all(r['analysis_mode']=='mtf_reversal' and not bridge.candidate_is_autotrade_eligible(r) for r in rows))

    def test_ev_rank_ignores_test_and_winrate(self):
        r={'analysis_mode':'mtf_reversal','in_obs':100,'validation_obs':30,'ev_in_usd':1,'ev_validation_usd':2,'validation_rate':20}
        self.assertEqual(bridge.result_rank_key(r),bridge.result_rank_key({**r,'validation_rate':90,'ev_oos_usd':1e9}))

    def test_execution_next_m15_and_frozen_risk(self):
        a=common.arrays_from_bars(fixture());sig={'signal_index':173,'prediction':1,'risk_atr':.05}
        t,status=e.execute(a,sig,'EURUSD',{'contract_size':100000},0,s.END+400*p.HOUR)
        self.assertEqual(status,'filled');self.assertEqual(t['entry_raw'],a['time'][173]+p.M15)
        self.assertAlmostEqual(t['distance'],.1)
        a['atr'][173]=999
        same,_=e.execute(a,sig,'EURUSD',{'contract_size':100000},0,s.END+400*p.HOUR)
        self.assertEqual(t,same)

    def test_m15_mark_and_same_bar_ambiguity(self):
        a=common.arrays_from_bars(fixture());i=174;before=a['open'][i];a['close'][i]=10000
        self.assertEqual(e.mark_bid({'a':a},int(a['time'][i])+1),before)
        a['high'][i]=10000;a['low'][i]=1
        t,_=e.execute(a,{'signal_index':173,'prediction':1,'risk_atr':.05},'EURUSD',{'contract_size':100000},0,s.END+400*p.HOUR)
        self.assertEqual(t['reason'],'SL');self.assertTrue(t['ambiguous']);self.assertEqual(t['exit_raw'],a['time'][i]+p.M15)

    def test_empty_and_small_inputs(self):
        self.assertEqual(p.detect([],15),[]);self.assertEqual(p.detect(fixture(4),15),[])
        self.assertEqual(p.detect(fixture(),60),[])


if __name__=='__main__':unittest.main()
