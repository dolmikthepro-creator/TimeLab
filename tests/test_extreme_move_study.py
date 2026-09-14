import unittest
import numpy as np
from bridge import extreme_move_patterns as p
from research import extreme_move_study as e
from research import extreme_move_tick_check as tick


def fixture():
    n=25;start=e.timestamp('2025-08-22T06:00:00')
    a={'time':np.arange(n)*p.HOUR+start,'open':np.full(n,110.),'high':np.full(n,110.2),
       'low':np.full(n,109.8),'close':np.full(n,110.),'atr':np.ones(n)}
    a['open'][1]=100;a['high'][1]=111;a['low'][1]=100
    event={'shock_index':1,'shock_raw':int(a['time'][1]),'shock_side':1,'horizon':1,'atr_before_shock':1.,'amplitude':10.,'extreme':111.}
    return a,event


class ExtremeMoveTests(unittest.TestCase):
    def test_quantile_excludes_current_observation(self):
        a=p.prior_quantile(np.array([1.,2.,3.,1000.,4.]),window=3,q=1.)
        self.assertEqual(a[3],3.)
        self.assertEqual(a[4],1000.)

    def test_quantile_prefix_invariance(self):
        values=np.random.default_rng(11).normal(size=100)
        np.testing.assert_allclose(p.prior_quantile(values,20)[:70],p.prior_quantile(values[:70],20),equal_nan=True)

    def test_first_confirmation_then_next_open(self):
        a,ev=fixture();a['close'][2]=104
        self.assertEqual(p.entry(a,ev,'fade_reclaim'),(3,-1,2))
        a['close'][4:]=1000
        self.assertEqual(p.entry(a,ev,'fade_reclaim'),(3,-1,2))

    def test_failed_retest_requires_prior_pullback(self):
        a,ev=fixture();a['open'][2]=110;a['high'][2]=110.9;a['close'][2]=109
        self.assertIsNone(p.entry(a,ev,'fade_failed_retest'))
        a['close'][2]=107;a['open'][3]=108;a['high'][3]=110.9;a['low'][3]=106;a['close'][3]=106.5
        self.assertEqual(p.entry(a,ev,'fade_failed_retest'),(4,-1,3))

    def test_price_reflection_gives_symmetric_entry(self):
        a,ev=fixture();a['close'][2]=104
        reflected={**a,'open':200-a['open'],'close':200-a['close'],'high':200-a['low'],'low':200-a['high']}
        down={**ev,'shock_side':-1,'extreme':200-ev['extreme']}
        self.assertEqual(p.entry(reflected,down,'fade_reclaim'),(3,1,2))

    def test_gap_in_confirmation_rejected(self):
        a,ev=fixture();a['time'][2:]+=p.HOUR;a['close'][2]=104
        self.assertIsNone(p.entry(a,ev,'fade_reclaim'))

    def test_adverse_stop_wins_ambiguous_bar(self):
        a,ev=fixture();a['high'][2]=115;a['low'][2]=105
        t,status=e.execute(a,ev,e.Config(1,'continue_now',0),'EURUSD',100000)
        self.assertEqual(status,'filled');self.assertEqual(t['reason'],'SL');self.assertTrue(t['ambiguous']);self.assertLess(t['net_r'],0)

    def test_gap_stop_uses_worse_open(self):
        a,ev=fixture();a['open'][3]=100;a['high'][3]=100.2;a['low'][3]=99.8;a['close'][3]=100
        t,_=e.execute(a,ev,e.Config(1,'continue_now',0),'EURUSD',100000)
        self.assertEqual(t['reason'],'GAP_SL');self.assertEqual(t['exit_bid'],100);self.assertLess(t['net_r'],-1)

    def test_short_ask_can_stop_before_bid(self):
        a,ev=fixture();a['high'][2]=111.495;a['low'][2]=109.9
        t,_=e.execute(a,ev,e.Config(1,'fade_now',0),'EURUSD',100000)
        self.assertEqual(t['reason'],'SL')

    def test_flat_by_broker22(self):
        a,ev=fixture()
        t,_=e.execute(a,ev,e.Config(1,'continue_now',1),'EURUSD',100000)
        self.assertEqual(t['planned_raw']//p.HOUR%24,22)
        self.assertLessEqual(t['exit_raw'],t['planned_raw'])

    def test_mark_never_uses_unfinished_hour_close(self):
        a,_=fixture();a['close'][2]=900
        self.assertEqual(e.mark_bid({'a':a},int(a['time'][2])+1),a['open'][2])

    def test_stress_is_separate_cost_path(self):
        a,ev=fixture();c=e.Config(1,'continue_now',0)
        base,_=e.execute(a,ev,c,'EURUSD',100000)
        stress,_=e.execute(a,ev,c,'EURUSD',100000,True)
        self.assertLess(stress['pnl_per_lot'],base['pnl_per_lot'])
        self.assertGreater(stress['entry_fill'],base['entry_fill'])

    def test_tick_path_hits_target_before_later_stop(self):
        a,ev=fixture();c=e.Config(1,'continue_now',1)
        base,_=e.execute(a,ev,c,'EURUSD',100000)
        row={'config':c.key,'symbol':'EURUSD','base':base,'stress':base}
        t=np.array([base['entry_raw']+1000,base['entry_raw']+2000,base['entry_raw']+3000,base['planned_raw']+1000])
        bid=np.array([110.,117.,100.,110.]);ask=bid+.01
        r=tick.replay(t,bid,ask,row,100000)
        self.assertEqual(r['reason'],'TP');self.assertGreater(r['net_r'],2.8)

    def test_tick_stop_gap_fills_at_first_worse_quote(self):
        a,ev=fixture();c=e.Config(1,'continue_now',1)
        base,_=e.execute(a,ev,c,'EURUSD',100000)
        row={'config':c.key,'symbol':'EURUSD','base':base,'stress':base}
        t=np.array([base['entry_raw']+1000,base['entry_raw']+2000,base['planned_raw']+1000])
        bid=np.array([110.,100.,110.]);ask=bid+.01
        r=tick.replay(t,bid,ask,row,100000)
        self.assertEqual(r['reason'],'SL');self.assertLess(r['net_r'],-4)


if __name__=='__main__':unittest.main()
