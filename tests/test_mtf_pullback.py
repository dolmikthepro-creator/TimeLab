import unittest
import numpy as np
from bridge import flag_patterns as common
from research import mtf_pullback_engine as e,mtf_pullback_study as r
from research import mtf_pullback_checks as tick, mtf_pullback_extension as extension


def fixture():
    start=r.s.timestamp('2025-08-25T01:45:00')
    return common.arrays_from_bars([{'time':start+i*e.STEP,'open':1.1,'high':1.10005,'low':1.09995,'close':1.1} for i in range(100)])

SPEC={'contract_size':100000,'volume_step_lots':.01,'minimum_volume_lots':.01}
def signal(a,i=0):return {'signal_index':i,'entry_raw':int(a['time'][i])+e.STEP,'prediction':1,'risk_atr':.001}
def execute(a,offset=.5,stress=False):return e.execute(a,signal(a),'EURUSD',SPEC,offset,r.s.timestamp('2025-08-27'),stress)


class PullbackTests(unittest.TestCase):
    def test_unfilled_expires_without_cost(self):
        a=fixture();t,status=execute(a)
        self.assertEqual(status,'unfilled');self.assertIsNone(t['fill_raw']);self.assertEqual(t['pnl_per_lot'],0.)
        self.assertEqual(t['exit_raw'],t['entry_raw']+e.HOUR)

    def test_limit_cannot_credit_prefill_target(self):
        a=fixture();a['low'][1]=1.0994;a['high'][1]=1.11
        t,status=execute(a)
        self.assertEqual(status,'filled');self.assertEqual(t['reason'],'TIME')
        self.assertLess(t['net_r'],1.);self.assertEqual(t['fill_raw'],a['time'][1]+e.STEP)

    def test_fillbar_stop_and_exact_limit(self):
        a=fixture();a['low'][1]=1.09;a['high'][1]=1.11
        t,_=execute(a)
        self.assertEqual(t['reason'],'SL');self.assertTrue(t['ambiguous']);self.assertAlmostEqual(t['entry_fill'],1.09961)

    def test_pending_order_has_no_unearned_mark_and_reserves_slot(self):
        a=fixture();t,_=execute(a);second={**t,'entry_raw':t['entry_raw']+e.STEP,'signal_raw':t['signal_raw']+e.STEP}
        rows=[{'config':'test','trend_raw':0,'trend_side':-1,'base':t,'stress':t},
              {'config':'test','trend_raw':1,'trend_side':-1,'base':second,'stress':second}]
        result,orders,curve=e.portfolio(rows,{'EURUSD':{'a':a,'cost':SPEC}},int(a['time'][0]),int(a['time'][-1]),.01)
        self.assertEqual(result['orders'],1);self.assertEqual(result['trades'],0)
        self.assertEqual(result['skipped']['same_symbol'],1);self.assertTrue(all(x['equity_usd']==1000 for x in curve))

    def test_stress_cannot_fill_buy_limit_when_base_does_not(self):
        a=fixture();a['low'][1]=1.0994
        base,_=execute(a);stress,_=execute(a,stress=True)
        self.assertTrue(base['filled']);self.assertFalse(stress['filled'])
        self.assertEqual(base['limit_price'],stress['limit_price'])

    def test_cost_filter_same_under_stress(self):
        a=fixture();sig={**signal(a),'risk_atr':.00001}
        for stress in (False,True):
            t,status=e.execute(a,sig,'EURUSD',SPEC,.25,r.s.timestamp('2025-08-27'),stress)
            self.assertIsNone(t);self.assertEqual(status,'cost_guard')

    def test_market_has_immediate_fill_and_intraday_exit(self):
        t,_=execute(fixture(),0)
        self.assertEqual(t['fill_raw'],t['entry_raw']);self.assertEqual(t['offset_atr'],0.)
        self.assertEqual(t['entry_raw']//e.DAY,t['exit_raw']//e.DAY)

    def test_tick_buckets_keep_boundary_and_do_not_fill_missing_quarters(self):
        times=np.array([0,100, e.STEP-1, e.STEP, 3*e.STEP+5],dtype=np.int64)
        bars=extension.bars_from_ticks(times,np.array([1.1,1.3,1.2,1.4,1.5]))
        self.assertEqual([b['time'] for b in bars],[0,e.STEP,3*e.STEP])
        self.assertEqual(bars[0],{'time':0,'open':1.1,'high':1.3,'low':1.1,'close':1.2,'volume':3})
        self.assertEqual(extension.bars_from_ticks(np.array([],dtype=np.int64),np.array([])),[])

    def test_tick_target_before_limit_fill_is_ignored(self):
        t,_=execute(fixture());start=t['order_raw'];end=t['planned_raw']
        times=np.array([start+1000,start+60000,start+120000,end,end+1000])
        bid=np.array([1.104,1.0994,1.100,1.100,1.100]);ask=bid+.00011
        row={'symbol':'EURUSD','base':t,'stress':t}
        result=tick.replay(times,bid,ask,row,100000)
        self.assertTrue(result['filled']);self.assertEqual(result['reason'],'TIME')
        self.assertEqual(result['entry_raw'],start+60000)

    def test_tick_target_after_limit_fill_is_credited(self):
        t,_=execute(fixture());start=t['order_raw'];end=t['planned_raw']
        times=np.array([start+1000,start+60000,start+120000,end,end+1000])
        bid=np.array([1.104,1.0994,1.104,1.100,1.100]);ask=bid+.00011
        result=tick.replay(times,bid,ask,{'symbol':'EURUSD','base':t,'stress':t},100000)
        self.assertEqual(result['reason'],'TP');self.assertEqual(result['exit_raw'],start+120000)
        self.assertLess(result['exit_fill'],t['limit_price']+2*t['distance'])


if __name__=='__main__':unittest.main()
