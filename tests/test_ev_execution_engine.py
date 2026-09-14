import unittest
from dataclasses import replace
import numpy as np
from research import ev_execution_engine as e


COST={'spread_bps':.6,'slippage_bps':.2}


def fixture(n=100):
    start=1451865600000 # 2016-01-04 UTC
    bars=[{'time':start+i*e.HOUR,'open':1.,'high':1.002,'low':.998,'close':1.,'volume':100.} for i in range(n)]
    return e.arrays(bars)


def event(a):
    return {'family':'impulse','start_index':0,'atr':.01,'side':1,'signal_ms':int(a['time'][0])-e.DAY,
            'available_ms':int(a['time'][0]),'atr_ratio':1.,'volume_ratio':1.,'trend_aligned':True,'body_atr':1.5,'weekday':0}


class ExecutionTests(unittest.TestCase):
    def run_path(self,a,config):
        bad=np.r_[0,np.cumsum(~e.valid_h1_steps(a['time']))]
        return e.simulate_path(a,event(a),config,'EURUSD',COST,bad)

    def test_stop_wins_ambiguous_hour(self):
        a=fixture();a['high'][0]=1.03;a['low'][0]=.98
        t,status=self.run_path(a,e.Config(entry='open00',target=2.))
        self.assertEqual(status,'filled');self.assertEqual(t['reason'],'SL');self.assertTrue(t['ambiguous'])
        self.assertAlmostEqual(t['exit_price'],.99)

    def test_gap_stop_executes_at_worse_open(self):
        a=fixture();a['open'][1]=.97;a['high'][1]=.98;a['low'][1]=.96;a['close'][1]=.975
        t,_=self.run_path(a,e.Config(entry='open00'))
        self.assertEqual(t['reason'],'GAP_SL');self.assertEqual(t['exit_price'],.97)
        self.assertLess(t['net_r'],-2.)

    def test_trailing_uses_closed_bar_and_next_bar(self):
        a=fixture();a['high'][0]=1.02;a['low'][0]=.999;a['close'][0]=1.015
        a['open'][1]=1.012;a['high'][1]=1.014;a['low'][1]=1.004;a['close'][1]=1.006
        t,_=self.run_path(a,e.Config(entry='open00',trail=1.))
        self.assertEqual(t['exit_index'],1);self.assertAlmostEqual(t['exit_price'],1.005)
        self.assertAlmostEqual(t['_schedule'][0]['stop'],.99)

    def test_confirmation_enters_next_open(self):
        a=fixture();a['close'][0]=1.001;a['open'][1]=1.0012
        j,price,_=e.choose_entry(a,event(a),e.Config(entry='confirm6'))
        self.assertEqual(j,1);self.assertEqual(price,1.0012)

    def test_limit_unfilled_is_not_a_trade(self):
        a=fixture();a['low'][:6]=.999
        t,status=self.run_path(a,e.Config(entry='limit25'))
        self.assertIsNone(t);self.assertEqual(status,'not_filled')

    def test_limit_same_bar_target_gets_no_credit(self):
        a=fixture();a['low'][0]=.997;a['high'][0]=1.04
        t,_=self.run_path(a,e.Config(entry='limit25',target=2.))
        self.assertNotEqual(t['reason'],'TP');self.assertGreater(t['exit_index'],0)

    def test_purge_planned_split_boundary_even_with_early_stop(self):
        a=fixture();a['time']+=e.BOUNDS[3]-int(a['time'][10]);a['low'][0]=.98
        t,status=self.run_path(a,e.Config(entry='open00'))
        self.assertIsNone(t);self.assertEqual(status,'split_crossing')

    def test_dollar_conversion(self):
        t={'symbol':'USDJPY','side':1,'entry_price':100.,'entry_ms':0}
        zero={'spread_bps':0.,'slippage_bps':0.}
        self.assertAlmostEqual(e.net_per_unit(t,110.,e.HOUR,zero,financing=0.),10/110-7/100000)
        self.assertEqual(e.notional_per_unit('USDJPY',100.),1.)
        self.assertEqual(e.notional_per_unit('EURUSD',1.2),1.2)

    def test_financing_is_explicit_elapsed_calendar_time(self):
        t={'symbol':'EURUSD','side':1,'entry_price':1.2,'entry_ms':0}
        zero={'spread_bps':0.,'slippage_bps':0.}
        diff=e.net_per_unit(t,1.2,3*e.DAY,zero,financing=0)-e.net_per_unit(t,1.2,3*e.DAY,zero,financing=.1)
        self.assertAlmostEqual(diff,1.2*.1*3/365)

    def test_development_score_ignores_test(self):
        base=[{'split':s,'symbol':symbol,'net_r':.2,'stress_r':.1} for s in range(3) for symbol in e.SYMBOLS for _ in range(12)]
        a=e.development_row(e.Config(),base,1)
        b=e.development_row(e.Config(),base+[{'split':3,'symbol':'EURUSD','net_r':-10000,'stress_r':-10000}],1)
        self.assertEqual(a,b);self.assertTrue(a['economic_gate'])

    def test_marked_equity_and_lot_rounding(self):
        a=fixture();a['open'][1]=.995;a['close'][1]=.995;a['low'][1]=.994
        a['open'][2]=1.005;a['close'][2]=1.005;a['high'][2]=1.006
        t,_=self.run_path(a,e.Config(entry='open00',hold=3))
        data={'EURUSD':{'h1':a,'cost':COST}}
        summary,trades,curve=e.portfolio([t],data,start=int(a['time'][0]),end=int(a['time'][4]))
        self.assertEqual(len(trades),1);self.assertEqual(trades[0]['units']%1000,0)
        self.assertLess(min(c['equity_usd'] for c in curve),10000)
        self.assertGreater(summary['max_marked_dd_usd'],0)
        self.assertAlmostEqual(summary['net_profit'],sum(t['pnl_usd'] for t in trades))
        self.assertLessEqual(trades[0]['risk_usd'],50.)


if __name__=='__main__':unittest.main()
