import unittest
from dataclasses import replace
import numpy as np
from research import ev_reliability_engine as e


FX_COST={'spread_bps':0.,'slippage_bps':.2,'contract_size':100000.,'minimum_volume_lots':.01,'volume_step_lots':.01}
GOLD_COST={**FX_COST,'contract_size':100.}


def fixture(n=500):
    start=int(np.datetime64('2019-01-01','ms').astype(np.int64))
    bars=[{'time':start+i*e.HOUR,'open':1.,'high':1.002,'low':.998,'close':1.,'volume':100.} for i in range(n)]
    a=e.common.arrays_from_bars(bars)
    d={'h1':a,'cost':FX_COST,'bad':np.r_[0,np.cumsum(~e.old.valid_h1_steps(a['time']))]}
    j=min(350,n-1);event={'signal_ms':int(a['time'][j])-e.HOUR,'available_ms':int(a['time'][j]),'side':1,'atr':.01,'atr_ratio':1.,'trend_aligned':True}
    return bars,d,event


class ReliabilityEngineTests(unittest.TestCase):
    def test_h4_momentum_clock_has_liquid_hours_events(self):
        bars,_,_=fixture(1000)
        for i,b in enumerate(bars):
            x=1.+.001*i;b.update(open=x,close=x+.0008,high=x+.001,low=x-.0002)
        events=e.feature_events(bars,4,'EURUSD')['momentum']
        self.assertGreater(len(events),0)
        self.assertTrue(all(x['available_ms']//e.HOUR%24==12 for x in events))

    def test_h4_rejects_incomplete_group(self):
        bars,_,_=fixture(8);del bars[2]
        grouped=e.aggregate(bars,4)
        self.assertEqual(len(grouped),1);self.assertEqual(grouped[0]['time'],bars[3]['time'])

    def test_h4_uses_four_completed_hours(self):
        bars,_,_=fixture(8);bars[3]['close']=1.02
        grouped=e.aggregate(bars,4)
        self.assertEqual(grouped[0]['close'],1.02)
        self.assertEqual(grouped[0]['volume'],400.)

    def test_future_changes_do_not_change_prior_signals(self):
        bars,_,_=fixture(500)
        for i,b in enumerate(bars):
            x=1.+.0004*i+.004*np.sin(i/5)
            b.update(open=x,close=x+.002,high=x+.003,low=x-.002)
        before=e.feature_events(bars[:350],1,'EURUSD')
        after=e.feature_events(bars,1,'EURUSD')
        boundary=bars[350]['time']
        for family in before:self.assertEqual(before[family],[x for x in after[family] if x['available_ms']<=boundary])

    def test_entry_gap_does_not_fill_later(self):
        _,d,event=fixture();event['available_ms']+=1
        t,reason=e.execute(d,event,e.Config('breakout20'),'EURUSD')
        self.assertIsNone(t);self.assertEqual(reason,'entry_gap')

    def test_gap_stop_uses_worse_open(self):
        _,d,event=fixture();d['h1']['open'][351]=.97
        t,_=e.execute(d,event,e.Config('breakout20'),'EURUSD')
        self.assertEqual(t['reason'],'GAP_SL');self.assertAlmostEqual(t['exit_price'],.97)

    def test_stop_wins_same_hour_target_ambiguity(self):
        _,d,event=fixture();d['h1']['low'][350]=.98;d['h1']['high'][350]=1.04
        t,_=e.execute(d,event,e.Config('breakout20'),'EURUSD')
        self.assertEqual(t['reason'],'SL');self.assertTrue(t['ambiguous'])

    def test_trailing_applies_only_after_closed_bar(self):
        _,d,event=fixture();a=d['h1'];a['close'][350]=1.03;a['high'][350]=1.04;a['low'][350]=.99
        a['open'][351]=1.02;a['high'][351]=1.025;a['low'][351]=1.005
        t,_=e.execute(d,event,e.Config('breakout20',exit_style=2),'EURUSD')
        self.assertEqual(t['exit_index'],351);self.assertAlmostEqual(t['exit_price'],1.01)

    def test_spread_floor_and_rollover_cost(self):
        day=int(np.datetime64('2019-01-02','ms').astype(np.int64))
        liquid=e.friction_per_unit('EURUSD',1.,day+8*e.HOUR,day+12*e.HOUR,FX_COST)
        roll=e.friction_per_unit('EURUSD',1.,day+8*e.HOUR,day+23*e.HOUR,FX_COST)
        self.assertAlmostEqual(liquid,.00022)
        self.assertAlmostEqual(roll-liquid,.0009)

    def test_gold_min_lot_not_rounded_up_on_small_account(self):
        _,d,event=fixture();a=d['h1'];j=350
        for name in ('open','high','low','close'):a[name]*=2000.
        event['atr']=10.;d['cost']=GOLD_COST
        t,_=e.execute(d,event,e.Config('breakout20'),'XAUUSD')
        s,accepted,_=e.portfolio([t],{'XAUUSD':d},t['entry_ms'],t['exit_ms']+e.HOUR,capital=1000.,risk_pct=.005)
        self.assertEqual(accepted,[]);self.assertEqual(s['skipped']['below_min_lot'],1)

    def test_marked_equity_and_trade_cash_reconcile(self):
        _,d,event=fixture();d['h1']['open'][351]=.97
        t,_=e.execute(d,event,e.Config('breakout20'),'EURUSD')
        s,trades,curve=e.portfolio([t],{'EURUSD':d},t['entry_ms'],t['exit_ms']+e.HOUR,capital=1000.,risk_pct=.02)
        self.assertEqual(len(trades),1)
        self.assertAlmostEqual(sum(x['pnl_usd'] for x in trades),s['profit_usd'])
        self.assertLess(curve[0]['equity_usd'],curve[0]['balance_usd'])
        self.assertAlmostEqual(trades[0]['lots']*100000,trades[0]['units'])


if __name__=='__main__':unittest.main()
