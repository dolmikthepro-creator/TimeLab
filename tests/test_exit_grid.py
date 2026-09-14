from pathlib import Path
import unittest
import numpy as np
from bridge import mt5_time_pattern_bridge as engine
from research import exit_grid
from research.compare_basket_exits import choose_train, portfolio


@unittest.skipUnless(Path('x64/Release/exit_grid.dll').exists(), 'Build the research kernel first')
class ExitGridTests(unittest.TestCase):
    def test_all_grid_pairs_match_python_with_gaps_and_ambiguous_bars(self):
        rng=np.random.default_rng(432)
        close=100+np.cumsum(rng.normal(0,1,200))
        op=np.r_[100.,close[:-1]]+rng.normal(0,2,200)
        hi=np.maximum(op,close)+rng.uniform(0,4,200)
        lo=np.minimum(op,close)-rng.uniform(0,4,200)
        bars=[dict(open=o,high=h,low=l,close=c) for o,h,l,c in zip(op,hi,lo,close)]
        entries=np.arange(1,180,3,dtype=np.int64); planned=entries+15
        signs=np.array([1,-1]*30,dtype=np.int8); atr=np.full(len(entries),1.4)
        for mode, function in [('sl_tp',engine.simulate_sl_tp_trade_outcome),('trailing',engine.simulate_atr_trailing_trade_outcome)]:
            sl,aux,pnls,exits,amb=exit_grid.simulate((op,hi,lo,close),entries,planned,signs,atr,mode)
            for g in range(len(sl)):
                for t in range(len(entries)):
                    expected=function(bars,int(entries[t]),int(planned[t]),'LONG' if signs[t]>0 else 'SHORT',sl[g],aux[g],atr[t],5000.,.85)
                    self.assertAlmostEqual(pnls[g,t],expected[0],places=10)
                    self.assertEqual((exits[g,t],bool(amb[g,t])),(expected[3],expected[1]))

    def test_time_exit_and_stop_only_gap(self):
        prices=tuple(np.array(v,float) for v in ([100,90,92],[101,94,96],[99,89,91],[100,92,95]))
        entries=np.array([0]); planned=np.array([2]); signs=np.array([1]); atr=np.array([2.])
        _,_,pnl,exits,_=exit_grid.simulate(prices,entries,planned,signs,atr,'time')
        self.assertAlmostEqual(pnl[0,0],-250.85)
        self.assertEqual(exits[0,0],2)
        sl,_,pnl,exits,_=exit_grid.simulate(prices,entries,planned,signs,atr,'stop_only')
        idx=list(sl).index(2.)
        self.assertAlmostEqual(pnl[idx,0],-500.85)
        self.assertEqual(exits[idx,0],1)

    def test_parameter_choice_does_not_read_validation_or_test(self):
        rng=np.random.default_rng(2026)
        sl=np.repeat(exit_grid.GRID,len(exit_grid.GRID)); aux=np.tile(exit_grid.GRID,len(exit_grid.GRID))
        pnl=rng.normal(2,3,(121,100)); mask=np.arange(100)<60
        args=(mask,np.full(100,1.5),np.full(100,100.),'sl_tp',5000.)
        expected=choose_train(sl,aux,pnl,*args)
        pnl[:,~mask]=rng.normal(-100000.,50000.,(121,40))
        self.assertEqual(choose_train(sl,aux,pnl,*args),expected)

    def test_same_symbol_conflicts_and_fixed_pnl_portfolio(self):
        events=[dict(candidate=1,symbol='EURUSD',entry_time_ms=1,exit_time_ms=5,pnl_usd=100.,priority_score=3),
                dict(candidate=2,symbol='EURUSD',entry_time_ms=2,exit_time_ms=3,pnl_usd=9000.,priority_score=1),
                dict(candidate=3,symbol='EURUSD',entry_time_ms=5,exit_time_ms=8,pnl_usd=-50.,priority_score=2)]
        result,trades=portfolio(events,0,10)
        self.assertEqual(result['ending_equity'],10050.)
        self.assertEqual(result['rejected_conflicts'],1)
        self.assertEqual([x['candidate'] for x in trades],[1,3])

    def test_period_boundary_uses_planned_horizon_not_future_stop_hit(self):
        events=[dict(candidate=1,symbol='EURUSD',entry_time_ms=1,exit_time_ms=5,
                     planned_exit_time_ms=11,pnl_usd=100.,priority_score=3)]
        result,trades=portfolio(events,0,10)
        self.assertEqual(result['n'],0)
        self.assertEqual(trades,[])


if __name__ == '__main__': unittest.main()
