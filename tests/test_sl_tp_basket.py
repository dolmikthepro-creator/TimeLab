import unittest
import numpy as np
from research.build_sl_tp_basket import curve, rank_pretest, redundancy, select_cohort, choose_basket
from research import exit_grid


class BasketConstructionTests(unittest.TestCase):
    def test_open_loss_is_in_mark_to_market_before_profitable_exit(self):
        trades=[dict(symbol='XAUUSD',entry_time_ms=0,exit_time_ms=5400000,entry_price=100.,sign=1,pnl_usd=499.15)]
        prices={'XAUUSD':(np.array([1800000,3600000,5400000]),np.array([90.,95.,110.]))}
        _,equity,risk,_=curve(trades,0,5400000,prices)
        np.testing.assert_allclose(equity,[9499.15,9749.15,10499.15])
        self.assertAlmostEqual(risk['mtm_close_dd_usd'],500.85)

    def test_same_bar_stop_is_realized_once(self):
        trades=[dict(symbol='XAUUSD',entry_time_ms=0,exit_time_ms=1800000,entry_price=100.,sign=-1,pnl_usd=-50.85)]
        prices={'XAUUSD':(np.array([1800000,3600000]),np.array([120.,110.]))}
        _,equity,_,_=curve(trades,0,3600000,prices)
        np.testing.assert_allclose(equity,[9949.15,9949.15])

    def test_rank_uses_pretest_and_rejects_conflict_induced_negative_edge(self):
        train=dict(ev=2.,std=10.,n=300,positive_folds_pct=100)
        val=dict(ev=1.,std=10.,n=100,positive_folds_pct=75)
        score=rank_pretest(train,val)
        self.assertGreater(score,0)
        self.assertIsNone(rank_pretest(train,dict(val,ev=-.01)))
        self.assertIsNone(rank_pretest(train,dict(val,n=19)))

    def test_sparse_correlations_do_not_claim_redundancy(self):
        a=np.zeros(60);a[:3]=[-1,2,-3]
        pair=redundancy(1,2,{1:{(1,1)},2:{(2,1)}},{1:a,2:a.copy()},False)
        self.assertAlmostEqual(pair['weekly_correlation'],1.)
        self.assertEqual(pair['reason'],'')

    def test_signal_containment_detects_duplicates_without_pnl_correlation(self):
        pair=redundancy(1,2,{1:{(1,1),(2,1)},2:{(1,1),(2,1),(3,1)}},
                        {1:np.array([1.,-1.]),2:np.array([-1.,1.])},True)
        self.assertEqual(pair['reason'],'duplicate_entries')

    def test_cohort_is_chosen_by_calendar_not_candidate_test_results(self):
        eligible=[];source=[]
        for tf,end in [('D1','2020-08-01'),('M30','2022-01-01')]:
            for symbol in ('A','B','C'):
                eligible.append(dict(id=len(source),symbol=symbol,timeframe=tf,test_ev=999 if tf=='D1' else 1))
                source.append(dict(split_train_last_day='2020-01-01',split_validation_last_day=end))
        winner,_=select_cohort(eligible,source)
        self.assertEqual(winner['timeframe'],'M30')

    def test_frozen_parameter_kernel_matches_full_grid(self):
        rng=np.random.default_rng(123);op=100+rng.normal(size=30)
        prices=(op,op+2,op-2,op+.5)
        entry=np.array([0,3,5]);planned=entry+5;sign=np.array([1,-1,1]);atr=np.ones(3)
        sl,tp,pnl,exits,amb=exit_grid.simulate(prices,entry,planned,sign,atr,'sl_tp')
        j=47
        _,_,one,one_exit,one_amb=exit_grid.simulate(prices,entry,planned,sign,atr,'sl_tp',parameters=[(sl[j],tp[j])])
        np.testing.assert_allclose(one[0],pnl[j]);np.testing.assert_array_equal(one_exit[0],exits[j]);np.testing.assert_array_equal(one_amb[0],amb[j])

    def test_basket_selection_is_invariant_to_future_test_returns(self):
        step=1800000
        bounds={'train':(0,3*step),'validation':(3*step,6*step)}
        pretest={1:dict(symbol='A',rank=2.),2:dict(symbol='B',rank=1.)}
        prices={s:(np.arange(1,10)*step,np.full(9,100.)) for s in ('A','B')}
        events={i:[dict(candidate=i,symbol=pretest[i]['symbol'],entry_time_ms=k*step,
                        exit_time_ms=(k+1)*step,planned_exit_time_ms=(k+1)*step,entry_price=100.,
                        sign=1,pnl_usd=10.,priority_score=pretest[i]['rank']) for k in (0,3,7)] for i in pretest}
        signals={1:{(1,1)},2:{(2,-1)}}
        weekly={1:np.array([1.,-1.,2.]),2:np.array([-1.,2.,1.])}
        expected=choose_basket(pretest,signals,weekly,events,bounds,prices)
        events[1][-1]['pnl_usd']=-1e9;events[2][-1]['pnl_usd']=1e9
        self.assertEqual(choose_basket(pretest,signals,weekly,events,bounds,prices),expected)


if __name__=='__main__':unittest.main()
