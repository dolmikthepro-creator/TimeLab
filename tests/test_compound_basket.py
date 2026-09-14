import unittest
import numpy as np
from research.compound_basket_equity import Prices, simulate, STEP


def bars(opens,closes):
    return [dict(time=k*STEP,open=o,close=c) for k,(o,c) in enumerate(zip(opens,closes))]


def trade(candidate,symbol,entry,exit,net,price=100.,priority=1.):
    return dict(candidate=candidate,symbol=symbol,entry_time_ms=entry*STEP,exit_time_ms=exit*STEP,
                entry_price=price,sign=1,pnl_usd=net,priority_score=priority)


class CompoundBasketTests(unittest.TestCase):
    def test_reinvests_profit_and_scales_costs(self):
        prices=Prices({'A':bars([100,100,100],[100,100,100])})
        s,_,tr=simulate([trade(1,'A',0,1,499.15),trade(2,'A',1,2,499.15)],prices,0,2*STEP)
        byid={t['candidate']:t for t in tr}
        self.assertAlmostEqual(byid[1]['margin'],50.)
        self.assertAlmostEqual(byid[2]['margin'],54.9915)
        self.assertAlmostEqual(byid[2]['cost'],.85*1.09983)
        self.assertAlmostEqual(s['ending_equity'],5000*(1+499.15/5000)**2)

    def test_equity_sizing_includes_open_loss_and_uses_current_open(self):
        prices=Prices({'A':bars([100,90,90],[100,80,90]),'B':bars([100,100,100],[100,100,100])})
        trades=[trade(1,'A',0,2,-500.85),trade(2,'B',1,2,-.85)]
        _,_,out=simulate(trades,prices,0,2*STEP)
        b=next(t for t in out if t['candidate']==2)
        # Balance has paid A's 0.85 cost; A's open loss at t=1 is 500.
        self.assertAlmostEqual(b['margin'],44.9915)
        _,_,balance=simulate(trades,prices,0,2*STEP,basis='balance')
        self.assertAlmostEqual(next(t for t in balance if t['candidate']==2)['margin'],49.9915)

    def test_no_current_bar_close_used_at_entry(self):
        prices=Prices({'A':bars([100,101],[90,900])})
        self.assertEqual(prices.get('A',STEP,True),101.)
        self.assertEqual(prices.get('A',STEP),90.)

    def test_simultaneous_entries_respect_priority_and_paid_cost(self):
        prices=Prices({s:bars([100,100],[100,100]) for s in ('A','B')})
        t=[trade(1,'A',0,1,-.85,priority=1),trade(2,'B',0,1,-.85,priority=2)]
        _,_,out=simulate(t,prices,0,STEP)
        byid={x['candidate']:x for x in out}
        self.assertAlmostEqual(byid[2]['margin'],50.)
        self.assertAlmostEqual(byid[1]['margin'],49.9915)


if __name__=='__main__':unittest.main()
