import unittest
import numpy as np
from research.tick_check_frozen_basket import Tape,tick_outcome,lots_for_margin,dollar_pnl,coverage_reason,Replay,SLIPPAGE


def signal(sign=1):
    return dict(candidate=1,symbol='XAUUSD',scheduled=1000,deadline=4000,sign=sign,atr=1.,sl=1.,tp=1.,priority_score=1.)


def tape(bid,ask):return Tape(np.arange(1,len(bid)+1)*1000,np.array(bid,float),np.array(ask,float))


class FrozenTickTests(unittest.TestCase):
    def test_tp_before_later_sl_in_same_candle(self):
        q=tape([100,101.2,98,100],[100.02,101.22,98.02,100.02])
        r=tick_outcome(signal(),q,'sl_tp')
        self.assertEqual(r['exit_reason'],'tp');self.assertEqual(r['exit_time_ms'],2000)
        self.assertAlmostEqual(r['exit_fill'],100.02*(1+SLIPPAGE)+1.)

    def test_short_stop_uses_ask_even_if_bid_has_not_hit(self):
        q=tape([100,100.8,100,100],[100.02,101.1,100.02,100.02])
        r=tick_outcome(signal(-1),q,'sl_tp')
        self.assertEqual(r['exit_reason'],'sl');self.assertEqual(r['exit_time_ms'],2000)
        self.assertAlmostEqual(r['exit_fill'],101.1*(1+SLIPPAGE))

    def test_levels_are_aligned_to_broker_price_step(self):
        q=tape([100,101.01,100,100],[100.02,101.03,100.02,100.02])
        result=tick_outcome(signal(),q,'sl_tp',price_step=.1)
        self.assertEqual(result['exit_reason'],'tp')
        self.assertAlmostEqual(result['exit_fill'],101.)

    def test_gap_stop_fills_at_quote_not_stop_level(self):
        q=tape([100,95,100,100],[100.02,95.02,100.02,100.02])
        r=tick_outcome(signal(),q,'sl_tp')
        self.assertAlmostEqual(r['exit_fill'],95*(1-SLIPPAGE))

    def test_lot_rounding_and_usd_base_currency(self):
        spec=dict(trade_contract_size=100000.,volume_min=.01,volume_step=.01,volume_max=200.)
        n,value=lots_for_margin('USDJPY',5000.,150.,spec,True)
        self.assertAlmostEqual(n,.05);self.assertEqual(value,100000.)
        n,value=lots_for_margin('GBPUSD',5000.,1.3,spec,True)
        self.assertAlmostEqual(n,.03);self.assertAlmostEqual(n*value/100,39.)
        gold=dict(spec,trade_contract_size=100.)
        self.assertEqual(lots_for_margin('XAUUSD',5000.,5001.,gold,True)[0],0.)

    def test_yen_profit_conversion_uses_quote_side(self):
        self.assertAlmostEqual(dollar_pnl('USDJPY',1,150.,151.,151.,151.01,5000.),5000/151.01)
        self.assertAlmostEqual(dollar_pnl('USDJPY',1,150.,149.,149.,149.01,5000.),-5000/149.)

    def test_incomplete_coverage_is_reported_not_filled_with_candles(self):
        q=tape([100,101,102,103],[100.1,101.1,102.1,103.1])
        self.assertEqual(coverage_reason(signal(),q,{2000}),'missing_or_mismatched_m30_in_trade_window')
        self.assertEqual(coverage_reason(dict(signal(),deadline=9000),q,set()),'no_entry_or_deadline_tick')

    def test_portfolio_keeps_intrabar_floating_drawdown(self):
        q=tape([100,95,100,101],[100.02,95.02,100.02,101.02])
        spec=dict(trade_contract_size=100.,volume_min=.01,volume_step=.01,volume_max=100.)
        r=Replay({'XAUUSD':spec},False,'time')
        r.day([dict(signal(),sl=20.,tp=20.)],{'XAUUSD':q},0)
        self.assertEqual(len(r.trades),1)
        self.assertGreater(r.dd_pct,4.9)
        self.assertGreater(r.balance,5000.)
        self.assertAlmostEqual(r.balance,5000+r.trades[0]['net_pnl'])


if __name__=='__main__':unittest.main()
