import unittest
from unittest.mock import patch
import numpy as np
from research import ev_execution_tick_check as tick
from research import ev_execution_engine as eng


class TickExecutionTests(unittest.TestCase):
    def fixture(self,side=1):
        start=1767571200000  # 2026-01-05
        times=np.asarray([start,start+eng.HOUR,start+2*eng.HOUR])
        t={'variant':'impulse:open00:s1:h48:tp3:tr0:volume','symbol':'EURUSD',
           'entry_ms':start,'scheduled_end_ms':int(times[-1]),'net_r':0.,'is_limit':False,
           'side':side,'entry_price':1.,'exit_price':1.002,'initial_stop':1.-side*.01,
           'target_price':1.+side*.03,'risk_unit_usd':.01}
        h1={'time':times[:2]}
        return t,h1,times,np.asarray([1.,1.001,1.002]),np.asarray([1.001,1.002,1.003])

    def run_ticks(self,t,h1,times,bid,ask):
        with patch.object(tick.source,'indexed_files',return_value=[('2026-01-05','fixture')]),patch.object(tick,'read',return_value=(times,bid,ask)):
            return tick.replay(t,h1,financing=0.)

    def test_buy_pays_ask_and_exits_bid_with_costs(self):
        r=self.run_ticks(*self.fixture())
        self.assertEqual(r['status'],'checked');self.assertEqual(r['reason'],'TIME')
        self.assertAlmostEqual(r['tick_entry_price'],1.001)
        self.assertAlmostEqual(r['tick_exit_price'],1.002)
        self.assertAlmostEqual(r['tick_r'],(.001-.00007-.00002)/.01)

    def test_short_stop_uses_ask_even_without_bid_touch(self):
        t,h1,tm,bid,ask=self.fixture(-1);bid[1]=1.009;ask[1]=1.012
        r=self.run_ticks(t,h1,tm,bid,ask)
        self.assertEqual(r['reason'],'SL');self.assertEqual(r['tick_exit_ms'],int(tm[1]))
        self.assertAlmostEqual(r['tick_exit_price'],1.012)
        self.assertLess(r['tick_r'],-1.)

    def test_target_does_not_receive_positive_gap_improvement(self):
        t,h1,tm,bid,ask=self.fixture();bid[1]=1.04;ask[1]=1.041
        r=self.run_ticks(t,h1,tm,bid,ask)
        self.assertEqual(r['reason'],'TP');self.assertAlmostEqual(r['tick_exit_price'],1.03)

    def test_stop_before_target_wins_on_tick_sequence(self):
        t,h1,tm,bid,ask=self.fixture();bid[1]=.985;bid[2]=1.05;ask=bid+.001
        r=self.run_ticks(t,h1,tm,bid,ask)
        self.assertEqual(r['reason'],'SL');self.assertAlmostEqual(r['tick_exit_price'],.985)

    def test_missing_middle_hour_rejected(self):
        t,h1,tm,bid,ask=self.fixture();idx=[0,2]
        r=self.run_ticks(t,h1,tm[idx],bid[idx],ask[idx])
        self.assertEqual(r['status'],'unavailable');self.assertEqual(r['reason'],'missing_H1_tick_coverage')

    def test_delayed_boundary_rejected(self):
        t,h1,tm,bid,ask=self.fixture();tm[0]+=61_000
        r=self.run_ticks(t,h1,tm,bid,ask)
        self.assertEqual(r['reason'],'boundary_tick_missing_or_delayed')


if __name__=='__main__':unittest.main()
