import unittest
from datetime import date, datetime, timezone
from research import institutional_flow_study as e


class FlowStudyTests(unittest.TestCase):
    def test_london_us_eu_dst_divergence(self):
        expected = [('2026-01-15',18),('2026-07-15',18),('2026-03-16',19),('2026-10-27',19)]
        for day, hour in expected:
            raw=e.event_time(date.fromisoformat(day),16*60,'London')
            self.assertEqual(datetime.fromtimestamp(raw/1000,timezone.utc).hour,hour)

    def test_tokyo_does_not_follow_london_dst(self):
        for day,hour in [('2026-01-15',2),('2026-03-16',3),('2026-07-15',3)]:
            raw=e.event_time(date.fromisoformat(day),9*60,'Tokyo')
            self.assertEqual(datetime.fromtimestamp(raw/1000,timezone.utc).hour,hour)

    def test_gotobi_preceding_business_day_and_dedup(self):
        jp=e.japan_holidays()
        days=e.gotobi(2026,5,jp)
        self.assertIn(date(2026,5,1),days)
        self.assertNotIn(date(2026,5,5),days)
        self.assertIn(date(2026,5,29),days)
        self.assertEqual(len(days),6)

    def test_new_year_bank_closure(self):
        jp=e.japan_holidays()
        self.assertFalse(e.bank_day(date(2026,1,2),'Tokyo',jp))
        self.assertFalse(e.bank_day(date(2026,12,31),'Tokyo',jp))
        self.assertTrue(e.bank_day(date(2026,1,5),'Tokyo',jp))

    def test_both_sides_pay_spread_commission_and_slippage(self):
        for symbol,bid in [('EURUSD',1.1),('USDJPY',150.)]:
            for side in (-1,1):
                p=e.payoff(symbol,side,bid,bid*1.0001,bid,bid*1.0001)
                stress=e.payoff(symbol,side,bid,bid*1.0001,bid,bid*1.0001,stress=True)
                self.assertEqual(p['gross_bps'],0)
                self.assertLess(p['pnl_usd'],-.07)
                self.assertLess(stress['pnl_usd'],p['pnl_usd'])

    def test_usd_base_profit_conversion(self):
        p=e.payoff('USDJPY',1,150,150,151,151)
        self.assertAlmostEqual(p['gross_bps'],(151-150)/151*10000)
        self.assertGreater(p['pnl_usd'],6.4)
        self.assertLess(p['pnl_usd'],6.6)

    def test_fade_closed_signal_and_fixed_large_threshold(self):
        r=next(r for r in e.RULES if r.key=='london_fade_10bp')
        self.assertEqual(e.choose_side(r,'EURUSD',.0009),0)
        self.assertEqual(e.choose_side(r,'EURUSD',.0011),-1)
        self.assertEqual(e.choose_side(r,'EURUSD',-.0011),1)

    def test_cash_admission_never_spends_same_event_future_profit(self):
        rows=[dict(date='2025-08-01',symbol=s,notional_usd=6000,pnl_usd=100,stress_pnl_usd=0,gross_bps=200,net_bps=100,stress_bps=0) for s in ('AUDUSD','EURUSD')]
        result,curve=e.cash_curve(rows,'2025-07-01','2026-07-01')
        self.assertEqual(result['trades'],1)
        self.assertEqual(result['skipped_exposure'],1)
        self.assertEqual(result['ending_usd'],1100)
        self.assertEqual(curve[-1]['equity_usd'],1100)


if __name__=='__main__':unittest.main()
