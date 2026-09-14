import unittest
from datetime import date
from research import equity_hedge_flow_study as e


class EquityFlowTests(unittest.TestCase):
    def test_no_same_day_index_close(self):
        us={date(2025,12,31):100,date(2026,1,29):101,date(2026,1,30):900}
        jp={date(2025,12,31):100,date(2026,1,29):102,date(2026,1,30):1}
        s=e.signal(date(2026,1,30),us,jp)
        self.assertEqual(s['flow_side'],1)
        self.assertEqual(s['signal_end'],'2026-01-29')

    def test_stale_indices_rejected(self):
        values={date(2025,12,31):100,date(2026,1,10):101}
        self.assertIsNone(e.signal(date(2026,1,30),values,values))

    def test_control_uses_known_previous_business_day(self):
        jp=e.e.japan_holidays()
        main=list(e.schedule('equity_hedge_pre',jp))
        control=list(e.schedule('control_equity_pre_penultimate',jp))
        self.assertEqual(len(main),len(control))
        for a,b in zip(main,control):
            self.assertLess(b,a)
            self.assertTrue(e.e.bank_day(b,'London',jp))


if __name__=='__main__':unittest.main()
