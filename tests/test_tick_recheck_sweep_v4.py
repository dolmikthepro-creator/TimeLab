from __future__ import annotations

import unittest

from research import tick_recheck_sweep_v4 as tick_recheck


class TickRecheckSweepV4Tests(unittest.TestCase):
    def test_executable_short_uses_entry_bid_and_exit_ask(self):
        result = tick_recheck.executable_short(
            entry_bid=1.1000,
            entry_ask=1.1002,
            exit_bid=1.0990,
            exit_ask=1.0992,
            atr=0.0100,
        )

        self.assertAlmostEqual(result["midpoint_move_atr"], 0.10)
        self.assertAlmostEqual(result["executable_move_atr"], 0.08)
        self.assertEqual(result["midpoint_hit"], 1)
        self.assertEqual(result["executable_hit"], 1)

    def test_spread_can_turn_small_midpoint_win_into_execution_loss(self):
        result = tick_recheck.executable_short(
            entry_bid=1.1000,
            entry_ask=1.1002,
            exit_bid=1.0999,
            exit_ask=1.1001,
            atr=0.0100,
        )

        self.assertGreater(result["midpoint_move_atr"], 0.0)
        self.assertLess(result["executable_move_atr"], 0.0)
        self.assertEqual(result["midpoint_hit"], 1)
        self.assertEqual(result["executable_hit"], 0)

    def test_parse_utc_normalizes_offset_to_same_timestamp(self):
        self.assertEqual(
            tick_recheck.parse_utc("2026-08-18T08:00:00Z"),
            tick_recheck.parse_utc("2026-08-18T11:00:00+03:00"),
        )


if __name__ == "__main__":
    unittest.main()
