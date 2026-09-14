import unittest
from unittest.mock import patch
import numpy as np
from bridge import context_patterns as context, market_context
from bridge import level_acceptance_v2 as corrected, level_acceptance_patterns as original
from bridge import flag_patterns as common, mt5_time_pattern_bridge as bridge
from tests.test_level_acceptance_patterns import fixture as level_fixture
from research import context_pattern_study as study
from research import context_control_recheck as controls


def fixture(kind="touch", side=1):
    start = 1704672000000  # Monday 2024-01-08 UTC
    rows = [{"time": start + i * 3_600_000, "open": 100., "high": 101. if i < 24 else 100.5,
             "low": 99. if i < 24 else 99.5, "close": 100., "volume": 100.} for i in range(70)]
    if kind == "touch":
        for i in (30, 31, 35):
            rows[i].update(open=100.6, high=101.2, low=99.9, close=100.2)
    else:
        for i in range(20, 26):
            rows[i].update(high=100.2, low=99.8)
        rows[26].update(open=100., high=101.1, low=99.9, close=101.)
        rows[27].update(open=101., high=101.1, low=99.9, close=100.)
    if side < 0:
        rows = [{**b, "open": 200-b["open"], "high": 200-b["low"], "low": 200-b["high"], "close": 200-b["close"]} for b in rows]
    return rows


class ContextTests(unittest.TestCase):
    def test_contact_count_requires_rearming(self):
        events = [e for e in context.detect(fixture(), 60) if "touch" in e["family"]]
        self.assertEqual([(e["signal_index"], e["family"], e["contact_count"]) for e in events],
                         [(30, "first_touch", 1), (35, "repeat_touch", 2)])

    def test_non_rejection_touch_still_counts(self):
        rows = fixture()
        rows[30]["close"] = 101.1
        events = [e for e in context.detect(rows, 60) if "touch" in e["family"]]
        self.assertEqual([(e["signal_index"], e["family"]) for e in events], [(35, "repeat_touch")])

    def test_gap_open_contact_is_counted_but_not_a_signal(self):
        rows = fixture()
        for row in rows[24:]:
            row["time"] += 2 * market_context.DAY
        rows[24].update(high=101.2)
        events = [e for e in context.detect(rows, 60) if "touch" in e["family"]]
        self.assertEqual([(e["signal_index"], e["family"]) for e in events],
                         [(30, "repeat_touch"), (35, "repeat_touch")])

    def test_intraday_missing_bar_disables_touch_counts_until_next_day(self):
        rows = fixture()
        del rows[28]
        self.assertFalse(any("touch" in e["family"] for e in context.detect(rows, 60)))

    def test_compression_and_failure_are_separate_known_signals(self):
        events = context.detect(fixture("compression"), 60)
        got = [(e["signal_index"], e["family"], e["prediction"]) for e in events if "compression" in e["family"]]
        self.assertIn((26, "compression_break", 1), got)
        self.assertIn((27, "compression_failure", -1), got)
        self.assertEqual(next(e["atr"] for e in events if e["signal_index"] == 26 and e["family"] == "compression_break"), 2.)

    def test_prefix_causality_all_signals(self):
        for kind in ("touch", "compression"):
            bars = fixture(kind)
            full = context.detect(bars, 60)
            for end in range(len(bars) + 1):
                self.assertEqual(context.detect(bars[:end], 60), [e for e in full if e["signal_index"] < end])

    def test_mirror_has_opposite_predictions(self):
        for kind in ("touch", "compression"):
            up, down = context.detect(fixture(kind), 60), context.detect(fixture(kind, -1), 60)
            self.assertEqual([(e["family"], e["signal_index"], e["prediction"]) for e in up],
                             [(e["family"], e["signal_index"], -e["prediction"]) for e in down])

    def test_h4_asia_is_unavailable_h1_uses_only_closed_session(self):
        rows = fixture()
        arr = common.arrays_from_bars(rows)
        h1 = market_context.closed_ranges(arr, 60)
        self.assertTrue(np.isnan(h1["asia"][30]).all())  # 06:00 not finished
        self.assertTrue(np.isfinite(h1["asia"][31]).all())
        self.assertTrue(np.isnan(market_context.closed_ranges(arr, 240)["asia"]).all())

    def test_partial_day_does_not_create_level(self):
        rows = fixture()[15:]  # only 9 observations of previous day
        ranges = market_context.closed_ranges(common.arrays_from_bars(rows), 60)
        self.assertTrue(np.isnan(ranges["previous_day"][9:33]).all())

    def test_context_levels_every_prefix_identical(self):
        bars = fixture()
        full = market_context.closed_ranges(common.arrays_from_bars(bars), 60)
        for end in range(1, len(bars) + 1):
            part = market_context.closed_ranges(common.arrays_from_bars(bars[:end]), 60)
            for key in part:
                np.testing.assert_allclose(part[key], full[key][:end], equal_nan=True)

    def test_failed_acceptance_cannot_recover_later(self):
        bars = level_fixture("acceptance")
        bars[27].update(open=1.101, high=1.1011, low=1.1000, close=1.1001)
        bars[28].update(open=1.1012, high=1.1017, low=1.1011, close=1.1015)
        old, _ = original.detect(bars, 60, "EURUSD")
        new, audit = corrected.detect(bars, 60, "EURUSD")
        self.assertTrue(any(e["source"] == "rolling20" and e["origin_index"] == 25 for e in old))
        self.assertFalse(any(e["source"] == "rolling20" and e["origin_index"] == 25 for e in new))
        self.assertTrue(any(e["status"] == "acceptance_failed" for e in audit))

    def test_failed_return_cannot_recover_later(self):
        bars = level_fixture("rejection")
        bars[26].update(open=1.1005, high=1.102, low=1.1004, close=1.1018)
        old, _ = original.detect(bars, 60, "EURUSD")
        new, audit = corrected.detect(bars, 60, "EURUSD")
        self.assertTrue(any(e["source"] == "rolling20" and e["origin_index"] == 25 for e in old))
        self.assertFalse(any(e["source"] == "rolling20" and e["origin_index"] == 25 for e in new))
        self.assertTrue(any(e["status"] == "return_failed" for e in audit))

    def test_corrected_level_signals_are_prefix_causal(self):
        for branch in ("rejection", "acceptance"):
            bars = level_fixture(branch)
            full, _ = corrected.detect(bars, 60, "EURUSD")
            for end in range(len(bars) + 1):
                part, _ = corrected.detect(bars[:end], 60, "EURUSD")
                self.assertEqual(part, [e for e in full if e["signal_index"] < end])

    def test_context_handler_does_not_double_flip_short(self):
        bars = fixture()
        bars[36].update(open=100.2, high=100.3, low=99., close=99.1)
        settings = {"margin_usd": 50, "leverage": 100, "split_in_sample": .6,
                    "local_horizon_min_bars": 1, "local_horizon_max_bars": 1}
        with patch.object(bridge, "SUPPRESS_PROGRESS", True):
            rows, _ = bridge.analyze_context_symbol("EURUSD", "Synthetic", "H1", bars, settings)
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row["backtest_status"], "manual_sl_tp")
            self.assertFalse(bridge.candidate_is_autotrade_eligible({**row, "backtest_strength": "confirmed", "backtest_status": "valid"}))
        self.assertIs(bridge.analysis_function_for("context_patterns"), bridge.analyze_context_symbol)

    def test_research_next_open_and_boundary_purge(self):
        bars = fixture("compression")
        events = context.detect(bars, 60)
        start = bars[0]["time"]
        boundaries = (start, start+1, start+2, start+3, bars[-1]["time"]+3_600_000)
        result = study.observations_for(bars, events, "H1", "EURUSD", boundaries, 1.)
        event = result["H1:context_compression_break_long:h1"][0]
        self.assertEqual(event["entry_price"], bars[27]["open"])
        self.assertAlmostEqual(event["gross_atr"], -.5)
        boundaries = boundaries[:-1] + (bars[27]["time"]+1,)
        result = study.observations_for(bars, events, "H1", "EURUSD", boundaries, 1.)
        self.assertFalse(result["H1:context_compression_break_long:h1"])

    def test_control_delta_uses_only_matched_events(self):
        good = {"gross_atr": .1, "net_atr": .05, "net2_atr": .01, "net_bps": 1., "control_hit": 0., "hit_delta": 1.}
        missing = {**good, "gross_atr": -1., "control_hit": None, "hit_delta": None}
        result = study.describe([good, missing])
        self.assertEqual((result["hit_pct"], result["matched_n"], result["hit_delta"]), (50., 1, 100.))

    def test_selection_ignores_late_outcome_and_empty_samples_fail(self):
        good = {"gross_atr": 1., "net_atr": .9, "net2_atr": .8, "net_bps": 1., "control_hit": None, "hit_delta": None}
        dev = [{**good, "split": i} for i, count in enumerate((50, 20, 20)) for _ in range(count)]
        key = "H1:context_first_touch_long:h1"
        a = study.select({key: dev+[{**good, "split": 3}]})[1]
        b = study.select({key: dev+[{**good, "split": 3, "gross_atr": -100., "net2_atr": -100.}]})[1]
        self.assertEqual(a, b)
        self.assertEqual(a["H1"], key)
        self.assertIsNone(study.select({key: []})[1]["H1"])

    def test_controls_exclude_nearby_and_overlapping_information_windows(self):
        self.assertFalse(controls.admissible(99, 102, 101, 70, 104, 7))
        self.assertFalse(controls.admissible(80, 83, 101, 70, 104, 7))
        self.assertTrue(controls.admissible(60, 63, 101, 70, 104, 7))
        self.assertTrue(controls.admissible(120, 123, 101, 70, 104, 7))

    def test_control_group_matches_weekday_hour_and_quarter_not_nearest_bar(self):
        now = 1704672000000
        self.assertEqual(controls.group_key(0, now), controls.group_key(0, now+7*market_context.DAY))
        self.assertNotEqual(controls.group_key(0, now), controls.group_key(0, now+market_context.DAY))
        self.assertNotEqual(controls.group_key(0, now), controls.group_key(1, now))


if __name__ == "__main__":
    unittest.main()
