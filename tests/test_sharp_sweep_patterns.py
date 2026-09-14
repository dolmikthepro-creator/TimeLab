from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np

from bridge import sharp_sweep_patterns as sweeps
from bridge import mt5_time_pattern_bridge as bridge
from research import sharp_sweep_study as study
from research import sharp_sweep_search_v2 as search_v2


def fixture(family="wick", side=1):
    start = int(datetime(2024, 1, 8, tzinfo=timezone.utc).timestamp() * 1000)
    candles = [(100, 100.5, 99.5, 100, 100)] * 25
    if family == "wick":
        candles += [(100, 102, 99.8, 100.2, 300), (100.2, 100.3, 99.4, 99.5, 100)]
    else:
        candles += [(100, 102.05, 99.95, 102, 300), (102, 102.1, 101.3, 101.5, 100),
                    (101.5, 101.6, 100.2, 100.3, 100), (100.3, 100.4, 99.4, 99.5, 100)]
    bars = [{"time": start + i * 3_600_000, "open": o, "high": h, "low": l, "close": c, "volume": v}
            for i, (o, h, l, c, v) in enumerate(candles)]
    if side < 0:
        bars = [{**b, "open": 200 - b["open"], "high": 200 - b["low"], "low": 200 - b["high"], "close": 200 - b["close"]} for b in bars]
    return bars


class SharpSweepTests(unittest.TestCase):
    def test_wick_freezes_previous_level_and_atr(self):
        events, _ = sweeps.detect_sweeps(fixture(), 60)
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual((event["family"], event["origin_index"], event["signal_index"]), ("wick", 25, 25))
        self.assertEqual((event["level"], event["atr"], event["prediction"]), (100.5, 1., -1))

    def test_mirror_symmetry_all_families(self):
        for family in ("wick", "failed_breakout"):
            upper, _ = sweeps.detect_sweeps(fixture(family), 60)
            lower, _ = sweeps.detect_sweeps(fixture(family, -1), 60)
            self.assertEqual(len(upper), len(lower))
            for up, down in zip(upper, lower):
                for key in ("family", "origin_index", "signal_index", "atr", "volume_confirmed"):
                    self.assertEqual(up[key], down[key])
                self.assertEqual(up["prediction"], -down["prediction"])

    def test_delayed_return_not_signal_at_spike(self):
        bars = fixture("failed_breakout")
        events, _ = sweeps.detect_sweeps(bars, 60)
        self.assertEqual([(e["family"], e["signal_index"]) for e in events], [("failed_breakout", 27), ("spike_retrace", 27)])
        self.assertEqual(events[0]["level"], 100.5)
        self.assertEqual(events[0]["atr"], 1.)
        self.assertFalse(sweeps.detect_sweeps(bars[:27], 60)[0])

    def test_every_prefix_preserves_signals(self):
        for family in ("wick", "failed_breakout"):
            for side in (1, -1):
                bars = fixture(family, side)
                full, _ = sweeps.detect_sweeps(bars, 60)
                for end in range(len(bars) + 1):
                    prefix, _ = sweeps.detect_sweeps(bars[:end], 60)
                    self.assertEqual(prefix, [e for e in full if e["signal_index"] < end])

    def test_volume_is_origin_only_and_previous_only(self):
        bars = fixture("failed_breakout")
        events, _ = sweeps.detect_sweeps(bars, 60)
        self.assertTrue(all(e["volume_confirmed"] for e in events))
        bars[27]["volume"] = 100000
        self.assertEqual(events, sweeps.detect_sweeps(bars, 60)[0])
        bars[25]["volume"] = 190
        self.assertTrue(all(not e["volume_confirmed"] for e in sweeps.detect_sweeps(bars, 60)[0]))

    def test_missing_volume_retains_only_base(self):
        bars = fixture()
        for b in bars:
            b["volume"] = 0
        events, _ = sweeps.detect_sweeps(bars, 60)
        catalog = sweeps.patterns_from_events(events, len(bars))
        self.assertTrue(catalog["sweep_wick_upper_base"]["mask"][25])
        self.assertFalse(catalog["sweep_wick_upper_volume"]["mask"].any())

    def test_two_sided_sweep_is_not_directional_wick(self):
        bars = fixture()
        bars[25]["low"] = 98
        self.assertFalse(sweeps.detect_sweeps(bars, 60)[0])

    def test_gap_invalidates_pending_and_not_resurrected(self):
        bars = fixture("failed_breakout")
        for b in bars[26:]:
            b["time"] += 3_600_000
        events, audit = sweeps.detect_sweeps(bars, 60)
        self.assertFalse(events)
        self.assertEqual([r["status"] for r in audit], ["gap", "gap"])

    def test_late_return_stays_expired(self):
        bars = fixture("failed_breakout")[:26]
        for close in (102.1, 102.2, 102.1, 100.2):
            bars.append({"time": bars[-1]["time"] + 3_600_000, "open": bars[-1]["close"],
                         "high": 102.3, "low": close - .1, "close": close, "volume": 100})
        events, audit = sweeps.detect_sweeps(bars, 60)
        self.assertFalse(events)
        self.assertEqual([r["status"] for r in audit if r["origin_index"] == 25], ["expired", "expired"])

    def test_return_requires_opposite_body(self):
        bars = fixture("failed_breakout")[:28]
        bars[27]["open"] = 100.2
        self.assertFalse(sweeps.detect_sweeps(bars, 60)[0])

    def test_wide_price_gap_is_not_intrabar_spike(self):
        bars = fixture()
        bars[25].update(open=101., high=103., low=99.8, close=100.2)
        self.assertFalse(sweeps.detect_sweeps(bars, 60)[0])

    def test_zero_atr_and_short_histories(self):
        self.assertEqual(sweeps.detect_sweeps([], 60), ([], []))
        bars = fixture()
        for b in bars:
            b.update(open=100., high=100., low=100., close=100.)
        self.assertEqual(sweeps.detect_sweeps(bars, 60), ([], []))

    def test_d1_weekends_allowed(self):
        bars = fixture("failed_breakout")
        for i, bar in enumerate(bars):
            bar["time"] = i * 86_400_000 + (2 * 86_400_000 if i >= 26 else 0)
        self.assertEqual(len(sweeps.detect_sweeps(bars, 1440)[0]), 2)

    def test_registered_and_forged_trading_candidate_blocked(self):
        self.assertIs(bridge.analysis_function_for("sharp_sweeps"), bridge.analyze_sharp_sweep_symbol)
        forged = {"analysis_mode": "sharp_sweeps", "backtest_status": "valid", "backtest_strength": "confirmed",
                  "backtest_exit_mode": "fixed_tp", "strategy_schema_version": bridge.STRATEGY_SCHEMA_VERSION,
                  "backtest_signature": "filled", "backtest_sl_atr": 1, "backtest_tp_atr": 2}
        self.assertFalse(bridge.candidate_is_autotrade_eligible(forged))
        self.assertEqual(bridge.candidate_trades(forged, fixture(), {}), [])
        self.assertEqual(bridge.candidate_type_label(forged), "Резкие выносы без SL/TP")

    def test_fixed_direction_and_shared_masks(self):
        _, masks = bridge.sharp_sweep_masks(fixture(), 60)
        self.assertEqual(len(masks), 12)
        self.assertTrue(all(s["fixed_relation"] == "REVERSAL" for s in masks.values()))
        self.assertEqual(np.flatnonzero(masks["sweep_wick_upper_base"]["mask"]).tolist(), [25])
        self.assertEqual(masks["sweep_wick_upper_base"]["trade_direction"], "SHORT")

    def test_research_uses_next_open_not_known_retracement(self):
        bars = fixture("failed_breakout")
        events, _ = sweeps.detect_sweeps(bars, 60)
        start = bars[0]["time"]
        boundaries = (start, start + 1, start + 2, start + 3, bars[-1]["time"] + 3_600_000)
        found = study.observations_for(bars, events, "H1", "EURUSD", boundaries, 1.)
        event = found["H1:sweep_failed_breakout_upper_base:h1"][0]
        self.assertEqual(event["signal_ms"], bars[27]["time"])
        self.assertEqual(event["entry_ms"], bars[28]["time"])
        self.assertEqual(event["entry_price"], 100.3)
        self.assertAlmostEqual(event["gross_atr"], .8)
        self.assertLess(event["net2_atr"], event["net_atr"])

    def test_research_purges_outcome_crossing_boundary(self):
        bars = fixture("failed_breakout")
        events, _ = sweeps.detect_sweeps(bars, 60)
        start = bars[0]["time"]
        end = bars[-1]["time"]
        boundaries = (start, start + 1, start + 2, start + 3, end + 1)
        found = study.observations_for(bars, events, "H1", "EURUSD", boundaries, 1.)
        self.assertFalse(any(found.values()))

    def test_v2_variable_lookback_detector_is_causal(self):
        bars = fixture("failed_breakout")
        full = search_v2.detect(bars, 60, 20)
        self.assertEqual([(e["origin_index"], e["signal_index"], e["sweep_side"]) for e in full], [(25, 27, 1)])
        for end in range(len(bars) + 1):
            prefix = search_v2.detect(bars[:end], 60, 20)
            self.assertEqual(prefix, [e for e in full if e["signal_index"] < end])

    def test_v2_filters_are_fixed_and_missing_values_fail(self):
        event = {"sweep_side": -1, "volume_prev": 2., "volume_mean": 1.5, "overshoot": .3,
                 "return_depth": .3, "delay": 1, "pretrend": 1., "atr_ratio": .9, "hour": 14}
        rules = {r["filter"] + ":" + r["side"]: r for r in search_v2.rules() if r["lookback"] == 20}
        self.assertTrue(search_v2.accepts(event, rules["volume_return25:lower"]))
        self.assertFalse(search_v2.accepts(event, rules["base:upper"]))
        event["volume_mean"] = np.nan
        self.assertFalse(search_v2.accepts(event, rules["volume_mean125:lower"]))
        self.assertTrue(search_v2.accepts(event, rules["base:lower"]))

    def test_v2_selection_never_reads_oldtest(self):
        good = {"gross_atr": .2, "net_atr": .15, "net2_atr": .1, "net_bps": 1.}
        bad = {"gross_atr": -100., "net_atr": -100., "net2_atr": -100., "net_bps": -100.}
        dev = [{**good, "split": split} for split, count in enumerate((60, 25, 20)) for _ in range(count)]
        keys = {f"{tf}:{r['key']}:h{h}": dev + [{**good, "split": 3}]
                for tf in search_v2.calendar.TIMEFRAMES for r in search_v2.rules() for h in search_v2.calendar.horizons(tf)}
        first = search_v2.summarize(keys)[1]
        changed = {key: values[:-1] + [{**bad, "split": 3}] for key, values in keys.items()}
        second = search_v2.summarize(changed)[1]
        self.assertEqual(first, second)

    def test_real_handler_counts_only_after_confirmation(self):
        episode = fixture("failed_breakout")
        bars = []
        for _ in range(150):
            for bar in episode:
                bars.append({**bar, "time": episode[0]["time"] + len(bars) * 3_600_000})
        settings = {"margin_usd": 50, "leverage": 100, "split_in_sample": .6,
                    "local_horizon_min_bars": 1, "local_horizon_max_bars": 1}
        with patch.object(bridge, "SUPPRESS_PROGRESS", True):
            rows, summary = bridge.analyze_sharp_sweep_symbol("EURUSD", "Synthetic", "H1", bars, settings)
        self.assertTrue(rows)
        self.assertIn("Резкие выносы v1", summary)
        for row in rows:
            self.assertEqual(row["direction"], "SHORT")
            self.assertEqual(row["analysis_mode"], "sharp_sweeps")
            self.assertEqual(row["backtest_strength"], "research_only")
            self.assertEqual(row["backtest_sl_atr"], "")
            self.assertEqual(row["out_rate"], 100.)
            self.assertAlmostEqual(row["avg_move_out_pct"], (100.3 - 99.5) / 100.3 * 100, places=5)

    def test_sparse_negative_rows_visible_missing_period_blank(self):
        bars = fixture()
        for _ in range(100):
            bars.append({"time": bars[-1]["time"] + 3_600_000, "open": 100., "high": 100.5, "low": 99.5, "close": 100., "volume": 100})
        settings = {"margin_usd": 50, "leverage": 100, "split_in_sample": .6,
                    "analysis_mode": "sharp_sweeps", "local_horizon_min_bars": 1, "local_horizon_max_bars": 1}
        with patch.object(bridge, "SUPPRESS_PROGRESS", True):
            rows, _ = bridge.analyze_sharp_sweep_symbol("EURUSD", "Synthetic", "H1", bars, settings)
        self.assertTrue(rows)
        self.assertEqual(bridge.filter_display_rows(rows, settings), rows)
        for row in rows:
            self.assertIn("[мало данных]", row["window"])
            self.assertEqual(row["out_rate"], "")
        negative = [{"in_obs": 1, "validation_obs": 1, "out_obs": 0, "ev_validation_usd": -10}]
        self.assertEqual(bridge.filter_display_rows(negative, settings), negative)


if __name__ == "__main__":
    unittest.main()
