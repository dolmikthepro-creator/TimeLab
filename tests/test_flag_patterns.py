from __future__ import annotations

import unittest
from unittest.mock import patch
from datetime import datetime, timezone

import numpy as np

from bridge import flag_patterns as flags
from bridge import mt5_time_pattern_bridge as bridge
from research import flag_pattern_study as study


def fixture(side=1, resolution="breakout"):
    start = int(datetime(2024, 1, 8, tzinfo=timezone.utc).timestamp() * 1000)
    rows = []
    for i in range(25):
        rows.append({"time": start + i * 3_600_000, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 100.0})
    candles = [
        (100, 103.05, 99.95, 103, 300),
        (103, 103, 102.5, 102.7, 100),
        (102.7, 102.8, 102.3, 102.5, 100),
        (102.5, 102.6, 102.1, 102.3, 100),
    ]
    if resolution == "breakout":
        candles += [(102.3, 103.1, 102.25, 103, 250), (103, 103.5, 102.95, 103.4, 200)]
    elif resolution == "failed":
        candles += [(102.3, 102.35, 101.4, 101.5, 250), (101.5, 104, 101.4, 103.8, 200)]
    elif resolution == "pending":
        candles += [(102.3, 102.45, 101.95, 102.2, 100)]
    for o, h, l, c, v in candles:
        rows.append({"time": start + len(rows) * 3_600_000, "open": o, "high": h, "low": l, "close": c, "volume": v})
    if side < 0:
        rows = [{**r, "open": 200 - r["open"], "high": 200 - r["low"], "low": 200 - r["high"], "close": 200 - r["close"]} for r in rows]
    return rows


class FlagPatternsTests(unittest.TestCase):
    def test_bull_flag_forms_before_breakout(self):
        formations, _ = flags.detect_flags(fixture(), 60)
        self.assertEqual(len(formations), 1)
        f = formations[0]
        self.assertEqual((f["side"], f["setup_index"], f["resolution_index"], f["status"]), (1, 28, 29, "breakout"))
        self.assertTrue(f["drying_volume"])
        self.assertTrue(f["volume_confirmed"])
        self.assertAlmostEqual(f["atr"], 1)

    def test_bear_is_mirrored_bull(self):
        bull, _ = flags.detect_flags(fixture(), 60)
        bear, _ = flags.detect_flags(fixture(-1), 60)
        self.assertEqual(bear[0]["side"], -1)
        for key in ("setup_index", "resolution_index", "flag_bars", "retracement", "pole_height", "channel_slope"):
            self.assertAlmostEqual(bull[0][key], bear[0][key])

    def test_wrong_way_break_is_not_relabelled(self):
        bars = fixture(resolution="failed")
        formations, _ = flags.detect_flags(bars, 60)
        self.assertEqual(formations[0]["status"], "opposite_break")
        patterns = flags.patterns_from_formations(formations, len(bars))
        self.assertTrue(patterns["flag_bull_formed_base"]["mask"][28])
        self.assertFalse(patterns["flag_bull_breakout_base"]["mask"].any())

    def test_every_prefix_has_identical_historical_signals(self):
        bars = fixture()
        full, _ = flags.detect_flags(bars, 60)
        full_patterns = flags.patterns_from_formations(full, len(bars))
        for end in range(26, len(bars) + 1):
            prefix, _ = flags.detect_flags(bars[:end], 60)
            patterns = flags.patterns_from_formations(prefix, end)
            for key in patterns:
                np.testing.assert_array_equal(patterns[key]["mask"], full_patterns[key]["mask"][:end])

    def test_future_failure_does_not_remove_formation(self):
        successful, _ = flags.detect_flags(fixture(), 60)
        failed, _ = flags.detect_flags(fixture(resolution="failed"), 60)
        self.assertEqual(successful[0]["setup_index"], failed[0]["setup_index"])
        for field in ("channel_upper", "channel_lower", "channel_slope", "flag_volume_ratio"):
            self.assertEqual(successful[0][field], failed[0][field])

    def test_gap_rejects_intraday_episode(self):
        bars = fixture()
        for bar in bars[27:]:
            bar["time"] += 3_600_000
        formations, _ = flags.detect_flags(bars, 60)
        self.assertFalse(formations)

    def test_deep_retracement_is_not_a_flag(self):
        bars = fixture()
        bars[26]["low"] = 101
        formations, _ = flags.detect_flags(bars, 60)
        self.assertFalse(formations)

    def test_missing_volume_retains_base_not_volume_variant(self):
        bars = fixture()
        for bar in bars:
            bar["volume"] = 0
        forms, _ = flags.detect_flags(bars, 60)
        patterns = flags.patterns_from_formations(forms, len(bars))
        self.assertTrue(patterns["flag_bull_breakout_base"]["mask"].any())
        self.assertFalse(patterns["flag_bull_breakout_dry_volume"]["mask"].any())

    def test_catalog_is_fixed_and_always_continuation(self):
        catalog = flags.pattern_catalog()
        self.assertEqual(len(catalog), 12)
        self.assertTrue(all(p["fixed_relation"] == "CONTINUATION" for p in catalog.values()))
        self.assertTrue(all(p["volume_filter"] in ("base", "dry") for p in catalog.values() if p["stage"] == "formed"))

    def test_mode_is_registered_and_never_autotrades(self):
        self.assertIs(bridge.analysis_function_for("flag_patterns"), bridge.analyze_flag_symbol)
        forged = {"analysis_mode": "flag_patterns", "backtest_status": "valid", "backtest_strength": "confirmed",
                  "backtest_exit_mode": "fixed_tp", "strategy_schema_version": bridge.STRATEGY_SCHEMA_VERSION,
                  "backtest_signature": "filled", "backtest_sl_atr": 1, "backtest_tp_atr": 2}
        self.assertFalse(bridge.candidate_is_autotrade_eligible(forged))
        self.assertEqual(bridge.candidate_type_label(forged), "Флаги без SL/TP")
        self.assertEqual(bridge.candidate_trades(forged, fixture(), {}), [])

    def test_mode_displays_negative_validation(self):
        rows = [{"in_obs": 50, "validation_obs": 25, "ev_validation_usd": -100}]
        self.assertEqual(bridge.filter_display_rows(rows, {"analysis_mode": "flag_patterns", "min_observations": 20}), rows)

    def test_flag_display_keeps_sparse_rows_unlike_legacy_pattern_gate(self):
        rows = [{"in_obs": 30, "validation_obs": 10, "out_obs": 10, "ev_validation_usd": -2}]
        self.assertEqual(bridge.filter_display_rows(rows, {"analysis_mode": "flag_patterns", "min_observations": 20}), rows)
        self.assertEqual(bridge.filter_display_rows(rows, {"analysis_mode": "pattern_search", "min_observations": 20}), [])

    def test_sparse_flags_remain_visible_without_becoming_tradeable(self):
        rows = [{"in_obs": 0, "validation_obs": 0, "out_obs": 1, "window": "Флаг [мало данных]"}]
        self.assertEqual(bridge.filter_display_rows(rows, {"analysis_mode": "flag_patterns"}), rows)

    def test_bridge_uses_shared_detector(self):
        clean, patterns = bridge.flag_pattern_masks(fixture(), 60)
        self.assertEqual(np.flatnonzero(patterns["flag_bull_breakout_base"]["mask"]).tolist(), [29])
        self.assertEqual(patterns["flag_bull_breakout_base"]["trade_direction"], "LONG")

    def test_d1_weekend_allowed_but_missing_week_not(self):
        day = 86_400_000
        self.assertTrue(flags.valid_span(np.asarray([0, 3, 4]) * day, 0, 2, 1440))
        self.assertFalse(flags.valid_span(np.asarray([0, 7, 8]) * day, 0, 2, 1440))

    def test_real_bridge_analysis_returns_research_rows(self):
        episode = fixture()
        bars = []
        start = episode[0]["time"]
        for _ in range(150):
            for row in episode:
                bars.append({**row, "time": start + len(bars) * 3_600_000})
        settings = {"margin_usd": 50, "leverage": 100, "split_in_sample": .6,
                    "split_validation": .2, "split_test": .2, "local_horizon_min_bars": 1,
                    "local_horizon_max_bars": 1, "min_observations": 10, "min_in_sample_trades": 10}
        with patch.object(bridge, "SUPPRESS_PROGRESS", True):
            rows, summary = bridge.analyze_flag_symbol("EURUSD", "Synthetic", "H1", bars, settings)
        self.assertTrue(rows)
        self.assertIn("Флаги v1", summary)
        for row in rows:
            self.assertEqual(row["analysis_mode"], "flag_patterns")
            self.assertEqual(row["backtest_strength"], "research_only")
            self.assertEqual(row["backtest_sl_atr"], "")
            self.assertIn(row["direction"], ("LONG", "SHORT"))

    def test_research_enters_after_closed_breakout(self):
        bars = fixture()
        forms, _ = flags.detect_flags(bars, 60)
        times = [b["time"] for b in bars]
        boundaries = (times[0], times[0] + 1, times[0] + 2, times[0] + 3, times[-1] + 3_600_000)
        result = study.observations_for(bars, forms, "H1", "EURUSD", boundaries, 1.0)
        key = "H1:flag_bull_breakout_base:h1"
        self.assertEqual(len(result[key]), 1)
        self.assertEqual(result[key][0]["entry_ms"], bars[30]["time"])
        self.assertEqual(result[key][0]["entry_price"], bars[30]["open"])

    def test_missing_test_period_is_blank_not_zero_accuracy(self):
        bars = fixture()
        start = bars[0]["time"]
        for _ in range(100):
            bars.append({"time": start + len(bars) * 3_600_000, "open": 100., "high": 100.5, "low": 99.5, "close": 100., "volume": 100.})
        settings = {"margin_usd": 50, "leverage": 100, "split_in_sample": .6,
                    "local_horizon_min_bars": 1, "local_horizon_max_bars": 1}
        with patch.object(bridge, "SUPPRESS_PROGRESS", True):
            rows, _ = bridge.analyze_flag_symbol("EURUSD", "Synthetic", "H1", bars, settings)
        self.assertTrue(rows)
        for row in rows:
            self.assertIn("[мало данных]", row["window"])
            if row["out_obs"] == 0:
                self.assertEqual(row["out_rate"], "")
                self.assertEqual(row["ev_oos_usd"], "")

    def test_research_purges_crossing_period_outcomes(self):
        self.assertIsNone(study.interval_split(19, 21, (0, 10, 20, 30, 40)))
        self.assertEqual(study.interval_split(18, 20, (0, 10, 20, 30, 40)), 1)
        self.assertIsNone(study.interval_split(39, 41, (0, 10, 20, 30, 40)))

    def test_development_selection_never_reads_oldtest(self):
        key = "H1:flag_bull_breakout_base:h1"
        event = {"gross_atr": 1., "net_atr": .9, "net2_atr": .8, "net_bps": 5.}
        dev = [{**event, "split": split} for split, count in enumerate((40, 15, 15)) for _ in range(count)]
        _, first = study.development({key: dev + [{**event, "split": 3}]})
        _, second = study.development({key: dev + [{**event, "split": 3, "net2_atr": -100, "gross_atr": -100}]})
        self.assertEqual(first, second)
        self.assertEqual(first["H1"], key)


if __name__ == "__main__":
    unittest.main()
