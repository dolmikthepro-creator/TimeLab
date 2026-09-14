from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np

from bridge import level_acceptance_patterns as levels
from bridge import mt5_time_pattern_bridge as bridge
from research import level_acceptance_study as study


def fixture(branch="rejection", side=1):
    start = int(datetime(2024, 1, 8, tzinfo=timezone.utc).timestamp() * 1000)
    candles = [(1.1000, 1.1010, 1.0990, 1.1000, 100)] * 25
    if branch == "rejection":
        candles += [(1.1000, 1.1020, 1.0995, 1.1005, 300),
                    (1.1005, 1.1006, 1.0992, 1.0993, 100),
                    (1.0993, 1.0995, 1.0985, 1.0988, 100)]
    else:
        candles += [(1.1000, 1.1030, 1.0995, 1.1025, 300),
                    (1.1025, 1.1027, 1.1018, 1.1020, 100),
                    (1.1012, 1.1017, 1.1011, 1.1015, 100),
                    (1.1015, 1.1025, 1.1014, 1.1023, 100)]
    bars = [{"time": start + i * 3_600_000, "open": o, "high": h, "low": l, "close": c, "volume": v}
            for i, (o, h, l, c, v) in enumerate(candles)]
    if side < 0:
        bars = [{**b, "open": 2.2 - b["open"], "high": 2.2 - b["low"],
                 "low": 2.2 - b["high"], "close": 2.2 - b["close"]} for b in bars]
    return bars


def events_for(bars, branch, source="rolling20"):
    events, _ = levels.detect(bars, 60, "EURUSD")
    return [e for e in events if e["branch"] == branch and e["source"] == source]


class LevelAcceptanceTests(unittest.TestCase):
    def test_rejection_waits_for_structure_break(self):
        bars = fixture("rejection")
        self.assertFalse(events_for(bars[:26], "rejection"))
        events = events_for(bars, "rejection")
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]["origin_index"], events[0]["return_index"], events[0]["signal_index"]), (25, 25, 26))
        self.assertEqual(events[0]["prediction"], -1)
        self.assertTrue(events[0]["volume_confirmed"])

    def test_acceptance_waits_for_two_closes_and_retest(self):
        bars = fixture("acceptance")
        self.assertFalse(events_for(bars[:27], "acceptance"))
        event = events_for(bars, "acceptance")[0]
        self.assertEqual((event["origin_index"], event["acceptance_index"], event["signal_index"]), (25, 26, 27))
        self.assertEqual(event["prediction"], 1)

    def test_mirror_symmetry(self):
        for branch in ("rejection", "acceptance"):
            upper = events_for(fixture(branch, 1), branch)
            lower = events_for(fixture(branch, -1), branch)
            self.assertEqual(len(upper), len(lower))
            for a, b in zip(upper, lower):
                for key in ("source", "branch", "origin_index", "signal_index", "volume_confirmed"):
                    self.assertEqual(a[key], b[key])
                self.assertEqual(a["prediction"], -b["prediction"])

    def test_prefixes_never_rewrite_signals(self):
        for branch in ("rejection", "acceptance"):
            bars = fixture(branch)
            full, _ = levels.detect(bars, 60, "EURUSD")
            for end in range(len(bars) + 1):
                prefix, _ = levels.detect(bars[:end], 60, "EURUSD")
                self.assertEqual(prefix, [e for e in full if e["signal_index"] < end])

    def test_failed_acceptance_is_not_relabelled_as_rejection(self):
        bars = fixture("acceptance")
        bars[27].update(open=1.1010, high=1.1011, low=1.1000, close=1.1001)
        for _ in range(3):
            bars.append({"time": bars[-1]["time"] + 3_600_000, "open": 1.1001, "high": 1.1004,
                         "low": 1.0998, "close": 1.1000, "volume": 100})
        events, audit = levels.detect(bars, 60, "EURUSD")
        related = [a for a in audit if a["source"] == "rolling20" and a["origin_index"] == 25]
        self.assertEqual([a["status"] for a in related], ["accepted_without_retest"])
        self.assertFalse([e for e in events if e["source"] == "rolling20" and e["origin_index"] == 25])

    def test_gap_invalidates_open_episode(self):
        bars = fixture("acceptance")
        for bar in bars[26:]:
            bar["time"] += 3_600_000
        events, audit = levels.detect(bars, 60, "EURUSD")
        self.assertFalse([e for e in events if e["origin_index"] == 25])
        self.assertTrue(any(a["status"] == "gap" and a["origin_index"] == 25 for a in audit))

    def test_catalog_has_five_sources_both_routes_and_volume(self):
        catalog = levels.pattern_catalog()
        self.assertEqual(len(catalog), 40)
        self.assertEqual({s["source"] for s in catalog.values()}, set(levels.SOURCE_LABELS))
        self.assertEqual({s["branch"] for s in catalog.values()}, {"rejection", "acceptance"})
        self.assertTrue(all(s["fixed_relation"] == "CONTINUATION" for s in catalog.values()))

    def test_missing_volume_keeps_base_only(self):
        bars = fixture("rejection")
        for bar in bars:
            bar["volume"] = 0
        events, _ = levels.detect(bars, 60, "EURUSD")
        masks = levels.patterns_from_events(events, len(bars))
        self.assertTrue(masks["level_rolling20_upper_rejection_base"]["mask"].any())
        self.assertFalse(masks["level_rolling20_upper_rejection_volume"]["mask"].any())

    def test_previous_day_and_asia_levels_are_causal(self):
        bars = fixture("rejection")
        before, _ = levels.detect(bars, 60, "EURUSD")
        extended = bars + [{"time": bars[-1]["time"] + i * 3_600_000, "open": 1.1, "high": 2., "low": .5,
                            "close": 1.1, "volume": 100} for i in range(1, 5)]
        after, _ = levels.detect(extended, 60, "EURUSD")
        self.assertEqual(before, [e for e in after if e["signal_index"] < len(bars)])

    def test_mode_registered_visible_and_never_tradeable(self):
        self.assertIs(bridge.analysis_function_for("level_acceptance"), bridge.analyze_level_acceptance_symbol)
        forged = {"analysis_mode": "level_acceptance", "backtest_status": "valid", "backtest_strength": "confirmed",
                  "backtest_exit_mode": "fixed_tp", "strategy_schema_version": bridge.STRATEGY_SCHEMA_VERSION,
                  "backtest_signature": "filled", "backtest_sl_atr": 1, "backtest_tp_atr": 2}
        self.assertFalse(bridge.candidate_is_autotrade_eligible(forged))
        self.assertEqual(bridge.candidate_trades(forged, fixture(), {}), [])
        self.assertEqual(bridge.candidate_type_label(forged), "Возврат/принятие уровня без SL/TP")
        rows = [{"in_obs": 1, "validation_obs": 1, "out_obs": 0, "ev_validation_usd": -2}]
        self.assertEqual(bridge.filter_display_rows(rows, {"analysis_mode": "level_acceptance"}), rows)

    def test_real_handler_uses_next_open_and_fixed_direction(self):
        episode = fixture("acceptance")
        bars = []
        for _ in range(120):
            for bar in episode:
                bars.append({**bar, "time": episode[0]["time"] + len(bars) * 3_600_000})
        settings = {"margin_usd": 50, "leverage": 100, "split_in_sample": .6,
                    "local_horizon_min_bars": 1, "local_horizon_max_bars": 1}
        with patch.object(bridge, "SUPPRESS_PROGRESS", True):
            rows, summary = bridge.analyze_level_acceptance_symbol("EURUSD", "Synthetic", "H1", bars, settings)
        self.assertTrue(rows)
        self.assertIn("Возврат/принятие уровня v2", summary)
        self.assertTrue(all(r["analysis_mode"] == "level_acceptance" and r["backtest_sl_atr"] == "" for r in rows))
        accepted = [r for r in rows if r["pattern_key"] == "level_rolling20_upper_acceptance_base"]
        self.assertTrue(accepted)
        self.assertEqual(accepted[0]["direction"], "LONG")

    def test_research_selection_does_not_read_oldtest(self):
        good = {"gross_atr": .2, "net_atr": .15, "net2_atr": .1, "net_bps": 1.}
        bad = {"gross_atr": -20., "net_atr": -20., "net2_atr": -20., "net_bps": -20.}
        development = [{**good, "split": split} for split, count in enumerate((40, 25, 20)) for _ in range(count)]
        observations = {f"{tf}:{key}:h{h}": development + [{**good, "split": 3}]
                        for tf in study.calendar.TIMEFRAMES for key in levels.pattern_catalog()
                        for h in study.calendar.horizons(tf)}
        selected = study.development(observations)[1]
        changed = {key: values[:-1] + [{**bad, "split": 3}] for key, values in observations.items()}
        self.assertEqual(selected, study.development(changed)[1])


if __name__ == "__main__":
    unittest.main()
