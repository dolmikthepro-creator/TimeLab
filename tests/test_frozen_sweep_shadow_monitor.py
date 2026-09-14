from __future__ import annotations

import unittest

from research import frozen_sweep_shadow_monitor as shadow
from research import institutional_sweep_v2_test as study


class FrozenSweepShadowMonitorTests(unittest.TestCase):
    @staticmethod
    def spec() -> dict:
        return {
            "strategy": "sweep_improvement_v3_parallel_shadow",
            "monitor_start": "2026-09-04",
            "target_confirmed_per_candidate": 50,
            "source_strategy": "institutional_sweep_v2_h1_reversal",
            "source_monitor_start": "2026-09-02",
            "source_frozen_spec_sha256": "base-hash",
            "entry_mode": "h1_reversal",
            "horizons_market_hours": [6, 12, 24, 48],
            "decision_rule": "frozen",
            "candidates": [
                {
                    "name": "atr_normal_le120",
                    "label": "ATR",
                    "feature": "atr_ratio100",
                    "min_inclusive": None,
                    "max_inclusive": 1.2,
                },
                {
                    "name": "trend_extension_0_2",
                    "label": "Trend",
                    "feature": "trend_extension",
                    "min_inclusive": 0.0,
                    "max_inclusive": 2.0,
                },
            ],
        }

    @staticmethod
    def signal(day: str, **updates) -> dict:
        row = {
            "signal_id": f"EURUSD:{day}:LOWER",
            "symbol": "EURUSD",
            "signal_date": day,
            "signal_time_ms": study.parse_day(day),
            "predicted_direction": "LONG",
            "status": "confirmed_observing",
            "atr_ratio100": 1.2,
            "trend_extension": 0.0,
        }
        row.update(updates)
        return row

    def test_candidate_thresholds_are_inclusive(self):
        spec = self.spec()
        atr_pass, _, _ = shadow.evaluate_candidate(
            self.signal("2026-09-04", atr_ratio100=1.2), spec["candidates"][0]
        )
        trend_low, _, _ = shadow.evaluate_candidate(
            self.signal("2026-09-04", trend_extension=0.0), spec["candidates"][1]
        )
        trend_high, _, _ = shadow.evaluate_candidate(
            self.signal("2026-09-04", trend_extension=2.0), spec["candidates"][1]
        )
        self.assertTrue(atr_pass)
        self.assertTrue(trend_low)
        self.assertTrue(trend_high)

    def test_missing_feature_is_audited_as_rejection(self):
        signal = self.signal("2026-09-04")
        signal.pop("atr_ratio100")
        passed, reason, value = shadow.evaluate_candidate(signal, self.spec()["candidates"][0])
        self.assertFalse(passed)
        self.assertEqual(reason, "missing_atr_ratio100")
        self.assertIsNone(value)

    def test_composite_upper_sweep_candidate_requires_all_conditions(self):
        candidate = {
            "name": "atrtrend_upper_sweep",
            "conditions": [
                {"feature": "atr_ratio100", "max_inclusive": 1.2},
                {"feature": "trend_extension", "min_inclusive": 0.0, "max_inclusive": 2.0},
                {"feature": "sweep", "equals": "UPPER"},
            ],
        }
        passed, reason, values = shadow.evaluate_candidate(
            {"atr_ratio100": 1.1, "trend_extension": 1.5, "sweep": "UPPER"}, candidate
        )
        self.assertTrue(passed)
        self.assertEqual(reason, "passed")
        self.assertIn("sweep=UPPER", str(values))
        rejected, reason, _ = shadow.evaluate_candidate(
            {"atr_ratio100": 1.1, "trend_extension": 1.5, "sweep": "LOWER"}, candidate
        )
        self.assertFalse(rejected)
        self.assertEqual(reason, "sweep_not_equal")

    def test_v5_close_quality_condition_waits_for_confirmed_feature(self):
        candidate = {
            "name": "h1_close_quality_060",
            "conditions": [
                {"feature": "atr_ratio100", "max_inclusive": 1.2},
                {"feature": "trend_extension", "min_inclusive": 0.0, "max_inclusive": 2.0},
                {"feature": "sweep", "equals": "UPPER"},
                {"feature": "h1_close_quality", "min_inclusive": 0.60},
            ],
        }
        pending, reason, _ = shadow.evaluate_candidate(
            {"atr_ratio100": 1.1, "trend_extension": 1.5, "sweep": "UPPER"}, candidate
        )
        passed, _, _ = shadow.evaluate_candidate(
            {
                "atr_ratio100": 1.1,
                "trend_extension": 1.5,
                "sweep": "UPPER",
                "h1_close_quality": 0.60,
            },
            candidate,
        )
        self.assertFalse(pending)
        self.assertEqual(reason, "missing_h1_close_quality")
        self.assertTrue(passed)

    def test_pre_freeze_signal_is_never_backfilled(self):
        rows = shadow.build_audit_rows(
            [self.signal("2026-09-03"), self.signal("2026-09-04")], self.spec()
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["signal_date"] for row in rows}, {"2026-09-04"})

    def test_only_qualified_h1_reversal_excursions_are_copied(self):
        audit = shadow.build_audit_rows([self.signal("2026-09-04")], self.spec())
        source_rows = [
            {
                "signal_id": "EURUSD:2026-09-04:LOWER",
                "symbol": "EURUSD",
                "signal_date": "2026-09-04",
                "entry_mode": "h1_reversal",
                "horizon_market_hours": 24,
                "complete": 1,
            },
            {
                "signal_id": "EURUSD:2026-09-04:LOWER",
                "symbol": "EURUSD",
                "signal_date": "2026-09-04",
                "entry_mode": "baseline_next_h1",
                "horizon_market_hours": 24,
                "complete": 1,
            },
        ]
        rows = shadow.build_excursion_rows(source_rows, audit, self.spec())
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["candidate"] for row in rows}, {
            "atr_normal_le120", "trend_extension_0_2"
        })
        self.assertTrue(all(row["entry_mode"] == "h1_reversal" for row in rows))

    def test_summary_ignores_incomplete_horizon(self):
        spec = self.spec()
        audit = shadow.build_audit_rows([self.signal("2026-09-04")], spec)
        excursions = [
            {
                "candidate": "atr_normal_le120",
                "signal_id": "EURUSD:2026-09-04:LOWER",
                "horizon_market_hours": 24,
                "complete": 1,
                "close_move_atr": 0.4,
                "close_net_atr": 0.38,
                "mfe_atr": 0.7,
                "mae_atr": 0.2,
            },
            {
                "candidate": "atr_normal_le120",
                "signal_id": "EURUSD:2026-09-04:LOWER",
                "horizon_market_hours": 48,
                "complete": 0,
            },
        ]
        summaries = shadow.summarize(audit, excursions, spec)
        row24 = next(
            row for row in summaries
            if row["candidate"] == "atr_normal_le120" and row["horizon_market_hours"] == 24
        )
        row48 = next(
            row for row in summaries
            if row["candidate"] == "atr_normal_le120" and row["horizon_market_hours"] == 48
        )
        self.assertEqual(row24["complete_events"], 1)
        self.assertEqual(row24["direction_hit_pct"], 100.0)
        self.assertEqual(row48["complete_events"], 0)

    def test_source_monitor_must_have_same_as_of(self):
        base_state = {
            "strategy": "institutional_sweep_v2_h1_reversal",
            "monitor_start": "2026-09-02",
            "frozen_spec_sha256": "base-hash",
            "parameters_locked": True,
            "autotrade_enabled": False,
            "as_of_exclusive": "2026-09-05",
        }
        with self.assertRaisesRegex(ValueError, "same as-of"):
            shadow.validate_source_state(base_state, self.spec(), "2026-09-04")


if __name__ == "__main__":
    unittest.main()
