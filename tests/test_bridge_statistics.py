import csv
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from bridge import mt5_time_pattern_bridge as bridge


class StatisticsTests(unittest.TestCase):
    def test_sparse_intraday_days_are_excluded_from_splits(self):
        day_bars = {
            "2026-01-05": {0: object()},
            "2026-01-06": {minute: object() for minute in range(120, 1380, 60)},
        }
        self.assertEqual(bridge.sufficiently_complete_intraday_days(day_bars, 60), ["2026-01-06"])

    def test_direction_uses_train_ev_not_majority_vote(self):
        self.assertEqual(bridge.select_train_direction([0.03, -0.001, -0.001]), "LONG")
        self.assertEqual(bridge.select_train_direction([-0.03, 0.001, 0.001]), "SHORT")

    def test_pattern_search_mode_is_registered_without_sl_tp_optimizer(self):
        self.assertIs(bridge.analysis_function_for("pattern_search"), bridge.analyze_pattern_symbol)
        candidate = {
            "analysis_mode": "pattern_search",
            "backtest_status": "manual_sl_tp",
            "backtest_strength": "research_only",
        }
        self.assertFalse(bridge.candidate_is_autotrade_eligible(candidate))

    def test_pattern_search_hit_rate_is_directional_not_cost_adjusted(self):
        metrics = bridge.pattern_direction_metrics([0.00001, -0.00001, 0.00002], 5000.0, 1.0)
        self.assertAlmostEqual(metrics["rate"], 200.0 / 3.0)
        self.assertLess(metrics["ev"], 0.0)

    def test_pattern_search_wick_uses_direction_away_from_tail(self):
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)

        def bars_with_signal(signal):
            bars = []
            for index in range(25):
                bars.append({
                    "time": start + index * 60 * 60 * 1000,
                    "open": 1.000,
                    "high": 1.006,
                    "low": 0.994,
                    "close": 1.001,
                    "volume": 100.0,
                })
            bars[-1].update(signal)
            return bars

        _, lower = bridge.pattern_search_masks(bars_with_signal({
            "open": 1.000, "high": 1.010, "low": 0.950, "close": 1.008,
        }), 60)
        self.assertTrue(lower["lower_wick_close75"]["mask"][-1])
        self.assertEqual(lower["lower_wick_close75"]["event_sign"][-1], 1.0)

        _, upper = bridge.pattern_search_masks(bars_with_signal({
            "open": 1.000, "high": 1.050, "low": 0.990, "close": 0.992,
        }), 60)
        self.assertTrue(upper["upper_wick_close25"]["mask"][-1])
        self.assertEqual(upper["upper_wick_close25"]["event_sign"][-1], -1.0)

    def test_pattern_search_detects_late_h1_run_exhaustion_only_on_h1(self):
        start = int(datetime(2025, 12, 31, 21, tzinfo=timezone.utc).timestamp() * 1000)
        bars = []
        for index in range(25):
            bars.append({
                "time": start + index * 60 * 60 * 1000,
                "open": 1.0000,
                "high": 1.0010,
                "low": 0.9990,
                "close": 1.0002,
                "volume": 100.0,
            })
        bars[-3].update({"open": 1.0000, "high": 1.0012, "low": 0.9999, "close": 1.0010})
        bars[-2].update({"open": 1.0010, "high": 1.0022, "low": 1.0009, "close": 1.0020})
        bars[-1].update({"open": 1.0020, "high": 1.0051, "low": 1.0019, "close": 1.0050})

        _, hourly = bridge.pattern_search_masks(bars, 60)
        self.assertTrue(hourly["late_h1_run_exhaustion"]["mask"][-1])
        self.assertEqual(hourly["late_h1_run_exhaustion"]["event_sign"][-1], 1.0)
        self.assertEqual(hourly["late_h1_run_exhaustion"]["fixed_relation"], "REVERSAL")
        self.assertEqual(hourly["late_h1_run_exhaustion"]["fixed_horizon"], 1)

        _, half_hour = bridge.pattern_search_masks(bars, 30)
        self.assertFalse(half_hour["late_h1_run_exhaustion"]["mask"][-1])

    def test_pattern_search_display_keeps_negative_validation_for_diagnosis(self):
        settings = {
            "analysis_mode": "pattern_search",
            "min_observations": 20,
            "require_nonnegative_ev": True,
            "min_display_trades_each_sample": 150,
        }
        row = {
            "analysis_mode": "pattern_search",
            "ev_in_usd": 1.0,
            "ev_validation_usd": -0.5,
            "in_obs": 30,
            "validation_obs": 20,
        }
        self.assertEqual(bridge.filter_display_rows([row], settings), [row])

    def test_chronological_split_has_three_non_overlapping_parts(self):
        days = [f"2026-01-{day:02d}" for day in range(1, 11)]
        train, validation, test, bounds = bridge.chronological_day_split(days, {"split_in_sample": 0.6})
        self.assertEqual((len(train), len(validation), len(test)), (6, 2, 2))
        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)
        self.assertEqual(bounds, (6, 8))

    def test_display_gate_does_not_select_on_final_test(self):
        settings = {"require_nonnegative_ev": True, "min_display_trades_each_sample": 10}
        row = {
            "ev_in_usd": 1.0,
            "ev_validation_usd": 0.5,
            "ev_oos_usd": -100.0,
            "in_obs": 6,
            "validation_obs": 4,
            "out_obs": 100,
        }
        self.assertTrue(bridge.row_passes_display_gate(row, settings))
        row["ev_validation_usd"] = -0.01
        self.assertFalse(bridge.row_passes_display_gate(row, settings))

    def test_result_limit_keeps_each_symbol_timeframe_group(self):
        rows = []
        for symbol, timeframe, base_score in (("XAUUSD", "H1", 100), ("GBPUSD", "M15", 10)):
            for offset in range(4):
                rows.append({
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "score": base_score - offset,
                    "validation_rate": 60,
                    "validation_obs": 100,
                    "ev_validation_usd": 1,
                })
        selected = bridge.select_balanced_result_rows(rows, 4)
        self.assertEqual(len(selected), 4)
        self.assertTrue(any(row["symbol"] == "XAUUSD" for row in selected))
        self.assertTrue(any(row["symbol"] == "GBPUSD" for row in selected))

    def test_same_bar_sl_and_tp_is_marked_ambiguous_and_uses_stop(self):
        bars = [{"open": 100.0, "high": 103.0, "low": 97.0, "close": 101.0}]
        pnl, ambiguous = bridge.simulate_sl_tp_trade(
            bars, 0, 0, "LONG", 1.0, 1.0, 2.0, 1000.0, 0.0
        )
        self.assertTrue(ambiguous)
        self.assertAlmostEqual(pnl, -20.0)

    def test_gap_through_stop_uses_worse_bar_open(self):
        bars = [
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
            {"open": 95.0, "high": 96.0, "low": 94.0, "close": 95.0},
        ]
        pnl, ambiguous = bridge.simulate_sl_tp_trade(
            bars, 0, 1, "LONG", 1.0, 10.0, 2.0, 1000.0, 0.0
        )
        self.assertFalse(ambiguous)
        self.assertAlmostEqual(pnl, -50.0)

    def test_atr_trailing_uses_completed_bar_only(self):
        bars = [
            {"open": 100.0, "high": 110.0, "low": 99.0, "close": 109.0},
            {"open": 107.0, "high": 108.0, "low": 106.0, "close": 107.0},
        ]
        pnl, ambiguous, raw_return, exit_idx = bridge.simulate_atr_trailing_trade_outcome(
            bars, 0, 1, "LONG", 5.0, 2.0, 1.0, 1000.0, 0.0
        )
        self.assertFalse(ambiguous)
        self.assertEqual(exit_idx, 1)
        self.assertAlmostEqual(raw_return, 0.07)
        self.assertAlmostEqual(pnl, 70.0)

    def test_atr_for_entry_uses_only_previous_closed_bar(self):
        values = [1.0, 2.0, 999.0]
        self.assertEqual(bridge.atr_before_entry(values, 2), 2.0)
        self.assertIsNone(bridge.atr_before_entry(values, 0))

    def test_processed_signal_journal_is_persistent(self):
        candidate = {"symbol": "EURUSD", "timeframe": "H1", "window": "test"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signals.csv"
            key = bridge.live_signal_key(candidate, 123456)
            bridge.append_processed_signal(path, key, candidate, 123456, 42)
            self.assertIn(key, bridge.read_processed_signals(path))
            metadata = bridge.read_processed_signal_metadata(path)
            self.assertIn(bridge.candidate_comment(candidate), metadata)
            self.assertEqual(int(metadata[bridge.candidate_comment(candidate)]["holding_minutes"]), 60)
            self.assertEqual(int(metadata[bridge.candidate_comment(candidate)]["exit_time_ms"]), 123456 + 3600000)

    def test_portfolio_backtest_enforces_one_position_per_symbol(self):
        settings = {
            "backtest_starting_equity_usd": 10000.0,
            "risk_per_trade_pct": 1.0,
            "max_total_risk_pct": 2.0,
            "max_daily_loss_pct": 2.0,
            "max_open_positions": 5,
            "max_positions_per_symbol": 1,
        }
        events = [
            {
                "entry_time_ms": 1000,
                "exit_time_ms": 5000,
                "symbol": "GBPUSD",
                "timeframe": "H1",
                "candidate": "best",
                "direction": "LONG",
                "r_multiple": 1.0,
                "validation_avg_r": 0.5,
            },
            {
                "entry_time_ms": 1000,
                "exit_time_ms": 4000,
                "symbol": "GBPUSD",
                "timeframe": "M15",
                "candidate": "weaker",
                "direction": "LONG",
                "r_multiple": 10.0,
                "validation_avg_r": 0.1,
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "basket.csv"
            _, _, summary = bridge.write_portfolio_backtest(output, events, settings)
        self.assertEqual(summary["trades"], 1)
        self.assertEqual(summary["net_profit_usd"], 100.0)
        self.assertEqual(summary["rejected_symbol_or_position_limit"], 1)

    def test_r_confidence_interval_exposes_unconfirmed_edge(self):
        low, high = bridge.mean_confidence_interval([1.0, -1.0, 1.0, -1.0])
        self.assertLess(low, 0.0)
        self.assertGreater(high, 0.0)

    def test_period_simulation_purges_trade_crossing_split_boundary(self):
        bars = [
            {"time": int(datetime(2026, 1, 1, 23, tzinfo=timezone.utc).timestamp() * 1000), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
            {"time": int(datetime(2026, 1, 2, tzinfo=timezone.utc).timestamp() * 1000), "open": 100.0, "high": 101.0, "low": 99.0, "close": 101.0},
        ]
        pnls, rs, _, _ = bridge.simulate_candidate_period_details(
            [(0, 1)], bars, [1.0, 1.0], {"2026-01-01"}, "LONG", 1.0, 1.0, 1000.0, 0.0
        )
        self.assertEqual(pnls, [])
        self.assertEqual(rs, [])

    def test_effective_count_removes_overlapping_planned_trades(self):
        outcomes = [
            {"entry_idx": 1, "exit_idx": 2, "planned_exit_idx": 4},
            {"entry_idx": 2, "exit_idx": 3, "planned_exit_idx": 5},
            {"entry_idx": 5, "exit_idx": 6, "planned_exit_idx": 7},
        ]
        self.assertEqual(bridge.effective_nonoverlapping_count(outcomes), 2)

    def test_pretest_duplicate_detection_keeps_stronger_validation_candidate(self):
        candidates = [
            {
                "symbol": "USDJPY", "timeframe": "H4", "direction": "LONG",
                "ev_in_usd": 1.0, "ev_validation_usd": 1.0, "validation_obs": 100,
            },
            {
                "symbol": "USDJPY", "timeframe": "H4", "direction": "LONG",
                "ev_in_usd": 2.0, "ev_validation_usd": 2.0, "validation_obs": 100,
            },
        ]
        duplicates = bridge.pretest_duplicate_map(
            candidates, [{1, 2, 3, 4}, {1, 2, 3, 4}], 0.80, 0.95
        )
        self.assertEqual(duplicates[0][0], 1)
        self.assertNotIn(1, duplicates)

    def test_pretest_duplicate_score_ignores_final_test(self):
        candidate = {
            "ev_in_usd": 2.0,
            "ev_validation_usd": 1.0,
            "validation_obs": 25,
            "ev_oos_usd": -1000.0,
            "backtest_test_avg_r": -1000.0,
        }
        self.assertEqual(bridge.pretest_candidate_score(candidate), 5.0)

    def test_block_bootstrap_is_deterministic(self):
        first = bridge.block_bootstrap_mean_ci([1.0, -1.0, 1.0, -1.0], 2, 500, 42)
        second = bridge.block_bootstrap_mean_ci([1.0, -1.0, 1.0, -1.0], 2, 500, 42)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], 0.0)
        self.assertGreaterEqual(first[1], 0.0)

    def test_robust_grid_ignores_isolated_peak(self):
        grid = [1.0, 2.0, 3.0]
        results = {}
        for sl in grid:
            for tp in grid:
                avg_r = 0.2
                if (sl, tp) == (1.0, 1.0):
                    avg_r = 10.0
                elif (sl, tp) in {(1.0, 2.0), (2.0, 1.0)}:
                    avg_r = -1.0
                results[(sl, tp)] = {"sl": sl, "tp": tp, "avg_r": avg_r, "win_rate": 50.0}
        best = bridge.select_robust_grid_result(results, grid)
        self.assertEqual((best["sl"], best["tp"]), (3.0, 3.0))
        self.assertAlmostEqual(best["plateau_avg_r"], 0.2)

    def test_portfolio_uses_common_oos_calendar(self):
        settings = {
            "backtest_starting_equity_usd": 10000.0,
            "risk_per_trade_pct": 1.0,
            "max_total_risk_pct": 2.0,
            "max_daily_loss_pct": 2.0,
            "max_open_positions": 5,
            "max_positions_per_symbol": 1,
        }
        base = {
            "symbol": "BTCUSD",
            "timeframe": "H1",
            "candidate": "test",
            "direction": "LONG",
            "r_multiple": 1.0,
            "validation_avg_r": 1.0,
            "test_period_end_ms": 10000,
        }
        events = [
            {**base, "entry_time_ms": 2000, "exit_time_ms": 3000, "test_period_start_ms": 1000},
            {**base, "entry_time_ms": 6000, "exit_time_ms": 7000, "test_period_start_ms": 5000},
        ]
        with tempfile.TemporaryDirectory() as directory:
            _, _, summary = bridge.write_portfolio_backtest(Path(directory) / "basket.csv", events, settings)
        self.assertEqual(summary["trades"], 1)

    def test_candidate_backtest_uses_original_split_boundaries(self):
        bars = []
        for day in range(1, 11):
            bars.append({
                "time": int(datetime(2026, 1, day, tzinfo=timezone.utc).timestamp() * 1000),
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
            })
        candidate = {"split_train_last_day": "2026-01-06", "split_validation_last_day": "2026-01-08"}
        train, validation, test = bridge.candidate_day_split(candidate, bars, {"split_in_sample": 0.5})
        self.assertEqual((len(train), len(validation), len(test)), (6, 2, 2))

    def test_stale_backtest_values_are_cleared(self):
        candidate = {"backtest_sl_atr": 2.0, "backtest_tp_atr": 3.0, "backtest_signature": "old"}
        bridge.clear_candidate_backtest(candidate)
        self.assertNotIn("backtest_sl_atr", candidate)
        self.assertNotIn("backtest_signature", candidate)
        self.assertEqual(candidate["backtest_status"], "stale")
        self.assertEqual(candidate["strategy_schema_version"], bridge.STRATEGY_SCHEMA_VERSION)

    def test_risk_volume_never_rounds_up_to_broker_minimum(self):
        info = SimpleNamespace(volume_min=0.01, volume_max=100.0, volume_step=0.01)
        self.assertIsNone(bridge.round_volume_down_or_none(0.009, info))
        self.assertEqual(bridge.round_volume_down_or_none(0.019, info), 0.01)

    def test_candidate_horizon_is_converted_to_minutes(self):
        candidate = {"analysis_mode": "local_nbar", "timeframe": "H4", "horizon_bars": 3}
        self.assertEqual(bridge.candidate_holding_minutes(candidate), 720)

    def test_signal_priority_accounts_for_capital_holding_time(self):
        fast = {
            "analysis_mode": "local_nbar",
            "timeframe": "H1",
            "horizon_bars": 1,
            "backtest_validation_avg_r": 0.10,
            "backtest_validation_positive_folds_pct": 100,
            "backtest_walk_forward_positive_pct": 100,
            "backtest_parameter_plateau_positive_pct": 100,
        }
        slow = {
            "analysis_mode": "local_nbar",
            "timeframe": "D1",
            "horizon_bars": 8,
            "backtest_validation_avg_r": 0.50,
            "backtest_validation_positive_folds_pct": 100,
            "backtest_walk_forward_positive_pct": 100,
            "backtest_parameter_plateau_positive_pct": 100,
        }
        self.assertGreater(bridge.candidate_priority_score(fast), bridge.candidate_priority_score(slow))

    def test_cache_manifest_records_complete_history(self):
        bars = [{"time": 1000, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bridge.write_mt5_cache_manifest(root, "EURUSD", "H1", bars, True)
            self.assertTrue(bridge.mt5_cache_is_complete(root, "EURUSD", "H1"))

    def test_autotrade_guard_rejects_real_ic_markets_account(self):
        original = bridge.mt5
        fake = SimpleNamespace(
            ACCOUNT_TRADE_MODE_DEMO=0,
            account_info=lambda: SimpleNamespace(
                server="ICMarketsSC-Live", company="IC Markets", trade_mode=2, trade_allowed=True
            ),
            terminal_info=lambda: SimpleNamespace(trade_allowed=True),
            last_error=lambda: (0, "ok"),
        )
        try:
            bridge.mt5 = fake
            allowed, message = bridge.demo_ic_markets_guard()
        finally:
            bridge.mt5 = original
        self.assertFalse(allowed)
        self.assertIn("DEMO", message)

    def test_autotrade_rejects_unconfirmed_candidate(self):
        candidate = {
            "backtest_status": "valid",
            "backtest_strength": "unconfirmed",
            "strategy_schema_version": bridge.STRATEGY_SCHEMA_VERSION,
            "backtest_signature": "signature",
            "backtest_sl_atr": 1.0,
            "backtest_tp_atr": 2.0,
        }
        self.assertFalse(bridge.candidate_is_autotrade_eligible(candidate))
        candidate["backtest_strength"] = "confirmed"
        self.assertTrue(bridge.candidate_is_autotrade_eligible(candidate))
        candidate["backtest_exit_mode"] = "atr_trailing"
        self.assertFalse(bridge.candidate_is_autotrade_eligible(candidate))

    def test_level_pivot_is_available_only_after_right_bars_close(self):
        bars = [
            {"time": i * 60000, "open": 8.0, "high": high, "low": low, "close": 8.0}
            for i, (high, low) in enumerate(((10, 8), (9, 7), (8, 5), (9, 6), (10, 7), (11, 8), (12, 9)))
        ]
        pivots = bridge.build_confirmed_level_pivots(
            bars, "M1", {"level_swing_bars": 2, "level_zone_atr_mult": 0.25}
        )
        support = next(pivot for pivot in pivots if pivot["side"] == "support" and pivot["price"] == 5.0)
        self.assertEqual(support["available_time"], bars[5]["time"])

    def test_level_pivots_are_clustered_by_side(self):
        zones = []
        next_id = bridge.merge_level_pivot(
            zones,
            {"side": "support", "price": 100.0, "half_width": 0.2, "atr": 1.0, "available_time": 1000},
            0.35,
            1,
        )
        next_id = bridge.merge_level_pivot(
            zones,
            {"side": "support", "price": 100.1, "half_width": 0.2, "atr": 1.0, "available_time": 2000},
            0.35,
            next_id,
        )
        next_id = bridge.merge_level_pivot(
            zones,
            {"side": "resistance", "price": 100.1, "half_width": 0.2, "atr": 1.0, "available_time": 3000},
            0.35,
            next_id,
        )
        self.assertEqual(len(zones), 2)
        self.assertEqual(zones[0]["pivot_count"], 2)
        self.assertEqual(next_id, 3)

    def test_level_signal_classification_is_mutually_exclusive(self):
        support = {"side": "support", "low": 99.0, "high": 101.0, "price": 100.0}
        breakdown = bridge.classify_level_confirmation(
            {"open": 100.0, "high": 101.0, "low": 98.0, "close": 98.5}, support
        )
        false_break = bridge.classify_level_confirmation(
            {"open": 100.0, "high": 101.0, "low": 98.0, "close": 100.0}, support
        )
        self.assertEqual(breakdown[0], "breakdown")
        self.assertEqual(false_break[0], "falsebreak")

    def test_broken_level_flips_role_once_then_deactivates(self):
        level = {
            "side": "support", "active": True, "role_key": "original", "role_flips": 0,
            "touch_count": 2, "reaction_count": 1, "last_evidence_time": 0,
        }
        bridge.apply_level_break_transition(level, "breakdown", 1000, 2000, 1)
        self.assertTrue(level["active"])
        self.assertEqual(level["side"], "resistance")
        self.assertEqual(level["role_key"], "flipped")
        self.assertEqual(level["next_active_time"], 2000)
        bridge.apply_level_break_transition(level, "breakout", 3000, 4000, 1)
        self.assertFalse(level["active"])

    def test_level_touch_requires_price_to_leave_before_repeat_signal(self):
        level = {
            "side": "support", "active": True, "next_active_time": 0,
            "price": 100.0, "low": 99.0, "high": 101.0, "half_width": 1.0,
            "pivot_count": 1, "reaction_count": 0, "engaged": False,
        }
        touch = {"open": 101.0, "high": 101.5, "low": 100.0, "close": 100.5}
        self.assertIs(bridge.select_touched_level([level], "support", touch, 1000), level)
        bridge.apply_level_break_transition(level, "touch", 1000, 2000, 1)
        self.assertIsNone(bridge.select_touched_level([level], "support", touch, 2000))
        bridge.rearm_level_zones([level], {"open": 103.0, "high": 104.0, "low": 103.0, "close": 103.5})
        self.assertIs(bridge.select_touched_level([level], "support", touch, 3000), level)

    def test_legacy_level_candidates_are_disabled(self):
        self.assertIsNone(bridge.parse_level_pattern_key("level:H1:support:touch:all"))
        self.assertEqual(
            bridge.parse_level_pattern_key("level2:H1:support:touch:all:original"),
            ("H1", "support", "touch", "all", "original"),
        )
        self.assertEqual(bridge.candidate_trades({"analysis_mode": "level_rebound"}, [], {}), [])

    def test_latest_level_signal_uses_same_v2_pattern_as_analysis(self):
        start_ms = int(datetime(2026, 1, 1, 2, tzinfo=timezone.utc).timestamp() * 1000)
        bars = [
            {
                "time": start_ms + index * 3600000,
                "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
            }
            for index in range(60)
        ]
        bars[8]["low"] = 98.0
        bars[9]["low"] = 97.0
        bars[10]["low"] = 95.0
        bars[11]["low"] = 97.0
        bars[12]["low"] = 98.0
        bars[58].update({"open": 100.0, "high": 101.0, "low": 95.0, "close": 100.0})
        settings = {
            "level_timeframe": "H1", "level_swing_bars": 2,
            "level_zone_atr_mult": 0.25, "level_cluster_atr_mult": 0.35,
            "level_max_age_bars": 2000, "level_max_role_flips": 1,
            "local_horizon_bars": 1,
        }
        events, _, _ = bridge.level_trade_events(
            bars, "H1", settings, horizon_values=[1], latest_signal_only=True
        )
        event = next(item for item in events if item["entry_idx"] == 59)
        candidate = {
            "analysis_mode": "level_structure", "timeframe": "H1",
            "pattern_key": event["pattern_key"], "feature_suffix": event["feature_suffix"],
            "horizon_bars": 1,
        }
        self.assertEqual(bridge.latest_level_signal(candidate, bars, settings), (True, 59))

    def test_cross_asset_signal_enters_only_after_leader_bar_closes(self):
        start_ms = int(datetime(2026, 1, 1, 2, tzinfo=timezone.utc).timestamp() * 1000)
        step_ms = 5 * 60 * 1000
        leader = [
            {
                "time": start_ms + index * step_ms,
                "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
            }
            for index in range(30)
        ]
        target = [dict(bar) for bar in leader]
        leader[24].update({"open": 100.0, "high": 103.0, "low": 100.0, "close": 103.0})
        candidate = {
            "analysis_mode": "cross_asset_lead_lag",
            "timeframe": "M5",
            "direction": "LONG",
            "leader_symbol": "EURUSD",
            "leader_lookback_bars": 1,
            "leader_threshold_atr": 0.5,
            "lead_lag_delay_bars": 0,
            "horizon_bars": 1,
        }
        trades = bridge.cross_asset_candidate_trades(candidate, target, leader, {})
        self.assertEqual(trades, [(25, 25)])
        self.assertEqual(bridge.latest_cross_asset_signal(candidate, target[:26], leader[:26], {}), (True, 25))

    def test_cross_asset_delay_and_leader_are_part_of_identity(self):
        base = {
            "analysis_mode": "cross_asset_lead_lag",
            "symbol": "GBPUSD",
            "timeframe": "M5",
            "direction": "LONG",
            "leader_symbol": "EURUSD",
            "leader_lookback_bars": 1,
            "leader_threshold_atr": 0.5,
            "lead_lag_delay_bars": 2,
            "horizon_bars": 1,
        }
        changed = dict(base)
        changed["leader_symbol"] = "USDJPY"
        self.assertNotEqual(bridge.candidate_identity(base), bridge.candidate_identity(changed))

    def test_weekday_time_candidate_uses_only_selected_weekday(self):
        monday = int(datetime(2026, 1, 5, 2, tzinfo=timezone.utc).timestamp() * 1000)
        friday = int(datetime(2026, 1, 9, 2, tzinfo=timezone.utc).timestamp() * 1000)
        bars = []
        for start in (monday, friday):
            for hour in range(12):
                bars.append({
                    "time": start + hour * 60 * 60 * 1000,
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                })
        candidate = {
            "analysis_mode": "weekday_time_windows",
            "timeframe": "H1",
            "weekday": 4,
            "start_minute": 180,
            "duration_minutes": 11 * 60,
        }
        self.assertEqual(bridge.weekday_time_candidate_trades(candidate, bars, {}), [(13, 23)])
        self.assertEqual(bridge.latest_weekday_time_signal(candidate, bars, {}), (False, None))

        friday_live = bars[12:]
        self.assertEqual(bridge.latest_weekday_time_signal(candidate, friday_live[:2], {}), (True, 1))

    def test_weekday_is_part_of_candidate_identity(self):
        base = {
            "analysis_mode": "weekday_time_windows",
            "symbol": "XAUUSD",
            "timeframe": "H1",
            "weekday": 4,
            "start_minute": 120,
            "duration_minutes": 660,
        }
        changed = dict(base, weekday=3)
        self.assertNotEqual(bridge.candidate_identity(base), bridge.candidate_identity(changed))

    def test_frozen_replication_reports_missing_cache_without_optimizing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings_path = root / "settings.json"
            basket_path = root / "basket.json"
            output_path = root / "replication.csv"
            bridge.atomic_write_json(settings_path, {
                "symbols": ["EURUSD"],
                "timeframe": "H1",
                "margin_usd": 50,
                "leverage": 100,
            })
            bridge.atomic_write_json(basket_path, {"candidates": [{
                "replication_id": "frozen",
                "symbol": "EURUSD",
                "timeframe": "H1",
                "direction": "SHORT",
                "analysis_mode": "local_nbar",
                "pattern_key": "squeeze_15",
                "feature_suffix": "base",
                "horizon_bars": 13,
                "backtest_exit_mode": "fixed_tp",
                "backtest_sl_atr": 5.0,
                "backtest_tp_atr": 2.0,
            }]})

            code = bridge.replicate_frozen_basket(
                settings_path,
                basket_path,
                root / "empty_cache",
                output_path,
                "2011-01-01",
                "2024-08-04",
            )

            self.assertEqual(code, 2)
            with output_path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f, delimiter=";"))
            self.assertEqual(rows[0]["replicated"], "no_data")


if __name__ == "__main__":
    unittest.main()
