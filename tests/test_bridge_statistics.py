import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from bridge import mt5_time_pattern_bridge as bridge


class StatisticsTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
