from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from bridge import mt5_time_pattern_bridge as bridge


GRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def day_set(start: str, end: str, bars: list[dict]) -> set[str]:
    return {
        bridge.bar_day_minute(bar)[0]
        for bar in bars
        if start <= bridge.bar_day_minute(bar)[0] <= end
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--basket", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    candidates = bridge.read_basket(Path(args.basket))
    cache_root = Path(args.cache_root)
    notional = 5000.0
    settings = {
        "commission_per_lot_usd": 7.0,
        "lot_notional_usd": 100000.0,
        "backtest_spread_bps": 0.8,
        "backtest_slippage_bps": 0.2,
        "split_in_sample": 0.60,
    }
    cost = bridge.estimated_round_trip_cost(settings, notional)
    rows: list[dict] = []
    for candidate in candidates:
        symbol = str(candidate["symbol"])
        timeframe = str(candidate["timeframe"])
        bars = bridge.read_mt5_cache(cache_root, symbol, timeframe)
        bars = [bar for bar in bars if bridge.bar_day_minute(bar)[0] <= "2021-12-31"]
        trades = bridge.candidate_trades(candidate, bars, settings)
        atr_values = bridge.compute_atr_price_values(bars, bridge.TF_MINUTES[timeframe])
        development_days = day_set("2011-01-01", "2017-12-31", bars)
        validation_days = day_set("2018-01-01", "2019-12-31", bars)
        internal_test_days = day_set("2020-01-01", "2021-12-31", bars)

        for exit_mode in ("fixed_tp", "atr_trailing"):
            best = bridge.optimize_robust_sl_tp(
                trades, bars, atr_values, development_days, candidate["direction"],
                GRID, notional, cost, exit_mode,
            )
            if best is None:
                continue
            val_pnls, val_rs, _, _ = bridge.simulate_candidate_period_details(
                trades, bars, atr_values, validation_days, candidate["direction"],
                best["sl"], best["tp"], notional, cost, exit_mode=exit_mode,
            )
            test_pnls, test_rs, ambiguous, test_outcomes = bridge.simulate_candidate_period_details(
                trades, bars, atr_values, internal_test_days, candidate["direction"],
                best["sl"], best["tp"], notional, cost, include_outcomes=True, exit_mode=exit_mode,
            )
            val_avg_r, val_pf, _ = bridge.risk_statistics(val_rs)
            test_avg_r, test_pf, test_dd = bridge.risk_statistics(test_rs)
            val_positive_folds, val_worst_fold, _ = bridge.period_fold_r_statistics(
                trades, bars, atr_values, validation_days, candidate["direction"],
                best["sl"], best["tp"], notional, cost, 4, exit_mode,
            )
            test_positive_folds, test_worst_fold, _ = bridge.period_fold_r_statistics(
                trades, bars, atr_values, internal_test_days, candidate["direction"],
                best["sl"], best["tp"], notional, cost, 4, exit_mode,
            )
            _, stress_rs, _, _ = bridge.simulate_candidate_period_details(
                trades, bars, atr_values, internal_test_days, candidate["direction"],
                best["sl"], best["tp"], notional, cost * 2.0, exit_mode=exit_mode,
            )
            stress_avg_r, _, _ = bridge.risk_statistics(stress_rs)
            effective = bridge.effective_nonoverlapping_count(test_outcomes)
            block_length = max(1, int(math.ceil(len(test_rs) / max(1, effective))))
            seed = int(bridge.hashlib.sha256(
                f"{candidate['replication_id']}|{exit_mode}".encode("utf-8")
            ).hexdigest()[:16], 16)
            block_low, block_high = bridge.block_bootstrap_mean_ci(test_rs, block_length, 5000, seed)
            rows.append({
                "replication_id": candidate["replication_id"],
                "symbol": symbol,
                "window": candidate["window"],
                "direction": candidate["direction"],
                "exit_mode": exit_mode,
                "sl_atr": best["sl"],
                "tp_or_trailing_atr": best["tp"],
                "development_trades": best["trades"],
                "development_avg_r": round(best["avg_r"], 6),
                "development_plateau_avg_r": round(best["plateau_avg_r"], 6),
                "development_plateau_positive_pct": round(best["plateau_positive_pct"], 2),
                "validation_trades": len(val_rs),
                "validation_avg_r": round(val_avg_r, 6),
                "validation_profit_factor": round(val_pf, 6) if math.isfinite(val_pf) else "inf",
                "validation_positive_folds_pct": round(val_positive_folds, 2),
                "validation_worst_fold_r": round(val_worst_fold, 6),
                "internal_test_trades": len(test_rs),
                "internal_test_effective_trades": effective,
                "internal_test_avg_r": round(test_avg_r, 6),
                "internal_test_profit_factor": round(test_pf, 6) if math.isfinite(test_pf) else "inf",
                "internal_test_max_drawdown_r": round(test_dd, 6),
                "internal_test_positive_folds_pct": round(test_positive_folds, 2),
                "internal_test_worst_fold_r": round(test_worst_fold, 6),
                "internal_test_block_ci_low": round(block_low, 6),
                "internal_test_block_ci_high": round(block_high, 6),
                "internal_test_stress_avg_r": round(stress_avg_r, 6),
                "internal_test_ambiguous": ambiguous,
            })

    rows.sort(key=lambda row: (
        min(float(row["validation_avg_r"]), float(row["internal_test_avg_r"])),
        float(row["development_plateau_avg_r"]),
    ), reverse=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
