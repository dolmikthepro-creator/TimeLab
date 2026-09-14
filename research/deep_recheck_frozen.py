from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge


GRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def read_candidates(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload.get("candidates"), list):
        return [item for item in payload["candidates"] if isinstance(item, dict)]
    if isinstance(payload.get("candidate"), dict):
        return [payload["candidate"]]
    return []


def write_rows(path: Path, rows: list[dict], fallback_fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else fallback_fields
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def r_metrics(values: list[float], seed: int, bootstrap_samples: int) -> dict:
    if not values:
        return {
            "trades": 0, "avg_r": 0.0, "profit_factor": 0.0, "max_drawdown_r": 0.0,
            "block_ci_low": 0.0, "block_ci_high": 0.0, "null_p_value": 1.0,
        }
    avg_r, profit_factor, drawdown = bridge.risk_statistics(values)
    block_length = max(1, int(round(len(values) ** (1.0 / 3.0))))
    low, high = bridge.block_bootstrap_mean_ci(values, block_length, bootstrap_samples, seed)

    centered = np.asarray(values, dtype=np.float64) - avg_r
    rng = np.random.default_rng(seed ^ 0xA5A5A5A5)
    block_count = int(math.ceil(len(centered) / block_length))
    starts = rng.integers(0, len(centered), size=(bootstrap_samples, block_count, 1))
    offsets = np.arange(block_length, dtype=np.int64).reshape(1, 1, block_length)
    indices = (starts + offsets) % len(centered)
    null_means = centered[indices.reshape(bootstrap_samples, -1)[:, : len(centered)]].mean(axis=1)
    p_value = (1.0 + float(np.count_nonzero(null_means >= avg_r))) / (bootstrap_samples + 1.0)
    return {
        "trades": len(values),
        "avg_r": round(avg_r, 6),
        "profit_factor": round(profit_factor, 6) if math.isfinite(profit_factor) else "inf",
        "max_drawdown_r": round(drawdown, 6),
        "block_ci_low": round(low, 6),
        "block_ci_high": round(high, 6),
        "null_p_value": round(p_value, 8),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * float(p_values[index]))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def strategy_return_matrix(
    candidate: dict,
    trades: list[tuple[int, int]],
    bars: list[dict],
    atr_values: list[float | None],
    pretest_days: set[str],
    notional: float,
    cost: float,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    direction = str(candidate.get("direction", "LONG")).upper()
    exit_mode = str(candidate.get("backtest_exit_mode", "fixed_tp"))
    rows: list[list[float]] = []
    parameters: list[tuple[float, float]] = []
    expected_count: int | None = None
    for sl_mult in GRID:
        for exit_mult in GRID:
            _, values, _, _ = bridge.simulate_candidate_period_details(
                trades, bars, atr_values, pretest_days, direction,
                sl_mult, exit_mult, notional, cost, exit_mode=exit_mode,
            )
            if expected_count is None:
                expected_count = len(values)
            if values and len(values) == expected_count:
                rows.append(values)
                parameters.append((sl_mult, exit_mult))
    if not rows:
        return np.empty((0, 0), dtype=np.float64), []
    return np.asarray(rows, dtype=np.float64), parameters


def combinatorial_pbo(matrix: np.ndarray, fold_count: int = 8) -> dict:
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < fold_count:
        return {"pbo_pct": 100.0, "median_oos_rank_pct": 0.0, "combinations": 0}
    folds = [part for part in np.array_split(np.arange(matrix.shape[1]), fold_count) if len(part)]
    half = len(folds) // 2
    ranks: list[float] = []
    for selected_folds in itertools.combinations(range(len(folds)), half):
        selected = set(selected_folds)
        in_indices = np.concatenate([folds[index] for index in range(len(folds)) if index in selected])
        out_indices = np.concatenate([folds[index] for index in range(len(folds)) if index not in selected])
        in_means = matrix[:, in_indices].mean(axis=1)
        out_means = matrix[:, out_indices].mean(axis=1)
        chosen = int(np.argmax(in_means))
        # Rank 1.0 is best OOS and 1/N is worst OOS.
        rank = float(np.count_nonzero(out_means <= out_means[chosen])) / len(out_means)
        ranks.append(rank)
    return {
        "pbo_pct": round(100.0 * sum(rank <= 0.5 for rank in ranks) / len(ranks), 4),
        "median_oos_rank_pct": round(100.0 * float(np.median(ranks)), 4),
        "combinations": len(ranks),
    }


def effective_parameter_trials(matrix: np.ndarray) -> float:
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        return 1.0
    variances = np.std(matrix, axis=1)
    usable = matrix[variances > 1e-12]
    if usable.shape[0] < 2:
        return 1.0
    correlation = np.nan_to_num(np.corrcoef(usable), nan=0.0, posinf=0.0, neginf=0.0)
    eigenvalues = np.clip(np.linalg.eigvalsh(correlation), 0.0, None)
    denominator = float(np.sum(eigenvalues * eigenvalues))
    if denominator <= 0.0:
        return 1.0
    return max(1.0, float(np.sum(eigenvalues) ** 2 / denominator))


def deflated_sharpe_probability(values: list[float], matrix: np.ndarray) -> tuple[float, float, float]:
    if len(values) < 3:
        return 0.0, 0.0, 1.0
    array = np.asarray(values, dtype=np.float64)
    standard_deviation = float(np.std(array, ddof=1))
    if standard_deviation <= 0.0:
        return (1.0 if float(np.mean(array)) > 0.0 else 0.0), 0.0, 1.0
    observed_sharpe = float(np.mean(array) / standard_deviation)
    centered = array - float(np.mean(array))
    skewness = float(np.mean(centered ** 3) / (standard_deviation ** 3))
    kurtosis = float(np.mean(centered ** 4) / (standard_deviation ** 4))
    trials = effective_parameter_trials(matrix)

    strategy_sharpes = []
    for row in matrix:
        deviation = float(np.std(row, ddof=1))
        if deviation > 1e-12:
            strategy_sharpes.append(float(np.mean(row) / deviation))
    sharpe_std = float(np.std(strategy_sharpes, ddof=1)) if len(strategy_sharpes) > 1 else 0.0
    normal = NormalDist()
    euler_gamma = 0.5772156649015329
    clipped_trials = max(1.000001, trials)
    first_probability = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / clipped_trials))
    second_probability = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / (clipped_trials * math.e)))
    benchmark = sharpe_std * (
        (1.0 - euler_gamma) * normal.inv_cdf(first_probability)
        + euler_gamma * normal.inv_cdf(second_probability)
    )
    denominator = math.sqrt(max(
        1e-12,
        1.0 - skewness * observed_sharpe + ((kurtosis - 1.0) / 4.0) * observed_sharpe ** 2,
    ))
    statistic = (observed_sharpe - benchmark) * math.sqrt(len(array) - 1.0) / denominator
    return normal.cdf(statistic), observed_sharpe, trials


def rolling_rows(candidate_id: str, outcomes: list[dict], window: int = 52, step: int = 13) -> list[dict]:
    values = [float(item["r_multiple"]) for item in outcomes]
    rows = []
    if len(values) < window:
        return rows
    for start in range(0, len(values) - window + 1, step):
        chunk = values[start:start + window]
        rows.append({
            "candidate": candidate_id,
            "start_trade": start + 1,
            "end_trade": start + window,
            "avg_r": round(sum(chunk) / len(chunk), 6),
            "positive": int(sum(chunk) > 0.0),
        })
    return rows


def feature_arrays(bars: list[dict], atr_values: list[float | None]) -> tuple[list[float | None], list[float | None], list[bool | None]]:
    atr_pct: list[float | None] = [None] * len(bars)
    volume_ratio: list[float | None] = [None] * len(bars)
    above_sma: list[bool | None] = [None] * len(bars)
    volumes = np.asarray([float(bar.get("volume", 0.0)) for bar in bars], dtype=np.float64)
    closes = np.asarray([float(bar["close"]) for bar in bars], dtype=np.float64)
    for index in range(1, len(bars)):
        previous = index - 1
        if atr_values[previous] is not None and closes[previous] > 0.0:
            atr_pct[index] = float(atr_values[previous]) / closes[previous]
        if previous >= 24:
            baseline = float(np.mean(volumes[previous - 24:previous]))
            if baseline > 0.0:
                volume_ratio[index] = volumes[previous] / baseline
        if previous >= 200:
            above_sma[index] = closes[previous] > float(np.mean(closes[previous - 200:previous]))
    return atr_pct, volume_ratio, above_sma


def regime_rows(
    candidate_id: str,
    pretest_outcomes: list[dict],
    test_outcomes: list[dict],
    bars: list[dict],
    atr_values: list[float | None],
    bootstrap_samples: int,
    seed: int,
) -> list[dict]:
    atr_pct, volume_ratio, above_sma = feature_arrays(bars, atr_values)
    pretest_atr = [atr_pct[item["entry_idx"]] for item in pretest_outcomes if atr_pct[item["entry_idx"]] is not None]
    pretest_volume = [volume_ratio[item["entry_idx"]] for item in pretest_outcomes if volume_ratio[item["entry_idx"]] is not None]
    atr_bounds = np.quantile(pretest_atr, [1.0 / 3.0, 2.0 / 3.0]) if pretest_atr else [0.0, math.inf]
    volume_median = float(np.median(pretest_volume)) if pretest_volume else 1.0

    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for item in test_outcomes:
        entry_idx = int(item["entry_idx"])
        value = float(item["r_multiple"])
        current_atr = atr_pct[entry_idx]
        if current_atr is not None:
            label = "low" if current_atr <= atr_bounds[0] else ("middle" if current_atr <= atr_bounds[1] else "high")
            groups[("ATR24", label)].append(value)
        current_volume = volume_ratio[entry_idx]
        if current_volume is not None:
            groups[("tick_volume", "low" if current_volume <= volume_median else "high")].append(value)
        current_trend = above_sma[entry_idx]
        if current_trend is not None:
            groups[("SMA200", "above" if current_trend else "below")].append(value)

    rows = []
    for index, ((feature, regime), values) in enumerate(sorted(groups.items())):
        row = {"candidate": candidate_id, "feature": feature, "regime": regime}
        row.update(r_metrics(values, seed + index, bootstrap_samples))
        rows.append(row)
    return rows


def weekday_placebo_rows(
    candidate: dict,
    bars: list[dict],
    atr_values: list[float | None],
    test_days: set[str],
    notional: float,
    cost: float,
    bootstrap_samples: int,
    seed: int,
) -> list[dict]:
    if str(candidate.get("analysis_mode", "")) != "weekday_time_windows":
        return []
    rows = []
    for weekday in range(5):
        placebo = dict(candidate, weekday=weekday)
        trades = bridge.candidate_trades(placebo, bars, {})
        _, values, _, _ = bridge.simulate_candidate_period_details(
            trades, bars, atr_values, test_days, str(candidate["direction"]),
            float(candidate["backtest_sl_atr"]),
            float(candidate.get("backtest_tp_atr") or candidate.get("backtest_trailing_atr")),
            notional, cost, exit_mode=str(candidate.get("backtest_exit_mode", "fixed_tp")),
        )
        row = {
            "candidate": candidate.get("replication_id", bridge.candidate_identity(candidate)),
            "weekday": weekday,
            "weekday_label": WEEKDAYS[weekday],
            "selected_weekday": int(weekday == int(candidate["weekday"])),
        }
        row.update(r_metrics(values, seed + weekday, bootstrap_samples))
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--pretest-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default="")
    args = parser.parse_args()

    candidates = read_candidates(Path(args.candidates))
    cache_root = Path(args.cache_root)
    prefix = Path(args.output_prefix)
    bootstrap_samples = max(1000, int(args.bootstrap_samples))
    notional = 5000.0
    settings = {
        "timeframe": "H1",
        "commission_per_lot_usd": 7.0,
        "lot_notional_usd": 100000.0,
        "backtest_spread_bps": 0.8,
        "backtest_slippage_bps": 0.2,
    }
    cost = bridge.estimated_round_trip_cost(settings, notional)

    summaries: list[dict] = []
    yearly: list[dict] = []
    regimes: list[dict] = []
    rolling: list[dict] = []
    placebo: list[dict] = []

    for candidate_index, candidate in enumerate(candidates):
        candidate_id = str(candidate.get("replication_id", bridge.candidate_identity(candidate)))
        symbol = str(candidate["symbol"])
        timeframe = str(candidate["timeframe"])
        bars = bridge.read_mt5_cache(cache_root, symbol, timeframe)
        if not bars:
            summaries.append({"candidate": candidate_id, "symbol": symbol, "status": "no_data"})
            continue
        trades = bridge.candidate_trades(candidate, bars, settings)
        atr_values = bridge.compute_atr_price_values(bars, bridge.TF_MINUTES[timeframe])
        available_days = {bridge.bar_day_minute(bar)[0] for bar in bars}
        pretest_days = {day for day in available_days if day <= args.pretest_end}
        test_days = {
            day for day in available_days
            if day >= args.test_start and (not args.test_end or day <= args.test_end)
        }
        direction = str(candidate["direction"])
        exit_mode = str(candidate.get("backtest_exit_mode", "fixed_tp"))
        sl_mult = float(candidate["backtest_sl_atr"])
        exit_mult = float(candidate.get("backtest_tp_atr") or candidate.get("backtest_trailing_atr"))
        seed = int(bridge.hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()[:8], 16)

        _, pretest_values, _, pretest_outcomes = bridge.simulate_candidate_period_details(
            trades, bars, atr_values, pretest_days, direction, sl_mult, exit_mult,
            notional, cost, include_outcomes=True, exit_mode=exit_mode,
        )
        test_pnls, test_values, ambiguous, test_outcomes = bridge.simulate_candidate_period_details(
            trades, bars, atr_values, test_days, direction, sl_mult, exit_mult,
            notional, cost, include_outcomes=True, exit_mode=exit_mode,
        )
        matrix, parameters = strategy_return_matrix(
            candidate, trades, bars, atr_values, pretest_days, notional, cost
        )
        pbo = combinatorial_pbo(matrix)
        dsr_probability, observed_sharpe, effective_trials = deflated_sharpe_probability(test_values, matrix)
        metrics = r_metrics(test_values, seed, bootstrap_samples)
        positive_folds, worst_fold, fold_count = bridge.period_fold_r_statistics(
            trades, bars, atr_values, test_days, direction, sl_mult, exit_mult,
            notional, cost, 8, exit_mode,
        )
        stress_results = {}
        for multiplier in (1.0, 2.0, 3.0):
            _, stressed_values, _, _ = bridge.simulate_candidate_period_details(
                trades, bars, atr_values, test_days, direction, sl_mult, exit_mult,
                notional, cost * multiplier, exit_mode=exit_mode,
            )
            stress_results[f"stress_{int(multiplier)}x_avg_r"] = round(
                sum(stressed_values) / len(stressed_values), 6
            ) if stressed_values else 0.0

        summary = {
            "candidate": candidate_id,
            "symbol": symbol,
            "timeframe": timeframe,
            "window": candidate.get("window", ""),
            "direction": direction,
            "exit_mode": exit_mode,
            "sl_atr": sl_mult,
            "exit_atr": exit_mult,
            "pretest_trades": len(pretest_values),
            **metrics,
            "ev_usd": round(sum(test_pnls) / len(test_pnls), 6) if test_pnls else 0.0,
            "positive_folds_pct": round(positive_folds, 4),
            "worst_fold_r": round(worst_fold, 6),
            "folds": fold_count,
            "pbo_pct": pbo["pbo_pct"],
            "pbo_median_oos_rank_pct": pbo["median_oos_rank_pct"],
            "pbo_combinations": pbo["combinations"],
            "parameter_variants": len(parameters),
            "effective_parameter_trials": round(effective_trials, 4),
            "observed_sharpe_per_trade": round(observed_sharpe, 6),
            "deflated_sharpe_probability": round(dsr_probability, 8),
            "ambiguous_trades": ambiguous,
            **stress_results,
            "status": "checked",
        }
        summaries.append(summary)

        by_year: dict[str, list[float]] = defaultdict(list)
        for outcome in test_outcomes:
            day = bridge.bar_day_minute(bars[int(outcome["entry_idx"])])[0]
            by_year[day[:4]].append(float(outcome["r_multiple"]))
        for year_index, (year, values) in enumerate(sorted(by_year.items())):
            row = {"candidate": candidate_id, "symbol": symbol, "year": year}
            row.update(r_metrics(values, seed + 100 + year_index, bootstrap_samples))
            yearly.append(row)

        rolling.extend(rolling_rows(candidate_id, test_outcomes))
        regimes.extend(regime_rows(
            candidate_id, pretest_outcomes, test_outcomes, bars, atr_values,
            bootstrap_samples, seed + 200,
        ))
        placebo.extend(weekday_placebo_rows(
            candidate, bars, atr_values, test_days, notional, cost,
            bootstrap_samples, seed + 300,
        ))

    checked_indices = [index for index, row in enumerate(summaries) if row.get("status") == "checked"]
    adjusted = holm_adjust([float(summaries[index]["null_p_value"]) for index in checked_indices])
    for index, adjusted_value in zip(checked_indices, adjusted):
        summaries[index]["holm_p_value"] = round(adjusted_value, 8)
        summaries[index]["deep_confirmed"] = int(
            float(summaries[index]["block_ci_low"]) > 0.0
            and adjusted_value < 0.05
            and float(summaries[index]["pbo_pct"]) < 50.0
            and float(summaries[index]["deflated_sharpe_probability"]) >= 0.95
            and float(summaries[index]["positive_folds_pct"]) >= 62.5
            and float(summaries[index]["stress_3x_avg_r"]) > 0.0
        )

    write_rows(prefix.with_name(prefix.name + "_summary.csv"), summaries, ["candidate", "status"])
    write_rows(prefix.with_name(prefix.name + "_yearly.csv"), yearly, ["candidate", "year"])
    write_rows(prefix.with_name(prefix.name + "_regimes.csv"), regimes, ["candidate", "feature", "regime"])
    write_rows(prefix.with_name(prefix.name + "_rolling.csv"), rolling, ["candidate", "start_trade", "end_trade"])
    write_rows(prefix.with_name(prefix.name + "_placebo.csv"), placebo, ["candidate", "weekday"])
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
