from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge
from research import search_anomaly_patterns as anomaly
from research import search_symmetric_events as symmetric


OUTPUT_FIELDS = [
    "symbol",
    "timeframe",
    "analysis_mode",
    "pattern_family",
    "behavior",
    "horizon_bars",
    "train_trades",
    "train_avg_r",
    "train_profit_factor",
    "validation_trades",
    "validation_avg_r",
    "validation_profit_factor",
    "validation_positive_folds_pct",
    "validation_worst_fold_r",
    "validation_p_value",
    "validation_fdr_q",
    "pretest_eligible",
    "modeled_round_trip_cost_usd",
    "modeled_round_trip_cost_bps",
    "score",
]


def write_rows(path: Path, rows: list[dict], fallback: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else fallback
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def iso_days(times: np.ndarray) -> np.ndarray:
    return np.asarray([
        datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc).date().isoformat()
        for value in times
    ])


def period_selection(days: np.ndarray, start: str, end: str) -> np.ndarray:
    return (days >= start) & (days <= end)


def temporal_fold_metrics(values: np.ndarray, count: int) -> tuple[float, float]:
    folds = [part for part in np.array_split(values, count) if len(part)]
    if not folds:
        return 0.0, 0.0
    means = [float(np.mean(part)) for part in folds]
    return 100.0 * sum(value > 0.0 for value in means) / len(means), min(means)


def discover_symbol(
    cache_root: str,
    symbol: str,
    timeframe: str,
    train_start: str,
    train_end: str,
    validation_start: str,
    validation_end: str,
    min_train: int,
    min_validation: int,
    notional: float,
    cost: float,
    cost_bps: float,
) -> list[dict]:
    bars = bridge.read_mt5_cache(Path(cache_root), symbol, timeframe)
    if not bars:
        return []

    arrays = anomaly.bar_arrays(bars, timeframe)
    specs = symmetric.symmetric_specs(anomaly.event_masks(arrays, timeframe))
    valid_by_horizon = {
        horizon: anomaly.valid_entry_indices(arrays, timeframe, horizon)
        for horizon in anomaly.HORIZONS
    }
    rows: list[dict] = []
    for horizon in anomaly.HORIZONS:
        for family in specs:
            aligned, costs, times = symmetric.symmetric_event_values_from_arrays(
                arrays,
                specs,
                valid_by_horizon[horizon],
                family,
                horizon,
                cost,
                notional,
            )
            if not len(aligned):
                continue
            days = iso_days(times)
            train_mask = period_selection(days, train_start, train_end)
            validation_mask = period_selection(days, validation_start, validation_end)
            train_aligned = aligned[train_mask]
            validation_aligned = aligned[validation_mask]
            if len(train_aligned) < min_train or len(validation_aligned) < min_validation:
                continue

            # The event side is fixed on Train. Validation is never used to flip it.
            multiplier = 1.0 if float(np.mean(train_aligned)) >= 0.0 else -1.0
            behavior = "CONTINUATION" if multiplier > 0.0 else "REVERSAL"
            train_values = train_aligned * multiplier - costs[train_mask]
            validation_values = validation_aligned * multiplier - costs[validation_mask]
            train_result = symmetric.metric(train_values)
            validation_result = symmetric.metric(validation_values)
            positive_folds, worst_fold = temporal_fold_metrics(validation_values, 4)
            eligible = int(
                train_result["avg_r"] > 0.0
                and validation_result["avg_r"] > 0.0
                and validation_result["pf"] >= 1.05
                and positive_folds >= 75.0
            )
            rows.append({
                "symbol": symbol,
                "timeframe": timeframe,
                "analysis_mode": "symbol_symmetric_anomaly",
                "pattern_family": family,
                "behavior": behavior,
                "horizon_bars": horizon,
                "train_trades": train_result["trades"],
                "train_avg_r": round(train_result["avg_r"], 8),
                "train_profit_factor": round(train_result["pf"], 8),
                "validation_trades": validation_result["trades"],
                "validation_avg_r": round(validation_result["avg_r"], 8),
                "validation_profit_factor": round(validation_result["pf"], 8),
                "validation_positive_folds_pct": round(positive_folds, 2),
                "validation_worst_fold_r": round(worst_fold, 8),
                "validation_p_value": validation_result["p"],
                "validation_fdr_q": 1.0,
                "pretest_eligible": eligible,
                "modeled_round_trip_cost_usd": round(cost, 8),
                "modeled_round_trip_cost_bps": round(cost_bps, 8),
                "score": round(
                    min(train_result["avg_r"], validation_result["avg_r"])
                    * math.sqrt(validation_result["trades"]),
                    8,
                ),
            })
    return rows


def discover_all(args: argparse.Namespace, notional: float, cost: float) -> list[dict]:
    symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
    snapshot: dict = {}
    if args.cost_snapshot:
        snapshot = json.loads(Path(args.cost_snapshot).read_text(encoding="utf-8-sig"))
    snapshot_symbols = snapshot.get("symbols", {}) if isinstance(snapshot, dict) else {}
    work = [
        (
            args.cache_root,
            symbol,
            args.timeframe.upper(),
            args.train_start,
            args.train_end,
            args.validation_start,
            args.validation_end,
            args.min_train,
            args.min_validation,
            notional,
            float(
                snapshot_symbols.get(symbol, {}).get(
                    "round_trip_cost_usd_at_target_notional", cost
                )
            ),
            float(
                snapshot_symbols.get(symbol, {}).get(
                    "total_round_trip_cost_bps", cost / notional * 10_000.0
                )
            ),
        )
        for symbol in symbols
    ]
    rows: list[dict] = []
    workers = max(1, min(args.workers, len(work)))
    if workers == 1:
        for item in work:
            print(f"DISCOVER {item[1]} {item[2]}", flush=True)
            rows.extend(discover_symbol(*item))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_symbol = {
                executor.submit(discover_symbol, *item): item[1]
                for item in work
            }
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                symbol_rows = future.result()
                rows.extend(symbol_rows)
                print(f"DISCOVERED {symbol}: {len(symbol_rows)} hypotheses", flush=True)
    anomaly.add_bh_fdr(rows, "validation_p_value", "validation_fdr_q")
    rows.sort(key=lambda row: (float(row["validation_fdr_q"]), -float(row["score"])))
    return rows


def family_root(name: str) -> str:
    return name.split("_", 1)[0]


def freeze_candidates(
    rows: list[dict],
    q_limit: float,
    max_per_symbol: int,
    exploratory_champion: bool = False,
) -> list[dict]:
    selected: list[dict] = []
    symbol_counts: dict[str, int] = {}
    used: set[tuple[str, str]] = set()
    for row in rows:
        if not int(row["pretest_eligible"]) or float(row["validation_fdr_q"]) > q_limit:
            continue
        symbol = str(row["symbol"])
        family = family_root(str(row["pattern_family"]))
        key = (symbol, family)
        if symbol_counts.get(symbol, 0) >= max_per_symbol or key in used:
            continue
        candidate = dict(row)
        candidate["candidate_tier"] = "FDR_CONFIRMED_DEVELOPMENT"
        candidate["discovery_fdr_pass"] = 1
        candidate["replication_id"] = (
            f"{symbol.lower()}_{row['timeframe'].lower()}_{row['pattern_family']}_"
            f"{str(row['behavior']).lower()}_{row['horizon_bars']}"
        )
        selected.append(candidate)
        symbol_counts[symbol] = symbol_counts.get(symbol, 0) + 1
        used.add(key)
    if not selected and exploratory_champion:
        # One deterministic champion may be sent to a single independent Test.
        # It remains explicitly unconfirmed until that Test passes.
        eligible = [row for row in rows if int(row["pretest_eligible"])]
        if eligible:
            best = max(eligible, key=lambda row: float(row["score"]))
            candidate = dict(best)
            candidate["candidate_tier"] = "EXPLORATORY_CHAMPION"
            candidate["discovery_fdr_pass"] = 0
            candidate["replication_id"] = (
                f"{best['symbol'].lower()}_{best['timeframe'].lower()}_"
                f"{best['pattern_family']}_{str(best['behavior']).lower()}_"
                f"{best['horizon_bars']}"
            )
            selected.append(candidate)
    return selected


def candidate_digest(candidates: list[dict]) -> str:
    encoded = json.dumps(
        candidates, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def block_bootstrap(
    values: np.ndarray,
    seed: int,
    samples: int = 5000,
) -> tuple[float, float, float, int]:
    count = len(values)
    if count < 2:
        return 0.0, 0.0, 1.0, 0
    block = max(4, int(round(count ** (1.0 / 3.0))))
    block = min(block, count)
    blocks_per_sample = int(math.ceil(count / block))
    offsets = np.arange(block, dtype=np.int64)
    rng = np.random.default_rng(seed)
    centered = values - float(np.mean(values))
    means = np.empty(samples, dtype=np.float64)
    null_means = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        starts = rng.integers(0, count, size=blocks_per_sample)
        selection = ((starts[:, None] + offsets[None, :]) % count).reshape(-1)[:count]
        means[index] = float(np.mean(values[selection]))
        null_means[index] = float(np.mean(centered[selection]))
    observed = float(np.mean(values))
    low, high = np.quantile(means, [0.025, 0.975])
    p_value = (1.0 + float(np.count_nonzero(null_means >= observed))) / (samples + 1.0)
    return float(low), float(high), p_value, block


def holm_adjust(rows: list[dict], key: str, output_key: str) -> None:
    order = sorted(range(len(rows)), key=lambda index: float(rows[index][key]))
    running = 0.0
    count = len(rows)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * float(rows[index][key])))
        rows[index][output_key] = running


def evaluate_frozen(
    frozen_path: Path,
    cache_root: Path,
    test_start: str,
    test_end: str,
    notional: float,
    cost: float,
) -> list[dict]:
    payload = json.loads(frozen_path.read_text(encoding="utf-8-sig"))
    candidates = payload.get("candidates", [])
    expected_digest = str(payload.get("candidate_sha256", ""))
    actual_digest = candidate_digest(candidates)
    if expected_digest and actual_digest != expected_digest:
        raise ValueError("Frozen candidate digest does not match; refusing to open Test")

    rows: list[dict] = []
    for candidate_index, candidate in enumerate(candidates):
        symbol = str(candidate["symbol"])
        timeframe = str(candidate["timeframe"])
        bars = bridge.read_mt5_cache(cache_root, symbol, timeframe)
        candidate_cost = float(candidate.get("modeled_round_trip_cost_usd", cost))
        aligned, costs, times = symmetric.symmetric_event_values(
            bars,
            timeframe,
            str(candidate["pattern_family"]),
            int(candidate["horizon_bars"]),
            candidate_cost,
            notional,
        )
        days = iso_days(times)
        selection = period_selection(days, test_start, test_end or "9999-12-31")
        multiplier = 1.0 if candidate["behavior"] == "CONTINUATION" else -1.0
        values = aligned[selection] * multiplier - costs[selection]
        result = symmetric.metric(values)
        positive_folds, worst_fold = temporal_fold_metrics(values, 8)
        ci_low, ci_high, block_p, block_length = block_bootstrap(
            values, seed=20260821 + candidate_index
        )
        rows.append({
            "replication_id": candidate["replication_id"],
            "symbol": symbol,
            "timeframe": timeframe,
            "pattern_family": candidate["pattern_family"],
            "behavior": candidate["behavior"],
            "horizon_bars": candidate["horizon_bars"],
            "test_trades": result["trades"],
            "test_avg_r": round(result["avg_r"], 8),
            "test_profit_factor": round(result["pf"], 8),
            "test_positive_folds_pct": round(positive_folds, 2),
            "test_worst_fold_r": round(worst_fold, 8),
            "test_block_length": block_length,
            "test_block_ci_low": round(ci_low, 8),
            "test_block_ci_high": round(ci_high, 8),
            "test_block_p_value": block_p,
            "test_holm_p": 1.0,
        })
    holm_adjust(rows, "test_block_p_value", "test_holm_p")
    for row in rows:
        row["replicated"] = int(
            int(row["test_trades"]) >= 150
            and float(row["test_avg_r"]) > 0.0
            and float(row["test_profit_factor"]) >= 1.10
            and float(row["test_positive_folds_pct"]) >= 62.5
            and float(row["test_block_ci_low"]) > 0.0
            and float(row["test_holm_p"]) < 0.05
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    discovery = subparsers.add_parser("discover")
    discovery.add_argument("--cache-root", required=True)
    discovery.add_argument("--symbols", required=True)
    discovery.add_argument("--timeframe", default="M5")
    discovery.add_argument("--train-start", default="2025-04-11")
    discovery.add_argument("--train-end", default="2025-10-31")
    discovery.add_argument("--validation-start", default="2025-11-01")
    discovery.add_argument("--validation-end", default="2026-03-31")
    discovery.add_argument("--min-train", type=int, default=300)
    discovery.add_argument("--min-validation", type=int, default=200)
    discovery.add_argument("--q-limit", type=float, default=0.10)
    discovery.add_argument("--max-per-symbol", type=int, default=2)
    discovery.add_argument("--exploratory-champion", action="store_true")
    discovery.add_argument("--workers", type=int, default=16)
    discovery.add_argument("--cost-snapshot", default="")
    discovery.add_argument("--output", required=True)
    discovery.add_argument("--frozen", required=True)

    evaluation = subparsers.add_parser("evaluate")
    evaluation.add_argument("--cache-root", required=True)
    evaluation.add_argument("--frozen", required=True)
    evaluation.add_argument("--test-start", default="2026-04-01")
    evaluation.add_argument("--test-end", default="2026-08-07")
    evaluation.add_argument("--output", required=True)
    args = parser.parse_args()

    notional = 5000.0
    cost = bridge.estimated_round_trip_cost({
        "commission_per_lot_usd": 7.0,
        "lot_notional_usd": 100000.0,
        "backtest_spread_bps": 0.8,
        "backtest_slippage_bps": 0.2,
    }, notional)

    if args.command == "discover":
        rows = discover_all(args, notional, cost)
        write_rows(Path(args.output), rows, OUTPUT_FIELDS)
        candidates = freeze_candidates(
            rows,
            args.q_limit,
            args.max_per_symbol,
            args.exploratory_champion,
        )
        payload = {
            "protocol": (
                "behavior fixed on Train; candidate selection on Validation with global BH-FDR; "
                "Test/tick archive unopened"
            ),
            "train_period": f"{args.train_start}..{args.train_end}",
            "validation_period": f"{args.validation_start}..{args.validation_end}",
            "modeled_round_trip_cost_usd": cost,
            "notional_usd": notional,
            "fdr_q_limit": args.q_limit,
            "candidates": candidates,
        }
        payload["candidate_sha256"] = candidate_digest(candidates)
        frozen_path = Path(args.frozen)
        frozen_path.parent.mkdir(parents=True, exist_ok=True)
        frozen_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8-sig"
        )
        print(f"ROWS {len(rows)} FROZEN {len(candidates)}", flush=True)
        print(f"CANDIDATE_SHA256 {payload['candidate_sha256']}", flush=True)
        print(json.dumps(candidates, ensure_ascii=False, indent=2), flush=True)
        return 0

    rows = evaluate_frozen(
        Path(args.frozen),
        Path(args.cache_root),
        args.test_start,
        args.test_end,
        notional,
        cost,
    )
    write_rows(Path(args.output), rows, ["replication_id", "replicated"])
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
