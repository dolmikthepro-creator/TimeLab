from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge
from research import search_anomaly_patterns as anomaly


def write_rows(path: Path, rows: list[dict], fallback: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else fallback
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def symmetric_specs(masks: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    specs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for threshold in anomaly.BODY_THRESHOLDS:
        specs[f"body_{threshold:g}"] = (
            masks[f"body_bull_{threshold:g}"], masks[f"body_bear_{threshold:g}"]
        )
    for threshold in anomaly.RANGE_THRESHOLDS:
        specs[f"wide_{threshold:g}"] = (
            masks[f"wide_bull_{threshold:g}"], masks[f"wide_bear_{threshold:g}"]
        )
    for threshold in anomaly.WICK_THRESHOLDS:
        specs[f"wick_{threshold:g}"] = (
            masks[f"lower_wick_{threshold:g}"], masks[f"upper_wick_{threshold:g}"]
        )
    for threshold in anomaly.VOLUME_THRESHOLDS:
        specs[f"volume_{threshold:g}"] = (
            masks[f"volume_bull_{threshold:g}"], masks[f"volume_bear_{threshold:g}"]
        )
    for length in (2, 3):
        for threshold in anomaly.SEQUENCE_THRESHOLDS:
            specs[f"sequence{length}_{threshold:g}"] = (
                masks[f"sequence{length}_bull_{threshold:g}"],
                masks[f"sequence{length}_bear_{threshold:g}"],
            )
    return specs


def symmetric_event_values(
    bars: list[dict],
    timeframe: str,
    family: str,
    horizon: int,
    cost_usd: float,
    notional: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays = anomaly.bar_arrays(bars, timeframe)
    specs = symmetric_specs(anomaly.event_masks(arrays, timeframe))
    valid = anomaly.valid_entry_indices(arrays, timeframe, horizon)
    return symmetric_event_values_from_arrays(
        arrays, specs, valid, family, horizon, cost_usd, notional
    )


def symmetric_event_values_from_arrays(
    arrays: dict[str, np.ndarray],
    specs: dict[str, tuple[np.ndarray, np.ndarray]],
    valid: np.ndarray,
    family: str,
    horizon: int,
    cost_usd: float,
    notional: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if family not in specs:
        return np.asarray([]), np.asarray([]), np.asarray([])
    positive_mask, negative_mask = specs[family]
    unambiguous = positive_mask ^ negative_mask
    signals = anomaly.purge_overlapping(np.flatnonzero((positive_mask | negative_mask) & unambiguous & valid), horizon)
    if not len(signals):
        return np.asarray([]), np.asarray([]), np.asarray([])
    entries = signals + 1
    exits = entries + horizon - 1
    event_sign = np.where(positive_mask[signals], 1.0, -1.0)
    raw_return = (arrays["close"][exits] - arrays["open"][entries]) / arrays["open"][entries]
    atr_risk = arrays["atr"][signals] / arrays["open"][entries]
    valid_risk = np.isfinite(atr_risk) & (atr_risk > 0.0)
    aligned_r = raw_return[valid_risk] * event_sign[valid_risk] / atr_risk[valid_risk]
    cost_r = (cost_usd / notional) / atr_risk[valid_risk]
    times = arrays["time"][entries[valid_risk]]
    return aligned_r, cost_r, times


def metric(values: np.ndarray) -> dict:
    if not len(values):
        return {"trades": 0, "avg_r": 0.0, "pf": 0.0, "p": 1.0}
    profit = float(np.sum(values[values > 0.0]))
    loss = abs(float(np.sum(values[values < 0.0])))
    return {
        "trades": len(values),
        "avg_r": float(np.mean(values)),
        "pf": profit / loss if loss > 0.0 else math.inf,
        "p": anomaly.one_sided_mean_p_value(values),
    }


def period_mask(times: np.ndarray, start: str, end: str) -> np.ndarray:
    days = np.asarray([
        datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc).date().isoformat()
        for value in times
    ])
    return (days >= start) & (days <= end)


def discover(
    cache_root: Path,
    symbols: list[str],
    timeframe: str,
    train_start: str,
    train_end: str,
    validation_start: str,
    validation_end: str,
    min_train: int,
    min_validation: int,
    notional: float,
    cost: float,
) -> list[dict]:
    bars_by_symbol = {
        symbol: bridge.read_mt5_cache(cache_root, symbol, timeframe)
        for symbol in symbols
    }
    template_bars = next((bars for bars in bars_by_symbol.values() if bars), [])
    if not template_bars:
        return []
    arrays_by_symbol = {
        symbol: anomaly.bar_arrays(bars, timeframe)
        for symbol, bars in bars_by_symbol.items() if bars
    }
    specs_by_symbol = {
        symbol: symmetric_specs(anomaly.event_masks(arrays, timeframe))
        for symbol, arrays in arrays_by_symbol.items()
    }
    valid_by_symbol_horizon = {
        (symbol, horizon): anomaly.valid_entry_indices(arrays, timeframe, horizon)
        for symbol, arrays in arrays_by_symbol.items()
        for horizon in anomaly.HORIZONS
    }
    families = list(next(iter(specs_by_symbol.values())))
    rows: list[dict] = []
    for horizon in anomaly.HORIZONS:
        for family in families:
            train_by_symbol: dict[str, np.ndarray] = {}
            validation_by_symbol: dict[str, np.ndarray] = {}
            aligned_by_symbol: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for symbol, arrays in arrays_by_symbol.items():
                aligned, costs, times = symmetric_event_values_from_arrays(
                    arrays, specs_by_symbol[symbol], valid_by_symbol_horizon[(symbol, horizon)],
                    family, horizon, cost, notional
                )
                aligned_by_symbol[symbol] = (aligned, costs, times)
                train_selection = period_mask(times, train_start, train_end)
                validation_selection = period_mask(times, validation_start, validation_end)
                train_by_symbol[symbol] = aligned[train_selection]
                validation_by_symbol[symbol] = aligned[validation_selection]

            train_aligned = np.concatenate([value for value in train_by_symbol.values() if len(value)])
            if len(train_aligned) < min_train:
                continue
            # Costs are side-independent, so direction is selected from aligned raw R on Train only.
            behavior_multiplier = 1.0 if float(np.mean(train_aligned)) >= 0.0 else -1.0
            behavior = "CONTINUATION" if behavior_multiplier > 0.0 else "REVERSAL"
            train_values = []
            validation_values = []
            symbol_validation_means = []
            symbol_validation_positive = 0
            usable_symbols = 0
            validation_years: dict[str, list[float]] = defaultdict(list)
            for symbol, (aligned, costs, times) in aligned_by_symbol.items():
                train_selection = period_mask(times, train_start, train_end)
                validation_selection = period_mask(times, validation_start, validation_end)
                symbol_train = aligned[train_selection] * behavior_multiplier - costs[train_selection]
                symbol_validation = aligned[validation_selection] * behavior_multiplier - costs[validation_selection]
                train_values.extend(symbol_train.tolist())
                validation_values.extend(symbol_validation.tolist())
                if len(symbol_validation) >= 20:
                    usable_symbols += 1
                    symbol_mean = float(np.mean(symbol_validation))
                    symbol_validation_means.append(symbol_mean)
                    symbol_validation_positive += int(symbol_mean > 0.0)
                validation_days = [
                    datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc).date().isoformat()
                    for value in times[validation_selection]
                ]
                for day, result in zip(validation_days, symbol_validation):
                    validation_years[day[:4]].append(float(result))

            train_array = np.asarray(train_values, dtype=np.float64)
            validation_array = np.asarray(validation_values, dtype=np.float64)
            if len(validation_array) < min_validation or usable_symbols < max(3, len(symbols) // 2):
                continue
            train_metric = metric(train_array)
            validation_metric = metric(validation_array)
            symbol_positive_pct = 100.0 * symbol_validation_positive / usable_symbols
            yearly_means = [float(np.mean(values)) for values in validation_years.values() if values]
            yearly_positive_pct = 100.0 * sum(value > 0.0 for value in yearly_means) / len(yearly_means)
            pretest_eligible = int(
                train_metric["avg_r"] > 0.0
                and validation_metric["avg_r"] > 0.0
                and symbol_positive_pct >= 62.5
                and yearly_positive_pct >= 100.0
            )
            rows.append({
                "analysis_mode": "symmetric_anomaly_event",
                "timeframe": timeframe,
                "pattern_family": family,
                "behavior": behavior,
                "horizon_bars": horizon,
                "symbols": ",".join(symbols),
                "train_trades": train_metric["trades"],
                "train_avg_r": round(train_metric["avg_r"], 6),
                "train_profit_factor": round(train_metric["pf"], 6),
                "validation_trades": validation_metric["trades"],
                "validation_avg_r": round(validation_metric["avg_r"], 6),
                "validation_profit_factor": round(validation_metric["pf"], 6),
                "validation_symbols": usable_symbols,
                "validation_positive_symbols_pct": round(symbol_positive_pct, 2),
                "validation_worst_symbol_r": round(min(symbol_validation_means), 6),
                "validation_positive_years_pct": round(yearly_positive_pct, 2),
                "validation_worst_year_r": round(min(yearly_means), 6),
                "pretest_eligible": pretest_eligible,
                "validation_p_value": validation_metric["p"],
                "validation_fdr_q": 1.0,
                "score": round(
                    min(train_metric["avg_r"], validation_metric["avg_r"])
                    * math.sqrt(validation_metric["trades"]), 6
                ),
            })
    anomaly.add_bh_fdr(rows, "validation_p_value", "validation_fdr_q")
    rows.sort(key=lambda row: (float(row["validation_fdr_q"]), -float(row["score"])))
    return rows


def freeze(rows: list[dict], q_limit: float, limit: int) -> list[dict]:
    selected = []
    used_families = set()
    for row in rows:
        if not int(row.get("pretest_eligible", 0)) or float(row["validation_fdr_q"]) > q_limit:
            continue
        family = str(row["pattern_family"])
        root = family.split("_", 1)[0]
        if root in used_families:
            continue
        candidate = dict(row)
        candidate["replication_id"] = (
            f"symmetric_{row['timeframe'].lower()}_{family}_{str(row['behavior']).lower()}_{row['horizon_bars']}"
        )
        selected.append(candidate)
        used_families.add(root)
        if len(selected) >= limit:
            break
    return selected


def evaluate(
    frozen_path: Path,
    cache_root: Path,
    test_start: str,
    test_end: str,
    notional: float,
    cost: float,
) -> tuple[list[dict], list[dict]]:
    payload = json.loads(frozen_path.read_text(encoding="utf-8-sig"))
    summaries = []
    symbols_rows = []
    for candidate in payload.get("candidates", []):
        behavior_multiplier = 1.0 if candidate["behavior"] == "CONTINUATION" else -1.0
        pooled = []
        positive_symbols = 0
        usable_symbols = 0
        for symbol in str(candidate["symbols"]).split(","):
            bars = bridge.read_mt5_cache(cache_root, symbol, str(candidate["timeframe"]))
            aligned, costs, times = symmetric_event_values(
                bars, str(candidate["timeframe"]), str(candidate["pattern_family"]),
                int(candidate["horizon_bars"]), cost, notional,
            )
            selection = period_mask(times, test_start, test_end or "9999-12-31")
            values = aligned[selection] * behavior_multiplier - costs[selection]
            result = metric(values)
            if result["trades"]:
                usable_symbols += 1
                positive_symbols += int(result["avg_r"] > 0.0)
                pooled.extend(values.tolist())
            symbols_rows.append({
                "replication_id": candidate["replication_id"],
                "symbol": symbol,
                "trades": result["trades"],
                "avg_r": round(result["avg_r"], 6),
                "profit_factor": round(result["pf"], 6) if math.isfinite(result["pf"]) else "inf",
            })
        pooled_array = np.asarray(pooled, dtype=np.float64)
        result = metric(pooled_array)
        folds_pct, worst_fold = anomaly.fold_positive_pct(pooled_array, 8)
        summaries.append({
            "replication_id": candidate["replication_id"],
            "timeframe": candidate["timeframe"],
            "pattern_family": candidate["pattern_family"],
            "behavior": candidate["behavior"],
            "horizon_bars": candidate["horizon_bars"],
            "test_trades": result["trades"],
            "test_avg_r": round(result["avg_r"], 6),
            "test_profit_factor": round(result["pf"], 6) if math.isfinite(result["pf"]) else "inf",
            "test_positive_symbols_pct": round(100.0 * positive_symbols / usable_symbols, 2) if usable_symbols else 0.0,
            "test_positive_folds_pct": round(folds_pct, 2),
            "test_worst_fold_r": round(worst_fold, 6),
            "test_p_value": result["p"],
            "test_holm_p": 1.0,
        })
    adjusted = anomaly.holm_adjust([float(row["test_p_value"]) for row in summaries]) if hasattr(anomaly, "holm_adjust") else []
    if not adjusted:
        order = sorted(range(len(summaries)), key=lambda index: float(summaries[index]["test_p_value"]))
        adjusted = [1.0] * len(summaries)
        running = 0.0
        for rank, index in enumerate(order):
            running = max(running, min(1.0, (len(summaries) - rank) * float(summaries[index]["test_p_value"])))
            adjusted[index] = running
    for row, p_value in zip(summaries, adjusted):
        row["test_holm_p"] = round(p_value, 8)
        row["replicated"] = int(
            float(row["test_avg_r"]) > 0.0
            and float(row["test_profit_factor"]) >= 1.10
            and float(row["test_positive_symbols_pct"]) >= 62.5
            and float(row["test_positive_folds_pct"]) >= 62.5
            and p_value < 0.05
        )
    return summaries, symbols_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    discovery = subparsers.add_parser("discover")
    discovery.add_argument("--cache-root", required=True)
    discovery.add_argument("--symbols", required=True)
    discovery.add_argument("--timeframe", default="H1")
    discovery.add_argument("--train-start", default="2011-01-01")
    discovery.add_argument("--train-end", default="2019-12-31")
    discovery.add_argument("--validation-start", default="2020-01-01")
    discovery.add_argument("--validation-end", default="2021-12-31")
    discovery.add_argument("--min-train", type=int, default=1000)
    discovery.add_argument("--min-validation", type=int, default=300)
    discovery.add_argument("--q-limit", type=float, default=0.10)
    discovery.add_argument("--limit", type=int, default=4)
    discovery.add_argument("--output", required=True)
    discovery.add_argument("--frozen", required=True)
    evaluation = subparsers.add_parser("evaluate")
    evaluation.add_argument("--cache-root", required=True)
    evaluation.add_argument("--frozen", required=True)
    evaluation.add_argument("--test-start", default="2022-01-01")
    evaluation.add_argument("--test-end", default="")
    evaluation.add_argument("--output", required=True)
    args = parser.parse_args()

    notional = 5000.0
    cost = bridge.estimated_round_trip_cost({
        "commission_per_lot_usd": 7.0,
        "lot_notional_usd": 100000.0,
        "backtest_spread_bps": 0.8,
        "backtest_slippage_bps": 0.2,
    }, notional)
    cache_root = Path(args.cache_root)

    if args.command == "discover":
        symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
        rows = discover(
            cache_root, symbols, args.timeframe.upper(), args.train_start, args.train_end,
            args.validation_start, args.validation_end, args.min_train, args.min_validation,
            notional, cost,
        )
        write_rows(Path(args.output), rows, ["pattern_family"])
        candidates = freeze(rows, args.q_limit, args.limit)
        payload = {
            "protocol": "symmetric event direction; Train/Validation only; pooled cross-instrument FDR",
            "train_period": f"{args.train_start}..{args.train_end}",
            "validation_period": f"{args.validation_start}..{args.validation_end}",
            "candidates": candidates,
        }
        Path(args.frozen).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8-sig")
        print(f"ROWS {len(rows)} FROZEN {len(candidates)}")
        print(json.dumps(candidates, ensure_ascii=False, indent=2))
        return 0

    summaries, symbols_rows = evaluate(
        Path(args.frozen), cache_root, args.test_start, args.test_end, notional, cost
    )
    output = Path(args.output)
    write_rows(output, summaries, ["replication_id"])
    write_rows(output.with_name(output.stem + "_symbols.csv"), symbols_rows, ["replication_id", "symbol"])
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
