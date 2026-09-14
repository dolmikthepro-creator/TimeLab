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


HORIZONS = [1, 2, 3, 6, 12]
BODY_THRESHOLDS = [0.75, 1.0, 1.5, 2.0]
RANGE_THRESHOLDS = [1.5, 2.0, 2.5]
WICK_THRESHOLDS = [0.75, 1.0, 1.5]
VOLUME_THRESHOLDS = [1.5, 2.0, 3.0]
SEQUENCE_THRESHOLDS = [1.0, 1.5, 2.0]


def one_sided_mean_p_value(values: np.ndarray) -> float:
    if len(values) < 2:
        return 1.0
    mean = float(np.mean(values))
    deviation = float(np.std(values, ddof=1))
    if deviation <= 0.0:
        return 0.0 if mean > 0.0 else 1.0
    statistic = mean / (deviation / math.sqrt(len(values)))
    return 0.5 * math.erfc(statistic / math.sqrt(2.0))


def add_bh_fdr(rows: list[dict], p_key: str, q_key: str) -> None:
    ordered = sorted(range(len(rows)), key=lambda index: float(rows[index][p_key]))
    running = 1.0
    count = len(rows)
    for reverse_rank in range(count - 1, -1, -1):
        index = ordered[reverse_rank]
        rank = reverse_rank + 1
        running = min(running, min(1.0, float(rows[index][p_key]) * count / rank))
        rows[index][q_key] = running


def write_rows(path: Path, rows: list[dict], fallback: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else fallback
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def rolling_mean(values: np.ndarray, period: int) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) < period:
        return result
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    result[period - 1:] = (cumulative[period:] - cumulative[:-period]) / period
    return result


def bar_arrays(bars: list[dict], timeframe: str) -> dict[str, np.ndarray]:
    time = np.asarray([int(item["time"]) for item in bars], dtype=np.int64)
    open_price = np.asarray([float(item["open"]) for item in bars], dtype=np.float64)
    high = np.asarray([float(item["high"]) for item in bars], dtype=np.float64)
    low = np.asarray([float(item["low"]) for item in bars], dtype=np.float64)
    close = np.asarray([float(item["close"]) for item in bars], dtype=np.float64)
    volume = np.asarray([float(item.get("volume", 0.0)) for item in bars], dtype=np.float64)
    previous_close = np.concatenate(([close[0]], close[:-1]))
    true_range = np.maximum(high - low, np.maximum(np.abs(high - previous_close), np.abs(low - previous_close)))
    tf_minutes = bridge.TF_MINUTES[timeframe]
    atr_period = max(2, int(round(1440 / tf_minutes)))
    atr = rolling_mean(true_range, atr_period)
    volume_mean = rolling_mean(volume, atr_period)
    volume_ratio = np.divide(volume, volume_mean, out=np.full(len(volume), np.nan), where=volume_mean > 0.0)
    candle_range = np.maximum(0.0, high - low)
    body = close - open_price
    upper_wick = high - np.maximum(open_price, close)
    lower_wick = np.minimum(open_price, close) - low
    return {
        "time": time,
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "atr": atr,
        "volume_ratio": volume_ratio,
        "range": candle_range,
        "body": body,
        "upper_wick": upper_wick,
        "lower_wick": lower_wick,
    }


def consecutive_mask(time: np.ndarray, length: int, step_ms: int) -> np.ndarray:
    mask = np.ones(len(time), dtype=bool)
    for offset in range(1, length):
        current = np.zeros(len(time), dtype=bool)
        current[offset:] = (time[offset:] - time[:-offset]) == offset * step_ms
        mask &= current
    return mask


def event_masks(arrays: dict[str, np.ndarray], timeframe: str) -> dict[str, np.ndarray]:
    atr = arrays["atr"]
    body = arrays["body"]
    candle_range = arrays["range"]
    valid = np.isfinite(atr) & (atr > 0.0)
    body_atr = np.divide(body, atr, out=np.zeros(len(body)), where=valid)
    range_atr = np.divide(candle_range, atr, out=np.zeros(len(body)), where=valid)
    upper_atr = np.divide(arrays["upper_wick"], atr, out=np.zeros(len(body)), where=valid)
    lower_atr = np.divide(arrays["lower_wick"], atr, out=np.zeros(len(body)), where=valid)
    upper_fraction = np.divide(arrays["upper_wick"], candle_range, out=np.zeros(len(body)), where=candle_range > 0.0)
    lower_fraction = np.divide(arrays["lower_wick"], candle_range, out=np.zeros(len(body)), where=candle_range > 0.0)
    masks: dict[str, np.ndarray] = {}

    for threshold in BODY_THRESHOLDS:
        masks[f"body_bull_{threshold:g}"] = valid & (body_atr >= threshold)
        masks[f"body_bear_{threshold:g}"] = valid & (body_atr <= -threshold)
    for threshold in RANGE_THRESHOLDS:
        masks[f"wide_bull_{threshold:g}"] = valid & (range_atr >= threshold) & (body > 0.0)
        masks[f"wide_bear_{threshold:g}"] = valid & (range_atr >= threshold) & (body < 0.0)
    for threshold in WICK_THRESHOLDS:
        masks[f"upper_wick_{threshold:g}"] = valid & (upper_atr >= threshold) & (upper_fraction >= 0.50)
        masks[f"lower_wick_{threshold:g}"] = valid & (lower_atr >= threshold) & (lower_fraction >= 0.50)
    for threshold in VOLUME_THRESHOLDS:
        masks[f"volume_bull_{threshold:g}"] = valid & (arrays["volume_ratio"] >= threshold) & (body > 0.0)
        masks[f"volume_bear_{threshold:g}"] = valid & (arrays["volume_ratio"] >= threshold) & (body < 0.0)

    step_ms = bridge.TF_MINUTES[timeframe] * 60 * 1000
    for length in (2, 3):
        consecutive = consecutive_mask(arrays["time"], length, step_ms)
        bull = consecutive.copy()
        bear = consecutive.copy()
        for offset in range(length):
            shifted_body = np.zeros(len(body), dtype=np.float64)
            shifted_body[offset:] = body[:len(body) - offset]
            bull &= shifted_body > 0.0
            bear &= shifted_body < 0.0
        aggregate = np.zeros(len(body), dtype=np.float64)
        aggregate[length - 1:] = arrays["close"][length - 1:] - arrays["open"][:len(body) - length + 1]
        aggregate_atr = np.divide(aggregate, atr, out=np.zeros(len(body)), where=valid)
        for threshold in SEQUENCE_THRESHOLDS:
            masks[f"sequence{length}_bull_{threshold:g}"] = valid & bull & (aggregate_atr >= threshold)
            masks[f"sequence{length}_bear_{threshold:g}"] = valid & bear & (aggregate_atr <= -threshold)
    return masks


def valid_entry_indices(arrays: dict[str, np.ndarray], timeframe: str, horizon: int) -> np.ndarray:
    count = len(arrays["time"])
    entry = np.arange(count, dtype=np.int64) + 1
    exit_index = entry + horizon - 1
    valid = exit_index < count
    step_ms = bridge.TF_MINUTES[timeframe] * 60 * 1000
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices):
        valid[valid_indices] &= (
            arrays["time"][exit_index[valid_indices]] - arrays["time"][valid_indices]
            == horizon * step_ms
        )
    datetimes = [datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc) for value in arrays["time"]]
    for signal_index in valid_indices:
        entry_index = signal_index + 1
        minute = datetimes[entry_index].hour * 60 + datetimes[entry_index].minute
        if (
            datetimes[entry_index].date() != datetimes[exit_index[signal_index]].date()
            or not bridge.is_liquid_window(minute, horizon * bridge.TF_MINUTES[timeframe])
        ):
            valid[signal_index] = False
    return valid


def purge_overlapping(signal_indices: np.ndarray, horizon: int) -> np.ndarray:
    selected: list[int] = []
    last_exit = -1
    for signal_index in signal_indices:
        entry_index = int(signal_index) + 1
        exit_index = entry_index + horizon - 1
        if entry_index > last_exit:
            selected.append(int(signal_index))
            last_exit = exit_index
    return np.asarray(selected, dtype=np.int64)


def directional_metrics(raw_returns: np.ndarray, direction: str, notional: float, cost: float) -> dict:
    multiplier = 1.0 if direction == "LONG" else -1.0
    pnls = raw_returns * multiplier * notional - cost
    gross_profit = float(np.sum(pnls[pnls > 0.0]))
    gross_loss = abs(float(np.sum(pnls[pnls < 0.0])))
    return {
        "trades": len(pnls),
        "win_rate": 100.0 * float(np.count_nonzero(pnls > 0.0)) / len(pnls) if len(pnls) else 0.0,
        "ev_usd": float(np.mean(pnls)) if len(pnls) else 0.0,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0.0 else math.inf,
        "p_value": one_sided_mean_p_value(pnls),
        "pnls": pnls,
    }


def fold_positive_pct(pnls: np.ndarray, count: int = 4) -> tuple[float, float]:
    folds = [part for part in np.array_split(pnls, count) if len(part)]
    means = [float(np.mean(part)) for part in folds]
    return 100.0 * sum(value > 0.0 for value in means) / len(means), min(means)


def discover_symbol(
    cache_root: Path,
    symbol: str,
    timeframe: str,
    train_end: str,
    validation_end: str,
    min_train: int,
    min_validation: int,
    notional: float,
    cost: float,
) -> list[dict]:
    bars = bridge.read_mt5_cache(cache_root, symbol, timeframe)
    if not bars:
        return []
    arrays = bar_arrays(bars, timeframe)
    masks = event_masks(arrays, timeframe)
    days = np.asarray([
        datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc).date().isoformat()
        for value in arrays["time"]
    ])
    rows: list[dict] = []
    for horizon in HORIZONS:
        valid = valid_entry_indices(arrays, timeframe, horizon)
        for pattern_key, event_mask in masks.items():
            signal_indices = purge_overlapping(np.flatnonzero(event_mask & valid), horizon)
            if not len(signal_indices):
                continue
            entry_indices = signal_indices + 1
            exit_indices = entry_indices + horizon - 1
            entry_prices = arrays["open"][entry_indices]
            raw_returns = (arrays["close"][exit_indices] - entry_prices) / entry_prices
            event_days = days[entry_indices]
            train_values = raw_returns[event_days <= train_end]
            validation_values = raw_returns[(event_days > train_end) & (event_days <= validation_end)]
            if len(train_values) < min_train or len(validation_values) < min_validation:
                continue
            direction = bridge.select_train_direction(train_values.tolist())
            train = directional_metrics(train_values, direction, notional, cost)
            validation = directional_metrics(validation_values, direction, notional, cost)
            validation_fold_pct, validation_worst_fold = fold_positive_pct(validation["pnls"])
            if train["ev_usd"] <= 0.0 or validation["ev_usd"] <= 0.0 or validation_fold_pct < 75.0:
                continue
            rows.append({
                "symbol": symbol,
                "timeframe": timeframe,
                "analysis_mode": "anomaly_event",
                "pattern_key": pattern_key,
                "window": f"{pattern_key} -> +{horizon} bar",
                "direction": direction,
                "horizon_bars": horizon,
                "train_trades": train["trades"],
                "train_win_rate": round(train["win_rate"], 4),
                "train_ev_usd": round(train["ev_usd"], 6),
                "train_profit_factor": round(train["profit_factor"], 6),
                "validation_trades": validation["trades"],
                "validation_win_rate": round(validation["win_rate"], 4),
                "validation_ev_usd": round(validation["ev_usd"], 6),
                "validation_profit_factor": round(validation["profit_factor"], 6),
                "validation_positive_folds_pct": round(validation_fold_pct, 2),
                "validation_worst_fold_usd": round(validation_worst_fold, 6),
                "validation_p_value": validation["p_value"],
                "validation_fdr_q": 1.0,
                "score": round(
                    min(train["ev_usd"], validation["ev_usd"]) * math.sqrt(validation["trades"]), 6
                ),
            })
    return rows


def pattern_family(pattern_key: str) -> str:
    if pattern_key.startswith("sequence"):
        return pattern_key.split("_", 1)[0]
    return pattern_key.split("_", 1)[0]


def freeze_candidates(rows: list[dict], q_limit: float, max_per_symbol: int) -> list[dict]:
    eligible = [row for row in rows if float(row["validation_fdr_q"]) <= q_limit]
    eligible.sort(key=lambda row: (float(row["validation_fdr_q"]), -float(row["score"])))
    selected: list[dict] = []
    counts: dict[str, int] = defaultdict(int)
    used_families: set[tuple[str, str, str]] = set()
    for row in eligible:
        symbol = str(row["symbol"])
        family_key = (symbol, str(row["direction"]), pattern_family(str(row["pattern_key"])))
        if counts[symbol] >= max_per_symbol or family_key in used_families:
            continue
        candidate = dict(row)
        candidate["replication_id"] = (
            f"{symbol.lower()}_{row['timeframe'].lower()}_{row['pattern_key']}_{row['horizon_bars']}"
        )
        selected.append(candidate)
        counts[symbol] += 1
        used_families.add(family_key)
    return selected


def reconstruct_events(candidate: dict, bars: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    timeframe = str(candidate["timeframe"])
    arrays = bar_arrays(bars, timeframe)
    masks = event_masks(arrays, timeframe)
    horizon = int(candidate["horizon_bars"])
    event_mask = masks.get(str(candidate["pattern_key"]))
    if event_mask is None:
        return np.asarray([]), np.asarray([]), np.asarray([])
    valid = valid_entry_indices(arrays, timeframe, horizon)
    signals = purge_overlapping(np.flatnonzero(event_mask & valid), horizon)
    entries = signals + 1
    exits = entries + horizon - 1
    returns = (arrays["close"][exits] - arrays["open"][entries]) / arrays["open"][entries]
    times = arrays["time"][entries]
    return returns, times, entries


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
    rows = []
    for candidate in candidates:
        bars = bridge.read_mt5_cache(cache_root, str(candidate["symbol"]), str(candidate["timeframe"]))
        raw_returns, times, _ = reconstruct_events(candidate, bars)
        days = np.asarray([
            datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc).date().isoformat()
            for value in times
        ])
        mask = (days >= test_start) & ((days <= test_end) if test_end else True)
        test_values = raw_returns[mask]
        metrics = directional_metrics(test_values, str(candidate["direction"]), notional, cost)
        folds_pct, worst_fold = fold_positive_pct(metrics["pnls"], 8)
        rows.append({
            "replication_id": candidate["replication_id"],
            "symbol": candidate["symbol"],
            "timeframe": candidate["timeframe"],
            "pattern_key": candidate["pattern_key"],
            "direction": candidate["direction"],
            "horizon_bars": candidate["horizon_bars"],
            "test_trades": metrics["trades"],
            "test_win_rate": round(metrics["win_rate"], 4),
            "test_ev_usd": round(metrics["ev_usd"], 6),
            "test_profit_factor": round(metrics["profit_factor"], 6),
            "test_positive_folds_pct": round(folds_pct, 2),
            "test_worst_fold_usd": round(worst_fold, 6),
            "test_p_value": metrics["p_value"],
            "test_holm_p": 1.0,
        })
    ordered = sorted(range(len(rows)), key=lambda index: float(rows[index]["test_p_value"]))
    running = 0.0
    count = len(rows)
    for rank, index in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * float(rows[index]["test_p_value"])))
        rows[index]["test_holm_p"] = running
    for row in rows:
        row["replicated"] = int(
            float(row["test_ev_usd"]) > 0.0
            and float(row["test_profit_factor"]) >= 1.10
            and float(row["test_positive_folds_pct"]) >= 62.5
            and float(row["test_holm_p"]) < 0.05
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    discover = subparsers.add_parser("discover")
    discover.add_argument("--cache-root", required=True)
    discover.add_argument("--symbols", required=True)
    discover.add_argument("--timeframe", default="H1")
    discover.add_argument("--train-end", default="2019-12-31")
    discover.add_argument("--validation-end", default="2021-12-31")
    discover.add_argument("--min-train", type=int, default=150)
    discover.add_argument("--min-validation", type=int, default=75)
    discover.add_argument("--q-limit", type=float, default=0.10)
    discover.add_argument("--max-per-symbol", type=int, default=3)
    discover.add_argument("--output", required=True)
    discover.add_argument("--frozen", required=True)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--cache-root", required=True)
    evaluate.add_argument("--frozen", required=True)
    evaluate.add_argument("--test-start", default="2022-01-01")
    evaluate.add_argument("--test-end", default="")
    evaluate.add_argument("--output", required=True)
    args = parser.parse_args()

    settings = {
        "commission_per_lot_usd": 7.0,
        "lot_notional_usd": 100000.0,
        "backtest_spread_bps": 0.8,
        "backtest_slippage_bps": 0.2,
    }
    notional = 5000.0
    cost = bridge.estimated_round_trip_cost(settings, notional)
    cache_root = Path(args.cache_root)

    if args.command == "discover":
        symbols = [value.strip().upper() for value in args.symbols.split(",") if value.strip()]
        rows: list[dict] = []
        for symbol in symbols:
            print(f"DISCOVER {symbol} {args.timeframe}", flush=True)
            rows.extend(discover_symbol(
                cache_root, symbol, args.timeframe.upper(), args.train_end,
                args.validation_end, args.min_train, args.min_validation, notional, cost,
            ))
        add_bh_fdr(rows, "validation_p_value", "validation_fdr_q")
        rows.sort(key=lambda row: (float(row["validation_fdr_q"]), -float(row["score"])))
        write_rows(Path(args.output), rows, ["symbol", "pattern_key"])
        frozen = freeze_candidates(rows, args.q_limit, args.max_per_symbol)
        payload = {
            "protocol": "direction and candidates selected on Train/Validation only; Test unopened",
            "train_end": args.train_end,
            "validation_end": args.validation_end,
            "fdr_q_limit": args.q_limit,
            "candidates": frozen,
        }
        Path(args.frozen).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8-sig")
        print(f"ROWS {len(rows)} FROZEN {len(frozen)}", flush=True)
        for row in frozen:
            print(row["replication_id"], row["validation_fdr_q"], row["validation_ev_usd"], flush=True)
        return 0

    rows = evaluate_frozen(
        Path(args.frozen), cache_root, args.test_start, args.test_end, notional, cost
    )
    write_rows(Path(args.output), rows, ["replication_id", "replicated"])
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
