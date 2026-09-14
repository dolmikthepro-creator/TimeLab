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
from research import search_symmetric_events as symmetric
from research import search_symbol_symmetric_events as symbol_search
from research import tick_recheck_weekday as tick_weekday


def floor_volume(value: float, minimum: float, step: float, maximum: float) -> float:
    if value < minimum or step <= 0.0:
        return 0.0
    volume = math.floor((value + 1e-12) / step) * step
    return min(maximum, volume)


def tick_bars(files: list[tuple[str, Path]], timeframe: str) -> list[dict]:
    minutes = bridge.TF_MINUTES[timeframe]
    bars: list[dict] = []
    for index, (_, path) in enumerate(files, start=1):
        bars.extend(bridge.parquet_file_to_bars(path, minutes))
        if index % 10 == 0 or index == len(files):
            print(f"BARS {index}/{len(files)}", flush=True)
    return bridge.normalize_bars(bars)


def candidate_events(candidate: dict, bars: list[dict]) -> list[dict]:
    timeframe = str(candidate["timeframe"])
    horizon = int(candidate["horizon_bars"])
    arrays = anomaly.bar_arrays(bars, timeframe)
    specs = symmetric.symmetric_specs(anomaly.event_masks(arrays, timeframe))
    family = str(candidate["pattern_family"])
    if family not in specs:
        return []
    positive, negative = specs[family]
    valid = anomaly.valid_entry_indices(arrays, timeframe, horizon)
    unambiguous = positive ^ negative
    signals = anomaly.purge_overlapping(
        np.flatnonzero((positive | negative) & unambiguous & valid), horizon
    )
    multiplier = 1.0 if candidate["behavior"] == "CONTINUATION" else -1.0
    duration_ms = horizon * bridge.TF_MINUTES[timeframe] * 60 * 1000
    events = []
    for signal in signals:
        entry = int(signal) + 1
        event_sign = 1.0 if positive[int(signal)] else -1.0
        events.append({
            "signal_time_ms": int(arrays["time"][int(signal)]),
            "entry_time_ms": int(arrays["time"][entry]),
            "exit_time_ms": int(arrays["time"][entry]) + duration_ms,
            "trade_sign": event_sign * multiplier,
            "atr_price": float(arrays["atr"][int(signal)]),
        })
    return events


def simulate_exact(
    files: list[tuple[str, Path]],
    events: list[dict],
    specification: dict,
    target_notional: float,
    commission_per_lot: float,
    slippage_bps: float,
) -> list[dict]:
    by_day: dict[str, list[dict]] = defaultdict(list)
    for event in events:
        day = datetime.fromtimestamp(
            int(event["entry_time_ms"]) / 1000.0, tz=timezone.utc
        ).date().isoformat()
        by_day[day].append(event)

    midpoint_snapshot = float(specification["midpoint"])
    notional_snapshot = float(specification["account_notional_per_lot"])
    tick_size = float(specification["tick_size"])
    tick_value = float(specification["tick_value_account_currency"])
    minimum = float(specification["minimum_volume_lots"])
    step = float(specification["volume_step_lots"])
    maximum = float(specification.get("maximum_volume_lots", 100.0))
    one_way_slippage = slippage_bps * 0.0001 * 0.5
    rows: list[dict] = []

    for file_index, (day, path) in enumerate(files, start=1):
        day_events = by_day.get(day, [])
        if not day_events:
            continue
        times, bids, asks = tick_weekday.read_ticks(path)
        if not len(times):
            continue
        for event in day_events:
            entry_index = int(np.searchsorted(times, int(event["entry_time_ms"]), side="left"))
            exit_index = int(np.searchsorted(times, int(event["exit_time_ms"]), side="left"))
            if entry_index >= len(times) or exit_index >= len(times) or exit_index <= entry_index:
                continue

            trade_sign = float(event["trade_sign"])
            if trade_sign > 0.0:
                entry_market = float(asks[entry_index])
                exit_market = float(bids[exit_index])
                entry_price = entry_market * (1.0 + one_way_slippage)
                exit_price = exit_market * (1.0 - one_way_slippage)
                direction = "LONG"
            else:
                entry_market = float(bids[entry_index])
                exit_market = float(asks[exit_index])
                entry_price = entry_market * (1.0 - one_way_slippage)
                exit_price = exit_market * (1.0 + one_way_slippage)
                direction = "SHORT"

            price_reference = (float(bids[entry_index]) + float(asks[entry_index])) * 0.5
            notional_per_lot = notional_snapshot * price_reference / midpoint_snapshot
            volume = floor_volume(target_notional / notional_per_lot, minimum, step, maximum)
            if volume <= 0.0:
                continue
            price_pnl = (exit_price - entry_price) * trade_sign / tick_size * tick_value * volume
            commission = commission_per_lot * volume
            pnl = price_pnl - commission
            atr_risk = float(event["atr_price"]) / tick_size * tick_value * volume
            spread_bps = (
                (float(asks[entry_index]) - float(bids[entry_index])) / price_reference * 10_000.0
            )
            rows.append({
                "day": day,
                "signal_time_utc": datetime.fromtimestamp(
                    int(event["signal_time_ms"]) / 1000.0, tz=timezone.utc
                ).isoformat(),
                "entry_time_utc": datetime.fromtimestamp(
                    int(times[entry_index]) / 1000.0, tz=timezone.utc
                ).isoformat(),
                "exit_time_utc": datetime.fromtimestamp(
                    int(times[exit_index]) / 1000.0, tz=timezone.utc
                ).isoformat(),
                "direction": direction,
                "entry_market": round(entry_market, 8),
                "exit_market": round(exit_market, 8),
                "entry_spread_bps": round(spread_bps, 6),
                "volume_lots": round(volume, 8),
                "actual_notional_usd": round(notional_per_lot * volume, 6),
                "commission_usd": round(commission, 6),
                "atr_price": round(float(event["atr_price"]), 8),
                "pnl_usd": round(pnl, 8),
                "r_multiple": round(pnl / atr_risk, 8) if atr_risk > 0.0 else 0.0,
            })
        if file_index % 10 == 0 or file_index == len(files):
            print(f"EXECUTION {file_index}/{len(files)}", flush=True)
    return rows


def summarize(rows: list[dict], event_count: int) -> dict:
    values = np.asarray([float(row["r_multiple"]) for row in rows], dtype=np.float64)
    pnls = np.asarray([float(row["pnl_usd"]) for row in rows], dtype=np.float64)
    result = symmetric.metric(values)
    fold_pct, worst_fold = symbol_search.temporal_fold_metrics(values, 8)
    ci_low, ci_high, p_value, block_length = symbol_search.block_bootstrap(
        values, seed=20260822, samples=10_000
    )
    monthly: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        monthly[str(row["day"])[:7]].append(float(row["r_multiple"]))
    monthly_means = {key: float(np.mean(value)) for key, value in sorted(monthly.items())}
    return {
        "events_from_tick_bars": event_count,
        "executed_trades": len(rows),
        "net_pnl_usd": round(float(np.sum(pnls)), 6),
        "ev_usd": round(float(np.mean(pnls)), 6) if len(pnls) else 0.0,
        "win_rate_pct": round(100.0 * float(np.mean(pnls > 0.0)), 2) if len(pnls) else 0.0,
        "avg_r": round(result["avg_r"], 8),
        "profit_factor": round(result["pf"], 8),
        "positive_folds_pct": round(fold_pct, 2),
        "worst_fold_r": round(worst_fold, 8),
        "block_length": block_length,
        "block_ci_low": round(ci_low, 8),
        "block_ci_high": round(ci_high, 8),
        "block_p_value": p_value,
        "monthly_avg_r": monthly_means,
        "replicated": int(
            len(rows) >= 150
            and result["avg_r"] > 0.0
            and result["pf"] >= 1.10
            and fold_pct >= 62.5
            and ci_low > 0.0
            and p_value < 0.05
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tick-root", required=True)
    parser.add_argument("--frozen", required=True)
    parser.add_argument("--cost-snapshot", required=True)
    parser.add_argument("--start", default="2026-04-01")
    parser.add_argument("--end", default="2026-08-07")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    frozen = json.loads(Path(args.frozen).read_text(encoding="utf-8-sig"))
    candidates = frozen.get("candidates", [])
    expected_digest = str(frozen.get("candidate_sha256", ""))
    if expected_digest != symbol_search.candidate_digest(candidates):
        raise ValueError("Frozen candidate digest mismatch")
    if len(candidates) != 1:
        raise ValueError("Exact tick recheck requires exactly one frozen candidate")
    candidate = candidates[0]
    snapshot = json.loads(Path(args.cost_snapshot).read_text(encoding="utf-8-sig"))
    specification = snapshot["symbols"][str(candidate["symbol"])]

    files = tick_weekday.indexed_files(
        Path(args.tick_root), str(candidate["symbol"]), args.start, args.end
    )
    if not files:
        raise RuntimeError(f"No read-only tick files for {candidate['symbol']}")
    bars = tick_bars(files, str(candidate["timeframe"]))
    events = candidate_events(candidate, bars)
    start_ms = int(datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc).timestamp() * 1000)
    events = [event for event in events if start_ms <= int(event["entry_time_ms"]) < end_ms + 86_400_000]
    rows = simulate_exact(
        files,
        events,
        specification,
        float(snapshot["target_notional_usd"]),
        float(snapshot["commission_per_lot_usd_round_trip"]),
        float(specification["slippage_bps"]),
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["day", "pnl_usd", "r_multiple"]
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    result = summarize(rows, len(events))
    result.update({
        "replication_id": candidate["replication_id"],
        "candidate_tier": candidate["candidate_tier"],
        "candidate_sha256": expected_digest,
        "symbol": candidate["symbol"],
        "timeframe": candidate["timeframe"],
        "pattern_family": candidate["pattern_family"],
        "behavior": candidate["behavior"],
        "horizon_bars": candidate["horizon_bars"],
        "tick_files_read_only": len(files),
        "tick_bars": len(bars),
        "period": f"{args.start}..{args.end}",
    })
    summary_path = output.with_name(output.stem + "_summary.json")
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
