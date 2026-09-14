from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge


def indexed_files(tick_root: Path, symbol: str, start: str, end: str) -> list[tuple[str, Path]]:
    database = tick_root.parent / "range_revert_ticks.db"
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    rows = connection.execute(
        "select TradeDate, FilePath from TickFiles "
        "where upper(Symbol)=upper(?) and Status='OK' and TradeDate>=? and TradeDate<=? order by TradeDate",
        (symbol, start, end),
    ).fetchall()
    connection.close()
    output = []
    for day, value in rows:
        path = Path(value)
        if not path.is_absolute():
            path = tick_root / path
        if path.is_file():
            output.append((str(day), path))
    return output


def read_ticks(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = pq.read_table(path, columns=["time_msc", "bid", "ask"])
    time = table.column("time_msc").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    bid = table.column("bid").combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    ask = table.column("ask").combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    valid = (time > 0) & np.isfinite(bid) & np.isfinite(ask) & (bid > 0.0) & (ask >= bid)
    time, bid, ask = time[valid], bid[valid], ask[valid]
    if len(time) > 1 and np.any(time[1:] < time[:-1]):
        order = np.argsort(time, kind="stable")
        time, bid, ask = time[order], bid[order], ask[order]
    return time, bid, ask


def hourly_bid_bars(files: list[tuple[str, Path]]) -> list[dict]:
    bars: list[dict] = []
    for _, path in files:
        time, bid, _ = read_ticks(path)
        if not len(time):
            continue
        hour = time // 3_600_000
        boundaries = np.flatnonzero(np.concatenate(([True], hour[1:] != hour[:-1], [True])))
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            values = bid[left:right]
            if not len(values):
                continue
            bars.append({
                "time": int(hour[left] * 3_600_000),
                "open": float(values[0]),
                "high": float(np.max(values)),
                "low": float(np.min(values)),
                "close": float(values[-1]),
                "volume": float(len(values)),
            })
    return bridge.normalize_bars(bars)


def floor_volume(value: float, minimum: float, step: float) -> float:
    if value < minimum or step <= 0.0:
        return 0.0
    steps = math.floor((value - minimum + 1e-12) / step)
    return minimum + steps * step


def simulate(
    files: list[tuple[str, Path]],
    bars: list[dict],
    weekday: int,
    start_minute: int,
    duration_minutes: int,
    sl_atr: float,
    tp_atr: float,
    exposure_usd: float,
    contract_size: float,
    commission_per_lot: float,
    volume_min: float,
    volume_step: float,
) -> list[dict]:
    atr = bridge.compute_atr_price_values(bars, 60)
    bar_index = {int(bar["time"]): index for index, bar in enumerate(bars)}
    rows = []
    for day, path in files:
        date = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if date.weekday() != weekday:
            continue
        entry_time = int((date + timedelta(minutes=start_minute)).timestamp() * 1000)
        close_time = int((date + timedelta(minutes=start_minute + duration_minutes)).timestamp() * 1000)
        hour_index = bar_index.get(entry_time)
        if hour_index is None:
            continue
        atr_price = bridge.atr_before_entry(atr, hour_index)
        if atr_price is None or atr_price <= 0.0:
            continue

        time, bid, ask = read_ticks(path)
        entry_tick = int(np.searchsorted(time, entry_time, side="left"))
        end_tick = int(np.searchsorted(time, close_time, side="left"))
        if entry_tick >= len(time) or end_tick <= entry_tick:
            continue
        entry_price = float(ask[entry_tick])
        raw_volume = exposure_usd / (contract_size * entry_price)
        volume = floor_volume(raw_volume, volume_min, volume_step)
        if volume <= 0.0:
            continue
        stop_price = entry_price - sl_atr * atr_price
        take_price = entry_price + tp_atr * atr_price
        path_bid = bid[entry_tick:end_tick]
        stop_hits = np.flatnonzero(path_bid <= stop_price)
        take_hits = np.flatnonzero(path_bid >= take_price)
        stop_position = int(stop_hits[0]) if len(stop_hits) else len(path_bid) + 1
        take_position = int(take_hits[0]) if len(take_hits) else len(path_bid) + 1
        if stop_position < take_position:
            relative_exit = stop_position
            exit_price = float(path_bid[relative_exit])
            reason = "SL"
        elif take_position < stop_position:
            relative_exit = take_position
            exit_price = float(path_bid[relative_exit])
            reason = "TP"
        else:
            relative_exit = len(path_bid) - 1
            exit_price = float(path_bid[relative_exit])
            reason = "TIME"
        exit_tick = entry_tick + relative_exit
        commission = commission_per_lot * volume
        pnl = (exit_price - entry_price) * contract_size * volume - commission
        risk_usd = sl_atr * atr_price * contract_size * volume
        rows.append({
            "date": day,
            "entry_time_utc": datetime.fromtimestamp(int(time[entry_tick]) / 1000.0, tz=timezone.utc).isoformat(),
            "exit_time_utc": datetime.fromtimestamp(int(time[exit_tick]) / 1000.0, tz=timezone.utc).isoformat(),
            "entry_ask": round(entry_price, 6),
            "exit_bid": round(exit_price, 6),
            "entry_spread": round(entry_price - float(bid[entry_tick]), 6),
            "atr24": round(float(atr_price), 6),
            "volume_lots": round(volume, 4),
            "commission_usd": round(commission, 6),
            "exit_reason": reason,
            "pnl_usd": round(pnl, 6),
            "r_multiple": round(pnl / risk_usd, 6) if risk_usd > 0.0 else 0.0,
        })
    return rows


def summary(rows: list[dict]) -> dict:
    values = [float(row["r_multiple"]) for row in rows]
    pnls = [float(row["pnl_usd"]) for row in rows]
    average_r, profit_factor, drawdown = bridge.risk_statistics(values)
    low, high = bridge.block_bootstrap_mean_ci(values, 1, 10000, 260821) if values else (0.0, 0.0)
    return {
        "trades": len(rows),
        "net_pnl_usd": round(sum(pnls), 6),
        "ev_usd": round(sum(pnls) / len(pnls), 6) if pnls else 0.0,
        "win_rate_pct": round(100.0 * sum(value > 0.0 for value in pnls) / len(pnls), 2) if pnls else 0.0,
        "avg_r": round(average_r, 6),
        "profit_factor": round(profit_factor, 6) if math.isfinite(profit_factor) else "inf",
        "max_drawdown_r": round(drawdown, 6),
        "block_ci_low": round(low, 6),
        "block_ci_high": round(high, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tick-root", required=True)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--start", default="2026-04-01")
    parser.add_argument("--end", default="2026-08-31")
    parser.add_argument("--weekday", type=int, default=4)
    parser.add_argument("--start-minute", type=int, default=120)
    parser.add_argument("--duration-minutes", type=int, default=660)
    parser.add_argument("--sl-atr", type=float, default=4.0)
    parser.add_argument("--tp-atr", type=float, default=5.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    files = indexed_files(Path(args.tick_root), args.symbol, args.start, args.end)
    bars = hourly_bid_bars(files)
    rows = simulate(
        files, bars, args.weekday, args.start_minute, args.duration_minutes,
        args.sl_atr, args.tp_atr, 5000.0, 100.0, 7.0, 0.01, 0.01,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["date", "pnl_usd", "r_multiple"]
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    result = summary(rows)
    result.update({
        "symbol": args.symbol,
        "files_read_only": len(files),
        "hourly_bars": len(bars),
        "period": f"{args.start}..{args.end}",
    })
    output.with_name(output.stem + "_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8-sig"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
