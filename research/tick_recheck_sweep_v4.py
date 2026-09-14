from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge
from research import search_high_accuracy_patterns as search
from research import spike_retrace_strategy_test as base
from research import tick_recheck_weekday as tick_source


HOUR_MS = 3_600_000


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream, delimiter=";")]


def parse_utc(value: str) -> int:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.astimezone(timezone.utc).timestamp() * 1000)


def signal_atr(cache_root: Path, symbol: str, signal_date: str) -> float | None:
    bars = search.modern_filter(bridge.read_mt5_cache(cache_root, symbol, "D1"), "D1")
    arrays = search.enrich_arrays(bars, "D1")
    timestamp = int(datetime.strptime(signal_date, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
    index = int(np.searchsorted(arrays["time"], timestamp, side="left"))
    if index >= len(arrays["time"]) or int(arrays["time"][index]) != timestamp:
        return None
    value = float(arrays["atr"][index])
    return value if np.isfinite(value) and value > 0.0 else None


def combined_ticks(files: list[tuple[str, Path]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    chunks = [tick_source.read_ticks(path) for _, path in files]
    chunks = [chunk for chunk in chunks if len(chunk[0])]
    if not chunks:
        empty = np.asarray([], dtype=np.float64)
        return empty.astype(np.int64), empty, empty
    times = np.concatenate([chunk[0] for chunk in chunks])
    bids = np.concatenate([chunk[1] for chunk in chunks])
    asks = np.concatenate([chunk[2] for chunk in chunks])
    if len(times) > 1 and np.any(times[1:] < times[:-1]):
        order = np.argsort(times, kind="stable")
        times, bids, asks = times[order], bids[order], asks[order]
    return times, bids, asks


def executable_short(
    entry_bid: float,
    entry_ask: float,
    exit_bid: float,
    exit_ask: float,
    atr: float,
) -> dict:
    entry_mid = 0.5 * (entry_bid + entry_ask)
    exit_mid = 0.5 * (exit_bid + exit_ask)
    return {
        "midpoint_move_atr": (entry_mid - exit_mid) / atr,
        "executable_move_atr": (entry_bid - exit_ask) / atr,
        "midpoint_hit": int(exit_mid < entry_mid),
        "executable_hit": int(exit_ask < entry_bid),
        "entry_spread_bps": (entry_ask - entry_bid) / entry_mid * 10_000.0,
        "exit_spread_bps": (exit_ask - exit_bid) / exit_mid * 10_000.0,
    }


def recheck_event(
    event: dict,
    tick_root: Path,
    cache_root: Path,
    tick_start: str,
    tick_end: str,
) -> dict:
    symbol = event["symbol"]
    entry_ms = parse_utc(event["entry_utc"])
    result = {
        "signal_id": event["signal_id"],
        "symbol": symbol,
        "signal_date": event["signal_date"],
        "entry_utc": event["entry_utc"],
        "mt5_close_atr": float(event["close_atr"]),
        "mt5_net_atr": float(event["net_atr"]),
        "status": "not_covered",
    }
    entry_day = datetime.fromtimestamp(entry_ms / 1000.0, tz=timezone.utc).date().isoformat()
    if not (tick_start <= entry_day <= tick_end):
        return result
    files = tick_source.indexed_files(tick_root, symbol, tick_start, tick_end)
    if not files:
        result["status"] = "no_tick_files"
        return result
    bars = tick_source.hourly_bid_bars(files)
    bar_times = np.asarray([int(bar["time"]) for bar in bars], dtype=np.int64)
    entry_bar = int(np.searchsorted(bar_times, entry_ms, side="left"))
    if entry_bar >= len(bar_times) or int(bar_times[entry_bar]) != entry_ms:
        result["status"] = "entry_hour_missing"
        return result
    exit_bar = entry_bar + 23
    if exit_bar >= len(bar_times):
        result["status"] = "horizon_not_covered"
        return result
    exit_ms = int(bar_times[exit_bar]) + HOUR_MS
    times, bids, asks = combined_ticks(files)
    entry_tick = int(np.searchsorted(times, entry_ms, side="left"))
    exit_tick = int(np.searchsorted(times, exit_ms, side="left"))
    if entry_tick >= len(times) or exit_tick >= len(times):
        result["status"] = "exact_tick_missing"
        return result
    if int(times[entry_tick]) >= entry_ms + HOUR_MS:
        result["status"] = "entry_tick_delayed_over_hour"
        return result
    if int(times[exit_tick]) >= exit_ms + HOUR_MS:
        result["status"] = "exit_tick_delayed_over_hour"
        return result
    atr = signal_atr(cache_root, symbol, event["signal_date"])
    if atr is None:
        result["status"] = "d1_atr_missing"
        return result
    execution = executable_short(
        float(bids[entry_tick]), float(asks[entry_tick]),
        float(bids[exit_tick]), float(asks[exit_tick]), atr,
    )
    result.update({
        "status": "exact_bid_ask",
        "exit_utc": datetime.fromtimestamp(exit_ms / 1000.0, tz=timezone.utc).isoformat(),
        "entry_tick_utc": datetime.fromtimestamp(int(times[entry_tick]) / 1000.0, tz=timezone.utc).isoformat(),
        "exit_tick_utc": datetime.fromtimestamp(int(times[exit_tick]) / 1000.0, tz=timezone.utc).isoformat(),
        "d1_atr": atr,
        **execution,
    })
    return result


def report_lines(rows: list[dict], tick_start: str, tick_end: str, variant: str) -> list[str]:
    exact = [row for row in rows if row["status"] == "exact_bid_ask"]
    midpoint_hit = 100.0 * sum(int(row["midpoint_hit"]) for row in exact) / len(exact) if exact else 0.0
    executable_hit = 100.0 * sum(int(row["executable_hit"]) for row in exact) / len(exact) if exact else 0.0
    midpoint_mean = float(np.mean([float(row["midpoint_move_atr"]) for row in exact])) if exact else 0.0
    executable_mean = float(np.mean([float(row["executable_move_atr"]) for row in exact])) if exact else 0.0
    lines = [
        f"# Tick recheck — {variant}",
        "",
        "## Итог",
        "",
        f"- Read-only tick archive: **{tick_start}…{tick_end}**.",
        f"- Кандидатов на уже просмотренном участке: **{len(rows)}**; полностью покрыто: **{len(exact)}**.",
        f"- Midpoint Hit: **{midpoint_hit:.1f}%**, mean: **{midpoint_mean:+.3f} ATR**.",
        f"- Исполнимый bid→ask Hit: **{executable_hit:.1f}%**, mean: **{executable_mean:+.3f} ATR**.",
        "- Это техническая проверка исполнения на малой уже просмотренной выборке, а не новый forward.",
        "",
        "## События",
        "",
        "| Сигнал | Статус | MT5 net ATR | Tick midpoint ATR | Tick bid→ask ATR | Entry spread bps |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["status"] == "exact_bid_ask":
            lines.append(
                f"| {row['signal_id']} | exact | {row['mt5_net_atr']:+.3f} | "
                f"{row['midpoint_move_atr']:+.3f} | {row['executable_move_atr']:+.3f} | "
                f"{row['entry_spread_bps']:.3f} |"
            )
        else:
            lines.append(
                f"| {row['signal_id']} | {row['status']} | {row['mt5_net_atr']:+.3f} | — | — | — |"
            )
    lines.extend([
        "",
        "Метод: SHORT открывается по первому bid-тику после H1 entry; закрывается по первому ask-тику после 24-го реально существующего рыночного H1-бара. Выходные часы не считаются.",
    ])
    return lines


def run(args: argparse.Namespace) -> None:
    observations = read_rows(Path(args.observations).resolve())
    selected = [
        row for row in observations
        if row.get("variant") == args.variant
        and int(float(row.get("split", -1))) == 4
        and int(float(row.get("horizon", 0))) == 24
    ]
    selected.sort(key=lambda row: (row["signal_date"], row["symbol"]))
    rows = [
        recheck_event(
            event,
            # Keep the user-supplied archive path lexical.  On this machine the
            # Release directory is a junction whose resolved target is Debug;
            # resolving it also changes which sibling SQLite index is opened.
            Path(args.tick_root).absolute(),
            Path(args.cache_root).resolve(),
            args.tick_start,
            args.tick_end,
        )
        for event in selected
    ]
    output_path = Path(args.output).resolve()
    base.write_csv(output_path, rows)
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(report_lines(rows, args.tick_start, args.tick_end, args.variant)),
        encoding="utf-8",
    )
    exact = [row for row in rows if row["status"] == "exact_bid_ask"]
    print(f"TICK_RECHECK candidates={len(rows)} exact={len(exact)}", flush=True)
    print(f"REPORT {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact bid/ask tick recheck for the selected sweep v4 candidate")
    parser.add_argument("--observations", required=True)
    parser.add_argument("--tick-root", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--variant", default="atrtrend_upper_sweep")
    parser.add_argument("--tick-start", default="2026-04-01")
    parser.add_argument("--tick-end", default="2026-08-21")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
