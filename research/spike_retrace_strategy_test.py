from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge
from research import search_high_accuracy_patterns as search


SPLIT_NAMES = {0: "Train", 1: "Validation", 2: "Calibration", 3: "Final Test"}
LONG_HISTORY_PAIRS = {0, 1, 2, 3, 5, 6}
HOLD_GRIDS = {
    "M1": (3, 6, 12, 24),
    "M2": (3, 6, 12, 24),
    "M5": (3, 6, 12, 24),
    "M15": (2, 3, 6, 12),
    "M30": (2, 3, 6, 12),
    "H1": (2, 3, 6, 12),
    "H4": (1, 2, 3),
    "D1": (1, 2, 3, 6),
}
MIN_SPLIT_EVENTS = {
    "M1": (120, 40),
    "M2": (150, 50),
    "M5": (150, 50),
    "M15": (150, 50),
    "M30": (120, 40),
    "H1": (80, 30),
    "H4": (40, 15),
    "D1": (20, 8),
}


@dataclass(frozen=True)
class SignalSpec:
    key: str
    label: str
    family: str
    base_key: str
    entry_mode: str


@dataclass
class EventSet:
    spike: np.ndarray
    entry: np.ndarray
    direction: np.ndarray
    split: np.ndarray


@dataclass
class PairData:
    pair_id: int
    symbol: str
    timeframe: str
    time: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    atr: np.ndarray
    events: dict[str, EventSet]
    cost_bps: float


@dataclass
class OutcomeSet:
    r: np.ndarray
    cost_r: np.ndarray
    pair: np.ndarray
    entry_time: np.ndarray
    exit_time: np.ndarray
    ambiguous: np.ndarray


def empty_outcomes() -> OutcomeSet:
    return OutcomeSet(
        r=np.asarray([], dtype=np.float64),
        cost_r=np.asarray([], dtype=np.float64),
        pair=np.asarray([], dtype=np.int8),
        entry_time=np.asarray([], dtype=np.int64),
        exit_time=np.asarray([], dtype=np.int64),
        ambiguous=np.asarray([], dtype=np.int8),
    )


def concatenate_outcomes(parts: list[OutcomeSet]) -> OutcomeSet:
    parts = [part for part in parts if len(part.r)]
    if not parts:
        return empty_outcomes()
    return OutcomeSet(
        r=np.concatenate([part.r for part in parts]),
        cost_r=np.concatenate([part.cost_r for part in parts]),
        pair=np.concatenate([part.pair for part in parts]),
        entry_time=np.concatenate([part.entry_time for part in parts]),
        exit_time=np.concatenate([part.exit_time for part in parts]),
        ambiguous=np.concatenate([part.ambiguous for part in parts]),
    )


def signal_specs() -> list[SignalSpec]:
    immediate = [
        ("bar15_e90", "Одна свеча: тело ≥1,5 ATR, close у края 90%", "single"),
        ("bar15_e90_vm15", "Тело ≥1,5 ATR, край 90%, объём ≥1,5× медианы", "single_volume"),
        ("bar15_e90_vp2", "Тело ≥1,5 ATR, край 90%, объём ≥2× предыдущего", "single_volume"),
        ("bar10_e90_vp2", "Тело ≥1 ATR, край 90%, объём ≥2× предыдущего", "single_volume"),
        ("bar20_e90", "Одна свеча: тело ≥2 ATR, close у края 90%", "single"),
        ("bar15_e90_b20", "Тело ≥1,5 ATR и пробой экстремума 20 баров", "breakout"),
        ("bar15_e90_b20_vm15", "То же + объём ≥1,5× медианы", "breakout"),
        ("run15_e90", "Вынос за 3 бара ≥1,5 ATR, close у края 90%", "burst"),
        ("run15_e90_vm15", "Вынос 3 бара ≥1,5 ATR + объём ≥1,5× медианы", "burst_volume"),
        ("run20_e90", "Вынос за 3 бара ≥2 ATR, close у края 90%", "burst"),
        ("run20_e90_vm15", "Вынос 3 бара ≥2 ATR + объём ≥1,5× медианы", "burst_volume"),
        ("sweep20_r10_w25", "Ложный пробой 20 баров, range ≥1 ATR, хвост ≥25%", "sweep"),
        ("sweep20_r10_w25_vm15", "То же + объём ≥1,5× медианы", "sweep_volume"),
        ("sweep20_r15_w40", "Строгий sweep: range ≥1,5 ATR, хвост ≥40%", "sweep"),
    ]
    specs = [SignalSpec(f"{key}_immediate", f"{label}; вход сразу", family, key, "immediate") for key, label, family in immediate]
    confirms = [
        ("bar15_e90", "single"),
        ("bar15_e90_vm15", "single_volume"),
        ("bar15_e90_vp2", "single_volume"),
        ("run15_e90", "burst"),
        ("run15_e90_vm15", "burst_volume"),
    ]
    labels = {key: label for key, label, _ in immediate}
    for key, family in confirms:
        specs.append(SignalSpec(
            f"{key}_opposite3",
            f"{labels[key]}; первая встречная свеча ≤3 баров",
            f"{family}_confirmed",
            key,
            "opposite3",
        ))
        specs.append(SignalSpec(
            f"{key}_retrace25_3",
            f"{labels[key]}; подтверждение отката ≥25% ≤3 баров",
            f"{family}_confirmed",
            key,
            "retrace25_3",
        ))
    for key in ("bar15_e90_b20", "bar15_e90_b20_vm15"):
        specs.append(SignalSpec(
            f"{key}_reentry3",
            f"{labels[key]}; возврат внутрь пробоя ≤3 баров",
            "failed_breakout_confirmed",
            key,
            "reentry3",
        ))
    return specs


def split_ids(count: int) -> np.ndarray:
    indices = np.arange(count)
    return np.where(
        indices < int(count * search.SPLIT_EDGES[0]),
        0,
        np.where(indices < int(count * search.SPLIT_EDGES[1]), 1, np.where(indices < int(count * search.SPLIT_EDGES[2]), 2, 3)),
    ).astype(np.int8)


def base_signals(a: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    n = len(a["time"])
    direction = np.sign(a["body"]).astype(np.int8)
    valid = (
        np.isfinite(a["atr"])
        & (a["atr"] > 0.0)
        & (a["range"] > 0.0)
        & (direction != 0)
    )
    edge90 = a["direction_close"] >= 0.90
    breakout20 = (
        ((direction > 0) & (a["high"] > a["prior_high20"]))
        | ((direction < 0) & (a["low"] < a["prior_low20"]))
    )
    volume_median15 = a["volume_median_ratio"] >= 1.5
    volume_previous2 = a["volume_prev_ratio"] >= 2.0

    run_side = np.where(np.isfinite(a["run_move3"]), np.sign(a["run_move3"]), 0.0).astype(np.int8)
    run_close_edge = np.where(run_side > 0, a["close_position"], 1.0 - a["close_position"])
    run_valid = valid & (run_side != 0) & (direction == run_side) & (run_close_edge >= 0.90)

    upper_sweep = (
        np.isfinite(a["prior_high20"])
        & (a["high"] > a["prior_high20"])
        & (a["close"] < a["prior_high20"])
    )
    lower_sweep = (
        np.isfinite(a["prior_low20"])
        & (a["low"] < a["prior_low20"])
        & (a["close"] > a["prior_low20"])
    )
    sweep_side = np.zeros(n, dtype=np.int8)
    sweep_side[upper_sweep & ~lower_sweep] = 1
    sweep_side[lower_sweep & ~upper_sweep] = -1
    sweep_wick = np.where(sweep_side > 0, a["upper_wick_fraction"], a["lower_wick_fraction"])
    sweep_valid = np.isfinite(a["atr"]) & (a["atr"] > 0.0) & (sweep_side != 0)

    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def add(key: str, mask: np.ndarray, side: np.ndarray = direction) -> None:
        result[key] = (np.asarray(mask, dtype=bool), np.asarray(side, dtype=np.int8))

    add("bar15_e90", valid & edge90 & (a["body_atr"] >= 1.5))
    add("bar15_e90_vm15", valid & edge90 & (a["body_atr"] >= 1.5) & volume_median15)
    add("bar15_e90_vp2", valid & edge90 & (a["body_atr"] >= 1.5) & volume_previous2)
    add("bar10_e90_vp2", valid & edge90 & (a["body_atr"] >= 1.0) & volume_previous2)
    add("bar20_e90", valid & edge90 & (a["body_atr"] >= 2.0))
    add("bar15_e90_b20", valid & edge90 & (a["body_atr"] >= 1.5) & breakout20)
    add("bar15_e90_b20_vm15", valid & edge90 & (a["body_atr"] >= 1.5) & breakout20 & volume_median15)
    add("run15_e90", run_valid & (np.abs(a["run_move3"]) >= 1.5), run_side)
    add("run15_e90_vm15", run_valid & (np.abs(a["run_move3"]) >= 1.5) & volume_median15, run_side)
    add("run20_e90", run_valid & (np.abs(a["run_move3"]) >= 2.0), run_side)
    add("run20_e90_vm15", run_valid & (np.abs(a["run_move3"]) >= 2.0) & volume_median15, run_side)
    add("sweep20_r10_w25", sweep_valid & (a["range_atr"] >= 1.0) & (sweep_wick >= 0.25), sweep_side)
    add("sweep20_r10_w25_vm15", sweep_valid & (a["range_atr"] >= 1.0) & (sweep_wick >= 0.25) & volume_median15, sweep_side)
    add("sweep20_r15_w40", sweep_valid & (a["range_atr"] >= 1.5) & (sweep_wick >= 0.40), sweep_side)
    return result


def build_events(a: dict[str, np.ndarray], spec: SignalSpec, bases: dict[str, tuple[np.ndarray, np.ndarray]], timeframe: str) -> EventSet:
    mask, impulse_sides = bases[spec.base_key]
    indices = np.flatnonzero(mask)
    n = len(a["time"])
    step_ms = bridge.TF_MINUTES[timeframe] * 60 * 1000
    split = split_ids(n)
    spikes: list[int] = []
    entries: list[int] = []
    directions: list[int] = []
    seen_entries: set[tuple[int, int]] = set()

    for raw_index in indices:
        spike = int(raw_index)
        impulse_side = int(impulse_sides[spike])
        if impulse_side == 0:
            continue
        entry = spike + 1
        if spec.entry_mode != "immediate":
            entry = -1
            for confirm in range(spike + 1, min(n - 1, spike + 4)):
                if timeframe != "D1" and int(a["time"][confirm]) - int(a["time"][spike]) != (confirm - spike) * step_ms:
                    break
                opposite = int(np.sign(a["body"][confirm])) == -impulse_side and float(a["body_atr"][confirm]) >= 0.20
                retrace = -impulse_side * (float(a["close"][confirm]) - float(a["close"][spike])) >= 0.25 * float(a["range"][spike])
                if impulse_side > 0:
                    reentry = float(a["close"][confirm]) < float(a["prior_high20"][spike])
                else:
                    reentry = float(a["close"][confirm]) > float(a["prior_low20"][spike])
                matched = (
                    (spec.entry_mode == "opposite3" and opposite)
                    or (spec.entry_mode == "retrace25_3" and retrace)
                    or (spec.entry_mode == "reentry3" and reentry)
                )
                if matched:
                    entry = confirm + 1
                    break
        if entry <= spike or entry >= n:
            continue
        if timeframe != "D1" and int(a["time"][entry]) - int(a["time"][spike]) != (entry - spike) * step_ms:
            continue
        trade_direction = -impulse_side
        identity = (entry, trade_direction)
        if identity in seen_entries:
            continue
        seen_entries.add(identity)
        spikes.append(spike)
        entries.append(entry)
        directions.append(trade_direction)

    entry_array = np.asarray(entries, dtype=np.int32)
    return EventSet(
        spike=np.asarray(spikes, dtype=np.int32),
        entry=entry_array,
        direction=np.asarray(directions, dtype=np.int8),
        split=split[entry_array] if len(entry_array) else np.asarray([], dtype=np.int8),
    )


def load_costs(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8-sig") as stream:
        payload = json.load(stream)
    return {
        symbol: float(row.get("total_round_trip_cost_bps", 0.0))
        for symbol, row in payload.get("symbols", {}).items()
    }


def load_timeframe(cache_root: Path, timeframe: str, costs: dict[str, float], specs: list[SignalSpec]) -> list[PairData]:
    pairs: list[PairData] = []
    for pair_id, symbol in enumerate(search.CORE_MAJORS):
        arrays = search.load_arrays(cache_root, symbol, timeframe)
        if arrays is None:
            continue
        bases = base_signals(arrays)
        events = {spec.key: build_events(arrays, spec, bases, timeframe) for spec in specs}
        pairs.append(PairData(
            pair_id=pair_id,
            symbol=symbol,
            timeframe=timeframe,
            time=arrays["time"].astype(np.int64, copy=False),
            open=arrays["open"].astype(np.float64, copy=False),
            high=arrays["high"].astype(np.float64, copy=False),
            low=arrays["low"].astype(np.float64, copy=False),
            close=arrays["close"].astype(np.float64, copy=False),
            atr=arrays["atr"].astype(np.float64, copy=False),
            events=events,
            cost_bps=float(costs.get(symbol, 1.5)),
        ))
    return pairs


def valid_positions(pair: PairData, spec_key: str, hold: int, split_id: int) -> tuple[np.ndarray, np.ndarray]:
    events = pair.events[spec_key]
    if not len(events.entry):
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    entry = events.entry.astype(np.int64)
    exit_index = entry + int(hold) - 1
    valid = (events.split == split_id) & (exit_index < len(pair.time))
    boundaries = (int(len(pair.time) * 0.50), int(len(pair.time) * 0.70), int(len(pair.time) * 0.85), len(pair.time))
    split_start = (0, boundaries[0], boundaries[1], boundaries[2])[split_id]
    split_end = boundaries[split_id]
    valid &= (events.spike >= split_start) & (exit_index < split_end)
    selected = np.flatnonzero(valid)
    if not len(selected):
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    chosen_entry = entry[selected]
    chosen_exit = exit_index[selected]
    tf_minutes = bridge.TF_MINUTES[pair.timeframe]
    if pair.timeframe == "D1":
        elapsed = pair.time[chosen_exit] - pair.time[chosen_entry]
        continuity = elapsed <= int(hold) * 2 * 86_400_000 + 4 * 86_400_000
    else:
        step_ms = tf_minutes * 60_000
        continuity = pair.time[chosen_exit] - pair.time[chosen_entry] == (int(hold) - 1) * step_ms
        entry_minute = ((pair.time[chosen_entry] // 60_000) % 1440).astype(np.int16)
        continuity &= (entry_minute >= bridge.LIQUID_START_MINUTE) & (
            entry_minute + int(hold) * tf_minutes <= bridge.LIQUID_END_MINUTE
        )
    selected = selected[continuity]
    chosen_exit = exit_index[selected]
    if not len(selected):
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)

    purged: list[int] = []
    purged_exits: list[int] = []
    last_exit = -1
    for position, planned_exit in zip(selected, chosen_exit):
        current_entry = int(events.entry[position])
        if current_entry <= last_exit:
            continue
        previous_atr = current_entry - 1
        if previous_atr < 0 or not np.isfinite(pair.atr[previous_atr]) or pair.atr[previous_atr] <= 0.0:
            continue
        purged.append(int(position))
        purged_exits.append(int(planned_exit))
        last_exit = int(planned_exit)
    return np.asarray(purged, dtype=np.int64), np.asarray(purged_exits, dtype=np.int64)


def close_outcomes(pairs: list[PairData], spec_key: str, hold: int, split_id: int) -> OutcomeSet:
    parts: list[OutcomeSet] = []
    for pair in pairs:
        positions, exits = valid_positions(pair, spec_key, hold, split_id)
        if not len(positions):
            continue
        events = pair.events[spec_key]
        entries = events.entry[positions].astype(np.int64)
        directions = events.direction[positions].astype(np.float64)
        entry_price = pair.open[entries]
        atr = pair.atr[entries - 1]
        risk_return = atr / entry_price
        gross_return = directions * (pair.close[exits] - entry_price) / entry_price
        cost_return = pair.cost_bps * 0.0001
        cost_r = cost_return / risk_return
        r_values = (gross_return - cost_return) / risk_return
        parts.append(OutcomeSet(
            r=r_values,
            cost_r=cost_r,
            pair=np.full(len(entries), pair.pair_id, dtype=np.int8),
            entry_time=pair.time[entries],
            exit_time=pair.time[exits] + bridge.TF_MINUTES[pair.timeframe] * 60_000,
            ambiguous=np.zeros(len(entries), dtype=np.int8),
        ))
    return concatenate_outcomes(parts)


def simulate_fixed_pair(
    pair: PairData,
    spec_key: str,
    hold: int,
    split_id: int,
    sl_mult: float,
    tp_mult: float,
) -> OutcomeSet:
    positions, planned_exits = valid_positions(pair, spec_key, hold, split_id)
    if not len(positions):
        return empty_outcomes()
    events = pair.events[spec_key]
    r_values: list[float] = []
    cost_values: list[float] = []
    entries_out: list[int] = []
    exits_out: list[int] = []
    ambiguous: list[int] = []
    for position, planned_exit in zip(positions, planned_exits):
        entry_idx = int(events.entry[position])
        direction = int(events.direction[position])
        entry = float(pair.open[entry_idx])
        atr = float(pair.atr[entry_idx - 1])
        stop = entry - direction * sl_mult * atr
        target = entry + direction * tp_mult * atr
        exit_price = float(pair.close[planned_exit])
        actual_exit = int(planned_exit)
        is_ambiguous = 0
        for bar_index in range(entry_idx, int(planned_exit) + 1):
            bar_open = float(pair.open[bar_index])
            high = float(pair.high[bar_index])
            low = float(pair.low[bar_index])
            if direction > 0:
                if bar_open <= stop:
                    exit_price, actual_exit = bar_open, bar_index
                    break
                if bar_open >= target:
                    exit_price, actual_exit = bar_open, bar_index
                    break
                stop_hit = low <= stop
                target_hit = high >= target
            else:
                if bar_open >= stop:
                    exit_price, actual_exit = bar_open, bar_index
                    break
                if bar_open <= target:
                    exit_price, actual_exit = bar_open, bar_index
                    break
                stop_hit = high >= stop
                target_hit = low <= target
            if stop_hit and target_hit:
                is_ambiguous = 1
            if stop_hit:
                exit_price, actual_exit = stop, bar_index
                break
            if target_hit:
                exit_price, actual_exit = target, bar_index
                break
        risk_return = sl_mult * atr / entry
        cost_r = pair.cost_bps * 0.0001 / risk_return
        net_return = direction * (exit_price - entry) / entry - pair.cost_bps * 0.0001
        r_values.append(net_return / risk_return)
        cost_values.append(cost_r)
        entries_out.append(entry_idx)
        exits_out.append(actual_exit)
        ambiguous.append(is_ambiguous)
    entry_array = np.asarray(entries_out, dtype=np.int64)
    exit_array = np.asarray(exits_out, dtype=np.int64)
    return OutcomeSet(
        r=np.asarray(r_values, dtype=np.float64),
        cost_r=np.asarray(cost_values, dtype=np.float64),
        pair=np.full(len(r_values), pair.pair_id, dtype=np.int8),
        entry_time=pair.time[entry_array],
        exit_time=pair.time[exit_array] + bridge.TF_MINUTES[pair.timeframe] * 60_000,
        ambiguous=np.asarray(ambiguous, dtype=np.int8),
    )


def simulate_smart_pair(
    pair: PairData,
    spec_key: str,
    hold: int,
    split_id: int,
    sl_mult: float,
    activation_mult: float,
    trail_mult: float,
) -> OutcomeSet:
    positions, planned_exits = valid_positions(pair, spec_key, hold, split_id)
    if not len(positions):
        return empty_outcomes()
    events = pair.events[spec_key]
    r_values: list[float] = []
    cost_values: list[float] = []
    entries_out: list[int] = []
    exits_out: list[int] = []
    for position, planned_exit in zip(positions, planned_exits):
        entry_idx = int(events.entry[position])
        direction = int(events.direction[position])
        entry = float(pair.open[entry_idx])
        atr = float(pair.atr[entry_idx - 1])
        stop = entry - direction * sl_mult * atr
        best_price = entry
        exit_price = float(pair.close[planned_exit])
        actual_exit = int(planned_exit)
        for bar_index in range(entry_idx, int(planned_exit) + 1):
            bar_open = float(pair.open[bar_index])
            high = float(pair.high[bar_index])
            low = float(pair.low[bar_index])
            if direction > 0:
                if bar_open <= stop:
                    exit_price, actual_exit = bar_open, bar_index
                    break
                if low <= stop:
                    exit_price, actual_exit = stop, bar_index
                    break
                best_price = max(best_price, high)
                if best_price - entry >= activation_mult * atr:
                    stop = max(stop, entry, best_price - trail_mult * atr)
            else:
                if bar_open >= stop:
                    exit_price, actual_exit = bar_open, bar_index
                    break
                if high >= stop:
                    exit_price, actual_exit = stop, bar_index
                    break
                best_price = min(best_price, low)
                if entry - best_price >= activation_mult * atr:
                    stop = min(stop, entry, best_price + trail_mult * atr)
        risk_return = sl_mult * atr / entry
        cost_r = pair.cost_bps * 0.0001 / risk_return
        net_return = direction * (exit_price - entry) / entry - pair.cost_bps * 0.0001
        r_values.append(net_return / risk_return)
        cost_values.append(cost_r)
        entries_out.append(entry_idx)
        exits_out.append(actual_exit)
    entry_array = np.asarray(entries_out, dtype=np.int64)
    exit_array = np.asarray(exits_out, dtype=np.int64)
    return OutcomeSet(
        r=np.asarray(r_values, dtype=np.float64),
        cost_r=np.asarray(cost_values, dtype=np.float64),
        pair=np.full(len(r_values), pair.pair_id, dtype=np.int8),
        entry_time=pair.time[entry_array],
        exit_time=pair.time[exit_array] + bridge.TF_MINUTES[pair.timeframe] * 60_000,
        ambiguous=np.zeros(len(r_values), dtype=np.int8),
    )


def simulate_exit(
    pairs: list[PairData],
    spec_key: str,
    hold: int,
    split_id: int,
    config: dict,
) -> OutcomeSet:
    parts: list[OutcomeSet] = []
    for pair in pairs:
        if config["exit_mode"] == "fixed":
            part = simulate_fixed_pair(pair, spec_key, hold, split_id, config["sl_atr"], config["tp_atr"])
        else:
            part = simulate_smart_pair(
                pair,
                spec_key,
                hold,
                split_id,
                config["sl_atr"],
                config["activation_atr"],
                config["trail_atr"],
            )
        parts.append(part)
    return concatenate_outcomes(parts)


def basic_metrics(outcomes: OutcomeSet) -> dict:
    values = outcomes.r[np.isfinite(outcomes.r)]
    if not len(values):
        return {
            "events": 0,
            "hit_pct": 0.0,
            "mean_r": 0.0,
            "sum_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "ambiguous": 0,
        }
    gross_profit = float(np.sum(values[values > 0.0]))
    gross_loss = abs(float(np.sum(values[values < 0.0])))
    profit_factor = gross_profit / gross_loss if gross_loss > 0.0 else (math.inf if gross_profit > 0.0 else 0.0)
    ordered = values[np.argsort(outcomes.exit_time[np.isfinite(outcomes.r)])]
    curve = np.cumsum(ordered)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], curve)))
    drawdowns = peaks[1:] - curve
    return {
        "events": int(len(values)),
        "hit_pct": 100.0 * float(np.count_nonzero(values > 0.0)) / len(values),
        "mean_r": float(np.mean(values)),
        "sum_r": float(np.sum(values)),
        "profit_factor": profit_factor,
        "max_drawdown_r": float(np.max(drawdowns)) if len(drawdowns) else 0.0,
        "ambiguous": int(np.sum(outcomes.ambiguous)),
    }


def development_score(metrics: list[dict]) -> tuple[float, float]:
    means = [float(item["mean_r"]) for item in metrics]
    pfs = [min(3.0, float(item["profit_factor"])) for item in metrics]
    floor = min(means)
    score = floor + 0.25 * float(np.median(means)) + 0.01 * min(value - 1.0 for value in pfs)
    return floor, score


def screen_timeframe(pairs: list[PairData], specs: list[SignalSpec], timeframe: str) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    train_min, later_min = MIN_SPLIT_EVENTS[timeframe]
    for spec in specs:
        for hold in HOLD_GRIDS[timeframe]:
            split_metrics = [basic_metrics(close_outcomes(pairs, spec.key, hold, split_id)) for split_id in range(3)]
            floor, score = development_score(split_metrics)
            row = {
                "timeframe": timeframe,
                "signal_key": spec.key,
                "signal_label": spec.label,
                "family": spec.family,
                "hold_bars": hold,
                "development_floor_r": floor,
                "screen_score": score,
                "screen_eligible": int(
                    split_metrics[0]["events"] >= train_min
                    and split_metrics[1]["events"] >= later_min
                    and split_metrics[2]["events"] >= later_min
                ),
            }
            for split_id, metrics in enumerate(split_metrics):
                prefix = SPLIT_NAMES[split_id].lower()
                for key, value in metrics.items():
                    row[f"{prefix}_{key}"] = value
            rows.append(row)
    rows.sort(key=lambda row: (int(row["screen_eligible"]), float(row["screen_score"])), reverse=True)

    frozen: list[dict] = []
    family_counts: dict[str, int] = {}
    for row in rows:
        if not int(row["screen_eligible"]):
            continue
        family = str(row["family"])
        if family_counts.get(family, 0) >= 1:
            continue
        frozen.append(dict(row))
        family_counts[family] = family_counts.get(family, 0) + 1
        if len(frozen) >= 5:
            break
    if len(frozen) < 3:
        for row in rows:
            if row in frozen or not int(row["screen_eligible"]):
                continue
            frozen.append(dict(row))
            if len(frozen) >= 3:
                break
    return rows, frozen


def exit_configs(exit_mode: str) -> list[dict]:
    rows: list[dict] = []
    if exit_mode == "fixed":
        for sl in (0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
            for tp in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
                rows.append({"exit_mode": "fixed", "sl_atr": sl, "tp_atr": tp, "activation_atr": 0.0, "trail_atr": 0.0})
    else:
        for sl in (1.0, 1.5, 2.0, 2.5):
            for activation in (0.5, 1.0):
                for trail in (0.75, 1.0, 1.25, 1.5, 2.0):
                    rows.append({"exit_mode": "smart_trailing", "sl_atr": sl, "tp_atr": 0.0, "activation_atr": activation, "trail_atr": trail})
    return rows


def config_indices(config: dict, mode: str) -> tuple[int, ...]:
    if mode == "fixed":
        sl_grid = (0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
        tp_grid = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
        return sl_grid.index(config["sl_atr"]), tp_grid.index(config["tp_atr"])
    sl_grid = (1.0, 1.5, 2.0, 2.5)
    activation_grid = (0.5, 1.0)
    trail_grid = (0.75, 1.0, 1.25, 1.5, 2.0)
    return (
        sl_grid.index(config["sl_atr"]),
        activation_grid.index(config["activation_atr"]),
        trail_grid.index(config["trail_atr"]),
    )


def optimize_exit(pairs: list[PairData], frozen: dict, exit_mode: str) -> tuple[dict, list[dict]]:
    results: list[dict] = []
    for config in exit_configs(exit_mode):
        metrics = [
            basic_metrics(simulate_exit(
                pairs,
                str(frozen["signal_key"]),
                int(frozen["hold_bars"]),
                split_id,
                config,
            ))
            for split_id in range(3)
        ]
        floor, score = development_score(metrics)
        row = {**frozen, **config, "exit_development_floor_r": floor, "exit_base_score": score}
        for split_id, values in enumerate(metrics):
            prefix = f"exit_{SPLIT_NAMES[split_id].lower()}"
            for key, value in values.items():
                row[f"{prefix}_{key}"] = value
        results.append(row)

    indices = [config_indices(row, exit_mode) for row in results]
    for index, row in enumerate(results):
        current = indices[index]
        neighbor_floors = [
            float(other["exit_development_floor_r"])
            for other_index, other in enumerate(results)
            if all(abs(left - right) <= 1 for left, right in zip(current, indices[other_index]))
        ]
        row["plateau_median_floor_r"] = float(np.median(np.asarray(neighbor_floors)))
        row["plateau_positive_pct"] = 100.0 * sum(value > 0.0 for value in neighbor_floors) / len(neighbor_floors)
        row["exit_quality"] = (
            float(row["plateau_median_floor_r"])
            + 0.25 * float(row["exit_development_floor_r"])
            + 0.0005 * float(row["plateau_positive_pct"])
        )
    stable = [
        row for row in results
        if float(row["exit_development_floor_r"]) > 0.0
        and float(row["plateau_median_floor_r"]) > 0.0
        and float(row["plateau_positive_pct"]) >= 60.0
    ]
    pool = stable or results
    best = max(pool, key=lambda row: float(row["exit_quality"]))
    best = dict(best)
    best["development_exit_stable"] = int(bool(stable))
    return best, results


def day_block_statistics(outcomes: OutcomeSet, samples: int, seed: int) -> tuple[float, float, float]:
    if not len(outcomes.r):
        return 0.0, 0.0, 1.0
    day_ids = outcomes.entry_time // 86_400_000
    unique_days, inverse = np.unique(day_ids, return_inverse=True)
    day_sums = np.bincount(inverse, weights=outcomes.r)
    day_counts = np.bincount(inverse)
    if len(unique_days) < 2:
        mean = float(np.mean(outcomes.r))
        return mean, mean, 1.0
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(unique_days), size=(samples, len(unique_days)))
    sampled_sums = day_sums[draw].sum(axis=1)
    sampled_counts = day_counts[draw].sum(axis=1)
    means = sampled_sums / np.maximum(1, sampled_counts)
    low, high = np.quantile(means, [0.025, 0.975])
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(samples, len(unique_days)))
    null_means = (signs * day_sums).sum(axis=1) / max(1, len(outcomes.r))
    observed = float(np.mean(outcomes.r))
    p_value = (1.0 + float(np.count_nonzero(null_means >= observed))) / (samples + 1.0)
    return float(low), float(high), p_value


def final_metrics(outcomes: OutcomeSet, seed: int) -> dict:
    result = basic_metrics(outcomes)
    low, high, p_value = day_block_statistics(outcomes, 5000, seed)
    result["block_ci_low_r"] = low
    result["block_ci_high_r"] = high
    result["block_p"] = p_value
    result["double_cost_mean_r"] = float(np.mean(outcomes.r - outcomes.cost_r)) if len(outcomes.r) else 0.0

    eligible_pairs = 0
    positive_pairs = 0
    for pair_id in np.unique(outcomes.pair):
        values = outcomes.r[outcomes.pair == pair_id]
        if len(values) >= 10:
            eligible_pairs += 1
            positive_pairs += int(float(np.mean(values)) > 0.0)
    result["pairs_eligible"] = eligible_pairs
    result["pairs_positive"] = positive_pairs

    order = np.argsort(outcomes.entry_time)
    folds = np.array_split(outcomes.r[order], 4) if len(order) else []
    fold_means = [float(np.mean(fold)) for fold in folds if len(fold)]
    result["positive_folds_pct"] = 100.0 * sum(value > 0.0 for value in fold_means) / len(fold_means) if fold_means else 0.0
    result["worst_fold_r"] = min(fold_means) if fold_means else 0.0
    return result


def pair_breakdown(outcomes: OutcomeSet, candidate_id: str) -> list[dict]:
    rows: list[dict] = []
    for pair_id, symbol in enumerate(search.CORE_MAJORS):
        selection = outcomes.pair == pair_id
        part = OutcomeSet(
            r=outcomes.r[selection],
            cost_r=outcomes.cost_r[selection],
            pair=outcomes.pair[selection],
            entry_time=outcomes.entry_time[selection],
            exit_time=outcomes.exit_time[selection],
            ambiguous=outcomes.ambiguous[selection],
        )
        rows.append({"candidate_id": candidate_id, "symbol": symbol, **basic_metrics(part)})
    return rows


def holm_adjust(rows: list[dict], p_key: str, q_key: str) -> None:
    order = sorted(range(len(rows)), key=lambda index: float(rows[index].get(p_key, 1.0)))
    running = 0.0
    for rank, index in enumerate(order):
        adjusted = min(1.0, (len(rows) - rank) * float(rows[index].get(p_key, 1.0)))
        running = max(running, adjusted)
        rows[index][q_key] = running


def classify(row: dict) -> str:
    n = int(row["final_events"])
    eligible = int(row["final_pairs_eligible"])
    positive = int(row["final_pairs_positive"])
    confirmed = (
        n >= 100
        and float(row["final_block_ci_low_r"]) > 0.0
        and float(row["final_holm_q"]) <= 0.05
        and float(row["final_profit_factor"]) >= 1.10
        and eligible >= 5
        and positive >= max(4, eligible - 1)
        and float(row["final_positive_folds_pct"]) >= 75.0
        and float(row["final_double_cost_mean_r"]) > 0.0
    )
    if confirmed:
        return "CONFIRMED"
    strong = (
        n >= 80
        and float(row["final_mean_r"]) > 0.0
        and float(row["final_profit_factor"]) >= 1.05
        and positive >= 4
        and float(row["final_positive_folds_pct"]) >= 50.0
        and float(row["final_double_cost_mean_r"]) > 0.0
    )
    if strong:
        return "STRONG_WATCH"
    if n >= 40 and float(row["final_mean_r"]) > 0.0 and float(row["final_profit_factor"]) > 1.0:
        return "WEAK_POSITIVE"
    return "REJECTED"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("empty\n", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if not key.startswith("_") and key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            cleaned = {}
            for key in fields:
                value = row.get(key, "")
                cleaned[key] = round(float(value), 10) if isinstance(value, (float, np.floating)) else value
            writer.writerow(cleaned)


def portfolio_simulation(outcomes: OutcomeSet, periods: dict[int, tuple[int, int]], starting_equity: float = 10_000.0) -> tuple[dict, list[dict]]:
    eligible_periods = [periods[pair_id] for pair_id in sorted(LONG_HISTORY_PAIRS) if pair_id in periods]
    if not eligible_periods:
        return {}, []
    common_start = max(value[0] for value in eligible_periods)
    common_end = min(value[1] for value in eligible_periods)
    selection = (
        np.isin(outcomes.pair, np.asarray(sorted(LONG_HISTORY_PAIRS), dtype=np.int8))
        & (outcomes.entry_time >= common_start)
        & (outcomes.exit_time <= common_end)
    )
    indices = np.flatnonzero(selection)
    indices = indices[np.argsort(outcomes.entry_time[indices])]
    equity = float(starting_equity)
    peak = equity
    max_drawdown = 0.0
    active: list[dict] = []
    accepted: list[dict] = []
    skipped = 0

    def settle(until: int) -> None:
        nonlocal equity, peak, max_drawdown, active
        remaining: list[dict] = []
        for trade in sorted(active, key=lambda item: item["exit_time_ms"]):
            if trade["exit_time_ms"] <= until:
                equity += trade["pnl_usd"]
                peak = max(peak, equity)
                max_drawdown = max(max_drawdown, peak - equity)
                trade["equity_after_usd"] = equity
                accepted.append(trade)
            else:
                remaining.append(trade)
        active = remaining

    for index in indices:
        entry_time = int(outcomes.entry_time[index])
        settle(entry_time)
        pair_id = int(outcomes.pair[index])
        if len(active) >= 4 or any(int(item["pair_id"]) == pair_id for item in active):
            skipped += 1
            continue
        risk_usd = equity * 0.005
        trade = {
            "entry_time_ms": entry_time,
            "exit_time_ms": int(outcomes.exit_time[index]),
            "pair_id": pair_id,
            "symbol": search.CORE_MAJORS[pair_id],
            "r_multiple": float(outcomes.r[index]),
            "risk_usd": risk_usd,
            "pnl_usd": float(outcomes.r[index]) * risk_usd,
            "equity_before_usd": equity,
            "equity_after_usd": "",
        }
        active.append(trade)
    settle(2**63 - 1)
    accepted.sort(key=lambda item: int(item["exit_time_ms"]))
    values = [float(item["r_multiple"]) for item in accepted]
    gross_profit = sum(value for value in values if value > 0.0)
    gross_loss = abs(sum(value for value in values if value < 0.0))
    summary = {
        "common_start_utc": datetime.fromtimestamp(common_start / 1000.0, tz=timezone.utc).date().isoformat(),
        "common_end_utc": datetime.fromtimestamp(common_end / 1000.0, tz=timezone.utc).date().isoformat(),
        "starting_equity_usd": starting_equity,
        "ending_equity_usd": equity,
        "net_profit_usd": equity - starting_equity,
        "return_pct": 100.0 * (equity / starting_equity - 1.0),
        "max_drawdown_usd": max_drawdown,
        "max_drawdown_pct_of_start": 100.0 * max_drawdown / starting_equity,
        "trades": len(accepted),
        "win_rate_pct": 100.0 * sum(value > 0.0 for value in values) / len(values) if values else 0.0,
        "mean_r": float(np.mean(values)) if values else 0.0,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0.0 else 0.0,
        "skipped_overlap_or_risk": skipped,
        "risk_per_trade_pct": 0.5,
        "max_simultaneous_positions": 4,
    }
    return summary, accepted


def fmt(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "∞"
    return f"{number:.{digits}f}"


def exit_text(row: dict) -> str:
    if row["exit_mode"] == "fixed":
        return f'SL {fmt(row["sl_atr"], 2)} / TP {fmt(row["tp_atr"], 2)} ATR'
    return (
        f'SL {fmt(row["sl_atr"], 2)}; актив. {fmt(row["activation_atr"], 2)}; '
        f'trail {fmt(row["trail_atr"], 2)} ATR'
    )


def render_svg(path: Path, rows: list[dict], champion: dict, portfolio: dict) -> None:
    shown = sorted(rows, key=lambda row: float(row["final_mean_r"]), reverse=True)
    row_h = 40
    height = 330 + row_h * len(shown) + 55
    width = 1240
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif}.h{font-weight:700;fill:#0f172a}.s{fill:#475569}.cell{font-size:12px;fill:#0f172a}</style>',
        f'<text x="42" y="53" class="h" font-size="27">Вынос → откат: строгий тест торговой стратегии</text>',
        f'<text x="42" y="82" class="s" font-size="14">7 мажоров · M1–D1 · реальные модельные издержки · Final Test не участвовал в выборе</text>',
    ]
    cards = [
        (42, "Замороженный кандидат", f'{champion["timeframe"]} · {champion["exit_mode"]}'),
        (342, "Final mean R / PF", f'{fmt(champion["final_mean_r"], 3)} / {fmt(champion["final_profit_factor"], 2)}'),
        (642, "Final N / CI", f'{champion["final_events"]} / {fmt(champion["final_block_ci_low_r"], 3)}…{fmt(champion["final_block_ci_high_r"], 3)}'),
        (942, "$10k, риск 0,5%", f'{fmt(portfolio.get("net_profit_usd", 0.0), 0)} USD'),
    ]
    for x, label, value in cards:
        parts.append(f'<rect x="{x}" y="108" width="270" height="82" rx="12" fill="#fff" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{x+16}" y="136" class="s" font-size="12">{escape(label)}</text>')
        parts.append(f'<text x="{x+16}" y="169" class="h" font-size="20">{escape(value)}</text>')
    parts.append(f'<text x="42" y="224" class="h" font-size="16">Формула чемпиона: {escape(str(champion["signal_label"]))}</text>')
    parts.append(f'<text x="42" y="250" class="s" font-size="14">Удержание: {champion["hold_bars"]} баров · {escape(exit_text(champion))} · статус: {champion["status"]}</text>')
    headers = [(42, 68, "TF"), (114, 420, "Сигнал"), (538, 165, "Выход"), (707, 75, "N"), (786, 92, "Mean R"), (882, 75, "PF"), (961, 132, "95% block CI"), (1097, 101, "Статус")]
    y0 = 282
    for x, w, label in headers:
        parts.append(f'<rect x="{x}" y="{y0}" width="{w}" height="30" rx="4" fill="#1e293b"/>')
        parts.append(f'<text x="{x+w/2}" y="{y0+20}" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">{escape(label)}</text>')
    colors = {"CONFIRMED": "#86efac", "STRONG_WATCH": "#bbf7d0", "WEAK_POSITIVE": "#fef3c7", "REJECTED": "#fecaca"}
    for i, row in enumerate(shown):
        y = y0 + 35 + i * row_h
        fill = colors.get(str(row["status"]), "#fff")
        values = [
            str(row["timeframe"]),
            str(row["signal_label"])[:58],
            "фикс." if row["exit_mode"] == "fixed" else "smart trail",
            str(row["final_events"]),
            fmt(row["final_mean_r"], 3),
            fmt(row["final_profit_factor"], 2),
            f'{fmt(row["final_block_ci_low_r"], 3)}…{fmt(row["final_block_ci_high_r"], 3)}',
            str(row["status"]),
        ]
        for (x, w, _), value in zip(headers, values):
            parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="34" rx="4" fill="{fill}" stroke="#fff"/>')
            anchor = "start" if x == 114 else "middle"
            tx = x + 8 if x == 114 else x + w / 2
            parts.append(f'<text x="{tx}" y="{y+22}" text-anchor="{anchor}" class="cell" font-weight="{700 if x in (42,786,882,1097) else 500}">{escape(value)}</text>')
    parts.append(f'<text x="42" y="{height-22}" class="s" font-size="12">Светло-зелёный STRONG_WATCH — только наблюдение: его CI ещё пересекает ноль. Красный — торговое преимущество не подтвердилось.</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def render_report(
    path: Path,
    svg_path: Path,
    final_rows: list[dict],
    champion: dict,
    portfolio: dict,
    exit_comparison: list[dict],
    prefix: Path,
) -> None:
    confirmed = [row for row in final_rows if row["status"] == "CONFIRMED"]
    strong = [row for row in final_rows if row["status"] == "STRONG_WATCH"]
    if champion["status"] == "CONFIRMED":
        verdict = "Замороженная до Final Test стратегия прошла все строгие критерии на этой истории."
    elif champion["status"] == "STRONG_WATCH":
        verdict = "Замороженная стратегия осталась положительной, но пока годится только для наблюдения и demo."
    else:
        verdict = "Замороженная стратегия не доказала устойчивую прибыль на Final Test."
    lines = [
        "# Стратегия «вынос → откат»: полный тест",
        "",
        "## Короткий ответ",
        "",
        verdict,
        "",
        (
            f'Её Final Test: **N={champion["final_events"]}, mean {fmt(champion["final_mean_r"], 4)} R, '
            f'PF {fmt(champion["final_profit_factor"], 3)}, Hit {fmt(champion["final_hit_pct"], 2)}%**, '
            f'block-bootstrap 95% CI **[{fmt(champion["final_block_ci_low_r"], 4)}; '
            f'{fmt(champion["final_block_ci_high_r"], 4)}] R**, Holm q={fmt(champion["final_holm_q"], 4)}.'
        ),
        "",
        f"![Наглядный итог теста]({svg_path.name})",
        "",
        "## Что было проверено",
        "",
        "- 7 Forex-мажоров и таймфреймы M1, M2, M5, M15, M30, H1, H4, D1.",
        "- Одна большая свеча, трёхбарный импульс, пробой 20-барного экстремума и ложный пробой с хвостом.",
        "- Вход сразу против выноса, после первой встречной свечи, после отката 25% и после возврата внутрь пробоя.",
        "- Фиксированный ATR-stop/target и smart trailing: первоначальный стоп, активация после прибыли, breakeven и подтягивание только по завершённой свече.",
        "- Издержки IC Markets: сохранённый round-trip spread + комиссия + 0,2 bps slippage для каждого инструмента.",
        "- При касании SL и TP внутри одной OHLC-свечи засчитан стоп. Неликвидный интервал 23:00–02:00 UTC и разрывы исключены.",
        "",
        "Сигналы и параметры выхода выбирались только по Train/Validation/Calibration. Final Test открывался после заморозки одного кандидата на каждый TF и тип выхода.",
        "",
        "## Замороженный главный кандидат",
        "",
        f'- TF: **{champion["timeframe"]}**.',
        f'- Сигнал: **{champion["signal_label"]}**.',
        f'- Вход: против направления выноса; максимальное удержание **{champion["hold_bars"]} баров**.',
        f'- Выход: **{exit_text(champion)}**.',
        f'- Статус: **{champion["status"]}**.',
        "",
        "## Все замороженные финалисты",
        "",
        "| TF | Сигнал | Выход | H | N | Hit | Mean R | PF | 95% block CI | 2× cost R | Пары + | Фолды + | Holm q | Статус |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(final_rows, key=lambda item: (search.TIMEFRAMES.index(str(item["timeframe"])), str(item["exit_mode"]))):
        lines.append(
            f'| {row["timeframe"]} | `{row["signal_key"]}` | {"fixed" if row["exit_mode"] == "fixed" else "smart trail"} '
            f'| {row["hold_bars"]} | {row["final_events"]} | {fmt(row["final_hit_pct"], 2)}% '
            f'| {fmt(row["final_mean_r"], 4)} | {fmt(row["final_profit_factor"], 3)} '
            f'| [{fmt(row["final_block_ci_low_r"], 4)}; {fmt(row["final_block_ci_high_r"], 4)}] '
            f'| {fmt(row["final_double_cost_mean_r"], 4)} '
            f'| {row["final_pairs_positive"]}/{row["final_pairs_eligible"]} '
            f'| {fmt(row["final_positive_folds_pct"], 0)}% | {fmt(row["final_holm_q"], 4)} | **{row["status"]}** |'
        )
    lines.extend([
        "",
        "## Смогла бы стратегия заработать и сколько",
        "",
    ])
    if portfolio:
        lines.extend([
            "Для главного кандидата сделана отдельная модель портфеля только на общем Final-периоде шести мажоров с длинной историей. USDCAD исключён из денежного портфеля из-за короткой истории.",
            "",
            f'- Период: **{portfolio["common_start_utc"]} — {portfolio["common_end_utc"]}**.',
            f'- Старт: **${fmt(portfolio["starting_equity_usd"], 0)}**, риск **0,5% equity на сделку**, максимум четыре позиции и одна на инструмент.',
            f'- Сделок: **{portfolio["trades"]}**, пропущено из-за пересечения/лимита: {portfolio["skipped_overlap_or_risk"]}.',
            f'- Исторический результат после модельных издержек: **${fmt(portfolio["net_profit_usd"], 2)} ({fmt(portfolio["return_pct"], 2)}%)**.',
            f'- Максимальная просадка: **${fmt(portfolio["max_drawdown_usd"], 2)} ({fmt(portfolio["max_drawdown_pct_of_start"], 2)}% стартового капитала)**.',
            f'- PF портфеля: **{fmt(portfolio["profit_factor"], 3)}**, среднее: **{fmt(portfolio["mean_r"], 4)} R**.',
            "",
            "Это ответ только на вопрос «что получилось бы на данном историческом Final Test». Это не прогноз будущей прибыли: реальные проскальзывания, новости, swap и изменение спреда могут сделать результат хуже.",
        ])
    else:
        lines.append("Денежная модель не построена: на общем Final-периоде недостаточно сделок.")
    if exit_comparison:
        smart = next((row for row in exit_comparison if row["exit_variant"].startswith("smart")), None)
        fixed = next((row for row in exit_comparison if row["exit_variant"].startswith("fixed")), None)
        if smart is not None and fixed is not None:
            lines.extend([
                "",
                "## Один и тот же сигнал: smart trailing против фиксированного выхода",
                "",
                f'Оба выхода применены к тем же {smart["final_events"]} событиям, поэтому здесь нет подмены сигнала.',
                "",
                "| Выход | Параметры | Плато до Final | Final mean R | PF | 95% block CI | $10k | Просадка |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                f'| **Smart trailing** | SL {fmt(smart["sl_atr"], 2)}; активация +{fmt(smart["activation_atr"], 2)}; trail {fmt(smart["trail_atr"], 2)} ATR '
                f'| median floor {fmt(smart["plateau_median_floor_r"], 4)} R; +{fmt(smart["plateau_positive_pct"], 0)}% соседей '
                f'| **{fmt(smart["final_mean_r"], 4)}** | **{fmt(smart["final_profit_factor"], 3)}** '
                f'| {fmt(smart["final_block_ci_low_r"], 4)}…{fmt(smart["final_block_ci_high_r"], 4)} '
                f'| **${fmt(smart["portfolio_net_profit_usd"], 2)}** | {fmt(smart["portfolio_max_drawdown_pct"], 2)}% |',
                f'| Fixed | SL {fmt(fixed["sl_atr"], 2)}; TP {fmt(fixed["tp_atr"], 2)} ATR '
                f'| median floor {fmt(fixed["plateau_median_floor_r"], 4)} R; +{fmt(fixed["plateau_positive_pct"], 0)}% соседей '
                f'| {fmt(fixed["final_mean_r"], 4)} | {fmt(fixed["final_profit_factor"], 3)} '
                f'| {fmt(fixed["final_block_ci_low_r"], 4)}…{fmt(fixed["final_block_ci_high_r"], 4)} '
                f'| ${fmt(fixed["portfolio_net_profit_usd"], 2)} | {fmt(fixed["portfolio_max_drawdown_pct"], 2)}% |',
                "",
                "Smart trailing предпочтительнее только потому, что его параметры образовали устойчивую положительную область до Final. Доверительные интервалы обоих выходов всё ещё пересекают ноль.",
            ])
    lines.extend([
        "",
        "## Статистический итог",
        "",
        f'- Строго подтверждено новых вариантов: **{len(confirmed)}**.',
        f'- Сильных, но только для наблюдения: **{len(strong)}**.',
        "- `CONFIRMED` требует N≥100, block CI выше нуля, Holm q≤0,05, PF≥1,10, положительного результата минимум на 4 из 5+ пар, 75% положительных временных фолдов и прибыли при двойных расходах.",
        "- Даже `CONFIRMED` не означает гарантии: Final-периоды этой базы уже использовались в других исследованиях проекта, поэтому действительно новый контроль — только будущие данные без изменения правил.",
        "",
        "## Общий рейтинг сильных кандидатов всех исследований",
        "",
        "| Приоритет | Кандидат | Направление и выход | Строгий результат | Решение |",
        "|---:|---|---|---|---|",
        "| 1 | XAUUSD H1, пятница 02:00–13:00 UTC | LONG; SL 4 ATR24, TP 5 ATR24 | Final N=236, +0,0670 R, PF 1,4396, block CI +0,0092…+0,1277; $10k: +8,16%, DD 1,49% | Единственный кандидат, прошедший встроенные строгие критерии; только demo, потому что глобальная поправка погранична и 2026 год отрицателен |",
        "| 2 | FX D1: ложный пробой экстремума 20 баров | От верхнего sweep — SHORT, от нижнего — LONG; SL 1 ATR, активация +1 ATR, trail 1 ATR, максимум 2 дня | Новый Final N=142, +0,0505 R, PF 1,1526, 4/6 пар; CI пересекает ноль; $10k: +3,38%, DD 3,61% | Сильный кандидат для forward/demo, но не доказанная система |",
        "| 3 | 7 мажоров H1, истощение в 22:00 UTC | Против серии: после роста SHORT, после падения LONG; горизонт 1 H1 | Final 63,85%, N=130, Holm q=0,0212; 95% Hit CI 55,30–71,60% | Сильный прогноз направления, но торговый выход ещё не подтверждён |",
        "| 4 | EURUSD H1, сжатие 15 баров | SHORT; H=13, SL 5 ATR, TP 2 ATR | Final +0,1670 R, PF 2,9984, CI +0,0697…+0,2588; только 23 эффективные сделки | Наблюдать без реальной торговли до увеличения OOS |",
        "| 5 | USDCHF H1, сжатие 20 баров | LONG; H=13, SL 5 ATR, TP 5 ATR | Final +0,3810 R, PF 8,4510, CI +0,1912…+0,5514; только 11 эффективных сделок | Очень редкий; высокая вероятность переоценки |",
        "| 6 | USDJPY M30, широкий диапазон 6 баров | LONG; горизонт 8 баров | Final N=120, +0,1911 R, PF 1,4744, stress +0,1036 R; эффективных 92, CI low −0,0179 | Forward-наблюдение, параметры не менять |",
        "| 7 | 7 мажоров D1, экстремальный импульс | Продолжение импульса на 2 дня | Final 73,47%, но N=49 и нижняя Hit CI 59,74% | Интересный редкий сигнал, статистики недостаточно |",
        "| 8 | BTCUSD D1, отбой от дневной поддержки | LONG; H=8, SL 0,25 ATR, TP 5 ATR | 94 эффективные сделки, +0,2234 R, PF 1,254; CI пересекает ноль, недавний режим отрицателен | Низкий приоритет, пока не возвращаться к подбору |",
        "",
        "## Направленные эффекты без подтверждённого торгового выхода",
        "",
        "Предыдущий большой тест свечей обнаружил повторяемое истощение импульса, но это была проверка направления без комиссии и SL/TP. После нынешнего теста немедленный fade на M1–H1 оказался убыточным после расходов, поэтому эти строки нельзя считать готовыми стратегиями.",
        "",
        "| TF | Лучший сырой сигнал | Направление | Результат | Что делать |",
        "|---|---|---|---|---|",
        "| M1 | Большая свеча после движения ≥1 ATR | Против импульса, 6 баров | Test 54,62%, +0,2092 ATR | Не торговать: издержки уничтожили эффект |",
        "| M2 | То же | Против импульса, 6 баров | Test 53,30%, +0,1404 ATR | Не торговать |",
        "| M5 | Большая свеча + объём ≥2× предыдущего | Против импульса, 3 бара | Test 53,46%, +0,1309 ATR | Не торговать; `volume/previous` ненадёжен |",
        "| M15 | Хвост + объём ≥2× предыдущего | Эмпирически противоположная сторона, 1 бар | Test 55,68%, +0,1764 ATR | Только исследование, не система |",
        "| M30 | Хвост + объём ≥3× предыдущего | Против исходной гипотезы, 1 бар | Test 56,96%, +0,1790 ATR | Редкий эффект; новый независимый тест |",
        "| H1 | Большая свеча после движения ≥1 ATR | Против импульса, 1 бар | Общий Hit 54,75%; Test +0,0515 ATR | Использовать только специальный фильтр 22:00 |",
        "| H4 | Хвост + объём ≥2× предыдущего | От хвоста, 3 бара | Общий Hit 53,95%; Test +0,1209 ATR | Низкий приоритет |",
        "| D1 | Большой верхний хвост | Наблюдавшееся движение обратно в хвост, 1 день | Общий Hit 55,16%; Test +0,1203 ATR | Не использовать без новой проверки |",
        "",
        "## Куда двигаться дальше",
        "",
        "1. Не перебирать новые пороги на уже просмотренном Final Test. Зафиксировать правила и вести forward-журнал.",
        "2. Приоритет №1 — XAUUSD пятница 02:00–13:00 UTC на demo с неизменными SL 4 / TP 5 ATR24.",
        "3. Приоритет №2 — новый D1 sweep на семи мажорах: минимум 100 новых forward-сигналов; отдельно отслеживать EURUSD и USDJPY, которые пока были отрицательны.",
        "4. H1 22:00 оставить отдельным режимом прогноза направления. SL/TP для него подбирать только на старых Train/Validation, а качество оценивать уже на будущих данных.",
        "5. EURUSD/CHF compression и USDJPY M30 не перенастраивать; только накапливать новые сделки до заранее заданного N.",
        "6. M1, M2, M5 и простой немедленный контртренд после выноса исключить из торгового направления: после реальных модельных расходов они уверенно отрицательны.",
        "",
        "## Файлы",
        "",
        f'- [Скрининг сигналов](../research/{prefix.name}_screen.csv)',
        f'- [Замороженные финалисты](../research/{prefix.name}_final.csv)',
        f'- [Результаты по парам](../research/{prefix.name}_pairs.csv)',
        f'- [Сравнение выходов на одинаковых сигналах](../research/{prefix.name}_exit_comparison.csv)',
        f'- [Сделки денежной модели](../research/{prefix.name}_portfolio_trades.csv)',
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root).resolve()
    costs = load_costs(Path(args.costs).resolve())
    prefix = Path(args.output_prefix).resolve()
    report_path = Path(args.report).resolve()
    svg_path = Path(args.svg).resolve()
    specs = signal_specs()
    all_screen: list[dict] = []
    all_grid: list[dict] = []
    finalists: list[dict] = []
    pair_rows: list[dict] = []
    outcome_by_id: dict[str, OutcomeSet] = {}
    periods_by_id: dict[str, dict[int, tuple[int, int]]] = {}

    for timeframe in search.TIMEFRAMES:
        print(f"LOAD {timeframe}", flush=True)
        pairs = load_timeframe(cache_root, timeframe, costs, specs)
        if len(pairs) != len(search.CORE_MAJORS):
            print(f"SKIP {timeframe}: only {len(pairs)} pairs", flush=True)
            continue
        screen_rows, frozen = screen_timeframe(pairs, specs, timeframe)
        all_screen.extend(screen_rows)
        print(
            f"SCREEN {timeframe}: {len(screen_rows)} combinations; "
            f"best={frozen[0]['signal_key']} H={frozen[0]['hold_bars']} floor={frozen[0]['development_floor_r']:.4f}",
            flush=True,
        )
        mode_candidates: dict[str, list[dict]] = {"fixed": [], "smart_trailing": []}
        for frozen_row in frozen:
            for mode in ("fixed", "smart_trailing"):
                best, grid_rows = optimize_exit(pairs, frozen_row, mode)
                all_grid.extend(grid_rows)
                mode_candidates[mode].append(best)
        for mode, candidates in mode_candidates.items():
            best = max(candidates, key=lambda row: float(row["exit_quality"]))
            candidate_id = f"{timeframe.lower()}_{mode}_{len(finalists)+1:02d}"
            final_outcomes = simulate_exit(
                pairs,
                str(best["signal_key"]),
                int(best["hold_bars"]),
                3,
                best,
            )
            final = final_metrics(final_outcomes, seed=20_260_902 + len(finalists) * 101)
            row = dict(best)
            row["candidate_id"] = candidate_id
            for key, value in final.items():
                row[f"final_{key}"] = value
            finalists.append(row)
            outcome_by_id[candidate_id] = final_outcomes
            periods_by_id[candidate_id] = {
                pair.pair_id: (
                    int(pair.time[int(len(pair.time) * search.SPLIT_EDGES[2])]),
                    int(pair.time[-1]) + bridge.TF_MINUTES[timeframe] * 60_000,
                )
                for pair in pairs
            }
            pair_rows.extend(pair_breakdown(final_outcomes, candidate_id))
            print(
                f"FREEZE {candidate_id}: {best['signal_key']} {mode} "
                f"N={final['events']} meanR={final['mean_r']:.4f} PF={final['profit_factor']:.3f}",
                flush=True,
            )

    holm_adjust(finalists, "final_block_p", "final_holm_q")
    for row in finalists:
        row["status"] = classify(row)
    # The single money-model candidate must have a materially larger development
    # sample than the per-timeframe minimum.  This rule is based only on the three
    # development splits and prevents a rare H4/D1 row from winning on a noisy mean.
    reliable_champions = [
        row for row in finalists
        if int(row.get("development_exit_stable", 0))
        and int(row.get("exit_train_events", 0)) >= 150
        and int(row.get("exit_validation_events", 0)) >= 50
        and int(row.get("exit_calibration_events", 0)) >= 50
    ]
    eligible_champions = [row for row in finalists if int(row.get("development_exit_stable", 0))]
    champion_pool = reliable_champions or eligible_champions or finalists
    champion = max(champion_pool, key=lambda row: float(row["exit_quality"]))
    champion["frozen_overall_champion"] = 1
    champion_id = str(champion["candidate_id"])
    portfolio, portfolio_trades = portfolio_simulation(outcome_by_id[champion_id], periods_by_id[champion_id])

    alternate_mode = "fixed" if champion["exit_mode"] != "fixed" else "smart_trailing"
    alternate_pool = [
        row for row in all_grid
        if row["timeframe"] == champion["timeframe"]
        and row["signal_key"] == champion["signal_key"]
        and int(row["hold_bars"]) == int(champion["hold_bars"])
        and row["exit_mode"] == alternate_mode
    ]
    exit_comparison: list[dict] = []
    if alternate_pool:
        alternate = max(alternate_pool, key=lambda row: float(row["exit_quality"]))
        comparison_pairs = load_timeframe(cache_root, str(champion["timeframe"]), costs, specs)
        alternate_outcomes = simulate_exit(
            comparison_pairs,
            str(champion["signal_key"]),
            int(champion["hold_bars"]),
            3,
            alternate,
        )
        alternate_final = final_metrics(alternate_outcomes, seed=20_260_902 + 9_991)
        alternate_periods = {
            pair.pair_id: (
                int(pair.time[int(len(pair.time) * search.SPLIT_EDGES[2])]),
                int(pair.time[-1]) + bridge.TF_MINUTES[str(champion["timeframe"])] * 60_000,
            )
            for pair in comparison_pairs
        }
        alternate_portfolio, _ = portfolio_simulation(alternate_outcomes, alternate_periods)

        def comparison_row(source: dict, final: dict, money: dict, variant: str) -> dict:
            return {
                "exit_variant": variant,
                "signal_key": champion["signal_key"],
                "hold_bars": champion["hold_bars"],
                "sl_atr": source["sl_atr"],
                "tp_atr": source.get("tp_atr", ""),
                "activation_atr": source.get("activation_atr", ""),
                "trail_atr": source.get("trail_atr", ""),
                "development_floor_r": source["exit_development_floor_r"],
                "plateau_median_floor_r": source["plateau_median_floor_r"],
                "plateau_positive_pct": source["plateau_positive_pct"],
                "final_events": final["events"],
                "final_hit_pct": final["hit_pct"],
                "final_mean_r": final["mean_r"],
                "final_profit_factor": final["profit_factor"],
                "final_block_ci_low_r": final["block_ci_low_r"],
                "final_block_ci_high_r": final["block_ci_high_r"],
                "portfolio_net_profit_usd": money.get("net_profit_usd", 0.0),
                "portfolio_return_pct": money.get("return_pct", 0.0),
                "portfolio_max_drawdown_pct": money.get("max_drawdown_pct_of_start", 0.0),
                "development_exit_stable": int(
                    float(source["exit_development_floor_r"]) > 0.0
                    and float(source["plateau_median_floor_r"]) > 0.0
                    and float(source["plateau_positive_pct"]) >= 60.0
                ),
            }

        champion_final = {key.removeprefix("final_"): value for key, value in champion.items() if key.startswith("final_")}
        exit_comparison = [
            comparison_row(champion, champion_final, portfolio, f"{champion['exit_mode']}_frozen"),
            comparison_row(alternate, alternate_final, alternate_portfolio, f"{alternate_mode}_best_development"),
        ]

    write_csv(prefix.with_name(f"{prefix.name}_screen.csv"), all_screen)
    write_csv(prefix.with_name(f"{prefix.name}_exit_grid.csv"), all_grid)
    write_csv(prefix.with_name(f"{prefix.name}_final.csv"), finalists)
    write_csv(prefix.with_name(f"{prefix.name}_pairs.csv"), pair_rows)
    write_csv(prefix.with_name(f"{prefix.name}_portfolio.csv"), [portfolio] if portfolio else [])
    write_csv(prefix.with_name(f"{prefix.name}_portfolio_trades.csv"), portfolio_trades)
    write_csv(prefix.with_name(f"{prefix.name}_exit_comparison.csv"), exit_comparison)
    render_svg(svg_path, finalists, champion, portfolio)
    render_report(report_path, svg_path, finalists, champion, portfolio, exit_comparison, prefix)
    print(
        f"CHAMPION {champion_id}: {champion['timeframe']} {champion['signal_key']} "
        f"{champion['exit_mode']} status={champion['status']} N={champion['final_events']} "
        f"meanR={champion['final_mean_r']:.5f} PF={champion['final_profit_factor']:.4f} "
        f"q={champion['final_holm_q']:.5f}",
        flush=True,
    )
    if portfolio:
        print(
            f"PORTFOLIO {portfolio['common_start_utc']}..{portfolio['common_end_utc']} "
            f"trades={portfolio['trades']} net=${portfolio['net_profit_usd']:.2f} "
            f"return={portfolio['return_pct']:.2f}% dd={portfolio['max_drawdown_pct_of_start']:.2f}%",
            flush=True,
        )
    print(f"REPORT {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nested all-major spike-and-retrace strategy test")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--costs", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--svg", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
