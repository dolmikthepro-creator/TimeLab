from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import frozen_sweep_forward_monitor as monitor
from research import institutional_sweep_v2_test as study
from research import search_high_accuracy_patterns as search
from research import spike_retrace_strategy_test as base
from research import sweep_improvement_search_v3 as v3
from research import sweep_improvement_search_v4 as v4
from research import sweep_improvement_v4_postcheck as postcheck


DECLARED_UTC = "2026-09-03T17:06:58Z"
CLEAN_FORWARD_START = "2026-09-04"
ALL_HORIZONS = (6, 12, 24, 48)
PRIMARY_HORIZONS = (24, 48)
DEVELOPMENT_SPLITS = (0, 1, 2)
MIN_SPLIT_COUNTS = (60, 25, 20)
MIN_LOPO_GROUP_COUNT = 15
H4_MS = 4 * study.HOUR_MS


@dataclass(frozen=True)
class Condition:
    field: str
    operator: str
    value: float | tuple[float, ...]


@dataclass(frozen=True)
class FocusedRule:
    name: str
    label: str
    family: str
    conditions: tuple[Condition, ...] = ()
    entry_mode: str = "base"


def ge(field: str, value: float) -> Condition:
    return Condition(field, "ge", value)


def le(field: str, value: float) -> Condition:
    return Condition(field, "le", value)


def between(field: str, low: float, high: float) -> Condition:
    return Condition(field, "between", (low, high))


def one_of(field: str, *values: float) -> Condition:
    return Condition(field, "in", tuple(values))


# Every rule below is nested inside the frozen v4 upper-sweep SHORT candidate:
# upper sweep, ATR20 <= 1.2 * ATR100, prior aligned 5-day move 0..2 ATR,
# then the first eligible opposite H1 close.  The list was fixed before this
# script was run; diagnostic Final and clean-forward data do not select it.
RULES = [
    FocusedRule("upper_base_v4", "v4: верхний D1-вынос → SHORT", "baseline"),

    FocusedRule("overshoot_ge010", "Вынос уровня ≥0,10 ATR", "d1_sweep", (ge("overshoot_atr", 0.10),)),
    FocusedRule("overshoot_ge020", "Вынос уровня ≥0,20 ATR", "d1_sweep", (ge("overshoot_atr", 0.20),)),
    FocusedRule("wick_ge040", "Верхний хвост ≥40% D1 диапазона", "d1_sweep", (ge("wick_fraction", 0.40),)),
    FocusedRule("wick_ge055", "Верхний хвост ≥55% D1 диапазона", "d1_sweep", (ge("wick_fraction", 0.55),)),
    FocusedRule("closeback_ge020", "D1 close вернулся за уровень ≥0,20 ATR", "d1_sweep", (ge("close_back_atr", 0.20),)),
    FocusedRule("closeback_ge035", "D1 close вернулся за уровень ≥0,35 ATR", "d1_sweep", (ge("close_back_atr", 0.35),)),
    FocusedRule("range_ge125", "Большой D1 бар ≥1,25 ATR", "d1_size", (ge("range_atr", 1.25),)),
    FocusedRule("range_ge150", "Большой D1 бар ≥1,50 ATR", "d1_size", (ge("range_atr", 1.50),)),
    FocusedRule("range_le200", "D1 бар ≤2,00 ATR", "d1_size", (le("range_atr", 2.00),)),
    FocusedRule("volume_med_ge100", "D1 tick-volume ≥ медианы 20", "d1_volume", (ge("d1_volume_ratio", 1.00),)),
    FocusedRule("volume_med_ge150", "D1 tick-volume ≥1,5× медианы 20", "d1_volume", (ge("d1_volume_ratio", 1.50),)),
    FocusedRule("volume_prev_ge150", "D1 tick-volume ≥1,5× прошлого бара", "d1_volume", (ge("volume_prev_ratio", 1.50),)),
    FocusedRule("volume_prev_ge200", "D1 tick-volume ≥2× прошлого бара", "d1_volume", (ge("volume_prev_ratio", 2.00),)),
    FocusedRule("reversal_body", "Тело D1 закрылось в сторону SHORT", "d1_shape", (ge("d1_reversal_body", 1.0),)),
    FocusedRule("exit_wick_le020", "Нижний хвост в сторону D1 close ≤20%", "d1_shape", (le("exit_wick_fraction", 0.20),)),
    FocusedRule(
        "big_volume_bar",
        "D1 ≥1,5 ATR и объём ≥1,5× прошлого",
        "d1_combined",
        (ge("range_atr", 1.50), ge("volume_prev_ratio", 1.50)),
    ),
    FocusedRule(
        "big_clean_volume_bar",
        "Большой медвежий D1, малый нижний хвост, объём ≥1,5×",
        "d1_combined",
        (
            ge("range_atr", 1.50), ge("volume_prev_ratio", 1.50),
            ge("d1_reversal_body", 1.0), le("exit_wick_fraction", 0.20),
        ),
    ),
    FocusedRule(
        "overshoot_closeback",
        "Вынос ≥0,20 ATR и возврат ≥0,20 ATR",
        "d1_combined",
        (ge("overshoot_atr", 0.20), ge("close_back_atr", 0.20)),
    ),

    FocusedRule("position50_ge060", "D1 close в верхних 40% диапазона 50 дней", "position", (ge("position50", 0.60),)),
    FocusedRule("position50_ge075", "D1 close в верхней четверти диапазона 50 дней", "position", (ge("position50", 0.75),)),
    FocusedRule("position100_ge060", "D1 close в верхних 40% диапазона 100 дней", "position", (ge("position100", 0.60),)),
    FocusedRule("position100_ge075", "D1 close в верхней четверти диапазона 100 дней", "position", (ge("position100", 0.75),)),
    FocusedRule("move2_ge000", "Последние 2 D1 ещё двигались вверх", "momentum", (ge("aligned_move2", 0.0),)),
    FocusedRule("move2_000_100", "Движение 2 D1: 0…1 ATR вверх", "momentum", (between("aligned_move2", 0.0, 1.0),)),
    FocusedRule("momentum_acceleration", "2-дневный импульс сильнее 5-дневного", "momentum", (ge("momentum_acceleration", 0.0),)),
    FocusedRule("momentum_deceleration", "2-дневный импульс слабее 5-дневного", "momentum", (le("momentum_acceleration", 0.0),)),

    FocusedRule("weekday_mon_wed", "Сигнал в понедельник–среду", "calendar", (one_of("signal_weekday", 0, 1, 2),)),
    FocusedRule("weekday_thu_fri", "Сигнал в четверг–пятницу", "calendar", (one_of("signal_weekday", 3, 4),)),
    FocusedRule("breadth_median_le0", "Остальные USD-пары не подтверждают вынос", "breadth", (le("broad_median", 0.0),)),
    FocusedRule("breadth_share_le050", "Вынос подтверждают ≤50% остальных USD-пар", "breadth", (le("broad_breadth", 0.50),)),
    FocusedRule("breadth_median_ge0", "Остальные USD-пары подтверждают вынос", "breadth", (ge("broad_median", 0.0),)),

    FocusedRule("h1_close_quality_060", "Первая H1 закрылась в 60% SHORT-диапазона", "h1_quality", (ge("close_quality", 0.60),)),
    FocusedRule("h1_close_quality_070", "Первая H1 закрылась в 70% SHORT-диапазона", "h1_quality", (ge("close_quality", 0.70),)),
    FocusedRule("h1_depth_ge005", "H1 вернулась за уровень ≥0,05 D1 ATR", "h1_quality", (ge("depth_inside_atr", 0.05),)),
    FocusedRule("h1_depth_ge010", "H1 вернулась за уровень ≥0,10 D1 ATR", "h1_quality", (ge("depth_inside_atr", 0.10),)),
    FocusedRule("h1_body_d1_ge005", "Тело H1 ≥0,05 D1 ATR", "h1_quality", (ge("body_d1_atr", 0.05),)),
    FocusedRule("h1_volume_le100", "H1 tick-volume ≤ медианы 20", "h1_volume", (le("h1_volume_ratio", 1.00),)),
    FocusedRule("h1_volume_ge100", "H1 tick-volume ≥ медианы 20", "h1_volume", (ge("h1_volume_ratio", 1.00),)),
    FocusedRule("h1_no_chase_025", "Вход не дальше 0,25 ATR от уровня", "execution", (le("chase_atr", 0.25),)),
    FocusedRule("h1_fast_6", "Первая разворотная H1 не позднее 6 баров", "timing", (le("delay_bars", 6.0),)),
    FocusedRule("h1_hour_07_10", "Подтверждение H1 в 07:00–10:00 UTC", "timing", (between("confirm_hour", 7.0, 10.0),)),
    FocusedRule("h1_hour_11_15", "Подтверждение H1 в 11:00–15:00 UTC", "timing", (between("confirm_hour", 11.0, 15.0),)),

    FocusedRule("h1_hold_inside", "Следующая H1 удержала возврат за уровень", "sequence", entry_mode="hold_inside"),
    FocusedRule("h1_followthrough", "Две H1 подряд направлены в SHORT", "sequence", entry_mode="followthrough"),
    FocusedRule("h1_break_extreme", "Следующая H1 пробила low подтверждения", "sequence", entry_mode="break_extreme"),
    FocusedRule("h4_hold_inside", "H4 с первой H1 закрылась обратно за уровень", "h4", entry_mode="h4_hold"),
    FocusedRule("h4_reversal_body", "H4 удержала уровень и закрылась медвежьим телом", "h4", entry_mode="h4_reversal"),
    FocusedRule("h4_close_quality_060", "H4 удержала уровень и закрылась в нижних 40%", "h4", entry_mode="h4_quality60"),
]


BASE_RULE = v4.AdvancedRule(
    "atrtrend_upper_sweep",
    "ATR≤1,2 + тренд 0–2 + верхний вынос",
    "v4_base",
    max_atr_ratio100=1.2,
    trend_min=0.0,
    trend_max=2.0,
    sweep_side=1,
)


def finite_feature(arrays: dict[str, np.ndarray], field: str, index: int) -> float:
    value = float(arrays[field][index])
    return value if math.isfinite(value) else math.nan


def record_features(
    bundle: study.PairBundle,
    record: study.SweepRecord,
    h1_features: dict[str, float | int],
) -> dict[str, float | int]:
    arrays = bundle.full_arrays
    spike = record.spike_index
    previous_volume = float(arrays["volume"][spike - 1]) if spike > 0 else math.nan
    current_volume = float(arrays["volume"][spike])
    volume_prev_ratio = current_volume / previous_volume if previous_volume > 0.0 else math.nan
    aligned_move2 = record.sweep_side * finite_feature(arrays, "prior_move2", spike)
    aligned_move3 = record.sweep_side * finite_feature(arrays, "prior_move3", spike)
    exit_wick_field = "lower_wick_fraction" if record.reversal_direction < 0 else "upper_wick_fraction"
    d1_direction = int(arrays["direction"][spike])
    signal_weekday = int(((record.spike_time // study.DAY_MS) + 3) % 7)
    return {
        "overshoot_atr": record.overshoot_atr,
        "wick_fraction": record.wick_fraction,
        "close_back_atr": record.close_back_atr,
        "range_atr": record.range_atr,
        "d1_volume_ratio": math.exp(record.log_volume_ratio),
        "volume_prev_ratio": volume_prev_ratio,
        "d1_reversal_body": int(d1_direction == record.reversal_direction),
        "exit_wick_fraction": finite_feature(arrays, exit_wick_field, spike),
        "position50": finite_feature(arrays, "position50", spike),
        "position100": finite_feature(arrays, "position100", spike),
        "aligned_move2": aligned_move2,
        "aligned_move3": aligned_move3,
        "momentum_acceleration": aligned_move2 - record.trend_extension,
        "signal_weekday": signal_weekday,
        "broad_median": record.broad_median,
        "broad_breadth": record.broad_breadth,
        **h1_features,
    }


def condition_passes(condition: Condition, features: dict[str, float | int]) -> bool:
    raw = features.get(condition.field)
    if raw is None:
        return False
    value = float(raw)
    if not math.isfinite(value):
        return False
    if condition.operator == "ge":
        return value >= float(condition.value)
    if condition.operator == "le":
        return value <= float(condition.value)
    if condition.operator == "between":
        low, high = condition.value
        return float(low) <= value <= float(high)
    if condition.operator == "in":
        return value in {float(item) for item in condition.value}
    raise ValueError(f"unsupported condition operator: {condition.operator}")


def h4_entry(
    bundle: study.PairBundle,
    record: study.SweepRecord,
    first: int,
    mode: str,
) -> tuple[int, int, dict[str, float]] | None:
    h1 = bundle.h1
    first_time = int(h1["time"][first])
    block_start = first_time // H4_MS * H4_MS
    expected = np.arange(block_start, block_start + H4_MS, study.HOUR_MS, dtype=np.int64)
    positions = np.searchsorted(h1["time"], expected, side="left")
    if np.any(positions >= len(h1["time"])):
        return None
    if not np.array_equal(h1["time"][positions].astype(np.int64, copy=False), expected):
        return None
    block_end = block_start + H4_MS
    entry = int(np.searchsorted(h1["time"], block_end, side="left"))
    if entry >= len(h1["time"]) or int(h1["time"][entry]) != block_end:
        return None
    if block_end >= record.planned_exit_time:
        return None
    h4_open = float(h1["open"][int(positions[0])])
    h4_close = float(h1["close"][int(positions[-1])])
    h4_high = float(np.max(h1["high"][positions]))
    h4_low = float(np.min(h1["low"][positions]))
    if not v4.is_inside(record, h4_close):
        return None
    body_direction = int(np.sign(h4_close - h4_open))
    bar_range = max(1e-12, h4_high - h4_low)
    close_quality = (
        (h4_close - h4_low) / bar_range
        if record.reversal_direction > 0 else
        (h4_high - h4_close) / bar_range
    )
    if mode in {"h4_reversal", "h4_quality60"} and body_direction != record.reversal_direction:
        return None
    if mode == "h4_quality60" and close_quality < 0.60:
        return None
    return entry - 1, entry, {
        "h4_close_quality": close_quality,
        "h4_body_direction": body_direction,
        "h4_range_d1_atr": bar_range / record.atr,
    }


def candidate_entry(
    bundle: study.PairBundle,
    record: study.SweepRecord,
    rule: FocusedRule,
    prepared: tuple[int, int, dict[str, float | int]],
) -> tuple[int, int, dict[str, float | int]] | None:
    first, base_entry, features = prepared
    if not all(condition_passes(condition, features) for condition in rule.conditions):
        return None
    if rule.entry_mode == "base":
        return first, base_entry, {**features, "entry_mode": rule.entry_mode, "sequence_bars": 1}
    if rule.entry_mode in {"hold_inside", "followthrough", "break_extreme"}:
        sequence_rule = v4.AdvancedRule("sequence", "sequence", "sequence", confirmation_mode=rule.entry_mode)
        sequence = v4.sequence_confirmation(sequence_rule, bundle, record, first)
        if sequence is None:
            return None
        final, entry = sequence
        if int(bundle.h1["time"][entry]) >= record.planned_exit_time:
            return None
        return final, entry, {
            **features,
            "entry_mode": rule.entry_mode,
            "sequence_bars": final - first + 1,
            "actual_chase_atr": record.reversal_direction * (
                float(bundle.h1["open"][entry]) - record.prior_level
            ) / record.atr,
        }
    if rule.entry_mode.startswith("h4_"):
        result = h4_entry(bundle, record, first, rule.entry_mode)
        if result is None:
            return None
        final, entry, h4_features = result
        return final, entry, {
            **features,
            **h4_features,
            "entry_mode": rule.entry_mode,
            "sequence_bars": entry - first,
            "actual_chase_atr": record.reversal_direction * (
                float(bundle.h1["open"][entry]) - record.prior_level
            ) / record.atr,
        }
    raise ValueError(f"unsupported entry mode: {rule.entry_mode}")


def split_end_times(bundle: study.PairBundle) -> dict[int, int]:
    times = bundle.historical.time
    ends: dict[int, int] = {}
    for split, edge in enumerate((*search.SPLIT_EDGES, 1.0)):
        index = int(len(times) * edge)
        ends[split] = int(times[index]) if index < len(times) else int(times[-1]) + study.DAY_MS
    return ends


def observation_rows(
    bundles: list[study.PairBundle],
    records: list[study.SweepRecord],
    rules: list[FocusedRule],
) -> list[dict]:
    bundles_by_id = {bundle.pair_id: bundle for bundle in bundles}
    boundaries = {bundle.pair_id: split_end_times(bundle) for bundle in bundles}
    rows: list[dict] = []
    for record in records:
        bundle = bundles_by_id[record.pair_id]
        base_found = v4.entry_for_rule(bundle, record, BASE_RULE)
        if base_found is None:
            continue
        first, base_entry, h1_features = base_found
        prepared = (first, base_entry, record_features(bundle, record, h1_features))
        signal = {
            "signal_id": f"{record.symbol}:{monitor.utc_iso(record.spike_time)[:10]}:UPPER",
            "symbol": record.symbol,
            "signal_date": monitor.utc_iso(record.spike_time)[:10],
            "direction": record.reversal_direction,
            "predicted_direction": "SHORT",
            "atr": record.atr,
            "news_context": "no_calendar",
        }
        for rule in rules:
            found = candidate_entry(bundle, record, rule, prepared)
            if found is None:
                continue
            confirm, entry, features = found
            for horizon in ALL_HORIZONS:
                outcome = monitor.excursion_row(
                    signal, bundle.h1, entry, rule.name, horizon, bundle.cost_bps
                )
                if not int(outcome.get("complete", 0)):
                    continue
                exit_time = int(bundle.h1["time"][entry + horizon - 1]) + study.HOUR_MS
                if (
                    record.split in boundaries[record.pair_id]
                    and exit_time > boundaries[record.pair_id][record.split]
                ):
                    continue
                rows.append({
                    "variant": rule.name,
                    "family": rule.family,
                    "label": rule.label,
                    "split": record.split,
                    "pair_id": record.pair_id,
                    "symbol": record.symbol,
                    "signal_id": signal["signal_id"],
                    "signal_date": signal["signal_date"],
                    "sweep_side": record.sweep_side,
                    "entry_time_ms": int(bundle.h1["time"][entry]),
                    "entry_utc": monitor.utc_iso(int(bundle.h1["time"][entry])),
                    "confirmation_utc": monitor.utc_iso(int(bundle.h1["time"][confirm]) + study.HOUR_MS),
                    "horizon": horizon,
                    "close_atr": float(outcome["close_move_atr"]),
                    "net_atr": float(outcome["close_net_atr"]),
                    "double_cost_atr": float(outcome["close_net_atr"] - outcome["cost_atr"]),
                    "mfe_atr": float(outcome["mfe_atr"]),
                    "mae_atr": float(outcome["mae_atr"]),
                    **features,
                })
    return rows


def rows_for(rows: list[dict], variant: str, split: int, horizon: int) -> list[dict]:
    return [
        row for row in rows
        if row["variant"] == variant
        and int(row["split"]) == split
        and int(row["horizon"]) == horizon
    ]


def add_focused_gates(
    table: list[dict],
    observations: list[dict],
    lopo: list[dict],
    floors: list[dict],
) -> None:
    base_row = next(row for row in table if row["variant"] == "upper_base_v4")
    floor_by_name = {str(row["variant"]): row for row in floors}
    for row in table:
        name = str(row["variant"])
        improvements_net: list[float] = []
        improvements_double: list[float] = []
        wilson_lows: list[float] = []
        for split in DEVELOPMENT_SPLITS:
            for horizon in PRIMARY_HORIZONS:
                prefix = ("train", "validation", "calibration")[split]
                improvements_net.append(
                    float(row[f"{prefix}_{horizon}h_mean_net_atr"])
                    - float(base_row[f"{prefix}_{horizon}h_mean_net_atr"])
                )
                improvements_double.append(
                    float(row[f"{prefix}_{horizon}h_mean_double_cost_atr"])
                    - float(base_row[f"{prefix}_{horizon}h_mean_double_cost_atr"])
                )
                selected = rows_for(observations, name, split, horizon)
                successes = sum(float(item["close_atr"]) > 0.0 for item in selected)
                wilson_lows.append(monitor.wilson_interval(successes, len(selected))[0])
        row["improvement_floor_net_atr"] = min(improvements_net)
        row["improvement_floor_double_cost_atr"] = min(improvements_double)
        row["development_wilson_low_floor_pct"] = min(wilson_lows)
        counts = (
            int(row["train_24h_events"]),
            int(row["validation_24h_events"]),
            int(row["calibration_24h_events"]),
        )
        row["focused_sample_gate"] = int(all(count >= required for count, required in zip(counts, MIN_SPLIT_COUNTS)))
        checks = [item for item in lopo if item["variant"] == name]
        row["lopo_floor_double_cost_atr"] = min(
            (float(item["floor_double_cost_atr"]) for item in checks), default=-math.inf
        )
        row["lopo_minimum_n"] = min(
            (int(item["minimum_split_horizon_n"]) for item in checks), default=0
        )
        stress = floor_by_name[name]
        row["floor_clip1_mean_atr"] = float(stress["floor_clip1_mean_atr"])
        row["floor_remove_best_mean_atr"] = float(stress["floor_remove_best_mean_atr"])
        row["floor_equal_pair_mean_atr"] = float(stress["floor_equal_pair_mean_atr"])
        row["positive_cost_gate"] = int(
            float(row["development_floor_double_cost_atr"]) > 0.0
            and float(row["development_floor_hit_pct"]) >= 50.0
        )
        row["incremental_gate"] = int(
            name != "upper_base_v4"
            and float(row["improvement_floor_net_atr"]) > 0.0
            and float(row["improvement_floor_double_cost_atr"]) > 0.0
        )
        row["outlier_gate"] = int(
            row["floor_clip1_mean_atr"] > 0.0
            and row["floor_remove_best_mean_atr"] > 0.0
            and row["floor_equal_pair_mean_atr"] > 0.0
        )
        row["lopo_gate"] = int(
            row["lopo_floor_double_cost_atr"] > 0.0
            and row["lopo_minimum_n"] >= MIN_LOPO_GROUP_COUNT
        )
        row["robust_upgrade"] = int(
            row["focused_sample_gate"]
            and row["positive_cost_gate"]
            and row["incremental_gate"]
            and row["outlier_gate"]
            and row["lopo_gate"]
        )


def select_candidate(table: list[dict]) -> tuple[dict, str]:
    robust = [row for row in table if int(row["robust_upgrade"]) == 1]
    if robust:
        return max(robust, key=lambda row: float(row["development_score"])), "robust_upgrade"
    qualified = [
        row for row in table
        if row["variant"] != "upper_base_v4" and int(row["focused_sample_gate"]) == 1
    ]
    if qualified:
        return max(qualified, key=lambda row: float(row["development_score"])), "exploratory_no_full_gate"
    return next(row for row in table if row["variant"] == "upper_base_v4"), "no_sample_qualified_refinement"


def monthly_signflip_max_floor(
    rows: list[dict],
    table: list[dict],
    observed_floor: float,
    iterations: int = 10_000,
    seed: int = 20_260_903,
) -> dict:
    names = [str(row["variant"]) for row in table if int(row["focused_sample_gate"]) == 1]
    months = sorted({
        str(row["signal_date"])[:7]
        for row in rows if int(row["split"]) in DEVELOPMENT_SPLITS
    })
    month_index = {month: index for index, month in enumerate(months)}
    groups: list[tuple[np.ndarray, float, int]] = []
    for name in names:
        for split in DEVELOPMENT_SPLITS:
            for horizon in PRIMARY_HORIZONS:
                selected = rows_for(rows, name, split, horizon)
                gross_by_month = np.zeros(len(months), dtype=np.float64)
                double_cost = 0.0
                for row in selected:
                    gross_by_month[month_index[str(row["signal_date"])[:7]]] += float(row["close_atr"])
                    double_cost += 2.0 * (float(row["close_atr"]) - float(row["net_atr"]))
                groups.append((gross_by_month, double_cost, len(selected)))
    if not names or not groups or not months:
        return {
            "iterations": iterations, "months": len(months), "variants_with_sample_gate": len(names),
            "observed_floor": observed_floor, "familywise_p_value": 1.0,
            "null_max_floor_95pct": 0.0,
        }
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(iterations, len(months)), replace=True)
    gross_matrix = np.stack([group[0] for group in groups], axis=1)
    costs = np.asarray([group[1] for group in groups], dtype=np.float64)
    counts = np.asarray([group[2] for group in groups], dtype=np.float64)
    simulated = (signs @ gross_matrix - costs) / counts
    variant_floors = []
    for offset in range(0, len(groups), 6):
        variant_floors.append(np.min(simulated[:, offset:offset + 6], axis=1))
    max_floor = np.max(np.stack(variant_floors, axis=1), axis=1)
    exceedances = int(np.count_nonzero(max_floor >= observed_floor))
    return {
        "iterations": iterations,
        "seed": seed,
        "months": len(months),
        "variants_with_sample_gate": len(names),
        "observed_floor": observed_floor,
        "familywise_p_value": (exceedances + 1.0) / (iterations + 1.0),
        "null_max_floor_95pct": float(np.quantile(max_floor, 0.95)),
        "null_max_floor_99pct": float(np.quantile(max_floor, 0.99)),
    }


def report_lines(
    table: list[dict],
    selected: dict,
    selection_tier: str,
    multiple_test: dict,
    horizons: list[dict],
    pairs: list[dict],
    seen_horizons: list[dict],
    tick_report_name: str,
) -> list[str]:
    selected_name = str(selected["variant"])
    robust_count = sum(int(row["robust_upgrade"]) for row in table)
    selected_final = next(row for row in horizons if row["variant"] == selected_name and row["horizon"] == 24)
    base_final = next(row for row in horizons if row["variant"] == "upper_base_v4" and row["horizon"] == 24)
    selected_seen = next((row for row in seen_horizons if row["variant"] == selected_name and row["horizon"] == 24), None)
    qualified = [row for row in table if int(row["focused_sample_gate"]) == 1]
    accuracy = sorted(qualified, key=lambda row: float(row["development_floor_hit_pct"]), reverse=True)[:8]
    familywise_pass = float(multiple_test["familywise_p_value"]) < 0.05
    promote = selection_tier == "robust_upgrade" and familywise_pass
    if promote:
        verdict = "Найден новый устойчивый development-фильтр, но он ещё не доказан новым forward."
    elif selection_tier == "robust_upgrade":
        verdict = "Фильтр прошёл внутренние stress-gates, но не выдержал поправку на множественный перебор."
    else:
        verdict = "Ни один из 48 дополнительных фильтров не улучшил v4-кандидат по всем строгим разрезам."

    lines = [
        "# Sweep Improvement Search v5 — третья волна",
        "",
        "## Чёткий итог",
        "",
        f"**{verdict}**",
        "",
        f"- База: верхний D1-вынос → SHORT, ATR20≤1,2×ATR100, предыдущее движение 0–2 ATR, первая разворотная H1.",
        f"- Проверено: **{len(RULES)}** правил (база + 48 refinements), заранее зафиксированы `{DECLARED_UTC}`.",
        f"- Полный robust-upgrade gate прошли: **{robust_count}**.",
        f"- Выбран для диагностики: **`{selected_name}` — {selected['label']}**.",
        f"- Статус выбора: `{selection_tier}`; новый shadow: **{'разрешён только как отдельный будущий тест' if promote else 'не добавлять'}**.",
        "",
        "## Что означал строгий допуск",
        "",
        f"- Минимум событий Train/Validation/Calibration: {MIN_SPLIT_COUNTS[0]}/{MIN_SPLIT_COUNTS[1]}/{MIN_SPLIT_COUNTS[2]}.",
        "- Положительный результат на 24h и 48h во всех трёх development-частях при двойных расходах.",
        "- Улучшение относительно v4-базы во всех шести split×horizon разрезах.",
        f"- Положительный leave-one-pair-out по всем 7 мажорам, минимум {MIN_LOPO_GROUP_COUNT} событий в худшей группе.",
        "- Положительно после clip ±1 ATR, удаления лучшего события и равного веса пар.",
        "- Old Final и просмотренный участок не участвовали в выборе; clean-forward с 2026-09-04 не использован.",
        "",
        "## Все варианты",
        "",
        "| Вариант | Семья | Train N/R24 | Val N/R24 | Cal N/R24 | Floor | Δ floor | Hit floor | Wilson low | LOPO | Robust |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(table, key=lambda item: float(item["development_score"]), reverse=True):
        lines.append(
            f"| `{row['variant']}` | {row['family']} | "
            f"{row['train_24h_events']}/{row['train_24h_mean_net_atr']:+.3f} | "
            f"{row['validation_24h_events']}/{row['validation_24h_mean_net_atr']:+.3f} | "
            f"{row['calibration_24h_events']}/{row['calibration_24h_mean_net_atr']:+.3f} | "
            f"{row['development_floor_double_cost_atr']:+.3f} | "
            f"{row['improvement_floor_double_cost_atr']:+.3f} | "
            f"{row['development_floor_hit_pct']:.1f}% | "
            f"{row['development_wilson_low_floor_pct']:.1f}% | "
            f"{row['lopo_floor_double_cost_atr']:+.3f} | {row['robust_upgrade']} |"
        )

    lines.extend([
        "",
        "## Поиск точности около 70%",
        "",
        "Ниже только варианты с достаточной выборкой; `Hit floor` — худшая фактическая точность среди 24h/48h и трёх development-частей, `Wilson low` — её консервативная 95% нижняя граница.",
        "",
        "| Вариант | Описание | Hit floor | Wilson low floor | Mean floor 2×cost |",
        "|---|---|---:|---:|---:|",
    ])
    for row in accuracy:
        lines.append(
            f"| `{row['variant']}` | {row['label']} | {row['development_floor_hit_pct']:.1f}% | "
            f"{row['development_wilson_low_floor_pct']:.1f}% | {row['development_floor_double_cost_atr']:+.3f} ATR |"
        )

    lines.extend([
        "",
        "## Поправка на перебор внутри v5",
        "",
        f"- Месячный sign-flip: {multiple_test['iterations']} итераций, {multiple_test['months']} блоков.",
        f"- В family-wise максимум вошло правил с достаточной выборкой: {multiple_test['variants_with_sample_gate']}.",
        f"- Наблюдаемый floor выбранного правила: {multiple_test['observed_floor']:+.4f} ATR.",
        f"- Family-wise p-value: **{multiple_test['familywise_p_value']:.4f}**; 95% null maximum: {multiple_test['null_max_floor_95pct']:+.4f} ATR.",
        "- Это поправка только внутри этой заранее объявленной волны; она не стирает риск повторного исследования той же истории в v3/v4/v5.",
        "",
        "## Old Final — только диагностика",
        "",
        f"- v4-база 24h: N={base_final['events']}, hit={base_final['hit_pct']:.1f}%, mean={base_final['mean_net_atr']:+.4f} ATR.",
        f"- `{selected_name}` 24h: N={selected_final['events']}, hit={selected_final['hit_pct']:.1f}%, mean={selected_final['mean_net_atr']:+.4f} ATR, CI {selected_final['mean_ci_low']:+.3f}…{selected_final['mean_ci_high']:+.3f}.",
    ])
    if selected_seen:
        lines.append(
            f"- Уже просмотренный участок до clean-forward: N={selected_seen['events']}, hit={selected_seen['hit_pct']:.1f}%, mean={selected_seen['mean_net_atr']:+.4f} ATR."
        )
    lines.extend([
        "",
        "### Горизонты выбранного правила",
        "",
        "| H | N | Hit | Mean net ATR | 95% CI | MFE | MAE |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in horizons:
        if row["variant"] != selected_name:
            continue
        lines.append(
            f"| {row['horizon']}h | {row['events']} | {row['hit_pct']:.1f}% | {row['mean_net_atr']:+.3f} | "
            f"{row['mean_ci_low']:+.3f}…{row['mean_ci_high']:+.3f} | {row['mean_mfe_atr']:.3f} | {row['mean_mae_atr']:.3f} |"
        )
    lines.extend([
        "",
        "### По парам, Old Final, 24h",
        "",
        "| Пара | N | Hit | Mean net ATR |",
        "|---|---:|---:|---:|",
    ])
    for row in pairs:
        lines.append(f"| {row['symbol']} | {row['events']} | {row['hit_pct']:.1f}% | {row['mean_net_atr']:+.3f} |")
    lines.extend([
        "",
        "## Отдельная проверка исполнения",
        "",
        f"См. `{tick_report_name}`: 4 из 5 уже просмотренных сигналов покрыты сырыми bid/ask-тиками; midpoint +0,361 ATR, исполнимый SHORT bid→ask +0,359 ATR. Это подтверждает расчёт спреда, но N=4 ничего не доказывает о доходности.",
        "",
        "## Практическое решение",
        "",
        "- Замороженные v3/v4 shadow-журналы не менять.",
        "- Не искать 70% за счёт малых подвыборок: требовать достаточный N и нижнюю границу Wilson, а не только красивый raw hit.",
        "- Если новый robust-upgrade отсутствует, продолжать собирать чистый v4 upper-sweep forward; это информативнее ещё одного перебора той же истории.",
        "- Ни один результат не означает «движение точно будет таким»: оценивается вероятностное преимущество, а не гарантия.",
    ])
    return lines


def run(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root).resolve()
    costs = base.load_costs(Path(args.costs).resolve())
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report).resolve()
    cutoff_end = study.parse_day(args.cutoff) + study.DAY_MS
    clean_start = study.parse_day(args.clean_forward_start)
    as_of = study.parse_day(args.as_of)
    bundles = [
        study.make_pair_bundle(cache_root, pair_id, symbol, costs, cutoff_end, as_of)
        for pair_id, symbol in enumerate(search.CORE_MAJORS)
    ]
    usd_factor = study.build_usd_factor(bundles)
    historical, forward = study.build_records(bundles, cutoff_end, usd_factor, set())
    historical_rows = observation_rows(bundles, historical, RULES)
    table = v3.development_table(historical_rows, RULES)
    names = [rule.name for rule in RULES]
    lopo = v3.leave_one_pair_out(historical_rows, names)
    details = postcheck.split_horizon_rows(historical_rows, tuple(names))
    floors = postcheck.variant_floors(details, tuple(names))
    add_focused_gates(table, historical_rows, lopo, floors)
    selected, selection_tier = select_candidate(table)
    selected_name = str(selected["variant"])
    selected["selected_pre_diagnostic"] = 1
    multiple_test = monthly_signflip_max_floor(
        historical_rows, table, float(selected["development_floor_double_cost_atr"])
    )

    diagnostic_names = list(dict.fromkeys(["upper_base_v4", selected_name]))
    horizons = v3.horizon_rows(historical_rows, diagnostic_names, 3, "diagnostic_final")
    pairs = v3.pair_breakdown(historical_rows, selected_name, 3, 24)
    seen_records = v3.old_forward_records(forward, cutoff_end, clean_start)
    seen_rules = [rule for rule in RULES if rule.name in diagnostic_names]
    seen_rows = observation_rows(bundles, seen_records, seen_rules)
    seen_horizons = v3.horizon_rows(seen_rows, diagnostic_names, None, "seen_forward")
    selected_rule = next(rule for rule in RULES if rule.name == selected_name)
    promote = selection_tier == "robust_upgrade" and float(multiple_test["familywise_p_value"]) < 0.05
    candidate = {
        "strategy": "sweep_improvement_v5",
        "status": "RESEARCH_ONLY_NOT_LIVE",
        "autotrade_enabled": False,
        "declared_utc": DECLARED_UTC,
        "created_utc": datetime.now(tz=timezone.utc).isoformat(),
        "clean_forward_start": args.clean_forward_start,
        "clean_forward_was_used": False,
        "variant_count": len(RULES),
        "selection_tier": selection_tier,
        "selected": selected_name,
        "selected_rule": asdict(selected_rule),
        "robust_upgrade": int(selected["robust_upgrade"]),
        "familywise_p_value": float(multiple_test["familywise_p_value"]),
        "new_shadow_allowed": bool(promote),
        "decision": (
            "Separate future shadow may be reviewed; do not alter v3/v4"
            if promote else
            "No new shadow; continue the frozen v4 forward monitor"
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(output_dir / "sweep_improvement_v5_variants.csv", table)
    base.write_csv(output_dir / "sweep_improvement_v5_observations.csv", historical_rows + seen_rows)
    base.write_csv(output_dir / "sweep_improvement_v5_horizons.csv", horizons + seen_horizons)
    base.write_csv(output_dir / "sweep_improvement_v5_pairs.csv", pairs)
    base.write_csv(output_dir / "sweep_improvement_v5_lopo.csv", lopo)
    base.write_csv(output_dir / "sweep_improvement_v5_stress_floors.csv", floors)
    (output_dir / "sweep_improvement_v5_multiple_testing.json").write_text(
        json.dumps(v3.json_safe(multiple_test), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "sweep_improvement_v5_candidate.json").write_text(
        json.dumps(v3.json_safe(candidate), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(report_lines(
            table, selected, selection_tier, multiple_test, horizons, pairs,
            seen_horizons, Path(args.tick_report).name,
        )),
        encoding="utf-8",
    )
    print(
        f"V5 selected={selected_name} tier={selection_tier} "
        f"robust={selected['robust_upgrade']} floor={selected['development_floor_double_cost_atr']:+.5f} "
        f"delta={selected['improvement_floor_double_cost_atr']:+.5f} "
        f"fwer_p={multiple_test['familywise_p_value']:.5f}",
        flush=True,
    )
    print(f"REPORT {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Third predeclared focused search around the frozen v4 upper-sweep candidate")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--costs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--tick-report", required=True)
    parser.add_argument("--cutoff", default="2026-07-14")
    parser.add_argument("--clean-forward-start", default=CLEAN_FORWARD_START)
    parser.add_argument("--as-of", default="2026-09-03")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
