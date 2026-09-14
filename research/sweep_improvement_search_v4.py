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


DECLARED_UTC = "2026-09-03T16:28:00Z"
CLEAN_FORWARD_START = "2026-09-04"
ALL_HORIZONS = (6, 12, 24, 48)
PRIMARY_HORIZONS = (24, 48)


@dataclass(frozen=True)
class AdvancedRule:
    name: str
    label: str
    family: str
    min_atr_ratio100: float = -math.inf
    max_atr_ratio100: float = math.inf
    trend_min: float = -math.inf
    trend_max: float = math.inf
    max_tr5_ratio20: float = math.inf
    max_prior_range5_atr: float = math.inf
    sweep_side: int = 0
    min_broad_median: float = -math.inf
    max_broad_median: float = math.inf
    min_broad_breadth: float = -math.inf
    max_broad_breadth: float = math.inf
    min_d1_body_fraction: float = 0.0
    max_d1_body_fraction: float = 1.0
    min_aligned_prior_streak: int = -100
    min_delay_bars: int = 1
    max_delay_bars: int = 48
    min_h1_range_atr: float = 0.0
    min_h1_body_fraction: float = 0.0
    max_h1_volume_ratio: float = math.inf
    confirmation_mode: str = "base"


RULES = [
    AdvancedRule("base_h1_reversal", "Базовая встречная H1-свеча", "baseline"),

    AdvancedRule("atr120_trend_0_2", "ATR20≤1,2 ATR100 + тренд 0–2 ATR", "best_combo", max_atr_ratio100=1.2, trend_min=0.0, trend_max=2.0),
    AdvancedRule("atr110_trend_0_2", "ATR20≤1,1 ATR100 + тренд 0–2 ATR", "best_combo", max_atr_ratio100=1.1, trend_min=0.0, trend_max=2.0),
    AdvancedRule("atr120_trend_0_1_5", "ATR20≤1,2 ATR100 + тренд 0–1,5 ATR", "best_combo", max_atr_ratio100=1.2, trend_min=0.0, trend_max=1.5),
    AdvancedRule("atr120_trend_0_2_5", "ATR20≤1,2 ATR100 + тренд 0–2,5 ATR", "best_combo", max_atr_ratio100=1.2, trend_min=0.0, trend_max=2.5),
    AdvancedRule("atr100_trend_0_2", "ATR20≤1,0 ATR100 + тренд 0–2 ATR", "best_combo", max_atr_ratio100=1.0, trend_min=0.0, trend_max=2.0),

    AdvancedRule("compression_tr5_le080", "Средний TR предыдущих 5 D1 ≤0,8 ATR20", "compression", max_tr5_ratio20=0.8),
    AdvancedRule("compression_tr5_le100", "Средний TR предыдущих 5 D1 ≤1,0 ATR20", "compression", max_tr5_ratio20=1.0),
    AdvancedRule("compression_range5_le250", "Диапазон предыдущих 5 D1 ≤2,5 ATR", "compression", max_prior_range5_atr=2.5),
    AdvancedRule("compression_range5_le350", "Диапазон предыдущих 5 D1 ≤3,5 ATR", "compression", max_prior_range5_atr=3.5),
    AdvancedRule("atrtrend_tr5_le100", "ATR≤1,2 + тренд 0–2 + TR5≤1 ATR", "compression", max_atr_ratio100=1.2, trend_min=0.0, trend_max=2.0, max_tr5_ratio20=1.0),
    AdvancedRule("trend_range5_le350", "Тренд 0–2 + диапазон 5 D1≤3,5 ATR", "compression", trend_min=0.0, trend_max=2.0, max_prior_range5_atr=3.5),

    AdvancedRule("lower_sweep_only", "Только вынос нижнего уровня → LONG", "side", sweep_side=-1),
    AdvancedRule("upper_sweep_only", "Только вынос верхнего уровня → SHORT", "side", sweep_side=1),
    AdvancedRule("trend_lower_sweep", "Тренд 0–2 + нижний вынос", "side", trend_min=0.0, trend_max=2.0, sweep_side=-1),
    AdvancedRule("trend_upper_sweep", "Тренд 0–2 + верхний вынос", "side", trend_min=0.0, trend_max=2.0, sweep_side=1),
    AdvancedRule("atrtrend_lower_sweep", "ATR≤1,2 + тренд 0–2 + нижний вынос", "side", max_atr_ratio100=1.2, trend_min=0.0, trend_max=2.0, sweep_side=-1),
    AdvancedRule("atrtrend_upper_sweep", "ATR≤1,2 + тренд 0–2 + верхний вынос", "side", max_atr_ratio100=1.2, trend_min=0.0, trend_max=2.0, sweep_side=1),

    AdvancedRule("broad_median_le0", "Медиана движения остальных USD-пар ≤0", "breadth", max_broad_median=0.0),
    AdvancedRule("broad_median_ge0", "Медиана движения остальных USD-пар ≥0", "breadth", min_broad_median=0.0),
    AdvancedRule("broad_share_le050", "Доля согласованных USD-пар ≤50%", "breadth", max_broad_breadth=0.5),
    AdvancedRule("broad_share_ge050", "Доля согласованных USD-пар ≥50%", "breadth", min_broad_breadth=0.5),
    AdvancedRule("trend_broad_median_le0", "Тренд 0–2 + медиана остальных пар ≤0", "breadth", trend_min=0.0, trend_max=2.0, max_broad_median=0.0),

    AdvancedRule("confirm_fast_6", "H1-подтверждение не позднее 6 баров", "h1_confirmation", max_delay_bars=6),
    AdvancedRule("confirm_delay_7_12", "H1-подтверждение на 7–12 баре", "h1_confirmation", min_delay_bars=7, max_delay_bars=12),
    AdvancedRule("h1_range_ge075", "Диапазон подтверждающей H1 ≥0,75 H1 ATR", "h1_confirmation", min_h1_range_atr=0.75),
    AdvancedRule("h1_body_ge050", "Тело подтверждающей H1 ≥50% диапазона", "h1_confirmation", min_h1_body_fraction=0.5),
    AdvancedRule("h1_volume_le100", "Объём подтверждающей H1 ≤ медианы 20", "h1_confirmation", max_h1_volume_ratio=1.0),
    AdvancedRule("midpoint_reclaim", "H1 закрывается за серединой D1-выноса", "h1_confirmation", confirmation_mode="midpoint"),
    AdvancedRule("h1_engulfing", "H1-подтверждение поглощает тело предыдущей H1", "h1_confirmation", confirmation_mode="engulfing"),
    AdvancedRule("h1_hold_inside", "После H1-разворота следующий H1 close удерживает уровень", "h1_sequence", confirmation_mode="hold_inside"),
    AdvancedRule("h1_break_extreme", "Следующий H1 close пробивает экстремум свечи подтверждения", "h1_sequence", confirmation_mode="break_extreme"),
    AdvancedRule("h1_followthrough", "Две подряд H1 в сторону разворота внутри уровня", "h1_sequence", confirmation_mode="followthrough"),
    AdvancedRule("atrtrend_followthrough", "ATR≤1,2 + тренд 0–2 + две H1 подтверждения", "h1_sequence", max_atr_ratio100=1.2, trend_min=0.0, trend_max=2.0, confirmation_mode="followthrough"),

    AdvancedRule("prior_streak_aligned2", "Перед выносом ≥2 D1 подряд в сторону выноса", "d1_structure", min_aligned_prior_streak=2),
    AdvancedRule("d1_wick_dominant", "Тело D1-выноса ≤50% диапазона", "d1_structure", max_d1_body_fraction=0.5),
    AdvancedRule("d1_body_dominant", "Тело D1-выноса ≥50% диапазона", "d1_structure", min_d1_body_fraction=0.5),
]


def finite_value(arrays: dict[str, np.ndarray], field: str, index: int) -> float | None:
    value = float(arrays[field][index])
    return value if math.isfinite(value) else None


def d1_rule_passes(rule: AdvancedRule, bundle: study.PairBundle, record: study.SweepRecord) -> bool:
    arrays = bundle.full_arrays
    spike = record.spike_index
    atr_ratio = finite_value(arrays, "atr_ratio100", spike)
    tr5_ratio = finite_value(arrays, "tr5_ratio20", spike)
    prior_range5 = finite_value(arrays, "prior_range5_atr", spike)
    d1_body = finite_value(arrays, "body_fraction", spike)
    if (math.isfinite(rule.min_atr_ratio100) or math.isfinite(rule.max_atr_ratio100)) and atr_ratio is None:
        return False
    if atr_ratio is not None and not (rule.min_atr_ratio100 <= atr_ratio <= rule.max_atr_ratio100):
        return False
    if not (rule.trend_min <= record.trend_extension <= rule.trend_max):
        return False
    if math.isfinite(rule.max_tr5_ratio20) and (tr5_ratio is None or tr5_ratio > rule.max_tr5_ratio20):
        return False
    if math.isfinite(rule.max_prior_range5_atr) and (prior_range5 is None or prior_range5 > rule.max_prior_range5_atr):
        return False
    if rule.sweep_side and record.sweep_side != rule.sweep_side:
        return False
    if not (rule.min_broad_median <= record.broad_median <= rule.max_broad_median):
        return False
    if not (rule.min_broad_breadth <= record.broad_breadth <= rule.max_broad_breadth):
        return False
    if d1_body is None or not (rule.min_d1_body_fraction <= d1_body <= rule.max_d1_body_fraction):
        return False
    if rule.min_aligned_prior_streak > -100:
        if spike <= 0:
            return False
        previous_direction = int(arrays["direction"][spike - 1])
        previous_streak = int(arrays["streak"][spike - 1])
        aligned_streak = previous_streak if previous_direction == record.sweep_side else -previous_streak
        if aligned_streak < rule.min_aligned_prior_streak:
            return False
    return True


def is_inside(record: study.SweepRecord, close: float) -> bool:
    return close < record.prior_level if record.sweep_side > 0 else close > record.prior_level


def is_directional_bar(h1: dict[str, np.ndarray], index: int, direction: int) -> bool:
    return int(np.sign(float(h1["close"][index]) - float(h1["open"][index]))) == direction


def contiguous(h1: dict[str, np.ndarray], left: int, right: int) -> bool:
    return int(h1["time"][right]) - int(h1["time"][left]) == study.HOUR_MS


def sequence_confirmation(
    rule: AdvancedRule,
    bundle: study.PairBundle,
    record: study.SweepRecord,
    first: int,
) -> tuple[int, int] | None:
    h1 = bundle.h1
    mode = rule.confirmation_mode
    if mode in {"base", "midpoint", "engulfing"}:
        final = first
        entry = first + 1
        if entry >= len(h1["time"]) or not contiguous(h1, final, entry):
            return None
        if mode == "midpoint":
            close = float(h1["close"][first])
            crossed = close >= record.midpoint if record.reversal_direction > 0 else close <= record.midpoint
            if not crossed:
                return None
        if mode == "engulfing":
            if first <= 0 or not contiguous(h1, first - 1, first):
                return None
            previous_open = float(h1["open"][first - 1])
            previous_close = float(h1["close"][first - 1])
            current_open = float(h1["open"][first])
            current_close = float(h1["close"][first])
            if record.reversal_direction > 0:
                engulfed = current_open <= previous_close and current_close >= previous_open
            else:
                engulfed = current_open >= previous_close and current_close <= previous_open
            if not engulfed:
                return None
        return final, entry

    second = first + 1
    entry = first + 2
    if entry >= len(h1["time"]) or not contiguous(h1, first, second) or not contiguous(h1, second, entry):
        return None
    second_close = float(h1["close"][second])
    if not is_inside(record, second_close):
        return None
    if mode == "hold_inside":
        return second, entry
    if mode == "followthrough":
        return (second, entry) if is_directional_bar(h1, second, record.reversal_direction) else None
    if mode == "break_extreme":
        broken = (
            second_close > float(h1["high"][first])
            if record.reversal_direction > 0
            else second_close < float(h1["low"][first])
        )
        return (second, entry) if broken else None
    raise ValueError(f"unsupported confirmation mode: {mode}")


def entry_for_rule(
    bundle: study.PairBundle,
    record: study.SweepRecord,
    rule: AdvancedRule,
) -> tuple[int, int, dict[str, float | int]] | None:
    if not d1_rule_passes(rule, bundle, record):
        return None
    h1 = bundle.h1
    available = record.spike_time + study.DAY_MS
    start = int(np.searchsorted(h1["time"], available, side="left"))
    end = int(np.searchsorted(h1["time"], record.planned_exit_time, side="left"))
    for first in range(start, min(end, len(h1["time"]) - 1)):
        timestamp = int(h1["time"][first])
        hour = int((timestamp // study.HOUR_MS) % 24)
        if hour < 7 or hour > 15:
            continue
        close = float(h1["close"][first])
        if not is_inside(record, close) or not is_directional_bar(h1, first, record.reversal_direction):
            continue
        first_entry = first + 1
        if first_entry >= len(h1["time"]) or not contiguous(h1, first, first_entry):
            continue
        features = v3.confirmation_features(bundle, record, start, first, first_entry)
        h1_range_atr = finite_value(h1, "range_atr", first)
        if h1_range_atr is None or h1_range_atr < rule.min_h1_range_atr:
            continue
        if float(features["body_fraction"]) < rule.min_h1_body_fraction:
            continue
        if float(features["h1_volume_ratio"]) > rule.max_h1_volume_ratio:
            continue
        sequence = sequence_confirmation(rule, bundle, record, first)
        if sequence is None:
            continue
        final, entry = sequence
        entry_hour = int((int(h1["time"][entry]) // study.HOUR_MS) % 24)
        if entry_hour < 8 or entry_hour > 16:
            continue
        delay = final - start + 1
        if delay < rule.min_delay_bars or delay > rule.max_delay_bars:
            continue
        if int(h1["time"][entry]) >= record.planned_exit_time:
            continue
        features.update({
            "delay_bars": delay,
            "confirm_hour": int((int(h1["time"][final]) // study.HOUR_MS) % 24),
            "h1_range_atr": h1_range_atr,
            "sequence_bars": final - first + 1,
        })
        return final, entry, features
    return None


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
    rules: list[AdvancedRule],
) -> list[dict]:
    bundles_by_id = {bundle.pair_id: bundle for bundle in bundles}
    boundaries = {bundle.pair_id: split_end_times(bundle) for bundle in bundles}
    rows: list[dict] = []
    for record in records:
        bundle = bundles_by_id[record.pair_id]
        signal = {
            "signal_id": f"{record.symbol}:{monitor.utc_iso(record.spike_time)[:10]}:{'UPPER' if record.sweep_side > 0 else 'LOWER'}",
            "symbol": record.symbol,
            "signal_date": monitor.utc_iso(record.spike_time)[:10],
            "direction": record.reversal_direction,
            "predicted_direction": "LONG" if record.reversal_direction > 0 else "SHORT",
            "atr": record.atr,
            "news_context": "no_calendar",
        }
        for rule in rules:
            found = entry_for_rule(bundle, record, rule)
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


def add_robustness(table: list[dict], lopo: list[dict]) -> None:
    for row in table:
        checks = [item for item in lopo if item["variant"] == row["variant"]]
        row["lopo_floor_net_atr"] = min((float(item["floor_net_atr"]) for item in checks), default=-math.inf)
        row["lopo_floor_double_cost_atr"] = min((float(item["floor_double_cost_atr"]) for item in checks), default=-math.inf)
        row["lopo_floor_hit_pct"] = min((float(item["floor_hit_pct"]) for item in checks), default=0.0)
        row["lopo_positive_double_count"] = sum(float(item["floor_double_cost_atr"]) > 0.0 for item in checks)
        row["robust_eligible"] = int(
            int(row["eligible"]) == 1
            and row["lopo_floor_net_atr"] > 0.0
            and row["lopo_floor_double_cost_atr"] > 0.0
        )


def select_candidate(table: list[dict]) -> tuple[dict, str]:
    robust = [row for row in table if int(row["robust_eligible"]) == 1]
    if robust:
        return max(robust, key=lambda row: float(row["development_score"])), "robust_leave_one_pair_out"
    eligible = [row for row in table if int(row["eligible"]) == 1]
    if eligible:
        return max(eligible, key=lambda row: float(row["development_score"])), "development_only"
    return max(table, key=lambda row: float(row["development_score"])), "exploratory_no_gate_pass"


def report_lines(
    table: list[dict],
    selected: dict,
    selection_tier: str,
    horizons: list[dict],
    pairs: list[dict],
    paired: list[dict],
    lopo: list[dict],
    seen_horizons: list[dict],
) -> list[str]:
    name = str(selected["variant"])
    base_final = next(row for row in horizons if row["variant"] == "base_h1_reversal" and row["horizon"] == 24)
    selected_final = next(row for row in horizons if row["variant"] == name and row["horizon"] == 24)
    selected_seen = next((row for row in seen_horizons if row["variant"] == name and row["horizon"] == 24), None)
    robust_count = sum(int(row["robust_eligible"]) for row in table)
    eligible_count = sum(int(row["eligible"]) for row in table)
    final_positive = selected_final["mean_net_atr"] > 0.0
    final_confirmed = final_positive and selected_final["mean_ci_low"] > 0.0
    if robust_count and final_confirmed:
        verdict = "Найден устойчивый development-кандидат; old Final положителен, но уже просмотрен и не заменяет новый forward."
    elif robust_count:
        verdict = "Есть leave-one-pair-out устойчивый development-кандидат, но old Final не подтверждает его статистически."
    elif eligible_count:
        verdict = "Есть development-кандидаты, однако ни один не выдержал исключение каждой валютной пары."
    else:
        verdict = "Ни один из 37 новых вариантов не прошёл основной development-допуск."

    lines = [
        "# Sweep Improvement Search v4 — вторая волна",
        "",
        "## Итог",
        "",
        f"**{verdict}**",
        "",
        "## Защита эксперимента",
        "",
        f"- 37 вариантов объявлены до запуска: `{DECLARED_UTC}`.",
        "- Выбор использует только Train, Validation и Calibration.",
        "- Old Final и уже просмотренный forward показаны только после выбора.",
        f"- Чистый forward начинается {CLEAN_FORWARD_START} и не использован.",
        "- Существующие shadow-кандидаты не изменялись.",
        "- SL/TP не подбирались; проверены направления на 24h и 48h с обычными и двойными расходами.",
        "",
        "## Все варианты",
        "",
        "| Вариант | Семья | Train N/R24 | Val N/R24 | Cal N/R24 | Floor | 2×cost | Hit floor | LOPO 2× | Gate | Robust |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(table, key=lambda item: float(item["development_score"]), reverse=True):
        lines.append(
            f"| `{row['variant']}` | {row['family']} | "
            f"{row['train_24h_events']}/{row['train_24h_mean_net_atr']:+.3f} | "
            f"{row['validation_24h_events']}/{row['validation_24h_mean_net_atr']:+.3f} | "
            f"{row['calibration_24h_events']}/{row['calibration_24h_mean_net_atr']:+.3f} | "
            f"{row['development_floor_net_atr']:+.3f} | {row['development_floor_double_cost_atr']:+.3f} | "
            f"{row['development_floor_hit_pct']:.1f}% | {row['lopo_floor_double_cost_atr']:+.3f} | "
            f"{row['eligible']} | {row['robust_eligible']} |"
        )

    lines.extend([
        "",
        "## Выбранный до просмотра диагностики вариант",
        "",
        f"- `{name}` — {selected['label']}.",
        f"- Уровень выбора: `{selection_tier}`.",
        f"- Development floor: {selected['development_floor_net_atr']:+.4f} ATR.",
        f"- При двойных расходах: {selected['development_floor_double_cost_atr']:+.4f} ATR.",
        f"- Минимальная точность: {selected['development_floor_hit_pct']:.2f}%.",
        f"- Leave-one-pair-out floor при двойных расходах: {selected['lopo_floor_double_cost_atr']:+.4f} ATR.",
        "",
        "## Old Final — диагностика",
        "",
        f"- Base 24h: N={base_final['events']}, hit={base_final['hit_pct']:.1f}%, mean={base_final['mean_net_atr']:+.4f} ATR.",
        f"- `{name}` 24h: N={selected_final['events']}, hit={selected_final['hit_pct']:.1f}%, mean={selected_final['mean_net_atr']:+.4f} ATR, CI {selected_final['mean_ci_low']:+.3f}…{selected_final['mean_ci_high']:+.3f}.",
    ])
    if selected_seen:
        lines.append(
            f"- Уже просмотренный forward 24h: N={selected_seen['events']}, hit={selected_seen['hit_pct']:.1f}%, mean={selected_seen['mean_net_atr']:+.4f} ATR."
        )
    lines.extend([
        "",
        "### Горизонты",
        "",
        "| Вариант | H | N | Hit | Mean net ATR | 95% CI | MFE | MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in horizons:
        lines.append(
            f"| `{row['variant']}` | {row['horizon']}h | {row['events']} | {row['hit_pct']:.1f}% | "
            f"{row['mean_net_atr']:+.3f} | {row['mean_ci_low']:+.3f}…{row['mean_ci_high']:+.3f} | "
            f"{row['mean_mfe_atr']:.3f} | {row['mean_mae_atr']:.3f} |"
        )
    lines.extend([
        "",
        "### По парам выбранного варианта, 24h",
        "",
        "| Пара | N | Hit | Mean net ATR |",
        "|---|---:|---:|---:|",
    ])
    for row in pairs:
        lines.append(f"| {row['symbol']} | {row['events']} | {row['hit_pct']:.1f}% | {row['mean_net_atr']:+.3f} |")
    lines.extend([
        "",
        "### Совпавшие сигналы против базы",
        "",
        "| H | Совпало | Кандидат − base | Улучшилось |",
        "|---:|---:|---:|---:|",
    ])
    for row in paired:
        lines.append(
            f"| {row['horizon']}h | {row['matched_events']} | {row['mean_candidate_minus_base_atr']:+.4f} ATR | {row['positive_delta_pct']:.1f}% |"
        )
    lines.extend([
        "",
        "## Практическое решение",
        "",
        "- Замороженные shadow-фильтры v3 не меняются.",
        "- Новый вариант не получает автоторговлю и не смешивается с уже начатым журналом.",
        "- Если он прошёл robust-gate, его можно добавить только отдельным новым shadow со своей будущей границей.",
        "- Если robust-gate не пройден, результат остаётся исследовательским и параметры не подгоняются по Final.",
        "",
        "## Файлы",
        "",
        "- `sweep_improvement_v4_variants.csv` — все 37 вариантов.",
        "- `sweep_improvement_v4_observations.csv` — события без SL/TP.",
        "- `sweep_improvement_v4_horizons.csv` — Final/seen-forward и интервалы.",
        "- `sweep_improvement_v4_lopo.csv` — leave-one-pair-out.",
        "- `sweep_improvement_v4_candidate.json` — решение до нового forward.",
    ])
    return lines


def run(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root).resolve()
    costs = base.load_costs(Path(args.costs).resolve())
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report).resolve()
    cutoff_start = study.parse_day(args.cutoff)
    cutoff_end = cutoff_start + study.DAY_MS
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
    lopo = v3.leave_one_pair_out(historical_rows, [rule.name for rule in RULES])
    add_robustness(table, lopo)
    selected, selection_tier = select_candidate(table)
    selected_name = str(selected["variant"])
    selected["selected_pre_diagnostic"] = 1

    diagnostic_names = list(dict.fromkeys(["base_h1_reversal", selected_name]))
    horizons = v3.horizon_rows(historical_rows, diagnostic_names, 3, "diagnostic_final")
    seen_records = v3.old_forward_records(forward, cutoff_end, clean_start)
    selected_rules = [rule for rule in RULES if rule.name in diagnostic_names]
    seen_rows = observation_rows(bundles, seen_records, selected_rules)
    seen_horizons = v3.horizon_rows(seen_rows, diagnostic_names, None, "seen_forward")
    pairs = v3.pair_breakdown(historical_rows, selected_name, 3, 24)
    paired = [v3.paired_delta(historical_rows, selected_name, 3, horizon) for horizon in PRIMARY_HORIZONS]
    candidate = {
        "strategy": "sweep_improvement_v4",
        "status": "RESEARCH_ONLY_NOT_LIVE",
        "autotrade_enabled": False,
        "declared_utc": DECLARED_UTC,
        "created_utc": datetime.now(tz=timezone.utc).isoformat(),
        "clean_forward_start": args.clean_forward_start,
        "clean_forward_was_used": False,
        "variant_count": len(RULES),
        "selection_tier": selection_tier,
        "selected": selected_name,
        "selected_rule": asdict(next(rule for rule in RULES if rule.name == selected_name)),
        "development": {
            key: value for key, value in selected.items()
            if key.startswith("development_") or key.startswith("lopo_") or key in {"eligible", "robust_eligible"}
        },
        "decision": "Do not alter v3 shadows; only a separate future shadow is allowed after review",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(output_dir / "sweep_improvement_v4_variants.csv", table)
    base.write_csv(output_dir / "sweep_improvement_v4_observations.csv", historical_rows + seen_rows)
    base.write_csv(output_dir / "sweep_improvement_v4_horizons.csv", horizons + seen_horizons)
    base.write_csv(output_dir / "sweep_improvement_v4_pairs.csv", pairs)
    base.write_csv(output_dir / "sweep_improvement_v4_paired.csv", paired)
    base.write_csv(output_dir / "sweep_improvement_v4_lopo.csv", lopo)
    (output_dir / "sweep_improvement_v4_candidate.json").write_text(
        json.dumps(v3.json_safe(candidate), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(report_lines(table, selected, selection_tier, horizons, pairs, paired, lopo, seen_horizons)),
        encoding="utf-8",
    )
    print(
        f"SELECTED {selected_name} tier={selection_tier} "
        f"floor={selected['development_floor_net_atr']:+.5f} "
        f"double={selected['development_floor_double_cost_atr']:+.5f} "
        f"lopo_double={selected['lopo_floor_double_cost_atr']:+.5f}",
        flush=True,
    )
    print(f"REPORT {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Second frozen no-SL/TP improvement wave for D1 sweeps")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--costs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--cutoff", default="2026-07-14")
    parser.add_argument("--clean-forward-start", default=CLEAN_FORWARD_START)
    parser.add_argument("--as-of", default="2026-09-03")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
