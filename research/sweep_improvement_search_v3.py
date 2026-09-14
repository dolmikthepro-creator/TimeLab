from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import frozen_sweep_forward_monitor as monitor
from research import institutional_sweep_v2_test as study
from research import search_high_accuracy_patterns as search
from research import spike_retrace_strategy_test as base


PRIMARY_HORIZONS = (24, 48)
ALL_HORIZONS = (6, 12, 24, 48)
CLEAN_FORWARD_START = "2026-09-02"


@dataclass(frozen=True)
class EntryRule:
    name: str
    label: str
    family: str
    min_close_quality: float = 0.0
    min_body_d1_atr: float = 0.0
    min_depth_inside_atr: float = 0.0
    require_level_retest: bool = False
    min_h1_volume_ratio: float = 0.0
    max_chase_atr: float = math.inf
    max_delay_bars: int = 48
    confirm_hour_max: int = 15
    min_d1_volume_ratio: float = 0.0
    min_atr_ratio100: float = -math.inf
    max_atr_ratio100: float = math.inf
    max_d1_range_atr: float = math.inf
    min_d1_wick: float = 0.0
    min_d1_closeback_atr: float = 0.0
    trend_min: float = -math.inf
    trend_max: float = math.inf


RULES = [
    EntryRule("base_h1_reversal", "Базовая встречная H1-свеча", "baseline"),
    EntryRule("close_quality_60", "Close H1 в 60% направленного диапазона", "h1_close", min_close_quality=0.60),
    EntryRule("close_quality_70", "Close H1 в 70% направленного диапазона", "h1_close", min_close_quality=0.70),
    EntryRule("body_d1_005", "Тело H1 ≥0,05 D1 ATR", "h1_body", min_body_d1_atr=0.05),
    EntryRule("body_d1_010", "Тело H1 ≥0,10 D1 ATR", "h1_body", min_body_d1_atr=0.10),
    EntryRule("depth_inside_005", "Close H1 ≥0,05 ATR обратно за уровень", "h1_depth", min_depth_inside_atr=0.05),
    EntryRule("depth_inside_010", "Close H1 ≥0,10 ATR обратно за уровень", "h1_depth", min_depth_inside_atr=0.10),
    EntryRule("retest_level", "H1 касается уровня и закрывается обратно", "h1_retest", require_level_retest=True),
    EntryRule("h1_volume_100", "H1 volume ≥ медианы 20", "h1_volume", min_h1_volume_ratio=1.00),
    EntryRule("h1_volume_125", "H1 volume ≥1,25× медианы 20", "h1_volume", min_h1_volume_ratio=1.25),
    EntryRule("no_chase_025", "Вход не дальше 0,25 ATR от уровня", "execution", max_chase_atr=0.25),
    EntryRule("fast_confirmation_12", "Подтверждение в первые 12 H1-баров", "delay", max_delay_bars=12),
    EntryRule("london_confirmation", "Подтверждение только 07:00–11:00 UTC", "session", confirm_hour_max=11),
    EntryRule("close60_depth05", "Close quality 60% + глубина 0,05 ATR", "combined", min_close_quality=0.60, min_depth_inside_atr=0.05),
    EntryRule("close60_nochase025", "Close quality 60% + без погони 0,25 ATR", "combined", min_close_quality=0.60, max_chase_atr=0.25),
    EntryRule("retest_close60", "Ретест уровня + close quality 60%", "combined", min_close_quality=0.60, require_level_retest=True),
    EntryRule("d1_volume_100", "D1 volume ≥ медианы 20", "d1_volume", min_d1_volume_ratio=1.00),
    EntryRule("d1_volume_150", "D1 volume ≥1,5× медианы 20", "d1_volume", min_d1_volume_ratio=1.50),
    EntryRule("atr_normal_le120", "D1 ATR20 ≤1,2× ATR100", "volatility", max_atr_ratio100=1.20),
    EntryRule("atr_high_gt120", "D1 ATR20 >1,2× ATR100", "volatility", min_atr_ratio100=math.nextafter(1.20, math.inf)),
    EntryRule("d1_range_le200", "D1 range ≤2 ATR", "d1_shape", max_d1_range_atr=2.00),
    EntryRule("d1_wick_ge040", "D1 хвост ≥40%", "d1_shape", min_d1_wick=0.40),
    EntryRule("d1_closeback_ge025", "D1 возврат за уровень ≥0,25 ATR", "d1_shape", min_d1_closeback_atr=0.25),
    EntryRule("trend_extension_0_2", "Предшествующее расширение 0–2 ATR", "trend", trend_min=0.0, trend_max=2.0),
]

SENSITIVITY_RULES = [
    EntryRule(f"atr_sensitivity_le{int(threshold * 100):03d}", f"D1 ATR20 ≤{threshold:.1f}× ATR100", "atr_sensitivity", max_atr_ratio100=threshold)
    for threshold in (1.0, 1.1, 1.2, 1.3, 1.4)
]


def d1_rule_passes(rule: EntryRule, bundle: study.PairBundle, record: study.SweepRecord) -> bool:
    arrays = bundle.full_arrays
    spike = record.spike_index
    d1_volume = math.exp(record.log_volume_ratio)
    atr_ratio = float(arrays["atr_ratio100"][spike])
    if d1_volume < rule.min_d1_volume_ratio:
        return False
    if math.isfinite(rule.min_atr_ratio100) or math.isfinite(rule.max_atr_ratio100):
        if not math.isfinite(atr_ratio):
            return False
        if not (rule.min_atr_ratio100 <= atr_ratio <= rule.max_atr_ratio100):
            return False
    if record.range_atr > rule.max_d1_range_atr:
        return False
    if record.wick_fraction < rule.min_d1_wick:
        return False
    if record.close_back_atr < rule.min_d1_closeback_atr:
        return False
    if not (rule.trend_min <= record.trend_extension <= rule.trend_max):
        return False
    return True


def confirmation_features(
    bundle: study.PairBundle,
    record: study.SweepRecord,
    start: int,
    confirm: int,
    entry: int,
) -> dict[str, float | int]:
    h1 = bundle.h1
    bar_open = float(h1["open"][confirm])
    bar_close = float(h1["close"][confirm])
    high = float(h1["high"][confirm])
    low = float(h1["low"][confirm])
    bar_range = max(1e-12, high - low)
    direction = record.reversal_direction
    close_quality = (bar_close - low) / bar_range if direction > 0 else (high - bar_close) / bar_range
    depth = (
        (record.prior_level - bar_close) / record.atr
        if record.sweep_side > 0 else
        (bar_close - record.prior_level) / record.atr
    )
    retest = high >= record.prior_level if record.sweep_side > 0 else low <= record.prior_level
    entry_open = float(h1["open"][entry])
    chase = direction * (entry_open - record.prior_level) / record.atr
    volume_ratio = float(h1["volume_median_ratio"][confirm])
    return {
        "close_quality": close_quality,
        "body_d1_atr": abs(bar_close - bar_open) / record.atr,
        "body_fraction": abs(bar_close - bar_open) / bar_range,
        "depth_inside_atr": max(0.0, depth),
        "level_retest": int(retest),
        "h1_volume_ratio": volume_ratio if math.isfinite(volume_ratio) else 0.0,
        "chase_atr": chase,
        "delay_bars": confirm - start + 1,
        "confirm_hour": int((int(h1["time"][confirm]) // study.HOUR_MS) % 24),
    }


def entry_for_rule(
    bundle: study.PairBundle,
    record: study.SweepRecord,
    rule: EntryRule,
) -> tuple[int, int, dict[str, float | int]] | None:
    if not d1_rule_passes(rule, bundle, record):
        return None
    h1 = bundle.h1
    available = record.spike_time + study.DAY_MS
    start = int(np.searchsorted(h1["time"], available, side="left"))
    end = int(np.searchsorted(h1["time"], record.planned_exit_time, side="left"))
    for confirm in range(start, min(end, len(h1["time"]) - 1)):
        entry = confirm + 1
        timestamp = int(h1["time"][confirm])
        if int(h1["time"][entry]) - timestamp != study.HOUR_MS:
            continue
        hour = int((timestamp // study.HOUR_MS) % 24)
        entry_hour = int((int(h1["time"][entry]) // study.HOUR_MS) % 24)
        if hour < 7 or hour > rule.confirm_hour_max or not (8 <= entry_hour <= 16):
            continue
        close = float(h1["close"][confirm])
        bar_direction = int(np.sign(float(h1["close"][confirm]) - float(h1["open"][confirm])))
        inside = close < record.prior_level if record.sweep_side > 0 else close > record.prior_level
        if not inside or bar_direction != record.reversal_direction:
            continue
        features = confirmation_features(bundle, record, start, confirm, entry)
        if float(features["close_quality"]) < rule.min_close_quality:
            continue
        if float(features["body_d1_atr"]) < rule.min_body_d1_atr:
            continue
        if float(features["depth_inside_atr"]) < rule.min_depth_inside_atr:
            continue
        if rule.require_level_retest and not int(features["level_retest"]):
            continue
        if float(features["h1_volume_ratio"]) < rule.min_h1_volume_ratio:
            continue
        if float(features["chase_atr"]) > rule.max_chase_atr:
            continue
        if int(features["delay_bars"]) > rule.max_delay_bars:
            continue
        if int(h1["time"][entry]) >= record.planned_exit_time:
            continue
        return confirm, entry, features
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
    rules: list[EntryRule],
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
                if record.split in boundaries[record.pair_id] and exit_time > boundaries[record.pair_id][record.split]:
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


def metrics(rows: list[dict]) -> dict:
    if not rows:
        return {
            "events": 0, "hit_pct": 0.0, "mean_net_atr": 0.0,
            "median_net_atr": 0.0, "mean_double_cost_atr": 0.0,
            "mean_mfe_atr": 0.0, "mean_mae_atr": 0.0,
        }
    raw = np.asarray([float(row["close_atr"]) for row in rows], dtype=np.float64)
    net = np.asarray([float(row["net_atr"]) for row in rows], dtype=np.float64)
    double = np.asarray([float(row["double_cost_atr"]) for row in rows], dtype=np.float64)
    mfe = np.asarray([float(row["mfe_atr"]) for row in rows], dtype=np.float64)
    mae = np.asarray([float(row["mae_atr"]) for row in rows], dtype=np.float64)
    return {
        "events": len(rows),
        "hit_pct": 100.0 * float(np.count_nonzero(raw > 0.0)) / len(raw),
        "mean_net_atr": float(np.mean(net)),
        "median_net_atr": float(np.median(net)),
        "mean_double_cost_atr": float(np.mean(double)),
        "mean_mfe_atr": float(np.mean(mfe)),
        "mean_mae_atr": float(np.mean(mae)),
    }


def development_table(rows: list[dict], rules: list[EntryRule]) -> list[dict]:
    result: list[dict] = []
    split_names = ("train", "validation", "calibration", "diagnostic_final")
    for rule in rules:
        row: dict = {"variant": rule.name, "family": rule.family, "label": rule.label}
        dev_means: list[float] = []
        dev_double: list[float] = []
        dev_hits: list[float] = []
        dev_counts: dict[int, int] = {}
        for split, split_name in enumerate(split_names):
            for horizon in PRIMARY_HORIZONS:
                selected = [
                    item for item in rows
                    if item["variant"] == rule.name
                    and int(item["split"]) == split
                    and int(item["horizon"]) == horizon
                ]
                values = metrics(selected)
                for key, value in values.items():
                    row[f"{split_name}_{horizon}h_{key}"] = value
                if split < 3:
                    dev_means.append(float(values["mean_net_atr"]))
                    dev_double.append(float(values["mean_double_cost_atr"]))
                    dev_hits.append(float(values["hit_pct"]))
                    if horizon == 24:
                        dev_counts[split] = int(values["events"])
        row["development_floor_net_atr"] = min(dev_means) if dev_means else -math.inf
        row["development_floor_double_cost_atr"] = min(dev_double) if dev_double else -math.inf
        row["development_floor_hit_pct"] = min(dev_hits) if dev_hits else 0.0
        row["development_median_net_atr"] = float(np.median(dev_means)) if dev_means else -math.inf
        row["development_score"] = row["development_floor_double_cost_atr"] + 0.25 * row["development_median_net_atr"]
        row["eligible"] = int(
            dev_counts.get(0, 0) >= 100
            and dev_counts.get(1, 0) >= 35
            and dev_counts.get(2, 0) >= 25
            and row["development_floor_net_atr"] > 0.0
            and row["development_floor_double_cost_atr"] > 0.0
            and row["development_floor_hit_pct"] >= 50.0
        )
        result.append(row)
    return result


def select_without_final(table: list[dict]) -> dict:
    eligible = [row for row in table if int(row["eligible"]) == 1]
    pool = eligible or table
    return max(pool, key=lambda row: float(row["development_score"]))


def bootstrap_mean_ci(rows: list[dict], seed: int, iterations: int = 5000) -> tuple[float, float]:
    if not rows:
        return 0.0, 0.0
    blocks: dict[str, list[float]] = {}
    for row in rows:
        month = str(row["signal_date"])[:7]
        blocks.setdefault(month, []).append(float(row["net_atr"]))
    keys = sorted(blocks)
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        values = [value for key in sampled for value in blocks[str(key)]]
        means[index] = float(np.mean(values))
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def horizon_rows(rows: list[dict], variants: list[str], scope_split: int | None, scope_name: str) -> list[dict]:
    result: list[dict] = []
    for variant in variants:
        for horizon in ALL_HORIZONS:
            selected = [
                row for row in rows
                if row["variant"] == variant
                and int(row["horizon"]) == horizon
                and (scope_split is None or int(row["split"]) == scope_split)
            ]
            value = metrics(selected)
            ci_low, ci_high = bootstrap_mean_ci(selected, seed=20_260_903 + horizon + len(result))
            hit_low, hit_high = monitor.wilson_interval(
                sum(float(row["close_atr"]) > 0.0 for row in selected), len(selected)
            )
            result.append({
                "scope": scope_name,
                "variant": variant,
                "horizon": horizon,
                **value,
                "mean_ci_low": ci_low,
                "mean_ci_high": ci_high,
                "hit_ci_low": hit_low,
                "hit_ci_high": hit_high,
            })
    return result


def pair_breakdown(rows: list[dict], variant: str, split: int, horizon: int = 24) -> list[dict]:
    result: list[dict] = []
    for symbol in search.CORE_MAJORS:
        selected = [
            row for row in rows
            if row["variant"] == variant
            and int(row["split"]) == split
            and int(row["horizon"]) == horizon
            and row["symbol"] == symbol
        ]
        result.append({"variant": variant, "scope": "diagnostic_final", "symbol": symbol, **metrics(selected)})
    return result


def paired_delta(rows: list[dict], candidate: str, split: int, horizon: int) -> dict:
    base_values = {
        row["signal_id"]: float(row["net_atr"])
        for row in rows
        if row["variant"] == "base_h1_reversal"
        and int(row["split"]) == split
        and int(row["horizon"]) == horizon
    }
    deltas = [
        float(row["net_atr"]) - base_values[row["signal_id"]]
        for row in rows
        if row["variant"] == candidate
        and int(row["split"]) == split
        and int(row["horizon"]) == horizon
        and row["signal_id"] in base_values
    ]
    return {
        "scope": "diagnostic_final",
        "variant": candidate,
        "horizon": horizon,
        "matched_events": len(deltas),
        "mean_candidate_minus_base_atr": float(np.mean(deltas)) if deltas else 0.0,
        "positive_delta_pct": 100.0 * sum(value > 0.0 for value in deltas) / len(deltas) if deltas else 0.0,
    }


def leave_one_pair_out(rows: list[dict], variants: list[str]) -> list[dict]:
    result: list[dict] = []
    for variant in variants:
        for omitted_id, omitted_symbol in enumerate(search.CORE_MAJORS):
            means: list[float] = []
            doubles: list[float] = []
            hits: list[float] = []
            minimum_n = math.inf
            for split in range(3):
                for horizon in PRIMARY_HORIZONS:
                    selected = [
                        row for row in rows
                        if row["variant"] == variant
                        and int(row["split"]) == split
                        and int(row["horizon"]) == horizon
                        and int(row["pair_id"]) != omitted_id
                    ]
                    value = metrics(selected)
                    means.append(float(value["mean_net_atr"]))
                    doubles.append(float(value["mean_double_cost_atr"]))
                    hits.append(float(value["hit_pct"]))
                    minimum_n = min(minimum_n, int(value["events"]))
            result.append({
                "test": "leave_one_pair_out",
                "variant": variant,
                "group": f"without_{omitted_symbol}",
                "minimum_split_horizon_n": int(minimum_n if math.isfinite(minimum_n) else 0),
                "floor_net_atr": min(means) if means else 0.0,
                "floor_double_cost_atr": min(doubles) if doubles else 0.0,
                "floor_hit_pct": min(hits) if hits else 0.0,
            })
    return result


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def old_forward_records(
    records: list[study.SweepRecord], cutoff_end_ms: int, clean_start_ms: int
) -> list[study.SweepRecord]:
    return [
        record for record in records
        if cutoff_end_ms <= record.spike_time < clean_start_ms
    ]


def render_svg(path: Path, base_final: dict, selected_final: dict, selected: dict, old_forward: dict) -> None:
    base_color = "#34d399" if float(base_final["mean_net_atr"]) > 0 else "#fb7185"
    selected_positive = float(selected_final["mean_net_atr"]) > 0
    selected_confirmed = selected_positive and float(selected_final["mean_ci_low"]) > 0
    status_color = "#34d399" if selected_confirmed else ("#fbbf24" if selected_positive else "#fb7185")
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="780" viewBox="0 0 1400 780">
<rect width="1400" height="780" fill="#081321"/>
<style>.t{{font-family:Segoe UI,Arial;fill:#f8fafc}}.m{{font-family:Segoe UI,Arial;fill:#9fb0c7}}.card{{fill:#132238;stroke:#324967;stroke-width:1.5}}</style>
<text x="60" y="82" class="t" font-size="44" font-weight="700">Sweep Improvement Search v3</text>
<text x="60" y="120" class="m" font-size="20">No SL/TP · H1 quality · D1 regimes · clean forward protected</text>
<text x="60" y="151" fill="#fb7185" font-family="Segoe UI,Arial" font-size="20" font-weight="600">VERDICT: no confirmed edge on the old Final sample</text>
<rect x="60" y="170" width="400" height="260" rx="24" class="card"/>
<text x="90" y="220" class="t" font-size="24" font-weight="600">Base · old Final · 24h</text>
<text x="90" y="290" class="t" font-size="38">N {int(base_final['events'])}</text>
<text x="90" y="345" class="t" font-size="30">Hit {float(base_final['hit_pct']):.1f}%</text>
<text x="90" y="400" fill="{base_color}" font-family="Segoe UI,Arial" font-size="30">Mean {float(base_final['mean_net_atr']):+.3f} ATR</text>
<rect x="500" y="170" width="400" height="260" rx="24" class="card"/>
<text x="530" y="220" class="t" font-size="24" font-weight="600">{escape(str(selected['variant']))}</text>
<text x="530" y="290" class="t" font-size="38">N {int(selected_final['events'])}</text>
<text x="530" y="345" class="t" font-size="30">Hit {float(selected_final['hit_pct']):.1f}%</text>
<text x="530" y="400" fill="{status_color}" font-family="Segoe UI,Arial" font-size="30">Mean {float(selected_final['mean_net_atr']):+.3f} ATR</text>
<rect x="940" y="170" width="400" height="260" rx="24" class="card"/>
<text x="970" y="220" class="t" font-size="24" font-weight="600">Seen forward · 24h</text>
<text x="970" y="290" class="t" font-size="38">N {int(old_forward['events'])}</text>
<text x="970" y="345" class="t" font-size="30">Hit {float(old_forward['hit_pct']):.1f}%</text>
<text x="970" y="400" fill="#60a5fa" font-family="Segoe UI,Arial" font-size="30">Mean {float(old_forward['mean_net_atr']):+.3f} ATR</text>
<rect x="60" y="485" width="1280" height="205" rx="24" class="card"/>
<text x="90" y="540" class="t" font-size="25" font-weight="600">Strict control</text>
<text x="90" y="590" class="m" font-size="21">Variant selection used Train / Validation / Calibration only. Old Final is diagnostic.</text>
<text x="90" y="630" fill="#34d399" font-family="Segoe UI,Arial" font-size="21">Clean forward from 2026-09-02 was not evaluated, ranked, or filtered.</text>
<text x="90" y="670" class="m" font-size="18">24 predeclared variants; 24h and 48h must both survive normal and double costs.</text>
</svg>'''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")


def render_png(path: Path, base_final: dict, selected_final: dict, selected: dict, old_forward: dict) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return
    image = Image.new("RGB", (1400, 780), "#081321")
    draw = ImageDraw.Draw(image)
    font_path = "C:/Windows/Fonts/segoeui.ttf"
    bold_path = "C:/Windows/Fonts/seguisb.ttf"
    def font(size: int, bold: bool = False):
        return ImageFont.truetype(bold_path if bold else font_path, size)
    draw.text((60, 45), "Sweep Improvement Search v3", fill="#f8fafc", font=font(44, True))
    draw.text((60, 105), "No SL/TP · H1 quality · D1 regimes · clean forward protected", fill="#9fb0c7", font=font(20))
    draw.text((60, 136), "VERDICT: no confirmed edge on the old Final sample", fill="#fb7185", font=font(19, True))
    base_color = "#34d399" if float(base_final["mean_net_atr"]) > 0 else "#fb7185"
    selected_positive = float(selected_final["mean_net_atr"]) > 0
    selected_confirmed = selected_positive and float(selected_final["mean_ci_low"]) > 0
    selected_color = "#34d399" if selected_confirmed else ("#fbbf24" if selected_positive else "#fb7185")
    cards = [
        (60, "Base · old Final · 24h", base_final, base_color),
        (500, str(selected["variant"]), selected_final, selected_color),
        (940, "Seen forward · 24h", old_forward, "#60a5fa"),
    ]
    for x, title, values, color in cards:
        draw.rounded_rectangle((x, 170, x + 400, 430), radius=24, fill="#132238", outline="#324967", width=2)
        draw.text((x + 30, 205), title, fill="#f8fafc", font=font(23, True))
        draw.text((x + 30, 270), f"N {int(values['events'])}", fill="#f8fafc", font=font(38))
        draw.text((x + 30, 330), f"Hit {float(values['hit_pct']):.1f}%", fill="#f8fafc", font=font(30))
        draw.text((x + 30, 382), f"Mean {float(values['mean_net_atr']):+.3f} ATR", fill=color, font=font(28, True))
    draw.rounded_rectangle((60, 485, 1340, 690), radius=24, fill="#132238", outline="#324967", width=2)
    draw.text((90, 525), "Strict control", fill="#f8fafc", font=font(25, True))
    draw.text((90, 575), "Selection: Train / Validation / Calibration only. Old Final is diagnostic.", fill="#9fb0c7", font=font(21))
    draw.text((90, 615), "Clean forward from 2026-09-02 was not used.", fill="#34d399", font=font(21))
    draw.text((90, 655), "24 predeclared variants; both 24h and 48h must survive double costs.", fill="#9fb0c7", font=font(18))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def report_lines(
    table: list[dict],
    selected: dict,
    runner_up: dict,
    sensitivity: list[dict],
    robustness: list[dict],
    horizons: list[dict],
    pairs: list[dict],
    paired: list[dict],
    old_forward_metrics: dict,
    runner_forward_metrics: dict,
    clean_state: dict,
    svg_name: str,
) -> list[str]:
    base_row = next(row for row in table if row["variant"] == "base_h1_reversal")
    selected_name = str(selected["variant"])
    selected_final_24 = next(row for row in horizons if row["scope"] == "diagnostic_final" and row["variant"] == selected_name and row["horizon"] == 24)
    base_final_24 = next(row for row in horizons if row["scope"] == "diagnostic_final" and row["variant"] == "base_h1_reversal" and row["horizon"] == 24)
    development_improvement = (
        selected_name != "base_h1_reversal"
        and int(selected["eligible"]) == 1
        and float(selected["development_score"]) > float(base_row["development_score"])
    )
    final_confirmed = (
        float(selected_final_24["mean_net_atr"]) > 0.0
        and float(selected_final_24["mean_ci_low"]) > 0.0
    )
    if development_improvement and not final_confirmed:
        verdict = "Найден development-кандидат, но подтверждённого улучшения нет: старый Final остаётся отрицательным."
    elif development_improvement and final_confirmed:
        verdict = "Найден сильный исследовательский кандидат, но old Final уже известен и не является новым подтверждением."
    else:
        verdict = "Ни одно изменение не прошло строгий порог как подтверждённое улучшение базового режима."
    lines = [
        "# Sweep Improvement Search v3 — детальный отчёт",
        "",
        "## Итог",
        "",
        f"**{verdict}**",
        "",
        f"![Наглядная сводка]({svg_name})",
        "",
        "## Защита от подглядывания",
        "",
        "- Выбор делался только по Train, Validation и Calibration старой истории.",
        "- Старый Final уже просматривался и используется только диагностически.",
        "- Участок 2026-07-15…2026-09-02 также уже просматривался и показан отдельно.",
        f"- Чистый forward с 2026-09-02 не участвовал. В нём сейчас raw={clean_state.get('raw_sweep_signals', 0)}, confirmed={clean_state.get('confirmed_signals', 0)}.",
        f"- Проверено {len(RULES)} заранее объявленных вариантов; это учитывается как риск множественного перебора.",
        "- Основной критерий одновременно охватывает 24h и 48h, обычные и двойные расходы.",
        "",
        "## Все проверенные улучшения",
        "",
        "| Вариант | Семья | Train N/R24 | Val N/R24 | Cal N/R24 | Floor net | Floor 2×cost | Floor hit | Допуск |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(table, key=lambda item: float(item["development_score"]), reverse=True):
        lines.append(
            f"| `{row['variant']}` | {row['family']} | "
            f"{row['train_24h_events']}/{float(row['train_24h_mean_net_atr']):+.3f} | "
            f"{row['validation_24h_events']}/{float(row['validation_24h_mean_net_atr']):+.3f} | "
            f"{row['calibration_24h_events']}/{float(row['calibration_24h_mean_net_atr']):+.3f} | "
            f"{float(row['development_floor_net_atr']):+.3f} | "
            f"{float(row['development_floor_double_cost_atr']):+.3f} | "
            f"{float(row['development_floor_hit_pct']):.1f}% | "
            f"{'да' if int(row['eligible']) else 'нет'} |"
        )
    lines.extend([
        "",
        "## Выбранный до Final вариант",
        "",
        f"- Вариант: **`{selected_name}`** — {selected['label']}.",
        f"- Development floor net: **{float(selected['development_floor_net_atr']):+.4f} ATR**.",
        f"- Development floor при 2× costs: **{float(selected['development_floor_double_cost_atr']):+.4f} ATR**.",
        f"- Минимальный directional hit: **{float(selected['development_floor_hit_pct']):.2f}%**.",
        f"- Сильнейший по среднему, но не допущенный вариант: **`{runner_up['variant']}`**, floor={float(runner_up['development_floor_net_atr']):+.4f} ATR, hit floor={float(runner_up['development_floor_hit_pct']):.2f}%.",
        "",
        "## Чувствительность порога ATR — диагностика после выбора",
        "",
        "Соседние значения не участвовали в выборе кандидата и не меняют `atr_normal_le120` задним числом.",
        "",
        "| Порог | Train N/R24 | Val N/R24 | Cal N/R24 | Floor net | Floor 2×cost | Floor hit |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in sensitivity:
        lines.append(
            f"| `{row['variant']}` | {row['train_24h_events']}/{float(row['train_24h_mean_net_atr']):+.3f} | "
            f"{row['validation_24h_events']}/{float(row['validation_24h_mean_net_atr']):+.3f} | "
            f"{row['calibration_24h_events']}/{float(row['calibration_24h_mean_net_atr']):+.3f} | "
            f"{float(row['development_floor_net_atr']):+.3f} | "
            f"{float(row['development_floor_double_cost_atr']):+.3f} | "
            f"{float(row['development_floor_hit_pct']):.1f}% |"
        )
    lines.extend([
        "",
        "## Горизонты без SL/TP",
        "",
        "| Scope | Вариант | H | N | Hit | Mean net ATR | 95% mean CI | MFE | MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in horizons:
        lines.append(
            f"| {row['scope']} | `{row['variant']}` | {row['horizon']}h | {row['events']} | "
            f"{float(row['hit_pct']):.1f}% | {float(row['mean_net_atr']):+.3f} | "
            f"{float(row['mean_ci_low']):+.3f}…{float(row['mean_ci_high']):+.3f} | "
            f"{float(row['mean_mfe_atr']):.3f} | {float(row['mean_mae_atr']):.3f} |"
        )
    lines.extend([
        "",
        "## Старый диагностический Final: прямое сравнение 24h",
        "",
        f"- Base: N={base_final_24['events']}, hit={float(base_final_24['hit_pct']):.1f}%, mean={float(base_final_24['mean_net_atr']):+.4f} ATR.",
        f"- `{selected_name}`: N={selected_final_24['events']}, hit={float(selected_final_24['hit_pct']):.1f}%, mean={float(selected_final_24['mean_net_atr']):+.4f} ATR.",
        f"- Уже просмотренный forward выбранного варианта: N={old_forward_metrics['events']}, hit={float(old_forward_metrics['hit_pct']):.1f}%, mean={float(old_forward_metrics['mean_net_atr']):+.4f} ATR.",
        f"- Уже просмотренный forward `{runner_up['variant']}`: N={runner_forward_metrics['events']}, hit={float(runner_forward_metrics['hit_pct']):.1f}%, mean={float(runner_forward_metrics['mean_net_atr']):+.4f} ATR.",
        "",
        "### По парам выбранного варианта, old Final, 24h",
        "",
        "| Пара | N | Hit | Mean net ATR | MFE | MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in pairs:
        lines.append(
            f"| {row['symbol']} | {row['events']} | {float(row['hit_pct']):.1f}% | "
            f"{float(row['mean_net_atr']):+.3f} | {float(row['mean_mfe_atr']):.3f} | {float(row['mean_mae_atr']):.3f} |"
        )
    lines.extend([
        "",
        "### Цена изменения входа на совпавших сигналах",
        "",
        "| H | Совпало | Средняя разница кандидат − base | Доля улучшений |",
        "|---:|---:|---:|---:|",
    ])
    for row in paired:
        lines.append(
            f"| {row['horizon']}h | {row['matched_events']} | "
            f"{float(row['mean_candidate_minus_base_atr']):+.4f} ATR | {float(row['positive_delta_pct']):.1f}% |"
        )
    lines.extend([
        "",
        "## Leave-one-pair-out на development",
        "",
        "| Вариант | Исключена | Min N | Floor net | Floor 2×cost | Floor hit |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in robustness:
        lines.append(
            f"| `{row['variant']}` | {str(row['group']).replace('without_', '')} | "
            f"{row['minimum_split_horizon_n']} | {float(row['floor_net_atr']):+.3f} | "
            f"{float(row['floor_double_cost_atr']):+.3f} | {float(row['floor_hit_pct']):.1f}% |"
        )
    lines.extend([
        "",
        "## Практическое решение",
        "",
        "- Текущий `h1_reversal` live-monitor не изменяется: первый чистый NZDUSD-сигнал должен остаться независимым.",
        "- Даже лучший вариант этого поиска не получает автоторговлю: old Final и seen-forward уже известны.",
        "- `atr_normal_le120` можно сохранить только как второй параллельный shadow-кандидат; старый Final не подтвердил положительное ожидание.",
        f"- `{runner_up['variant']}` полезен как гипотеза среднего движения, но не прошёл заранее заданный hit-floor и не получает исключение из правил.",
        "- MFE/MAE не определяют порядок high/low внутри H1-бара и не являются SL/TP-бэктестом.",
        "",
        "## Ключевые файлы",
        "",
        "- CSV всех вариантов: `sweep_improvement_v3_variants.csv`.",
        "- Наблюдения без SL/TP: `sweep_improvement_v3_observations.csv`.",
        "- Горизонты и CI: `sweep_improvement_v3_horizons.csv`.",
        "- Пары: `sweep_improvement_v3_pairs.csv`.",
        "- Плато ATR и leave-one-pair-out: `sweep_improvement_v3_robustness.csv`.",
        "- Замороженный исследовательский кандидат: `sweep_improvement_v3_candidate.json`.",
    ])
    return lines


def run(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root).resolve()
    costs = base.load_costs(Path(args.costs).resolve())
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report).resolve()
    svg_path = Path(args.svg).resolve()
    png_path = Path(args.png).resolve()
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
    table = development_table(historical_rows, RULES)
    selected = select_without_final(table)
    selected_name = str(selected["variant"])
    runner_up = max(
        (row for row in table if row["variant"] not in {selected_name, "base_h1_reversal"}),
        key=lambda row: float(row["development_score"]),
    )
    runner_name = str(runner_up["variant"])
    for row in table:
        row["selected_pre_final"] = int(row["variant"] == selected_name)

    sensitivity_observations = observation_rows(bundles, historical, SENSITIVITY_RULES)
    sensitivity = development_table(sensitivity_observations, SENSITIVITY_RULES)
    robustness = leave_one_pair_out(
        historical_rows, [selected_name, runner_name]
    )
    horizons = horizon_rows(
        historical_rows,
        list(dict.fromkeys(["base_h1_reversal", selected_name, runner_name])),
        3,
        "diagnostic_final",
    )
    seen_records = old_forward_records(forward, cutoff_end, clean_start)
    seen_rule_names = list(dict.fromkeys([selected_name, runner_name]))
    seen_rules = [rule for rule in RULES if rule.name in seen_rule_names]
    seen_rows = observation_rows(bundles, seen_records, seen_rules)
    seen_horizons = horizon_rows(seen_rows, seen_rule_names, None, "seen_forward")
    horizons.extend(seen_horizons)
    old_forward_24 = next(row for row in seen_horizons if row["variant"] == selected_name and row["horizon"] == 24)
    runner_forward_24 = next(row for row in seen_horizons if row["variant"] == runner_name and row["horizon"] == 24)
    pairs = pair_breakdown(historical_rows, selected_name, 3, 24)
    paired = [paired_delta(historical_rows, selected_name, 3, horizon) for horizon in PRIMARY_HORIZONS]

    clean_state_path = Path(args.clean_state).resolve()
    clean_state = json.loads(clean_state_path.read_text(encoding="utf-8-sig")) if clean_state_path.is_file() else {}
    candidate = {
        "strategy": "sweep_improvement_v3",
        "status": "RESEARCH_ONLY_NOT_LIVE",
        "autotrade_enabled": False,
        "created_utc": datetime.now(tz=timezone.utc).isoformat(),
        "selection_data": "Train/Validation/Calibration before 2026-07-15 only",
        "clean_forward_start": args.clean_forward_start,
        "clean_forward_was_used": False,
        "variant_count": len(RULES),
        "selected": selected_name,
        "selected_rule": asdict(next(rule for rule in RULES if rule.name == selected_name)),
        "runner_up": runner_name,
        "development": {
            key: value for key, value in selected.items()
            if key.startswith("development_") or key == "eligible"
        },
        "decision": "Do not replace the existing live monitor; start a separate future shadow only after review",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(output_dir / "sweep_improvement_v3_variants.csv", table)
    base.write_csv(output_dir / "sweep_improvement_v3_observations.csv", historical_rows + seen_rows)
    base.write_csv(output_dir / "sweep_improvement_v3_horizons.csv", horizons)
    base.write_csv(output_dir / "sweep_improvement_v3_pairs.csv", pairs)
    base.write_csv(output_dir / "sweep_improvement_v3_paired.csv", paired)
    base.write_csv(
        output_dir / "sweep_improvement_v3_robustness.csv",
        [
            {"test": "atr_threshold_sensitivity", **row}
            for row in sensitivity
        ] + robustness,
    )
    (output_dir / "sweep_improvement_v3_candidate.json").write_text(
        json.dumps(json_safe(candidate), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )

    base_final_24 = next(row for row in horizons if row["scope"] == "diagnostic_final" and row["variant"] == "base_h1_reversal" and row["horizon"] == 24)
    selected_final_24 = next(row for row in horizons if row["scope"] == "diagnostic_final" and row["variant"] == selected_name and row["horizon"] == 24)
    render_svg(svg_path, base_final_24, selected_final_24, selected, old_forward_24)
    render_png(png_path, base_final_24, selected_final_24, selected, old_forward_24)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(report_lines(
            table, selected, runner_up, sensitivity, robustness,
            horizons, pairs, paired, old_forward_24, runner_forward_24,
            clean_state, svg_path.name,
        )),
        encoding="utf-8",
    )
    print(
        f"SELECTED {selected_name} eligible={selected['eligible']} "
        f"floor={selected['development_floor_net_atr']:+.5f} "
        f"double={selected['development_floor_double_cost_atr']:+.5f}",
        flush=True,
    )
    print(f"REPORT {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict no-SL/TP improvement search for the frozen D1 sweep pattern")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--costs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--svg", required=True)
    parser.add_argument("--png", required=True)
    parser.add_argument("--clean-state", required=True)
    parser.add_argument("--cutoff", default="2026-07-14")
    parser.add_argument("--clean-forward-start", default=CLEAN_FORWARD_START)
    parser.add_argument("--as-of", default=datetime.now(tz=timezone.utc).date().isoformat())
    run(parser.parse_args())


if __name__ == "__main__":
    main()
