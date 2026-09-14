"""Causal level-sweep classifier: rejection versus acceptance and retest."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import numpy as np

if __package__:
    from . import flag_patterns as common
    from . import market_context
else:
    import flag_patterns as common
    import market_context

VERSION = "level_acceptance_v2"
SPEC = {
    "atr_period": 20, "rolling_lookback": 20, "origin_range_atr": 1.25,
    "penetration_atr": .10, "inside_buffer_atr": .05,
    "same_bar_wick_fraction": .35, "return_deadline": 3,
    "structure_buffer_atr": .05, "structure_deadline": 3,
    "acceptance_buffer_atr": .05, "acceptance_closes": 2,
    "retest_touch_atr": .15, "retest_deadline": 3,
    "volume_vs_previous": 2., "volume_vs_mean20": 1.5,
    "round_pips": 50,
}
SOURCE_LABELS = {
    "rolling20": "экстремум предыдущих 20 свечей",
    "previous_day": "экстремум предыдущего UTC-дня",
    "previous_week": "экстремум предыдущей UTC-недели",
    "asia": "экстремум азиатской сессии 00:00–07:00 UTC",
    "round50": "круглый уровень 00/50",
}


def pattern_catalog() -> dict[str, dict]:
    patterns = {}
    for source, source_label in SOURCE_LABELS.items():
        for side, side_name in ((1, "upper"), (-1, "lower")):
            for branch, branch_label in (("rejection", "возврат + слом микроструктуры"),
                                         ("acceptance", "принятие + успешный ретест")):
                prediction = -side if branch == "rejection" else side
                for volume in ("base", "volume"):
                    key = f"level_{source}_{side_name}_{branch}_{volume}"
                    patterns[key] = {
                        "label": f"{source_label}: {'верхний' if side > 0 else 'нижний'} вынос, {branch_label}, "
                                 + ("высокий объём" if volume == "volume" else "без фильтра объёма"),
                        "source": source, "sweep_side": side, "branch": branch, "volume_filter": volume,
                        "trade_direction": "LONG" if prediction > 0 else "SHORT",
                        "fixed_relation": "CONTINUATION", "detector_version": VERSION,
                        "candle_shape": "Вынос → возврат" if branch == "rejection" else "Пробой → принятие → ретест",
                        "wick_profile": "Направление подтверждено закрытиями",
                    }
    return patterns


def _level_candidates(a: dict, symbol: str, tf_minutes: int) -> list[dict[str, tuple[float, float]]]:
    n, lookback = len(a["time"]), SPEC["rolling_lookback"]
    rolling_high, rolling_low = np.full(n, np.nan), np.full(n, np.nan)
    if n > lookback:
        rolling_high[lookback:] = np.max(np.lib.stride_tricks.sliding_window_view(a["high"], lookback)[:-1], axis=1)
        rolling_low[lookback:] = np.min(np.lib.stride_tricks.sliding_window_view(a["low"], lookback)[:-1], axis=1)
    ranges = market_context.closed_ranges(a, tf_minutes)
    pip = .01 if symbol.upper()[:6].endswith("JPY") else .0001
    grid = SPEC["round_pips"] * pip
    result = []
    for i in range(n):
        timestamp, open_price = int(a["time"][i]), float(a["open"][i])
        day, hour = timestamp // 86_400_000, int((timestamp // 3_600_000) % 24)
        week = (day + 3) // 7
        levels = {"rolling20": (float(rolling_high[i]), float(rolling_low[i]))}
        levels["previous_day"] = tuple(ranges["previous_day"][i])
        levels["previous_week"] = tuple(ranges["previous_week"][i])
        levels["asia"] = tuple(ranges["asia"][i])
        upper_round = (math.floor(open_price / grid + 1e-10) + 1) * grid
        lower_round = (math.ceil(open_price / grid - 1e-10) - 1) * grid
        levels["round50"] = (upper_round, lower_round)
        result.append(levels)
    return result


def detect(bars: list[dict], tf_minutes: int, symbol: str) -> tuple[list[dict], list[dict]]:
    """First resolved path wins: rejection and acceptance cannot relabel each other."""
    a = common.arrays_from_bars(bars)
    n = len(bars)
    if n <= SPEC["atr_period"]:
        return [], []
    atr = common.previous_mean(a["tr"], SPEC["atr_period"])
    mean_volume = common.previous_mean(np.maximum(a["volume"], 0), SPEC["atr_period"])
    candidates = _level_candidates(a, symbol, tf_minutes)
    steps = common.valid_steps(a["time"], tf_minutes)
    active: dict[tuple[str, int], dict] = {}
    events, audit = [], []

    def finish(record, index, branch):
        prediction = -record["sweep_side"] if branch == "rejection" else record["sweep_side"]
        events.append({**record, "signal_index": index, "branch": branch, "prediction": prediction})
        audit.append({**record, "resolution_index": index, "status": branch})

    for i in range(SPEC["atr_period"], n):
        occupied = set(active)
        for key, record in list(active.items()):
            side, origin = record["sweep_side"], record["origin_index"]
            if not steps[i - 1]:
                audit.append({**record, "resolution_index": i, "status": "gap"})
                del active[key]
                continue
            if record["route"] == "pending":
                outside = side * (float(a["close"][i]) - record["level"]) >= SPEC["acceptance_buffer_atr"] * record["atr"]
                inside = side * (float(a["close"][i]) - record["level"]) <= -SPEC["inside_buffer_atr"] * record["atr"]
                if inside and side * (a["close"][i] - a["open"][i]) < 0:
                    record["route"] = "returned"
                    record["return_index"] = i
                    path = range(origin, i + 1)
                    record["structure_level"] = float(min(a["low"][j] for j in path) if side > 0 else max(a["high"][j] for j in path))
                elif outside:
                    record["outside_closes"] += 1
                    if record["outside_closes"] >= SPEC["acceptance_closes"]:
                        record["route"] = "accepted"
                        record["acceptance_index"] = i
                else:
                    record["outside_closes"] = 0
                if record["route"] == "pending" and i - origin >= SPEC["return_deadline"]:
                    audit.append({**record, "resolution_index": i, "status": "unresolved"})
                    del active[key]
            elif record["route"] == "returned":
                if side * (float(a["close"][i]) - record["level"]) >= SPEC["acceptance_buffer_atr"] * record["atr"]:
                    audit.append({**record, "resolution_index": i, "status": "return_failed"})
                    del active[key]
                    continue
                broken = side * (float(a["close"][i]) - record["structure_level"]) <= -SPEC["structure_buffer_atr"] * record["atr"]
                if broken:
                    finish(record, i, "rejection")
                    del active[key]
                elif i - record["return_index"] >= SPEC["structure_deadline"]:
                    audit.append({**record, "resolution_index": i, "status": "return_without_structure_break"})
                    del active[key]
            elif record["route"] == "accepted":
                if side * (float(a["close"][i]) - record["level"]) <= -SPEC["inside_buffer_atr"] * record["atr"]:
                    audit.append({**record, "resolution_index": i, "status": "acceptance_failed"})
                    del active[key]
                    continue
                touched = (a["low"][i] <= record["level"] + SPEC["retest_touch_atr"] * record["atr"] if side > 0
                           else a["high"][i] >= record["level"] - SPEC["retest_touch_atr"] * record["atr"])
                held = side * (float(a["close"][i]) - record["level"]) >= SPEC["acceptance_buffer_atr"] * record["atr"]
                directed = side * (a["close"][i] - a["open"][i]) > 0
                if touched and held and directed:
                    finish(record, i, "acceptance")
                    del active[key]
                elif i - record["acceptance_index"] >= SPEC["retest_deadline"]:
                    audit.append({**record, "resolution_index": i, "status": "accepted_without_retest"})
                    del active[key]

        current_atr = float(atr[i])
        if not np.isfinite(current_atr) or current_atr <= 0 or not steps[i - 1]:
            continue
        o, h, l, c = map(float, (a["open"][i], a["high"][i], a["low"][i], a["close"][i]))
        width = h - l
        if width < SPEC["origin_range_atr"] * current_atr:
            continue
        volume_ok = bool(a["volume"][i - 1] > 0 and mean_volume[i] > 0
                         and a["volume"][i] >= SPEC["volume_vs_previous"] * a["volume"][i - 1]
                         and a["volume"][i] >= SPEC["volume_vs_mean20"] * mean_volume[i])
        for source, (upper, lower) in candidates[i].items():
            if not np.isfinite(upper) or not np.isfinite(lower):
                continue
            broke_upper = h >= upper + SPEC["penetration_atr"] * current_atr
            broke_lower = l <= lower - SPEC["penetration_atr"] * current_atr
            if broke_upper and broke_lower:
                continue
            for side, level, broke in ((1, upper, broke_upper), (-1, lower, broke_lower)):
                key = (source, side)
                if key in occupied or not broke or side * (o - level) > SPEC["inside_buffer_atr"] * current_atr:
                    continue
                close_distance = side * (c - level) / current_atr
                wick = h - max(o, c) if side > 0 else min(o, c) - l
                same_bar_return = close_distance <= -SPEC["inside_buffer_atr"] and wick >= SPEC["same_bar_wick_fraction"] * width
                outside = close_distance >= SPEC["acceptance_buffer_atr"]
                record = {"source": source, "sweep_side": side, "origin_index": i, "level": level, "atr": current_atr,
                          "penetration_atr": (h - level if side > 0 else level - l) / current_atr,
                          "volume_confirmed": volume_ok, "route": "pending", "outside_closes": int(outside)}
                if same_bar_return:
                    record["route"] = "returned"
                    record["return_index"] = i
                    record["structure_level"] = float(l if side > 0 else h)
                active[key] = record
    audit.extend({**record, "resolution_index": -1, "status": "pending_end"} for record in active.values())
    return events, audit


def matches(event: dict, spec: dict) -> bool:
    return (event["source"] == spec["source"] and event["sweep_side"] == spec["sweep_side"]
            and event["branch"] == spec["branch"]
            and (spec["volume_filter"] == "base" or event["volume_confirmed"]))


def patterns_from_events(events: list[dict], n: int) -> dict:
    patterns = pattern_catalog()
    for spec in patterns.values():
        mask = np.zeros(n, dtype=bool)
        signs = np.zeros(n, dtype=np.int8)
        for event in events:
            if matches(event, spec):
                mask[event["signal_index"]] = True
                signs[event["signal_index"]] = event["prediction"]
        spec["mask"] = mask
        spec["event_sign"] = signs
    return patterns
