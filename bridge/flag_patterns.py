"""Causal, fixed-spec bull/bear flag detector shared by UI and research.

One episode at a time: choose a pole using only closed bars, freeze the first
valid channel, then observe its FIRST close outside that channel. A failed
breakout is never relabelled as a successful flag using later prices.
"""
from __future__ import annotations

import math
import numpy as np

VERSION = "flags_v1"
SPEC = {
    "pole_bars": [1, 2, 3, 4, 5], "pole_min_atr": 2.0,
    "atr_period": 20, "pole_min_efficiency": .65, "pole_close_quality": .80,
    "flag_min_bars": 3, "flag_max_bars": 12,
    "retracement_min": .10, "retracement_max": .50,
    "favorable_extension_max": .10, "flag_width_max_pole": .50,
    "flag_mean_tr_max_pole_tr": .70,
    "channel_drift_min_pole": -.50, "channel_drift_max_pole": .05,
    "parallel_slope_difference_max_pole": .15,
    "breakout_buffer_atr": .05, "drying_volume_max_ratio": .75,
    "breakout_volume_min_ratio": 1.5,
}


def previous_mean(values: np.ndarray, period: int) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) > period:
        cumulative = np.r_[0.0, np.cumsum(values, dtype=float)]
        out[period:] = (cumulative[period:-1] - cumulative[:-period - 1]) / period
    return out


def valid_steps(times: np.ndarray, tf_minutes: int) -> np.ndarray:
    steps = np.diff(times)
    duration = tf_minutes * 60_000
    if tf_minutes >= 1440:
        return (steps >= duration) & (steps <= 4 * duration) & (steps % duration == 0)
    return steps == duration


def valid_span(times: np.ndarray, start: int, end: int, tf_minutes: int) -> bool:
    return 0 <= start <= end < len(times) and bool(np.all(valid_steps(times[start:end + 1], tf_minutes)))


def arrays_from_bars(bars: list[dict]) -> dict:
    a = {name: np.asarray([b[name] for b in bars], dtype=np.int64 if name == "time" else float)
         for name in ("time", "open", "high", "low", "close")}
    a["volume"] = np.asarray([b.get("volume", 0.0) for b in bars], dtype=float)
    if not bars:
        a["tr"] = a["atr"] = np.asarray([], dtype=float)
        return a
    previous_close = np.r_[a["close"][0], a["close"][:-1]]
    a["tr"] = np.maximum(a["high"] - a["low"], np.maximum(np.abs(a["high"] - previous_close), np.abs(a["low"] - previous_close)))
    a["atr"] = previous_mean(a["tr"], SPEC["atr_period"])
    return a


def pole_candidates(a: dict, tf_minutes: int) -> tuple[np.ndarray, np.ndarray]:
    """Highest ATR-normalized pole at each close; ties keep the shorter pole."""
    n = len(a["time"])
    lengths = np.zeros(n, dtype=np.int8)
    scores = np.full(n, -np.inf)
    for length in SPEC["pole_bars"]:
        if n < length:
            continue
        end = np.arange(length - 1, n)
        start = end - length + 1
        move = a["close"][end] - a["open"][start]
        height = np.abs(move)
        atr = a["atr"][start]
        high = np.max(np.lib.stride_tricks.sliding_window_view(a["high"], length), axis=1)
        low = np.min(np.lib.stride_tricks.sliding_window_view(a["low"], length), axis=1)
        tr_sum = np.sum(np.lib.stride_tricks.sliding_window_view(a["tr"], length), axis=1)
        ratio = np.divide(height, atr, out=np.full(len(end), np.nan), where=atr > 0)
        quality = np.divide(np.where(move > 0, a["close"][end] - low, high - a["close"][end]), high - low,
                            out=np.zeros(len(end)), where=high > low)
        valid = np.isfinite(ratio) & (ratio >= SPEC["pole_min_atr"]) & (height >= SPEC["pole_min_efficiency"] * tr_sum) & (quality >= SPEC["pole_close_quality"])
        if length > 1:
            gaps = (~valid_steps(a["time"], tf_minutes)).astype(int)
            cum = np.r_[0, np.cumsum(gaps)]
            valid &= cum[end] == cum[start]
        improve = valid & (ratio > scores[end])
        lengths[end[improve]] = length
        scores[end[improve]] = ratio[improve]
    return lengths, scores


def channel(a: dict, pole: int, end: int, side: int, height: float, pole_mean_tr: float) -> dict | None:
    """Parallel envelope fitted only to the already completed flag bars."""
    first = pole + 1
    count = end - pole
    upper = a["high"][first:end + 1] if side > 0 else -a["low"][first:end + 1]
    lower = a["low"][first:end + 1] if side > 0 else -a["high"][first:end + 1]
    origin = side * float(a["close"][pole])
    retracement = (origin - float(np.min(lower))) / height
    width = float(np.max(upper) - np.min(lower)) / height
    if not SPEC["retracement_min"] <= retracement <= SPEC["retracement_max"]:
        return None
    if np.max(upper) > origin + SPEC["favorable_extension_max"] * height or width > SPEC["flag_width_max_pole"]:
        return None
    if np.mean(a["tr"][first:end + 1]) > SPEC["flag_mean_tr_max_pole_tr"] * pole_mean_tr:
        return None
    x = np.arange(count, dtype=float)
    centered = x - x.mean()
    denominator = float(centered @ centered)
    high_slope = float(centered @ upper / denominator)
    low_slope = float(centered @ lower / denominator)
    slope = (high_slope + low_slope) / 2
    drift = slope * (count - 1) / height
    if not SPEC["channel_drift_min_pole"] <= drift <= SPEC["channel_drift_max_pole"]:
        return None
    if abs(high_slope - low_slope) * (count - 1) > SPEC["parallel_slope_difference_max_pole"] * height:
        return None
    return {"channel_slope": slope, "channel_upper": float(np.max(upper - slope * x)),
            "channel_lower": float(np.min(lower - slope * x)), "retracement": retracement,
            "flag_width_pole": width, "flag_bars": count}


def detect_flags(bars: list[dict], tf_minutes: int) -> tuple[list[dict], list[dict]]:
    """Input must be chronological normalized closed OHLCV bars.

    Formation fields are frozen at setup_index. Status/resolution_index are
    retrospective audit fields and MUST NOT filter formation-stage signals.
    """
    a = arrays_from_bars(bars)
    lengths, scores = pole_candidates(a, tf_minutes)
    n = len(bars)
    formations, audit = [], []
    blocked_until = -1
    for pole in np.flatnonzero(lengths):
        pole = int(pole)
        if pole <= blocked_until:
            continue
        length = int(lengths[pole])
        start = pole - length + 1
        # A pole cannot consume bars from an episode still active at that time.
        if start <= blocked_until:
            continue
        side = 1 if a["close"][pole] > a["open"][start] else -1
        height = abs(float(a["close"][pole] - a["open"][start]))
        origin = side * float(a["close"][pole])
        atr = float(a["atr"][start])
        pole_mean_tr = float(np.mean(a["tr"][start:pole + 1]))
        record = {"pole_start": start, "pole_end": pole, "pole_bars": length,
                  "side": side, "atr": atr, "pole_height": height,
                  "pole_atr": float(scores[pole]), "setup_index": -1,
                  "resolution_index": -1, "status": "pending_formation"}
        stop = min(n - 1, pole + SPEC["flag_max_bars"])
        for end in range(pole + 1, stop + 1):
            blocked_until = end
            if not valid_span(a["time"], end - 1, end, tf_minutes):
                record["status"] = "gap_before_formation"
                break
            upper = a["high"][end] if side > 0 else -a["low"][end]
            lower = a["low"][end] if side > 0 else -a["high"][end]
            if lower < origin - SPEC["retracement_max"] * height:
                record["status"] = "deep_pullback_no_flag"
                break
            if upper > origin + SPEC["favorable_extension_max"] * height:
                record["status"] = "straight_extension_no_flag"
                break
            if end - pole < SPEC["flag_min_bars"]:
                continue
            geometry = channel(a, pole, end, side, height, pole_mean_tr)
            if geometry is None:
                continue
            record.update(geometry)
            flag_volumes = a["volume"][pole + 1:end + 1]
            pole_volume = float(np.mean(a["volume"][start:pole + 1]))
            volume_ratio = float(np.mean(flag_volumes)) / pole_volume if pole_volume > 0 and np.all(flag_volumes > 0) else math.nan
            median_flag_volume = float(np.median(flag_volumes))
            record.update(setup_index=end, flag_volume_ratio=volume_ratio, flag_median_volume=median_flag_volume,
                          drying_volume=bool(math.isfinite(volume_ratio) and volume_ratio <= SPEC["drying_volume_max_ratio"]), status="pending_breakout")
            formations.append(record)
            # A 3..12-bar flag must resolve by the close of bar 13 after the pole.
            deadline = pole + SPEC["flag_max_bars"] + 1
            for check in range(end + 1, min(n - 1, deadline) + 1):
                blocked_until = check
                record["resolution_index"] = check
                if not valid_span(a["time"], check - 1, check, tf_minutes):
                    record["status"] = "gap_after_formation"
                    break
                x = check - (pole + 1)
                top = record["channel_upper"] + record["channel_slope"] * x
                bottom = record["channel_lower"] + record["channel_slope"] * x
                close = side * a["close"][check]
                buffer = SPEC["breakout_buffer_atr"] * atr
                if close > top + buffer:
                    record["status"] = "breakout"
                    ratio = float(a["volume"][check]) / median_flag_volume if median_flag_volume > 0 else math.nan
                    record["breakout_volume_ratio"] = ratio
                    record["volume_confirmed"] = bool(math.isfinite(ratio) and ratio >= SPEC["breakout_volume_min_ratio"])
                    break
                if close < bottom - buffer:
                    record["status"] = "opposite_break"
                    break
                if check == deadline:
                    record["status"] = "expired"
            break
        if record["setup_index"] < 0 and stop == pole + SPEC["flag_max_bars"] and record["status"] == "pending_formation":
            record["status"] = "no_channel"
        blocked_until = max(blocked_until, stop if record["status"] == "pending_formation" else pole)
        audit.append(record)
    return formations, audit


def pattern_catalog() -> dict[str, dict]:
    patterns = {}
    for side, name, label in ((1, "bull", "Бычий"), (-1, "bear", "Медвежий")):
        for stage, filters in (("formed", ("base", "dry")), ("breakout", ("base", "dry", "volume", "dry_volume"))):
            for filter_name in filters:
                key = f"flag_{name}_{stage}_{filter_name}"
                suffix = {"base": "без фильтра объёма", "dry": "объём отката ≤75% импульса", "volume": "объём пробоя ≥1,5×", "dry_volume": "сухой откат + объём пробоя ≥1,5×"}[filter_name]
                patterns[key] = {"label": f"{label} флаг: {'сформирован' if stage == 'formed' else 'пробит'}, {suffix}",
                                 "side": side, "stage": stage, "volume_filter": filter_name,
                                 "trade_direction": "LONG" if side > 0 else "SHORT",
                                 "fixed_relation": "CONTINUATION", "detector_version": VERSION}
    return patterns


def matches(record: dict, spec: dict) -> bool:
    if record["side"] != spec["side"] or record["setup_index"] < 0:
        return False
    if spec["stage"] == "breakout" and record["status"] != "breakout":
        return False
    volume_filter = spec["volume_filter"]
    return ("dry" not in volume_filter or record["drying_volume"]) and ("volume" not in volume_filter or record.get("volume_confirmed", False))


def patterns_from_formations(formations: list[dict], n: int) -> dict:
    patterns = pattern_catalog()
    for spec in patterns.values():
        mask = np.zeros(n, dtype=bool)
        for record in formations:
            if matches(record, spec):
                index = record["setup_index"] if spec["stage"] == "formed" else record["resolution_index"]
                mask[index] = True
        spec["mask"] = mask
        spec["event_sign"] = np.full(n, spec["side"], dtype=np.int8)
    return patterns
