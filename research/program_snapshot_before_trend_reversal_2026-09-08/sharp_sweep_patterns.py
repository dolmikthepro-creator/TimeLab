"""Closed-bar sweep hypotheses, not evidence of manipulation or stop orders.

Input is normalized chronological OHLCV. All thresholds and volume references
are known at the origin close. Pending episodes never rewrite past signals.
"""
from __future__ import annotations

import numpy as np

if __package__:
    from . import flag_patterns as common
else:
    import flag_patterns as common

VERSION = "sharp_sweeps_v1"
SPEC = {
    "lookback": 20, "atr_period": 20, "max_open_gap_atr": .5,
    "level_buffer_atr": .1, "return_buffer_atr": .05,
    "wick_range_atr": 1.5, "wick_fraction": .4,
    "breakout_body_atr": 1.5, "breakout_close_quality": .8,
    "spike_body_atr": 2., "spike_body_fraction": .75, "spike_terminal_wick_max": .1,
    "return_max_bars": 3, "spike_retracement": .5,
    "volume_vs_previous": 2., "volume_vs_mean20": 1.5,
}
FAMILIES = {
    "wick": "Вынос 20-барного уровня и возврат той же свечой",
    "failed_breakout": "Пробой 20-барного уровня и возврат за 1–3 бара",
    "spike_retrace": "Импульс ≥2 ATR и откат ≥50% за 1–3 бара",
}


def pattern_catalog() -> dict:
    return {
        f"sweep_{family}_{name}_{volume}": {
            "label": f"{label}: {'верхний → SHORT' if side > 0 else 'нижний → LONG'}, "
                     + ("объём ≥2× предыдущего и ≥1,5× среднего" if volume == "volume" else "без фильтра объёма"),
            "family": family, "sweep_side": side, "volume_filter": volume,
            "trade_direction": "SHORT" if side > 0 else "LONG",
            "fixed_relation": "REVERSAL", "detector_version": VERSION,
            "candle_shape": label, "wick_profile": "Возврат подтверждён закрытием",
        }
        for family, label in FAMILIES.items()
        for side, name in ((1, "upper"), (-1, "lower"))
        for volume in ("base", "volume")
    }


def detect_sweeps(bars: list[dict], tf_minutes: int) -> tuple[list[dict], list[dict]]:
    """Return immutable confirmed events and separate pending/failed audit rows.

    One pending episode per family. A confirmation/expiry bar is not reused
    as a new origin in that same family. Families may overlap; do not sum them
    into a portfolio without a separate conflict/position rule.
    """
    a = common.arrays_from_bars(bars)
    n, p = len(bars), SPEC["lookback"]
    if n <= p:
        return [], []
    # Explicit local ATR setting; do not inherit future flag-parameter changes.
    a["atr"] = common.previous_mean(a["tr"], SPEC["atr_period"])
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    upper[p:] = np.max(np.lib.stride_tricks.sliding_window_view(a["high"], p)[:-1], axis=1)
    lower[p:] = np.min(np.lib.stride_tricks.sliding_window_view(a["low"], p)[:-1], axis=1)
    mean_volume = common.previous_mean(np.maximum(a["volume"], 0), p)
    steps = common.valid_steps(a["time"], tf_minutes)
    events, audit, pending = [], [], {}

    def confirm(record, index):
        events.append({**record, "signal_index": index, "prediction": -record["sweep_side"]})
        audit.append({**record, "resolution_index": index, "status": "confirmed"})

    for i in range(p, n):
        occupied = set(pending)
        for family, record in list(pending.items()):
            side = record["sweep_side"]
            age = i - record["origin_index"]
            opposite_body = side * (a["close"][i] - a["open"][i]) < 0
            returned = (side * (a["close"][i] - record["level"]) <= -SPEC["return_buffer_atr"] * record["atr"]
                        if family == "failed_breakout" else
                        side * (record["origin_close"] - a["close"][i]) >= SPEC["spike_retracement"] * record["body"])
            if not steps[i - 1]:
                audit.append({**record, "resolution_index": i, "status": "gap"})
                del pending[family]
            elif returned and opposite_body:
                confirm(record, i)
                del pending[family]
            elif age >= SPEC["return_max_bars"]:
                audit.append({**record, "resolution_index": i, "status": "expired"})
                del pending[family]

        atr = float(a["atr"][i])
        if not np.isfinite(atr) or atr <= 0 or not steps[i - 1]:
            continue
        o, h, l, c = (float(a[k][i]) for k in ("open", "high", "low", "close"))
        width, body = h - l, abs(c - o)
        if width <= 0 or abs(o - a["close"][i - 1]) > SPEC["max_open_gap_atr"] * atr:
            continue
        volume_ok = bool(a["volume"][i - 1] > 0 and mean_volume[i] > 0
                         and a["volume"][i] >= SPEC["volume_vs_previous"] * a["volume"][i - 1]
                         and a["volume"][i] >= SPEC["volume_vs_mean20"] * mean_volume[i])
        inside = lower[i] <= o <= upper[i]
        broke_upper = h >= upper[i] + SPEC["level_buffer_atr"] * atr
        broke_lower = l <= lower[i] - SPEC["level_buffer_atr"] * atr
        ambiguous = broke_upper and broke_lower
        for side in (1, -1):
            level = float(upper[i] if side > 0 else lower[i])
            record = {"origin_index": i, "sweep_side": side, "atr": atr,
                      "level": level, "origin_close": c, "body": body,
                      "range_atr": width / atr, "volume_confirmed": volume_ok}
            wick = h - max(o, c) if side > 0 else min(o, c) - l
            broke = broke_upper if side > 0 else broke_lower
            if (inside and not ambiguous and broke and width >= SPEC["wick_range_atr"] * atr
                    and wick >= SPEC["wick_fraction"] * width
                    and side * (c - level) <= -SPEC["return_buffer_atr"] * atr):
                confirm({**record, "family": "wick"}, i)
            directed = side * (c - o) > 0
            quality = (c - l if side > 0 else h - c) / width
            if ("failed_breakout" not in occupied and inside and not ambiguous and directed
                    and body >= SPEC["breakout_body_atr"] * atr
                    and quality >= SPEC["breakout_close_quality"]
                    and side * (c - level) >= SPEC["level_buffer_atr"] * atr):
                pending["failed_breakout"] = {**record, "family": "failed_breakout"}
            if ("spike_retrace" not in occupied and directed and body >= SPEC["spike_body_atr"] * atr
                    and body >= SPEC["spike_body_fraction"] * width
                    and wick <= SPEC["spike_terminal_wick_max"] * width):
                pending["spike_retrace"] = {**record, "family": "spike_retrace"}
    audit.extend({**r, "resolution_index": -1, "status": "pending"} for r in pending.values())
    return events, audit


def matches(event: dict, spec: dict) -> bool:
    return (event["family"] == spec["family"] and event["sweep_side"] == spec["sweep_side"]
            and (spec["volume_filter"] == "base" or event["volume_confirmed"]))


def patterns_from_events(events: list[dict], n: int) -> dict:
    patterns = pattern_catalog()
    for spec in patterns.values():
        mask = np.zeros(n, dtype=bool)
        for event in events:
            if matches(event, spec):
                mask[event["signal_index"]] = True
        spec["mask"] = mask
        spec["event_sign"] = np.full(n, spec["sweep_side"], dtype=np.int8)
    return patterns
