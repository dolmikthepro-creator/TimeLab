"""Fixed, causal touch-count and compressed-range breakout hypotheses."""
from __future__ import annotations
import numpy as np
if __package__:
    from . import flag_patterns as common
    from . import market_context
else:
    import flag_patterns as common
    import market_context

VERSION = "context_patterns_v1"
SPEC = {"atr_period": 20, "touch_buffer_atr": .05, "rejection_close_atr": .2,
        "rearm_distance_atr": .5, "rearm_min_bars": 2,
        "compression_bars": 6, "compression_width_atr": 1.5, "compression_mean_tr_atr": .65,
        "break_buffer_atr": .1, "break_close_quality": .65,
        "failure_inside_atr": .05, "failure_deadline": 3}
FAMILIES = {
    "first_touch": "Первое касание уровня дня → отбой",
    "repeat_touch": "Повторное касание после отхода → отбой",
    "compression_break": "Сжатие 6 свечей → пробой",
    "compression_failure": "Сжатие → неудачный пробой → возврат",
}


def pattern_catalog():
    return {f"context_{family}_{name}": {
                "family": family, "side": side,
                "label": label + (": LONG" if side > 0 else ": SHORT"),
                "fixed_relation": "CONTINUATION", "trade_direction": "LONG" if side > 0 else "SHORT",
                "candle_shape": label, "wick_profile": "Условие известно при закрытии", "detector_version": VERSION}
            for family, label in FAMILIES.items() for name, side in (("long", 1), ("short", -1))}


def detect(bars, tf_minutes):
    a = common.arrays_from_bars(bars)
    n = len(bars)
    if n <= 20:
        return []
    atr = common.previous_mean(a["tr"], SPEC["atr_period"])
    daily = market_context.closed_ranges(a, tf_minutes)["previous_day"] if tf_minutes < 1440 else np.full((n, 2), np.nan)
    bad_steps = np.r_[0, np.cumsum(~common.valid_steps(a["time"], tf_minutes))]
    events, pending = [], None
    day_state, day, day_known = {}, None, False

    def event(i, origin, family, prediction, reference_atr, **extra):
        events.append({"signal_index": i, "origin_index": origin, "family": family, "prediction": prediction,
                       "atr": float(reference_atr), **extra})

    for i in range(20, n):
        this_day = int(a["time"][i]) // market_context.DAY
        new_day = this_day != day
        if this_day != day:
            day, day_state = this_day, {side: {"count": 0, "armed": True, "last": -10} for side in (1, -1)}
            day_known = int(a["time"][i]) % market_context.DAY == 0
        o, h, l, c = (float(a[key][i]) for key in ("open", "high", "low", "close"))
        reference_atr = float(atr[i])
        if not np.isfinite(reference_atr) or reference_atr <= 0:
            continue
        continuous = bad_steps[i] == bad_steps[i - 1]
        if not continuous:
            pending = None
            if not new_day:
                # A missing intraday interval could conceal an earlier contact.
                day_known = False
        top, bottom = daily[i]
        if day_known and np.isfinite(top) and np.isfinite(bottom):
            touched = {1: h >= top - SPEC["touch_buffer_atr"] * reference_atr,
                       -1: l <= bottom + SPEC["touch_buffer_atr"] * reference_atr}
            for side, level in ((1, top), (-1, bottom)):
                state = day_state[side]
                # Count every distinct contact, not just contacts followed by
                # profitable/rejection candles. Rearming takes effect NEXT bar.
                if state["armed"] and touched[side]:
                    state.update(count=state["count"] + 1, armed=False, last=i)
                    close_inside = side * (c - level) <= -SPEC["rejection_close_atr"] * reference_atr
                    from_inside = side * (a["close"][i - 1] - level) < -SPEC["touch_buffer_atr"] * reference_atr
                    if continuous and not all(touched.values()) and bottom <= o <= top and from_inside and close_inside and side * (c - o) < 0:
                        family = "first_touch" if state["count"] == 1 else "repeat_touch"
                        event(i, i, family, -side, reference_atr, level=float(level), contact_count=state["count"])
                if not touched[side] and i - state["last"] >= SPEC["rearm_min_bars"] and side * (c - level) <= -SPEC["rearm_distance_atr"] * reference_atr:
                    state["armed"] = True
        occupied = pending is not None
        if pending is not None:
            side = pending["side"]
            # Close must re-enter the frozen range, not cross its opposite edge.
            inside = pending["low"] <= c <= pending["high"]
            returned = side * (c - pending["level"]) <= -SPEC["failure_inside_atr"] * pending["atr"]
            if inside and returned and side * (c - o) < 0:
                event(i, pending["origin"], "compression_failure", -side, pending["atr"], level=pending["level"])
                pending = None
            elif i - pending["origin"] >= SPEC["failure_deadline"]:
                pending = None
        if occupied or not continuous:
            continue
        start = i - SPEC["compression_bars"]
        pole_atr = float(atr[start])  # computed before ANY compression bar
        if not np.isfinite(pole_atr) or pole_atr <= 0 or bad_steps[i] != bad_steps[start]:
            continue
        top, bottom = float(np.max(a["high"][start:i])), float(np.min(a["low"][start:i]))
        if top - bottom > SPEC["compression_width_atr"] * pole_atr or np.mean(a["tr"][start:i]) > SPEC["compression_mean_tr_atr"] * pole_atr:
            continue
        if not bottom <= o <= top or h <= l:
            continue
        side = 1 if c > top + SPEC["break_buffer_atr"] * pole_atr else -1 if c < bottom - SPEC["break_buffer_atr"] * pole_atr else 0
        quality = (c - l if side > 0 else h - c) / (h - l)
        if not side or side * (c - o) <= 0 or quality < SPEC["break_close_quality"]:
            continue
        level = top if side > 0 else bottom
        event(i, start, "compression_break", side, pole_atr, level=level)
        pending = {"origin": i, "side": side, "atr": pole_atr, "high": top, "low": bottom, "level": level}
    return events


def patterns_from_events(events, n):
    patterns = pattern_catalog()
    for spec in patterns.values():
        spec["mask"] = np.zeros(n, dtype=bool)
        spec["event_sign"] = np.full(n, spec["side"], dtype=np.int8)
    for e in events:
        key = f"context_{e['family']}_{'long' if e['prediction'] > 0 else 'short'}"
        patterns[key]["mask"][e["signal_index"]] = True
    return patterns
