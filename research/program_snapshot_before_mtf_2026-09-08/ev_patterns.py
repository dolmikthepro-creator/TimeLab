"""Six fixed causal price patterns; directions never chosen from outcomes."""
from __future__ import annotations
import numpy as np
if __package__:
    from . import flag_patterns as common
else:
    import flag_patterns as common

VERSION = "ev_patterns_v1"
SPEC = {"atr": 20, "trend_fast": 20, "trend_slow": 50, "trend_slope": 5,
        "donchian": 20, "break_buffer_atr": .05, "nr_period": 7,
        "nr_max_atr": .8, "band_std": 2., "warmup": 55}
FAMILIES = {
    "donchian": "Пробой экстремума 20 свечей",
    "nr7": "Самая узкая свеча из 7 → пробой",
    "pullback": "Откат к SMA20 → возврат по тренду",
    "engulf": "Поглощение по тренду SMA20/50",
    "band_reentry": "Возврат внутрь полосы 2σ",
    "inside": "Внутренняя свеча → пробой по тренду",
}


def previous_extreme(values, period, maximum=True):
    out = np.full(len(values), np.nan)
    if len(values) > period:
        windows = np.lib.stride_tricks.sliding_window_view(values, period)
        out[period:] = (windows.max(axis=1) if maximum else windows.min(axis=1))[:-1]
    return out


def pattern_catalog():
    return {f"ev_{family}_{name}": {
        "family": family, "side": side, "label": label + " · " + name.upper(),
        "fixed_relation": "CONTINUATION", "trade_direction": name.upper(),
        "candle_shape": label, "wick_profile": "Фиксированное правило; без подбора SL/TP"}
        for family, label in FAMILIES.items()
        for name, side in (("long", 1), ("short", -1), ("both", 0))}


def detect(bars, tf_minutes):
    if len(bars) <= SPEC["warmup"]:
        return []
    a = common.arrays_from_bars(bars)
    o, h, l, c, atr = (a[k] for k in ("open", "high", "low", "close", "atr"))
    fast = common.previous_mean(c, 20)
    slow = common.previous_mean(c, 50)
    # Standard deviation of the same 20 CLOSED bars as the moving mean.
    std = np.sqrt(np.maximum(0., common.previous_mean(c*c, 20) - fast*fast))
    top, bottom = previous_extreme(h, 20), previous_extreme(l, 20, False)
    ranges = h-l
    narrow = previous_extreme(ranges, 7, False)
    bad = np.r_[0, np.cumsum(~common.valid_steps(a["time"], tf_minutes))]
    events = []
    for i in range(SPEC["warmup"], len(bars)):
        if not np.isfinite(atr[i]) or atr[i] <= 0 or bad[i] != bad[i-2]:
            continue
        b = .05*atr[i]
        trend = 1 if fast[i] > slow[i] and fast[i] > fast[i-5] else -1 if fast[i] < slow[i] and fast[i] < fast[i-5] else 0
        sides = {}
        # Require a new crossing, rather than every bar beyond a level.
        sides["donchian"] = 1 if c[i] > top[i]+b and c[i-1] <= top[i-1]+.05*atr[i-1] else -1 if c[i] < bottom[i]-b and c[i-1] >= bottom[i-1]-.05*atr[i-1] else 0
        nr = ranges[i-1] <= narrow[i-1] and ranges[i-1] <= .8*atr[i-1]
        sides["nr7"] = (1 if c[i] > h[i-1]+b else -1 if c[i] < l[i-1]-b else 0) if nr else 0
        sides["pullback"] = trend if trend and trend*(c[i-1]-fast[i-1]) <= 0 and trend*(c[i]-fast[i]) > b and trend*(c[i]-o[i]) > 0 else 0
        engulf = trend and trend*(c[i-1]-o[i-1]) < 0 and trend*(c[i]-o[i]) > 0 and trend*(o[i]-c[i-1]) <= 0 and trend*(c[i]-o[i-1]) > b
        sides["engulf"] = trend if engulf else 0
        sides["band_reentry"] = -1 if c[i-1] > fast[i-1]+2*std[i-1] and fast[i] < c[i] < fast[i]+2*std[i] and c[i] < o[i] else 1 if c[i-1] < fast[i-1]-2*std[i-1] and fast[i]-2*std[i] < c[i] < fast[i] and c[i] > o[i] else 0
        inside = h[i-1] < h[i-2] and l[i-1] > l[i-2]
        sides["inside"] = trend if inside and trend and (c[i] > h[i-2]+b if trend > 0 else c[i] < l[i-2]-b) else 0
        for family, side in sides.items():
            if side:
                events.append({"signal_index": i, "family": family, "prediction": int(side), "atr": float(atr[i])})
    return events


def patterns_from_events(events, n):
    patterns = pattern_catalog()
    for spec in patterns.values():
        spec["mask"] = np.zeros(n, bool)
        spec["event_sign"] = np.zeros(n, np.int8)
    for e in events:
        for name in ("long" if e["prediction"] > 0 else "short", "both"):
            spec = patterns[f"ev_{e['family']}_{name}"]
            spec["mask"][e["signal_index"]] = True
            spec["event_sign"][e["signal_index"]] = e["prediction"]
    return patterns
