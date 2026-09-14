"""Fixed, causal trend-following entries, evaluated from the next bar's open."""
from __future__ import annotations

import numpy as np

if __package__:
    from . import flag_patterns as common, ev_patterns
else:
    import flag_patterns as common
    import ev_patterns

VERSION = "trend_following_v1"
SPEC = {"fast": 20, "slow": 50, "slope": 5, "breakout": 20,
        "buffer_atr": .05, "warmup": 56}
FAMILIES = {
    "alignment": "Тренд SMA20/50: первое согласование",
    "breakout": "По тренду SMA20/50: пробой 20 свечей",
    "pullback": "По тренду SMA20/50: откат и возврат за SMA20",
}


def detect(bars, tf_minutes):
    if tf_minutes <= 0 or len(bars) <= SPEC["warmup"]:
        return []
    a = common.arrays_from_bars(bars)
    o, h, l, c, atr = (a[k] for k in ("open", "high", "low", "close", "atr"))
    fast = common.previous_mean(c, SPEC["fast"])
    slow = common.previous_mean(c, SPEC["slow"])
    top = ev_patterns.previous_extreme(h, SPEC["breakout"])
    bottom = ev_patterns.previous_extreme(l, SPEC["breakout"], False)
    bad = np.r_[0, np.cumsum(~common.valid_steps(a["time"], tf_minutes))]
    events = []

    def trend(i):
        if c[i] > fast[i] > slow[i] and fast[i] > fast[i-5] and slow[i] > slow[i-5]:
            return 1
        if c[i] < fast[i] < slow[i] and fast[i] < fast[i-5] and slow[i] < slow[i-5]:
            return -1
        return 0

    for i in range(SPEC["warmup"], len(bars)):
        # The complete indicator history must be present, including prior trend.
        if bad[i] != bad[i-SPEC["warmup"]] or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        side = trend(i)
        if not side:
            continue
        buffer = SPEC["buffer_atr"] * atr[i]
        breakout = (c[i] > top[i]+buffer and c[i-1] <= top[i-1]+.05*atr[i-1]
                    if side > 0 else c[i] < bottom[i]-buffer and c[i-1] >= bottom[i-1]-.05*atr[i-1])
        pullback = (side*(c[i-1]-fast[i-1]) <= 0 and side*(c[i]-fast[i]) > buffer
                    and side*(c[i]-o[i]) > 0)
        for family, hit in (("alignment", trend(i-1) != side), ("breakout", breakout), ("pullback", pullback)):
            if hit:
                events.append({"signal_index": i, "family": family, "prediction": side, "atr": float(atr[i])})
    return events


def patterns_from_events(events, n):
    patterns = {f"trend_{family}_{name}": {
        "family": family, "side": side, "label": label + " · " + name.upper(),
        "fixed_relation": "CONTINUATION", "trade_direction": name.upper(),
        "candle_shape": label, "wick_profile": "Закрытые свечи; вход со следующего open",
        "mask": np.zeros(n, bool), "event_sign": np.zeros(n, np.int8)}
        for family, label in FAMILIES.items()
        for name, side in (("long", 1), ("short", -1), ("both", 0))}
    for event in events:
        for name in ("long" if event["prediction"] > 0 else "short", "both"):
            spec = patterns[f"trend_{event['family']}_{name}"]
            spec["mask"][event["signal_index"]] = True
            spec["event_sign"][event["signal_index"]] = event["prediction"]
    return patterns
