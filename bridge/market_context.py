"""Closed, sufficiently covered UTC calendar ranges; no partial-session bars."""
from __future__ import annotations
import math
import numpy as np

DAY = 86_400_000


def closed_ranges(a: dict, tf_minutes: int) -> dict[str, np.ndarray]:
    n = len(a["time"])
    out = {key: np.full((n, 2), np.nan) for key in ("previous_day", "previous_week", "asia")}
    if not n or tf_minutes <= 0 or tf_minutes > 1440 or 1440 % tf_minutes:
        return out
    times = a["time"]
    duration = tf_minutes * 60_000
    days = times // DAY
    day_records, session_records, week_records = {}, {}, {}
    # Only closed previous groups are queried below. A current group's future
    # values never determine whether an earlier signal exists.
    unique_days, first, counts = np.unique(days, return_index=True, return_counts=True)
    groups = {int(day): np.arange(start, start + count) for day, start, count in zip(unique_days, first, counts)}
    for day, idx in groups.items():
        starts = times[idx] - day * DAY
        aligned = (starts % duration == 0) & (starts + duration <= DAY)
        valid = idx[aligned]
        complete = len(valid) >= math.ceil(.8 * 1440 / tf_minutes)
        if complete:
            bounds = (float(np.max(a["high"][valid])), float(np.min(a["low"][valid])))
            day_records[int(day)] = bounds
            week = (int(day) + 3) // 7
            week_records.setdefault(week, []).append((int(day), bounds))
        # H4 cannot represent a seven-hour range. Do not silently use 00..08.
        if tf_minutes <= 60 and 420 % tf_minutes == 0:
            session = valid[(times[valid] - day * DAY + duration) <= 420 * 60_000]
            if len(session) >= math.ceil(.8 * 420 / tf_minutes):
                session_records[int(day)] = (float(np.max(a["high"][session])), float(np.min(a["low"][session])))
    full_weeks = {w: (max(b[0] for _, b in values), min(b[1] for _, b in values))
                  for w, values in week_records.items() if len(values) >= 4}
    # The most recent observed day must be complete; do not substitute an older
    # complete day for a newer incomplete day, except Sunday broker stubs.
    observed = sorted(groups)
    for pos, day in enumerate(observed):
        idx = groups[day]
        prior = observed[pos - 1] if pos else None
        if prior is not None and (prior + 3) % 7 == 6 and prior not in day_records and pos >= 2:
            prior = observed[pos - 2]
        if prior in day_records and day - prior <= 4:
            out["previous_day"][idx] = day_records[prior]
        week = (day + 3) // 7
        if week - 1 in full_weeks:
            out["previous_week"][idx] = full_weeks[week - 1]
        after_session = idx[times[idx] - day * DAY >= 420 * 60_000]
        if day in session_records:
            out["asia"][after_session] = session_records[day]
    return out
