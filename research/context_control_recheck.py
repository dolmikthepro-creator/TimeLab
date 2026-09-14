"""Repair contaminated nearest-neighbour controls; event returns stay frozen."""
from __future__ import annotations
import bisect
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import context_pattern_study as study, context_pattern_postcheck as post

OUT = study.OUT / "controls_v2"


def group_key(split, time):
    iso = study.stats.iso(int(time))
    return (int(split), iso[:4], (int(iso[5:7])-1)//3,
            int(time)//study.stats.DAY % 7, int(time)//3_600_000 % 24)


def admissible(control_entry, control_exit, event_entry, information_start, event_exit, embargo):
    return (abs(control_entry-event_entry) >= embargo
            and (control_exit <= information_start or control_entry >= event_exit))


def rematch(bars, events, tf, boundaries):
    a = study.common.arrays_from_bars(bars)
    duration = study.bridge.TF_MINUTES[tf]*60_000
    bad = np.r_[0, np.cumsum(~study.common.valid_steps(a["time"], study.bridge.TF_MINUTES[tf]))]
    excluded = {e["signal_index"] for e in study.detector.detect(bars, study.bridge.TF_MINUTES[tf])}
    lookup = {int(time): i for i, time in enumerate(a["time"])}
    for horizon in study.calendar.horizons(tf):
        indices = np.arange(20, len(bars)-horizon)
        entry, finish = a["time"][indices+1], a["time"][indices+horizon]+duration
        splits = np.searchsorted(boundaries, entry, side="right")-1
        minute = entry % study.stats.DAY // 60_000
        liquid = True if tf == "D1" else ((minute >= 120) & (minute+horizon*study.bridge.TF_MINUTES[tf] <= 1380))
        valid = (splits >= 0) & (splits < 4) & liquid & (bad[indices+horizon] == bad[indices])
        valid &= finish <= np.asarray(boundaries)[np.clip(splits+1, 0, 4)]
        pools = {}
        for i, split in zip(indices[valid], splits[valid]):
            if i not in excluded and np.isfinite(a["atr"][i]) and a["atr"][i] > 0:
                pools.setdefault(group_key(split, a["time"][i+1]), []).append(int(i))
        used = {}
        embargo = (42 if tf == "D1" else 7)*study.stats.DAY
        for event in events:
            if event["horizon"] != horizon:
                continue
            i = lookup[event["signal_ms"]]
            info_start = int(a["time"][max(0, i-30)])
            event.update(control_signal_ms=None, control_hit=None, hit_delta=None)
            candidates = pools.get(group_key(event["split"], event["entry_ms"]), [])
            pos = bisect.bisect_left(candidates, i)
            left, right = pos-1, pos
            used_indices = used.setdefault(event["variant"], set())
            while left >= 0 or right < len(candidates):
                if right == len(candidates) or left >= 0 and i-candidates[left] <= candidates[right]-i:
                    candidate = candidates[left]
                    left -= 1
                else:
                    candidate = candidates[right]
                    right += 1
                if candidate in used_indices or not .8*event["atr"] <= a["atr"][candidate] <= 1.25*event["atr"]:
                    continue
                ce, cx = int(a["time"][candidate+1]), int(a["time"][candidate+horizon])+duration
                if not admissible(ce, cx, event["entry_ms"], info_start, event["exit_ms"], embargo):
                    continue
                assert group_key(event["split"], ce) == group_key(event["split"], event["entry_ms"])
                used_indices.add(candidate)
                hit = float(event["prediction"]*(a["close"][candidate+horizon]-a["open"][candidate+1]) > 0)
                event.update(control_signal_ms=int(a["time"][candidate]), control_hit=hit,
                             hit_delta=float(event["gross_atr"] > 0)-hit)
                break


def run():
    expected = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    assert expected["script_sha256"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    original_hash = study.sha(study.OUT / "observations.csv")
    events = post.read_events()
    original = [(e["variant"], e["symbol"], e["entry_ms"], e["gross_atr"], e["net2_atr"]) for e in events]
    coverage = []
    for tf in study.calendar.TIMEFRAMES:
        series = {s: [b for b in study.bridge.read_mt5_cache(Path("x64/Release/data/mt5_cache"), s, tf)
                      if study.calendar.EARLIEST-100*study.stats.DAY <= b["time"] < study.calendar.CUTOFF] for s in study.calendar.SYMBOLS}
        boundaries = study.calendar.common_boundaries(series)
        coverage.append({"tf": tf, "boundaries": [study.stats.iso(t) for t in boundaries]})
        for symbol, bars in series.items():
            part = [e for e in events if e["tf"] == tf and e["symbol"] == symbol]
            rematch(bars, part, tf, boundaries)
        print(tf, "temporally separated controls calculated", flush=True)
    assert original == [(e["variant"], e["symbol"], e["entry_ms"], e["gross_atr"], e["net2_atr"]) for e in events]
    observations = {}
    for event in events:
        observations.setdefault(event["variant"], []).append(event)
    for tf in study.calendar.TIMEFRAMES:
        for pattern in study.detector.pattern_catalog():
            for h in study.calendar.horizons(tf):
                observations.setdefault(f"{tf}:{pattern}:h{h}", [])
    summary = []
    for tf in study.calendar.TIMEFRAMES:
        horizon = 2 if tf == "D1" else 3
        bounds = next(r["boundaries"] for r in coverage if r["tf"] == tf)
        last_month = str(np.datetime64(bounds[4][:10], "D")-np.timedelta64(1, "D"))[:7]
        end = str(np.datetime64(last_month, "M")+np.timedelta64(1, "M"))
        months = study.stats.month_axis(bounds[3][:7], end)
        for family in study.detector.FAMILIES:
            part = study.stats.purge([e for e in events if e["tf"] == tf and e["family"] == family and e["horizon"] == horizon and e["split"] == 3])
            summary.append({"group": f"overview:{tf}:{family}:h{horizon}", "tf": tf, "family": family,
                            **study.describe(part), **post.cluster_intervals(part, months, 26090503+len(summary))})
    study.stats.write_csv(OUT / "overview.csv", summary)
    study.stats.write_csv(OUT / "multiplicity.csv", study.multiplicity(observations))
    study.stats.write_csv(OUT / "observations.csv", events)
    study.stats.write_json(OUT / "status.json", {"status": "PASS", "event_returns_unchanged": True,
        "original_observations_sha": original_hash, "observations": len(events),
        "matched": sum(e["control_hit"] is not None for e in events),
        "old_control_withdrawn": True, "limitation": "Correctness repair after viewing v1 results, not a fresh hypothesis test. No new rule selected."})
    print("Saved corrected controls. Original event returns and selection unchanged.", flush=True)


if __name__ == "__main__":
    run()
