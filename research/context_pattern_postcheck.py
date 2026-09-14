"""Descriptive robustness of frozen selections and prespecified family overview.

Does not select rules, change thresholds, or update the primary study protocol.
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import context_pattern_study as study


def cluster_intervals(events, months, seed):
    if not events:
        return {}
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(months), np.full(len(months), 1 / len(months)), size=4000)
    result = {}
    for endpoint in ("hit_excess", "net2_atr", "hit_delta"):
        part = [e for e in events if e["hit_delta"] is not None] if endpoint == "hit_delta" else events
        if not part:
            continue
        sums, counts = study.stats.month_sums(part, months, endpoint)
        ns = weights @ counts
        values = np.divide(weights @ sums, ns, out=np.full(len(weights), np.nan), where=ns > 0)
        if endpoint == "hit_excess":
            values = 100 * (values + .5)
        elif endpoint == "hit_delta":
            values *= 100
        low, high = np.nanquantile(values, [.025, .975])
        result.update({f"{endpoint}_lo": float(low), f"{endpoint}_hi": float(high)})
    return result


def read_events():
    with (study.OUT / "observations.csv").open(encoding="utf-8-sig", newline="") as handle:
        events = list(csv.DictReader(handle))
    integers = ("prediction", "signal_ms", "entry_ms", "exit_ms", "horizon", "split")
    numbers = ("entry_price", "exit_price", "atr", "gross_atr", "net_atr", "net2_atr", "net_bps")
    for e in events:
        for key in integers:
            e[key] = int(e[key])
        for key in numbers:
            e[key] = float(e[key])
        for key in ("control_hit", "hit_delta"):
            e[key] = float(e[key]) if e[key] else None
        e["control_signal_ms"] = int(e["control_signal_ms"]) if e["control_signal_ms"] else None
    return events


def run():
    expected = json.loads((study.OUT / "postcheck_plan.json").read_text(encoding="utf-8"))
    assert expected["script_sha256"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    events = read_events()
    with (study.OUT / "coverage.csv").open(encoding="utf-8-sig", newline="") as handle:
        coverage = list(csv.DictReader(handle))
    bounds = {r["tf"]: r["boundaries"].split("/") for r in coverage}
    selected = json.loads((study.OUT / "selection.json").read_text(encoding="utf-8"))["selected"]
    # Invariants over the actual exported observations, not a synthetic fixture.
    last, used = {}, {}
    for e in sorted(events, key=lambda x: (x["variant"], x["symbol"], x["entry_ms"])):
        key = e["variant"], e["symbol"]
        assert e["entry_ms"] >= last.get(key, 0)
        last[key] = e["exit_ms"]
        assert np.isclose(e["gross_atr"], e["prediction"] * (e["exit_price"] - e["entry_price"]) / e["atr"])
        assert np.isclose(e["net2_atr"], 2 * e["net_atr"] - e["gross_atr"])
        if e["control_signal_ms"] is not None:
            index = e["control_signal_ms"]
            assert index not in used.setdefault(key, set())
            used[key].add(index)
            control_entry = index + study.bridge.TF_MINUTES[e["tf"]] * 60_000
            # D1 may jump over weekends, so this timestamp check is intraday only.
            if e["tf"] != "D1":
                assert study.stats.iso(control_entry)[:7] == e["month"]
                assert control_entry // 3_600_000 % 24 == e["entry_ms"] // 3_600_000 % 24
    groups = []
    for tf in study.calendar.TIMEFRAMES:
        horizon = 2 if tf == "D1" else 3
        for family in study.detector.FAMILIES:
            part = study.stats.purge([e for e in events if e["tf"] == tf and e["family"] == family and e["horizon"] == horizon and e["split"] == 3])
            groups.append((f"overview:{tf}:{family}:h{horizon}", tf, part))
        if selected[tf]:
            groups.append((selected[tf], tf, [e for e in events if e["variant"] == selected[tf] and e["split"] == 3]))
    summary, pairs, years = [], [], []
    for i, (label, tf, part) in enumerate(groups):
        start, end = bounds[tf][3:5]
        end_exclusive = str(np.datetime64(end[:10], "D") - np.timedelta64(1, "D"))[:7]
        end_exclusive = str(np.datetime64(end_exclusive, "M") + np.timedelta64(1, "M"))
        months = study.stats.month_axis(start[:7], end_exclusive)
        summary.append({"group": label, "tf": tf, **study.describe(part), **cluster_intervals(part, months, 26090502+i)})
        for symbol in study.calendar.SYMBOLS:
            pairs.append({"group": label, "symbol": symbol, **study.describe([e for e in part if e["symbol"] == symbol])})
        for year in sorted({e["year"] for e in part}):
            years.append({"group": label, "year": year, **study.describe([e for e in part if e["year"] == year])})
    for name, rows in (("robustness", summary), ("overview_pairs", pairs), ("overview_years", years)):
        study.stats.write_csv(study.OUT / f"{name}.csv", rows)
    study.stats.write_json(study.OUT / "postcheck_status.json", {"status": "PASS", "exported_observations_checked": len(events),
        "groups": len(groups), "resamples": 4000, "limits": "Descriptive 95% monthly percentile intervals; no new selection or simultaneous coverage; old explored history. Months assumed exchangeable."})
    print(f"PASS: {len(events)} exported observations; {len(groups)} fixed groups with monthly uncertainty", flush=True)


if __name__ == "__main__":
    run()
