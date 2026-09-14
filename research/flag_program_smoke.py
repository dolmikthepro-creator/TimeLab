"""Read-only cached-data smoke test of the GUI's actual flag analysis handler."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import flag_patterns as flags
from bridge import mt5_time_pattern_bridge as bridge
from research import flag_pattern_study as study
from research import alternative_pattern_search_v6 as stats


def main():
    settings = bridge.read_settings(Path("tests/fixtures/smoke_settings.json"))
    settings.update(analysis_mode="flag_patterns", timeframe="H1", timeframes=["H1"],
                    local_horizon_min_bars=1, local_horizon_max_bars=3, local_horizon_bars=3,
                    row_limit=600, min_observations=20, min_in_sample_trades=30)
    bridge.SUPPRESS_PROGRESS = True
    rows, summaries = [], []
    for symbol in study.SYMBOLS:
        bars = [b for b in bridge.read_mt5_cache(Path("x64/Release/data/mt5_cache"), symbol, "H1") if study.EARLIEST <= b["time"] < study.CUTOFF]
        found, summary = bridge.analysis_function_for("flag_patterns")(symbol, "MT5 cached read-only", "H1", bars, settings)
        assert all(row["analysis_mode"] == "flag_patterns" and row["direction"] in ("LONG", "SHORT") for row in found)
        assert all(row["backtest_sl_atr"] == "" and row["backtest_tp_atr"] == "" and not bridge.candidate_is_autotrade_eligible(row) for row in found)
        visible = bridge.filter_display_rows(found, settings)
        rows.extend(visible)
        summaries.append({"symbol": symbol, "raw_rows": len(found), "visible_rows": len(visible), "summary": summary})
    print(json.dumps([{k: s[k] for k in ("symbol", "raw_rows", "visible_rows")} for s in summaries], ensure_ascii=False))
    assert rows, "No GUI rows survived: inspect app gating and history"
    for row in rows:
        row.pop("_curve_points", None)
    stats.write_csv(study.OUT / "program_smoke_rows.csv", rows)
    hashes = {}
    for filename in ("mt5_time_pattern_bridge.py", "flag_patterns.py"):
        source = Path("bridge") / filename
        shipped = Path("x64/Release/bridge") / filename
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        shipped_hash = hashlib.sha256(shipped.read_bytes()).hexdigest()
        assert source_hash == shipped_hash, f"Shipped {filename} differs from tested source"
        hashes[filename] = source_hash
    result = {"status": "PASS", "gui_visible_rows": len(rows), "detector": flags.VERSION,
              "shipped_hashes_match": True, "hashes": hashes, "symbols": summaries,
              "no_mt5_connection_or_orders": True}
    stats.write_json(study.OUT / "program_smoke.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
