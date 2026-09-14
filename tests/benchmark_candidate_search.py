"""Reproducible search benchmark against the frozen pre-optimization algorithm."""
import gc
import json
from pathlib import Path
import statistics
import sys
import time
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as engine
from test_search_performance import reference
from test_trend_following_and_modes import fixture


def main():
    engine.SUPPRESS_PROGRESS = True
    base = fixture()
    bars = [dict(b, time=b['time']+cycle*len(base)*3600000) for cycle in range(4) for b in base]
    settings = engine.read_settings(Path('tests/fixtures/smoke_settings.json'))
    settings.update(result_selection='profitable_all_samples', local_min_bars=1, local_max_bars=10,
                    local_horizon_min_bars=1, local_horizon_max_bars=10)
    args = ('EURUSD', 'fixture', 'H1', bars, settings)
    timings = {'before': [], 'after': []}
    for _ in range(3):
        for name, module in (('before', reference), ('after', engine)):
            start = time.perf_counter()
            rows, summary = module.analyze_local_symbol(*args)
            timings[name].append(time.perf_counter()-start)
            if name == 'before':
                expected = rows
            else:
                assert rows == expected
    result = dict(bars=len(bars), n='1..10', horizons='1..10', candidates=len(rows),
                  exact_rows_scores_curves_match=True, repetitions=3,
                  before_seconds=statistics.median(timings['before']),
                  after_seconds=statistics.median(timings['after']))
    result['speedup'] = result['before_seconds']/result['after_seconds']
    print(json.dumps(result), flush=True)
    del rows, expected

    # Measure Python allocations for the preparation responsible for huge duplicate
    # descriptions on long M1/TICK histories. Identical input is outside the trace.
    prep_bars = [dict(b, time=b['time']+cycle*len(base)*3600000)
                 for cycle in range(12) for b in base]
    peaks = {}
    for name, module in (('before', reference), ('after', engine)):
        gc.collect(); tracemalloc.start()
        features, _ = module.build_local_features(prep_bars, 60, calibration_end=len(prep_bars)//2)
        if name == 'before':
            variants = [module.local_feature_variants(f) for f in features]
        else:
            cache = {}
            variants = []
            for f in features:
                if id(f) not in cache:
                    cache[id(f)] = module.local_feature_variants(f)
                variants.append(cache[id(f)])
        peaks[name] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        del features, variants
    result['feature_preparation'] = dict(bars=len(prep_bars), before_peak_bytes=peaks['before'],
                                       after_peak_bytes=peaks['after'], reduction_factor=peaks['before']/peaks['after'])
    result['note'] = 'Synthetic H1 fixture; CPU search excludes loading/CSV/UI. Feature memory is traced Python allocations, not total process RAM.'
    Path('reports/candidate_search_benchmark_2026-09-13.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
