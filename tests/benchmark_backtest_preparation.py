"""Compare identical SL/TP grids with/without reusable date/ATR preparation."""
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as engine
from test_trend_following_and_modes import fixture


def main():
    bars = fixture()
    trades = [(i, i+20) for i in range(25, len(bars)-20, 2)]
    atr = engine.compute_atr_price_values(bars, 60)
    days = sorted({engine.bar_day_minute(b)[0] for b in bars})
    train_days = set(days[:int(len(days)*.7)])
    grid = [.25, .5, .75, 1., 1.25, 1.5, 2., 2.5, 3., 4., 5.]
    original = engine.simulate_candidate_period_details
    def uncached(*args, **kwargs):
        kwargs.pop('prepared_trades', None)
        return original(*args, **kwargs)
    result = {'bars': len(bars), 'signals': len(trades), 'parameter_pairs': len(grid)**2,
              'repetitions': 3, 'note': 'Synthetic fixture; grid timing, not whole application speed.'}
    for mode in ('fixed_tp', 'atr_trailing'):
        args = (trades, bars, atr, train_days, 'LONG', grid, 5000., .85, mode)
        timings = {name: [] for name in ('before', 'after')}
        for _ in range(3):
            start = time.perf_counter()
            with patch.object(engine, 'simulate_candidate_period_details', side_effect=uncached):
                before = engine.optimize_robust_sl_tp(*args)
            timings['before'].append(time.perf_counter()-start)
            start = time.perf_counter()
            after = engine.optimize_robust_sl_tp(*args)
            timings['after'].append(time.perf_counter()-start)
            assert before == after, (mode, before, after)
        before_s, after_s = (statistics.median(timings[k]) for k in ('before', 'after'))
        result[mode] = dict(before_seconds=before_s, after_seconds=after_s,
                            speedup=before_s/after_s, identical=True)
    path = Path('reports/backtest_preparation_benchmark_2026-09-13.json')
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
