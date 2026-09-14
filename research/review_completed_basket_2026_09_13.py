"""Offline audit and review basket; never starts MT5 or sends trading orders."""
import collections
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as engine, saved_runs


def main():
    data = Path('x64/Release/data').resolve()
    source = data/'history/2026-09-13_11-47-50_148_analysis_22576_0'
    output = Path('reports/completed_run_review_2026-09-13').resolve()
    screen = json.loads((output/'screen.json').read_text(encoding='utf-8'))
    candidates = screen['leaders']
    settings = engine.read_settings(source/'settings.json')
    cost = engine.estimated_round_trip_cost(settings, settings['margin_usd']*settings['leverage'])
    audits = []
    for candidate in candidates:
        curve = saved_runs.read_csv(Path(candidate['curve_file']))
        parts = {period: [r for r in curve if r['period'] == period] for period in ('IN', 'VALIDATION', 'OOS')}
        for period, count_key, ev_key in (('IN', 'in_obs', 'ev_in_usd'), ('VALIDATION', 'validation_obs', 'ev_validation_usd'), ('OOS', 'out_obs', 'ev_oos_usd')):
            pnls = [float(r['pnl_usd']) for r in parts[period]]
            assert len(pnls) == int(candidate[count_key]), (candidate['pattern_key'], period, 'count')
            assert abs(sum(pnls)/len(pnls)-float(candidate[ev_key])) < .00011, (candidate['pattern_key'], period, 'EV')
        test = parts['OOS']; pnls = [float(r['pnl_usd']) for r in test]
        years = collections.defaultdict(float)
        months = collections.defaultdict(float)
        for row in test:
            years[row['date'][:4]] += float(row['pnl_usd'])
            months[row['date'][:7]] += float(row['pnl_usd'])
        trimmed = sorted(pnls)[:max(1,len(pnls)-math.ceil(.05*len(pnls)))]
        audits.append(dict(symbol=candidate['symbol'], timeframe=candidate['timeframe'],
                           pattern_key=candidate['pattern_key'], feature_suffix=candidate['feature_suffix'],
                           direction=candidate['direction'], horizon=candidate['horizon_bars'], score=candidate['score'],
                           train_last_day=candidate['split_train_last_day'], validation_last_day=candidate['split_validation_last_day'],
                           test_first=test[0]['date'], test_last=test[-1]['date'], test_n=len(pnls),
                           test_ev=sum(pnls)/len(pnls), test_double_cost_ev=sum(pnls)/len(pnls)-cost,
                           test_trimmed_ev=sum(trimmed)/len(trimmed), test_years=years,
                           positive_months=sum(v>0 for v in months.values()), total_months=len(months)))
    (output/'curve_audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2),encoding='utf-8')

    folder = data/'history'/(datetime.now().strftime('%Y-%m-%d_%H-%M-%S')+'_review_basket')
    folder.mkdir()
    (folder/'settings.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding='utf-8')
    engine.write_basket(folder/'basket_input.json', candidates)
    (output/'backtest_history_path.txt').write_text(str(folder),encoding='utf-8')
    print(f'Offline review: {len(candidates)} candidates; {folder}',flush=True)
    cache = {}
    def offline_bars(candidate, settings, data_dir):
        key = (candidate['symbol'], candidate['timeframe'])
        if key not in cache:
            bars = engine.read_mt5_cache(data/'mt5_cache', *key)
            assert bars, f'Missing cached history: {key}'
            low, high = (int(candidate[k]) for k in ('data_first_time_ms','data_last_time_ms'))
            cache[key] = [b for b in bars if low <= b['time'] <= high]
            assert cache[key][0]['time']==low and cache[key][-1]['time']==high, f'History boundaries differ: {key}'
        return cache[key]
    with patch.object(engine, 'load_bars_for_candidate', side_effect=offline_bars):
        code = saved_runs.run_saved(engine, 'backtest', folder, data)
    checked = engine.read_basket(folder/'basket.json')
    eligible = [c for c in checked if engine.candidate_is_autotrade_eligible(c)]
    engine.write_basket(output/'review_basket.json', checked)
    engine.write_basket(output/'eligible_demo_basket.json', eligible)
    result = dict(history_folder=str(folder), return_code=code, candidates=len(checked),
                  statuses=collections.Counter(c.get('backtest_status','') for c in checked),
                  strengths=collections.Counter(c.get('backtest_strength','') for c in checked),
                  eligible=len(eligible), note='No trading was enabled. Source Test was used in historical screening.')
    (output/'backtest_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
