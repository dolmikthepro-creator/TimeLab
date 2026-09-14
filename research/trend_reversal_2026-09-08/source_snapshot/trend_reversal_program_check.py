"""Read-only check of the shipped app handler against all seven cached majors."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import trend_reversal_study as s
from bridge import mt5_time_pattern_bridge as bridge, trend_reversal_patterns as p


def main():
    settings=bridge.read_settings(Path('tests/fixtures/smoke_settings.json'))
    settings.update(analysis_mode='trend_reversal',timeframe='H1',local_horizon_min_bars=1,local_horizon_max_bars=3)
    bridge.SUPPRESS_PROGRESS=True; summaries=[]; rows=[]
    for symbol in s.SYMBOLS:
        bars=[b for b in bridge.read_mt5_cache(Path('x64/Release/data/mt5_cache'),symbol,'H1') if s.timestamp('2016-01-01')<=b['time']<s.END+s.DAY]
        found,message=bridge.analysis_function_for('trend_reversal')(symbol,'MT5 cache read-only','H1',bars,settings)
        assert found and all(r['analysis_mode']=='trend_reversal' and r['backtest_sl_atr']=='' and not bridge.candidate_is_autotrade_eligible(r) for r in found)
        assert any(r['direction']=='BOTH' for r in found)
        rows.extend(bridge.filter_display_rows(found,settings))
        summaries.append({'symbol':symbol,'rows':len(found),'summary':message})
        print(symbol,len(found),flush=True)
    for r in rows: r.pop('_curve_points',None)
    hashes={}
    for path in Path('bridge').glob('*.py'):
        shipped=Path('x64/Release/bridge')/path.name
        if path.name not in ('mt5_time_pattern_bridge.py','trend_reversal_patterns.py','flag_patterns.py'): continue
        hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        assert hashlib.sha256(shipped.read_bytes()).hexdigest()==hashes[path.name]
    s.write_csv(s.OUT/'program_rows.csv',rows)
    s.write_json(s.OUT/'program_check.json',{'status':'PASS','visible_rows':len(rows),'symbols':summaries,
        'shipped_hashes':hashes,'read_only_cache':True,'no_mt5_connection_or_orders':True,'detector':p.VERSION})


if __name__=='__main__': main()
