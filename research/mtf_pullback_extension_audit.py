"""Audit later data and isolate overlap differences without changing frozen rules."""
import csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import mtf_pullback_extension as x


def main():
    rows=[];coverage=[]
    costs=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    for sym in x.r.s.SYMBOLS:
        old={b['time']:b for b in x.r.s.bridge.read_mt5_cache(Path('x64/Release/data/mt5_cache'),sym,'M15')}
        for day,path in x.indexed_files(x.TICKS,sym,'2026-07-06','2026-07-10'):
            times,bid,ask=x.read_ticks(path)
            for b in x.bars_from_ticks(times,bid):
                if b['time'] not in old:continue
                diff=max(abs(b[k]-old[b['time']][k]) for k in ('open','high','low','close'))/costs[sym]['tick_size']
                if diff>.00001:rows.append({'symbol':sym,'time':x.r.s.iso(b['time']),'difference_ticks':diff})
        bars=json.loads((x.OUT/(sym+'_new_M15.json')).read_text(encoding='utf-8'))
        expected=[int(t) for t in range(x.START,x.END,x.r.s.STEP) if x.r.engine.base.weekday(t)<5]
        assert [b['time'] for b in bars]==expected, sym
        assert all(b['low']<=min(b['open'],b['close'])<=max(b['open'],b['close'])<=b['high'] and b['volume']>0 for b in bars)
        coverage.append({'symbol':sym,'quarters':len(bars),'complete_weekday_grid':True})
    orders=json.loads((x.OUT/'orders.json').read_text(encoding='utf-8'))
    for row in orders:
        for scenario in ('base','stress'):
            t=row[scenario]
            assert row['setup_ready_raw']<=t['order_raw'] and x.START<=t['order_raw']<t['exit_raw']<=t['planned_raw']<x.END
            if row['context_close_raw'] is not None:assert row['context_close_raw']<=t['order_raw']
            if t['filled']:assert t['order_raw']<=t['fill_raw']<=t['exit_raw']
    x.r.s.write_csv(x.OUT/'overlap_differences.csv',rows)
    result={'status':'PASS','grid':coverage,'overlap_differences':rows,'orders_checked':len(orders),
            'note':'Complete observed bid quarter grid; not a guarantee every underlying quote was captured. Original cache is unchanged.'}
    x.r.s.write_json(x.OUT/'data_audit.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
