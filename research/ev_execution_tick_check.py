"""Exact bid/ask postcheck on available frozen candidates; never selects them."""
from __future__ import annotations
import csv,json,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import ev_execution_engine as eng,ev_execution_study as study,alternative_pattern_search_v6 as stats
from research import tick_recheck_weekday as source
from bridge import mt5_time_pattern_bridge as bridge

ROOT=Path(r'C:\Users\User\source\repos\PairsAnalysisApplication\MainApplication\bin\Release\net8.0-windows\tick_store_v2')
START='2026-01-01';END='2026-08-21'


@lru_cache(maxsize=16)
def read(path):return source.read_ticks(Path(path))


def replay(t,hourly,financing=.03):
    first=stats.iso(t['entry_ms'])[:10];last=stats.iso(t['scheduled_end_ms'])[:10]
    result={'variant':t['variant'],'symbol':t['symbol'],'entry_ms':t['entry_ms'],'model_r':t['net_r'],
            'status':'unavailable','tick_r':None,'reason':''}
    if first<START or last>END:
        result['reason']='outside_archive_window';return result
    if t['is_limit']:
        result['reason']='limit_entry_needs_order_replay';return result
    parts=[read(str(path)) for _,path in source.indexed_files(ROOT,t['symbol'],first,last)]
    if not parts:
        result['reason']='no_files';return result
    times,bid,ask=[np.concatenate([p[i] for p in parts]) for i in range(3)]
    order=np.argsort(times,kind='stable');times,bid,ask=times[order],bid[order],ask[order]
    j=int(np.searchsorted(times,t['entry_ms']));end=int(np.searchsorted(times,t['scheduled_end_ms']))
    if j>=len(times) or end>=len(times) or times[j]-t['entry_ms']>60_000 or times[end]-t['scheduled_end_ms']>60_000:
        result['reason']='boundary_tick_missing_or_delayed';return result
    expected=hourly['time'][(hourly['time']>=t['entry_ms'])&(hourly['time']<t['scheduled_end_ms'])]//eng.HOUR
    actual=np.unique(times[j:end]//eng.HOUR)
    if not np.all(np.isin(expected,actual)):
        result['reason']='missing_H1_tick_coverage';return result
    side=t['side'];entry=float(ask[j] if side>0 else bid[j]);executable=bid if side>0 else ask
    stop=t['initial_stop'];target=t['target_price'];path=executable[j:end+1]
    # Frozen finalists have no trailing. Fail closed if that ever changes.
    if ':tr0:' not in t['variant']:
        result['reason']='trailing_not_supported';return result
    stops=np.flatnonzero(side*(path-stop)<=0)
    targets=np.flatnonzero(side*(path-target)>=0) if target is not None else np.asarray([],dtype=int)
    sl=int(stops[0]) if len(stops) else len(path)
    tp=int(targets[0]) if len(targets) else len(path)
    k=j+min(sl,tp,len(path)-1)
    reason='SL' if sl<=tp and sl<len(path) else 'TP' if tp<len(path) else 'TIME'
    price=float(executable[k])
    if reason=='TP':price=target # no optimistic limit price improvement
    fx=eng.quote_to_usd(t['symbol'],price)
    gross=side*(price-entry)*fx
    commission=7./100000
    slip=t['entry_price']*.2/10000*eng.quote_to_usd(t['symbol'],entry)
    carry=eng.notional_per_unit(t['symbol'],entry)*financing*(int(times[k])-int(times[j]))/(365*eng.DAY)
    net=gross-commission-slip-carry
    result.update(status='checked',reason=reason,tick_r=net/t['risk_unit_usd'],
                  tick_entry_price=entry,tick_exit_price=price,tick_entry_ms=int(times[j]),tick_exit_ms=int(times[k]),
                  entry_spread_bps=float((ask[j]-bid[j])/((ask[j]+bid[j])/2)*10000),
                  model_entry_price=t['entry_price'],model_exit_price=t['exit_price'],
                  delta_r=net/t['risk_unit_usd']-t['net_r'],ticks=int(end-j+1))
    return result


def main():
    paths=json.loads((study.OUT/'selected_paths.json').read_text(encoding='utf-8'))
    data={s:eng.arrays([b for b in bridge.read_mt5_cache(Path('x64/Release/data/mt5_cache'),s,'H1') if b['time']<eng.BOUNDS[-1]]) for s in eng.SYMBOLS}
    rows=[]
    for t in paths:
        if t['split']!=3:continue
        row=replay(t,data[t['symbol']]);rows.append(row)
        if row['status']=='checked':print(t['symbol'],stats.iso(t['entry_ms']),f"model={row['model_r']:+.3f}R tick={row['tick_r']:+.3f}R spread={row['entry_spread_bps']:.2f}bps",flush=True)
    stats.write_csv(study.OUT/'tick_check.csv',rows)
    summaries=[]
    for key in dict.fromkeys(t['variant'] for t in paths):
        all_rows=[r for r in rows if r['variant']==key];ok=[r for r in all_rows if r['status']=='checked']
        summaries.append({'variant':key,'oldtest_n':len(all_rows),'checked':len(ok),
                          'matched_model_mean_r':float(np.mean([r['model_r'] for r in ok])) if ok else None,
                          'tick_mean_r':float(np.mean([r['tick_r'] for r in ok])) if ok else None,
                          'mean_delta_r':float(np.mean([r['delta_r'] for r in ok])) if ok else None,
                          'mean_entry_spread_bps':float(np.mean([r['entry_spread_bps'] for r in ok])) if ok else None,
                          'reason_counts':{reason:sum(r['reason']==reason for r in all_rows if r['status']!='checked') for reason in sorted({r['reason'] for r in all_rows if r['status']!='checked'})}})
    stats.write_json(study.OUT/'tick_summary.json',{'archive_start':START,'archive_end':END,'selection_unchanged':True,'rows':summaries,
                                                   'note':'2026-only diagnostic; fixed reference bid stop/target, exact executable bid/ask, $7/lot plus .2bps slippage and3% financing reserve. Not a full tick portfolio or historical swap reconstruction.'})
    print('DONE tick postcheck',len(rows),flush=True)


if __name__=='__main__':main()
