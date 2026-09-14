"""Replay all three dev-selected extreme-entry candidates against bid/ask ticks."""
from __future__ import annotations
import hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import extreme_move_study as e
from research.institutional_flow_study import TICKS
from research.tick_recheck_weekday import indexed_files,read_ticks


def replay(times,bid,ask,row,contract,stress=False):
    raw=row['stress' if stress else 'base'];side=raw['side']
    start=raw['entry_raw']+1000;end=raw['planned_raw']+1000
    i=int(np.searchsorted(times,start));j=int(np.searchsorted(times,end))
    if i>=len(times) or j>=len(times) or times[i]-start>60000 or times[j]-end>60000:return None
    mid=(bid+ask)/2;half=(ask-bid)/2*(3 if stress else 1)
    bids=mid-half;asks=mid+half
    slip=mid[i]*(1 if stress else .5)/20000;commission=14 if stress else 7
    entry=(asks[i] if side>0 else bids[i])+side*slip
    stop=entry-side*raw['distance'];target=entry+side*raw['distance']*(3 if row['config'].endswith('exit1') else 2)
    market=bids if side>0 else asks
    stop_hits=np.flatnonzero(side*(market[i:j]-stop)<=0)
    target_hits=np.flatnonzero(side*(market[i:j]-target)>=0)
    a=i+int(stop_hits[0]) if len(stop_hits) else j+1
    b=i+int(target_hits[0]) if len(target_hits) else j+1
    leave=j;reason='TIME';fill=market[j]
    if a<=b and a<j:leave=a;reason='SL';fill=market[a]
    elif b<j:leave=b;reason='TP';fill=target
    fill-=side*slip
    quote=side*(fill-entry)*contract
    conversion=e.conversion(row['symbol'],asks[leave] if quote>=0 else bids[leave])
    pnl=quote*conversion-commission
    risk=(raw['distance']+slip)*contract*e.conversion(row['symbol'],bid[i])+commission
    nom=e.notional(row['symbol'],bid[i],contract)
    return {'entry_raw':int(times[i]),'exit_raw':int(times[leave]),'entry_fill':float(entry),'exit_fill':float(fill),
            'reason':reason,'net_r':float(pnl/risk),'net_bps':float(pnl/nom*10000),'pnl_per_lot':float(pnl),
            'entry_spread_bps':float((ask[i]-bid[i])/mid[i]*10000),'ticks':int(leave-i+1)}


def main():
    selected=json.loads((e.OUT/'selection.json').read_text())['selected']
    expected={'selection':selected,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'window':'2026-04-01..2026-08-21 common FX/gold. Same causal H1 signal, first quote scheduled+1sec, actual bid/ask, SLgap at first quote, TP capped at target; 3xspread stress; no reoptimization.',
              'bars_sha256':hashlib.sha256((e.OUT/'all_trades.json').read_bytes()).hexdigest()}
    protocol=e.OUT/'tick_protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text())!=expected:raise RuntimeError('Tick protocol changed')
    else:e.write_json(protocol,expected)
    rows=json.loads((e.OUT/'all_trades.json').read_text());costs=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    groups=defaultdict(list)
    for r in rows:
        if r['config'] in selected and '2026-04-01'<=r['date']<'2026-08-21':groups[r['symbol'],r['date']].append(r)
    files={s:dict(indexed_files(TICKS,s,'2026-04-01','2026-08-20')) for s in e.SYMBOLS}
    results=[];audit=defaultdict(int)
    for (symbol,day),group in sorted(groups.items()):
        if day not in files[symbol]:audit['missing_file']+=len(group);continue
        times,bid,ask=read_ticks(files[symbol][day])
        for r in group:
            base=replay(times,bid,ask,r,costs[symbol]['contract_size'])
            stress=replay(times,bid,ask,r,costs[symbol]['contract_size'],True)
            if base is None or stress is None:audit['stale_boundary']+=1;continue
            results.append({'config':r['config'],'symbol':symbol,'date':day,'month':day[:7],'shock_side':r['shock_side'],
                            'base':base,'stress':stress,'bar_base_r':r['base']['net_r'],'bar_stress_r':r['stress']['net_r']})
    summaries=[]
    for key in selected:
        rs=[r for r in results if r['config']==key]
        s={'config':key,**e.metrics(rs),'matched_bar_r':float(np.mean([r['bar_base_r'] for r in rs])) if rs else None,
           'mean_entry_spread_bps':float(np.mean([r['base']['entry_spread_bps'] for r in rs])) if rs else None}
        summaries.append(s);print(s)
    e.write_json(e.OUT/'tick_trades.json',results);e.write_csv(e.OUT/'tick_summary.csv',summaries);e.write_json(e.OUT/'tick_audit.json',dict(audit))


if __name__=='__main__':main()
