"""Locked rules on additional M15 history reconstructed from later bid/ask archives."""
import csv,hashlib,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import mtf_pullback_study as r,mtf_pullback_checks as check
from research.institutional_flow_study import TICKS
from research.tick_recheck_weekday import indexed_files,read_ticks

OUT=r.OUT/'additional_2026-07-13_to_08-21'
START=r.s.END;END=r.s.timestamp('2026-08-21')
KEYS=('relaxed_limit50:24:medium:two_closes','relaxed_limit25:24:medium:two_closes','relaxed_market:24:medium:two_closes')


def bars_from_ticks(times,bid):
    if not len(times):return []
    bucket=times//r.s.STEP*r.s.STEP;starts=np.flatnonzero(np.r_[True,bucket[1:]!=bucket[:-1]])
    ends=np.r_[starts[1:]-1,len(times)-1];high=np.maximum.reduceat(bid,starts);low=np.minimum.reduceat(bid,starts)
    return [{'time':int(bucket[i]),'open':float(bid[i]),'high':float(h),'low':float(l),'close':float(bid[j]),'volume':int(j-i+1)} for i,j,h,l in zip(starts,ends,high,low)]


def main():
    OUT.mkdir(exist_ok=True)
    expected={'version':1,'declared':'2026-09-09','configs':KEYS,
        'new_dates':'2026-07-13..2026-08-21 (39 calendar days). Additional dates for locked MTF rules, but underlying market has appeared in previous unrelated studies; not independently untouched data.',
        'method':'Build M15 bidOHLC from complete indexed daily tick archives; overlapJul6-10 checked against oldM15. Never modify originalcache. Before new outcomes: locked .5ATR winner, .25ATR descriptive candidate andmarketcontrol; sameH4relaxed andcostguard, no reranking. Separate1000USD account pergroup/pair, not annualized. Replay actualbidask after each causal signal.',
        'source_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'parent_protocol_hash':hashlib.sha256((r.OUT/'protocol.json').read_bytes()).hexdigest()}
    protocol=OUT/'protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf-8'))!=json.loads(json.dumps(expected)):raise RuntimeError('Extension protocol changed')
    else:r.s.write_json(protocol,expected)
    costs=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    data={};provenance=[];coverage=[];files={}
    for sym in r.s.SYMBOLS:
        files[sym]=dict(indexed_files(TICKS,sym,'2026-07-06','2026-08-20'))
        prior=[b for b in r.s.bridge.read_mt5_cache(Path('x64/Release/data/mt5_cache'),sym,'M15') if b['time']<START]
        old={b['time']:b for b in prior};new=[];diffs=[]
        for day,path in sorted(files[sym].items()):
            times,bid,ask=read_ticks(path);bars=bars_from_ticks(times,bid)
            provenance.append({'symbol':sym,'date':day,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()})
            for b in bars:
                if START<=b['time']<END:new.append(b)
                elif b['time'] in old:diffs.append(max(abs(b[k]-old[b['time']][k]) for k in ('open','high','low','close'))/costs[sym]['tick_size'])
        if not new:raise RuntimeError('No new bars: '+sym)
        new=sorted({b['time']:b for b in new}.values(),key=lambda b:b['time']);r.s.write_json(OUT/(sym+'_new_M15.json'),new)
        frames=r.s.p.prepare(prior+new);data[sym]={'a':frames[15],'frames':frames,'events':r.s.p.events(frames),'cost':costs[sym]}
        coverage.append({'symbol':sym,'new_bars':len(new),'first':r.s.iso(new[0]['time']),'last':r.s.iso(new[-1]['time']),
                         'overlap_bars':len(diffs),'overlap_max_ticks':max(diffs) if diffs else None,'overlap_p99_ticks':float(np.quantile(diffs,.99)) if diffs else None})
        print('EXTENDED',sym,len(new),'overlap max ticks',max(diffs) if diffs else None,flush=True)
    r.s.write_csv(OUT/'coverage.csv',coverage);r.s.write_csv(OUT/'provenance.csv',provenance)
    # Stop if overlapping OHLC feed discrepancy exceeds 2 minimum quote ticks at 99%.
    if any(x['overlap_p99_ticks'] is None or x['overlap_p99_ticks']>2.000001 for x in coverage):raise RuntimeError('Overlap feed mismatch; inspect before interpreting results')
    allrows,audit=r.simulate(data,START,END);rows=[x for k in KEYS for x in allrows[k]]
    r.s.write_json(OUT/'orders.json',rows);r.s.write_json(OUT/'execution_audit.json',audit)
    money=[];metrics=[]
    for key in KEYS:
        for sym in ('FX6',*r.s.SYMBOLS):
            subset=[x for x in rows if x['config']==key and (x['symbol'] in r.s.FX6 if sym=='FX6' else x['symbol']==sym)]
            metrics.append({'symbol':sym,**r.metric(key,subset)})
            for stress in (False,True):
                m,orders,curve=r.engine.portfolio(subset,data,START,END,.01,stress);m.update(name=sym,config=key);money.append(m)
                stem=key.split(':')[0]+'_'+sym+('_stress' if stress else '')
                r.s.write_csv(OUT/(stem+'_orders.csv'),orders);r.s.write_csv(OUT/(stem+'_equity.csv'),curve)
                assert abs(sum(x['pnl_usd'] for x in orders)-m['profit_usd'])<1e-7
                assert abs(curve[-1]['equity_usd']-m['ending_usd'])<1e-7
        print('EXTENSION',key,metrics[-8],flush=True)
    r.s.write_json(OUT/'money.json',money);r.s.write_csv(OUT/'metrics.csv',metrics)
    grouped=defaultdict(list)
    for row in rows:grouped[row['symbol'],row['date']].append(row)
    paths=[];tickaudit=defaultdict(int)
    for (sym,day),group in grouped.items():
        if day not in files[sym]:tickaudit['missing_day']+=len(group);continue
        times,bid,ask=read_ticks(files[sym][day])
        for row in group:
            base=check.replay(times,bid,ask,row,costs[sym]['contract_size'])
            stress=check.replay(times,bid,ask,row,costs[sym]['contract_size'],True)
            if base is None or stress is None:tickaudit['stale_boundary']+=1;continue
            paths.append({'config':row['config'],'symbol':sym,'date':day,'month':day[:7],'base':base,'stress':stress})
    tm=[]
    for key in KEYS:
        for sym in ('FX6',*r.s.SYMBOLS):
            rs=[x for x in paths if x['config']==key and (x['symbol'] in r.s.FX6 if sym=='FX6' else x['symbol']==sym)]
            tm.append({'symbol':sym,**r.metric(key,rs)})
    r.s.write_csv(OUT/'tick_metrics.csv',tm);r.s.write_json(OUT/'tick_paths.json',paths)
    r.s.write_json(OUT/'checks.json',{'cash_cases':len(money),'orders':len(rows),'tick_paths':len(paths),'tick_audit':dict(tickaudit),'status':'PASS'})


if __name__=='__main__':main()
