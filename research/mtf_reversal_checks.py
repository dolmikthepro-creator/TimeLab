"""Execution validation and fixed-rule timeframe ablations; never select on final year."""
from __future__ import annotations
import csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import mtf_reversal_study as s,mtf_reversal_engine as engine,extreme_move_tick_check as tick
from research.institutional_flow_study import TICKS
from research.tick_recheck_weekday import indexed_files,read_ticks


def main():
    selected=json.loads((s.OUT/'development_selection.json').read_text(encoding='utf-8'))['selected']
    benchmark={a:s.p.family(a,24,'medium','structure') for a in s.p.ARCHITECTURES}
    expected={'source_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'tick_helper_hash':hashlib.sha256(Path(tick.__file__).read_bytes()).hexdigest(),
              'selected':selected,'fixed_rule_benchmark':benchmark,
              'benchmark_reason':'Previous-task USDCHF/EURUSD H1 24bar medium structure is transferred to all6 architectures with same rule. Declared after primary study, no finalyear ranking. M15 clock horizon differs; H1 vs H1_to_M15 is the same setup and frozen stop.',
              'tick_window':'2026-04-01..2026-07-10 all7pairs. First quote scheduled+1sec and+5min, actual bidask, stress3xspread. Individual riskunit paths, not tickcapital portfolios.',
              'test_hash':hashlib.sha256((s.OUT/'test_trades_all.json').read_bytes()).hexdigest()}
    path=s.OUT/'checks_protocol.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=expected:raise RuntimeError('Checks protocol changed')
    else:s.write_json(path,expected)
    rows=json.loads((s.OUT/'test_trades_all.json').read_text(encoding='utf-8'));data,_=s.load()
    reference=[];cash=[];pairs=[]
    for a,key in benchmark.items():
        rs=[r for r in rows if r['config']==key];fx=[r for r in rs if r['symbol'] in s.FX6]
        reference.append(s.metric_row(key,fx))
        for sym in s.SYMBOLS:pairs.append({'symbol':sym,**s.metric_row(key,[r for r in rs if r['symbol']==sym])})
        for name,subset in ((a,fx),(a+'_USDCHF',[r for r in rs if r['symbol']=='USDCHF']),(a+'_EURUSD',[r for r in rs if r['symbol']=='EURUSD'])):
            for stress in (False,True):
                m,trades,curve=engine.portfolio(subset,data,s.TEST,s.END,.01,stress);m.update(name=name,config=key);cash.append(m)
                stem='reference_'+name+('_stress' if stress else '')
                s.write_csv(s.OUT/(stem+'_trades.csv'),trades);s.write_csv(s.OUT/(stem+'_equity.csv'),curve)
        print('REFERENCE',a,s.metric_row(key,fx),flush=True)
    s.write_csv(s.OUT/'reference_metrics.csv',reference);s.write_csv(s.OUT/'reference_pairs.csv',pairs);s.write_json(s.OUT/'reference_money.json',cash)
    # Matched episode comparison: no entry=0R, not removal of inconvenient baseline trades.
    paired=[]
    for baseline,variant in (('M15','M15_H1'),('H1','H1_H4'),('H1','H1_to_M15'),('H1_to_M15','H1_to_M15_H4')):
        left={(r['symbol'],r['trend_raw']):r for r in rows if r['config']==benchmark[baseline] and r['symbol'] in s.FX6}
        right={(r['symbol'],r['trend_raw']):r for r in rows if r['config']==benchmark[variant] and r['symbol'] in s.FX6}
        union=sorted(left.keys()|right.keys());groups=defaultdict(list)
        for k in union:
            anchor=left.get(k,right.get(k));delta=right[k]['stress']['net_r'] if k in right else 0.
            delta-=left[k]['stress']['net_r'] if k in left else 0.
            groups[anchor['month']].append(delta)
        a=np.array([[sum(v),len(v)] for v in groups.values()])
        if len(a):
            ix=np.random.default_rng(8081).integers(0,len(a),(3000,len(a)));b=a[ix].sum(axis=1);v=b[:,0]/b[:,1]
            lo,hi=np.quantile(v,[.025,.975]);mean=a[:,0].sum()/a[:,1].sum()
        else:mean=lo=hi=None
        paired.append({'baseline':baseline,'variant':variant,'union_episodes':len(union),'both':len(left.keys()&right.keys()),
                       'baseline_only':len(left.keys()-right.keys()),'variant_only':len(right.keys()-left.keys()),
                       'delta_stress_r_per_union_episode':mean,'ci_low':lo,'ci_high':hi})
    s.write_csv(s.OUT/'paired_ablation.csv',paired)
    eligible=set(selected.values())|set(benchmark.values());groups=defaultdict(list)
    for r in rows:
        if r['config'] in eligible and '2026-04-01'<=r['date']<'2026-07-11':
            assert r['base']['target_r']==2 and r['base']['carry_usd_per_lot']==0
            groups[r['symbol'],r['date']].append(r)
    files={sym:dict(indexed_files(TICKS,sym,'2026-04-01','2026-07-10')) for sym in s.SYMBOLS}
    ticks=[];audit=defaultdict(int);provenance=[]
    for (symbol,day),group in sorted(groups.items()):
        if day not in files[symbol]:audit[symbol+':missing_file']+=len(group);continue
        path=files[symbol][day];times,bid,ask=read_ticks(path)
        provenance.append({'symbol':symbol,'date':day,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()})
        for r in group:
            for delay in (0,299000):
                delayed={**r,'base':{**r['base'],'entry_raw':r['base']['entry_raw']+delay},'stress':{**r['stress'],'entry_raw':r['stress']['entry_raw']+delay}}
                base=tick.replay(times,bid,ask,delayed,data[symbol]['cost']['contract_size'])
                stress=tick.replay(times,bid,ask,delayed,data[symbol]['cost']['contract_size'],True)
                if base is None or stress is None:audit[symbol+':stale_boundary']+=1;continue
                ticks.append({'config':r['config'],'symbol':symbol,'date':day,'month':day[:7],'delay_seconds':1 if delay==0 else 300,
                              'base':base,'stress':stress,'bar_r':r['base']['net_r']})
    metrics=[]
    for key in sorted(eligible):
        for symbol in ('FX6',*s.SYMBOLS):
            for delay in (1,300):
                rs=[r for r in ticks if r['config']==key and r['delay_seconds']==delay and (r['symbol'] in s.FX6 if symbol=='FX6' else r['symbol']==symbol)]
                metrics.append({'config':key,'symbol':symbol,'delay_seconds':delay,**s.metrics(rs),'matched_bar_r':float(np.mean([r['bar_r'] for r in rs])) if rs else None})
    s.write_csv(s.OUT/'tick_metrics.csv',metrics);s.write_json(s.OUT/'tick_paths.json',ticks);s.write_json(s.OUT/'tick_audit.json',dict(audit));s.write_csv(s.OUT/'tick_provenance.csv',provenance)
    count=0
    for name,collection in (('main',json.loads((s.OUT/'money.json').read_text(encoding='utf-8'))),('reference',cash)):
        for m in collection:
            stem=(m['name']+f"_risk{m['risk_pct']:g}" if name=='main' else 'reference_'+m['name'])+('_stress' if m['stress'] else '')
            trades=list(csv.DictReader((s.OUT/(stem+'_trades.csv')).open(encoding='utf-8-sig')))
            curve=list(csv.DictReader((s.OUT/(stem+'_equity.csv')).open(encoding='utf-8-sig')))
            assert abs(sum(float(r['pnl_usd']) for r in trades)-m['profit_usd'])<1e-7
            assert abs(float(curve[-1]['equity_usd'])-m['ending_usd'])<1e-7
            for t in trades:assert float(t['risk_usd'])<=float(t['equity_at_entry'])*m['risk_pct']/100+1e-8
            count+=1
    for r in rows:
        for key in ('base','stress'):
            t=r[key];assert r['setup_ready_raw']<=t['entry_raw']<t['exit_raw']<=t['planned_raw']<s.END
            assert t['signal_raw']+s.STEP==t['entry_raw']
            if r['context_close_raw'] is not None:assert r['context_close_raw']<=t['entry_raw']
    s.write_json(s.OUT/'checks.json',{'cash_cases':count,'raw_final_year':len(rows),'tick_paths':len(ticks),'tick_audit':dict(audit),'all_checks':'PASS'})


if __name__=='__main__':main()
