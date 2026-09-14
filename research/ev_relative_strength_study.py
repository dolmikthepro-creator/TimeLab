"""Eight predeclared cross-currency signal variants; separate from candle search."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
from dataclasses import asdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import ev_reliability_engine as e,ev_reliability_study as base,ev_execution_engine as old,alternative_pattern_search_v6 as io

OUT=Path('research/ev_relative_strength_2026-09-06')
CONFIGS=tuple(e.Config(f'relative_{mode}_{lookback}',1,exit_style,'fx') for mode in ('momentum','reversal') for lookback in (24,120) for exit_style in (0,1))


def protocol():
    return {'version':'relative_v1','configs':[asdict(c) for c in CONFIGS],
            'source_sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'base_protocol_sha':hashlib.sha256((base.OUT/'protocol.json').read_bytes()).hexdigest(),
            'engine_sha':hashlib.sha256(Path(e.__file__).read_bytes()).hexdigest(),
            'method':'At12:00 archive time, synchronize six FX majors using only preceding completed H1 bar; currency/USD strength = signed logreturn over24or120 observed H1 bars / ATR20 relative to close. USD-base quotes inverted in direction. Require strongest-minus-weakest score>=2. Momentum buys strongest foreign currency and sells weakest; reversal does opposite. Two simultaneous individual signals, per-symbol stops/targets; lot/cap skips can leave one leg. NOT market-neutral or atomic pair arbitrage. Unexpected gaps inside lookback rejected. Eight fixed variants, select2 distinct family strings on2018..2023 reliability rank before2024+ read.',
            'execution':base.protocol()['execution'],'money':base.protocol()['money'],
            'inference':'Additional batch after72 negative candle configurations. Total80 unique specifications. New-candidate monthly sign-flip rawp*80 capped1 as conservative multiplicity diagnostic, not correction of all historical adaptive decisions. Reliability gates from base study; no independent confirmation claim.',
            'goal':base.protocol()['goal'],'risks':base.RISKS,
            'controls':'Reprice the four already frozen old D1 candidates with NEW cost floors and $1000 lot rounding. They are controls and not new independent discoveries.'}


def install_events(data):
    shared=data[e.FX[0]]['h1']['time']
    for symbol in e.FX[1:]:shared=np.intersect1d(shared,data[symbol]['h1']['time'])
    entries=shared[(shared//e.HOUR%24==12)&(shared>=e.BOUNDS[0])&(shared<e.BOUNDS[-1])]
    for symbol in e.FX:
        for c in CONFIGS:data[symbol]['events'][1][c.family]=[]
    for tm in entries:
        indices={s:int(np.searchsorted(data[s]['h1']['time'],tm))-1 for s in e.FX}
        if any(i<120 or data[s]['h1']['time'][i]+e.HOUR!=tm for s,i in indices.items()):continue
        for lookback in (24,120):
            scores={};valid=True
            for s,i in indices.items():
                a=data[s]['h1'];atr=a['atr'][i]
                if not np.isfinite(atr) or atr<=0 or data[s]['bad'][i]!=data[s]['bad'][i-lookback]:valid=False;break
                quote_sign=-1 if s.startswith('USD') else 1
                scores[s]=quote_sign*np.log(a['close'][i]/a['close'][i-lookback])/(atr/a['close'][i])
            if not valid:continue
            ranked=sorted(scores,key=lambda s:(scores[s],s));weak,strong=ranked[0],ranked[-1]
            if scores[strong]-scores[weak]<2.:continue
            for mode in ('momentum','reversal'):
                family=f'relative_{mode}_{lookback}';mult=1 if mode=='momentum' else -1
                for symbol,currency_side in ((strong,mult),(weak,-mult)):
                    i=indices[symbol];a=data[symbol]['h1'];side=currency_side*(-1 if symbol.startswith('USD') else 1)
                    data[symbol]['events'][1][family].append({'signal_ms':int(a['time'][i]),'available_ms':int(tm),'side':side,
                                                           'atr':float(a['atr'][i]),'atr_ratio':1.,'trend_aligned':True,
                                                           'strength_score':float(scores[symbol])})


def corrected_p(trades):
    months=io.month_axis('2018-01','2024-01');look={m:i for i,m in enumerate(months)};sums=np.zeros(len(months))
    for t in trades:sums[look[t['month']]]+=t['stress_r']
    draws=np.random.default_rng(2609068).choice([-1.,1.],(4000,len(months)))@sums
    raw=float((1+np.sum(draws>=sums.sum()))/4001)
    return raw,min(1.,raw*80)


def main():
    p=argparse.ArgumentParser();p.add_argument('--declare',action='store_true');args=p.parse_args();OUT.mkdir(exist_ok=True)
    expected=io.clean_json(protocol())
    if args.declare:
        if (OUT/'protocol.json').exists():raise RuntimeError('Already declared')
        io.write_json(OUT/'protocol.json',expected);print('Declared8 relative-strength variants');return
    if json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))!=expected:raise RuntimeError('Protocol changed')
    data,coverage=base.load_data();install_events(data);io.write_csv(OUT/'coverage.csv',coverage)
    rows=[];outcomes={};configs={c.key:c for c in CONFIGS}
    for c in CONFIGS:
        ts,audit=e.simulate(data,c);outcomes[c.key]=ts;r=base.development(c,ts)
        r['raw_p'],r['bonferroni80_p']=corrected_p(ts);r['development_confirmed']=bool(r['reliability_gate'] and r['bonferroni80_p']<.05)
        rows.append(r);print('DEV',c.key,r['n'],r['stress_ev_r'],r['reliability_gate'],flush=True)
    selected=[];families=set()
    for r in sorted(rows,key=base.rank,reverse=True):
        if r['family'] in families:continue
        selected.append(r['variant']);families.add(r['family'])
        if len(selected)==2:break
    io.write_csv(OUT/'development.csv',sorted(rows,key=base.rank,reverse=True))
    io.write_json(OUT/'selection.json',{'keys':selected,'selected':[asdict(configs[k]) for k in selected],
                                     'raw_reliable':sum(r['reliability_gate'] for r in rows),'development_confirmed':sum(r['development_confirmed'] for r in rows),
                                     'uses_test_for_selection':False,'status':'research_only'})
    money=[];metrics=[];all_trades=[]
    for index,key in enumerate(selected,1):
        full,_=e.simulate(data,configs[key],True);all_trades.extend(full)
        for name,split in [('Train',0),('Validation',1),('Calibration',2),('OldTest',3)]:
            ts=[t for t in full if t['split']==split];lo,hi=old.month_ci(ts)
            metrics.append({'variant':key,'period':name,**old.metrics(ts),'stress_ev_r':old.metrics(ts,'stress_r')['ev_r'],'stress_ci_low':lo,'stress_ci_high':hi})
        for risk in base.RISKS:
            for stress in (False,True):
                stem=f'relative_{index}_risk{risk*100:g}'+('_stress' if stress else '')
                s,ts,curve=e.portfolio(full,data,base.LAST_YEAR_START,e.BOUNDS[-1],risk_pct=risk,stress=stress)
                money.append({'variant':key,'artifact':stem,**s});io.write_csv(OUT/(stem+'_trades.csv'),ts);io.write_csv(OUT/(stem+'_equity.csv'),curve)
    # Existing controls, repriced without changing their already frozen entry/exit paths.
    original=json.loads(Path('research/ev_execution_2026-09-06/selected_paths.json').read_text(encoding='utf-8'))
    keys=list(dict.fromkeys(t['variant'] for t in original));controls=[]
    for index,key in enumerate(keys,1):
        paths=[]
        for source in original:
            if source['variant']!=key or source['split']!=3 or source['exit_ms']>e.BOUNDS[-1]:continue
            t={k:v for k,v in source.items() if not k.startswith('_')};cost=data[t['symbol']]['cost']
            t['risk_unit_usd']=t['stop_distance']*old.quote_to_usd(t['symbol'],t['entry_price'])+e.friction_per_unit(t['symbol'],t['entry_price'],t['entry_ms'],t['entry_ms'],cost)
            t['net_r']=e.net_unit(t,t['exit_price'],t['exit_ms'],cost)/t['risk_unit_usd']
            t['stress_r']=e.net_unit(t,t['exit_price'],t['exit_ms'],cost,True)/t['risk_unit_usd'];paths.append(t)
        for risk in base.RISKS:
            for stress in (False,True):
                stem=f'old_{index}_risk{risk*100:g}'+('_stress' if stress else '')
                s,ts,curve=e.portfolio(paths,data,base.LAST_YEAR_START,e.BOUNDS[-1],risk_pct=risk,stress=stress)
                controls.append({'variant':key,'artifact':stem,**s});io.write_csv(OUT/(stem+'_trades.csv'),ts);io.write_csv(OUT/(stem+'_equity.csv'),curve)
    io.write_csv(OUT/'selected_metrics.csv',metrics);io.write_json(OUT/'selected_trades.json',all_trades)
    io.write_json(OUT/'latest_year_portfolios.json',money);io.write_json(OUT/'old_controls.json',controls)
    io.write_json(OUT/'completion.json',{'status':'complete','variants':8,'raw_reliable':sum(r['reliability_gate'] for r in rows),
                                       'latest_year':money,'controls':controls});print('DONE RELATIVE',flush=True)


if __name__=='__main__':main()
