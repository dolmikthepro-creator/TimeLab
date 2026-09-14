"""Frozen M15/H1 architectures on a common M15 feed and three chronological stages."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,shutil,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import mtf_reversal_patterns as p, mt5_time_pattern_bridge as bridge, flag_patterns as common
from research import mtf_reversal_engine as engine
from research.trend_reversal_study import timestamp,iso,metrics
from research.institutional_flow_study import write_csv,write_json

OUT=Path('research/mtf_reversal_2026-09-08')
SYMBOLS=('EURUSD','GBPUSD','USDJPY','USDCHF','AUDUSD','NZDUSD','USDCAD'); FX6=SYMBOLS[:-1]
START=timestamp('2022-08-01'); MID=timestamp('2023-07-13'); VALID=timestamp('2024-07-13')
TEST=timestamp('2025-07-13'); END=timestamp('2026-07-13'); STEP=p.M15
CONFIGS=tuple(p.family(a,w,s,m) for a in p.ARCHITECTURES for w in p.WINDOWS for s in p.STRENGTHS for m in p.MODES)


def load():
    costs=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    data={};coverage=[]
    for symbol in SYMBOLS:
        path=Path('x64/Release/data/mt5_cache')/symbol/'M15.csv'
        bars=[b for b in bridge.read_mt5_cache(path.parent.parent,symbol,'M15') if b['time']<END]
        arrays=p.prepare(bars); events=p.events(arrays)
        data[symbol]={'a':arrays[15],'frames':arrays,'events':events,'cost':costs[symbol]}
        coverage.append({'symbol':symbol,'M15_bars':len(bars),'H1_bars':len(arrays[60]['time']),'H4_bars':len(arrays[240]['time']),
                         'first_broker':iso(bars[0]['time']),'last_broker':iso(bars[-1]['time']),
                         'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'signals':len(events)})
        print('LOADED',symbol,len(events),flush=True)
    return data,coverage


def simulate(data,start,end):
    out={key:[] for key in CONFIGS}; audit=defaultdict(int)
    for symbol,d in data.items():
        for event in d['events']:
            if not start<=event['entry_raw']<end: continue
            base,status=engine.execute(d['a'],event,symbol,d['cost'],0,end)
            audit[symbol+':'+status]+=1
            if base is None: continue
            stress,status=engine.execute(d['a'],event,symbol,d['cost'],0,end,True)
            assert stress is not None
            date=iso(base['entry_raw'])[:10]
            out[event['family']].append({'config':event['family'],'architecture':event['architecture'],'symbol':symbol,
                'trend_raw':event['setup_raw'],'trend_side':event['trend_side'],'context_close_raw':event['context_close_raw'],
                'setup_ready_raw':event['ready_raw'],'trigger_minutes':event['trigger_minutes'],'risk_atr':event['risk_atr'],
                'date':date,'month':date[:7],'year':int(date[:4]),'base':base,'stress':stress})
    return out,dict(audit)


def metric_row(key,rows): return {'config':key,'architecture':key.split(':')[0],**metrics(rows)}


def dev_rank(key,rows):
    r=metric_row(key,rows)
    halves=[metrics([t for t in rows if lo<=t['base']['entry_raw']<hi]) for lo,hi in ((START,MID),(MID,VALID))]
    r['enough']=r['n']>=150 and all(m['n']>=50 for m in halves)
    r['floor']=min(m['stress_r'] for m in halves) if all(m['n'] for m in halves) else -100.
    for i,m in enumerate(halves): r[f'half{i+1}_n']=m['n']; r[f'half{i+1}_stress']=m['stress_r']
    lopo=[metrics([t for t in rows if t['symbol']!=s])['stress_r'] for s in FX6]
    r['lopo_floor']=min(x for x in lopo if x is not None) if rows else None
    trim=sorted(rows,key=lambda t:t['base']['net_r'],reverse=True)[math.ceil(.05*len(rows)):]
    r['trimmed_stress']=metrics(trim)['stress_r']
    r['economic_gate']=bool(r['n']>=200 and all(m['n']>=70 and m['stress_r']>0 for m in halves) and r['ci_low']>0 and r['lopo_floor']>0 and r['trimmed_stress']>0)
    return r


def rank(r): return (r['enough'],r['floor'],r['stress_r'] if r['n'] else -100,r['n'])


def protocol():
    return {'version':1,'configs':CONFIGS,'spec':p.SPEC,'symbols':SYMBOLS,'dev_fx6_only':True,
        'periods':{'dev':'2022-08-01..2024-07-13','dev_halves':'split2023-07-13','validation':'2024-07-13..2025-07-13','test_year':'2025-07-13..2026-07-13'},
        'data':'All signal and execution frames from same M15 cache, only complete broker-aligned H1/H4 buckets. All architectures have same calendar periods. CAD not used for dev/validation architecture selection; only transferred last-year test. No current partial higher bar; close timestamp<=signalready, stale>one higherbar rejected.',
        'scales':'M15 24/48bars=6/12hours; H1 24/48bars=24/48hours. Same bar-count is not same economic horizon. H1 vs H1_to_M15 share EXACT H1 episode, frozen riskATR and 12hconfirmation deadline, isolate trigger timeframe. NativeM15 confirms within3h. H1/H4 context aligns proposed reversal TRADE with higher SMA20/50 slope5; no full-trend lookup into future.',
        'execution':'All paths evaluated on M15 at next M15open; no signalbar entry. Frozen riskATR20 before last setupbar, SL2ATR TP2R max12calendarh, flat22broker, entry02..21:45. Same cost assumptions1bpFX, .5bpRTslippage,7USDlotRT; stress3bps,1bps,14USD. No overnight positions. No exit/risk grid. Conservative SL on sameM15ambiguity, short triggersask, gapSLfirstworseopen, gapTP cappedtarget.',
        'selection':'120configs FX6 pooled onDev. Perarchitecture choose max(enoughN150 half50, minhalfstressEV, totalstressEV,N). Freeze6beforeValidation. DevgateN200 half70positive stress, positiveCIlo, positiveLOPOstress, removebest5%positive stress, conditionalmaxT120<.05. Validation requiresN60positivebase/stress andCIlo>0; select one architecture by(devgate&valgate,valenough,minvalidationhalfstress,valstress,N), tieskeepdeclaredorder. Freeze before finalyear. All history previously explored NOT independent confirmation.',
        'money':'1000USD, up to1% risk; .5%sensitivity; true stored minlotstep/contract, 10xentrygross,max3acceptedpositions,3xriskcap,2xnetUSDproxy. M15marked drawdown. Same-day closes allow predetermined midnight study boundaries without future-exit dropping. FX6portfolios per6architectures, winnerper7pairs andFX7transfer; no ranking by finalyearprofit.',
        'source_hashes':{Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (p,engine,common,bridge)},
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cost_sha256':hashlib.sha256(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_bytes()).hexdigest(),
        'sources':['https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesfrompos_py','https://www.mql5.com/en/docs/series/itime']}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--declare',action='store_true');args=ap.parse_args();OUT.mkdir(exist_ok=True)
    expected=json.loads(json.dumps(protocol()))
    if args.declare:
        if (OUT/'protocol.json').exists(): raise RuntimeError('Already declared')
        write_json(OUT/'protocol.json',expected);snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
        for path in [*Path('bridge').glob('*.py'),Path(engine.__file__),Path(__file__),Path('research/trend_reversal_study.py'),Path('research/institutional_flow_study.py')]: shutil.copy2(path,snap/path.name)
        print('DECLARED120');return
    if json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))!=expected: raise RuntimeError('Protocol changed')
    data,coverage=load();write_csv(OUT/'coverage.csv',coverage)
    dev_rows,dev_audit=simulate({k:data[k] for k in FX6},START,VALID)
    development=[dev_rank(k,rs) for k,rs in dev_rows.items()]
    months=[str(x) for x in np.arange(np.datetime64('2022-08'),np.datetime64('2024-08'),dtype='datetime64[M]')]
    matrix=np.zeros((len(months),len(CONFIGS)))
    for j,key in enumerate(CONFIGS):
        for r in dev_rows[key]: matrix[months.index(r['month']),j]+=r['stress']['net_r']
        norm=np.linalg.norm(matrix[:,j]);matrix[:,j]/=norm if norm else 1.
    sims=np.random.default_rng(1809).choice([-1.,1.],(4000,len(months)))@matrix
    for j,r in enumerate(development):
        r['conditional_maxT_p']=float((1+sum(sims.max(axis=1)>=matrix[:,j].sum()))/4001)
        r['dev_gate']=bool(r['economic_gate'] and r['conditional_maxT_p']<.05)
    selected={arch:max([r for r in development if r['architecture']==arch],key=rank)['config'] for arch in p.ARCHITECTURES}
    write_csv(OUT/'development.csv',sorted(development,key=rank,reverse=True))
    write_json(OUT/'development_selection.json',{'selected':selected,'uses_validation_or_test':False,'dev_pass':sum(r['dev_gate'] for r in development)})
    print('DEV_SELECTED',selected,flush=True)
    val_rows,val_audit=simulate({k:data[k] for k in FX6},VALID,TEST); validation=[]
    for arch,key in selected.items():
        r=metric_row(key,val_rows[key]); dev=next(d for d in development if d['config']==key)
        halves=[metrics([t for t in val_rows[key] if lo<=t['base']['entry_raw']<hi]) for lo,hi in ((VALID,timestamp('2025-01-13')),(timestamp('2025-01-13'),TEST))]
        r['floor']=min(x['stress_r'] for x in halves) if all(x['n'] for x in halves) else -100.
        r['enough']=r['n']>=60;r['dev_gate']=dev['dev_gate']
        r['val_gate']=bool(r['enough'] and r['stress_r']>0 and r['ci_low']>0)
        r['both_gates']=r['dev_gate'] and r['val_gate'];validation.append(r)
    winner=max(validation,key=lambda r:(r['both_gates'],r['enough'],r['floor'],r['stress_r'] if r['n'] else -100,r['n']))
    write_csv(OUT/'validation_selection.csv',validation)
    write_json(OUT/'final_selection.json',{'winner':winner['config'],'architecture':winner['architecture'],'gates_passed':winner['both_gates'],'selected_before_test':True,'status':'research_only'})
    print('WINNER_FROZEN',winner['config'],'gates',winner['both_gates'],flush=True)
    test_rows,test_audit=simulate(data,TEST,END)
    all_stage=[];pair_metrics=[];sides=[]
    for name,collection in (('Dev',dev_rows),('Validation',val_rows),('TestYear',test_rows)):
        for key,rs in collection.items():
            pooled=[r for r in rs if r['symbol'] in FX6]
            all_stage.append({'period':name,**metric_row(key,pooled)})
            if key not in selected.values():continue
            for symbol in SYMBOLS:
                pair_metrics.append({'period':name,'symbol':symbol,**metric_row(key,[r for r in rs if r['symbol']==symbol])})
            for side in (1,-1): sides.append({'period':name,'trend_side':side,**metric_row(key,[r for r in pooled if r['trend_side']==side])})
    write_csv(OUT/'all_stages.csv',all_stage);write_csv(OUT/'pairs.csv',pair_metrics);write_csv(OUT/'sides.csv',sides)
    write_json(OUT/'selected_test_trades.json',[r for key in selected.values() for r in test_rows[key]])
    write_json(OUT/'test_trades_all.json',[r for rs in test_rows.values() for r in rs])
    write_json(OUT/'execution_audit.json',{'Dev':dev_audit,'Validation':val_audit,'TestYear':test_audit})
    money=[]
    cases=[(arch,selected[arch],FX6) for arch in p.ARCHITECTURES]+[(sym,winner['config'],(sym,)) for sym in SYMBOLS]+[('WINNER_FX7',winner['config'],SYMBOLS)]
    for name,key,syms in cases:
        rs=[r for r in test_rows[key] if r['symbol'] in syms]
        for risk in (.005,.01):
            for stress in (False,True):
                m,trades,curve=engine.portfolio(rs,data,TEST,END,risk,stress);m.update(name=name,config=key);money.append(m)
                stem=f'{name}_risk{risk*100:g}'+('_stress' if stress else '')
                write_csv(OUT/(stem+'_trades.csv'),trades);write_csv(OUT/(stem+'_equity.csv'),curve)
        print('MONEY',name,money[-2]['ending_usd'],money[-1]['ending_usd'],flush=True)
    write_json(OUT/'money.json',money)
    write_json(OUT/'completion.json',{'configs':120,'architectures':6,'cash_cases':len(money),'dev_pass':sum(r['dev_gate'] for r in development),'winner_gate':winner['both_gates'],'research_complete':True})


if __name__=='__main__':main()
