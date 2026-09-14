"""Forty declared variants, pair-specific development selection and reversal controls."""
from __future__ import annotations
import argparse, hashlib, json, math, sys, shutil
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as bridge, flag_patterns as common, trend_reversal_patterns as detector
from research import trend_reversal_engine as engine
from research.institutional_flow_study import write_csv, write_json

OUT=Path('research/trend_reversal_2026-09-08')
SYMBOLS=('EURUSD','GBPUSD','USDJPY','USDCHF','AUDUSD','NZDUSD','USDCAD')
HOUR=engine.HOUR; DAY=engine.DAY
def timestamp(s): return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()*1000)
def iso(t): return datetime.fromtimestamp(t/1000,timezone.utc).isoformat()[:19]
START=timestamp('2018-01-01'); LATE=timestamp('2024-01-01'); END=timestamp('2026-08-21'); YEAR_START=timestamp('2025-08-21')


@dataclass(frozen=True)
class Config:
    window:int
    strength:str
    mode:str
    exit_style:int
    @property
    def key(self): return f'H{self.window}:{self.strength}:{self.mode}:exit{self.exit_style}'


CONFIGS=tuple(Config(w,s,m,x) for w in detector.WINDOWS for s in detector.STRENGTHS for m in detector.MODES for x in (0,1))


def load():
    costs=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    data={}; coverage=[]
    for symbol in SYMBOLS:
        path=Path('x64/Release/data/mt5_cache')/symbol/'H1.csv'
        bars=[b for b in bridge.read_mt5_cache(path.parent.parent,symbol,'H1') if timestamp('2016-01-01')<=b['time']<END+DAY]
        a=common.arrays_from_bars(bars); episodes={w:detector.episodes(a,w) for w in detector.WINDOWS}
        for es in episodes.values():
            for e in es: e['confirmations']=detector.confirmations(a,e)
        data[symbol]={'a':a,'episodes':episodes,'cost':costs[symbol]}
        coverage.append({'symbol':symbol,'bars':len(bars),'first_broker':iso(bars[0]['time']),'last_broker':iso(bars[-1]['time']),
                         'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),**{f'H{w}_episodes':len(es) for w,es in episodes.items()}})
        print('LOADED',symbol,len(bars),flush=True)
    return data,coverage


def simulate(d,symbol,c,start,cutoff):
    rows=[]; audit=defaultdict(int)
    for e in d['episodes'][c.window]:
        if e['strength']!=c.strength: continue
        k=e['confirmations'].get(c.mode)
        if k is None: audit['no_confirmation']+=1; continue
        if not start<=d['a']['time'][k]+HOUR<cutoff: continue
        signal={'signal_index':k,'prediction':-e['trend_side']}
        base,status=engine.execute(d['a'],signal,symbol,d['cost'],c.exit_style,cutoff)
        audit[status]+=1
        if base is None: continue
        stress,status=engine.execute(d['a'],signal,symbol,d['cost'],c.exit_style,cutoff,True)
        assert stress is not None
        day=iso(base['entry_raw'])[:10]
        rows.append({'config':c.key,'symbol':symbol,'trend_raw':e['trend_raw'],'trend_side':e['trend_side'],
                     'trend_index':e['trend_index'],'strength':e['strength'],'score':e['score'],
                     'date':day,'month':day[:7],'year':int(day[:4]),'base':base,'stress':stress})
    return sorted(rows,key=lambda r:r['base']['entry_raw']),dict(audit)


def metrics(rows):
    if not rows: return {'n':0,'days':0,'net_r':None,'stress_r':None,'net_bps':None,'win_pct':None,'ci_low':None,'ci_high':None}
    groups=defaultdict(list)
    for r in rows: groups[r['month']].append(r['base']['net_r'])
    a=np.array([[sum(v),len(v)] for v in groups.values()]); p=np.random.default_rng(809).integers(0,len(a),(2000,len(a)))
    bs=a[p].sum(axis=1); means=bs[:,0]/bs[:,1]
    return {'n':len(rows),'days':len({r['date'] for r in rows}),
            'net_r':float(np.mean([r['base']['net_r'] for r in rows])), 'stress_r':float(np.mean([r['stress']['net_r'] for r in rows])),
            'net_bps':float(np.mean([r['base']['net_bps'] for r in rows])),
            'win_pct':float(np.mean([r['base']['pnl_per_lot']>0 for r in rows])*100),
            'ci_low':float(np.quantile(means,.025)),'ci_high':float(np.quantile(means,.975))}


def rank_row(symbol,c,rows):
    m={'symbol':symbol,'config':c.key,**asdict(c),**metrics(rows)}
    phases=[metrics([r for r in rows if year<=r['year']<year+2]) for year in (2018,2020,2022)]
    for i,p in enumerate(phases): m[f'phase{i+1}_n']=p['n']; m[f'phase{i+1}_stress']=p['stress_r']
    m['enough']=m['n']>=100 and all(p['n']>=25 for p in phases)
    m['floor']=min(p['stress_r'] for p in phases) if all(p['n'] for p in phases) else -100.
    trimmed=sorted(rows,key=lambda r:r['base']['net_r'],reverse=True)[math.ceil(.05*len(rows)):]
    m['trimmed_stress']=metrics(trimmed)['stress_r']
    m['economic_gate']=bool(m['n']>=150 and all(p['n']>=40 and p['stress_r']>0 for p in phases)
                            and m['ci_low']>0 and m['trimmed_stress']>0)
    return m


def rank_key(r): return (r['enough'],r['floor'],r['stress_r'] if r['n'] else -100,r['n'])


def outcome(a,e,atr_distance):
    """Retrospective LABEL ONLY: first closed-price ±barrier within 24 consecutive H1."""
    i=e['trend_index']; end=i+24
    if end>=len(a['time']) or a['time'][end]!=a['time'][i]+24*HOUR: return None
    if np.any(np.diff(a['time'][i:end+1])!=HOUR): return None
    move=e['trend_side']*(a['close'][i+1:end+1]-a['close'][i])/e['atr']
    for v in move:
        if v<=-atr_distance: return 'reversal'
        if v>=atr_distance: return 'continuation'
    return 'unresolved'


def common_features(data):
    rows=[]
    for symbol,d in data.items():
        for w,es in d['episodes'].items():
            for e in es:
                # Do not let a label consume prices outside its declared period.
                boundary=LATE if e['trend_raw']<LATE else END
                if e['trend_raw']<START or e['trend_raw']+25*HOUR>=boundary: continue
                label=outcome(d['a'],e,2.); strong=outcome(d['a'],e,3.)
                if label is None: continue
                rows.append({'symbol':symbol,'window':w,'period':'Dev' if e['trend_raw']<LATE else 'Late',
                             'date':iso(e['trend_raw'])[:10],'strength':e['strength'],'trend_side':e['trend_side'],
                             'label':label,'strong_label':strong,**{f:e[f] for f in ('stall','wick','old_level','contraction')}})
    summaries=[]
    for symbol in SYMBOLS:
        for w in detector.WINDOWS:
            for period in ('Dev','Late'):
                for strength in detector.STRENGTHS:
                    rs=[r for r in rows if r['symbol']==symbol and r['window']==w and r['period']==period and r['strength']==strength]
                    for feature in ('all','stall','wick','old_level','contraction'):
                        for present in ([True] if feature=='all' else [True,False]):
                            subset=rs if feature=='all' else [r for r in rs if r[feature]==present]
                            summaries.append({'symbol':symbol,'window':w,'period':period,'strength':strength,'feature':feature,'present':present,'n':len(subset),
                                'reversal_pct':100*np.mean([r['label']=='reversal' for r in subset]) if subset else None,
                                'strong_reversal_pct':100*np.mean([r['strong_label']=='reversal' for r in subset]) if subset else None,
                                'continuation_pct':100*np.mean([r['label']=='continuation' for r in subset]) if subset else None})
    write_csv(OUT/'episode_labels.csv',rows); write_csv(OUT/'common_features.csv',summaries)


def protocol():
    return {'version':1,'configs':[asdict(c) for c in CONFIGS],'spec':detector.SPEC,
        'source_hashes':{Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (detector,common,engine,bridge)},
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cost_sha256':hashlib.sha256(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_bytes()).hexdigest(),
        'trend':'24/48 consecutive H1; abs move / ATR20 before window; medium3..<5ATR, strong>=5; close-path efficiency>=.35, range-edge quality>=.75; no single body>.65move. FIRST qualifying episode per window, 48calendar-hour cooldown shared between strengths. Confirm within12H1. No future peaks or outcome labels in signals.',
        'sequence':'Immediate fade CONTROL, close through prior6bar range after.75ATRpullback, 1ATRpullback→.5ATRrebound failing original peak+.1ATR→close below first trough-.05ATR, structurebreak→later retest within.15ATRand rejection.05ATR, two closes beyond priorSMA12 after1ATRpullback. Mirror for downtrend. Following new peak>.1ATR after initial pullback cancels remaining sequence search; previously emitted confirmations remain.',
        'execution':'Next exact H1open02..21broker. ATR20 strictly before confirmation bar; SL2ATR, intradayTP2R max12h flat22; multidayTP3R max36calendarh flatFriday22. Predetermined window end flatten2hbeforemidnight, not future-exit filtering. Bid/ask triggers; SL wins bar ambiguity, gapSL worseopen, gapTP cappedtarget. Stress paths independent.',
        'costs':'FX spread1bp normally/10bp broker00hour; stress3x. Slippage.5bp RT base/1bp stress; commission7USD/lot RT base/14stress. Carry charge.75bp/night base/2stress, tripleWed. Charges are assumptions, historical swap NOT recovered. Hourly bars do not show within-hour spread or drawdown.',
        'selection':'PerFX6 40 configs on2018-23, rank sample>=100 and each2yearphase>=25 then minimumphase stressEV then overallstressEV. Freeze selected perpair before Late2024-Aug2026. USDCAD insufficient Dev: use pooledFX6 devchosen config without CAD fitting. DevgateN150 eachphase40positive stress, CI lowerpositive, removebest5% stresspositive, maxT240test<.05. All history previously searched, NOT independent untouchedholdout.',
        'account':'1000USD, riskup to1%, .5%sensitivity, recorded minlot+step andcontract; max10xgross entrynotional,max3positions,3xnominalriskbudget,netUSDsignedriskproxy2x. One accepted position perpair. Skipped minlot does not block later signals. HourlymarkedPnL with accrued carry. Year2025-08-21..2026-08-21.',
        'labels':'Outcome only: next24 consecutive closedH1prices hit reversal2ATR beforecontinuation2ATR; separately3ATRstrong. All nonreversal controls retained. Features frozen attrendclose: slowdown last6<25%move, wick>=40%, distanceprior120barlevel<=.5ATR, TRlast6<=.75preceding6. Descriptive perpair comparisons only; no fitting features onlate.',
        'sources':['https://www.newyorkfed.org/research/staff_reports/sr125.html','https://www.newyorkfed.org/research/epr/00v06n2/0007osle.html']}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--declare',action='store_true'); args=p.parse_args(); OUT.mkdir(exist_ok=True)
    expected=json.loads(json.dumps(protocol()))
    if args.declare:
        if (OUT/'protocol.json').exists(): raise RuntimeError('Already frozen')
        write_json(OUT/'protocol.json',expected)
        snap=OUT/'source_snapshot'; snap.mkdir(exist_ok=True)
        for m in (detector,common,engine,bridge): shutil.copy2(m.__file__,snap/Path(m.__file__).name)
        shutil.copy2(__file__,snap/Path(__file__).name); print('DECLARED40'); return
    if json.loads((OUT/'protocol.json').read_text())!=expected: raise RuntimeError('Protocol changed')
    data,coverage=load(); write_csv(OUT/'coverage.csv',coverage)
    dev=[]; rows_by={}; audits=[]
    for symbol in SYMBOLS[:-1]:
        for c in CONFIGS:
            rows,audit=simulate(data[symbol],symbol,c,START,LATE); rows_by[symbol,c.key]=rows
            dev.append(rank_row(symbol,c,rows)); audits.append({'symbol':symbol,'config':c.key,'period':'Dev',**audit})
        print('DEV',symbol,'best',max([r for r in dev if r['symbol']==symbol],key=rank_key)['config'],flush=True)
    months=[str(m) for m in np.arange(np.datetime64('2018-01'),np.datetime64('2024-01'),dtype='datetime64[M]')]
    matrix=np.zeros((len(months),len(dev)))
    for j,r in enumerate(dev):
        for t in rows_by[r['symbol'],r['config']]: matrix[months.index(t['month']),j]+=t['stress']['net_r']
        norm=np.linalg.norm(matrix[:,j]); matrix[:,j]/=norm if norm else 1.
    sim=np.random.default_rng(903).choice([-1.,1.],(4000,len(months)))@matrix
    for j,r in enumerate(dev):
        r['conditional_maxT_p']=float((1+sum(sim.max(axis=1)>=matrix[:,j].sum()))/4001)
        r['dev_confirmed']=bool(r['economic_gate'] and r['conditional_maxT_p']<.05)
    selected={symbol:max([r for r in dev if r['symbol']==symbol],key=rank_key)['config'] for symbol in SYMBOLS[:-1]}
    pooled=[rank_row('FX6',c,[r for s in SYMBOLS[:-1] for r in rows_by[s,c.key]]) for c in CONFIGS]
    selected['USDCAD']=max(pooled,key=rank_key)['config']
    write_json(OUT/'selection.json',{'selected':selected,'cad_policy':'pooled FX6 development rule; no CAD training','uses_late':False,'dev_confirmed':sum(r['dev_confirmed'] for r in dev),'status':'research_only'})
    write_csv(OUT/'development.csv',sorted(dev,key=lambda r:(r['symbol'],*rank_key(r)),reverse=True)); write_csv(OUT/'pooled_development.csv',pooled)
    print('FROZEN',selected,flush=True)
    summaries=[]; all_rows=[]; selected_rows=[]; sides=[]; years=[]
    for symbol in SYMBOLS:
        for c in CONFIGS:
            rows,audit=simulate(data[symbol],symbol,c,LATE,END); all_rows.extend(rows)
            audits.append({'symbol':symbol,'config':c.key,'period':'Late',**audit})
            summaries.append({'symbol':symbol,'config':c.key,'selected':selected[symbol]==c.key,**metrics(rows)})
            if selected[symbol]!=c.key: continue
            selected_rows.extend(rows)
            for side in (1,-1): sides.append({'symbol':symbol,'config':c.key,'trend_side':side,**metrics([r for r in rows if r['trend_side']==side])})
            for year in (2024,2025,2026): years.append({'symbol':symbol,'config':c.key,'year':year,**metrics([r for r in rows if r['year']==year])})
    write_csv(OUT/'late_all.csv',summaries); write_json(OUT/'selected_trades.json',selected_rows)
    write_json(OUT/'late_trades_all.json',all_rows); write_csv(OUT/'selected_sides.csv',sides); write_csv(OUT/'selected_years.csv',years); write_csv(OUT/'execution_audit.csv',audits)
    money=[]
    for symbol in (*SYMBOLS,'PORTFOLIO'):
        rows=selected_rows if symbol=='PORTFOLIO' else [r for r in selected_rows if r['symbol']==symbol]
        for risk in (.005,.01):
            for stress in (False,True):
                m,trades,curve=engine.portfolio(rows,data,YEAR_START,END,risk,stress)
                m.update(symbol=symbol,config='pair_specific' if symbol=='PORTFOLIO' else selected[symbol]); money.append(m)
                stem=f'{symbol}_risk{risk*100:g}'+('_stress' if stress else '')
                write_csv(OUT/(stem+'_trades.csv'),trades); write_csv(OUT/(stem+'_equity.csv'),curve)
        print('MONEY',symbol,money[-2]['ending_usd'],money[-1]['ending_usd'],flush=True)
    write_json(OUT/'money.json',money); common_features(data)
    write_json(OUT/'completion.json',{'configs_per_pair':40,'development_trials':240,'late_cells':280,'cash_cases':len(money),'dev_confirmed':sum(r['dev_confirmed'] for r in dev),'raw_late_trades':len(all_rows),'status':'completed_research_not_live'})


if __name__=='__main__': main()
