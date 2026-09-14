"""Twelve fixed slow trend configurations, weekly entry and long holding periods."""
from __future__ import annotations
import argparse,hashlib,json,sys
from dataclasses import dataclass,asdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import ev_reliability_engine as e,ev_reliability_study as base,ev_execution_engine as old,alternative_pattern_search_v6 as io
from bridge import mt5_time_pattern_bridge as bridge

OUT=Path('research/ev_slow_momentum_2026-09-06')


@dataclass(frozen=True)
class SlowConfig(e.Config):
    @property
    def exit_spec(self):return ((2.,0.,0.,480),(3.,0.,0.,1440))[self.exit_style]


CONFIGS=tuple(SlowConfig(f'slow_momentum_{look}',24,style,universe) for look in (63,126,252) for style in (0,1) for universe in ('fx','fx_gold'))


def protocol():
    return {'version':'slow_v1','configs':[asdict(c) for c in CONFIGS],
            'source_sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'engine_sha':hashlib.sha256(Path(e.__file__).read_bytes()).hexdigest(),
            'base_protocol_sha':hashlib.sha256((base.OUT/'protocol.json').read_bytes()).hexdigest(),
            'method':'Daily bars built from archived H1 days with>=20 hours; at Monday12:00 enter in sign of last fully completed daily close versus63/126/252 prior daily closes, requiring move>=1 prior20D1 ATR. ATR from prior20 completed daily bars. H1 warmup since2016 supports full252D1 history. Fixed stop2D1ATR/hold480H1 or stop3D1ATR/hold1440H1, no target/trail. Two universes6FXor6FX+gold. Entries skip if another signal from same configuration is still active. H1 ambiguity/gaps/purges/costs and small-account portfolio from base engine.',
            'selection':'Same stricter reliability gates as80 previous configurations, including N600/100perphase; low-frequency variants are not excused from uncertainty. Freeze2 distinct lookback families on development2018..2023 before late results. Total92 unique new specifications; conservative raw signflip p*92 diagnostic, prior adaptive searches not fully corrected.',
            'money':base.protocol()['money'],'goal':base.protocol()['goal'],
            'source_context':'Hypothesis motivated by time-series momentum research (Moskowitz,Ooi,Pedersen2012), not a replication: retail spot/CFD costs, limited markets, stops and weekly timing differ from published futures study.'}


def daily_bars(bars):
    groups={}
    for b in bars:groups.setdefault(int(b['time']//e.DAY),[]).append(b)
    out=[]
    for day,items in groups.items():
        if len(items)<20:continue
        out.append({'time':day*e.DAY,'open':items[0]['open'],'close':items[-1]['close'],'high':max(b['high'] for b in items),
                    'low':min(b['low'] for b in items),'volume':sum(b.get('volume',0.) for b in items)})
    return out


def load_data():
    costs=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    data={};coverage=[]
    for symbol in e.SYMBOLS:
        bars=[b for b in bridge.read_mt5_cache(Path('x64/Release/data/mt5_cache'),symbol,'H1') if int(np.datetime64('2016-01-01','ms').astype(np.int64))<=b['time']<e.BOUNDS[-1]]
        a=e.common.arrays_from_bars(bars);d=e.common.arrays_from_bars(daily_bars(bars));events={c.family:[] for c in CONFIGS}
        entries=a['time'][(a['time']>=e.BOUNDS[0])&(a['time']//e.HOUR%24==12)&((a['time']//e.DAY+3)%7==0)]
        for tm in entries:
            i=int(np.searchsorted(d['time']+e.DAY,tm,side='right')-1)
            if i<252 or tm-(d['time'][i]+e.DAY)>4*e.DAY or not np.isfinite(d['atr'][i]):continue
            for look in (63,126,252):
                move=float(d['close'][i]-d['close'][i-look]);atr=float(d['atr'][i])
                if atr<=0 or abs(move)<atr:continue
                events[f'slow_momentum_{look}'].append({'signal_ms':int(d['time'][i]),'available_ms':int(tm),'side':1 if move>0 else -1,
                                                       'atr':atr,'atr_ratio':1.,'trend_aligned':True})
        data[symbol]={'h1':a,'cost':costs[symbol],'bad':np.r_[0,np.cumsum(~old.valid_h1_steps(a['time']))],'events':{24:events}}
        coverage.append({'symbol':symbol,'bars_H1':len(bars),'bars_D1_complete':len(d['time']),
                         'source_sha':hashlib.sha256(json.dumps(bars,sort_keys=True).encode()).hexdigest()})
    return data,coverage


def adjusted_p(ts):
    look={m:i for i,m in enumerate(io.month_axis('2018-01','2024-01'))};sums=np.zeros(len(look))
    for t in ts:sums[look[t['month']]]+=t['stress_r']
    sims=np.random.default_rng(26090612).choice([-1.,1.],(4000,len(sums)))@sums
    return min(1.,92*(1+np.sum(sims>=sums.sum()))/4001)


def main():
    p=argparse.ArgumentParser();p.add_argument('--declare',action='store_true');args=p.parse_args();OUT.mkdir(exist_ok=True)
    expected=io.clean_json(protocol())
    if args.declare:
        if (OUT/'protocol.json').exists():raise RuntimeError('Already declared')
        io.write_json(OUT/'protocol.json',expected);print('Declared12 slow momentum variants');return
    if json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))!=expected:raise RuntimeError('Protocol changed')
    data,coverage=load_data();io.write_csv(OUT/'coverage.csv',coverage);rows=[];outcomes={};configs={c.key:c for c in CONFIGS}
    for c in CONFIGS:
        ts,audit=e.simulate(data,c);outcomes[c.key]=ts;r=base.development(c,ts);r['bonferroni92_p']=adjusted_p(ts)
        r['development_confirmed']=bool(r['reliability_gate'] and r['bonferroni92_p']<.05);rows.append(r)
        print('DEV',c.key,r['n'],r['stress_ev_r'],r['floor_stress_r'],r['reliability_gate'],flush=True)
    selected=[];seen=set()
    for r in sorted(rows,key=base.rank,reverse=True):
        if r['family'] in seen:continue
        selected.append(r['variant']);seen.add(r['family'])
        if len(selected)==2:break
    frozen={'keys':selected,'raw_reliable':sum(r['reliability_gate'] for r in rows),'development_confirmed':sum(r['development_confirmed'] for r in rows),
            'uses_test_for_selection':False,'status':'research_only'}
    io.write_csv(OUT/'development.csv',sorted(rows,key=base.rank,reverse=True));io.write_json(OUT/'selection.json',frozen)
    money=[];metrics=[];all_trades=[];years=[]
    for index,key in enumerate(selected,1):
        full,_=e.simulate(data,configs[key],True);all_trades.extend(full)
        for name,split in [('Train',0),('Validation',1),('Calibration',2),('OldTest',3)]:
            ts=[t for t in full if t['split']==split];lo,hi=old.month_ci(ts)
            metrics.append({'variant':key,'period':name,**old.metrics(ts),'stress_ev_r':old.metrics(ts,'stress_r')['ev_r'],'stress_ci_low':lo,'stress_ci_high':hi})
        for risk in base.RISKS:
            for stress in (False,True):
                stem=f'slow_{index}_risk{risk*100:g}'+('_stress' if stress else '')
                s,ts,curve=e.portfolio(full,data,base.LAST_YEAR_START,e.BOUNDS[-1],risk_pct=risk,stress=stress)
                money.append({'variant':key,'artifact':stem,**s});io.write_csv(OUT/(stem+'_trades.csv'),ts);io.write_csv(OUT/(stem+'_equity.csv'),curve)
            for year in (2024,2025):
                start=int(np.datetime64(f'{year}-01-01','ms').astype(np.int64));end=int(np.datetime64(f'{year+1}-01-01','ms').astype(np.int64))
                s,_,_=e.portfolio(full,data,start,end,risk_pct=risk);years.append({'variant':key,'year':year,**s})
    io.write_json(OUT/'latest_year_portfolios.json',money);io.write_csv(OUT/'calendar_years.csv',years)
    io.write_csv(OUT/'selected_metrics.csv',metrics);io.write_json(OUT/'selected_trades.json',all_trades)
    io.write_json(OUT/'completion.json',{'status':'complete','variants':12,**frozen});print('DONE SLOW',flush=True)


if __name__=='__main__':main()
