"""Fixed 72-configuration reliability study; $1000, one-year goal assessed after selection."""
from __future__ import annotations
import argparse,hashlib,json,math,sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as bridge
from research import ev_reliability_engine as e,ev_execution_engine as old,alternative_pattern_search_v6 as io

OUT=Path('research/ev_reliability_v2_2026-09-06')
FAMILIES=('breakout20','breakout55','trend_pullback','range_reentry','impulse_fade','momentum')
CONFIGS=tuple(e.Config(family,hours,exit_style,universe) for family in FAMILIES for hours in (1,4) for exit_style in range(3) for universe in ('fx','fx_gold'))
RISKS=(.005,.01,.02)
LAST_YEAR_START=int(np.datetime64('2025-08-21','ms').astype(np.int64))


def protocol():
    return {'version':'reliability_v2','dates':e.DATES,'symbols':e.SYMBOLS,'configs':[asdict(c) for c in CONFIGS],
            'amendment':'v1 retained with original source snapshots. H4 momentum fixed clock incorrectly produced only04:00 closes, all rejected by06..18 entry gate, so12 configs had no trades. Correct signal-close clock phase anchored12:00, based on calendar logic and causal fixture, not returns. Rerun full72 configuration set; prior late portfolio outcomes were not inspected before this correction. NumPy month timedelta made explicit, unchanged dates.',
            'source_hashes':{Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (e,old,bridge,e.common,e.ev_patterns,io)},
            'runner_sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'cost_sha':hashlib.sha256(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_bytes()).hexdigest(),
            'search':'Exactly72 predetermined configs: six fixed signal families, H1/H4, three exit styles, FX6 or FX6+gold. No post-Test parameter iteration. BTC excluded from candidate universe because early H1 coverage is inconsistent; XAU hourly history before2016 is largely daily placeholders and excluded. H4 constructed from complete clock-aligned H1 groups.',
            'signals':'Breakouts20/55 with .05ATR buffer and fresh cross; SMA20/80 trend pullback; 2std band reentry if prior20 efficiency<.25; fade candle body>=1.25ATR after 3bar move>=2ATR and close in outer15%; momentum50bars >=3ATR alignedSMA20/80 on fixed12bar clock anchored at12:00 signal close. Entries only next exact H1 open after signal close, FX/gold06:00..18:00 on archive time axis.',
            'execution':'Three exits: stop1.5ATR,target2R,hold12 signal-bars; stop2ATR,target3R,hold24 signal-bars; stop2ATR,trail2ATR activated at2ATR favorable H1 close,hold48 signal-bars. All execution H1; adverse stop wins ambiguity, gap stop worse open. Whole planned hold purged across splits. Sparse previous14day context rejected, unexpected H1 gaps rejected. Signal indicators use closed bars, ATR prior20.',
            'selection':'Dev2018..2023 only. N>=600 and each phase>=100. Reliability: every phase stressEV>0, shared calendar-month bootstrap95% lowerEV>0, leave-one-symbol-out stressEV>0, removing top5% winners still positive stressEV, >=70% profitable development calendar years, each included symbol>=20 trades per development phase. Conditional maxT over all72 configs must be <.05 for confirmed-in-development label. Previously explored history; even that label would NOT mean independently confirmed. Rank by reliability gate, sample gate, worst phase stressEV, overall stressEV, N; greedily select3 distinct family/timeframe pairs. Freeze before any2024+ evaluation.',
            'money':'Capital1000USD, nominal risk .5%,1%,2% per trade. Actual cached contract/minimum/lotstep, round lots down; max4 positions, total risk4x per-trade budget, netUSD direction proxy2x budget, gross notional10x equity. No martingale, deposits or fitted leverage. Spread floor1bpFX/2bpXAU; rollover entry or exit22:00..01:59 floor10bp; slippage >=.5bp; explicit assumed $7 RT per contract lot. Financing adverse reserve3% notional annual; stress friction2x and financing10%. Historical exact swaps unavailable.',
            'goal':'$1000 to $2000 ending equity over one year with no deposits. Main historical drawdown screen20%, optional user preference may only alter screen later, not strategy selection. Risks are fixed sensitivity cases, not live orders. Primary complete year2025-08-21..2026-08-21; also2024/2025 and monthly-start12month windows in2024+.',
            'risk_selection':'For each frozen candidate, assess .5/1/2% on Development and stress. Choose highest risk with base and stress maxDD<=20%, positive total profit in both and positive base annual returns >=70%; require raw reliability gate and conditionalmaxT<.05. If none, all cases research_only and .5% is default illustration. No Test-year tuning.'}


def load_data():
    costs=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    data={};coverage=[]
    for symbol in e.SYMBOLS:
        bars=[b for b in bridge.read_mt5_cache(Path('x64/Release/data/mt5_cache'),symbol,'H1') if e.BOUNDS[0]-180*e.DAY<=b['time']<e.BOUNDS[-1]]
        a=e.common.arrays_from_bars(bars)
        data[symbol]={'h1':a,'cost':costs[symbol],'bad':np.r_[0,np.cumsum(~old.valid_h1_steps(a['time']))],
                      'events':{h:e.feature_events(bars,h,symbol) for h in (1,4)}}
        coverage.append({'symbol':symbol,'bars_H1':len(bars),'first':io.iso(bars[0]['time']),'last':io.iso(bars[-1]['time']),
                         'data_sha':hashlib.sha256(json.dumps(bars,sort_keys=True).encode()).hexdigest(),
                         'bad_h1_steps':int(data[symbol]['bad'][-1])})
        print('LOADED',symbol,len(bars),{str(h):{k:len(v) for k,v in data[symbol]['events'][h].items()} for h in (1,4)},flush=True)
    return data,coverage


def development(c,trades):
    phases=[old.metrics([t for t in trades if t['split']==s],'stress_r') for s in range(3)]
    lo,hi=old.month_ci(trades)
    rows={'variant':c.key,**asdict(c),**old.metrics(trades),'stress_ev_r':old.metrics(trades,'stress_r')['ev_r'],
          'stress_ci_low':lo,'stress_ci_high':hi,'sample_gate':len(trades)>=600 and all(p['n']>=100 for p in phases),
          'floor_stress_r':min(p['ev_r'] for p in phases) if all(p['n'] for p in phases) else -math.inf}
    for s,p in enumerate(phases):rows[f'phase{s+1}_n']=p['n'];rows[f'phase{s+1}_stress_ev']=p['ev_r']
    rows['lopo_floor']=min(old.metrics([t for t in trades if t['symbol']!=symbol],'stress_r')['ev_r'] for symbol in c.symbols) if trades else math.nan
    ranked=sorted(trades,key=lambda t:t['net_r'],reverse=True);trim=math.ceil(len(trades)*.05)
    rows['without_top5_stress_ev']=old.metrics(ranked[trim:],'stress_r')['ev_r']
    rows['profitable_year_pct']=sum(sum(t['stress_r'] for t in trades if t['year']==y)>0 for y in range(2018,2024))/6*100
    rows['every_symbol_phase_n20']=all(sum(t['symbol']==symbol and t['split']==s for t in trades)>=20 for symbol in c.symbols for s in range(3))
    rows['reliability_gate']=bool(rows['sample_gate'] and rows['floor_stress_r']>0 and lo>0 and rows['lopo_floor']>0 and rows['without_top5_stress_ev']>0 and rows['profitable_year_pct']>=70 and rows['every_symbol_phase_n20'])
    return rows


def rank(r):return (r['reliability_gate'],r['sample_gate'],r['floor_stress_r'],r['stress_ev_r'] if r['n'] else -math.inf,r['n'],r['variant'])


def correction(outcomes):
    months=io.month_axis('2018-01','2024-01');look={m:i for i,m in enumerate(months)};mat=[]
    for trades in outcomes.values():
        sums=np.zeros(len(months))
        for t in trades:sums[look[t['month']]]+=t['stress_r']
        norm=np.linalg.norm(sums);mat.append(sums/norm if norm else sums)
    mat=np.column_stack(mat);sim=np.random.default_rng(92606).choice([-1.,1.],(4000,len(months)))@mat
    return {k:float((1+np.sum(sim.max(axis=1)>=mat[:,i].sum()))/4001) for i,k in enumerate(outcomes)}


def annual_curve(curve):
    year={}
    for r in curve:year[io.iso(r['time_ms'])[:4]]=r['equity_usd']
    result=[];prior=1000.
    # Boundary tick at Jan1 belongs to the preceding closed year unless its year has more data.
    for y,eq in year.items():result.append({'year':int(y),'pnl_usd':eq-prior,'return_pct':(eq/prior-1)*100});prior=eq
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--declare',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    expected=io.clean_json(protocol())
    if args.declare:
        if (OUT/'protocol.json').exists():raise RuntimeError('Protocol already exists')
        io.write_json(OUT/'protocol.json',expected);print('Declared72 configs and1000USD goal');return
    if json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))!=expected:raise RuntimeError('Protocol changed')
    data,coverage=load_data();io.write_csv(OUT/'coverage.csv',coverage)
    rows=[];outcomes={};audits=[];configs={c.key:c for c in CONFIGS}
    for index,c in enumerate(CONFIGS):
        trades,audit=e.simulate(data,c,False);outcomes[c.key]=trades
        r=development(c,trades);rows.append(r);audits.append({'variant':c.key,**audit})
        print(f"DEV {index+1}/72 {c.key} N={r['n']} stressEV={r['stress_ev_r']:+.4f} floor={r['floor_stress_r']:+.4f} reliable={r['reliability_gate']}",flush=True)
        io.write_csv(OUT/'development.csv',sorted(rows,key=rank,reverse=True))
    adjusted=correction(outcomes)
    for r in rows:r['conditional_maxT_p']=adjusted[r['variant']];r['development_confirmed']=bool(r['reliability_gate'] and r['conditional_maxT_p']<.05)
    selected=[];families=set()
    for r in sorted(rows,key=rank,reverse=True):
        family=(r['family'],r['hours'])
        if family in families:continue
        selected.append(r['variant']);families.add(family)
        if len(selected)==3:break
    io.write_csv(OUT/'development.csv',sorted(rows,key=rank,reverse=True));io.write_csv(OUT/'audit_development.csv',audits)
    frozen={'status':'research_only','selected':[asdict(configs[k]) for k in selected],'keys':selected,
            'tested':len(rows),'raw_reliable':sum(r['reliability_gate'] for r in rows),'development_confirmed':sum(r['development_confirmed'] for r in rows),'uses_test_for_selection':False}
    io.write_json(OUT/'selection.json',frozen) # before2024+ simulation
    # Portfolio risk approval uses Development only and is frozen before late evaluation.
    risk_rows=[];risk_selected={}
    for index,key in enumerate(selected,1):
        eligible=[]
        for risk in RISKS:
            passes=True
            for stress in (False,True):
                s,t,curve=e.portfolio(outcomes[key],data,e.BOUNDS[0],e.BOUNDS[3],risk_pct=risk,stress=stress)
                annual=[r for r in annual_curve(curve) if r['year']<2024]
                positive=sum(r['pnl_usd']>0 for r in annual)/6
                ok=s['max_dd_pct']<=20 and s['profit_usd']>0 and positive>=.7
                passes&=ok;risk_rows.append({'variant':key,'annual_positive_fraction':positive,'passes':ok,**s})
            if passes and next(r for r in rows if r['variant']==key)['development_confirmed']:eligible.append(risk)
        risk_selected[key]={'eligible_risks':eligible,'illustration_risk':max(eligible) if eligible else .005,'approved_in_development':bool(eligible)}
        print('RISK SCREEN',key,risk_selected[key],flush=True)
    io.write_csv(OUT/'development_risk.csv',risk_rows);io.write_json(OUT/'risk_selection.json',risk_selected)
    del outcomes
    metrics=[];portfolios=[];yearly=[];all_trades=[];rolling=[]
    for index,key in enumerate(selected,1):
        full,audit=e.simulate(data,configs[key],True);all_trades.extend(full)
        for name,split in [('Train',0),('Validation',1),('Calibration',2),('OldTest',3)]:
            ts=[t for t in full if t['split']==split];lo,hi=old.month_ci(ts)
            metrics.append({'variant':key,'period':name,**old.metrics(ts),'stress_ev_r':old.metrics(ts,'stress_r')['ev_r'],'stress_ci_low':lo,'stress_ci_high':hi})
        for risk in RISKS:
            for stress in (False,True):
                label=f'candidate_{index}_risk{risk*100:g}'+('_stress' if stress else '')
                s,ts,curve=e.portfolio(full,data,LAST_YEAR_START,e.BOUNDS[-1],risk_pct=risk,stress=stress)
                portfolios.append({'variant':key,'artifact':label,**s})
                io.write_csv(OUT/(label+'_trades.csv'),ts);io.write_csv(OUT/(label+'_equity.csv'),curve)
            for year in (2024,2025):
                start=int(np.datetime64(f'{year}-01-01','ms').astype(np.int64));end=int(np.datetime64(f'{year+1}-01-01','ms').astype(np.int64))
                s,_,_=e.portfolio(full,data,start,end,risk_pct=risk)
                yearly.append({'variant':key,'year':year,**s})
        # Equal monthly-start windows, not a best-year choice. Includes latest exact year separately.
        for month in np.arange(np.datetime64('2024-01','M'),np.datetime64('2025-09','M')):
            start=int(month.astype('datetime64[ms]').astype(np.int64));end=int((month+np.timedelta64(12,'M')).astype('datetime64[ms]').astype(np.int64))
            if end>e.BOUNDS[-1]:continue
            s,_,_=e.portfolio(full,data,start,end,risk_pct=risk_selected[key]['illustration_risk'])
            rolling.append({'variant':key,'start_month':str(month),**s})
        print('LATE DONE',key,flush=True)
    io.write_json(OUT/'selected_trades.json',all_trades);io.write_csv(OUT/'selected_metrics.csv',metrics)
    io.write_csv(OUT/'latest_year_portfolios.csv',portfolios);io.write_json(OUT/'latest_year_portfolios.json',portfolios)
    io.write_csv(OUT/'calendar_years.csv',yearly);io.write_csv(OUT/'rolling_years.csv',rolling)
    io.write_json(OUT/'completion.json',{'status':'complete',**frozen,'risk_selection':risk_selected,'latest_year':portfolios})
    print('DONE RELIABILITY',flush=True)


if __name__=='__main__':main()
