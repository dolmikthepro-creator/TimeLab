"""Three development-only improvement waves; freeze before one OldTest read."""
from __future__ import annotations
import argparse
from dataclasses import asdict,replace
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as bridge,ev_patterns,flag_patterns
from research import ev_execution_engine as eng,alternative_pattern_search_v6 as stats

OUT=Path("research/ev_execution_2026-09-06")
BASELINE=eng.Config("impulse","open00",1.,48)
FAMILIES=("impulse","impulse_short","pullback_long","inside_long")
ENTRIES=("open00","open02","confirm6","limit25")
EXIT_CHANGES=({"stop":.75},{"stop":1.5},{"hold":24},{"hold":72},{"target":2.},
              {"target":3.},{"trail":1.},{"trail":1.,"hold":72})
FILTERS=("normal_atr","volume","trend","no_friday","long","short","body_cap")


def protocol():
    return {"version":"ev_execution_v1","boundaries":eng.DATES,"symbols":eng.SYMBOLS,
            "families":FAMILIES,"entries":ENTRIES,"exit_changes":EXIT_CHANGES,"filters":FILTERS,
            "baseline":asdict(BASELINE),
            "hashes":{Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (eng,stats,ev_patterns,flag_patterns,bridge,eng.features,eng.features.previous)},
            "runner_sha":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cost_sha":hashlib.sha256(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_bytes()).hexdigest(),
            "waves":"1: 4 families x 4 entry styles, stop1ATR and hold48 observed H1 bars. 2: best two distinct family/entry choices from wave1, each with eight exit changes. 3: best development config so far, seven single context filters. Baseline retained. No more than 39 unique configs, duplicates dropped. Full development ledger and reasons preserved. All 3 waves run whether improved or not, using development only.",
            "selection":"N>=30/12/12 Train/Validation/Calibration. Rank by worst phase mean stress netR, then overall stress netR, then N. Economic flag also requires leave-one-symbol-out stress EV>0. Greedily keep up to three leaders with pair/entry/side Jaccard<.8 versus already selected development entries. Freeze these plus baseline before OldTest. No Test replacement. User requested iterative improvement; no promise of positive result.",
            "history":"Read cache only; all bars >=2026-08-27 removed before features. Six long-history majors; USDCAD excluded from common portfolio because history starts 2025. D1 signal requires >=20 H1 bars and D1/H1 close agreement <=.1 ATR. H1 weekday gaps rejected, ordinary weekend gaps and <=2h rollover gaps permitted. Entire planned hold must stay within a split even if stop exits early.",
            "execution":"D1 close known, then H1 entry. Open00=first subsequent market open, Open02=first open >=02:00 that trading date. Confirm6=first directional H1 close >=.05 daily ATR from session open in first6 bars, entry next open. Limit25=bid reference .25ATR pullback from session first open, expiry6 H1 bars; no positive gap improvement. H1 stops and targets: adverse stop wins if both touched; no TP credit on limit fill bar. Trail activates on >=1ATR favorable H1 close and moves only for next bar. Gap stop filled at worse open. Intrabar times approximate until tick check.",
            "money":"Initial $10000; 0.5% current marked equity risk including base friction to initial stop; .01 lot step, 100000 base units/lot; max4 positions, one per pair, total initial risk2%, net directional USD risk proxy1%, gross notional10x equity. Quote-to-USD conversion uses contemporaneous price for USD-base pairs. Commission $7 round trip/lot. Snapshot spread and .2bps slippage. Financing is explicit adverse RESERVE 3% annual entry notional/calendar elapsed time, NOT historical swap. Stress doubles friction and uses10% annual financing. No account connection/orders.",
            "inference":"4000 shared calendar-month bootstrap CIs. Conditional maxT monthly sign flips over actually tested development configurations, assumes symmetric monthly sums; not full correction for adaptive search path or previous waves. This is previously explored historical data, not untouched holdout. Marked equity sampled hourly; not tick-intrabar DD."}


def load_data():
    payload=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    data={};coverage=[];qa=[]
    for symbol in eng.SYMBOLS:
        bars={tf:[b for b in bridge.read_mt5_cache(Path('x64/Release/data/mt5_cache'),symbol,tf)
                  if eng.BOUNDS[0]-300*eng.DAY<=int(b['time'])<eng.BOUNDS[-1]] for tf in ('D1','H1')}
        hourly=eng.arrays(bars['H1'])
        events,audit=eng.signal_events(bars['D1'],hourly)
        data[symbol]={'h1':hourly,'events':events,'cost':payload[symbol],
                      'bad':np.r_[0,np.cumsum(~eng.valid_h1_steps(hourly['time']))]}
        for tf,series in bars.items():
            coverage.append({'symbol':symbol,'tf':tf,'bars':len(series),'first':stats.iso(series[0]['time']),
                             'last':stats.iso(series[-1]['time']),'sha':hashlib.sha256(json.dumps(series,sort_keys=True).encode()).hexdigest()})
        qa.extend({'symbol':symbol,**r} for r in audit)
        print(symbol,'signal counts', {k:len(v) for k,v in events.items()},flush=True)
    return data,coverage,qa


def multiplicity(outcomes):
    months=stats.month_axis('2011-01','2024-01');lookup={m:i for i,m in enumerate(months)}
    matrix=[]
    for trades in outcomes.values():
        sums=np.zeros(len(months))
        for t in trades:
            if t['month'] in lookup:sums[lookup[t['month']]]+=t['stress_r']
        norm=np.linalg.norm(sums);matrix.append(sums/norm if norm else sums)
    matrix=np.column_stack(matrix)
    sims=np.random.default_rng(260906).choice([-1.,1.],(4000,len(months)))@matrix
    maxima=sims.max(axis=1)
    return {k:float((1+np.sum(maxima>=matrix[:,i].sum()))/4001) for i,k in enumerate(outcomes)}


def public_trade(t):
    return {k:v for k,v in t.items() if not k.startswith('_')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--declare',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    expected=stats.clean_json(protocol())
    if args.declare:
        if (OUT/'protocol.json').exists():raise RuntimeError('Protocol already exists')
        stats.write_json(OUT/'protocol.json',expected);print('Frozen protocol: max39 configurations, three development-only waves');return
    if json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))!=expected:raise RuntimeError('Protocol changed')
    data,coverage,qa=load_data()
    stats.write_csv(OUT/'coverage.csv',coverage);stats.write_csv(OUT/'data_quality.csv',qa)
    configurations={};outcomes={};rows=[];audit=[];waves=[]
    def evaluate(config,wave):
        if config.key in configurations:return
        trades,counts=eng.simulate_config(data,config,False)
        configurations[config.key]=config;outcomes[config.key]=trades
        row=eng.development_row(config,trades,wave);rows.append(row)
        audit.append({'variant':config.key,**counts})
        print(f"Wave{wave} {config.key}: N={row['n']} floor stressR={row['floor_stress_r']:+.4f} gate={row['economic_gate']}",flush=True)
    def record_wave(wave,reason):
        best=max(rows,key=eng.rank_key);base=next(r for r in rows if r['variant']==BASELINE.key)
        waves.append({'wave':wave,'reason':reason,'best':best['variant'],'floor_stress_r':best['floor_stress_r'],
                      'baseline_floor_stress_r':base['floor_stress_r'],'improvement_floor_r':best['floor_stress_r']-base['floor_stress_r'],
                      'economic_pass':best['economic_gate'],'tested_so_far':len(rows)})
        stats.write_json(OUT/'wave_progress.json',waves)
        stats.write_csv(OUT/'development.csv',sorted(rows,key=eng.rank_key,reverse=True))
    for family in FAMILIES:
        for entry in ENTRIES:evaluate(eng.Config(family,entry),1)
    record_wave(1,'Same shapes, change entry timing. Check whether avoiding the opening or demanding continuation retains EV after friction.')
    ranked=sorted(rows,key=eng.rank_key,reverse=True)
    parents=[configurations[r['variant']] for r in ranked if r['sample_gate']][:2]
    for parent in parents:
        for changes in EXIT_CHANGES:evaluate(replace(parent,**changes),2)
    record_wave(2,'On two development leaders, alter stop, holding time, target or closed-bar trailing to retain large wins while limiting losses.')
    champion=configurations[max(rows,key=eng.rank_key)['variant']]
    for name in FILTERS:evaluate(replace(champion,filter=name),3)
    record_wave(3,'Check seven individual context filters; record reduced sample sizes and reject sparse/unstable improvements.')
    ranked=sorted(rows,key=eng.rank_key,reverse=True)
    selected=[];entry_sets=[]
    for r in ranked:
        if not r['sample_gate']:continue
        entries={(t['symbol'],t['entry_ms'],t['side']) for t in outcomes[r['variant']]}
        if any(len(entries&other)/max(1,len(entries|other))>=.8 for other in entry_sets):continue
        selected.append(r['variant']);entry_sets.append(entries)
        if len(selected)==3:break
    if BASELINE.key not in selected:selected.append(BASELINE.key)
    frozen={'status':'research_only','selected':[asdict(configurations[k]) for k in selected],
            'leader':selected[0] if selected else None,'baseline':BASELINE.key,'uses_oldtest_for_selection':False,
            'tested':len(rows),'economic_pass':[r['variant'] for r in ranked if r['economic_gate']],
            'note':'Individual configurations can overlap strongly. No cherry-picked combined portfolio.'}
    stats.write_json(OUT/'selection.json',frozen)  # BEFORE any OldTest simulation/summaries
    stats.write_csv(OUT/'execution_audit_development.csv',audit)
    corrections=multiplicity(outcomes)
    stats.write_csv(OUT/'multiple_testing.csv',[{'variant':k,'conditional_maxT_p':v} for k,v in corrections.items()])
    metrics=[];diagnostics=[];portfolio_rows=[];all_selected=[]
    for index,key in enumerate(selected):
        config=configurations[key];full,counts=eng.simulate_config(data,config,True)
        all_selected.extend(full)
        for period,splits in [('Train',(0,)),('Validation',(1,)),('Calibration',(2,)),('Development',(0,1,2)),('OldTest',(3,))]:
            part=[t for t in full if t['split'] in splits];lo,hi=eng.month_ci(part)
            metrics.append({'variant':key,'period':period,**eng.metrics(part),
                            'stress_ev_r':eng.metrics(part,'stress_r')['ev_r'],'stress_ci_low':lo,'stress_ci_high':hi,
                            'conditional_maxT_p':corrections[key],
                            'mean_net_bps':float(np.mean([t['net_bps'] for t in part])) if part else math.nan})
            if period not in ('Development','OldTest'):continue
            for symbol in eng.SYMBOLS:
                subset=[t for t in part if t['symbol']==symbol]
                diagnostics.append({'variant':key,'period':period,'check':'pair:'+symbol,**eng.metrics(subset),'stress_ev_r':eng.metrics(subset,'stress_r')['ev_r']})
            for year in sorted({t['year'] for t in part}):
                subset=[t for t in part if t['year']==year]
                diagnostics.append({'variant':key,'period':period,'check':'year:'+year,**eng.metrics(subset),'stress_ev_r':eng.metrics(subset,'stress_r')['ev_r']})
            ranked_trades=sorted(part,key=lambda t:t['net_r'],reverse=True)
            subset=ranked_trades[max(1,math.ceil(len(part)*.05)):]
            diagnostics.append({'variant':key,'period':period,'check':'remove_top5pct',**eng.metrics(subset),'stress_ev_r':eng.metrics(subset,'stress_r')['ev_r']})
        for stress in (False,True):
            summary,accepted,curve=eng.portfolio(full,data,stress=stress)
            stem=f'candidate_{index+1}'+('_stress' if stress else '')
            portfolio_rows.append({'variant':key,'artifact':stem,**summary})
            stats.write_csv(OUT/(stem+'_trades.csv'),[public_trade(t) for t in accepted])
            stats.write_csv(OUT/(stem+'_equity.csv'),curve)
        print('OLDTEST/PORTFOLIO',key,flush=True)
    stats.write_json(OUT/'selected_paths.json',all_selected)
    stats.write_csv(OUT/'selected_trades.csv',[public_trade(t) for t in all_selected])
    stats.write_csv(OUT/'selected_metrics.csv',metrics)
    stats.write_csv(OUT/'diagnostics.csv',diagnostics)
    stats.write_json(OUT/'portfolios.json',portfolio_rows)
    stats.write_csv(OUT/'portfolios.csv',[{**r,'skipped':json.dumps(r['skipped'])} for r in portfolio_rows])
    stats.write_json(OUT/'completion.json',{'status':'complete','tested':len(rows),'selected':selected,'waves':waves,'portfolios':portfolio_rows})
    print('DONE',OUT,flush=True)


if __name__=='__main__':main()
