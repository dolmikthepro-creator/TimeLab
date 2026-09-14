"""Freeze a research basket using user eligibility and pretest portfolio selection.

No terminal, broker or application basket mutation. Test determines eligibility only;
ranking, redundancy and incremental portfolio decisions read Train/Validation only.
"""
import collections
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import saved_runs
from research import compare_basket_exits as old, exit_grid
from research.select_basket_candidates import selection_reason, CRITERIA

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'reports/sl_tp_basket_2026-09-14'
RESULTS=ROOT/'reports/exit_comparison_2026-09-13/all_results.json'
DAY=86400000
NOTIONAL=5000.
COST=.85
POLICY=dict(max_candidates_per_symbol=3,max_candidates=9,minimum_validation_executed_trades=20,
            entry_jaccard=.8,entry_containment=.95,weekly_pnl_correlation=.8,
            minimum_joint_active_weeks=20,loss_week_jaccard=.7,minimum_joint_loss_weeks=10,
            maximum_incremental_validation_dd_factor=1.1,
            require_positive_incremental_validation_net=True,
            require_improved_validation_net_to_drawdown=True)


def ms(day): return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()*1000)
def iso(value): return datetime.fromtimestamp(value/1000,timezone.utc).isoformat()
def dump(path,value): path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csv_write(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=';');w.writeheader();w.writerows(rows)


def eligible_rows(results):
    chosen=[]
    for r in results:
        m=r['modes']['sl_tp']
        reason=selection_reason(dict(ev_in_usd=m['train']['ev'],ev_validation_usd=m['validation']['ev'],
                                     ev_oos_usd=m['test']['ev'],out_obs=m['test']['n']))
        assert bool(not reason)==bool(m['user_criteria_pass'])
        if not reason:chosen.append(r)
    return chosen


def select_cohort(eligible,source):
    """Choose calendar coverage, without looking at returns or Test performance."""
    symbols=sorted({r['symbol'] for r in eligible});cohorts=[]
    for tf in sorted({r['timeframe'] for r in eligible}):
        rows=[r for r in eligible if r['timeframe']==tf]
        original=[source[r['id']] for r in rows]
        start=max(ms(x['split_train_last_day'])+DAY for x in original)
        end=min(ms(x['split_validation_last_day'])+DAY for x in original)
        cohorts.append(dict(timeframe=tf,candidates=len(rows),symbols=sorted({r['symbol'] for r in rows}),
                            validation_start=iso(start),validation_end_exclusive=iso(end),
                            common_validation_days=max(0,(end-start)/DAY)))
    complete=[x for x in cohorts if x['symbols']==symbols and x['common_validation_days']>=180]
    if not complete:raise ValueError('No three-symbol cohort with at least 180 common validation days')
    winner=max(complete,key=lambda x:(x['common_validation_days'],x['timeframe']))
    return winner,cohorts


def rank_pretest(train,validation):
    """Deliberately accepts no Test fields or source Score."""
    if train['ev']<=0 or validation['ev']<=0 or validation['n']<POLICY['minimum_validation_executed_trades']:
        return None
    edge=min(train['ev']/max(train['std'],1e-9),validation['ev']/max(validation['std'],1e-9))
    stability=.5+.5*validation['positive_folds_pct']/100
    return edge*np.sqrt(min(validation['n'],150))*stability


def basic(events,start,end):
    metrics,trades=old.portfolio(events,start,end)
    pnl=np.array([x['pnl_usd'] for x in trades])
    metrics['std']=float(pnl.std()) if len(pnl) else 0.
    return metrics,trades


def curve(trades,start,end,prices):
    """Value open positions on synchronized M30 bar closes; costs charged at entry."""
    grid=np.arange((start//1800000+1)*1800000,end+1,1800000,dtype=np.int64)
    delta=np.zeros(len(grid));by_symbol={}
    for symbol in sorted({t['symbol'] for t in trades}):
        times,close=prices[symbol]
        idx=np.searchsorted(times,grid,side='right')-1
        if np.any(idx<0):raise ValueError('Missing historical mark before evaluation')
        marks=close[idx];change=np.zeros(len(grid))
        for t in (x for x in trades if x['symbol']==symbol):
            a=int(np.searchsorted(grid,t['entry_time_ms'],side='right'))
            b=int(np.searchsorted(grid,t['exit_time_ms'],side='left'))
            values=(marks[a:b]/t['entry_price']-1)*t['sign']*NOTIONAL-COST
            previous=0.
            if len(values):
                change[a]+=values[0]
                change[a+1:b]+=np.diff(values)
                previous=values[-1]
            if b<len(grid):change[b]+=t['pnl_usd']-previous
        delta+=change;by_symbol[symbol]=np.cumsum(change)
    equity=10000+np.cumsum(delta)
    peaks=np.maximum.accumulate(np.r_[10000.,equity])[1:]
    return grid,equity,dict(mtm_close_dd_usd=float(np.max(peaks-equity,initial=0)),
                            mtm_close_dd_pct=float(np.max((peaks-equity)/peaks*100,initial=0))),by_symbol


def evaluate(ids,events,start,end,prices):
    metrics,trades=basic([t for i in ids for t in events[i]],start,end)
    grid,equity,risk,by_symbol=curve(trades,start,end,prices)
    metrics.update(risk)
    metrics['net_to_mtm_dd']=metrics['total']/max(metrics['mtm_close_dd_usd'],.85)
    if len(equity):assert abs(equity[-1]-metrics['ending_equity'])<1e-6
    return metrics,trades,(grid,equity,by_symbol)


def weekly_vector(trades,start,end):
    v=np.zeros(int(np.ceil((end-start)/(7*DAY))))
    for t in trades:
        k=min(len(v)-1,max(0,int((t['exit_time_ms']-start)//(7*DAY))))
        v[k]+=t['pnl_usd']
    return v


def redundancy(a,b,signals,weekly,same_symbol):
    sa,sb=signals[a],signals[b]
    intersection=len(sa&sb);union=len(sa|sb)
    jacc=intersection/union if union else 0.
    contain=intersection/min(len(sa),len(sb)) if sa and sb else 0.
    x,y=weekly[a],weekly[b]
    corr=float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else 0.
    joint_active=int(np.sum((x!=0)&(y!=0)))
    joint_losses=int(np.sum((x<0)&(y<0)));loss_union=int(np.sum((x<0)|(y<0)))
    losses=joint_losses/loss_union if loss_union else 0.
    reason=''
    if same_symbol and (jacc>=POLICY['entry_jaccard'] or contain>=POLICY['entry_containment']):reason='duplicate_entries'
    elif corr>=POLICY['weekly_pnl_correlation'] and joint_active>=POLICY['minimum_joint_active_weeks']:reason='correlated_weekly_pnl'
    elif losses>=POLICY['loss_week_jaccard'] and joint_losses>=POLICY['minimum_joint_loss_weeks']:reason='coincident_loss_weeks'
    return dict(reason=reason,entry_jaccard=jacc,entry_containment=contain,weekly_correlation=corr,
                joint_active_weeks=joint_active,joint_loss_weeks=joint_losses,loss_week_jaccard=losses)


def choose_basket(pretest,signals,weekly,events,bounds,prices):
    """Single ranked pass, up to three candidates per instrument; no Test access."""
    ranked=sorted((i for i,x in pretest.items() if x['rank'] is not None),key=lambda i:(-pretest[i]['rank'],i))
    dedup=[];audit=[]
    for i in ranked:
        for j in dedup:
            pair=redundancy(i,j,signals,weekly,pretest[i]['symbol']==pretest[j]['symbol'])
            if pair['reason']:
                audit.append(dict(id=i,status=pair['reason'],against_id=j,details=pair));break
        else:dedup.append(i)
    # One strongest independent candidate per available symbol, then add only
    # candidates that improve common-Validation portfolio behavior.
    selected=[];symbols=sorted({pretest[i]['symbol'] for i in dedup})
    for symbol in symbols:
        i=next(i for i in dedup if pretest[i]['symbol']==symbol)
        selected.append(i);audit.append(dict(id=i,status='symbol_seed',against_id=None,details={}))
    baseline,_,_=evaluate(selected,events,*bounds['validation'],prices)
    for i in dedup:
        if i in selected:continue
        if len(selected)>=POLICY['max_candidates'] or sum(pretest[j]['symbol']==pretest[i]['symbol'] for j in selected)>=POLICY['max_candidates_per_symbol']:
            audit.append(dict(id=i,status='basket_size_limit',against_id=None,details={}));continue
        trial,trades,_=evaluate(selected+[i],events,*bounds['validation'],prices)
        reason='no_incremental_validation_benefit'
        if (trial['total']>baseline['total']+1e-9 and trial['net_to_mtm_dd']>baseline['net_to_mtm_dd']+1e-9
                and trial['mtm_close_dd_usd']<=baseline['mtm_close_dd_usd']*POLICY['maximum_incremental_validation_dd_factor']):
            train,_,_=evaluate(selected+[i],events,*bounds['train'],prices)
            if train['total']>0:
                selected.append(i);baseline=trial;reason='added_validation_improvement'
        audit.append(dict(id=i,status=reason,against_id=None,details={k:trial[k] for k in ('total','mtm_close_dd_usd','net_to_mtm_dd')}))
    for i,v in pretest.items():
        if v['rank'] is None:audit.append(dict(id=i,status='insufficient_or_nonpositive_pretest_execution',against_id=None,details={}))
    return selected,audit,len(dedup)


def main():
    OUTPUT.mkdir(exist_ok=True);saved_runs.enable_history_compression(OUTPUT)
    results=json.loads(RESULTS.read_text(encoding='utf-8'))
    source=old.e.read_basket(old.INPUT);eligible=eligible_rows(results)
    lookup={r['id']:r for r in eligible}
    manifest=[dict(source_id=r['id'],symbol=r['symbol'],timeframe=r['timeframe'],direction=r['direction'],
                   pattern_key=r['pattern_key'],feature_suffix=r['feature_suffix'],horizon_bars=r['horizon'],
                   sl_atr=r['modes']['sl_tp']['sl'],tp_atr=r['modes']['sl_tp']['aux'],
                   **{f'{part}_{k}':r['modes']['sl_tp'][part][k] for part in ('train','validation','test') for k in ('n','ev')}) for r in eligible]
    csv_write(OUTPUT/'all_eligible.csv',manifest)
    dump(OUTPUT/'all_eligible.json',dict(criteria=CRITERIA,source_basket=str(old.INPUT),candidates=manifest))
    winner,cohorts=select_cohort(eligible,source)
    dump(OUTPUT/'cohorts.json',dict(chosen=winner,all=cohorts))
    cohort=[r for r in eligible if r['timeframe']==winner['timeframe']]
    assert winner['timeframe']=='M30','Mark-to-market implementation currently requires M30'
    originals=[source[r['id']] for r in cohort]
    bounds=dict(train=(max(int(r['data_first_time_ms']) for r in originals),min(ms(r['split_train_last_day'])+DAY for r in originals)),
                validation=(max(ms(r['split_train_last_day'])+DAY for r in originals),min(ms(r['split_validation_last_day'])+DAY for r in originals)),
                test=(max(ms(r['split_validation_last_day'])+DAY for r in originals),min(int(r['data_last_time_ms'])+1800000 for r in originals)))
    settings=old.e.read_settings(old.SOURCE/'settings.json');old.e.SUPPRESS_PROGRESS=True
    prices={};events={};time_events={};signals={};weekly={};pretest={}
    groups=collections.defaultdict(list)
    for r in cohort:
        row=source[r['id']]
        groups[(r['symbol'],row['split_train_last_day'],row['split_validation_last_day'],row['data_first_time_ms'])].append(r)
    for group,rows in sorted(groups.items()):
        symbol=group[0];history=old.History(symbol,'M30',[source[r['id']] for r in rows],settings)
        prices[symbol]=(history.times+1800000,history.prices[3])
        for r in rows:
            i=r['id'];row=source[i];m=r['modes']['sl_tp']
            entry,planned,sign=history.signals(row)
            valid=np.isfinite(history.atr[entry])&(history.atr[entry]>0)
            entry,planned,sign=entry[valid],planned[valid],sign[valid]
            _,_,pnls,exits,_=exit_grid.simulate(history.prices,entry,planned,sign,history.atr[entry],'sl_tp',NOTIONAL,COST,parameters=[(m['sl'],m['aux'])])
            period=history.period[entry]
            for p,name in ((1,'train'),(2,'validation'),(3,'test')):
                assert int(np.sum(period==p))==m[name]['n']
                assert abs(float(pnls[0,period==p].mean())-m[name]['ev'])<1e-7
            events[i]=[dict(candidate=i,symbol=symbol,entry_time_ms=int(history.times[a]),exit_time_ms=int(history.times[b]+1800000),
                            planned_exit_time_ms=int(history.times[c]+1800000),entry_price=float(history.prices[0][a]),sign=int(s),
                            pnl_usd=float(p),priority_score=0.) for a,b,c,s,p in zip(entry,exits[0],planned,sign,pnls[0])]
            time_events[i]=[dict(t,exit_time_ms=t['planned_exit_time_ms'],pnl_usd=float((history.prices[3][c]/t['entry_price']-1)*t['sign']*NOTIONAL-COST))
                            for t,c in zip(events[i],planned)]
            a,tr=basic(events[i],*bounds['train']);b,va=basic(events[i],*bounds['validation'])
            rank=rank_pretest(a,b)
            pretest[i]=dict(symbol=symbol,rank=None if rank is None else float(rank),train=a,validation=b)
            for t in events[i]+time_events[i]:t['priority_score']=float(rank) if rank is not None else -1.
            signals[i]={(t['entry_time_ms'],t['sign']) for t in events[i] if any(lo<=t['entry_time_ms'] and t['planned_exit_time_ms']<=hi for lo,hi in (bounds['train'],bounds['validation']))}
            weekly[i]=np.r_[weekly_vector(tr,*bounds['train']),weekly_vector(va,*bounds['validation'])]
        print(f'Reconstructed {symbol}: {len(rows)} candidates; total {len(events)}',flush=True)
        del history
    selected,audit,dedup_count=choose_basket(pretest,signals,weekly,events,bounds,prices)
    print('Frozen basket IDs',selected,flush=True)
    # Test is evaluated only after final IDs and priorities have been frozen.
    comparisons={};contributions=[];executed_components=[]
    for variant,ev in [('sl_tp',events),('time',time_events)]:
        comparisons[variant]={}
        for period,(start,end) in bounds.items():
            metrics,trades,(grid,equity,by_symbol)=evaluate(selected,ev,start,end,prices)
            metrics['double_cost_net']=metrics['total']-COST*metrics['n']
            metrics['double_cost_return_pct']=metrics['double_cost_net']/100
            comparisons[variant][period]=metrics
            csv_write(OUTPUT/f'{variant}_{period}_trades.csv',trades)
            daily=np.r_[np.flatnonzero(np.diff(grid//DAY)!=0),len(grid)-1]
            csv_write(OUTPUT/f'{variant}_{period}_daily_equity.csv',[dict(time=iso(int(grid[k])),equity=float(equity[k])) for k in daily])
            for symbol in sorted(prices):
                t=[x for x in trades if x['symbol']==symbol];p=np.array([x['pnl_usd'] for x in t])
                contributions.append(dict(variant=variant,period=period,symbol=symbol,n=len(t),net=float(p.sum()),
                                          gross_loss=float(-p[p<0].sum()),ev=float(p.mean()) if len(p) else 0.))
            for i in selected:
                pnls=np.array([t['pnl_usd'] for t in trades if t['candidate']==i])
                executed_components.append(dict(variant=variant,period=period,source_id=i,symbol=lookup[i]['symbol'],
                                                 n=len(pnls),net=float(pnls.sum()),ev=float(pnls.mean()) if len(pnls) else 0.))
    pairs=[]
    for pos,i in enumerate(selected):
        for j in selected[pos+1:]:pairs.append(dict(id_a=i,id_b=j,**redundancy(i,j,signals,weekly,pretest[i]['symbol']==pretest[j]['symbol'])))
    csv_write(OUTPUT/'pairwise_pretest.csv',pairs);csv_write(OUTPUT/'contributions.csv',contributions)
    csv_write(OUTPUT/'executed_components.csv',executed_components)
    csv_write(OUTPUT/'selected_candidates.csv',[dict(next(x for x in manifest if x['source_id']==i),priority=pretest[i]['rank']) for i in selected])
    dump(OUTPUT/'selection_audit.json',audit);dump(OUTPUT/'pretest_metrics.json',pretest)
    components=[]
    for i in selected:
        r=lookup[i];row=dict(source[i]);m=r['modes']['sl_tp']
        row.update(backtest_sl_atr=m['sl'],backtest_tp_atr=m['aux'],backtest_status='research_only_pending_tick_validation',backtest_signature='')
        components.append(dict(source_id=i,priority=pretest[i]['rank'],signal_definition=row,
                               exit=dict(mode='sl_tp',sl_atr=m['sl'],tp_atr=m['aux'],maximum_horizon_bars=r['horizon']),
                               original_sample_metrics=m,common_pretest_execution=pretest[i]))
    bundle=dict(schema='timepatern_research_basket_v1',research_only=True,autotrade_enabled=False,
                source_basket=str(old.INPUT),source_sha256=hashlib.sha256(old.INPUT.read_bytes()).hexdigest(),
                criteria=CRITERIA,selection_policy=POLICY,notional_per_position=NOTIONAL,round_trip_cost=COST,
                maximum_positions_per_symbol=1,maximum_total_positions=3,candidates=components)
    dump(OUTPUT/'basket_research.json',bundle)
    summary=dict(eligible=len(eligible),by_symbol=dict(collections.Counter(r['symbol'] for r in eligible)),
                 cohort=winner,pretest_executable=sum(v['rank'] is not None for v in pretest.values()),
                 after_dedup=dedup_count,selected_ids=selected,selected_count=len(selected),policy=POLICY,
                 periods={k:dict(start=iso(a),end=iso(b)) for k,(a,b) in bounds.items()},comparisons=comparisons,
                 contributions=contributions,selection_counts=dict(collections.Counter(x['status'] for x in audit)))
    dump(OUTPUT/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
