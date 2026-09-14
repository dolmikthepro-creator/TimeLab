"""Offline paired exit comparison for every row in the user-selected basket."""
import collections
from datetime import datetime, timezone
import hashlib
import heapq
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as e, saved_runs
from research import exit_grid
from research.select_basket_candidates import selection_reason

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'x64/Release/data'
INPUT=ROOT/'reports/basket_selection_ev_factor2_test150_2026-09-13/basket.json'
OUTPUT=ROOT/'reports/exit_comparison_2026-09-13'
SOURCE=DATA/'history/2026-09-13_11-47-50_148_analysis_22576_0'
MODES=('time','stop_only','sl_tp','trailing')


def stats(pnl):
    if not len(pnl): return dict(n=0,ev=0.,total=0.,dd=0.,pf=0.,positive_folds_pct=0.)
    equity=np.r_[0.,np.cumsum(pnl)]
    profit=float(pnl[pnl>0].sum()); loss=-float(pnl[pnl<0].sum())
    return dict(n=len(pnl),ev=float(pnl.mean()),total=float(pnl.sum()),
                dd=float((np.maximum.accumulate(equity)-equity).max()),
                pf=profit/loss if loss>0 else (999. if profit>0 else 0.),
                positive_folds_pct=float(np.mean([x.mean()>0 for x in np.array_split(pnl,min(4,len(pnl)))])*100))


def choose_train(sl,aux,pnl,mask,atr,entry_prices,mode,notional):
    if mode=='time': return 0,1.,100.
    risk=notional*sl[:,None]*atr[mask][None,:]/entry_prices[mask][None,:]
    avg_r=np.mean(pnl[:,mask]/risk,axis=1)
    wins=np.mean(pnl[:,mask]>0,axis=1)
    width=len(exit_grid.GRID)
    best=None
    for g in range(len(sl)):
        if mode=='stop_only':
            neighbors=avg_r[max(0,g-1):min(width,g+2)]
        else:
            a,b=divmod(g,width)
            neighbors=avg_r.reshape(width,width)[max(0,a-1):min(width,a+2),max(0,b-1):min(width,b+2)].ravel()
        median=float(np.median(neighbors)); positive=float(np.mean(neighbors>0)*100)
        quality=(median,positive,float(avg_r[g]),float(wins[g]))
        if best is None or quality>best[0]: best=(quality,g,median,positive)
    return best[1:]


class History:
    def __init__(self, symbol, tf, rows, settings):
        self.symbol,self.tf,self.settings=symbol,tf,settings
        self.minutes=e.TF_MINUTES[tf]
        if tf=='TICK':
            bars,_=e.fetch_tick_bars([symbol],tf,settings['tick_store_path'],None,None,0.,1.)
            bars=bars[symbol]
        else: bars=e.read_mt5_cache(DATA/'mt5_cache',symbol,tf)
        low,high=int(rows[0]['data_first_time_ms']),int(rows[0]['data_last_time_ms'])
        self.bars=[b for b in bars if low<=b['time']<=high]
        assert self.bars and self.bars[0]['time']==low and self.bars[-1]['time']==high,(symbol,tf,'history boundaries')
        self.times=np.array([b['time'] for b in self.bars],np.int64)
        self.days=self.times.astype('datetime64[ms]').astype('datetime64[D]').astype(str)
        self.minute=(self.times//60000)%1440
        self.prices=tuple(np.array([float(b[k]) for b in self.bars]) for k in ('open','high','low','close'))
        self.atr=np.array([np.nan]+[float(x) if x is not None else np.nan for x in e.compute_atr_price_values(self.bars,self.minutes)[:-1]])
        self.period=np.where(self.days<=rows[0]['split_train_last_day'],1,np.where(self.days<=rows[0]['split_validation_last_day'],2,3))
        assert all((r['split_train_last_day'],r['split_validation_last_day'],r['data_first_time_ms'],r['data_last_time_ms']) ==
                   (rows[0]['split_train_last_day'],rows[0]['split_validation_last_day'],rows[0]['data_first_time_ms'],rows[0]['data_last_time_ms']) for r in rows)
        self.train_end=int(np.flatnonzero(self.period!=1)[0])
        self.features=None;self.feature_ids=None;self.feature_specs={};self.suffixes={};self.patterns={};self.catalogues={};self.leaders={}

    def local_signals(self,row):
        n=int(row['pattern_key'].rsplit('_',1)[1]); stem=row['pattern_key'].rsplit('_',1)[0]
        bit=('close_up','close_down','bullish','bearish','impulse_up','impulse_down','squeeze','wide').index(stem)
        if n not in self.patterns:
            thresholds,entries=e.prepare_local_pattern_entries(self.prices,n,self.train_end,len(self.bars)-2)
            self.patterns[n]=(thresholds,np.frombuffer(entries.indices,dtype=np.uint32),np.frombuffer(entries.codes,dtype=np.uint8))
        thresholds,indices,codes=self.patterns[n]
        frozen=tuple(float(row[k]) for k in ('pattern_impulse_threshold','pattern_squeeze_threshold','pattern_wide_threshold'))
        assert np.allclose(thresholds,frozen,rtol=1e-12,atol=1e-15),(row['pattern_key'],'thresholds differ')
        end=indices[(codes&(1<<bit))!=0].astype(np.int64)
        suffix=row['feature_suffix']
        if suffix!='base':
            if self.features is None:
                bounds=tuple(float(row[k]) for k in ('feature_atr_low_bound','feature_atr_high_bound'))
                self.features,_=e.build_local_features(self.bars,self.minutes,calibration_end=self.train_end,frozen_atr_bounds=bounds)
                self.feature_ids=np.array([id(f) for f in self.features],np.int64)
                self.feature_specs={id(f):{v['suffix'] for v in e.local_feature_variants(f)} for f in self.features}
            if suffix not in self.suffixes:
                ids=[i for i,values in self.feature_specs.items() if suffix in values]
                self.suffixes[suffix]=np.isin(self.feature_ids,ids)
            end=end[self.suffixes[suffix][end]]
        horizon=int(row['horizon_bars'])
        entry=end+1;planned=end+horizon
        valid=planned<len(self.bars)
        entry,planned=entry[valid],planned[valid]
        if self.minutes<1440:
            valid=(self.minute[entry]>=e.LIQUID_START_MINUTE)&(self.minute[entry]+horizon*self.minutes<=e.LIQUID_END_MINUTE)
            entry,planned=entry[valid],planned[valid]
        return entry,planned,np.full(len(entry),1 if row['direction']=='LONG' else -1,np.int8)

    def catalogue_signals(self,row):
        mode=row['analysis_mode']
        if mode not in self.catalogues:
            if mode=='ev_patterns': patterns=e.ev_patterns.patterns_from_events(e.ev_patterns.detect(self.bars,self.minutes),len(self.bars))
            else:
                clean,patterns=e.pattern_search_masks(self.bars,self.minutes)
                assert len(clean)==len(self.bars)
            self.catalogues[mode]=patterns
        spec=self.catalogues[mode][row['pattern_key']];horizon=int(row['horizon_bars'])
        entries=[];planned=[];signs=[];last=-1
        for end in np.flatnonzero(spec['mask']):
            entry,exit=int(end+1),int(end+horizon)
            if exit>=len(self.bars):continue
            if mode=='ev_patterns':
                if not e.flags.valid_span(self.times,int(end),exit,self.minutes):continue
            elif self.times[exit]-self.times[end]!=horizon*self.minutes*60000:continue
            if not e.local_trade_time_allowed(self.bars[entry],self.minutes,horizon):continue
            if self.period[entry]!=self.period[exit] or entry<=last:continue
            last=exit
            sign=int(spec['event_sign'][end])
            if not sign:continue
            entries.append(entry);planned.append(exit);signs.append(sign)
        entries=np.array(entries,np.int64);planned=np.array(planned,np.int64);signs=np.array(signs,np.int8)
        behavior=spec.get('fixed_relation','')
        if behavior not in ('CONTINUATION','REVERSAL'):
            raw=(self.prices[3][planned]-self.prices[0][entries])/self.prices[0][entries]*signs
            behavior='CONTINUATION' if sum(raw[self.period[entries]==1])>=0 else 'REVERSAL'
        if behavior=='REVERSAL':signs=-signs
        return entries,planned,signs

    def signals(self,row):
        mode=row['analysis_mode']
        if mode=='local_nbar':entry,planned,signs=self.local_signals(row)
        elif mode in ('ev_patterns','pattern_search'):entry,planned,signs=self.catalogue_signals(row)
        else:
            related=None
            if mode=='cross_asset_lead_lag':
                symbol=row['leader_symbol']
                if symbol not in self.leaders:self.leaders[symbol]=e.read_mt5_cache(DATA/'mt5_cache',symbol,self.tf)
                related=self.leaders[symbol]
            trades=e.candidate_trades(row,self.bars,self.settings,related)
            entry=np.array([t[0] for t in trades],np.int64);planned=np.array([t[1] for t in trades],np.int64)
            signs=np.full(len(entry),1 if row['direction']=='LONG' else -1,np.int8)
        valid=(self.period[entry]==self.period[planned])&(self.prices[0][entry]>0)
        return entry[valid],planned[valid],signs[valid]


def compare_row(history,row,cost,notional,representative=False):
    entries,planned,signs=history.signals(row)
    raw=(history.prices[3][planned]-history.prices[0][entries])/history.prices[0][entries]*signs*notional-cost
    period=history.period[entries]
    for p,count_key,ev_key in ((1,'in_obs','ev_in_usd'),(2,'validation_obs','ev_validation_usd'),(3,'out_obs','ev_oos_usd')):
        pnls=raw[period==p]
        assert len(pnls)==int(row[count_key]),(row['symbol'],row['timeframe'],row['pattern_key'],row['feature_suffix'],p,'count',len(pnls),row[count_key])
        assert abs(pnls.mean()-float(row[ev_key]))<.00001,(row['pattern_key'],p,'EV',pnls.mean(),row[ev_key])
    valid=np.isfinite(history.atr[entries])&(history.atr[entries]>0)
    dropped=int((~valid).sum())
    entries,planned,signs,period=entries[valid],planned[valid],signs[valid],period[valid]
    atr=history.atr[entries];entry_prices=history.prices[0][entries]
    summary={'id':row['_id'],'symbol':row['symbol'],'timeframe':row['timeframe'],'analysis_mode':row['analysis_mode'],
             'pattern_key':row['pattern_key'],'feature_suffix':row['feature_suffix'],'direction':row['direction'],
             'horizon':row['horizon_bars'],'score':float(row['score']),'dropped_without_atr':dropped,'modes':{}}
    events={};pretest=set(history.times[entries[period!=3]].tolist())
    for mode in MODES:
        sl,aux,pnl,exits,amb=exit_grid.simulate(history.prices,entries,planned,signs,atr,mode,notional,cost)
        chosen,plateau,positive=choose_train(sl,aux,pnl,period==1,atr,entry_prices,mode,notional)
        selected=pnl[chosen]
        result={name:stats(selected[period==p]) for p,name in ((1,'train'),(2,'validation'),(3,'test'))}
        result.update(sl=float(sl[chosen]) if mode!='time' else None,aux=float(aux[chosen]) if mode in ('sl_tp','trailing') else None,
                      plateau_avg_r=plateau,plateau_positive_pct=positive,ambiguous_test=int(amb[chosen,period==3].sum()),
                      test_stress_ev=float(selected[period==3].mean()-cost))
        result['development_pass']=result['train']['ev']>0 and result['validation']['ev']>0 and positive>=60 and result['validation']['positive_folds_pct']>=60
        result['user_criteria_pass']=not selection_reason(dict(ev_in_usd=result['train']['ev'],ev_validation_usd=result['validation']['ev'],ev_oos_usd=result['test']['ev'],out_obs=result['test']['n']))
        summary['modes'][mode]=result
        if representative:
            mask=period==3
            events[mode]=[dict(candidate=row['_id'],symbol=row['symbol'],timeframe=row['timeframe'],direction='LONG' if sign>0 else 'SHORT',
                               entry_time_ms=int(history.times[entry]),exit_time_ms=int(history.times[exit]+history.minutes*60000),
                               pnl_usd=float(value),priority_score=float(row['score']))
                          for entry,exit,sign,value in zip(entries[mask],exits[chosen,mask],signs[mask],selected[mask])]
    summary['test_start_ms']=int(history.times[history.period==3][0]);summary['test_end_ms']=int(history.times[-1]+history.minutes*60000)
    return summary,events,pretest


def portfolio(events,common_start,common_end):
    equity=peak=10000.;dd=0.;active=[];by_symbol=collections.Counter();accepted=[];rejected=0
    def settle(item):
        nonlocal equity,peak,dd
        equity+=item['pnl_usd'];peak=max(peak,equity);dd=max(dd,(peak-equity)/peak*100)
        by_symbol[item['symbol']]-=1
        accepted.append(dict(item,equity=equity))
    ordered=sorted((x for x in events if x['entry_time_ms']>=common_start and x.get('planned_exit_time_ms',x['exit_time_ms'])<=common_end),
                   key=lambda x:(x['entry_time_ms'],-x['priority_score'],x['candidate']))
    for i,event in enumerate(ordered):
        while active and active[0][0]<=event['entry_time_ms']:settle(heapq.heappop(active)[2])
        if by_symbol[event['symbol']] or len(active)>=5:rejected+=1;continue
        by_symbol[event['symbol']]+=1;heapq.heappush(active,(event['exit_time_ms'],i,event))
    while active:settle(heapq.heappop(active)[2])
    metrics=stats(np.array([x['pnl_usd'] for x in accepted]))
    metrics.update(ending_equity=equity,return_pct=(equity/10000-1)*100,drawdown_pct=dd,rejected_conflicts=rejected)
    return metrics,accepted


def finalize(rows,results,representatives,rep_events,rep_signals):
    summaries={}
    for mode in MODES:
        values=[r['modes'][mode] for r in results]
        pairs=list(zip(results,values))
        summaries[mode]=dict(candidates=len(values),positive_test=sum(v['test']['ev']>0 for v in values),
                            median_test_ev=float(np.median([v['test']['ev'] for v in values])),
                            median_test_dd=float(np.median([v['test']['dd'] for v in values])),
                            improved_test_ev=sum(v['test']['ev']>r['modes']['time']['test']['ev']+1e-9 for r,v in pairs),
                            reduced_test_dd=sum(v['test']['dd']<r['modes']['time']['test']['dd']-1e-9 for r,v in pairs),
                            improved_ev_and_dd=sum(v['test']['ev']>r['modes']['time']['test']['ev']+1e-9 and v['test']['dd']<r['modes']['time']['test']['dd']-1e-9 for r,v in pairs),
                            development_pass=sum(v['development_pass'] for v in values),user_criteria_pass=sum(v['user_criteria_pass'] for v in values),
                            positive_stress_test=sum(v['test_stress_ev']>0 for v in values))
    lookup={r['id']:r for r in results};byid={r['_id']:r for r in rows}
    ids=[i for i in representatives if i in lookup]
    duplicate=e.pretest_duplicate_map([byid[i] for i in ids],[set(rep_signals[str(i)]) for i in ids])
    kept=[i for pos,i in enumerate(ids) if pos not in duplicate]
    common_start=max(lookup[i]['test_start_ms'] for i in kept);common_end=min(lookup[i]['test_end_ms'] for i in kept)
    portfolios={}
    planned={(i,x['entry_time_ms']):x['exit_time_ms'] for i in kept for x in rep_events[str(i)]['time']}
    for mode in MODES:
        # Eligibility at the period boundary must depend on the original horizon,
        # not on a future stop hit that happens to close the trade sooner.
        events=[dict(x,planned_exit_time_ms=planned[(i,x['entry_time_ms'])]) for i in kept for x in rep_events[str(i)][mode]]
        metrics,trades=portfolio(events,common_start,common_end)
        portfolios[mode]=metrics
        (OUTPUT/f'portfolio_{mode}_trades.json').write_text(json.dumps(trades,separators=(',',':')),encoding='utf-8')
    summary=dict(total_requested=len(rows),total_simulated=len(results),modes=summaries,
                 representatives_before_dedup=len(ids),representatives_after_dedup=len(kept),representative_ids=kept,
                 common_test_start=datetime.fromtimestamp(common_start/1000,timezone.utc).isoformat(),
                 common_test_end=datetime.fromtimestamp(common_end/1000,timezone.utc).isoformat(),portfolios=portfolios,
                 method='Same original entries, fixed $5000 notional and $0.85 cost. Train-only robust parameter plateau in average R; no Test optimization. Frozen representative basket; at most one position per symbol. Realized equity only; not mark-to-market, no swaps. Historical Test was used in original selection.')
    (OUTPUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUTPUT/'all_results.json').write_text(json.dumps(results,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def main():
    OUTPUT.mkdir(exist_ok=True);saved_runs.enable_history_compression(OUTPUT)
    rows=e.read_basket(INPUT);settings=e.read_settings(SOURCE/'settings.json');e.SUPPRESS_PROGRESS=True
    notional=float(settings['margin_usd'])*float(settings['leverage']);cost=e.estimated_round_trip_cost(settings,notional)
    groups=collections.defaultdict(list);families={}
    for i,row in enumerate(rows):
        row['_id']=i
        provenance=tuple(row[k] for k in ('split_train_last_day','split_validation_last_day','data_first_time_ms','data_last_time_ms'))
        groups[(row['symbol'],row['timeframe'],*provenance)].append(row)
        family=(row['symbol'],row['timeframe'],row['analysis_mode'],row['direction'],re.sub(r'_\d+$','',row['pattern_key']))
        if family not in families or float(row['score'])>float(families[family]['score']):families[family]=row
    representatives={r['_id'] for r in families.values()}
    results=[];rep_events={};rep_signals={};start=time.perf_counter()
    for group,candidates in sorted(groups.items()):
        tag=hashlib.sha256(repr(group[2:]).encode()).hexdigest()[:8]
        checkpoint=OUTPUT/('_'.join(group[:2])+'_'+tag+'.json')
        legacy=OUTPUT/('_'.join(group[:2])+'.json')
        if not checkpoint.exists() and legacy.exists():
            value=json.loads(legacy.read_text(encoding='utf-8'))
            if {r['id'] for r in value['results']}=={r['_id'] for r in candidates}:
                checkpoint=legacy
        if checkpoint.exists():
            value=json.loads(checkpoint.read_text(encoding='utf-8'));results.extend(value['results']);rep_events.update(value['events']);rep_signals.update(value['signals']);continue
        print(f'Preparing {group}: {len(candidates)} candidates',flush=True)
        history=History(*group[:2],candidates,settings);found=[];events={};signals={}
        for i,row in enumerate(candidates):
            result,ev,sig=compare_row(history,row,cost,notional,row['_id'] in representatives)
            found.append(result)
            if ev:events[str(row['_id'])]=ev;signals[str(row['_id'])]=sorted(sig)
            if i%100==0:print(f'{group}: {i+1}/{len(candidates)}; elapsed {time.perf_counter()-start:.1f}s',flush=True)
        value=dict(results=found,events=events,signals=signals)
        checkpoint.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
        results.extend(found);rep_events.update(events);rep_signals.update(signals)
        del history
    finalize(rows,results,representatives,rep_events,rep_signals)


if __name__=='__main__':main()
