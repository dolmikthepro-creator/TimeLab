"""Read-only tick execution audit of the frozen seven-pattern basket.

Streams existing daily Parquet files; no tick copying, orders or parameter tuning.
"""
import collections
import heapq
import json
import math
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import compare_basket_exits as old, exit_grid
from research import compound_basket_equity as compound
from research.tick_recheck_weekday import indexed_files
from research.build_sl_tp_basket import dump, csv_write, ms, iso, DAY
from bridge import saved_runs

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/sl_tp_basket_2026-09-14'
OUTPUT=ROOT/'reports/tick_basket_2026-09-14'
STEP=1800000
START=ms('2026-04-01');END=ms('2026-09-12')
SYMBOLS=('GBPUSD','USDJPY','XAUUSD')
SLIPPAGE=.1/10000  # adverse 0.1 bp each market fill; limit TP at its level
COMMISSION=7.  # round trip USD per lot, inherited research assumption


class Tape:
    def __init__(self,time,bid,ask):
        valid=np.isfinite(bid)&np.isfinite(ask)&(bid>0)&(ask>=bid)&(time>0)
        self.invalid=int((~valid).sum());self.time,self.bid,self.ask=time[valid],bid[valid],ask[valid]
        if np.any(np.diff(self.time)<0):
            order=np.argsort(self.time,kind='stable');self.time,self.bid,self.ask=(x[order] for x in (self.time,self.bid,self.ask))
        # The last update at a millisecond is the quote used across instruments.
        # Execution scans all updates, including earlier same-ms touches.
    def quote(self,t):
        k=int(np.searchsorted(self.time,t,side='right'))-1
        if k<0:raise ValueError('Quote unavailable before sizing')
        return float(self.bid[k]),float(self.ask[k])


def load_tape(path):
    q=pq.read_table(path,columns=['time_msc','bid','ask'])
    return Tape(*(q[k].to_numpy() for k in ('time_msc','bid','ask')))


def contract_snapshot():
    ok,messages=old.e.initialize_ic_markets_mt5()
    if not ok:raise RuntimeError('; '.join(messages))
    try:
        account=old.e.mt5.account_info()
        if account.currency!='USD':raise ValueError('USD account is required for this comparison')
        contracts={}
        for s in SYMBOLS:
            info=old.e.mt5.symbol_info(s)
            contracts[s]={k:getattr(info,k) for k in ('trade_contract_size','volume_min','volume_step','volume_max',
                                                      'trade_tick_size','currency_base','currency_profit','trade_stops_level','point')}
        return dict(server=account.server,currency=account.currency,commission_assumption=COMMISSION,
                    contracts=contracts,source='current contract specifications; no account identifiers or trades read')
    finally:old.e.mt5.shutdown()


def prepare_signals():
    bundle=json.loads((SOURCE/'basket_research.json').read_text(encoding='utf-8'))
    settings=old.e.read_settings(old.SOURCE/'settings.json');groups=collections.defaultdict(list)
    for candidate in bundle['candidates']:groups[candidate['signal_definition']['symbol']].append(candidate)
    signals=[];bars={};lookup={}
    for symbol,components in groups.items():
        h=old.History(symbol,'M30',[x['signal_definition'] for x in components],settings)
        bars[symbol]=h.bars;lookup[symbol]={int(x['time']):x for x in h.bars}
        for c in components:
            row=c['signal_definition'];entry,planned,sign=h.signals(row)
            mask=(h.times[entry]>=START)&(h.times[planned]+STEP<=END)&np.isfinite(h.atr[entry])&(h.atr[entry]>0)
            entry,planned,sign=entry[mask],planned[mask],sign[mask];atr=h.atr[entry]
            sl,tp=c['exit']['sl_atr'],c['exit']['tp_atr']
            _,_,pnl,exits,_=exit_grid.simulate(h.prices,entry,planned,sign,atr,'sl_tp',parameters=[(sl,tp)])
            for k,(a,z,d,vol) in enumerate(zip(entry,planned,sign,atr)):
                signals.append(dict(candidate=c['source_id'],symbol=symbol,scheduled=int(h.times[a]),deadline=int(h.times[z]+STEP),
                                    sign=int(d),atr=float(vol),sl=sl,tp=tp,priority_score=c['priority'],
                                    entry_price=float(h.prices[0][a]),candle_exit=int(h.times[exits[0,k]]+STEP),
                                    candle_pnl=float(pnl[0,k])))
    return signals,bars,lookup,settings


def audit_tape(tape,lookup,tick_size,day):
    buckets=tape.time//STEP*STEP;starts=np.r_[0,np.flatnonzero(np.diff(buckets))+1];ends=np.r_[starts[1:],len(buckets)]
    found={};max_error=[];exact=0
    for a,z in zip(starts,ends):
        key=int(buckets[a]);v=tape.bid[a:z]
        prices=(v[0],float(v.max()),float(v.min()),v[-1]);row=lookup.get(key)
        if row is None:continue
        err=max(abs(float(x)-float(row[k])) for x,k in zip(prices,('open','high','low','close')))
        found[key]=err;max_error.append(err/tick_size);exact+=err<tick_size*.1
    expected={t for t in lookup if day<=t<day+DAY}
    bad={t for t,error in found.items() if error>tick_size*3.01}|(expected-set(found))
    in_session=(tape.time>=day+2*3600000)&(tape.time<day+23*3600000)
    session=tape.time[in_session];spread=(tape.ask[in_session]-tape.bid[in_session])/tape.bid[in_session]*10000
    result=dict(ticks=len(tape.time),invalid=tape.invalid,first=iso(int(tape.time[0])),last=iso(int(tape.time[-1])),
                matched_bars=len(found),exact_ohlc_bars=int(exact),missing_bars=len(expected-set(found)),bad_bars=len(bad),
                median_max_ohlc_error_ticks=float(np.median(max_error)) if max_error else None,
                median_spread_bps=float(np.median(spread)) if len(spread) else None,
                max_session_gap_seconds=float(np.diff(session).max()/1000) if len(session)>1 else None)
    return result,bad


def availability_reason(signal,tape):
    a=int(np.searchsorted(tape.time,signal['scheduled'],side='left'));z=int(np.searchsorted(tape.time,signal['deadline'],side='left'))
    if a>=len(tape.time) or z>=len(tape.time):return 'no_entry_or_deadline_tick'
    if tape.time[a]-signal['scheduled']>60000 or tape.time[z]-signal['deadline']>60000:return 'entry_or_deadline_gap_over_60s'
    return ''


def coverage_reason(signal,tape,bad):
    reason=availability_reason(signal,tape)
    if reason:return reason
    if any(signal['scheduled']<=t<signal['deadline'] for t in bad):return 'missing_or_mismatched_m30_in_trade_window'
    return ''


def tick_outcome(signal,tape,mode,price_step=0.):
    a=int(np.searchsorted(tape.time,signal['scheduled'],side='left'))
    z=int(np.searchsorted(tape.time,signal['deadline'],side='left'))
    sign=signal['sign'];entry=float(tape.ask[a] if sign>0 else tape.bid[a])*(1+sign*SLIPPAGE)
    stop=entry-sign*signal['sl']*signal['atr'];target=entry+sign*signal['tp']*signal['atr']
    if price_step>0:stop=round(stop/price_step)*price_step;target=round(target/price_step)*price_step
    quote=tape.bid if sign>0 else tape.ask;idx=z;reason='time'
    if mode=='sl_tp':
        path=quote[a:z+1]
        stopped=path<=stop if sign>0 else path>=stop
        target_hit=path>=target if sign>0 else path<=target
        hits=np.flatnonzero(stopped|target_hit)
        if len(hits):
            j=int(hits[0]);idx=a+j;reason='sl' if stopped[j] else 'tp'
    fill=target if reason=='tp' else float(quote[idx])*(1-sign*SLIPPAGE)
    return dict(signal,entry_time_ms=int(tape.time[a]),exit_time_ms=int(tape.time[idx]),entry_fill=entry,exit_fill=fill,
                exit_bid=float(tape.bid[idx]),exit_ask=float(tape.ask[idx]),exit_reason=reason,
                entry_spread_bps=float((tape.ask[a]-tape.bid[a])/tape.bid[a]*10000))


def dollar_pnl(symbol,sign,entry,exit,bid,ask,units):
    value=(exit-entry)*sign*units
    if symbol=='USDJPY':value=value/np.where(value>=0,ask,bid)
    return value


def lots_for_margin(symbol,equity,fill,spec,rounded):
    # USDJPY base currency is already USD. The others are priced in USD.
    per_lot=spec['trade_contract_size']*(1. if symbol=='USDJPY' else fill)
    lots=equity/per_lot  # 1% margin * 100 leverage = equity nominal
    if rounded:
        lots=math.floor((lots+1e-12)/spec['volume_step'])*spec['volume_step']
        if lots+1e-12<spec['volume_min']:return 0.,per_lot
        lots=min(lots,spec['volume_max'])
    return lots,per_lot


class Replay:
    def __init__(self,contracts,rounded,mode):
        self.contracts=contracts;self.rounded=rounded;self.mode=mode
        self.balance=5000.;self.peak=5000.;self.dd=0.;self.dd_pct=0.;self.trades=[];self.points=[];self.rejected=collections.Counter()
    def day(self,signals,tapes,day):
        start_balance=self.balance;active={};accepted=[]
        def settle(t):
            for s,p in list(active.items()):
                if p['exit_time_ms']<=t:
                    self.balance+=p['gross_pnl'];del active[s]
        ordered=sorted((tick_outcome(x,tapes[x['symbol']],self.mode,self.contracts[x['symbol']].get('trade_tick_size',0.)) for x in signals),key=lambda x:(x['entry_time_ms'],-x['priority_score'],x['candidate']))
        for event in ordered:
            t=event['entry_time_ms'];symbol=event['symbol'];settle(t)
            if symbol in active:self.rejected['position_conflict']+=1;continue
            equity=self.balance
            for s,p in active.items():
                bid,ask=tapes[s].quote(t);exit=bid if p['sign']>0 else ask
                equity+=float(dollar_pnl(s,p['sign'],p['entry_fill'],exit,bid,ask,p['units']))
            spec=self.contracts[symbol];lots,per_lot=lots_for_margin(symbol,equity,event['entry_fill'],spec,self.rounded)
            if not lots:self.rejected['minimum_lot_exceeds_1pct_margin']+=1;continue
            units=lots*spec['trade_contract_size'];commission=COMMISSION*lots;margin=lots*per_lot/100
            used=sum(p['margin'] for p in active.values())
            if margin+commission>equity-used:raise ValueError('Insufficient total margin')
            gross=float(dollar_pnl(symbol,event['sign'],event['entry_fill'],event['exit_fill'],event['exit_bid'],event['exit_ask'],units))
            position=dict(event,equity_at_entry=equity,lots=lots,units=units,margin=margin,commission=commission,
                          gross_pnl=gross,net_pnl=gross-commission)
            self.balance-=commission;active[symbol]=position;accepted.append(position)
        settle(day+DAY+1)
        assert not active,'Overnight positions require next-day tape and swap handling'
        self.trades.extend(accepted)
        if not accepted:
            self.points.append(dict(time_ms=day+DAY,time=iso(day+DAY),equity=self.balance,drawdown_pct=(self.peak-self.balance)/self.peak*100));return
        begin=min(x['entry_time_ms'] for x in accepted);finish=max(x['exit_time_ms'] for x in accepted)
        times=np.unique(np.concatenate([t.time[(t.time>=begin)&(t.time<=finish)] for t in tapes.values()]+[np.array([begin,finish])]))
        delta=np.zeros(len(times))
        for p in accepted:
            a=int(np.searchsorted(times,p['entry_time_ms']));z=int(np.searchsorted(times,p['exit_time_ms']))
            tape=tapes[p['symbol']];indices=np.searchsorted(tape.time,times[a:z],side='right')-1
            bid,ask=tape.bid[indices],tape.ask[indices];exit=bid if p['sign']>0 else ask
            marks=dollar_pnl(p['symbol'],p['sign'],p['entry_fill'],exit,bid,ask,p['units'])-p['commission']
            previous=0.
            if len(marks):
                delta[a]+=marks[0];delta[a+1:z]+=np.diff(marks);previous=marks[-1]
            delta[z]+=p['net_pnl']-previous
        equity=start_balance+np.cumsum(delta)
        assert abs(equity[-1]-self.balance)<1e-5
        peaks=np.maximum.accumulate(np.r_[self.peak,equity])[1:];dd=peaks-equity;pct=dd/peaks*100
        self.peak=float(peaks[-1]);self.dd=max(self.dd,float(dd.max()));self.dd_pct=max(self.dd_pct,float(pct.max()))
        # Retain 5-minute endpoints and daily extrema, not millions of raw ticks.
        take=np.unique(np.r_[0,np.flatnonzero(np.diff(times//300000)),len(times)-1,np.argmax(equity),np.argmin(equity),np.argmax(pct)])
        self.points.extend(dict(time_ms=int(times[k]),time=iso(int(times[k])),equity=float(equity[k]),drawdown_pct=float(pct[k])) for k in take)
    def summary(self):
        pnl=np.array([x['net_pnl'] for x in self.trades]);loss=-pnl[pnl<0].sum()
        return dict(ending_equity=self.balance,net_profit=self.balance-5000,return_pct=(self.balance/5000-1)*100,
                    trades=len(pnl),ev=float(pnl.mean()) if len(pnl) else 0.,max_drawdown_usd=self.dd,max_drawdown_pct=self.dd_pct,
                    profit_factor=float(pnl[pnl>0].sum()/loss) if loss else None,total_commission=sum(x['commission'] for x in self.trades),
                    rejected=dict(self.rejected),exits=dict(collections.Counter(x['exit_reason'] for x in self.trades)),
                    by_symbol={s:dict(n=sum(t['symbol']==s for t in self.trades),net=sum(t['net_pnl'] for t in self.trades if t['symbol']==s)) for s in SYMBOLS})


def main():
    OUTPUT.mkdir(exist_ok=True);saved_runs.enable_history_compression(OUTPUT)
    snapshot=contract_snapshot();dump(OUTPUT/'contract_snapshot.json',snapshot)
    signals,bars,lookup,settings=prepare_signals();root=Path(settings['tick_store_path'])
    files={s:dict(indexed_files(root,s,'2026-04-01','2026-09-11')) for s in SYMBOLS}
    common=sorted(set.intersection(*(set(v) for v in files.values())))
    byday=collections.defaultdict(list)
    for x in signals:byday[iso(x['scheduled'])[:10]].append(x)
    engines={'tick_sl_tp_fractional':Replay(snapshot['contracts'],False,'sl_tp'),
             'tick_sl_tp_lots':Replay(snapshot['contracts'],True,'sl_tp'),
             'tick_sl_tp_lots_strict':Replay(snapshot['contracts'],True,'sl_tp'),
             'tick_time_lots':Replay(snapshot['contracts'],True,'time')}
    recoveries=collections.defaultdict(list)
    recovery_file=OUTPUT/'recovery_audit.json'
    if recovery_file.exists():
        for r in json.loads(recovery_file.read_text(encoding='utf-8'))['windows']:
            if r['accepted']:recoveries[(r['symbol'],r['start'][:10])].append(r)
    audits=[];excluded=[];valid_signals=[];flagged=[];strict_signals=[]
    for n,date in enumerate(common):
        day=ms(date);tapes={s:load_tape(files[s][date]) for s in SYMBOLS};bad={}
        for s in SYMBOLS:
            for r in recoveries[(s,date)]:
                start=compound.timestamp(r['start']);q=tapes[s];keep=(q.time<start)|(q.time>=start+STEP)
                with np.load(r['file']) as patch:
                    replaced=Tape(np.r_[q.time[keep],patch['time']],np.r_[q.bid[keep],patch['bid']],np.r_[q.ask[keep],patch['ask']])
                replaced.invalid+=q.invalid;tapes[s]=replaced
            result,bad[s]=audit_tape(tapes[s],lookup[s],snapshot['contracts'][s]['trade_tick_size'],day)
            audits.append(dict(symbol=s,date=date,**result))
        valid=[];strict=[]
        for signal in byday[date]:
            tape=tapes[signal['symbol']]
            reason='cross_day_horizon' if signal['deadline']>day+DAY else availability_reason(signal,tape)
            if reason:excluded.append(dict(candidate=signal['candidate'],scheduled=iso(signal['scheduled']),symbol=signal['symbol'],reason=reason))
            else:
                flags=[]
                if coverage_reason(signal,tape,bad[signal['symbol']]):flags.append('m30_mismatch')
                a=int(np.searchsorted(tape.time,signal['scheduled']));z=int(np.searchsorted(tape.time,signal['deadline']))
                if np.any(np.diff(tape.time[a:z+1])>300000):flags.append('quote_gap_over_5m')
                marked=dict(signal,quality_flags=','.join(flags));valid.append(marked)
                if flags:flagged.append(dict(candidate=signal['candidate'],scheduled=iso(signal['scheduled']),symbol=signal['symbol'],flags=flags))
                else:strict.append(marked)
        valid_signals.extend(valid)
        strict_signals.extend(strict)
        for name,replay in engines.items():replay.day(strict if name.endswith('_strict') else valid,tapes,day)
        if n%10==0:print(f'Ticks {n+1}/{len(common)} days; SL/TP lots trades {len(engines["tick_sl_tp_lots"].trades)}',flush=True)
        del tapes
    for date,rows in byday.items():
        if date not in common:
            excluded.extend(dict(candidate=x['candidate'],scheduled=iso(x['scheduled']),symbol=x['symbol'],reason='date_not_in_common_archive') for x in rows)
    # Rebuild candle control from all eligible potential signals, not the old
    # accepted trade list: tick exits can free a position for a different signal.
    events=[dict(candidate=x['candidate'],symbol=x['symbol'],entry_time_ms=x['scheduled'],exit_time_ms=x['candle_exit'],
                 planned_exit_time_ms=x['deadline'],entry_price=x['entry_price'],sign=x['sign'],pnl_usd=x['candle_pnl'],priority_score=x['priority_score']) for x in valid_signals]
    _,accepted=old.portfolio(events,START,END)
    candle,points,trades=compound.simulate(accepted,compound.Prices(bars),START,END)
    csv_write(OUTPUT/'candle_sl_tp_equity.csv',points);csv_write(OUTPUT/'candle_sl_tp_trades.csv',trades)
    summaries={'candle_sl_tp':candle}
    for name,replay in engines.items():
        summaries[name]=replay.summary();csv_write(OUTPUT/f'{name}_equity.csv',replay.points);csv_write(OUTPUT/f'{name}_trades.csv',replay.trades)
    csv_write(OUTPUT/'daily_tick_audit.csv',audits);dump(OUTPUT/'excluded_signals.json',excluded)
    dump(OUTPUT/'flagged_signals.json',flagged)
    summary=dict(start=iso(START),end=iso(END),common_days=len(common),raw_signals=len(signals),valid_signals=len(valid_signals),
                 excluded_signals=len(excluded),exclusions=dict(collections.Counter(x['reason'] for x in excluded)),
                 quality_flagged_signals=len(flagged),strict_valid_signals=len(strict_signals),recovered_windows=sum(map(len,recoveries.values())),
                 scanned_ticks=sum(x['ticks'] for x in audits),invalid_ticks=sum(x['invalid'] for x in audits),
                 compared_bars=sum(x['matched_bars'] for x in audits),exact_ohlc_bars=sum(x['exact_ohlc_bars'] for x in audits),
                 source_tick_root=str(root),archive_provenance='MT5 tick collector; archive contains no broker ID; OHLC compared against original cached MT5 history',
                 scenarios=summaries)
    dump(OUTPUT/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
