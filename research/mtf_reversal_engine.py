"""M15 execution for all timeframes; shared frozen setup risk, intraday only."""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime, timezone
import math
import numpy as np

HOUR=3_600_000; DAY=24*HOUR; STEP=900_000
def weekday(t): return datetime.fromtimestamp(t/1000,timezone.utc).weekday()
def conversion(symbol,price): return 1/price if symbol.startswith('USD') else 1.
def notional(symbol,price,contract): return contract*(1 if symbol.startswith('USD') else price)
def spread(price,time,stress=False): return price*(10 if time//HOUR%24==0 else 1)*(3 if stress else 1)/10000


def carry_units(begin,end):
    # Midnight following Wednesday carries three nights. No weekend positions.
    first=(begin//DAY+1)*DAY
    return sum(3 if weekday(t-DAY)==2 else 1 for t in range(first,end+1,DAY))


def pnl(t,bid,time,contract,stress=False):
    sp=spread(bid,time,stress); slip=t['slip']; side=t['side']
    fill=bid+(sp if side<0 else 0)-side*slip
    quote=side*(fill-t['entry_fill'])*contract
    value=quote*conversion(t['symbol'],bid+sp if quote>=0 else bid)
    carry=t['notional_per_lot']*(2 if stress else .75)/10000*carry_units(t['entry_raw'],time)
    return value-(14 if stress else 7)-carry


def schedule(begin,style,cutoff):
    day=begin//DAY*DAY
    friday=day+((4-weekday(begin))%7)*DAY+22*HOUR
    # At any predeclared evaluation boundary, flatten at 22:00 on its previous date.
    return min(begin+(12 if style==0 else 36)*HOUR,
               day+22*HOUR if style==0 else friday,cutoff-2*HOUR)


def execute(a,signal,symbol,spec,style,cutoff,stress=False):
    k=signal['signal_index']; j=k+1
    if j>=len(a['time']) or a['time'][j]!=a['time'][k]+STEP: return None,'entry_gap'
    begin=int(a['time'][j]); hour=begin//HOUR%24
    if not 2<=hour<22 or weekday(begin)>4: return None,'entry_session'
    planned=min(begin+12*HOUR,begin//DAY*DAY+22*HOUR,cutoff-2*HOUR)
    if style!=0: raise ValueError('MTF study has one fixed intraday exit')
    if planned<=begin: return None,'boundary_flatten'
    end=int(np.searchsorted(a['time'],planned))
    if end>=len(a['time']) or a['time'][end]!=planned or end-j!=(planned-begin)//STEP: return None,'execution_gap'
    atr=float(signal['risk_atr']); eb=float(a['open'][j]); side=signal['prediction']; contract=spec['contract_size']
    if not np.isfinite(atr) or atr<=0: return None,'atr'
    sp=spread(eb,begin,stress); slip=eb*(1 if stress else .5)/20000
    entry=eb+(sp if side>0 else 0)+side*slip; distance=2*atr
    target_r=2 if style==0 else 3
    stop=entry-side*distance; target=entry+side*distance*target_r
    risk=(distance+slip)*contract*conversion(symbol,eb)+(14 if stress else 7)
    nom=notional(symbol,eb,contract)
    t={'symbol':symbol,'entry_raw':begin,'planned_raw':planned,'signal_raw':int(a['time'][k]),
       'entry_index':j,'signal_index':k,'side':side,'entry_bid':eb,'entry_fill':entry,'slip':slip,
       'stop':stop,'target':target,'target_r':target_r,'distance':distance,'risk_per_lot':risk,'notional_per_lot':nom}
    leave=float(a['open'][end]); when=planned; reason='TIME'; ambiguous=False; exit_index=end; quote_time=planned
    for x in range(j,end):
        raw=int(a['time'][x]); shift=spread(float(a['open'][x]),raw,stress) if side<0 else 0.
        op,hi,lo=(float(a[name][x])+shift for name in ('open','high','low'))
        if side*(op-stop)<=0: leave=op-shift; when=raw; reason='GAP_SL'; exit_index=x; quote_time=raw; break
        if side*(op-target)>=0: leave=target-shift; when=raw; reason='GAP_TP'; exit_index=x; quote_time=raw; break
        sl=lo<=stop if side>0 else hi>=stop; tp=hi>=target if side>0 else lo<=target
        if sl or tp:
            leave=(stop if sl else target)-shift; when=raw+STEP; quote_time=raw
            reason='SL' if sl else 'TP'; ambiguous=bool(sl and tp); exit_index=x; break
    # Reconstruct exact trigger-side fill; hourly quote time is not the bar-end clock.
    shift_exit=spread(float(a['open'][exit_index]),quote_time,stress) if side<0 else 0.
    fill=leave+shift_exit-side*slip
    quote=side*(fill-entry)*contract
    carry=nom*(2 if stress else .75)/10000*carry_units(begin,quote_time)
    net=quote*conversion(symbol,leave+spread(float(a['open'][exit_index]),quote_time,stress) if quote>=0 else leave)-(14 if stress else 7)-carry
    t.update(exit_raw=max(begin+1,when),exit_bid=leave,exit_fill=fill,exit_index=exit_index,reason=reason,
             ambiguous=ambiguous,carry_usd_per_lot=carry,pnl_per_lot=net,net_r=net/risk,net_bps=net/nom*10000)
    return t,'filled'


def mark_bid(d,time):
    a=d['a']; i=int(np.searchsorted(a['time'],time,side='right')-1)
    if i<0: raise ValueError('No past price')
    return float(a['open'][i] if time<a['time'][i]+STEP else a['close'][i])


def portfolio(rows,data,start,end,risk=.01,stress=False):
    entries=defaultdict(list); key='stress' if stress else 'base'
    for r in rows:
        t=r[key]
        if start<=t['entry_raw']<end:
            if t['planned_raw']>=end: raise ValueError('Re-execute with the declared account boundary')
            entries[t['entry_raw']].append({**t,'config':r['config'],'trend_side':r['trend_side'],'trend_raw':r['trend_raw']})
    times=sorted(set(range(start,end+1,STEP))|set(entries)|{t['exit_raw'] for group in entries.values() for t in group})
    balance=1000.; active=[]; accepted=[]; curve=[]; skipped=defaultdict(int)
    def unreal(p,time): return p['lots']*pnl(p,mark_bid(data[p['symbol']],time),time,data[p['symbol']]['cost']['contract_size'],stress)
    for time in times:
        for t in sorted([p for p in active if p['exit_raw']<=time],key=lambda p:(p['exit_raw'],p['symbol'])):
            net=t['lots']*t['pnl_per_lot']; balance+=net; t.update(pnl_usd=net,balance_after=balance); accepted.append(t)
        active=[p for p in active if p['exit_raw']>time]
        for t in sorted(entries.get(time,[]),key=lambda p:(p['symbol'],p['trend_raw'])):
            equity=balance+sum(unreal(p,time) for p in active); spec=data[t['symbol']]['cost']; step=spec['volume_step_lots']
            exposure=sum(p['lots']*notional(p['symbol'],mark_bid(data[p['symbol']],time),data[p['symbol']]['cost']['contract_size']) for p in active)
            allowed=min(equity*risk/t['risk_per_lot'],max(0,10*equity-exposure)/t['notional_per_lot'])
            lots=max(0,math.floor(allowed/step+1e-10)*step); risk_usd=lots*t['risk_per_lot']
            usd_sign=t['side'] if t['symbol'].startswith('USD') else -t['side']; reason=None
            if equity<=0: reason='no_equity'
            elif any(p['symbol']==t['symbol'] for p in active): reason='same_symbol'
            elif lots+1e-9<spec['minimum_volume_lots']: reason='min_lot'
            elif len(active)>=3: reason='max_positions'
            elif sum(p['risk_usd'] for p in active)+risk_usd>3*risk*equity+1e-8: reason='risk_cap'
            elif abs(sum(p['usd_sign']*p['risk_usd'] for p in active)+usd_sign*risk_usd)>2*risk*equity+1e-8: reason='usd_risk_cap'
            if reason: skipped[reason]+=1; continue
            t.update(lots=lots,risk_usd=risk_usd,usd_sign=usd_sign,equity_at_entry=equity); active.append(t)
        curve.append({'time_raw':time,'equity_usd':balance+sum(unreal(p,time) for p in active),'balance_usd':balance,'positions':len(active)})
    assert not active
    values=np.array([r['equity_usd'] for r in curve]); peaks=np.maximum.accumulate(values); dd=(peaks-values)/peaks*100
    for r,d in zip(curve,dd): r['drawdown_pct']=float(d)
    return {'capital':1000.,'ending_usd':balance,'profit_usd':balance-1000,'max_m15_dd_pct':float(max(dd)),
            'trades':len(accepted),'ev_usd':sum(t['pnl_usd'] for t in accepted)/len(accepted) if accepted else None,
            'risk_pct':risk*100,'stress':stress,'skipped':dict(skipped)},accepted,curve
