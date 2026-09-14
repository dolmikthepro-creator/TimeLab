"""Pending limit orders reserve risk before their fill outcome is known."""
from __future__ import annotations
from collections import defaultdict
import math
import numpy as np
from research import mtf_reversal_engine as base
HOUR=base.HOUR;DAY=base.DAY;STEP=base.STEP
conversion=base.conversion;notional=base.notional;pnl=base.pnl;mark_bid=base.mark_bid


def execute(a,event,symbol,spec,offset,cutoff,stress=False):
    j=event['signal_index']+1
    if j>=len(a['time']) or int(a['time'][j])!=event['entry_raw']:return None,'entry_gap'
    begin=int(a['time'][j]);eb=float(a['open'][j]);side=event['prediction'];atr=event['risk_atr'];contract=spec['contract_size']
    if not 2<=begin//HOUR%24<22 or base.weekday(begin)>4:return None,'entry_session'
    planned=min(begin+12*HOUR,begin//DAY*DAY+22*HOUR,cutoff-2*HOUR)
    if planned<=begin:return None,'boundary'
    # Same observable BASE-cost filter for both execution scenarios.
    estimated=(eb*.00015)*contract*conversion(symbol,eb)+7
    initial_risk=2*atr*contract*conversion(symbol,eb)+7
    if estimated/initial_risk>.12:return None,'cost_guard'
    if offset==0:
        t,status=base.execute(a,event,symbol,spec,0,cutoff,stress)
        if t is not None:t.update(fill_raw=t['entry_raw'],order_raw=t['entry_raw'],offset_atr=0.,filled=True)
        return t,status
    end=int(np.searchsorted(a['time'],planned))
    if end>=len(a['time']) or a['time'][end]!=planned or end-j!=(planned-begin)//STEP:return None,'execution_gap'
    sp=base.spread(eb,begin,stress);slip=eb*(1 if stress else .5)/20000;commission=14 if stress else 7
    # The limit is defined from bid open and BASE spread, identical in stressed replay.
    limit=eb+(base.spread(eb,begin,False) if side>0 else 0)-side*offset*atr
    distance=2*atr;stop=limit-side*distance;target=limit+side*distance*2
    risk=(distance+slip)*contract*conversion(symbol,eb)+commission
    expiry=min(begin+HOUR,planned);fill_index=None
    for x in range(j,int(np.searchsorted(a['time'],expiry))):
        shift=base.spread(float(a['open'][x]),int(a['time'][x]),stress) if side>0 else 0.
        crossed=(float(a['low'][x])+shift<=limit if side>0 else float(a['high'][x])>=limit)
        if crossed:fill_index=x;break
    t={'symbol':symbol,'entry_raw':begin,'order_raw':begin,'planned_raw':planned,'signal_raw':begin-STEP,
       'entry_index':j,'signal_index':event['signal_index'],'side':side,'entry_bid':eb,'entry_fill':limit,'slip':slip,
       'stop':stop,'target':target,'target_r':2,'distance':distance,'risk_per_lot':risk,
       'notional_per_lot':notional(symbol,eb,contract),'offset_atr':offset,'order_expiry_raw':expiry,'limit_price':limit}
    if fill_index is None:
        t.update(fill_raw=None,filled=False,exit_raw=expiry,exit_bid=eb,exit_fill=None,exit_index=int(np.searchsorted(a['time'],expiry)),
                 reason='UNFILLED',ambiguous=False,carry_usd_per_lot=0.,pnl_per_lot=0.,net_r=0.,net_bps=0.)
        return t,'unfilled'
    leave=float(a['open'][end]);when=planned;reason='TIME';ambiguous=False;exit_index=end;quote_time=planned
    for x in range(fill_index,end):
        raw=int(a['time'][x]);shift=base.spread(float(a['open'][x]),raw,stress) if side<0 else 0.
        op,hi,lo=(float(a[name][x])+shift for name in ('open','high','low'))
        if side*(op-stop)<=0:
            leave=op-shift;when=raw+STEP if x==fill_index else raw;reason='GAP_SL';exit_index=x;quote_time=raw;break
        if x>fill_index and side*(op-target)>=0:
            leave=target-shift;when=raw;reason='GAP_TP';exit_index=x;quote_time=raw;break
        sl=lo<=stop if side>0 else hi>=stop;tp=hi>=target if side>0 else lo<=target
        # Fill bar may have reached TP BEFORE the limit filled; never credit that target.
        if sl or (tp and x>fill_index):
            leave=(stop if sl else target)-shift;when=raw+STEP;quote_time=raw
            reason='SL' if sl else 'TP';ambiguous=bool(sl and tp);exit_index=x;break
    shift=base.spread(float(a['open'][exit_index]),quote_time,stress) if side<0 else 0.
    fill=leave+shift-side*slip;quote=side*(fill-limit)*contract
    net=quote*conversion(symbol,leave+base.spread(float(a['open'][exit_index]),quote_time,stress) if quote>=0 else leave)-commission
    t.update(fill_raw=int(a['time'][fill_index])+STEP,filled=True,exit_raw=max(begin+1,when),exit_bid=leave,exit_fill=fill,
             exit_index=exit_index,reason=reason,ambiguous=ambiguous,carry_usd_per_lot=0.,pnl_per_lot=net,net_r=net/risk,net_bps=net/t['notional_per_lot']*10000)
    return t,'filled'


def portfolio(rows,data,start,end,risk=.01,stress=False):
    entries=defaultdict(list); key='stress' if stress else 'base'
    for r in rows:
        t=r[key]
        if start<=t['entry_raw']<end:
            if t['planned_raw']>=end: raise ValueError('Re-execute with the declared account boundary')
            entries[t['entry_raw']].append({**t,'config':r['config'],'trend_side':r['trend_side'],'trend_raw':r['trend_raw']})
    times=sorted(set(range(start,end+1,STEP))|set(entries)|{t['exit_raw'] for group in entries.values() for t in group})
    balance=1000.; active=[]; accepted=[]; curve=[]; skipped=defaultdict(int)
    def unreal(p,time):
        if p.get('fill_raw') is None or time<p['fill_raw']:return 0.
        return p['lots']*pnl(p,mark_bid(data[p['symbol']],time),time,data[p['symbol']]['cost']['contract_size'],stress)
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
            'orders':len(accepted),'trades':sum(bool(t['filled']) for t in accepted),'ev_usd':sum(t['pnl_usd'] for t in accepted)/len(accepted) if accepted else None,
            'risk_pct':risk*100,'stress':stress,'skipped':dict(skipped)},accepted,curve
