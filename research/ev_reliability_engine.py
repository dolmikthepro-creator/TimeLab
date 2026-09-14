"""Causal H1/H4 research, conservative costs, actual contract steps and small accounts."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime,timezone
import math
import numpy as np
from bridge import flag_patterns as common,ev_patterns
from research import ev_execution_engine as old

HOUR=old.HOUR;DAY=old.DAY
FX=old.SYMBOLS
SYMBOLS=(*FX,'XAUUSD')
DATES=('2018-01-01','2020-01-01','2022-01-01','2024-01-01','2026-08-21')
BOUNDS=tuple(int(datetime.fromisoformat(x).replace(tzinfo=timezone.utc).timestamp()*1000) for x in DATES)


@dataclass(frozen=True)
class Config:
    family:str
    hours:int=1
    exit_style:int=0
    universe:str='fx'
    filter:str='none'
    @property
    def key(self):return f'{self.family}:H{self.hours}:exit{self.exit_style}:{self.universe}:{self.filter}'
    @property
    def symbols(self):return FX if self.universe=='fx' else SYMBOLS
    @property
    def exit_spec(self):
        stop,target,trail,hold=((1.5,2.,0.,12),(2.,3.,0.,24),(2.,0.,2.,48))[self.exit_style]
        return stop,target,trail,hold*self.hours


def aggregate(bars,hours):
    """H4 only from four consecutive clock-aligned H1 bars; incomplete groups removed."""
    if hours==1:return bars
    groups={}
    for b in bars:groups.setdefault(b['time']//(hours*HOUR),[]).append(b)
    result=[]
    for group,items in groups.items():
        if len(items)!=hours or any(x['time']!=(group*hours+i)*HOUR for i,x in enumerate(items)):continue
        result.append({'time':items[0]['time'],'open':items[0]['open'],'close':items[-1]['close'],
                       'high':max(x['high'] for x in items),'low':min(x['low'] for x in items),
                       'volume':sum(x.get('volume',0.) for x in items)})
    return result


def feature_events(bars,hours,symbol):
    a=common.arrays_from_bars(aggregate(bars,hours));n=len(a['time'])
    o,h,l,c,atr=(a[k] for k in ('open','high','low','close','atr'))
    avg20=common.previous_mean(c,20);avg80=common.previous_mean(c,80)
    std=np.sqrt(np.maximum(0.,common.previous_mean(c*c,20)-avg20*avg20))
    atr100=common.previous_mean(a['tr'],100)
    trend=np.sign(avg20-avg80)
    denominator=common.previous_mean(np.r_[0.,np.abs(np.diff(c))],20)*20
    efficiency=np.divide(np.abs(np.roll(c,1)-np.roll(c,21)),denominator,out=np.full(n,np.nan),where=denominator>0)
    directions={}
    for period in (20,55):
        hi=ev_patterns.previous_extreme(h,period);lo=ev_patterns.previous_extreme(l,period,False)
        directions[f'breakout{period}']=np.where((c>hi+.05*atr)&(np.roll(c,1)<=np.roll(hi+.05*atr,1)),1,
                                             np.where((c<lo-.05*atr)&(np.roll(c,1)>=np.roll(lo-.05*atr,1)),-1,0))
    directions['trend_pullback']=np.where((trend!=0)&(trend*(np.roll(c,1)-np.roll(avg20,1))<=0)&(trend*(c-avg20)>.05*atr)&(trend*(c-o)>0),trend,0)
    range_ok=efficiency<.25
    directions['range_reentry']=np.where(range_ok&(np.roll(c-avg20+2*std,1)<0)&(c>avg20-2*std)&(c<avg20)&(c>o),1,
                                        np.where(range_ok&(np.roll(c-avg20-2*std,1)>0)&(c<avg20+2*std)&(c>avg20)&(c<o),-1,0))
    side=np.sign(c-o);width=h-l;position=np.divide(c-l,width,out=np.zeros(n),where=width>0)
    edge=np.where(side>0,position,1-position)
    directions['impulse_fade']=np.where((np.abs(c-o)>=1.25*atr)&(side*(c-np.roll(o,2))>=2*atr)&(edge>=.85),-side,0)
    # A repeated, fixed observation clock rather than an optimized minute.
    # Phase the fixed clock at signal CLOSE12:00, so H4 events do not all fall
    # at04:00 and get removed by the predeclared liquid-hours entry restriction.
    cadence=((a['time']+hours*HOUR-12*HOUR)//(hours*HOUR)%12==0)
    move=c-np.roll(c,50)
    directions['momentum']=np.where(cadence&(np.abs(move)>=3*atr)&(np.sign(move)==trend),trend,0)
    results={k:[] for k in directions}
    for family,values in directions.items():
        for i in np.flatnonzero(values):
            if i<100 or not np.isfinite(atr[i]) or atr[i]<=0:continue
            # More than three scheduled signal bars missing in this short context is unsafe.
            if a['time'][i]-a['time'][i-2]>max(4*DAY,3*hours*HOUR):continue
            available=int(a['time'][i])+hours*HOUR
            if not BOUNDS[0]<=available<BOUNDS[-1]:continue
            hour=available//HOUR%24
            if symbol!='BTCUSD' and not 6<=hour<=18:continue
            results[family].append({'signal_ms':int(a['time'][i]),'available_ms':available,'side':int(values[i]),
                                    'atr':float(atr[i]),'atr_ratio':float(atr[i]/atr100[i]),
                                    'trend_aligned':bool(values[i]==trend[i]),'signal_hours':hours})
    return results


def filter_event(e,name):
    return name=='none' or (name=='trend' and e['trend_aligned']) or (name=='normal_vol' and e['atr_ratio']<=1.2) or (name=='liquid' and 8<=e['available_ms']//HOUR%24<=16)


def friction_per_unit(symbol,price,entry_ms,exit_ms,cost,multiplier=1.):
    """Floor optimistic spread snapshots; charge additional rollover friction if applicable."""
    minimum=5. if symbol=='BTCUSD' else 2. if symbol=='XAUUSD' else 1.
    spread=max(minimum,float(cost['spread_bps']))
    if symbol!='BTCUSD' and any(int(t)//HOUR%24 in (22,23,0,1) for t in (entry_ms,exit_ms)):
        spread=max(spread,10.)
    slip=max(.5,float(cost['slippage_bps']))
    # $7 per recorded contract lot is a conservative explicit model assumption,
    # not a claim that every CFD has the same actual commission scheme.
    return multiplier*(price*(spread+slip)/10000*old.quote_to_usd(symbol,price)+7./float(cost['contract_size']))


def net_unit(t,price,time,cost,stress=False):
    gross=t['side']*(price-t['entry_price'])*old.quote_to_usd(t['symbol'],price)
    costs=friction_per_unit(t['symbol'],t['entry_price'],t['entry_ms'],time,cost,2. if stress else 1.)
    finance=(.15 if stress else .05) if t['symbol']=='BTCUSD' else (.10 if stress else .03)
    carry=old.notional_per_unit(t['symbol'],t['entry_price'])*finance*max(0,time-t['entry_ms'])/(365*DAY)
    return gross-costs-carry


def execute(d,event,config,symbol):
    a=d['h1'];tm=a['time'];j=int(np.searchsorted(tm,event['available_ms']))
    stop_atr,target_r,trail_atr,hold=config.exit_spec;end=j+hold-1
    if j>=len(tm) or tm[j]!=event['available_ms']:return None,'entry_gap'
    if end>=len(tm):return None,'end_missing'
    end_ms=int(tm[end])+HOUR;split=int(np.searchsorted(BOUNDS,tm[j],side='right')-1)
    if split<0 or split>=4 or end_ms>BOUNDS[split+1]:return None,'split_crossing'
    if d['bad'][end]!=d['bad'][j]:return None,'history_gap'
    # Bar data must cover >=20 hours per weekday in the previous 14 calendar days.
    # This rejects archive sections with daily bars mislabeled H1.
    before=int(np.searchsorted(tm,tm[j]-14*DAY))
    if j-before<(260 if symbol=='BTCUSD' else 175):return None,'sparse_context'
    price=float(a['open'][j]);side=event['side'];distance=stop_atr*event['atr']
    stop=price-side*distance;target=price+side*distance*target_r if target_r else None
    initial_stop=stop;best=price;reason='TIME';exit_price=float(a['close'][end]);exit_ms=end_ms;ambiguous=False
    for k in range(j,end+1):
        op,hi,lo,cl=(float(a[x][k]) for x in ('open','high','low','close'))
        if side*(op-stop)<=0:exit_price=op;exit_ms=int(tm[k]);reason='GAP_SL';break
        if target is not None and side*(op-target)>=0:exit_price=target;exit_ms=int(tm[k]);reason='GAP_TP';break
        sl=lo<=stop if side>0 else hi>=stop
        tp=target is not None and (hi>=target if side>0 else lo<=target)
        if sl:exit_price=stop;exit_ms=int(tm[k])+HOUR;reason='SL';ambiguous=bool(tp);break
        if tp:exit_price=target;exit_ms=int(tm[k])+HOUR;reason='TP';break
        if side*(cl-best)>0:best=cl
        if trail_atr and side*(best-price)>=distance:
            proposed=best-side*trail_atr*event['atr']
            if side*(proposed-stop)>0:stop=proposed  # next bar only
    entry_ms=int(tm[j]);exit_ms=max(entry_ms+1,exit_ms)
    risk_unit=distance*old.quote_to_usd(symbol,price)+friction_per_unit(symbol,price,entry_ms,entry_ms,d['cost'])
    t={'variant':config.key,'symbol':symbol,'side':side,'signal_ms':event['signal_ms'],'available_ms':event['available_ms'],
       'entry_ms':entry_ms,'exit_ms':exit_ms,'scheduled_end_ms':end_ms,'entry_price':price,'exit_price':exit_price,
       'atr':event['atr'],'initial_stop':initial_stop,'target_price':target,'risk_unit_usd':risk_unit,'split':split,
       'entry_index':j,'exit_index':k,'reason':reason,'ambiguous':ambiguous,
       'month':datetime.fromtimestamp(entry_ms/1000,timezone.utc).strftime('%Y-%m'),
       'year':datetime.fromtimestamp(entry_ms/1000,timezone.utc).year}
    t['net_r']=net_unit(t,exit_price,exit_ms,d['cost'])/risk_unit
    t['stress_r']=net_unit(t,exit_price,exit_ms,d['cost'],True)/risk_unit
    return t,'filled'


def simulate(data,config,test=False):
    trades=[];audit={}
    for symbol in config.symbols:
        d=data[symbol];blocked=-1
        for e in d['events'][config.hours][config.family]:
            if not test and e['available_ms']>=BOUNDS[3]:continue
            if not filter_event(e,config.filter):continue
            if e['available_ms']<blocked:continue
            t,status=execute(d,e,config,symbol);audit[status]=audit.get(status,0)+1
            if t:
                blocked=t['exit_ms'];trades.append(t)
    return sorted(trades,key=lambda t:(t['entry_ms'],t['symbol'])),audit


def portfolio(trades,data,start,end,capital=1000.,risk_pct=.005,stress=False):
    candidates=[dict(t) for t in trades if start<=t['entry_ms']<t['exit_ms']<=end]
    entries={}
    for t in candidates:entries.setdefault(t['entry_ms'],[]).append(t)
    grid=sorted({start,end}|set(entries)|{t['exit_ms'] for t in candidates}|{int(x)+HOUR for d in data.values() for x in d['h1']['time'] if start<=x<end})
    balance=capital;active=[];accepted=[];curve=[];skipped={}
    def unreal(t,time):
        price=old.mark_price(data[t['symbol']]['h1'],time,True)
        return t['units']*net_unit(t,price,time,data[t['symbol']]['cost'],stress) if price is not None else 0.
    for time in grid:
        for t in sorted([p for p in active if p['exit_ms']<=time],key=lambda p:(p['exit_ms'],p['symbol'])):
            pnl=t['units']*net_unit(t,t['exit_price'],t['exit_ms'],data[t['symbol']]['cost'],stress)
            balance+=pnl;t.update(pnl_usd=pnl,balance_after=balance);accepted.append(t)
        active=[p for p in active if p['exit_ms']>time]
        for t in sorted(entries.get(time,[]),key=lambda p:p['symbol']):
            equity=balance+sum(unreal(p,time) for p in active);reason=None;cost=data[t['symbol']]['cost']
            contract=float(cost['contract_size']);step=float(cost['volume_step_lots']);minimum=float(cost['minimum_volume_lots'])
            max_lots=equity*risk_pct/t['risk_unit_usd']/contract
            lots=math.floor(max_lots/step+1e-10)*step;units=lots*contract;risk=units*t['risk_unit_usd']
            sign=t['side'] if t['symbol'].startswith('USD') else -t['side']
            usd=sum(p['usd_sign']*p['risk_usd'] for p in active)
            gross=sum(p['units']*old.notional_per_unit(p['symbol'],p['entry_price']) for p in active)
            if equity<=0:reason='no_equity'
            elif len(active)>=4:reason='max_positions'
            elif any(p['symbol']==t['symbol'] for p in active):reason='same_symbol'
            elif lots+1e-9<minimum:reason='below_min_lot'
            elif sum(p['risk_usd'] for p in active)+risk>4*risk_pct*equity+1e-8:reason='risk_cap'
            elif abs(usd+sign*risk)>2*risk_pct*equity+1e-8:reason='usd_direction_cap'
            elif gross+units*old.notional_per_unit(t['symbol'],t['entry_price'])>10*equity:reason='notional_cap'
            else:
                t.update(units=units,lots=lots,risk_usd=risk,usd_sign=sign,equity_at_entry=equity);active.append(t)
            if reason:skipped[reason]=skipped.get(reason,0)+1
        curve.append({'time_ms':time,'equity_usd':balance+sum(unreal(p,time) for p in active),'balance_usd':balance,'positions':len(active)})
    eq=np.asarray([r['equity_usd'] for r in curve]);peak=np.maximum.accumulate(eq);dd=(peak-eq)/peak*100
    for r,v in zip(curve,dd):r['drawdown_pct']=float(v)
    pnl=np.asarray([t['pnl_usd'] for t in accepted]);loss=-pnl[pnl<0].sum()
    s={'capital':capital,'ending_equity':float(eq[-1]),'profit_usd':float(eq[-1]-capital),'return_pct':float((eq[-1]/capital-1)*100),
       'max_dd_pct':float(dd.max()),'trades':len(accepted),'ev_usd':float(pnl.mean()) if len(pnl) else None,
       'pf':float(pnl[pnl>0].sum()/loss) if loss else None,'skipped':skipped,'risk_pct':risk_pct*100,'stress':stress,
       'start_ms':start,'end_ms':end,'reached_2000':bool(eq[-1]>=2000),'min_equity':float(eq.min())}
    return s,accepted,curve
