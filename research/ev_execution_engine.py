"""Read-only D1 signal / H1 execution research with USD risk and marked equity."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import math
import numpy as np
from bridge import flag_patterns as common, ev_patterns
from research import alternative_pattern_search_v6 as prior, search_high_accuracy_patterns as features

HOUR=3_600_000
DAY=24*HOUR
SYMBOLS=("EURUSD","GBPUSD","USDJPY","USDCHF","AUDUSD","NZDUSD")
DATES=("2011-01-01","2018-01-01","2021-01-01","2024-01-01","2026-08-27")
BOUNDS=tuple(int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp()*1000) for d in DATES)


@dataclass(frozen=True)
class Config:
    family: str="impulse"
    entry: str="open02"
    stop: float=1.
    hold: int=48
    target: float=0.  # multiple of initial stop distance
    trail: float=0.  # ATR20 distance; activation 1 ATR of favorable H1 CLOSE
    filter: str="none"

    @property
    def key(self):
        return f"{self.family}:{self.entry}:s{self.stop:g}:h{self.hold}:tp{self.target:g}:tr{self.trail:g}:{self.filter}"


def arrays(bars):
    return common.arrays_from_bars(bars)


def valid_h1_steps(times):
    delta=np.diff(times)
    day=times//DAY
    weekday=(day+3)%7
    weekend=(weekday[:-1]==4)&np.isin(weekday[1:],(6,0))&(delta<=80*HOUR)
    short_roll=np.isin(times[:-1]//HOUR%24,(22,23,0)) & (delta<=2*HOUR)
    return (delta>0)&(delta%HOUR==0)&((delta==HOUR)|weekend|short_roll)


def quote_to_usd(symbol,price):
    return 1./price if symbol.startswith("USD") else 1.


def notional_per_unit(symbol,price):
    return 1. if symbol.startswith("USD") else price


def transaction_per_unit(symbol,entry,costs,multiplier=1.):
    # USD commission is per base-currency lot, not a constant percentage of equity.
    price_cost=entry*(costs["spread_bps"]+costs["slippage_bps"])/10000
    return multiplier*(price_cost*quote_to_usd(symbol,entry)+7./100000)


def net_per_unit(trade,price,time,costs,multiplier=1.,financing=.03):
    symbol=trade["symbol"]
    gross=trade["side"]*(price-trade["entry_price"])*quote_to_usd(symbol,price)
    friction=transaction_per_unit(symbol,trade["entry_price"],costs,multiplier)
    carry=notional_per_unit(symbol,trade["entry_price"])*financing*max(0,time-trade["entry_ms"])/(365*DAY)
    return gross-friction-carry


def signal_events(daily_bars,hourly):
    """Completed daily signal only; reject partial or conflicting daily/H1 data."""
    a=features.enrich_arrays(daily_bars,"D1")
    impulse=prior.add_features(a,"D1")
    ev=ev_patterns.detect(daily_bars,1440)
    by_family={"impulse":np.flatnonzero(impulse),"impulse_short":np.flatnonzero(impulse&(a["prediction"]<0)),
               "pullback_long":np.asarray([e["signal_index"] for e in ev if e["family"]=="pullback" and e["prediction"]>0]),
               "inside_long":np.asarray([e["signal_index"] for e in ev if e["family"]=="inside" and e["prediction"]>0])}
    fast=common.previous_mean(a["close"],20)
    slow=common.previous_mean(a["close"],50)
    result={}; audit=[]
    for family,indices in by_family.items():
        events=[]
        for i in indices:
            i=int(i)
            close_ms=int(a["time"][i])+DAY
            if not BOUNDS[0]<=close_ms<BOUNDS[-1] or i+1>=len(daily_bars):
                continue
            start=int(np.searchsorted(hourly["time"],a["time"][i]))
            end=int(np.searchsorted(hourly["time"],close_ms))
            atr=float(a["atr"][i]);side=int(a["prediction"][i]) if family.startswith("impulse") else 1
            if end-start<20:
                audit.append({"family":family,"signal_ms":int(a["time"][i]),"reason":"daily_under_20_H1"})
                continue
            if abs(float(hourly["close"][end-1])-float(a["close"][i]))>.1*atr:
                audit.append({"family":family,"signal_ms":int(a["time"][i]),"reason":"daily_H1_close_mismatch"})
                continue
            j=int(np.searchsorted(hourly["time"],max(close_ms,int(a["time"][i+1]))))
            if j>=len(hourly["time"]) or hourly["time"][j]-close_ms>4*DAY:
                continue
            events.append({"family":family,"signal_ms":int(a["time"][i]),"available_ms":close_ms,
                           "start_index":j,"atr":atr,"side":side,
                           "atr_ratio":float(a["atr_ratio100"][i]),"volume_ratio":float(a["volume_median_ratio"][i]),
                           "trend_aligned":bool(side*(fast[i]-slow[i])>0),
                           "body_atr":float(a["body_atr"][i]),"weekday":int((close_ms//DAY+3)%7)})
        result[family]=events
    return result,audit


def passes_filter(event,name):
    return {"none":True,"normal_atr":event["atr_ratio"]<=1.2,"volume":event["volume_ratio"]>=1.,
            "trend":event["trend_aligned"],"no_friday":event["weekday"]!=4,
            "long":event["side"]>0,"short":event["side"]<0,"body_cap":event["body_atr"]<=2.5}[name]


def choose_entry(a,event,config):
    j=event["start_index"];side=event["side"]
    if config.entry=="open00":
        return j,float(a["open"][j]),False
    if config.entry=="open02":
        # First H1 open at/after 02:00 of the first available trading date.
        deadline=int(a["time"][j]//DAY)*DAY+2*HOUR
        k=int(np.searchsorted(a["time"],max(deadline,int(a["time"][j]))))
        return (k,float(a["open"][k]),False) if k<len(a["time"]) and k-j<=3 else None
    if config.entry=="confirm6":
        for k in range(j,min(j+6,len(a["time"])-1)):
            if side*(a["close"][k]-a["open"][k])>0 and side*(a["close"][k]-a["open"][j])>=.05*event["atr"]:
                return k+1,float(a["open"][k+1]),False
        return None
    if config.entry=="limit25":
        limit=float(a["open"][j])-side*.25*event["atr"]
        for k in range(j,min(j+6,len(a["time"]))):
            if (a["low"][k]<=limit if side>0 else a["high"][k]>=limit):
                # No price improvement; pessimistic if the market gaps past limit.
                return k,limit,True
        return None
    raise ValueError(config.entry)


def simulate_path(a,event,config,symbol,costs,bad):
    fill=choose_entry(a,event,config)
    if fill is None:
        return None,"not_filled"
    j,price,is_limit=fill
    end=j+config.hold-1
    if end>=len(a["time"]):
        return None,"insufficient_future_bars"
    if bad[end]!=bad[event["start_index"]]:
        return None,"history_gap"
    entry_time=int(a["time"][j]);scheduled_end=int(a["time"][end])+HOUR
    split=int(np.searchsorted(BOUNDS,entry_time,side="right")-1)
    if split<0 or split>=4 or scheduled_end>BOUNDS[split+1]:
        return None,"split_crossing"
    side=event["side"];distance=config.stop*event["atr"]
    stop=price-side*distance
    target=price+side*distance*config.target if config.target else None
    best_close=price
    stop_schedule=[];exit_price=float(a["close"][end]);exit_ms=scheduled_end;reason="TIME";ambiguous=False
    for k in range(j,end+1):
        op,hi,lo,cl=(float(a[n][k]) for n in ("open","high","low","close"))
        stop_schedule.append({"index":k,"stop":stop,"target":target})
        if side*(op-stop)<=0:
            exit_price=op;exit_ms=int(a["time"][k]);reason="GAP_SL";break
        if target is not None and side*(op-target)>=0:
            exit_price=target;exit_ms=int(a["time"][k]);reason="GAP_TP";break
        sl_hit=lo<=stop if side>0 else hi>=stop
        tp_hit=target is not None and (hi>=target if side>0 else lo<=target)
        if sl_hit:
            exit_price=stop;exit_ms=int(a["time"][k])+HOUR;reason="SL";ambiguous=bool(tp_hit);break
        # Limit fills and target in the same bar have unknown order: no target credit.
        if tp_hit and not (is_limit and k==j):
            exit_price=target;exit_ms=int(a["time"][k])+HOUR;reason="TP";break
        if side*(cl-best_close)>0:
            best_close=cl
        if config.trail and side*(best_close-price)>=event["atr"]:
            proposed=best_close-side*config.trail*event["atr"]
            if side*(proposed-stop)>0:
                stop=proposed # applies only to NEXT H1 bar
    entry_fx=quote_to_usd(symbol,price)
    risk_unit=distance*entry_fx+transaction_per_unit(symbol,price,costs)
    # Intrabar entry timestamp is conservatively the opening timestamp; time cannot be exact on OHLC.
    trade={"variant":config.key,"symbol":symbol,"family":config.family,"entry_mode":config.entry,
           "signal_ms":event["signal_ms"],"available_ms":event["available_ms"],"entry_ms":entry_time,
           "exit_ms":max(entry_time+1,exit_ms),"scheduled_end_ms":scheduled_end,"side":side,
           "entry_price":price,"exit_price":exit_price,"atr":event["atr"],"stop_distance":distance,
           "initial_stop":price-side*distance,"target_price":target,"risk_unit_usd":risk_unit,
           "entry_index":j,"exit_index":k,"is_limit":is_limit,"reason":reason,"ambiguous":ambiguous,
           "split":split,"month":prior.iso(entry_time)[:7],"year":prior.iso(entry_time)[:4],
           "_schedule":stop_schedule}
    trade["net_r"]=net_per_unit(trade,exit_price,trade["exit_ms"],costs)/risk_unit
    trade["stress_r"]=net_per_unit(trade,exit_price,trade["exit_ms"],costs,2.,.10)/risk_unit
    trade["net_bps"]=net_per_unit(trade,exit_price,trade["exit_ms"],costs)/notional_per_unit(symbol,price)*10000
    return trade,"filled"


def simulate_config(data,config,include_test=False):
    trades=[];audit={}
    for symbol,d in data.items():
        blocked=-1
        for event in d["events"][config.family]:
            if not include_test and event["available_ms"]>=BOUNDS[3]:
                continue
            if not passes_filter(event,config.filter):
                audit["filter_rejected"]=audit.get("filter_rejected",0)+1;continue
            if event["available_ms"]<blocked:
                audit["position_active_at_signal"]=audit.get("position_active_at_signal",0)+1;continue
            trade,status=simulate_path(d["h1"],event,config,symbol,d["cost"],d["bad"])
            audit[status]=audit.get(status,0)+1
            if trade:
                if not include_test and trade["split"]==3:
                    continue
                blocked=trade["exit_ms"]
                trades.append(trade)
    return sorted(trades,key=lambda x:(x["entry_ms"],x["symbol"])),audit


def metrics(trades,field="net_r"):
    if not trades:
        return {"n":0,"ev_r":math.nan,"win_pct":math.nan,"pf":math.nan,"avg_win_r":math.nan,"avg_loss_r":math.nan}
    x=np.asarray([t[field] for t in trades]);wins=x[x>0];loss=x[x<0]
    return {"n":len(x),"ev_r":float(x.mean()),"win_pct":float(np.mean(x>0)*100),
            "pf":float(wins.sum()/-loss.sum()) if len(loss) else math.nan,
            "avg_win_r":float(wins.mean()) if len(wins) else math.nan,
            "avg_loss_r":float(-loss.mean()) if len(loss) else math.nan}


def month_ci(trades,field="stress_r",reps=4000,seed=260906):
    if not trades:
        return math.nan,math.nan
    months=[str(x) for x in np.arange(np.datetime64(min(t["month"] for t in trades),"M"),np.datetime64(max(t["month"] for t in trades),"M")+1)]
    look={m:i for i,m in enumerate(months)};s=np.zeros(len(months));n=s.copy()
    for t in trades:s[look[t["month"]]]+=t[field];n[look[t["month"]]]+=1
    weights=np.random.default_rng(seed).multinomial(len(months),np.full(len(months),1/len(months)),size=reps)
    ns=weights@n;means=np.divide(weights@s,ns,out=np.full(reps,np.nan),where=ns>0)
    return tuple(map(float,np.nanquantile(means,[.025,.975])))


def development_row(config,trades,wave):
    parts=[metrics([t for t in trades if t["split"]==s],"stress_r") for s in range(3)]
    dev=[t for t in trades if t["split"]<3]
    row={"variant":config.key,"wave":wave,**asdict(config),**metrics(dev)}
    for name,part in zip(("train","validation","calibration"),parts):
        row.update({name+"_"+k:v for k,v in part.items()})
    row["sample_gate"]=all(p["n"]>=n for p,n in zip(parts,(30,12,12)))
    row["floor_stress_r"]=min(p["ev_r"] for p in parts) if all(p["n"] for p in parts) else -math.inf
    row["stress_ev_r"]=metrics(dev,"stress_r")["ev_r"]
    row["lopo_floor_r"]=min(metrics([t for t in dev if t["symbol"]!=s],"stress_r")["ev_r"] for s in SYMBOLS) if dev else math.nan
    row["economic_gate"]=bool(row["sample_gate"] and row["floor_stress_r"]>0 and row["lopo_floor_r"]>0)
    return row


def rank_key(row):
    return (row["sample_gate"],row["floor_stress_r"],row["stress_ev_r"] if row["n"] else -math.inf,row["n"],row["variant"])


def mark_price(a,time,at_open=False):
    # At an entry timestamp only this bar's OPEN (or prior close) is known.
    i=int(np.searchsorted(a["time"],time,side="right")-1)
    if i<0:return None
    if at_open and a["time"][i]==time:return float(a["open"][i])
    if a["time"][i]+HOUR>time:i-=1
    return float(a["close"][i]) if i>=0 else None


def portfolio(trades,data,start=BOUNDS[3],end=BOUNDS[-1],capital=10000.,risk_pct=.005,stress=False):
    """Chronological cash and H1 marked equity, rounded lots, known-entry sizing."""
    candidates=[dict(t) for t in trades if start<=t["entry_ms"]<t["exit_ms"]<=end]
    by_entry={}
    for t in candidates:by_entry.setdefault(t["entry_ms"],[]).append(t)
    grid=sorted({start,end}|set(by_entry)|{t["exit_ms"] for t in candidates}|{int(tm)+HOUR for d in data.values() for tm in d["h1"]["time"] if start<=tm<end})
    balance=capital;active=[];accepted=[];curve=[];skipped={}
    mult,finance=(2.,.10) if stress else (1.,.03)
    def unrealized(t,time,at_open=False):
        # A limit touch is only known within the bar. Do not credit its later
        # fill price as a gain at that bar's open when sizing another position.
        price=t["entry_price"] if t["is_limit"] and time<t["entry_ms"]+HOUR else mark_price(data[t["symbol"]]["h1"],time,at_open)
        return t["units"]*net_per_unit(t,price,time,data[t["symbol"]]["cost"],mult,finance) if price is not None else 0.
    for time in grid:
        exiting=[t for t in active if t["exit_ms"]<=time]
        for t in sorted(exiting,key=lambda x:(x["exit_ms"],x["symbol"])):
            pnl=t["units"]*net_per_unit(t,t["exit_price"],t["exit_ms"],data[t["symbol"]]["cost"],mult,finance)
            balance+=pnl;t["pnl_usd"]=pnl;t["balance_after"]=balance;accepted.append(t)
        active=[t for t in active if t["exit_ms"]>time]
        for t in sorted(by_entry.get(time,[]),key=lambda x:x["symbol"]):
            equity=balance+sum(unrealized(p,time,True) for p in active)
            reason=None
            if equity<=0:reason="no_equity"
            elif len(active)>=4:reason="four_positions"
            elif any(p["symbol"]==t["symbol"] for p in active):reason="same_symbol"
            else:
                target=equity*risk_pct
                units=math.floor((target/t["risk_unit_usd"]+1e-9)/1000)*1000
                risk=units*t["risk_unit_usd"]
                proposed_usd=(t["side"] if t["symbol"].startswith("USD") else -t["side"])*risk
                current_usd=sum(p["usd_risk_sign"]*p["risk_usd"] for p in active)
                gross=sum(p["units"]*notional_per_unit(p["symbol"],p["entry_price"]) for p in active)
                if units<1000:reason="below_min_lot"
                elif sum(p["risk_usd"] for p in active)+risk>equity*.02+1e-8:reason="risk_cap"
                elif abs(current_usd+proposed_usd)>equity*.01+1e-8:reason="usd_direction_cap"
                elif gross+units*notional_per_unit(t["symbol"],t["entry_price"])>equity*10:reason="notional_cap"
                else:
                    t.update(units=units,lots=units/100000,risk_usd=risk,equity_at_entry=equity,
                             usd_risk_sign=1 if proposed_usd>0 else -1)
                    active.append(t)
            if reason:skipped[reason]=skipped.get(reason,0)+1
        equity=balance+sum(unrealized(t,time,True) for t in active)
        curve.append({"time_ms":time,"balance_usd":balance,"equity_usd":equity,"positions":len(active)})
    eq=np.asarray([c["equity_usd"] for c in curve]);peak=np.maximum.accumulate(eq)
    dd=peak-eq;dd_pct=np.divide(dd,peak,out=np.zeros(len(eq)),where=peak>0)*100
    for c,d in zip(curve,dd_pct):c["drawdown_pct"]=float(d)
    pnls=np.asarray([t["pnl_usd"] for t in accepted]);loss=-pnls[pnls<0].sum()
    summary={"starting_equity":capital,"ending_equity":float(eq[-1]),"net_profit":float(eq[-1]-capital),
             "return_pct":float((eq[-1]/capital-1)*100),"max_marked_dd_pct":float(dd_pct.max()),
             "max_marked_dd_usd":float(dd.max()),"trades":len(accepted),"net_win_pct":float(np.mean(pnls>0)*100) if len(pnls) else math.nan,
             "ev_usd":float(pnls.mean()) if len(pnls) else math.nan,"pf_usd":float(pnls[pnls>0].sum()/loss) if loss else math.nan,
             "skipped":skipped,"risk_pct":risk_pct*100,"stress":stress,"financing_reserve_annual":finance,
             "start":prior.iso(start),"end":prior.iso(end),"includes_open_pnl":True}
    return summary,accepted,curve
