"""Frozen36-entry/exit combinations after adaptive extreme price movements.

New execution model: intraday flatten, actual accepted-position occupancy,
known open-price marking, separate base/stress path simulation. No orders.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,sys
from collections import defaultdict
from dataclasses import dataclass,asdict
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as bridge,flag_patterns as common,extreme_move_patterns as patterns
from research.institutional_flow_study import write_csv,write_json

OUT=Path('research/extreme_move_2026-09-08')
FX=('EURUSD','GBPUSD','USDJPY','USDCHF','AUDUSD','NZDUSD');SYMBOLS=(*FX,'XAUUSD')
HOUR=patterns.HOUR;DAY=24*HOUR
def timestamp(s):return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()*1000)
START=timestamp('2018-01-01');LATE=timestamp('2024-01-01');END=timestamp('2026-08-21')
YEAR_START=timestamp('2025-08-21')
def iso(t):return datetime.fromtimestamp(t/1000,timezone.utc).isoformat()[:19]


@dataclass(frozen=True)
class Config:
    horizon:int
    mode:str
    exit_style:int
    @property
    def key(self):return f'H{self.horizon}:{self.mode}:exit{self.exit_style}'
    @property
    def exit(self):return ((1.5,2.,8),(2.,3.,16))[self.exit_style]


CONFIGS=tuple(Config(h,m,x) for h in patterns.HORIZONS for m in patterns.MODES for x in (0,1))


def cost(symbol,entry_bid,stress=False):
    spread_bps=(2 if symbol=='XAUUSD' else 1)*(3 if stress else 1)
    return entry_bid*spread_bps/10000,entry_bid*(1 if stress else .5)/20000,14. if stress else 7.


def conversion(symbol,price):return 1/price if symbol.startswith('USD') else 1.
def notional(symbol,price,contract):return contract*(1 if symbol.startswith('USD') else price)


def pnl_per_lot(t,bid,contract,stress=False):
    spread,slip,commission=cost(t['symbol'],t['entry_bid'],stress)
    exit_fill=bid+(spread if t['side']<0 else 0)-t['side']*slip
    # Conservative conversion: positive quote gains buy USD at ask; losses sell at bid.
    quote=t['side']*(exit_fill-t['entry_fill'])*contract
    fx=conversion(t['symbol'],bid+spread if quote>=0 else bid)
    return quote*fx-commission


def execute(a,event,c,symbol,contract,stress=False):
    found=patterns.entry(a,event,c.mode)
    if found is None:return None,'no_confirmation'
    j,side,confirm=found;begin=int(a['time'][j]);hour=begin//HOUR%24
    if not START<=begin<END:return None,'outside_period'
    if not 2<=hour<22:return None,'entry_session'
    stop_atr,target_r,hold=c.exit
    planned=min(begin+hold*HOUR,(begin//DAY)*DAY+22*HOUR)
    end=int(np.searchsorted(a['time'],planned))
    if end>=len(a['time']) or a['time'][end]!=planned or end-j!=(planned-begin)//HOUR:return None,'execution_data_gap'
    eb=float(a['open'][j]);spread,slip,commission=cost(symbol,eb,stress)
    entry_fill=eb+(spread if side>0 else 0)+side*slip
    distance=event['atr_before_shock']*stop_atr
    stop=entry_fill-side*distance;target=entry_fill+side*distance*target_r
    t={'symbol':symbol,'side':side,'entry_bid':eb,'entry_fill':entry_fill,'entry_raw':begin,
       'stop':stop,'target':target,'distance':distance,'planned_raw':planned,'entry_index':j,'confirm_index':confirm}
    leave=float(a['open'][end]);exit_time=planned;reason='TIME';ambiguous=False;exit_index=end
    # For shorts, stop/target are triggered on ask. Longs trigger on bid.
    shift=spread if side<0 else 0.
    for k in range(j,end):
        op,hi,lo=(float(a[name][k])+shift for name in ('open','high','low'))
        if side*(op-stop)<=0:leave=op-shift;exit_time=int(a['time'][k]);reason='GAP_SL';exit_index=k;break
        if side*(op-target)>=0:leave=target-shift;exit_time=int(a['time'][k]);reason='GAP_TP';exit_index=k;break
        sl=lo<=stop if side>0 else hi>=stop;tp=hi>=target if side>0 else lo<=target
        if sl or tp:
            leave=(stop if sl else target)-shift;exit_time=int(a['time'][k])+HOUR
            reason='SL' if sl else 'TP';ambiguous=bool(sl and tp);exit_index=k;break
    risk=(distance+slip)*contract*conversion(symbol,eb)+commission
    t.update(exit_bid=leave,exit_raw=max(begin+1,exit_time),exit_index=exit_index,reason=reason,ambiguous=ambiguous,
             risk_per_lot=risk,notional_per_lot=notional(symbol,eb,contract))
    t['pnl_per_lot']=pnl_per_lot(t,leave,contract,stress);t['net_r']=t['pnl_per_lot']/risk
    t['gross_bps']=side*(leave-eb)*conversion(symbol,leave)*contract/t['notional_per_lot']*10000
    t['net_bps']=t['pnl_per_lot']/t['notional_per_lot']*10000
    return t,'filled'


def load():
    costs=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    data={};coverage=[]
    for symbol in SYMBOLS:
        path=Path('x64/Release/data/mt5_cache')/symbol/'H1.csv'
        bars=[b for b in bridge.read_mt5_cache(path.parent.parent,symbol,'H1') if timestamp('2016-01-01')<=b['time']<END+DAY]
        a=common.arrays_from_bars(bars)
        shocks={h:patterns.shocks(a,h) for h in patterns.HORIZONS}
        data[symbol]={'a':a,'shocks':shocks,'cost':costs[symbol]}
        coverage.append({'symbol':symbol,'bars':len(bars),'first_raw':iso(bars[0]['time']),'last_raw':iso(bars[-1]['time']),
                         'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),**{f'H{h}_shocks':len(v) for h,v in shocks.items()}})
        print('LOADED',symbol,len(bars),{h:len(v) for h,v in shocks.items()},flush=True)
    return data,coverage


def simulate(data,c,late=False):
    rows=[];audit=defaultdict(int)
    for symbol,d in data.items():
        for event in d['shocks'][c.horizon]:
            if not late and event['shock_raw']+HOUR>=LATE:continue
            base,status=execute(d['a'],event,c,symbol,d['cost']['contract_size'])
            audit[status]+=1
            if base is None:continue
            if not late and base['entry_raw']>=LATE:continue
            stress,_=execute(d['a'],event,c,symbol,d['cost']['contract_size'],True)
            rows.append({'config':c.key,**event,'date':iso(base['entry_raw'])[:10],'month':iso(base['entry_raw'])[:7],
                         'year':int(iso(base['entry_raw'])[:4]),'symbol':symbol,'base':base,'stress':stress})
    return sorted(rows,key=lambda r:(r['base']['entry_raw'],r['symbol'])),dict(audit)


def metrics(rows):
    if not rows:return {'n':0,'days':0,'net_r':None,'stress_r':None,'net_bps':None,'win_pct':None,'ci_low':None,'ci_high':None}
    months=defaultdict(list)
    for r in rows:months[r['month']].append(r['base']['net_r'])
    a=np.array([[sum(v),len(v)] for v in months.values()]);p=np.random.default_rng(808).integers(0,len(a),(3000,len(a)))
    boot=a[p].sum(axis=1);v=boot[:,0]/boot[:,1]
    return {'n':len(rows),'days':len({r['date'] for r in rows}),'net_r':float(np.mean([r['base']['net_r'] for r in rows])),
            'stress_r':float(np.mean([r['stress']['net_r'] for r in rows])),'net_bps':float(np.mean([r['base']['net_bps'] for r in rows])),
            'win_pct':float(np.mean([r['base']['pnl_per_lot']>0 for r in rows])*100),
            'ci_low':float(np.quantile(v,.025)),'ci_high':float(np.quantile(v,.975))}


def mark_bid(d,time):
    a=d['a'];i=int(np.searchsorted(a['time'],time,side='right')-1)
    if i<0:raise ValueError('No past price')
    return float(a['open'][i]) if time<a['time'][i]+HOUR else float(a['close'][i])


def portfolio(rows,data,start,end,risk=.01,stress=False):
    # Same-day scheduled flatten guarantees no position crosses the midnight study boundaries.
    candidates=[];key='stress' if stress else 'base'
    for r in rows:
        if start<=r[key]['entry_raw']<end:
            assert r[key]['planned_raw']<end,'Window must end at a midnight after scheduled flatten'
            candidates.append({**r[key],'config':r['config'],'shock_side':r['shock_side'],'shock_raw':r['shock_raw']})
    entries=defaultdict(list)
    for t in candidates:entries[t['entry_raw']].append(t)
    times=sorted(set(range(start,end+1,HOUR))|set(entries)|{t['exit_raw'] for t in candidates})
    balance=1000.;active=[];accepted=[];curve=[];skipped=defaultdict(int)
    def unreal(p,time):return p['lots']*pnl_per_lot(p,mark_bid(data[p['symbol']],time),data[p['symbol']]['cost']['contract_size'],stress)
    for time in times:
        for t in sorted([p for p in active if p['exit_raw']<=time],key=lambda p:(p['exit_raw'],p['symbol'])):
            pnl=t['lots']*t['pnl_per_lot'];balance+=pnl;t.update(pnl_usd=pnl,balance_after=balance);accepted.append(t)
        active=[p for p in active if p['exit_raw']>time]
        for t in sorted(entries.get(time,[]),key=lambda p:(p['symbol'],p['shock_raw'])):
            equity=balance+sum(unreal(p,time) for p in active);spec=data[t['symbol']]['cost'];step=spec['volume_step_lots']
            exposure=sum(p['lots']*p['notional_per_lot'] for p in active)
            allowed=min(equity*risk/t['risk_per_lot'],max(0,10*equity-exposure)/t['notional_per_lot'])
            lots=max(0,math.floor(allowed/step+1e-10)*step)
            risk_usd=lots*t['risk_per_lot'];usd_sign=t['side'] if t['symbol'].startswith('USD') else -t['side']
            reason=None
            if equity<=0:reason='no_equity'
            elif any(p['symbol']==t['symbol'] for p in active):reason='same_symbol'
            elif lots+1e-9<spec['minimum_volume_lots']:reason='min_lot'
            elif len(active)>=3:reason='max_positions'
            elif sum(p['risk_usd'] for p in active)+risk_usd>3*risk*equity+1e-8:reason='risk_cap'
            elif abs(sum(p['usd_sign']*p['risk_usd'] for p in active)+usd_sign*risk_usd)>2*risk*equity+1e-8:reason='usd_risk_cap'
            elif exposure+lots*t['notional_per_lot']>10*equity:reason='notional_cap'
            if reason:skipped[reason]+=1;continue
            t.update(lots=lots,risk_usd=risk_usd,usd_sign=usd_sign,equity_at_entry=equity);active.append(t)
        curve.append({'time_raw':time,'equity_usd':balance+sum(unreal(p,time) for p in active),'balance_usd':balance,'positions':len(active)})
    assert not active
    values=np.array([r['equity_usd'] for r in curve]);peaks=np.maximum.accumulate(values);dd=(peaks-values)/peaks*100
    for r,d in zip(curve,dd):r['drawdown_pct']=float(d)
    return {'capital':1000.,'ending_usd':balance,'profit_usd':balance-1000,'max_hourly_dd_pct':float(max(dd)),'trades':len(accepted),
            'ev_usd':sum(t['pnl_usd'] for t in accepted)/len(accepted) if accepted else None,'risk_pct':risk*100,'stress':stress,'skipped':dict(skipped)},accepted,curve


def protocol():
    return {'version':1,'declared':'2026-09-08','configs':[asdict(c) for c in CONFIGS],'spec':patterns.SPEC,
            'source_hashes':{Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (patterns,common,bridge)},
            'runner_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'cost_hash':hashlib.sha256(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_bytes()).hexdigest(),
            'signal':'Shock move over1/4/12 consecutiveH1: absolute price change / ATR20 strictly BEFORE shock start, exceeds99thpercentile of2520previous eligible windows and2/3/4ATR minimum. Per-symbol/horizon episode cooldown12calendarhours independent of profits. Sparse past14day contexts rejected. Both UP/DOWN pooled for selection, reported separately.',
            'entries':'Six fixed entry rules; immediate continuation/fade controls plus50%close reclaim, failed retest after25%pullback within.25ATRextreme, acceptance above75%move and2bar breakout,25..50%pullback and reacceleration. First qualifying confirmation within6H1, next exact H1open; no signal-bar entries.',
            'exits':'SL1.5preShockATR TP2R max8H1, or SL2preShockATR TP3R max16H1. All flat22:00broker; newentry02..21. SL wins samebar ambiguity; gapSL worseopen, gapTP at target; exits insideH1 timestamped barend. No overnight carry. Stops are executable bid for long, ask for short.',
            'costs':'Base spread1bpFX/2bpGold +.5bpRTslippage +$7RTcontractlot. Stress spread3x +1bpRTslippage +$14RTlot. Costs are explicit scenarios, not historical spreads. Separate stop/target simulation under stressed execution. Bid/ask ticks required for any shortlisted candidate.',
            'money':'Capital1000USD riskUPTO1% with actual recorded minlot/lotstep/contract; lots clipped to remaining10xentrynotional before rounding down. max3positions/3%initialrisk,netUSDsignedriskproxy2%. Risk .5% additional sensitivity, never selected on late. Actual acceptedpositions suppress conflicts; rejected trades do not block signals. Hourlymarked equity using available opens; drawdown within hour not reconstructed.',
            'selection':'36 configs on all7 symbols. Dev2018-23, phases2018-19/2020-21/2022-23. Rank by minphase stressR then devstressR if N>=150 and eachphase>=30, then N; select top3 distinct modes. Freeze before evaluating late2024..2026-08-21. New setup on previously explored history NOT untouchedholdout. DevgateN>=300 eachphase>=60, allphasestress>0, monthly95%CIlower>0, positive leave-one-symbol-outstress, positiveafterremovingtop5%, conditionalmaxT<.05 across36. None automatically authorizes live.',
            'data':'H1FX6andGold warmed2016. Gold history before2016 excluded due mislabeled daily bars. Time is brokerclock, notUTC; no named exchange session mapping required. Missing future OHLCwindow rejects data-quality only and is counted.',
            'sources':['https://www.newyorkfed.org/research/staff_reports/sr150.html','https://www.bis.org/publ/mktc09.pdf']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--declare',action='store_true');args=parser.parse_args();OUT.mkdir(exist_ok=True)
    expected=json.loads(json.dumps(protocol()))
    if args.declare:
        if (OUT/'protocol.json').exists():raise RuntimeError('Already frozen')
        write_json(OUT/'protocol.json',expected);print('DECLARED36');return
    if json.loads((OUT/'protocol.json').read_text())!=expected:raise RuntimeError('Protocol changed')
    data,coverage=load();write_csv(OUT/'coverage.csv',coverage)
    devs=[];outcomes={};audits=[]
    for c in CONFIGS:
        rows,audit=simulate(data,c);outcomes[c.key]=rows;audits.append({'config':c.key,**audit});r={'config':c.key,**asdict(c),**metrics(rows)}
        phases=[metrics([t for t in rows if lo<=t['year']<lo+2]) for lo in (2018,2020,2022)]
        for i,p in enumerate(phases):r[f'phase{i+1}_n']=p['n'];r[f'phase{i+1}_stress_r']=p['stress_r']
        r['enough']=r['n']>=150 and all(p['n']>=30 for p in phases)
        r['floor_stress']=min(p['stress_r'] for p in phases) if all(p['n'] for p in phases) else -100.
        lopo=[metrics([t for t in rows if t['symbol']!=s])['stress_r'] for s in SYMBOLS]
        r['lopo_floor']=min(v for v in lopo if v is not None) if rows else None
        trimmed=sorted(rows,key=lambda t:t['base']['net_r'],reverse=True)[math.ceil(.05*len(rows)):]
        r['without_top5_stress']=metrics(trimmed)['stress_r']
        r['gate']=bool(r['n']>=300 and all(p['n']>=60 and p['stress_r']>0 for p in phases) and r['ci_low']>0 and r['lopo_floor']>0 and r['without_top5_stress']>0)
        devs.append(r);print('DEV',c.key,'N',r['n'],'EV',r['net_r'],'stress',r['stress_r'],flush=True)
    months=[str(m) for m in np.arange(np.datetime64('2018-01'),np.datetime64('2024-01'),dtype='datetime64[M]')]
    matrix=np.zeros((len(months),len(CONFIGS)))
    for j,c in enumerate(CONFIGS):
        for t in outcomes[c.key]:matrix[months.index(t['month']),j]+=t['stress']['net_r']
        norm=np.linalg.norm(matrix[:,j]);matrix[:,j]/=norm if norm else 1
    sim=np.random.default_rng(80908).choice([-1.,1.],(4000,len(months)))@matrix
    for j,r in enumerate(devs):r['conditional_maxT_p']=float((1+sum(sim.max(axis=1)>=matrix[:,j].sum()))/4001);r['dev_confirmed']=r['gate'] and r['conditional_maxT_p']<.05
    ranked=sorted(devs,key=lambda r:(r['enough'],r['floor_stress'],r['stress_r'] if r['n'] else -100,r['n']),reverse=True)
    selected=[];modes=set()
    for r in ranked:
        if r['mode'] in modes:continue
        selected.append(r['config']);modes.add(r['mode'])
        if len(selected)==3:break
    write_csv(OUT/'development.csv',ranked);write_csv(OUT/'development_audit.csv',audits)
    write_json(OUT/'selection.json',{'selected':selected,'status':'research_only','uses_late':False,'dev_confirmed':sum(r['dev_confirmed'] for r in devs)})
    summaries=[];sides=[];years=[];money=[];all_rows=[]
    for c in CONFIGS:
        rows,_=simulate(data,c,True);all_rows.extend(rows)
        for name,start,end in [('Dev',START,LATE),('Late',LATE,END),('LastYear',YEAR_START,END)]:
            subset=[r for r in rows if start<=r['base']['entry_raw']<end]
            summaries.append({'config':c.key,'period':name,**metrics(subset)})
            for shockside in (1,-1):sides.append({'config':c.key,'period':name,'shock_side':shockside,**metrics([r for r in subset if r['shock_side']==shockside])})
        for sym in SYMBOLS:
            for period,start,end in [('Dev',START,LATE),('Late',LATE,END)]:
                years.append({'config':c.key,'symbol':sym,'period':period,**metrics([r for r in rows if r['symbol']==sym and start<=r['base']['entry_raw']<end])})
        if c.key not in selected:continue
        for risk in (.005,.01):
            for stress in (False,True):
                s,ts,curve=portfolio(rows,data,YEAR_START,END,risk,stress)
                artifact=f"candidate_{selected.index(c.key)+1}_risk{risk*100:g}"+('_stress' if stress else '')
                money.append({'config':c.key,'artifact':artifact,**s});write_csv(OUT/(artifact+'_equity.csv'),curve);write_csv(OUT/(artifact+'_trades.csv'),ts)
        print('LATE selected',c.key,flush=True)
    write_json(OUT/'all_trades.json',all_rows);write_csv(OUT/'summary.csv',summaries);write_csv(OUT/'growth_fall.csv',sides)
    write_csv(OUT/'symbol_metrics.csv',years);write_json(OUT/'cash_year.json',money)
    write_json(OUT/'completion.json',{'status':'complete','configs':36,'selected':selected,'dev_confirmed':sum(r['dev_confirmed'] for r in devs),'raw_trade_cases':len(all_rows),'money_scenarios':len(money)})
    print('COMPLETE',selected,flush=True)


if __name__=='__main__':main()
