"""Ordered tick replay of market/limit orders, including unfilled opportunities."""
import csv,hashlib,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import mtf_pullback_study as r,extreme_move_tick_check as market
from research.institutional_flow_study import TICKS
from research.tick_recheck_weekday import indexed_files,read_ticks


def replay(times,bid,ask,row,contract,stress=False,delay=1000):
    t=row['stress' if stress else 'base'];side=t['side'];start=t['order_raw']+delay;end=t['planned_raw']+1000
    if t['offset_atr']==0:
        shifted={**row,'base':{**row['base'],'entry_raw':row['base']['entry_raw']+delay-1000},
                 'stress':{**row['stress'],'entry_raw':row['stress']['entry_raw']+delay-1000}}
        result=market.replay(times,bid,ask,shifted,contract,stress)
        if result is not None:result['filled']=True
        return result
    i=int(np.searchsorted(times,start));j=int(np.searchsorted(times,end));expiry=int(np.searchsorted(times,t['order_expiry_raw']))
    if i>=len(times) or j>=len(times) or times[i]-start>60000 or times[j]-end>60000:return None
    mid=(bid+ask)/2;half=(ask-bid)/2*(3 if stress else 1);bids=mid-half;asks=mid+half
    slip=mid[i]*(1 if stress else .5)/20000;commission=14 if stress else 7
    risk=(t['distance']+slip)*contract*r.engine.conversion(row['symbol'],bid[i])+commission
    nom=r.engine.notional(row['symbol'],bid[i],contract);limit=t['limit_price']
    hits=np.flatnonzero(asks[i:expiry]<=limit if side>0 else bids[i:expiry]>=limit)
    if not len(hits):return {'filled':False,'entry_raw':int(times[i]),'exit_raw':int(t['order_expiry_raw']),
        'reason':'UNFILLED','pnl_per_lot':0.,'net_r':0.,'net_bps':0.}
    fill_index=i+int(hits[0]);stop=limit-side*t['distance'];target=limit+side*2*t['distance'];price=bids if side>0 else asks
    sl=np.flatnonzero(side*(price[fill_index:j]-stop)<=0);tp=np.flatnonzero(side*(price[fill_index:j]-target)>=0)
    sl_index=fill_index+int(sl[0]) if len(sl) else j+1;tp_index=fill_index+int(tp[0]) if len(tp) else j+1
    leave=j;fill=price[j];reason='TIME'
    if sl_index<=tp_index and sl_index<j:leave=sl_index;fill=price[leave];reason='SL'
    elif tp_index<j:leave=tp_index;fill=target;reason='TP'
    fill-=side*slip;quote=side*(fill-limit)*contract
    value=quote*r.engine.conversion(row['symbol'],asks[leave] if quote>=0 else bids[leave])-commission
    return {'filled':True,'entry_raw':int(times[fill_index]),'exit_raw':int(times[leave]),'entry_fill':limit,'exit_fill':float(fill),
            'reason':reason,'pnl_per_lot':float(value),'net_r':float(value/risk),'net_bps':float(value/nom*10000)}


def main():
    expected={'source_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'orders_hash':hashlib.sha256((r.OUT/'selected_trades.json').read_bytes()).hexdigest(),
              'protocol':'All9 devselected groups, all7pairs Apr1-Jul10 2026. Actual bidask, orderplaced+1sec/+5min, price level fixed when order submitted, fills at limit without favorable improvement, ordered stop/targetquotes. No fill => zero PnL/order retained. Base and3xspread path independent; reserve-risk yearly accounts remain M15 model.'}
    path=r.OUT/'tick_protocol.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=expected:raise RuntimeError('Tick protocol changed')
    else:r.s.write_json(path,expected)
    rows=json.loads((r.OUT/'selected_trades.json').read_text(encoding='utf-8'));groups=defaultdict(list)
    for row in rows:
        if '2026-04-01'<=row['date']<'2026-07-11':groups[row['symbol'],row['date']].append(row)
    costs=json.loads(Path('research/ic_markets_symbol_costs_2026-08-21.json').read_text(encoding='utf-8-sig'))['symbols']
    files={sym:dict(indexed_files(TICKS,sym,'2026-04-01','2026-07-10')) for sym in r.s.SYMBOLS}
    paths=[];audit=defaultdict(int);provenance=[]
    for (sym,day),group in sorted(groups.items()):
        if day not in files[sym]:audit[sym+':missing_day']+=len(group);continue
        path=files[sym][day];times,bid,ask=read_ticks(path)
        provenance.append({'symbol':sym,'date':day,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()})
        for row in group:
            for delay in (1000,300000):
                base=replay(times,bid,ask,row,costs[sym]['contract_size'],False,delay)
                stress=replay(times,bid,ask,row,costs[sym]['contract_size'],True,delay)
                if base is None or stress is None:audit[sym+':stale_boundary']+=1;continue
                paths.append({'symbol':sym,'date':day,'month':day[:7],'config':row['config'],'delay_seconds':delay//1000,
                              'base':base,'stress':stress,'bar_r':row['base']['net_r'],'bar_filled':row['base']['filled']})
    metrics=[];selected=json.loads((r.OUT/'development_selection.json').read_text(encoding='utf-8'))
    for key in selected.values():
        for sym in ('FX6',*r.s.SYMBOLS):
            for delay in (1,300):
                rs=[x for x in paths if x['config']==key and x['delay_seconds']==delay and (x['symbol'] in r.s.FX6 if sym=='FX6' else x['symbol']==sym)]
                metrics.append({'symbol':sym,'delay_seconds':delay,**r.metric(key,rs),
                    'matched_bar_r':float(np.mean([x['bar_r'] for x in rs])) if rs else None,
                    'bar_filled':sum(x['bar_filled'] for x in rs)})
    r.s.write_csv(r.OUT/'tick_metrics.csv',metrics);r.s.write_json(r.OUT/'tick_paths.json',paths);r.s.write_json(r.OUT/'tick_audit.json',dict(audit));r.s.write_csv(r.OUT/'tick_provenance.csv',provenance)
    money=json.loads((r.OUT/'money.json').read_text(encoding='utf-8'))
    for m in money:
        stem=f"{m['name']}_risk{m['risk_pct']:g}"+('_stress' if m['stress'] else '')
        orders=list(csv.DictReader((r.OUT/(stem+'_orders.csv')).open(encoding='utf-8-sig')))
        curve=list(csv.DictReader((r.OUT/(stem+'_equity.csv')).open(encoding='utf-8-sig')))
        assert abs(sum(float(t['pnl_usd']) for t in orders)-m['profit_usd'])<1e-7
        assert abs(float(curve[-1]['equity_usd'])-m['ending_usd'])<1e-7
        assert len(orders)==m['orders'];assert sum(t['filled']=='True' for t in orders)==m['trades']
        for t in orders:
            assert float(t['risk_usd'])<=float(t['equity_at_entry'])*m['risk_pct']/100+1e-8
            if t['filled']=='False':assert float(t['pnl_usd'])==0.
    all_rows=json.loads((r.OUT/'all_test_orders.json').read_text(encoding='utf-8'))
    for row in all_rows:
        for k in ('base','stress'):
            t=row[k];assert row['setup_ready_raw']<=t['order_raw']==t['entry_raw']<t['exit_raw']<=t['planned_raw']<r.s.END
            if t['filled']:assert t['entry_raw']<=t['fill_raw']<=t['exit_raw']
            else:assert t['pnl_per_lot']==0.
            if row['context_close_raw'] is not None:assert row['context_close_raw']<=t['order_raw']
    r.s.write_json(r.OUT/'checks.json',{'status':'PASS','cash_cases':len(money),'raw_orders':len(all_rows),'tick_paths':len(paths),'tick_audit':dict(audit)})
    print('CHECKED',len(money),len(all_rows),len(paths),dict(audit))


if __name__=='__main__':main()
