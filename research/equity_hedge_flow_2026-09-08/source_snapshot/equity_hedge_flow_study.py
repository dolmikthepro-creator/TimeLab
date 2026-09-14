"""Second, separately declared experiment: external equity returns -> FX hedge flow.

This is a two-country adaptation, not a replication of BlackRock's G10 model.
It was designed after seeing the first calendar-study results. Old history is
therefore exploratory throughout. No fit, weights, thresholds or lot tuning.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math
from datetime import date, timedelta
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import institutional_flow_study as e

OUT=Path('research/equity_hedge_flow_2026-09-08')
RULES=('equity_hedge_pre','equity_hedge_post','equity_hedge_post_confirmed','control_equity_pre_penultimate')


def read_index(symbol):
    with (OUT/(symbol+'.csv')).open(encoding='utf-8-sig') as f:
        return {date.fromisoformat(r['observation_date']):float(r[symbol]) for r in csv.DictReader(f) if r[symbol] not in ('','.','nan')}


def signal(day, us, jp):
    """Only common closes strictly before event day. Never same-day US close."""
    common=sorted(set(us)&set(jp))
    ends=[d for d in common if d<day]
    starts=[d for d in common if d<day.replace(day=1)]
    if not ends or not starts:return None
    last,first=ends[-1],starts[-1]
    if (day-last).days>7 or (day.replace(day=1)-first).days>7 or last<=first:return None
    relative=math.log(jp[last]/jp[first])-math.log(us[last]/us[first])
    return {'equity_signal':relative,'signal_start':str(first),'signal_end':str(last),'flow_side':1 if relative>0 else -1 if relative<0 else 0}


def schedule(key, jp):
    for year in range(2018,2027):
        for month in range(1,13):
            d=e.month_end(date(year,month,1),'London',jp)
            if 'penultimate' in key:
                d-=timedelta(days=1)
                while not e.bank_day(d,'London',jp):d-=timedelta(days=1)
            if d>=date(2026,8,21):continue
            yield d


def trades(key, prices, us, jp_index, jp_holidays):
    rows=[];audit={'missing_equity':0,'missing_fx':0,'disagreeing_price':0}
    for day in schedule(key,jp_holidays):
        sig=signal(day,us,jp_index)
        if not sig or not sig['flow_side']:audit['missing_equity']+=1;continue
        post='post' in key
        begin=e.event_time(day,(16 if post else 15)*60,'London')
        finish=e.event_time(day,(18 if post else 16)*60,'London')
        prior=e.event_time(day,15*60,'London')
        if any(t not in prices for t in range(prior,finish+60*e.MINUTE,60*e.MINUTE)):
            audit['missing_fx']+=1;continue
        price_direction=1 if prices[prior]['close']>prices[prior]['open'] else -1 if prices[prior]['close']<prices[prior]['open'] else 0
        if 'confirmed' in key and price_direction!=sig['flow_side']:
            audit['disagreeing_price']+=1;continue
        side=sig['flow_side']*(-1 if post else 1)
        eb,xb=prices[begin]['open'],prices[finish]['open']
        p=e.payoff('USDJPY',side,eb,eb*1.0001,xb,xb*1.0001)
        stress=e.payoff('USDJPY',side,eb,eb*1.00015,xb,xb*1.00015,stress=True)
        rows.append({'rule':key,'date':str(day),'month':str(day)[:7],'year':day.year,'symbol':'USDJPY','side':side,
                     'entry_raw':begin,'exit_raw':finish,**sig,**p,'stress_bps':stress['net_bps'],'stress_pnl_usd':stress['pnl_usd']})
    return rows,audit


def tick_validation(all_rows):
    files=dict(e.indexed_files(e.TICKS,'USDJPY','2026-01-01','2026-08-20'))
    results=[];cache={}
    for row in all_rows:
        if row['date'] not in files:continue
        if row['date'] not in cache:cache[row['date']]=e.read_ticks(files[row['date']])
        t,b,a=cache[row['date']]
        for delay in (1000,5*e.MINUTE):
            i=int(e.np.searchsorted(t,row['entry_raw']+delay));j=int(e.np.searchsorted(t,row['exit_raw']+delay))
            if i>=len(t) or j>=len(t) or t[i]-row['entry_raw']-delay>60000 or t[j]-row['exit_raw']-delay>60000:continue
            p=e.payoff('USDJPY',row['side'],b[i],a[i],b[j],a[j]);stress=e.payoff('USDJPY',row['side'],b[i],a[i],b[j],a[j],stress=True)
            results.append({**row,'delay_ms':delay,**p,'stress_bps':stress['net_bps'],'stress_pnl_usd':stress['pnl_usd']})
    return results


def protocol():
    return {'version':1,'declared_date':'2026-09-08','rules':RULES,
            'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(e.__file__),OUT/'SP500.csv',OUT/'NIKKEI225.csv']},
            'signal':'Japan Nikkei225 monthly log price-return less US SP500, last common close STRICTLY BEFORE London event day minus last common close before current month. Max7calendar-day stale quotes. Local-currency price indexes, no dividends/marketcap/hedge ratios; two-country proxy, not full paper replication. Current downloaded historical closes, not vintage snapshots; no macro revised data.',
            'rules':'Monthend UKbankday buyUSDJPY if JP outperformUS otherwise sell,15:00..16:00London; opposite position16:00..18:00; same post rule conditional on prior15:00H1bidbody confirming predicted flow. Control pre trade one UKbankday earlier, equity data lag recomputed. All directions and windows fixed, no fitted threshold.',
            'cost_and_money':e.protocol()['costs']+' '+e.protocol()['money'],
            'validation':'Dev2018..2023 and Late2024..2026-08-21 reported for all3+1. Source idea known before study1, implementation follows observed calendar failure. No untouched holdout, no per-rule discovery claim with roughly12days/year. Tickcheck Jan-Aug2026 at1s and5min delay. All outcomes saved.',
            'source':'https://www.ecb.europa.eu/events/pdf/conferences/131216/Third_FX_Workshop_MELVIN_PRINS_Equity%20hedging%20and%20exchange%20rates%20Nov%202013.pdf'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--declare',action='store_true');args=parser.parse_args()
    expected=json.loads(json.dumps(protocol()))
    if args.declare:
        if (OUT/'protocol.json').exists():raise RuntimeError('Already frozen')
        e.write_json(OUT/'protocol.json',expected);print('DECLARED3+1');return
    if json.loads((OUT/'protocol.json').read_text())!=expected:raise RuntimeError('Protocol changed')
    us,jp_index=read_index('SP500'),read_index('NIKKEI225');jp=e.japan_holidays()
    prices={r['time']:r for r in e.read_mt5_cache(e.CACHE,'USDJPY','H1')}
    all_rows=[];summaries=[];money=[];audit=[];years=[]
    for key in RULES:
        rows,a=trades(key,prices,us,jp_index,jp);all_rows.extend(rows);audit.append({'rule':key,**a})
        for name,start,end in [('Dev','2018-01-01','2024-01-01'),('Late','2024-01-01','2026-08-21'),('LastYear','2025-07-01','2026-07-01')]:
            s=e.stats([r for r in rows if start<=r['date']<end]);summaries.append({'rule':key,'period':name,**s})
        for y in sorted({r['year'] for r in rows}):years.append({'rule':key,'year':y,**e.stats([r for r in rows if r['year']==y])})
        for stress in (False,True):
            s,c=e.cash_curve(rows,'2025-07-01','2026-07-01',stress);money.append({'rule':key,**s})
            e.write_csv(OUT/(key+('_stress' if stress else '')+'_equity.csv'),c)
        print(key,summaries[-3:],flush=True)
    ticks=tick_validation(all_rows)
    e.write_csv(OUT/'trades.csv',all_rows);e.write_csv(OUT/'summary.csv',summaries);e.write_csv(OUT/'audit.csv',audit)
    e.write_csv(OUT/'cash_year.csv',money);e.write_csv(OUT/'years.csv',years);e.write_csv(OUT/'tick_trades.csv',ticks)
    e.write_csv(OUT/'tick_summary.csv',[{'rule':key,'delay_ms':delay,**e.stats([r for r in ticks if r['rule']==key and r['delay_ms']==delay])} for key in RULES for delay in (1000,5*e.MINUTE)])
    e.write_json(OUT/'completion.json',{'status':'complete','hypotheses':3,'controls':1,'bar_trades':len(all_rows),'tick_cases':len(ticks),'independently_confirmed':0})


if __name__=='__main__':main()
