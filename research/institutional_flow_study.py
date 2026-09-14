"""Source-motivated FX calendar/flow hypotheses, declared before computing payoffs.

Read-only market inputs. All timestamps ending _raw are broker wall-clock epochs,
not UTC. No dependency on prior execution engines and no order submission.
"""
from __future__ import annotations
import argparse, calendar, csv, hashlib, json, math, sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import holidays
import numpy as np
import tzdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge.mt5_time_pattern_bridge import read_mt5_cache
from research.tick_recheck_weekday import indexed_files, read_ticks

OUT = Path('research/institutional_flow_2026-09-08')
CACHE = Path('x64/Release/data/mt5_cache')
TICKS = Path(r'C:\Users\User\source\repos\PairsAnalysisApplication\MainApplication\bin\Release\net8.0-windows\tick_store_v2')
FX = ('EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'NZDUSD')
UTC = timezone.utc
NY = ZoneInfo('America/New_York')
MINUTE = 60_000
UK = holidays.country_holidays('GB', subdiv='ENG', years=range(2017, 2028))


@dataclass(frozen=True)
class Rule:
    key: str
    market: str
    start: int  # local minute of day
    end: int
    direction: str
    filter: str = 'business'
    control: bool = False


RULES = (
    Rule('london_pre_usd', 'London', 15*60, 16*60, 'buy_usd'),
    Rule('london_post_usd', 'London', 16*60, 18*60, 'sell_usd'),
    Rule('london_fade', 'London', 16*60, 18*60, 'fade'),
    Rule('london_fade_10bp', 'London', 16*60, 18*60, 'fade', 'large'),
    Rule('london_fade_monthend', 'London', 16*60, 18*60, 'fade', 'monthend'),
    Rule('london_post_monthend', 'London', 16*60, 18*60, 'sell_usd', 'monthend'),
    Rule('tokyo_pre', 'Tokyo', 9*60, 9*60+45, 'buy_usd'),
    Rule('tokyo_pre_gotobi', 'Tokyo', 9*60, 9*60+45, 'buy_usd', 'gotobi'),
    Rule('tokyo_post', 'Tokyo', 10*60, 10*60+30, 'sell_usd'),
    Rule('tokyo_post_gotobi', 'Tokyo', 10*60, 10*60+30, 'sell_usd', 'gotobi'),
    Rule('control_london_early', 'London', 14*60, 16*60, 'fade', control=True),
    Rule('control_london_late', 'London', 18*60, 20*60, 'fade', control=True),
    Rule('control_tokyo_pre_holiday', 'Tokyo', 9*60, 9*60+45, 'buy_usd', 'holiday', True),
    Rule('control_tokyo_post_holiday', 'Tokyo', 10*60, 10*60+30, 'sell_usd', 'holiday', True),
)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        Path(path).write_text('', encoding='utf-8-sig'); return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)


def ms(dt):
    return round(dt.timestamp()*1000)


def broker_raw(dt):
    """True instant -> NY-close broker clock (UTC+2 winter / +3 US DST)."""
    dt = dt.astimezone(UTC)
    offset = dt.astimezone(NY).utcoffset() + timedelta(hours=7)
    return ms(dt + offset)


def event_time(day, minute, market):
    zone = ZoneInfo('Europe/London' if market == 'London' else 'Asia/Tokyo')
    return broker_raw(datetime.combine(day, datetime.min.time(), zone) + timedelta(minutes=minute))


def japan_holidays():
    with (OUT/'japan_holidays.csv').open(encoding='cp932', newline='') as f:
        rows = list(csv.reader(f))[1:]
    return {datetime.strptime(r[0], '%Y/%m/%d').date() for r in rows if r and r[0]}


def bank_day(day, market, jp):
    if day.weekday() >= 5:
        return False
    return day not in UK if market == 'London' else (day not in jp and not (day.month == 1 and day.day <= 3) and not (day.month == 12 and day.day == 31))


def month_end(day, market, jp):
    d = day.replace(day=calendar.monthrange(day.year, day.month)[1])
    while not bank_day(d, market, jp):
        d -= timedelta(days=1)
    return d


def gotobi(year, month, jp):
    result = set()
    last = calendar.monthrange(year, month)[1]
    for n in set([5, 10, 15, 20, 25, 30, last]):
        if n > last:
            continue
        d = date(year, month, n)
        while not bank_day(d, 'Tokyo', jp):
            d -= timedelta(days=1)
        result.add(d)
    return result


def eligible(day, rule, jp):
    business = bank_day(day, rule.market, jp)
    if rule.filter == 'holiday':
        return day.weekday() < 5 and not business
    if not business:
        return False
    if rule.filter == 'monthend':
        return day == month_end(day, 'London', jp)
    if rule.filter == 'gotobi':
        return day in gotobi(day.year, day.month, jp)
    return True


def choose_side(rule, symbol, prior_return):
    usd_sign = 1 if symbol.startswith('USD') else -1
    if rule.direction == 'fade':
        if not prior_return or (rule.filter == 'large' and abs(prior_return) < .001):
            return 0
        return -1 if prior_return > 0 else 1
    return usd_sign if rule.direction == 'buy_usd' else -usd_sign


def payoff(symbol, side, eb, ea, xb, xa, lots=.01, stress=False):
    """Actual bid/ask crossing, adverse .5 bp RT slippage, $7 RT/lot.

    Stress: twice each quoted spread, 1 bp RT slippage, $14 RT/lot.
    USD-base quote P&L converted at liquidation-side FX rate.
    """
    factor = 2 if stress else 1
    em, xm = (eb+ea)/2, (xb+xa)/2
    eh, xh = (ea-eb)/2*factor, (xa-xb)/2*factor
    slip = .00005*factor/2
    entry = em + side*(eh + em*slip)
    leave = xm - side*(xh + xm*slip)
    units = 100000*lots
    pnl_quote = side*(leave-entry)*units
    # For USD base: buy USD at exit ask for profits, sell USD at bid for losses.
    conversion = (xm+xh if pnl_quote >= 0 else xm-xh) if symbol.startswith('USD') else 1.
    gross = side*(xb-eb)*units / (xb if symbol.startswith('USD') else 1.)
    net = pnl_quote/conversion - 7*factor*lots
    notional = units if symbol.startswith('USD') else units*em
    return {'gross_bps': gross/notional*10000, 'net_bps': net/notional*10000,
            'pnl_usd': net, 'notional_usd': notional}


def load_prices():
    data, coverage = {}, []
    for symbol in FX:
        for tf in ('H1', 'M15') if symbol == 'USDJPY' else ('H1',):
            bars = read_mt5_cache(CACHE, symbol, tf)
            data[symbol, tf] = {b['time']: b for b in bars}
            source = CACHE/symbol/(tf+'.csv')
            coverage.append({'symbol': symbol, 'tf': tf, 'n': len(bars), 'first_raw': bars[0]['time'],
                             'last_raw': bars[-1]['time'], 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    return data, coverage


def bar_events(rule, data, jp):
    tf, step = ('H1', 60*MINUTE) if rule.market == 'London' else ('M15', 15*MINUTE)
    start = date(2018, 1, 1) if rule.market == 'London' else date(2022, 7, 1)
    end = date(2026, 8, 21) if rule.market == 'London' else date(2026, 7, 1)
    symbols = FX if rule.market == 'London' else ('USDJPY',)
    rows, audit = [], defaultdict(int)
    day = start
    while day < end:
        if eligible(day, rule, jp):
            begin, finish = event_time(day, rule.start, rule.market), event_time(day, rule.end, rule.market)
            for symbol in symbols:
                prices = data[symbol, tf]
                audit['scheduled'] += 1
                if any(t not in prices for t in range(begin, finish+step, step)):
                    audit['missing_price_window'] += 1; continue
                prior = 0.
                if rule.direction == 'fade':
                    if begin-step not in prices:
                        audit['missing_signal'] += 1; continue
                    b = prices[begin-step]
                    prior = math.log(b['close']/b['open'])
                side = choose_side(rule, symbol, prior)
                if not side:
                    audit['signal_filter'] += 1; continue
                eb, xb = prices[begin]['open'], prices[finish]['open']
                base = payoff(symbol, side, eb, eb*1.0001, xb, xb*1.0001)
                stress = payoff(symbol, side, eb, eb*1.00015, xb, xb*1.00015, stress=True)
                rows.append({'rule': rule.key, 'date': str(day), 'month': str(day)[:7], 'year': day.year,
                             'symbol': symbol, 'side': side, 'entry_raw': begin, 'exit_raw': finish,
                             'prior_return': prior, 'entry_bid': eb, 'exit_bid': xb,
                             **base, 'stress_bps': stress['net_bps'], 'stress_pnl_usd': stress['pnl_usd']})
        day += timedelta(days=1)
    return rows, dict(audit)


def stats(rows, seed=908):
    if not rows:
        return {'n': 0, 'days': 0, 'gross_bps': None, 'net_bps': None, 'stress_bps': None, 'ci_low': None, 'ci_high': None}
    months = defaultdict(list)
    for r in rows:
        months[r['month']].append(r['net_bps'])
    arr = np.array([[sum(v), len(v)] for v in months.values()])
    picks = np.random.default_rng(seed).integers(0, len(arr), (3000, len(arr)))
    sums = arr[picks].sum(axis=1)
    vals = sums[:, 0]/sums[:, 1]
    return {'n': len(rows), 'days': len({r['date'] for r in rows}),
            **{k: float(np.mean([r[k] for r in rows])) for k in ('gross_bps','net_bps','stress_bps')},
            'ci_low': float(np.quantile(vals, .025)), 'ci_high': float(np.quantile(vals, .975))}


def cash_curve(rows, start, end, stress=False):
    """Fixed 0.01 lot per pair, max gross exposure 10x equity. No overnight.

    Closed-equity daily curve only: does not claim intraday drawdown. Sizing
    uses equity known before entry, never a planned future result.
    """
    events = defaultdict(list)
    for r in rows:
        if start <= r['date'] < end:
            events[r['date']].append(r)
    equity, peak, dd, count, skipped, costs = 1000., 1000., 0., 0, 0, 0.
    curve = [{'date': start, 'equity_usd': equity}]
    for day, trades in sorted(events.items()):
        available, accepted = max(0, equity)*10, []
        # All rule trades share entry/exit; alphabetic tie order is fixed.
        for t in sorted(trades, key=lambda r:r['symbol']):
            if t['notional_usd'] > available:
                skipped += 1; continue
            available -= t['notional_usd']; accepted.append(t)
        key = 'stress_pnl_usd' if stress else 'pnl_usd'
        equity += sum(t[key] for t in accepted)
        costs += sum((t['gross_bps']-t['stress_bps' if stress else 'net_bps'])*t['notional_usd']/10000 for t in accepted)
        count += len(accepted)
        peak = max(peak, equity); dd = max(dd, (peak-equity)/peak*100)
        curve.append({'date': day, 'equity_usd': equity})
    curve.append({'date': end, 'equity_usd': equity})
    return {'start': start, 'end': end, 'stress': stress, 'trades': count, 'skipped_exposure': skipped,
            'ending_usd': equity, 'profit_usd': equity-1000, 'closed_daily_dd_pct': dd, 'costs_usd': costs}, curve


def tick_check(bar_rows, jp):
    """Validate all declared rules, including controls, on common Apr-Aug window.

    Signals fade the last H1 bid CLOSE before entry. Executions first quote at
    or after scheduled time +1s, not a published benchmark. Extra +5min delay
    is an execution sensitivity, never a selection input.
    """
    result, audit = [], defaultdict(int)
    by_day = defaultdict(list)
    # Include Tokyo through Aug20 too, but keep signal dates wholly calendar-based.
    for rule in RULES:
        d = date(2026,4,1)
        while d < date(2026,8,21):
            if eligible(d,rule,jp):
                for s in FX if rule.market=='London' else ('USDJPY',):
                    by_day[s,str(d)].append(rule)
            d += timedelta(days=1)
    for symbol in FX:
        files = dict(indexed_files(TICKS,symbol,'2026-04-01','2026-08-20'))
        for (sym, day), rules in sorted(by_day.items()):
            if sym != symbol:
                continue
            if day not in files:
                audit['missing_file'] += len(rules); continue
            times,bids,asks = read_ticks(files[day])
            for rule in rules:
                begin = event_time(date.fromisoformat(day),rule.start,rule.market)
                finish = event_time(date.fromisoformat(day),rule.end,rule.market)
                prior = 0.
                if rule.direction=='fade':
                    a = int(np.searchsorted(times,begin-60*MINUTE))
                    b = int(np.searchsorted(times,begin))-1
                    if a>=len(times) or b<a or times[a]-(begin-60*MINUTE)>60_000 or begin-times[b]>60_000:
                        audit['missing_prior'] += 1; continue
                    prior=math.log(bids[b]/bids[a])
                side=choose_side(rule,symbol,prior)
                if not side:
                    continue
                for delay in (1000, 5*MINUTE):
                    a=int(np.searchsorted(times,begin+delay)); b=int(np.searchsorted(times,finish+delay))
                    if a>=len(times) or b>=len(times) or times[a]-(begin+delay)>60_000 or times[b]-(finish+delay)>60_000:
                        audit['stale_execution'] += 1; continue
                    base=payoff(symbol,side,bids[a],asks[a],bids[b],asks[b])
                    stress=payoff(symbol,side,bids[a],asks[a],bids[b],asks[b],stress=True)
                    result.append({'rule':rule.key,'date':day,'month':day[:7],'year':int(day[:4]),'symbol':symbol,
                                   'side':side,'delay_ms':delay,'entry_raw':int(times[a]),'exit_raw':int(times[b]),
                                   'spread_entry_bps':(asks[a]-bids[a])/((asks[a]+bids[a])/2)*10000,
                                   'spread_exit_bps':(asks[b]-bids[b])/((asks[b]+bids[b])/2)*10000,
                                   **base,'stress_bps':stress['net_bps'],'stress_pnl_usd':stress['pnl_usd']})
        print('TICKS',symbol,'completed',flush=True)
    return result, dict(audit)


def protocol():
    return {'version':1,'declared_date':'2026-09-08','rules':[asdict(r) for r in RULES],
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'calendar_sha256':hashlib.sha256((OUT/'japan_holidays.csv').read_bytes()).hexdigest(),
            'libraries':{'tzdata':tzdata.__version__,'holidays':holidays.__version__},
            'timezone':'Archive=NY17 close broker wall clock, +2/+3 tied to US DST. Convert true London/JST instants using IANA. Assumption supported by broker docs, archive code, H1/tick alignment; full historical server-migration audit unavailable.',
            'calendar':'Japan Cabinet Office CSV + BOJ Dec31-Jan3. Gotobi5/10/15/20/25/30/last calendar day shifted to preceding JP bank day, duplicates merged. UK ENG holidays package including exceptional holidays.',
            'periods':'London2018-01-01..2026-08-21; TokyoM15 2022-07-01..2026-07-01. Development before2024; late2024+ previously explored, NOT untouched holdout. Common cash year2025-07-01..2026-07-01. Tick checks2026-04-01..2026-08-21, noannual extrapolation.',
            'costs':'Historical bid bars: assumed1bp spread +.5bp RT slippage +$7/contractlot RT. Stress: quoted1.5bp spread doubled by stress engine (=3bp), 1bp RT slippage, $14/lot. Tick: actual two-sided quotes +.5bp RT +$7/lot; stress twice actual spread +1bp +$14/lot. No rollover/carry charge because every position closes within broker day. Current fee schedule is an assumption, not historical verification.',
            'money':'1000USD, fixed.01lot perpair, <=10x aggregate entry notional, fixed alphabetical admission, no compounding lot increases or target fitting, fixed time exits no SL. Daily CLOSED equity DD understates intraday risk. Every planned exit is same date, no future-exit window exclusion.',
            'selection':'Report all10 hypotheses+4controls. Freeze top2 London by Dev net EV (N>=100), top1Tokyo by Dev net EV (N>=100) before late results. CIs cluster months and FX co-movement; conditional maxT over10 rules, not correction for all prior searches. Research candidate requires >=100 eventdays each Dev/Late, both netCI low>0, positive stress each period, ticknet>0; no live/reliable label without future independent evidence.',
            'sources':['https://www.bankofcanada.ca/wp-content/uploads/2021/10/swp2021-48.pdf',
                       'https://business.columbia.edu/sites/default/files-efs/imce-uploads/Research/Research_Papers/WP_344.Ito_.Yamada.Was_Forex_Fixing_Fixed.Final_.8-26-15%20%281%29.pdf',
                       'https://www.ecb.europa.eu/events/pdf/conferences/131216/Third_FX_Workshop_MELVIN_PRINS_Equity%20hedging%20and%20exchange%20rates%20Nov%202013.pdf'],
            'scope':'Monthend price fade is our proxy hypothesis; NOT full BlackRock equity hedge model. Price is NOT identified dealer orderflow. No equity/COT/earnings data fabricated.'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--declare',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    expected=protocol()
    if args.declare:
        if (OUT/'protocol.json').exists(): raise RuntimeError('Already declared')
        write_json(OUT/'protocol.json',expected);print('DECLARED10hypotheses4controls');return
    if json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))!=expected:
        raise RuntimeError('Frozen protocol changed')
    jp=japan_holidays();data,coverage=load_prices();write_csv(OUT/'coverage.csv',coverage)
    all_rows, audits, devs = {}, [], []
    for rule in RULES:
        rows,audit=bar_events(rule,data,jp);all_rows[rule.key]=rows;audits.append({'rule':rule.key,**audit})
        dev=stats([r for r in rows if r['date']<'2024-01-01'])
        devs.append({'rule':rule.key,'market':rule.market,'control':rule.control,**dev})
        print('DEV',rule.key,dev,flush=True)
    selected=[]
    for market,n in [('London',2),('Tokyo',1)]:
        candidates=[r for r in devs if r['market']==market and not r['control'] and r['n']>=100]
        selected.extend(r['rule'] for r in sorted(candidates,key=lambda r:r['net_bps'],reverse=True)[:n])
    write_json(OUT/'selection.json',{'selected':selected,'uses_late_for_selection':False,'status':'research_only'})
    write_csv(OUT/'development.csv',devs)
    write_csv(OUT/'audit_bars.csv',audits)
    write_csv(OUT/'bar_trades.csv',[r for rows in all_rows.values() for r in rows])
    summaries,years,money=[],[],[]
    for rule in RULES:
        rows=all_rows[rule.key]
        for name,start,end in [('Dev','2018-01-01','2024-01-01'),('Late','2024-01-01','2026-08-21'),('LastYear','2025-07-01','2026-07-01')]:
            subset=[r for r in rows if start<=r['date']<end]
            summaries.append({'rule':rule.key,'period':name,'control':rule.control,**stats(subset)})
        for y in sorted({r['year'] for r in rows}):
            years.append({'rule':rule.key,'year':y,**stats([r for r in rows if r['year']==y])})
        for stress in (False,True):
            result,curve=cash_curve(rows,'2025-07-01','2026-07-01',stress)
            money.append({'rule':rule.key,**result});write_csv(OUT/(rule.key+('_stress' if stress else '')+'_equity.csv'),curve)
    write_csv(OUT/'summary.csv',summaries);write_csv(OUT/'years.csv',years);write_csv(OUT/'cash_year.csv',money)
    ticks,tick_audit=tick_check(all_rows,jp);write_csv(OUT/'tick_trades.csv',ticks);write_json(OUT/'tick_audit.json',tick_audit)
    tick_summary=[]
    for rule in RULES:
        for delay in (1000,5*MINUTE):
            subset=[r for r in ticks if r['rule']==rule.key and r['delay_ms']==delay]
            tick_summary.append({'rule':rule.key,'delay_ms':delay,**stats(subset)})
    write_csv(OUT/'tick_summary.csv',tick_summary)
    # Shared monthly signs preserve contemporaneous dependence between currencies and rules.
    months=[str(m) for m in np.arange(np.datetime64('2018-01'),np.datetime64('2024-01'),dtype='datetime64[M]')]
    keys=[r.key for r in RULES if not r.control];mat=np.zeros((len(months),len(keys)))
    for j,key in enumerate(keys):
        for r in all_rows[key]:
            if r['month'] in months:mat[months.index(r['month']),j]+=r['net_bps']
        norm=np.linalg.norm(mat[:,j]);mat[:,j]/=norm if norm else 1
    sims=np.random.default_rng(1908).choice([-1.,1.],(4000,len(months)))@mat
    adjusted={key:float((1+np.sum(sims.max(axis=1)>=mat[:,j].sum()))/4001) for j,key in enumerate(keys)}
    gates=[]
    for key in keys:
        parts=[r for r in summaries if r['rule']==key and r['period'] in ('Dev','Late')]
        tr=next(r for r in tick_summary if r['rule']==key and r['delay_ms']==1000)
        qualifies=all(r['days']>=100 and r['ci_low']>0 and r['stress_bps']>0 for r in parts) and tr['days']>=30 and tr['net_bps']>0 and adjusted[key]<.05
        gates.append({'rule':key,'conditional_maxT_p':adjusted[key],'research_gate':bool(qualifies)})
    write_csv(OUT/'gates.csv',gates)
    write_json(OUT/'completion.json',{'status':'complete','hypotheses':10,'controls':4,'selected':selected,'research_gate_count':sum(r['research_gate'] for r in gates),'bar_trades':sum(map(len,all_rows.values())),'tick_cases':len(ticks),'future_independently_confirmed':0})
    print('COMPLETE',selected,gates,flush=True)


if __name__=='__main__':main()
