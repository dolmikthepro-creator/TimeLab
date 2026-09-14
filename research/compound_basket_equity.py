"""Replay the frozen basket with margin equal to 1% of equity at each entry."""
import collections
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as engine, saved_runs

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/sl_tp_basket_2026-09-14'
OUTPUT=ROOT/'reports/compound_basket_5000_2026-09-14'
STEP=1800000
BASE_NOTIONAL=5000.
BASE_COST=.85


def iso(t): return datetime.fromtimestamp(t/1000,timezone.utc).isoformat()
def timestamp(s): return int(datetime.fromisoformat(s).timestamp()*1000)
def csv_write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=';');w.writeheader();w.writerows(rows)


class Prices:
    def __init__(self,bars):
        self.values={s:tuple(np.array([b[k] for b in v]) for k in ('time','open','close')) for s,v in bars.items()}

    def get(self,symbol,t,at_open=False):
        times,opens,closes=self.values[symbol]
        if at_open:
            k=int(np.searchsorted(times,t))
            if k<len(times) and times[k]==t:return float(opens[k])
        # The current bar's close is never available when sizing its entry.
        k=int(np.searchsorted(times+STEP,t,side='right'))-1
        if k<0:raise ValueError(f'No completed price for {symbol} at {t}')
        return float(closes[k])


def simulate(trades,prices,start,end,initial=5000.,margin_fraction=.01,leverage=100.,basis='equity',fixed_margin=None):
    if basis not in ('equity','balance'):raise ValueError('Unknown sizing basis')
    entries=collections.defaultdict(list)
    for n,t in enumerate(trades):
        if not(start<=t['entry_time_ms']<t['exit_time_ms']<=end):raise ValueError('Trade outside replay interval')
        entries[t['entry_time_ms']].append(dict(t,replay_id=n))
    timeline=sorted(set(range(start,end+1,STEP))|set(entries)|{t['exit_time_ms'] for t in trades}|{end})
    balance=initial;active={};executed=[];points=[];max_margin=0.;max_positions=0

    def equity(t,at_open=False):
        return balance+sum((prices.get(p['symbol'],t,at_open)/p['entry_price']-1)*p['sign']*p['notional'] for p in active.values())

    def record(t,stage,at_open=False):
        nonlocal max_margin,max_positions
        eq=equity(t,at_open);used=sum(p['margin'] for p in active.values())
        max_margin=max(max_margin,used);max_positions=max(max_positions,len(active))
        points.append(dict(time_ms=t,time=iso(t),stage=stage,balance=balance,equity=eq,used_margin=used,positions=len(active)))

    for t in timeline:
        # Stops are recognized at the end of their OHLC bar, consistently with
        # the frozen basket simulator. Their cash flow is known before new opens.
        for key,p in list(active.items()):
            if p['exit_time_ms']==t:
                balance+=p['gross_pnl']
                executed.append(dict(p,balance_after_exit=balance))
                del active[key]
        record(t,'bar_close')
        ordered=sorted(entries.get(t,[]),key=lambda p:(-p['priority_score'],p['candidate']))
        for trade in ordered:
            assert not any(p['symbol']==trade['symbol'] for p in active.values())
            assert len(active)<3
            eq=equity(t,True)
            capital=eq if basis=='equity' else balance
            margin=capital*margin_fraction if fixed_margin is None else fixed_margin
            notional=margin*leverage
            scale=notional/BASE_NOTIONAL;cost=BASE_COST*scale
            used=sum(p['margin'] for p in active.values())
            if margin<=0 or eq-used<margin+cost:
                raise ValueError('Insufficient margin: cannot replay the same accepted trades')
            assert abs(prices.get(trade['symbol'],t,True)-trade['entry_price'])<1e-8
            balance-=cost
            active[trade['replay_id']]=dict(trade,capital_at_entry=capital,equity_at_entry=eq,
                                           margin=margin,notional=notional,scale=scale,cost=cost,
                                           gross_pnl=(trade['pnl_usd']+BASE_COST)*scale,
                                           net_pnl=trade['pnl_usd']*scale)
            record(t,'after_entry',True)
    assert not active and len(executed)==len(trades)
    assert abs(initial+sum(p['net_pnl'] for p in executed)-balance)<1e-6
    eq=np.array([p['equity'] for p in points]);peak=np.maximum.accumulate(np.r_[initial,eq])[1:]
    dd=peak-eq;dd_pct=dd/peak*100
    for p,d,percent in zip(points,dd,dd_pct):p.update(drawdown_usd=float(d),drawdown_pct=float(percent))
    summary=dict(initial=initial,ending_equity=balance,net_profit=balance-initial,return_pct=(balance/initial-1)*100,
                 trades=len(executed),max_drawdown_usd=float(dd.max()),max_drawdown_pct=float(dd_pct.max()),
                 minimum_equity=float(eq.min()),maximum_equity=float(eq.max()),maximum_used_margin=max_margin,
                 maximum_positions=max_positions,total_cost=sum(p['cost'] for p in executed),
                 minimum_entry_margin=min(p['margin'] for p in executed),maximum_entry_margin=max(p['margin'] for p in executed),
                 last_entry_margin=max(executed,key=lambda p:p['entry_time_ms'])['margin'],
                 next_margin_at_final_equity=balance*margin_fraction,basis=basis,
                 first_entry=iso(min(t['entry_time_ms'] for t in trades)),last_exit=iso(max(t['exit_time_ms'] for t in trades)))
    return summary,points,executed


def load_trades(variant):
    with (SOURCE/f'{variant}_test_trades.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f,delimiter=';'))
    for r in rows:
        for k in ('candidate','entry_time_ms','exit_time_ms','planned_exit_time_ms','sign'):r[k]=int(r[k])
        for k in ('entry_price','pnl_usd','priority_score'):r[k]=float(r[k])
        r.pop('equity',None)
    return rows


def render(series,summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,dd)=plt.subplots(2,1,figsize=(12,7.8),sharex=True,gridspec_kw={'height_ratios':[3,1]},layout='constrained')
    fig.patch.set_facecolor('#f8fafc')
    colors={'sl_tp':'#087f8c','time':'#8b6bb1'}
    for mode,label in [('sl_tp','SL + TP'),('time','Выход по времени')]:
        values=series[mode]
        dates=[datetime.fromtimestamp(x['time_ms']/1000,timezone.utc) for x in values]
        ending=summaries[mode]['ending_equity']
        ax.plot(dates,[x['equity'] for x in values],color=colors[mode],linewidth=1.6 if mode=='sl_tp' else 1.2,
                alpha=1 if mode=='sl_tp' else .8,label=f'{label}: ${ending:,.0f} ({summaries[mode]["return_pct"]:+.2f}%)')
        dd.plot(dates,[-x['drawdown_pct'] for x in values],color=colors[mode],linewidth=1.1)
    ax.axhline(5000,color='#94a3b8',linewidth=.8,linestyle='--')
    ax.set_title('Корзина из 7 паттернов: депозит $5 000, маржа 1% капитала',loc='left',fontsize=17,fontweight='bold',pad=16)
    ax.text(0,1.01,'Плечо 1:100 • общий Test: 18.01.2025–11.09.2026 • размер позиции пересчитывается при входе',
            transform=ax.transAxes,fontsize=10,color='#475569')
    ax.set_ylabel('Капитал с открытыми позициями, $');ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
    ax.legend(loc='upper left',frameon=False);dd.set_ylabel('Просадка, %')
    dd.xaxis.set_major_locator(mdates.MonthLocator(interval=3));dd.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    for axes in (ax,dd):axes.grid(alpha=.2);axes.set_facecolor('#ffffff')
    fig.supxlabel('Издержки масштабируются с объёмом. Оценка по M30 и ценам входов; исторический Test участвовал в отборе.',fontsize=9,color='#475569')
    fig.savefig(OUTPUT/'equity_curve.png',dpi=170)
    fig.savefig(OUTPUT/'equity_curve.svg')
    plt.close(fig)


def main():
    OUTPUT.mkdir(exist_ok=True);saved_runs.enable_history_compression(OUTPUT)
    previous=json.loads((SOURCE/'summary.json').read_text(encoding='utf-8'))
    period=previous['periods']['test'];start,end=timestamp(period['start']),timestamp(period['end'])
    bars={s:engine.read_mt5_cache(ROOT/'x64/Release/data/mt5_cache',s,'M30') for s in ('GBPUSD','USDJPY','XAUUSD')}
    prices=Prices(bars);summaries={};series={}
    for mode in ('sl_tp','time'):
        trades=load_trades(mode)
        summary,points,executed=simulate(trades,prices,start,end)
        summaries[mode]=summary;series[mode]=points
        csv_write(OUTPUT/f'{mode}_equity.csv',points);csv_write(OUTPUT/f'{mode}_trades.csv',executed)
        fixed,_,_=simulate(trades,prices,start,end,fixed_margin=50.)
        assert abs(fixed['net_profit']-previous['comparisons'][mode]['test']['total'])<1e-6
        balance,_,_=simulate(trades,prices,start,end,basis='balance')
        summaries[f'{mode}_fixed_margin_50']=fixed;summaries[f'{mode}_balance_basis']=balance
    output=dict(period=period,initial=5000,margin_fraction=.01,leverage=100,base_cost_per_5000_notional=.85,
                definition='1% of equity including open PnL immediately before each entry; fee scales with notional and is charged upfront. No volume rounding, swaps or tick execution. Frozen signals, priorities and exits.',
                scenarios=summaries)
    (OUTPUT/'summary.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    render(series,summaries)
    print(json.dumps(output,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
