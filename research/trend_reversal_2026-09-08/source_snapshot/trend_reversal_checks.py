"""Descriptive sequence shortlist, tick replay and account reconciliation."""
from __future__ import annotations
import csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import trend_reversal_study as s, trend_reversal_engine as engine
from research import extreme_move_tick_check as tick
from research.institutional_flow_study import TICKS
from research.tick_recheck_weekday import indexed_files,read_ticks


def main():
    primary=json.loads((s.OUT/'selection.json').read_text(encoding='utf-8'))['selected']
    selected=json.loads((s.OUT/'sequence_selection.json').read_text(encoding='utf-8'))['selected']
    protocol={'sequence_selection':selected,'primary_selection':primary,
              'source_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'tick_helper_hash':hashlib.sha256(Path(tick.__file__).read_bytes()).hexdigest(),
              'raw_trades_hash':hashlib.sha256((s.OUT/'late_trades_all.json').read_bytes()).hexdigest(),
              'tick_window':'Apr1-Aug20 2026 broker wall clock; all selected exits intraday TP2R, actual bid/ask, first quote+1sec and separate+5min latency, max60sec stale, 3xactualspread stress. One risk-unit path per event, not a full tick account.'}
    path=s.OUT/'checks_protocol.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=protocol: raise RuntimeError('Checks protocol changed')
    else: s.write_json(path,protocol)
    all_rows=json.loads((s.OUT/'late_trades_all.json').read_text(encoding='utf-8'))
    chosen=[r for r in all_rows if r['config']==selected[r['symbol']]]
    data,_=s.load(); summaries=[]; money=[]
    for symbol in s.SYMBOLS:
        rows=[r for r in chosen if r['symbol']==symbol]
        summaries.append({'symbol':symbol,'config':selected[symbol],**s.metrics(rows)})
    for symbol in (*s.SYMBOLS,'PORTFOLIO'):
        rows=chosen if symbol=='PORTFOLIO' else [r for r in chosen if r['symbol']==symbol]
        for stress in (False,True):
            m,trades,curve=engine.portfolio(rows,data,s.YEAR_START,s.END,.01,stress)
            m.update(symbol=symbol,config='sequence_per_pair' if symbol=='PORTFOLIO' else selected[symbol]); money.append(m)
            stem=f'sequence_{symbol}'+('_stress' if stress else '')
            s.write_csv(s.OUT/(stem+'_trades.csv'),trades); s.write_csv(s.OUT/(stem+'_equity.csv'),curve)
        print('SEQUENCE',symbol,money[-2]['ending_usd'],money[-1]['ending_usd'],flush=True)
    s.write_json(s.OUT/'sequence_money.json',money); s.write_csv(s.OUT/'sequence_summary.csv',summaries)
    groups=defaultdict(list)
    for r in all_rows:
        if r['config'] in {primary[r['symbol']],selected[r['symbol']]} and '2026-04-01'<=r['date']<'2026-08-21':
            assert r['config'].endswith('exit0') and r['base']['target_r']==2 and r['base']['carry_usd_per_lot']==0
            groups[r['symbol'],r['date']].append(r)
    files={sym:dict(indexed_files(TICKS,sym,'2026-04-01','2026-08-20')) for sym in s.SYMBOLS}
    results=[]; audit=defaultdict(int); provenance=[]
    for (symbol,day),group in sorted(groups.items()):
        if day not in files[symbol]: audit[symbol+':missing_day']+=len(group); continue
        path=files[symbol][day]; times,bid,ask=read_ticks(path)
        provenance.append({'symbol':symbol,'date':day,'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()})
        for r in group:
            for delay in (0,299000):
                delayed={**r,'base':{**r['base'],'entry_raw':r['base']['entry_raw']+delay},
                         'stress':{**r['stress'],'entry_raw':r['stress']['entry_raw']+delay}}
                base=tick.replay(times,bid,ask,delayed,data[symbol]['cost']['contract_size'])
                stress=tick.replay(times,bid,ask,delayed,data[symbol]['cost']['contract_size'],True)
                if base is None or stress is None: audit[symbol+':stale_boundary']+=1; continue
                results.append({'symbol':symbol,'config':r['config'],'delay_seconds':1 if delay==0 else 300,
                    'date':day,'month':day[:7],'trend_side':r['trend_side'],'base':base,'stress':stress,'bar_r':r['base']['net_r']})
    tick_summary=[]
    for symbol in s.SYMBOLS:
        for key in sorted({primary[symbol],selected[symbol]}):
            for delay in (1,300):
                rows=[r for r in results if r['symbol']==symbol and r['config']==key and r['delay_seconds']==delay]
                tick_summary.append({'symbol':symbol,'config':key,'delay_seconds':delay,**s.metrics(rows),
                     'matched_bar_r':float(np.mean([r['bar_r'] for r in rows])) if rows else None})
    s.write_csv(s.OUT/'tick_summary.csv',tick_summary); s.write_json(s.OUT/'tick_trades.json',results)
    s.write_json(s.OUT/'tick_audit.json',dict(audit)); s.write_csv(s.OUT/'tick_provenance.csv',provenance)
    # Every generated cash path reconciles; rounding/risk limits use accepted entries.
    cases=0
    for m in json.loads((s.OUT/'money.json').read_text(encoding='utf-8'))+money:
        seq='sequence_per_pair'==m['config'] or m in money
        if seq: stem=f"sequence_{m['symbol']}"+('_stress' if m['stress'] else '')
        else: stem=f"{m['symbol']}_risk{m['risk_pct']:g}"+('_stress' if m['stress'] else '')
        trades=list(csv.DictReader((s.OUT/(stem+'_trades.csv')).open(encoding='utf-8-sig')))
        curve=list(csv.DictReader((s.OUT/(stem+'_equity.csv')).open(encoding='utf-8-sig')))
        assert abs(sum(float(t['pnl_usd']) for t in trades)-m['profit_usd'])<1e-7
        assert abs(float(curve[-1]['equity_usd'])-m['ending_usd'])<1e-7
        for t in trades:
            assert float(t['risk_usd'])<=float(t['equity_at_entry'])*m['risk_pct']/100+1e-8
            assert float(t['entry_raw'])>float(t['signal_raw']) and float(t['exit_raw'])>float(t['entry_raw'])
        cases+=1
    s.write_json(s.OUT/'account_checks.json',{'cash_cases':cases,'raw_late_records':len(all_rows),'tick_event_paths':len(results),
        'all_reconciled':True,'tick_audit':dict(audit),'independent_confirmations':0})


if __name__=='__main__': main()
