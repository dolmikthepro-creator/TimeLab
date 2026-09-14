"""Explicitly exploratory per-symbol follow-up after pooled36 failed.

This adds selection across252 symbol/config cells. It is not fresh validation.
Choose two distinct symbols using development only, then show all later failures.
"""
import csv,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import extreme_move_study as e,extreme_move_tick_check as tick


def main():
    dev=[r for r in csv.DictReader((e.OUT/'symbol_metrics.csv').open(encoding='utf-8-sig')) if r['period']=='Dev' and int(r['n'])>=80]
    picks=[];symbols=set()
    for r in sorted(dev,key=lambda r:float(r['stress_r']),reverse=True):
        if r['symbol'] in symbols:continue
        picks.append({'config':r['config'],'symbol':r['symbol']});symbols.add(r['symbol'])
        if len(picks)==2:break
    expected={'selected':picks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'selection':'Posthocdiagnostic after pooled study failed.252symbol/configcells. DevN>=80 sortedstressR, top2distinctsymbols. Late not used for selection. Both development CIs include zero. No reliability confirmation or corrected significance claim.'}
    path=e.OUT/'diagnostic_protocol.json'
    if path.exists():assert json.loads(path.read_text())==expected
    else:e.write_json(path,expected)
    rows=json.loads((e.OUT/'all_trades.json').read_text());data,_=e.load();summaries=[];money=[];tick_summary=[]
    for i,pick in enumerate(picks,1):
        rs=[r for r in rows if r['config']==pick['config'] and r['symbol']==pick['symbol']]
        for name,start,end in [('Dev',e.START,e.LATE),('Late',e.LATE,e.END),('LastYear',e.YEAR_START,e.END)]:
            summaries.append({**pick,'period':name,**e.metrics([r for r in rs if start<=r['base']['entry_raw']<end])})
        for risk in (.005,.01):
            for stress in (False,True):
                s,tr,curve=e.portfolio(rs,data,e.YEAR_START,e.END,risk,stress)
                artifact=f'diagnostic_{i}_risk{risk*100:g}'+('_stress' if stress else '')
                money.append({**pick,'artifact':artifact,**s});e.write_csv(e.OUT/(artifact+'_equity.csv'),curve);e.write_csv(e.OUT/(artifact+'_trades.csv'),tr)
        files=dict(tick.indexed_files(tick.TICKS,pick['symbol'],'2026-04-01','2026-08-20'));replayed=[]
        for r in rs:
            if r['date'] not in files:continue
            t,b,a=tick.read_ticks(files[r['date']]);contract=data[pick['symbol']]['cost']['contract_size']
            base=tick.replay(t,b,a,r,contract);stress=tick.replay(t,b,a,r,contract,True)
            if base is not None and stress is not None:replayed.append({**r,'base':base,'stress':stress})
        tick_summary.append({**pick,**e.metrics(replayed)})
    e.write_csv(e.OUT/'diagnostic_summary.csv',summaries);e.write_json(e.OUT/'diagnostic_money.json',money)
    e.write_csv(e.OUT/'diagnostic_ticks.csv',tick_summary)
    for r in summaries:print(r)
    for r in money:
        if r['risk_pct']==1 and not r['stress']:print(r)


if __name__=='__main__':main()
