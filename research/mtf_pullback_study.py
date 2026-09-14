"""Second declared round: H4 permissiveness and causal resting-limit execution."""
from __future__ import annotations
import argparse,hashlib,json,sys,shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import mtf_reversal_study as s,mtf_pullback_engine as engine

OUT=Path('research/mtf_pullback_2026-09-09')
GROUPS={f'{context}_{entry}':(context,offset) for context in ('none','strict','relaxed') for entry,offset in (('market',0.),('limit25',.25),('limit50',.5))}
CONFIGS=tuple(f'{group}:{w}:{strength}:{mode}' for group in GROUPS for w in (24,48) for strength in ('medium','strong') for mode in ('structure','two_closes'))


def context_allowed(d,event,mode):
    if mode=='none':return True,None
    a=d['frames'][240];i=s.p.last_closed(a,240,event['entry_raw'])
    if i is None or i<55:return False,None
    close_raw=int(a['time'][i])+4*s.p.HOUR;direction=int(a['trend'][i]);side=event['prediction']
    if mode=='strict':return direction==side,close_raw
    atr=float(a['atr'][i]);slope=float(np.mean(a['close'][i-19:i+1])-np.mean(a['close'][i-24:i-4]))
    if not np.isfinite(atr) or atr<=0:return False,close_raw
    return not (direction==-side and abs(slope)>.25*atr),close_raw


def simulate(data,start,end):
    out={k:[] for k in CONFIGS};audit=defaultdict(int)
    for symbol,d in data.items():
        for ev in d['events']:
            if ev['architecture']!='H1_to_M15' or ev['mode'] not in ('structure','two_closes') or not start<=ev['entry_raw']<end:continue
            for group,(context,offset) in GROUPS.items():
                okay,known=context_allowed(d,ev,context)
                if not okay:audit[group+':context']+=1;continue
                key=f"{group}:{ev['window']}:{ev['strength']}:{ev['mode']}"
                base,status=engine.execute(d['a'],ev,symbol,d['cost'],offset,end)
                audit[group+':'+status]+=1
                if base is None:continue
                stress,_=engine.execute(d['a'],ev,symbol,d['cost'],offset,end,True);assert stress is not None
                day=s.iso(base['entry_raw'])[:10]
                out[key].append({'config':key,'architecture':group,'symbol':symbol,'trend_raw':ev['setup_raw'],
                    'trend_side':ev['trend_side'],'setup_ready_raw':ev['ready_raw'],'context_close_raw':known,
                    'risk_atr':ev['risk_atr'],'date':day,'month':day[:7],'year':int(day[:4]),'base':base,'stress':stress})
    return out,dict(audit)


def metric(key,rows):
    return {**s.metric_row(key,rows),'filled':sum(r['base']['filled'] for r in rows),'stress_filled':sum(r['stress']['filled'] for r in rows)}


def protocol():
    return {'version':1,'declared':'2026-09-09','configs':CONFIGS,'groups':GROUPS,
        'hypothesis':'After first MTF study: relax H4 only when no strongly opposing trend; improve entry with .25/.50frozenH1ATR limit retracement. Same H1setup, M15structure/twocloses, 24/48bars medium/strong. No extra exit tuning.',
        'context':'none / strictH4same-as-entry / relaxed permits neutral or weak opposition, rejects opposing trend when abs(SMA20now-SMA20fivebarsago)>.25ATR20H4. Last completeH4only, min55bars, same staleness policy.',
        'entry':'Only when BASE forecast RTcost/risk<=.12, same filter under stress. Market or same price limit from bidopen+BASEspread for buys minus side*.25/.5setupRiskATR; expires after1hour. Limit can fill in firstM15, no favorable price improvement, no TP credit within fill bar; stop wins. Stop2setupRiskATR TP2R flat22, max12h from orderplacement. Both base/stress simulate fills separately. Real bidask replay required for shortlist.',
        'account':'Order risk/notional reserved at submission BEFORE fill outcome. No PnL while pending. Unfilled order expires with zero commission/PnL, remains a zero-return opportunity in selection statistics. Filled mark known only at M15barend; intrabarDD not reconstructed. Same cap/minlot settings as MTF round1; sizes never use future fills.',
        'selection':'Same Dev2022Aug-2024July, Validation2024July-2025July, finalyearJuly2025-July2026; already searched history not independent. Choose1config/group by old devrank plus Nfilled>=100 forenough, >=150 fordevgate, filled eachhalf>=50 fordevgate. MaxT72. Validation Norders60 andfilled40, positivecoststress andCIlo. Choose group before finalyear. CADtransferonly. No cherry-pick positive finalpair.',
        'hashes':{Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (s,s.p,engine,engine.base)},
        'runner':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'first_round_results_hash':hashlib.sha256((s.OUT/'all_stages.csv').read_bytes()).hexdigest()}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--declare',action='store_true');args=ap.parse_args();OUT.mkdir(exist_ok=True)
    expected=json.loads(json.dumps(protocol()))
    if args.declare:
        if (OUT/'protocol.json').exists():raise RuntimeError('Already declared')
        s.write_json(OUT/'protocol.json',expected);snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
        for m in (s,s.p,engine,engine.base):shutil.copy2(m.__file__,snap/Path(m.__file__).name)
        shutil.copy2(__file__,snap/Path(__file__).name);print('DECLARED72');return
    if json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))!=expected:raise RuntimeError('Protocol changed')
    data,coverage=s.load();s.write_csv(OUT/'coverage.csv',coverage)
    dev,da=simulate({k:data[k] for k in s.FX6},s.START,s.VALID);ranking=[]
    for key,rows in dev.items():
        r=s.dev_rank(key,rows);r.update(filled=sum(t['base']['filled'] for t in rows));r['enough'] &=r['filled']>=100
        filledhalves=[sum(t['base']['filled'] for t in rows if lo<=t['base']['entry_raw']<hi) for lo,hi in ((s.START,s.MID),(s.MID,s.VALID))]
        r['economic_gate'] &=r['filled']>=150 and min(filledhalves)>=50;ranking.append(r)
    months=[str(x) for x in np.arange(np.datetime64('2022-08'),np.datetime64('2024-08'),dtype='datetime64[M]')]
    matrix=np.zeros((len(months),len(CONFIGS)))
    for j,k in enumerate(CONFIGS):
        for t in dev[k]:matrix[months.index(t['month']),j]+=t['stress']['net_r']
        norm=np.linalg.norm(matrix[:,j]);matrix[:,j]/=norm if norm else 1.
    simulations=np.random.default_rng(9909).choice([-1.,1.],(4000,len(months)))@matrix
    for j,r in enumerate(ranking):
        r['conditional_maxT_p']=float((1+sum(simulations.max(axis=1)>=matrix[:,j].sum()))/4001)
        r['dev_gate']=bool(r['economic_gate'] and r['conditional_maxT_p']<.05)
    selected={g:max([r for r in ranking if r['architecture']==g],key=s.rank)['config'] for g in GROUPS}
    s.write_csv(OUT/'development.csv',sorted(ranking,key=s.rank,reverse=True));s.write_json(OUT/'development_selection.json',selected)
    print('SELECTED',selected,flush=True)
    val,va=simulate({k:data[k] for k in s.FX6},s.VALID,s.TEST);vr=[]
    for g,key in selected.items():
        r=metric(key,val[key]);dr=next(x for x in ranking if x['config']==key)
        halves=[s.metrics([t for t in val[key] if lo<=t['base']['entry_raw']<hi]) for lo,hi in ((s.VALID,s.timestamp('2025-01-13')),(s.timestamp('2025-01-13'),s.TEST))]
        r['floor']=min(x['stress_r'] for x in halves) if all(x['n'] for x in halves) else -100.
        r['enough']=r['n']>=60 and r['filled']>=40;r['both_gates']=bool(dr['dev_gate'] and r['enough'] and r['stress_r']>0 and r['ci_low']>0);vr.append(r)
    winner=max(vr,key=lambda r:(r['both_gates'],r['enough'],r['floor'],r['stress_r'] if r['n'] else -100,r['n']))
    s.write_csv(OUT/'validation_selection.csv',vr);s.write_json(OUT/'final_selection.json',{'winner':winner['config'],'gates_passed':winner['both_gates'],'chosen_before_finalyear':True})
    print('WINNER',winner['config'],'gates',winner['both_gates'],flush=True)
    final,fa=simulate(data,s.TEST,s.END);summaries=[];pairs=[]
    for period,collection in (('Dev',dev),('Validation',val),('TestYear',final)):
        for key,rs in collection.items():
            summaries.append({'period':period,**metric(key,[r for r in rs if r['symbol'] in s.FX6])})
            if key in selected.values():
                for sym in s.SYMBOLS:pairs.append({'period':period,'symbol':sym,**metric(key,[r for r in rs if r['symbol']==sym])})
    s.write_csv(OUT/'all_stages.csv',summaries);s.write_csv(OUT/'pairs.csv',pairs)
    s.write_json(OUT/'selected_trades.json',[r for key in selected.values() for r in final[key]])
    s.write_json(OUT/'all_test_orders.json',[r for rs in final.values() for r in rs]);s.write_json(OUT/'execution_audit.json',{'Dev':da,'Validation':va,'Test':fa})
    money=[];cases=[(g,k,s.FX6) for g,k in selected.items()]+[(sym,winner['config'],(sym,)) for sym in s.SYMBOLS]+[('WINNER_FX7',winner['config'],s.SYMBOLS)]
    for name,key,syms in cases:
        rs=[r for r in final[key] if r['symbol'] in syms]
        for risk in (.005,.01):
            for stress in (False,True):
                m,trades,curve=engine.portfolio(rs,data,s.TEST,s.END,risk,stress);m.update(name=name,config=key);money.append(m)
                stem=f'{name}_risk{risk*100:g}'+('_stress' if stress else '')
                s.write_csv(OUT/(stem+'_orders.csv'),trades);s.write_csv(OUT/(stem+'_equity.csv'),curve)
        print('MONEY',name,money[-2]['ending_usd'],money[-1]['ending_usd'],flush=True)
    s.write_json(OUT/'money.json',money);s.write_json(OUT/'completion.json',{'configs':72,'dev_pass':sum(r['dev_gate'] for r in ranking),'winner_gate':winner['both_gates'],'money_cases':len(money)})


if __name__=='__main__':main()
