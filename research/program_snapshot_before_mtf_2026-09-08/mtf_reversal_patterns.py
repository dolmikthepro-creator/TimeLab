"""Reversal sequences on M15/H1 with strictly completed higher-timeframe context."""
from __future__ import annotations
import numpy as np
if __package__:
    from . import flag_patterns as common
else:
    import flag_patterns as common

VERSION='mtf_reversal_v1'
MINUTE=60_000; M15=15*MINUTE; HOUR=60*MINUTE
WINDOWS=(24,48); STRENGTHS=('medium','strong')
MODES=('fade','structure','failed_renewal','break_retest','two_closes')
ARCHITECTURES=('M15','H1','M15_H1','H1_H4','H1_to_M15','H1_to_M15_H4')
ARCH_LABELS={'M15':'M15 самостоятельно','H1':'H1 самостоятельно',
             'M15_H1':'M15 + направление H1','H1_H4':'H1 + направление H4',
             'H1_to_M15':'Тренд H1 → вход M15','H1_to_M15_H4':'Тренд H1 → вход M15 + H4'}
MODE_LABELS={'fade':'Сразу против тренда (контроль)','structure':'Слом структуры',
             'failed_renewal':'Неудачное обновление','break_retest':'Слом → ретест','two_closes':'Два закрытия за SMA12'}
SPEC={'windows_bars':WINDOWS,'strength_atr':{'medium':[3,5],'strong':[5,None]},
      'efficiency_min':.35,'close_quality_min':.75,'max_single_body_share':.65,
      'cooldown_setup_bars':48,'confirm_setup_bars':12,'structure_trigger_bars':6,
      'higher_fast':20,'higher_slow':50,'higher_slope_bars':5,'higher_rule':'align trade with last CLOSED higher trend',
      'input':'M15 only; H1/H4 aggregated in broker-clock aligned COMPLETE buckets',
      'stop_atr':'ATR20 excluding last trend bar, frozen at setup; identical for H1 and H1→M15'}


def aggregate(bars,minutes):
    """No partial bucket; future changes cannot alter any already completed candle."""
    if minutes==15: return list(bars)
    duration=minutes*MINUTE; count=minutes//15; groups={}
    for b in bars: groups.setdefault(b['time']//duration*duration,[]).append(b)
    out=[]
    for start,group in sorted(groups.items()):
        if len(group)!=count or any(b['time']!=start+i*M15 for i,b in enumerate(group)): continue
        out.append({'time':start,'open':group[0]['open'],'high':max(b['high'] for b in group),
                    'low':min(b['low'] for b in group),'close':group[-1]['close'],
                    'volume':sum(b.get('volume',0.) for b in group)})
    return out


def prepare(bars):
    data={minutes:common.arrays_from_bars(aggregate(bars,minutes)) for minutes in (15,60,240)}
    for minutes,a in data.items():
        if not len(a['time']):
            a['trend']=np.asarray([],dtype=np.int8)
            continue
        c=a['close']; fast=common.previous_mean(c,20); slow=common.previous_mean(c,50)
        # At index i use bars through i, once that bar has closed.
        f=np.r_[fast[1:],np.mean(c[-20:]) if len(c)>=20 else np.nan]
        z=np.r_[slow[1:],np.mean(c[-50:]) if len(c)>=50 else np.nan]
        slope=np.r_[np.full(5,np.nan),f[:-5]] if len(f)>=5 else np.full(len(f),np.nan)
        a['trend']=np.where((f>z)&(f>slope),1,np.where((f<z)&(f<slope),-1,0)).astype(np.int8)
    return data


def last_closed(a,minutes,ready):
    i=int(np.searchsorted(a['time']+minutes*MINUTE,ready,side='right')-1)
    if i<0 or ready-(a['time'][i]+minutes*MINUTE)>minutes*MINUTE: return None
    return i


def episodes(a,minutes,window):
    step=minutes*MINUTE; bad=np.r_[0,np.cumsum(np.diff(a['time'])!=step)]; blocked=-1; out=[]
    for i in range(window+20,len(a['time'])):
        if a['time'][i]<blocked: continue
        first=i-window+1
        if bad[i]!=bad[first]: continue
        atr=float(a['atr'][first]); vol=float(a['atr'][i])
        if not np.isfinite(atr) or atr<=0 or not np.isfinite(vol) or vol<=0: continue
        move=float(a['close'][i]-a['open'][first]); amp=abs(move); score=amp/atr
        if score<3: continue
        path=np.abs(np.diff(np.r_[a['open'][first],a['close'][first:i+1]])).sum()
        hi=float(max(a['high'][first:i+1])); lo=float(min(a['low'][first:i+1])); side=1 if move>0 else -1
        quality=(a['close'][i]-lo if side>0 else hi-a['close'][i])/(hi-lo) if hi>lo else 0
        if amp<.35*path or quality<.75 or max(abs(a['close'][first:i+1]-a['open'][first:i+1]))>.65*amp: continue
        out.append({'setup_index':i,'setup_raw':int(a['time'][i]),'ready_raw':int(a['time'][i])+step,
                    'setup_minutes':minutes,'window':window,'strength':'medium' if score<5 else 'strong',
                    'trend_side':side,'atr':atr,'risk_atr':vol,'extreme':hi if side>0 else lo,'score':score})
        blocked=int(a['time'][i])+48*step
    return out


def confirmations(a,minutes,event):
    """Start at the first LOWER bar opened AFTER setup availability, never its interior."""
    step=minutes*MINUTE; ready=event['ready_raw']; start=int(np.searchsorted(a['time'],ready))
    if start<len(a['time']) and a['time'][start]!=ready: return {}
    # Immediate control uses the just-closed trigger bar, whose close is already available.
    out={}
    if start>0 and a['time'][start-1]+step==ready: out['fade']=start-1
    side=event['trend_side']; atr=event['atr']; c=side*a['close']; o=side*a['open']
    hi=a['high'] if side>0 else -a['low']; lo=a['low'] if side>0 else -a['high']
    peak=side*event['extreme']; pull=None; trough=None; rebound=False; broken=None
    deadline=ready+12*event['setup_minutes']*MINUTE
    for k in range(start,len(c)):
        if a['time'][k]+step>deadline or a['time'][k]!=ready+(k-start)*step: break
        if k<13: continue
        if pull is None: peak=max(peak,float(hi[k]))
        level=float(min(lo[k-6:k])); structure=c[k]<level-.05*atr and peak-c[k]>=.75*atr
        if structure and 'structure' not in out: out['structure']=k
        if broken is not None and 'break_retest' not in out:
            bk,lev=broken
            if k>bk and hi[k]>=lev-.15*atr and c[k]<lev-.05*atr and c[k]<o[k]: out['break_retest']=k
        if structure and broken is None: broken=(k,level)
        if k>=start+1 and 'two_closes' not in out and peak-c[k]>=atr:
            if c[k]<np.mean(c[k-12:k]) and c[k-1]<np.mean(c[k-13:k-1]): out['two_closes']=k
        if pull is None and peak-c[k]>=atr: pull=k; trough=float(lo[k])
        elif pull is not None and 'failed_renewal' not in out:
            if hi[k]>peak+.1*atr: break
            if not rebound:
                if c[k]>=trough+.5*atr: rebound=True
                else: trough=min(trough,float(lo[k]))
            elif c[k]<trough-.05*atr: out['failed_renewal']=k
    return out


def family(architecture,window,strength,mode): return f'{architecture}:{window}:{strength}:{mode}'


def events(data):
    out=[]
    for setup_minutes in (15,60):
        architectures=('M15','M15_H1') if setup_minutes==15 else ('H1','H1_H4','H1_to_M15','H1_to_M15_H4')
        for w in WINDOWS:
            for event in episodes(data[setup_minutes],setup_minutes,w):
                confirmations_by={m:confirmations(data[m],m,event) for m in ({15,60} if setup_minutes==60 else {15})}
                for architecture in architectures:
                    trigger_minutes=15 if architecture.startswith('M15') or '_to_M15' in architecture else 60
                    a=data[trigger_minutes]
                    higher=60 if architecture=='M15_H1' else 240 if architecture in ('H1_H4','H1_to_M15_H4') else None
                    for mode,k in confirmations_by[trigger_minutes].items():
                        ready=int(a['time'][k])+trigger_minutes*MINUTE
                        context_close=None
                        if higher:
                            ci=last_closed(data[higher],higher,ready)
                            if ci is None or data[higher]['trend'][ci]!=-event['trend_side']: continue
                            context_close=int(data[higher]['time'][ci])+higher*MINUTE
                        # Map to the last completed M15 candle, also used by native catalogue.
                        ix=int(np.searchsorted(data[15]['time'],ready-M15))
                        if ix>=len(data[15]['time']) or data[15]['time'][ix]!=ready-M15: continue
                        out.append({**event,'architecture':architecture,'mode':mode,'family':family(architecture,w,event['strength'],mode),
                                    'signal_index':ix,'signal_raw':ready-M15,'entry_raw':ready,'prediction':-event['trend_side'],
                                    'context_close_raw':context_close,'trigger_minutes':trigger_minutes})
    return sorted(out,key=lambda e:(e['entry_raw'],e['family']))


def detect(bars,tf_minutes): return events(prepare(bars)) if tf_minutes==15 and bars else []


def patterns_from_events(events,n):
    catalog={}
    for arch in ARCHITECTURES:
        for window in WINDOWS:
            for strength in STRENGTHS:
                for mode in MODES:
                    f=family(arch,window,strength,mode)
                    label=f"{ARCH_LABELS[arch]} · {window} свечей · {'средний' if strength=='medium' else 'сильный'} · {MODE_LABELS[mode]}"
                    for name,side in (('long',1),('short',-1),('both',0)):
                        catalog[f'{f}:{name}']={'family':f,'side':side,'label':label+' · '+name.upper(),
                            'fixed_relation':'CONTINUATION','trade_direction':name.upper(),'candle_shape':label,
                            'wick_profile':'M15/H1/H4; только закрытые свечи; исследование',
                            'mask':np.zeros(n,bool),'event_sign':np.zeros(n,np.int8)}
    for e in events:
        for name in ('long' if e['prediction']>0 else 'short','both'):
            spec=catalog[f"{e['family']}:{name}"]; k=e['signal_index']; spec['mask'][k]=True; spec['event_sign'][k]=e['prediction']
    return catalog
