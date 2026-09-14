"""Closed-bar trend episodes and reversal sequences. No future reversal labels here."""
from __future__ import annotations
import numpy as np
if __package__:
    from . import flag_patterns as common
else:
    import flag_patterns as common

VERSION = 'trend_reversal_v1'
HOUR = 3_600_000
WINDOWS = (24, 48)
STRENGTHS = ('medium', 'strong')
MODES = ('fade', 'structure', 'failed_renewal', 'break_retest', 'two_closes')
LABELS = {'fade': 'Сразу против тренда · контроль', 'structure': 'Откат → слом 6 свечей',
          'failed_renewal': 'Откат → неудачное обновление → пробой впадины',
          'break_retest': 'Слом структуры → ретест', 'two_closes': 'Два закрытия за SMA12'}
SPEC = {'windows': WINDOWS, 'medium_atr': [3., 5.], 'strong_atr_min': 5.,
        'efficiency_min': .35, 'close_quality_min': .75, 'max_body_share': .65,
        'episode_cooldown_hours': 48, 'confirmation_hours': 12, 'timeframe_minutes': 60}


def episodes(a, window):
    """Freeze the FIRST qualified medium/strong trend, never a retrospectively found top."""
    result=[]; blocked=-1; n=len(a['time'])
    bad=np.r_[0, np.cumsum(np.diff(a['time']) != HOUR)]
    for i in range(max(140, window+20), n):
        if a['time'][i]<blocked: continue
        first=i-window+1
        if bad[i]!=bad[first]: continue
        atr=float(a['atr'][first]); move=float(a['close'][i]-a['open'][first])
        if not np.isfinite(atr) or atr<=0: continue
        amp=abs(move); score=amp/atr
        if score<3: continue
        path=float(np.abs(np.diff(np.r_[a['open'][first],a['close'][first:i+1]])).sum())
        efficiency=amp/path if path else 0
        hi=float(max(a['high'][first:i+1])); lo=float(min(a['low'][first:i+1]))
        side=1 if move>0 else -1
        quality=(a['close'][i]-lo if side>0 else hi-a['close'][i])/(hi-lo) if hi>lo else 0
        body_share=float(max(abs(a['close'][first:i+1]-a['open'][first:i+1])))/amp
        if efficiency<.35 or quality<.75 or body_share>.65: continue
        extreme=hi if side>0 else lo
        old=float(max(a['high'][first-120:first]) if side>0 else min(a['low'][first-120:first]))
        wick=(a['high'][i]-max(a['open'][i],a['close'][i]) if side>0 else min(a['open'][i],a['close'][i])-a['low'][i])
        rng=a['high'][i]-a['low'][i]
        result.append({'trend_index':i, 'trend_raw':int(a['time'][i]), 'trend_start':first,
                       'trend_side':side, 'window':window, 'strength':'medium' if score<5 else 'strong',
                       'atr':atr, 'amplitude':amp, 'score':score, 'efficiency':efficiency,
                       'extreme':extreme, 'body_share':body_share,
                       'stall':bool(side*(a['close'][i]-a['close'][i-6])<.25*amp),
                       'wick':bool(rng>0 and wick/rng>=.4),
                       'old_level':bool(abs(extreme-old)<=.5*atr),
                       'contraction':bool(np.mean(a['tr'][i-5:i+1])<=.75*np.mean(a['tr'][i-11:i-5]))})
        blocked=int(a['time'][i])+48*HOUR
    return result


def confirmations(a, event):
    """First close per sequence; prefix invariant, including the last closed bar."""
    i=event['trend_index']; s=event['trend_side']; atr=event['atr']
    c=s*a['close']; o=s*a['open']; hi=a['high'] if s>0 else -a['low']; lo=a['low'] if s>0 else -a['high']
    out={'fade': i}; peak=s*event['extreme']; pull=None; trough=None; rebound=False; broken=None
    for k in range(i+1, min(len(c), i+13)):
        if a['time'][k]!=a['time'][i]+(k-i)*HOUR: break
        # The running peak can advance only BEFORE a pullback freezes its reference.
        if pull is None: peak=max(peak,float(hi[k]))
        level=float(min(lo[k-6:k]))
        structure=c[k]<level-.05*atr and peak-c[k]>=.75*atr
        if structure and 'structure' not in out: out['structure']=k
        if broken is not None and 'break_retest' not in out:
            bk,lev=broken
            if k>bk and hi[k]>=lev-.15*atr and c[k]<lev-.05*atr and c[k]<o[k]: out['break_retest']=k
        if structure and broken is None: broken=(k,level)
        if 'two_closes' not in out and k>=i+2 and peak-c[k]>=atr:
            if c[k]<np.mean(c[k-12:k]) and c[k-1]<np.mean(c[k-13:k-1]): out['two_closes']=k
        if pull is None and peak-c[k]>=atr:
            pull=k; trough=float(lo[k])
        elif pull is not None and 'failed_renewal' not in out:
            if hi[k]>peak+.1*atr:
                # Failed episode stays failed; no search for a prettier second top.
                break
            if not rebound:
                if c[k]>=trough+.5*atr: rebound=True
                else: trough=min(trough,float(lo[k]))
            elif c[k]<trough-.05*atr:
                out['failed_renewal']=k
    return out


def family(window, strength, mode): return f'h{window}_{strength}_{mode}'


def detect(bars, tf_minutes):
    if tf_minutes!=60: return []
    a=common.arrays_from_bars(bars); out=[]
    for w in WINDOWS:
        for e in episodes(a,w):
            for mode,k in confirmations(a,e).items():
                out.append({'signal_index':k, 'family':family(w,e['strength'],mode),
                            'prediction':-e['trend_side'], 'atr':float(a['atr'][k]),
                            'trend_index':e['trend_index']})
    return sorted(out,key=lambda e:(e['signal_index'],e['family']))


def patterns_from_events(events, n):
    catalog={}
    for w in WINDOWS:
        for strength in STRENGTHS:
            for mode in MODES:
                f=family(w,strength,mode)
                label=f"Тренд {w}ч · {'средний' if strength=='medium' else 'сильный'} → {LABELS[mode]}"
                for name,side in (('long',1),('short',-1),('both',0)):
                    catalog[f'{f}_{name}']={'family':f,'side':side,'label':label+' · '+name.upper(),
                        'fixed_relation':'CONTINUATION','trade_direction':name.upper(),
                        'candle_shape':label,'wick_profile':'H1; вход после закрытия; исследование',
                        'mask':np.zeros(n,bool),'event_sign':np.zeros(n,np.int8)}
    for e in events:
        for name in ('long' if e['prediction']>0 else 'short','both'):
            spec=catalog[f"{e['family']}_{name}"]; k=e['signal_index']
            spec['mask'][k]=True; spec['event_sign'][k]=e['prediction']
    return catalog
