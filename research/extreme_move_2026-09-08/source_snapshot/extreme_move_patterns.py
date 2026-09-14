"""Causal extreme-move episodes and entry state machines, research-only.

The shock's volatility scale and percentile reference exclude the shock itself.
Every entry follows a completed confirmation bar. No trading API calls.
"""
from __future__ import annotations
from bisect import bisect_left, insort
from collections import deque
import math
import numpy as np

HOUR=3_600_000
HORIZONS=(1,4,12)
MODES=('continue_now','fade_now','fade_reclaim','fade_failed_retest','continue_acceptance','continue_pullback')
SPEC={'lookback_valid_windows':2520,'percentile':.99,'min_atr_move':{1:2.,4:3.,12:4.},
      'decluster_hours':12,'confirmation_hours':6,'reclaim_fraction':.5,'pullback_min':.25,'pullback_max':.5,
      'invalid_pullback':.75,'retest_buffer_atr':.25,'acceptance_buffer_atr':.05}


def prior_quantile(values,window=2520,q=.99):
    """Exactly previous `window` finite observations. Current value enters AFTER query."""
    result=np.full(len(values),np.nan);ordered=[];fifo=deque()
    for i,v in enumerate(values):
        if len(ordered)==window:
            pos=(window-1)*q;lo=int(pos);hi=min(lo+1,window-1)
            result[i]=ordered[lo]+(pos-lo)*(ordered[hi]-ordered[lo])
        if not np.isfinite(v):continue
        insort(ordered,float(v));fifo.append(float(v))
        if len(fifo)>window:
            removed=fifo.popleft();ordered.pop(bisect_left(ordered,removed))
    return result


def shocks(a,horizon):
    n=len(a['time']);scores=np.full(n,np.nan);vol=np.full(n,np.nan)
    gaps=np.r_[0,np.cumsum(np.diff(a['time'])!=HOUR)]
    for i in range(horizon+20,n):
        first=i-horizon+1
        if gaps[i]!=gaps[first]:continue
        atr=a['atr'][first]
        if not np.isfinite(atr) or atr<=0:continue
        vol[i]=atr;scores[i]=abs(a['close'][i]-a['open'][first])/atr
    cut=prior_quantile(scores,SPEC['lookback_valid_windows'],SPEC['percentile'])
    result=[];blocked_until=-1
    for i in np.flatnonzero(np.isfinite(cut)&(scores>=cut)&(scores>=SPEC['min_atr_move'][horizon])):
        if a['time'][i]<blocked_until:continue
        first=i-horizon+1;move=a['close'][i]-a['open'][first]
        # Reject mislabeled daily history and sparse context using ONLY past bars.
        left=np.searchsorted(a['time'],a['time'][i]-14*24*HOUR)
        if i-left<175:continue
        side=1 if move>0 else -1
        result.append({'shock_index':int(i),'shock_raw':int(a['time'][i]),'shock_side':side,'horizon':horizon,
                       'atr_before_shock':float(vol[i]),'amplitude':abs(float(move)),'score':float(scores[i]),
                       'threshold':float(cut[i]),'extreme':float(max(a['high'][first:i+1]) if side>0 else min(a['low'][first:i+1]))})
        blocked_until=a['time'][i]+SPEC['decluster_hours']*HOUR
    return result


def entry(a,event,mode):
    """Return first confirmation and next-bar entry; never re-label a failed episode."""
    i=event['shock_index'];s=event['shock_side'];n=len(a['time'])
    if mode in ('continue_now','fade_now'):
        j=i+1
        return (j,s if mode=='continue_now' else -s,i) if j<n and a['time'][j]==a['time'][i]+HOUR else None
    if mode not in MODES:raise ValueError(mode)
    c=s*a['close'];o=s*a['open'];upper=a['high'] if s>0 else -a['low'];lower=a['low'] if s>0 else -a['high']
    origin=c[i];amp=event['amplitude'];atr=event['atr_before_shock'];ext=s*event['extreme']
    retraced=None
    for k in range(i+1,min(n-1,i+SPEC['confirmation_hours']+1)):
        if a['time'][k+1]!=a['time'][i]+(k+1-i)*HOUR:return None
        confirm=False
        if mode=='fade_reclaim':
            confirm=c[k]<=origin-.5*amp and c[k]<c[k-1]
        elif mode=='fade_failed_retest':
            if c[k]>ext+.5*atr:return None
            if retraced is not None and k>retraced:
                confirm=ext-.25*atr<=upper[k]<=ext+.25*atr and c[k]<o[k] and c[k]<c[k-1]
            if retraced is None and c[k]<=origin-.25*amp:retraced=k
        elif mode=='continue_acceptance':
            confirm=k>=i+2 and min(c[k-1:k+1])>=origin-.25*amp and min(lower[k-1:k+1])>=origin-.5*amp and c[k]>upper[k-1]+.05*atr
        elif mode=='continue_pullback':
            if lower[k]<origin-.75*amp:return None
            if retraced is not None and k>retraced:confirm=c[k]>upper[k-1]+.05*atr
            if retraced is None and origin-.5*amp<=c[k]<=origin-.25*amp:retraced=k
        if confirm:return k+1,-s if mode.startswith('fade') else s,k
    return None
