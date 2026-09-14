"""Dimensionless development ranking heuristic, not a probability or a test.

Only Train/Validation net returns enter the score. Consecutive block means
penalize clustered outcomes; they do not establish independence of trades.
"""
from __future__ import annotations
import math
import numpy as np

VERSION = "development_v2"
FIELDS = ["score_version", "score_status", "score_validation_lcb_usd",
          "score_stress_ev_usd", "score_trimmed_ev_usd", "score_positive_blocks_pct", "score_edge", "score_conservative_edge"]


def development_score(train_returns, validation_returns, direction, notional, cost):
    empty = dict(score=0.0, score_version=VERSION, score_status="insufficient_data",
                 score_validation_lcb_usd="", score_stress_ev_usd="",
                 score_trimmed_ev_usd="", score_positive_blocks_pct="", score_edge="", score_conservative_edge="")
    sign = 1.0 if direction == "LONG" else -1.0
    train = np.asarray(train_returns, float)*sign*notional-cost
    val = np.asarray(validation_returns, float)*sign*notional-cost
    if min(len(train), len(val)) < 2 or not np.all(np.isfinite(train)) or not np.all(np.isfinite(val)):
        return empty
    scale = max(float(np.sqrt(np.mean(train*train))), float(np.sqrt(np.mean(val*val))), 1e-15)

    def stats(pnl):
        n = len(pnl)
        blocks = np.array([np.mean(b) for b in np.array_split(pnl, min(10, max(2, n//5)))])
        se = max(float(np.std(pnl, ddof=1))/math.sqrt(n),
                 float(np.std(blocks, ddof=1))/math.sqrt(len(blocks)), scale/math.sqrt(n))
        mean = float(np.mean(pnl))
        lower = mean - 1.96*se
        trimmed = float(np.mean(np.sort(pnl)[:max(1, n-math.ceil(.05*n))]))
        equity = np.r_[0., np.cumsum(pnl)]
        dd = float(np.max(np.maximum.accumulate(equity)-equity))
        recovery = max(0., float(np.sum(pnl)))/(max(0., float(np.sum(pnl)))+dd+scale)
        return mean, lower, trimmed, float(np.mean(blocks > 0)), recovery

    t, v = stats(train), stats(val)
    floor = min(t[1], v[1]) / scale
    stress = min(t[0], v[0]) - max(0., cost)  # twice the full modeled cost
    trimmed = min(t[2], v[2])
    stability = min(t[3], v[3])
    sample = math.sqrt(len(train)/(len(train)+60) * len(val)/(len(val)+30))
    retention = min(1., max(0., v[0])/max(t[0], scale*.01))
    # Core requires positive costed EV in both development partitions.
    edge = max(0., min(t[0], v[0]))/scale
    quality = .45*math.tanh(edge*2) + .25*math.tanh(max(0., floor)*2)
    quality += .15*math.tanh(max(0., stress)/scale*2) + .15*math.tanh(max(0., trimmed)/scale*2)
    score = 100*quality*sample*stability*math.sqrt(min(t[4], v[4]))*math.sqrt(retention)
    status = ("insufficient_data" if len(train)<30 or len(val)<10 else
              "negative_development_ev" if min(t[0],v[0])<=0 else
              "fragile" if floor<=0 or stress<=0 or trimmed<=0 else "development_candidate")
    return dict(score=round(min(100., max(0., score)), 4), score_version=VERSION, score_status=status,
                score_edge=round(min(t[0],v[0])/scale, 8), score_conservative_edge=round(floor, 8),
                score_validation_lcb_usd=round(v[1], 6), score_stress_ev_usd=round(stress, 6),
                score_trimmed_ev_usd=round(trimmed, 6), score_positive_blocks_pct=round(stability*100, 2))
