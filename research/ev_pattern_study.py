"""Predeclared EV-first historical research, without win-rate selection."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import ev_patterns as detector, flag_patterns as common, mt5_time_pattern_bridge as bridge
from research import flag_pattern_study as calendar, alternative_pattern_search_v6 as stats
from research import spike_retrace_strategy_test as costs_source

OUT = Path("research/ev_patterns_2026-09-05")
REPORT = Path("reports/ev_patterns_2026-09-05.md")
TFS = ("M15", "M30", "H1", "H4", "D1")
SEED = 26090531
REPS = 4000


def protocol():
    return {"version": detector.VERSION, "spec": detector.SPEC, "catalog": detector.pattern_catalog(),
            "tfs": TFS, "symbols": calendar.SYMBOLS, "horizons": {tf: calendar.horizons(tf) for tf in TFS},
            "cutoff": stats.iso(calendar.CUTOFF), "seed": SEED, "replicates": REPS,
            "hashes": {str(Path(m.__file__).name): hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                       for m in (detector, common, calendar, stats, costs_source)},
            "runner_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cost_sha": hashlib.sha256(Path("research/ic_markets_symbol_costs_2026-08-21.json").read_bytes()).hexdigest(),
            "selection": "270 combinations. No win-rate gate. N>=60/25/25 in Train/Val/Cal. Rank by minimum phase EV at 2x costs, then development EV2, then N. Freeze top one per TF plus top five global before OldTest. Economic gate separately: floor2>0, >=4 pairs positive with N>=10, leave-one-pair-out EV2>0. Never replace after OldTest.",
            "splits": "Same pre-existing common calendar 50/20/15/15 boundaries per TF as flags. USDCAD excluded only from determining boundaries. No outcome crossing a boundary. All historical data previously explored, not independent holdout.",
            "execution": "Read cache only, exclude bars >=2026-08-27 before detection. Next open after signal, exit close after 1/3/6 (D1 1/2/3) bars, no stops/targets. One nonoverlapping observation per pair/rule/horizon. App 23-02 UTC gate, intraday gaps rejected, D1 gaps <=4 days. Snapshot spread/slippage/commission; no swap or historical bid/ask. ATR20 before signal used as movement scale, not stop loss or account return.",
            "inference": "Shared calendar-month bootstrap EV2 CI, monthly sign flips maxT across all 270 development EV2 tests. Symmetric monthly sums assumed, no correction for earlier searches. Matched paired control by same pair/phase/month/hour/side/horizon and ATR ratio .8..1.25, closest time without outcome matching; control is disjoint from ALL signal windows for this horizon, no reused/overlapping control windows within rule. Diagnostic only, not additional selection."}


def describe(events):
    result = stats.describe(events)
    net = np.asarray([e["net_atr"] for e in events])
    result.update(avg_win_atr=float(net[net>0].mean()) if np.any(net>0) else math.nan,
                  avg_loss_atr=float(-net[net<0].mean()) if np.any(net<0) else math.nan)
    return result


def observations_for(bars, events, tf, symbol, boundaries, cost_bps):
    a = common.arrays_from_bars(bars)
    n, duration = len(bars), bridge.TF_MINUTES[tf]*60_000
    bad = np.r_[0, np.cumsum(~common.valid_steps(a["time"], bridge.TF_MINUTES[tf]))]
    observations = {}
    for horizon in calendar.horizons(tf):
        valid, pools = {}, {}
        blocked = np.zeros(n, bool)
        for e in events:
            blocked[e["signal_index"]:min(n, e["signal_index"]+horizon+1)] = True
        occupied = np.r_[0, np.cumsum(blocked)]
        for i in range(55, n-horizon):
            entry, end = int(a["time"][i+1]), int(a["time"][i+horizon])+duration
            split = calendar.interval_split(entry, end, boundaries)
            if split is None or bad[i+horizon] != bad[i] or not bridge.local_trade_time_allowed(bars[i+1], bridge.TF_MINUTES[tf], horizon):
                continue
            if not np.isfinite(a["atr"][i]) or a["atr"][i] <= 0:
                continue
            group = (split, stats.iso(entry)[:7], entry//3_600_000%24)
            valid[i] = (entry, end, split, group)
            if occupied[i+horizon+1] == occupied[i]:
                pools.setdefault(group, []).append(i)
        for pattern, spec in detector.pattern_catalog().items():
            key = f"{tf}:{pattern}:h{horizon}"
            values, last_exit, used = [], -1, np.zeros(n, bool)
            for event in events:
                i, side = event["signal_index"], event["prediction"]
                if event["family"] != spec["family"] or spec["side"] not in (0, side) or i not in valid or i+1 <= last_exit:
                    continue
                last_exit = i+horizon
                entry, end, split, group = valid[i]
                price, close, atr = float(a["open"][i+1]), float(a["close"][i+horizon]), event["atr"]
                gross, cost = stats.signed_return(side, price, close, atr, cost_bps)
                value = {"variant": key, "symbol": symbol, "tf": tf, "family": spec["family"], "horizon": horizon,
                         "prediction": side, "split": split, "signal_ms": int(a["time"][i]), "entry_ms": entry,
                         "exit_ms": end, "month": group[1], "year": group[1][:4], "entry_price": price,
                         "exit_price": close, "atr": atr, "gross_atr": gross, "cost_atr": cost,
                         "net_atr": gross-cost, "net2_atr": gross-2*cost,
                         "net_bps": side*(close-price)/price*10000-cost_bps,
                         "control_net2": None, "delta_net2": None}
                candidates = pools.get(group, [])
                # All matching criteria use timestamps/known volatility only.
                for j in sorted(candidates, key=lambda j: (abs(j-i), j)):
                    if np.any(used[j:j+horizon+1]) or not .8*atr <= a["atr"][j] <= 1.25*atr:
                        continue
                    used[j:j+horizon+1] = True
                    cg, cc = stats.signed_return(side, float(a["open"][j+1]), float(a["close"][j+horizon]), float(a["atr"][j]), cost_bps)
                    value.update(control_net2=cg-2*cc, delta_net2=gross-2*cost-(cg-2*cc),
                                 control_signal_ms=int(a["time"][j]))
                    break
                values.append(value)
            observations[key] = values
    return observations


def rank_development(observations):
    rows = []
    for key, events in observations.items():
        dev = [e for e in events if e["split"] < 3]
        parts = [describe([e for e in dev if e["split"] == s]) for s in range(3)]
        row = {"variant": key, "tf": key.split(":")[0], **describe(dev)}
        for name, part in zip(stats.SPLIT_NAMES, parts):
            row.update({f"{name}_{k}": v for k, v in part.items()})
        row["sample_gate"] = all(p["n"] >= n for p, n in zip(parts, (60,25,25)))
        row["floor2"] = min(p["net2_atr"] for p in parts) if all(p["n"] for p in parts) else -math.inf
        row["positive_pairs"] = sum(len(p:=[e for e in dev if e["symbol"] == s]) >= 10 and describe(p)["net2_atr"] > 0 for s in calendar.SYMBOLS)
        row["lopo_floor2"] = min((describe([e for e in dev if e["symbol"] != s])["net2_atr"] for s in calendar.SYMBOLS), default=math.nan)
        row["economic_gate"] = bool(row["sample_gate"] and row["floor2"] > 0 and row["positive_pairs"] >= 4 and row["lopo_floor2"] > 0)
        rows.append(row)
    rows.sort(key=lambda r: (r["sample_gate"], r["floor2"], r["net2_atr"] if r["n"] else -math.inf, r["n"], r["variant"]), reverse=True)
    return rows


def ci(events, endpoint="net2_atr"):
    if not events:
        return (math.nan, math.nan)
    start, end = min(e["month"] for e in events), max(e["month"] for e in events)
    months = [str(m) for m in np.arange(np.datetime64(start,"M"), np.datetime64(end,"M")+1)]
    sums, counts = stats.month_sums(events, months, endpoint)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(months), np.full(len(months),1/len(months)), size=REPS)
    count = weights @ counts
    means = np.divide(weights@sums, count, out=np.full(REPS,np.nan), where=count>0)
    return tuple(map(float, np.nanquantile(means,[.025,.975])))


def multiplicity(observations):
    months = stats.month_axis("2010-01", "2026-09")
    cols = []
    for events in observations.values():
        sums, _ = stats.month_sums([e for e in events if e["split"]<3], months, "net2_atr")
        norm = np.linalg.norm(sums)
        cols.append(sums/norm if norm else sums)
    matrix = np.column_stack(cols)
    simulated = np.random.default_rng(SEED).choice([-1.,1.],(REPS,len(months)))@matrix
    maxima = simulated.max(axis=1)
    return {key: float((1+np.sum(maxima>=matrix[:,i].sum()))/(REPS+1)) for i,key in enumerate(observations)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--declare", action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    expected=stats.clean_json(protocol())
    if args.declare:
        if (OUT/"protocol.json").exists():
            raise RuntimeError("Protocol exists; do not overwrite")
        stats.write_json(OUT/"protocol.json", expected)
        print("Protocol frozen: 270 combinations, EV-first, no win-rate gate",flush=True)
        return
    if json.loads((OUT/"protocol.json").read_text(encoding="utf-8")) != expected:
        raise RuntimeError("Protocol mismatch")
    costs=costs_source.load_costs(Path("research/ic_markets_symbol_costs_2026-08-21.json"))
    observations, coverage = {}, []
    for tf in TFS:
        series={s:[b for b in bridge.read_mt5_cache(Path("x64/Release/data/mt5_cache"),s,tf)
                   if calendar.EARLIEST-200*stats.DAY <= int(b["time"]) < calendar.CUTOFF] for s in calendar.SYMBOLS}
        boundaries=calendar.common_boundaries(series)
        for symbol,bars in series.items():
            if not bars or not math.isfinite(costs[symbol]) or costs[symbol]<=0:
                raise ValueError(f"Invalid input: {symbol} {tf}")
            events=detector.detect(bars,bridge.TF_MINUTES[tf])
            coverage.append({"tf":tf,"symbol":symbol,"bars":len(bars),"signals":len(events),"cost_bps":costs[symbol],
                             "first":stats.iso(bars[0]["time"]),"last":stats.iso(bars[-1]["time"]),
                             "boundaries":"/".join(map(stats.iso,boundaries)),
                             "bars_sha":hashlib.sha256(json.dumps(bars,sort_keys=True).encode()).hexdigest()})
            for key,part in observations_for(bars,events,tf,symbol,boundaries,costs[symbol]).items():
                observations.setdefault(key,[]).extend(part)
            print(f"{tf} {symbol}: {len(bars):,} bars, {len(events):,} signals",flush=True)
    rows=rank_development(observations)
    eligible=[r for r in rows if r["sample_gate"]]
    selected={"top5":[r["variant"] for r in eligible[:5]],
              "per_tf":{tf:next((r["variant"] for r in eligible if r["tf"]==tf),None) for tf in TFS},
              "economic_pass":[r["variant"] for r in rows if r["economic_gate"]],
              "status":"research_only", "note":"Rank frozen using Train/Validation/Calibration only; no OldTest selection."}
    # This write precedes any OldTest summary, inference or diagnostics.
    stats.write_json(OUT/"selection.json",selected)
    stats.write_csv(OUT/"development.csv",rows)
    stats.write_csv(OUT/"coverage.csv",coverage)
    keys=list(dict.fromkeys(selected["top5"]+[k for k in selected["per_tf"].values() if k]))
    pvals=multiplicity(observations)
    stats.write_csv(OUT/"multiple_testing.csv",[{"variant":k,"p_maxT":v} for k,v in pvals.items()])
    metrics,diagnostics=[],[]
    for key in keys:
        for period in (*stats.SPLIT_NAMES,"Development"):
            events=[e for e in observations[key] if e["split"]<3] if period=="Development" else [e for e in observations[key] if e["split"]==stats.SPLIT_NAMES.index(period)]
            low,high=ci(events)
            matched=[e for e in events if e["delta_net2"] is not None]
            dlo,dhi=ci(matched,"delta_net2")
            metrics.append({"variant":key,"period":period,**describe(events),"ci2_low":low,"ci2_high":high,
                            "matched_n":len(matched),"matched_delta2":float(np.mean([e["delta_net2"] for e in matched])) if matched else math.nan,
                            "delta_ci_low":dlo,"delta_ci_high":dhi,"p_maxT_development":pvals[key]})
            if period not in ("Development","OldTest"):
                continue
            for symbol in calendar.SYMBOLS:
                diagnostics.append({"variant":key,"period":period,"check":"pair:"+symbol,**describe([e for e in events if e["symbol"]==symbol])})
            for year in sorted({e["year"] for e in events}):
                diagnostics.append({"variant":key,"period":period,"check":"year:"+year,**describe([e for e in events if e["year"]==year])})
            ranked=sorted(events,key=lambda e:e["net_atr"],reverse=True)
            count=max(1,math.ceil(.05*len(events)))
            diagnostics.append({"variant":key,"period":period,"check":"remove_best_5pct",**describe(ranked[count:])})
        print("Diagnostics: "+key,flush=True)
    stats.write_csv(OUT/"selected_metrics.csv",metrics)
    stats.write_csv(OUT/"diagnostics.csv",diagnostics)
    stats.write_csv(OUT/"selected_trades.csv",[e for key in keys for e in observations[key]])
    stats.write_csv(OUT/"all_periods.csv",[{"variant":k,"period":name,**describe([e for e in events if e["split"]==s])} for k,events in observations.items() for s,name in enumerate(stats.SPLIT_NAMES)])
    lines=["# Поиск по EV: шесть новых семейств", "", "5 сентября 2026 · Time Pattern Lab", "",
           f"Проверено **{len(rows)} комбинаций**, {len(coverage)} наборов, {sum(c['bars'] for c in coverage):,} баров. Достаточная выборка разработки: **{len(eligible)}**. Экономические требования разработки прошли **{len(selected['economic_pass'])}**.","",
           "EV = доля прибыльных × средний выигрыш − доля убыточных × средний убыток. Здесь выигрыш/убыток уже после затрат; нулевые сделки входят в общее N. Порог винрейта отсутствует. EV в ATR20 — движение цены, нормированное на волатильность до сигнала; это не доходность счёта и не R фиксированного стопа. Дополнительно сохранён EV в базисных пунктах.","",
           "## Отбор", "", "Train/Validation/Calibration: N≥60/25/25. Рейтинг — максимум худшего EV после двойных затрат по этим трём периодам. Отдельный экономический допуск: худший EV2>0, минимум четыре положительные пары с N≥10 и положительный EV2 при удалении любой одной пары. Лучшие пять и лучший по TF заморожены до подсчёта позднего периода. Непрошедшие кандидаты показаны честно, пороги не ослаблялись.","",
           "| Ранг разработки | Правило | Худший EV2 разработки, ATR | N позднего | Net win % | EV, ATR | EV2, ATR | 95% CI EV2 | PF |", "|---:|---|---:|---:|---:|---:|---:|---|---:|"]
    for key in keys:
        row=next(r for r in rows if r["variant"]==key)
        old=next(m for m in metrics if m["variant"]==key and m["period"]=="OldTest")
        lines.append(f"| {rows.index(row)+1} | {key} | {row['floor2']:+.4f} | {old['n']} | {old['net_hit_pct']:.2f} | {old['net_atr']:+.4f} | {old['net2_atr']:+.4f} | {old['ci2_low']:+.4f}…{old['ci2_high']:+.4f} | {old['pf']:.2f} |")
    lines += ["", "Лучший по TF может иметь отрицательный EV; это лучший из проверенных, а не автоматически прибыльный. BOTH объединяет заранее заданные зеркальные направления с единым неперекрывающимся исполнением. Строки LONG/SHORT/BOTH и соседние горизонты зависимы; складывать их сделки нельзя.", "", "## Устойчивость и контроль", "", "| Правило | maxT p разработки EV2 | Поздний EV2 без лучших 5% | Сопоставлено | Добавка EV2 к контролю | 95% CI добавки |", "|---|---:|---:|---:|---:|---|"]
    for key in keys:
        old=next(m for m in metrics if m["variant"]==key and m["period"]=="OldTest")
        stress=next(m for m in diagnostics if m["variant"]==key and m["period"]=="OldTest" and m["check"]=="remove_best_5pct")
        lines.append(f"| {key} | {pvals[key]:.4f} | {stress['net2_atr']:+.4f} | {old['matched_n']}/{old['n']} | {old['matched_delta2']:+.4f} | {old['delta_ci_low']:+.4f}…{old['delta_ci_high']:+.4f} |")
    lines += ["", "Контроль — ближайшее обычное окно той же пары/фазы/месяца/UTC-часа, направления и горизонта, ATR в пределах 0,8–1,25. Все окна сигналов исключены. Контроли не пересекаются и не повторяются внутри варианта; высокая плотность событий сокращает сопоставление. Добавка рассчитана только на сопоставленных событиях и не использовалась для отбора.","",
              "Интервалы: 4000 общих месячных bootstrap-перевыборок всех пар. maxT: 4000 общих месячных смен знака по 270 EV2-проверкам разработки, при предположении симметрии месячных сумм. Поправка не покрывает предыдущие волны поиска; индивидуальные CI не являются одновременными после выбора. Риск выбора удачного бэктеста при большом числе проб описан в [Bailey et al., The Probability of Backtest Overfitting](https://scholarworks.wmich.edu/math_pubs/42/).", "",
              "## Правила и исполнение", ""]
    lines += [f"- **{label}** (`{key}`)." for key,label in detector.FAMILIES.items()]
    lines += ["", "Точные пороги и направления: bridge/ev_patterns.py и protocol.json. Вход только на следующем open, выход на close через 1/3/6 баров (D1: 1/2/3), без оптимизации SL/TP. Неперекрывающиеся окна внутри пары/правила; пересечения границ фаз и внутридневные разрывы исключены. Фильтр удержания 23–02 UTC делает H4 +6 недоступным. D1 допускает разрыв до четырёх календарных дней.", "",
              "Семь FX-мажоров; M15/M30/H1/H4/D1. Кэш читался без обновления, все бары с 27.08.2026 исключены до расчёта. Поздняя история уже использовалась в других исследованиях и НЕ является новым независимым holdout. Издержки — фиксированный снимок 21.08.2026: комиссия, спред, проскальзывание. Нет исторических bid/ask и swap; многодневные D1 результаты особенно чувствительны к этим ограничениям. Нет заявлений о доказанной будущей прибыли или допуска к автоторговле.", "",
              "## Файлы", "", "research/ev_patterns_2026-09-05/: protocol.json, selection.json, development.csv, all_periods.csv, selected_metrics.csv, selected_trades.csv, diagnostics.csv, multiple_testing.csv, coverage.csv. Все просмотренные комбинации сохранены. Повтор: `py research/ev_pattern_study.py` (замороженный протокол не перезаписывать)."]
    REPORT.write_text("\n".join(lines)+"\n",encoding="utf-8")
    stats.write_json(OUT/"completion.json",{"status":"complete","variants":len(rows),"sets":len(coverage),"bars":sum(c["bars"] for c in coverage),"economic_pass":len(selected["economic_pass"]),"selection":selected})
    print(f"DONE {REPORT}",flush=True)


if __name__=="__main__":
    main()
