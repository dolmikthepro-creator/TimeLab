"""Targeted second-pass search around confirmed false breakouts.

Rules are declarative and frozen before outcomes are read. This does not alter
the application detector or claim an independent holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import flag_patterns as common
from bridge import mt5_time_pattern_bridge as bridge
from research import alternative_pattern_search_v6 as stats
from research import flag_pattern_study as calendar
from research import spike_retrace_strategy_test as costs_source

OUT = Path("research/sharp_sweeps_v2_2026-09-04")
REPORT = Path("reports/sharp_sweeps_v2_2026-09-04.md")
LOOKBACKS = (5, 10, 20, 50)
SIDES = ("both", "upper", "lower")
FILTERS = {
    "base": {},
    "volume_v1": {"volume_prev_min": 2., "volume_mean_min": 1.5},
    "volume_mean125": {"volume_mean_min": 1.25},
    "overshoot25": {"overshoot_min": .25},
    "return25": {"return_depth_min": .25},
    "fast": {"delay_max": 1},
    "pretrend": {"pretrend_min": .5, "pretrend_max": 2.},
    "calm": {"atr_ratio_max": 1.},
    "new_york": {"hour_min": 12, "hour_max": 20},
    "volume_return25": {"volume_mean_min": 1.25, "return_depth_min": .25},
}
MIN_COUNTS = {tf: ((60, 25, 20) if tf not in ("H4", "D1") else (30, 10, 10)) for tf in calendar.TIMEFRAMES}
SEED = 26090492


def rules():
    return [{"key": f"l{lookback}_{side}_{name}", "lookback": lookback, "side": side,
             "filter": name, "conditions": conditions}
            for lookback in LOOKBACKS for side in SIDES for name, conditions in FILTERS.items()]


def protocol():
    paths = [__file__, common.__file__, bridge.__file__, "research/ic_markets_symbol_costs_2026-08-21.json"]
    return {"version": "sharp_sweeps_v2", "rules": rules(), "symbols": calendar.SYMBOLS,
            "timeframes": calendar.TIMEFRAMES, "horizons": {tf: calendar.horizons(tf) for tf in calendar.TIMEFRAMES},
            "source_hashes": {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
            "cutoff_exclusive": stats.iso(calendar.CUTOFF), "minimum_counts": MIN_COUNTS,
            "selection": "Per TF, Train/Validation/Calibration each need count gate, hit>52%, net at 2x costs>0. Rank minimum hit, minimum net2, total count. OldTest is evaluated only after selection.",
            "limitations": "Targeted follow-up after v1 M30 finding; all history has been examined in earlier waves. No independent holdout, multiplicity correction, SL/TP, portfolio, live orders or broker refresh.",
            "seed": SEED}


def detect(bars, tf_minutes, lookback):
    """V1 confirmed-failed-breakout geometry with a variable prior range."""
    a = common.arrays_from_bars(bars)
    n = len(bars)
    atr20 = common.previous_mean(a["tr"], 20)
    atr100 = common.previous_mean(a["tr"], 100)
    vol20 = common.previous_mean(np.maximum(a["volume"], 0), 20)
    upper, lower = np.full(n, np.nan), np.full(n, np.nan)
    if n > lookback:
        windows_h = np.lib.stride_tricks.sliding_window_view(a["high"], lookback)
        windows_l = np.lib.stride_tricks.sliding_window_view(a["low"], lookback)
        upper[lookback:] = np.max(windows_h[:-1], axis=1)
        lower[lookback:] = np.min(windows_l[:-1], axis=1)
    steps = common.valid_steps(a["time"], tf_minutes)
    events, pending = [], None
    for i in range(max(20, lookback), n):
        occupied = pending is not None
        if pending is not None:
            side = pending["sweep_side"]
            if not steps[i - 1]:
                pending = None
            elif (side * (a["close"][i] - a["open"][i]) < 0
                  and side * (a["close"][i] - pending["level"]) <= -.05 * pending["atr"]):
                depth = -side * (float(a["close"][i]) - pending["level"]) / pending["atr"]
                events.append({**pending, "signal_index": i, "prediction": -side, "delay": i - pending["origin_index"],
                               "return_depth": depth, "hour": int((int(a["time"][i]) // 3_600_000) % 24)})
                pending = None
            elif i - pending["origin_index"] >= 3:
                pending = None
        atr = float(atr20[i])
        if occupied or not np.isfinite(atr) or atr <= 0 or not steps[i - 1]:
            continue
        o, h, l, c = map(float, (a["open"][i], a["high"][i], a["low"][i], a["close"][i]))
        width, body = h - l, abs(c - o)
        if width <= 0 or abs(o - a["close"][i - 1]) > .5 * atr or not lower[i] <= o <= upper[i]:
            continue
        for side, level in ((1, float(upper[i])), (-1, float(lower[i]))):
            if side * (c - o) <= 0 or body < 1.5 * atr:
                continue
            quality = (c - l if side > 0 else h - c) / width
            if quality < .8 or side * (c - level) < .1 * atr:
                continue
            other_broken = l <= lower[i] - .1 * atr if side > 0 else h >= upper[i] + .1 * atr
            if other_broken:
                continue
            previous_volume = float(a["volume"][i - 1])
            mean_volume = float(vol20[i])
            pending = {"origin_index": i, "sweep_side": side, "level": level, "atr": atr,
                       "overshoot": (h - level if side > 0 else level - l) / atr,
                       "volume_prev": float(a["volume"][i]) / previous_volume if previous_volume > 0 else math.nan,
                       "volume_mean": float(a["volume"][i]) / mean_volume if mean_volume > 0 else math.nan,
                       "pretrend": side * (o - float(a["close"][max(0, i - 5)])) / atr,
                       "atr_ratio": atr / float(atr100[i]) if np.isfinite(atr100[i]) and atr100[i] > 0 else math.nan}
            break
    return events


def accepts(event, rule):
    if rule["side"] == "upper" and event["sweep_side"] != 1 or rule["side"] == "lower" and event["sweep_side"] != -1:
        return False
    c = rule["conditions"]
    checks = (("volume_prev_min", event["volume_prev"], lambda x, y: x >= y),
              ("volume_mean_min", event["volume_mean"], lambda x, y: x >= y),
              ("overshoot_min", event["overshoot"], lambda x, y: x >= y),
              ("return_depth_min", event["return_depth"], lambda x, y: x >= y),
              ("delay_max", event["delay"], lambda x, y: x <= y),
              ("pretrend_min", event["pretrend"], lambda x, y: x >= y),
              ("pretrend_max", event["pretrend"], lambda x, y: x <= y),
              ("atr_ratio_max", event["atr_ratio"], lambda x, y: x <= y),
              ("hour_min", event["hour"], lambda x, y: x >= y),
              ("hour_max", event["hour"], lambda x, y: x < y))
    return all(key not in c or (np.isfinite(value) and test(value, c[key])) for key, value, test in checks)


def outcomes(bars, events, tf, symbol, boundaries, cost_bps):
    times = np.asarray([b["time"] for b in bars], dtype=np.int64)
    result = []
    for horizon in calendar.horizons(tf):
        for event in events:
            signal, entry = event["signal_index"], event["signal_index"] + 1
            final = signal + horizon
            if final >= len(bars) or not common.valid_span(times, signal, final, bridge.TF_MINUTES[tf]):
                continue
            if not bridge.local_trade_time_allowed(bars[entry], bridge.TF_MINUTES[tf], horizon):
                continue
            entry_ms, exit_ms = int(times[entry]), int(times[final]) + bridge.TF_MINUTES[tf] * 60_000
            split = calendar.interval_split(entry_ms, exit_ms, boundaries)
            if split is None:
                continue
            price, close = float(bars[entry]["open"]), float(bars[final]["close"])
            gross, cost = stats.signed_return(event["prediction"], price, close, event["atr"], cost_bps)
            result.append({**event, "symbol": symbol, "tf": tf, "horizon": horizon, "split": split,
                           "entry_ms": entry_ms, "exit_ms": exit_ms, "month": stats.iso(entry_ms)[:7],
                           "gross_atr": gross, "net_atr": gross - cost, "net2_atr": gross - 2 * cost,
                           "net_bps": event["prediction"] * (close - price) / price * 10000 - cost_bps})
    return result


def summarize(observations):
    development, selection = [], {}
    for tf in calendar.TIMEFRAMES:
        candidates = []
        for rule in rules():
            for horizon in calendar.horizons(tf):
                key = f"{tf}:{rule['key']}:h{horizon}"
                parts = [stats.describe([e for e in observations[key] if e["split"] == s]) for s in range(3)]
                row = {"variant": key, "tf": tf, "lookback": rule["lookback"], "side": rule["side"],
                       "filter": rule["filter"], "horizon": horizon}
                for name, values in zip(stats.SPLIT_NAMES[:3], parts):
                    row.update({f"{name}_{k}": v for k, v in values.items()})
                row["sample_gate"] = int(all(m["n"] >= n for m, n in zip(parts, MIN_COUNTS[tf])))
                row["hit_floor"] = min((m["hit_pct"] for m in parts), default=math.nan)
                row["net2_floor"] = min((m["net2_atr"] for m in parts), default=math.nan)
                row["gate"] = int(row["sample_gate"] and row["hit_floor"] > 52 and row["net2_floor"] > 0)
                development.append(row)
                if row["gate"]:
                    candidates.append(row)
        selection[tf] = max(candidates, key=lambda r: (r["hit_floor"], r["net2_floor"], sum(r[f"{s}_n"] for s in stats.SPLIT_NAMES[:3])))["variant"] if candidates else None
    return development, selection


def report_text(development, selection, diagnostics, coverage):
    lines = ["# Резкие выносы v2 — повторный целевой поиск", "", "4 сентября 2026", "",
             "## Что изменено", "", "После результата v1 целевой объект — только подтверждённый ложный пробой: сильная свеча закрывается за старым экстремумом, затем в пределах 1–3 баров противоположная свеча закрывается обратно. Проверены уровни предыдущих 5/10/20/50 баров; обе стороны вместе и отдельно; базовый вариант и девять причинно доступных фильтров: объём, глубина прокола, глубина/скорость возврата, предшествующее движение, спокойная волатильность, американская сессия и комбинация объёма с глубоким возвратом.", "",
             "Всего 120 правил × 8 TF × 3 горизонта = 2880 вариантов. Условный вход — следующий open после подтверждения; подтверждающий откат не включён в прибыль. SL/TP нет.", "",
             "## Защита от подгонки", "", "Для допуска в каждом из Train/Validation/Calibration одновременно требовались достаточная выборка, точность >52% и положительное среднее при двойных модельных затратах. Ранжирование — худшая точность, затем худший net2. OldTest рассчитывался только после сохранения выбора. Но это всё равно целевой повторный поиск после подсказки v1 на уже неоднократно просмотренной истории; OldTest не является новым независимым будущим периодом, а поправки на 2880 вариантов нет.", "",
             "## Итог выбора", "", "| TF | Кандидат, прошедший все три периода | OldTest N | Точность | net ATR | net ATR при 2× затратах |", "|---|---|---:|---:|---:|---:|"]
    for tf in calendar.TIMEFRAMES:
        key = selection[tf]
        if key is None:
            lines.append(f"| {tf} | Нет | — | — | — | — |")
        else:
            d = diagnostics[key]
            lines.append(f"| {tf} | `{key}` | {d['n']} | {stats.f(d['hit_pct'])}% | {stats.f(d['net_atr'],4)} | {stats.f(d['net2_atr'],4)} |")
    gates = [r for r in development if r["gate"]]
    lines += ["", f"Строгий допуск прошли **{len(gates)} из {len(development)}** вариантов. " + ("Поэтому новый торговый кандидат не объявлен." if not gates else "Каждый прошедший кандидат всё ещё требует независимого forward-периода."), "",
              "## Что делать с результатом", "", "Если допуска нет, не стоит добавлять ещё условия задним числом. Режим v1 в программе остаётся сканером: он показывает все наблюдения и отрицательные результаты. Следующий корректный шаг — накопить новые сигналы после фиксированной даты либо получить данные bid/ask/order flow. Если кандидат есть, его параметры нельзя менять до такого forward-теста.", "",
              f"Объём данных: {sum(c['bars'] for c in coverage):,} свечей, {len(coverage)} наборов. Только кэш до 27.08.2026; подключения к MT5 и ордеров не было. Затраты — прежний фиксированный снимок, без исторического spread/swap.", "",
              "Исследования реального order flow показывают, что stop-loss могут усиливать движение после пробоя, тогда как уровни поддержки/сопротивления не гарантируют возврат — см. [Federal Reserve Bank of New York](https://www.newyorkfed.org/research/staff_reports/sr125.html) и отдельную работу о [валютных каскадах stop-loss](https://www.newyorkfed.org/research/staff_reports/sr150.html). Поэтому программа проверяет исход, а не называет каждый прокол манипуляцией.", "",
              "Файлы: `research/sharp_sweeps_v2_2026-09-04/{protocol,selection}.json`, `development.csv`, `diagnostics.csv`, `coverage.csv`. Повтор: `py -X utf8 research/sharp_sweep_search_v2.py`; объявление перезаписывать нельзя.", ""]
    return "\n".join(lines)


def run(declare=False):
    OUT.mkdir(parents=True, exist_ok=True)
    declaration = OUT / "protocol.json"
    current = json.loads(json.dumps(protocol()))
    if declare:
        if declaration.exists():
            raise FileExistsError("Do not overwrite protocol")
        stats.write_json(declaration, {"declared_utc": datetime.now(timezone.utc).isoformat(), "protocol": current})
        print("Declared 2880 variants; no outcomes read")
        return
    if json.loads(declaration.read_text(encoding="utf-8"))["protocol"] != current:
        raise ValueError("Protocol/source changed")
    costs = costs_source.load_costs(Path("research/ic_markets_symbol_costs_2026-08-21.json"))
    observations, coverage, boundaries = {}, [], {}
    all_rules = rules()
    for tf in calendar.TIMEFRAMES:
        series = {symbol: [b for b in bridge.read_mt5_cache(Path("x64/Release/data/mt5_cache"), symbol, tf)
                           if calendar.EARLIEST - 100 * stats.DAY <= b["time"] < calendar.CUTOFF] for symbol in calendar.SYMBOLS}
        boundaries[tf] = calendar.common_boundaries(series)
        for symbol, bars in series.items():
            by_lookback = {lookback: detect(bars, bridge.TF_MINUTES[tf], lookback) for lookback in LOOKBACKS}
            outcome_sets = {lookback: outcomes(bars, events, tf, symbol, boundaries[tf], costs[symbol]) for lookback, events in by_lookback.items()}
            coverage.append({"tf": tf, "symbol": symbol, "bars": len(bars), **{f"events_l{k}": len(v) for k, v in by_lookback.items()}})
            for rule in all_rules:
                accepted = [e for e in outcome_sets[rule["lookback"]] if accepts(e, rule)]
                for horizon in calendar.horizons(tf):
                    key = f"{tf}:{rule['key']}:h{horizon}"
                    observations.setdefault(key, []).extend(e for e in accepted if e["horizon"] == horizon)
            print(f"{tf} {symbol}: " + ", ".join(f"L{k}={len(v)}" for k, v in by_lookback.items()), flush=True)
    observations = {key: stats.purge(events) for key, events in observations.items()}
    development, selection = summarize(observations)
    stats.write_json(OUT / "selection.json", {"saved_utc": datetime.now(timezone.utc).isoformat(), "selected": selection, "uses_oldtest": False})
    diagnostics = {key: stats.describe([e for e in observations[key] if e["split"] == 3]) for key in selection.values() if key}
    stats.write_csv(OUT / "development.csv", development)
    stats.write_csv(OUT / "diagnostics.csv", [{"variant": key, **value} for key, value in diagnostics.items()])
    stats.write_csv(OUT / "coverage.csv", coverage)
    REPORT.write_text(report_text(development, selection, diagnostics, coverage), encoding="utf-8")
    print(f"Selection: {selection}; report: {REPORT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--declare", action="store_true")
    run(parser.parse_args().declare)
