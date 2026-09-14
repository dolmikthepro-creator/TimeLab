"""Frozen cache-only study of the application's level acceptance detector."""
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
from bridge import level_acceptance_patterns as detector
from bridge import mt5_time_pattern_bridge as bridge
from research import alternative_pattern_search_v6 as stats
from research import flag_pattern_study as calendar
from research import spike_retrace_strategy_test as costs_source

OUT = Path("research/level_acceptance_v1_2026-09-04")
REPORT = Path("reports/level_acceptance_v1_2026-09-04.md")
MIN_COUNTS = {tf: ((40, 15, 15) if tf not in ("H4", "D1") else (20, 8, 8)) for tf in calendar.TIMEFRAMES}
SEED = 26090495


def protocol():
    paths = [detector.__file__, common.__file__, bridge.__file__, __file__, "research/ic_markets_symbol_costs_2026-08-21.json"]
    return {"version": detector.VERSION, "spec": detector.SPEC, "catalog": detector.pattern_catalog(),
            "symbols": calendar.SYMBOLS, "timeframes": calendar.TIMEFRAMES,
            "horizons": {tf: calendar.horizons(tf) for tf in calendar.TIMEFRAMES},
            "source_hashes": {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
            "cutoff_exclusive": stats.iso(calendar.CUTOFF), "minimum_counts": MIN_COUNTS,
            "split": "Within each TF, six long histories define common 50/20/15/15 calendar boundaries; USDCAD uses the same boundaries. Outcomes crossing a boundary are removed.",
            "selection": "Per TF require Train/Validation/Calibration counts, hit>52% and mean net at 2x costs>0 in all three. Rank worst hit, then worst net2, then count. OldTest is read only after saved selection.",
            "execution": "Next open after closed confirmation, close at horizon 1/3/6 (D1 1/2/3), one non-overlapping observation per pair/pattern/horizon, app liquidity window. No SL/TP or live trading.",
            "limitations": "Previously explored history, exploratory 960-combination family, no correction for prior search waves. Fixed model costs, no historical bid/ask, spread, swap or order book.", "seed": SEED}


def observations_for(bars, events, tf, symbol, boundaries, cost_bps):
    times = np.asarray([b["time"] for b in bars], dtype=np.int64)
    catalog = detector.pattern_catalog()
    result = {f"{tf}:{key}:h{h}": [] for key in catalog for h in calendar.horizons(tf)}
    duration = bridge.TF_MINUTES[tf] * 60_000
    for event in events:
        side_name = "upper" if event["sweep_side"] > 0 else "lower"
        keys = [f"level_{event['source']}_{side_name}_{event['branch']}_base"]
        if event["volume_confirmed"]:
            keys.append(f"level_{event['source']}_{side_name}_{event['branch']}_volume")
        for horizon in calendar.horizons(tf):
            signal, entry, final = event["signal_index"], event["signal_index"] + 1, event["signal_index"] + horizon
            if final >= len(bars) or not common.valid_span(times, signal, final, bridge.TF_MINUTES[tf]):
                continue
            if not bridge.local_trade_time_allowed(bars[entry], bridge.TF_MINUTES[tf], horizon):
                continue
            entry_ms, exit_ms = int(times[entry]), int(times[final]) + duration
            split = calendar.interval_split(entry_ms, exit_ms, boundaries)
            if split is None:
                continue
            price, close, atr, prediction = float(bars[entry]["open"]), float(bars[final]["close"]), event["atr"], event["prediction"]
            gross, cost = stats.signed_return(prediction, price, close, atr, cost_bps)
            high = max(float(b["high"]) for b in bars[entry:final + 1])
            low = min(float(b["low"]) for b in bars[entry:final + 1])
            value = {"symbol": symbol, "tf": tf, "source": event["source"], "branch": event["branch"],
                     "prediction": prediction, "horizon": horizon, "split": split, "signal_ms": int(times[signal]),
                     "origin_ms": int(times[event["origin_index"]]), "entry_ms": entry_ms, "exit_ms": exit_ms,
                     "month": stats.iso(entry_ms)[:7], "year": stats.iso(entry_ms)[:4], "entry_price": price,
                     "exit_price": close, "atr": atr, "level": event["level"], "penetration_atr": event["penetration_atr"],
                     "gross_atr": gross, "net_atr": gross - cost, "net2_atr": gross - 2 * cost,
                     "net_bps": prediction * (close - price) / price * 10000 - cost_bps,
                     "mfe_atr": max(0, (high - price if prediction > 0 else price - low) / atr),
                     "mae_atr": max(0, (price - low if prediction > 0 else high - price) / atr)}
            for key in keys:
                result[f"{tf}:{key}:h{horizon}"].append({**value, "pattern": key})
    return result


def development(observations):
    rows, selected = [], {}
    for tf in calendar.TIMEFRAMES:
        eligible = []
        for key, events in observations.items():
            if not key.startswith(tf + ":"):
                continue
            parts = [stats.describe([e for e in events if e["split"] == s]) for s in range(3)]
            row = {"variant": key, "tf": tf}
            for name, values in zip(stats.SPLIT_NAMES[:3], parts):
                row.update({f"{name}_{field}": value for field, value in values.items()})
            row["sample_gate"] = int(all(m["n"] >= n for m, n in zip(parts, MIN_COUNTS[tf])))
            row["hit_floor"] = min((m["hit_pct"] for m in parts), default=math.nan)
            row["net2_floor"] = min((m["net2_atr"] for m in parts), default=math.nan)
            row["gate"] = int(row["sample_gate"] and row["hit_floor"] > 52 and row["net2_floor"] > 0)
            rows.append(row)
            if row["gate"]:
                eligible.append(row)
        selected[tf] = max(eligible, key=lambda r: (r["hit_floor"], r["net2_floor"], sum(r[f"{p}_n"] for p in stats.SPLIT_NAMES[:3])))["variant"] if eligible else None
    return rows, selected


def report_text(rows, selected, diagnostics, overview, coverage, routes, checks):
    passed = sum(r["gate"] for r in rows)
    credible = [(key, d) for key, d in diagnostics.items() if d["n"] >= 30 and d["hit_lower"] > 50 and d["net2_atr"] > 0]
    lines = ["# Возврат или принятие уровня v1", "", "4 сентября 2026", "",
             "## Что добавлено", "", "Новый режим программы **«Принятие/возврат уровня (без SL/TP)»**. Он не считает каждый вынос разворотом. Для пяти видов уровня отдельно формируются две заранее заданные гипотезы:", "",
             "- **Возврат:** цена вернулась за уровень, затем в следующие три бара закрытием сломала экстремум пути от выноса до возврата. Прогноз направлен против выноса.",
             "- **Принятие:** два закрытия удержались за уровнем; затем в следующие три бара цена коснулась области уровня ±0,15 исходного ATR, закрылась за ним и свеча продолжила пробой. Прогноз направлен по выносу.", "",
             "Уровни: экстремум предыдущих 20 свечей, предыдущего UTC-дня, предыдущей UTC-недели, завершённой Азии 00:00–07:00 UTC и круглые цены 00/50. Исходная свеча должна иметь диапазон ≥1,25 ATR20 и проникнуть за уровень на ≥0,10 ATR. Верхний и нижний варианты, а также базовый и высокий объём (≥2 предыдущей свечи и ≥1,5 среднего за 20) считаются отдельно: 40 типов. Все уровни и ATR замораживаются в момент события; поздний исход их не меняет.", "",
             "Вход в статистике — следующий open после ПОЛНОГО подтверждения, поэтому возврат, слом структуры или ретест не засчитываются задним числом как прибыль. Горизонт задаётся в барах; SL/TP и trailing не подбираются. Автоторговля заблокирована.", "",
             "## Проверка", "", f"{sum(c['bars'] for c in coverage):,} свечей, 7 мажоров × 8 TF, {len(rows)} комбинаций с горизонтами. До разделения периодов найдено {sum(c['events'] for c in coverage):,} подтверждённых событий; разные уровни могут описывать одну рыночную ситуацию.", "",
             "Train/Validation/Calibration/OldTest разделены календарно 50/20/15/15. Для допуска до просмотра OldTest требовались достаточные N, точность >52% и положительное среднее при двойных затратах во всех первых трёх периодах. Из-за предыдущих поисков это не новый независимый эксперимент; поправка на все прошлые идеи отсутствует.", "",
             "### Выбранные без просмотра OldTest", "", "| TF | Выбранный вариант | OldTest N | Точность | 95% интервал | net ATR | net ATR при 2× затратах |", "|---|---|---:|---:|---:|---:|---:|"]
    for tf in calendar.TIMEFRAMES:
        key = selected[tf]
        if key is None:
            lines.append(f"| {tf} | Нет прошедшего кандидата | — | — | — | — | — |")
        else:
            d = diagnostics[key]
            lines.append(f"| {tf} | `{key}` | {d['n']} | {stats.f(d['hit_pct'])}% | {stats.f(d['hit_lower'])}…{stats.f(d['hit_upper'])}% | {stats.f(d['net_atr'],4)} | {stats.f(d['net2_atr'],4)} |")
    lines += ["", f"Допуск разработки прошли **{passed} из {len(rows)}** комбинаций. Кандидатов с OldTest N≥30, нижней границей обычного 95% интервала выше 50% и положительным net при 2× затратах: **{len(credible)}**.", ""]
    if credible:
        lines += ["| Кандидат, прошедший дополнительный описательный фильтр | N | Точность | 95% интервал | net2 ATR |", "|---|---:|---:|---:|---:|"]
        for key, d in credible:
            lines.append(f"| `{key}` | {d['n']} | {stats.f(d['hit_pct'])}% | {stats.f(d['hit_lower'])}…{stats.f(d['hit_upper'])}% | {stats.f(d['net2_atr'],4)} |")
    else:
        lines.append("**Подтверждённой торговой стратегии не обнаружено.** Режим следует использовать как исследовательский сканер.")
    lines += ["", "### Поздний период по конструкции сигнала", "", "Базовые варианты, направления и стороны объединены, горизонт +3 бара (D1 +2). Это описание, не дополнительный выбор.", "",
              "| TF | Уровень | Возврат N / точность / net2 ATR | Принятие N / точность / net2 ATR |", "|---|---|---:|---:|"]
    labels = detector.SOURCE_LABELS
    for tf in calendar.TIMEFRAMES:
        for source in labels:
            values = {r["branch"]: r for r in overview if r["tf"] == tf and r["source"] == source}
            cells = []
            for branch in ("rejection", "acceptance"):
                d = values[branch]
                cells.append(f"{d['n']} / {stats.f(d['hit_pct'])}% / {stats.f(d['net2_atr'],4)}")
            lines.append(f"| {tf} | {labels[source]} | {cells[0]} | {cells[1]} |")
    lines += ["", "## Маршруты незавершившихся событий", "", "| Статус | Количество |", "|---|---:|"]
    for status, count in sorted(routes.items()):
        lines.append(f"| {status} | {count} |")
    lines += ["", "## Ограничения и итог", "",
              "- Tick volume MT5 — активность одного источника, а не весь FX. Рынок фрагментирован между площадками; корректное следующее улучшение — синхронизированные bid/ask и order book/фьючерсный поток. [BIS о фрагментации FX](https://www.bis.org/publications/fx-trade-execution-complex-and-highly-fragmented)",
              "- Реальные stop-loss могут усиливать продолжение, а не гарантировать разворот; поэтому два маршрута разделены. [New York Fed о валютных приказах](https://www.newyorkfed.org/research/staff_reports/sr125.html)",
              "- Затраты — фиксированный снимок spread+commission+slippage 21.08.2026, не исторические котировки; swap отсутствует. ATR не является доходностью счёта.",
              "- H4 особенно сокращён фильтром удержания 23:00–02:00 UTC; D1 и объёмные варианты могут быть очень редкими. Один сигнал может совпасть по нескольким типам уровня, поэтому строки нельзя механически складывать в портфель.",
              "- Программа показывает отрицательные и малые выборки, помечает `[мало данных]`, оставляет пустые периоды пустыми и выдаёт только LONG/SHORT после подтверждения. При отсутствии события фактически действует «нет сигнала».", "",
              f"Обработчик программы проверен на {len(checks)} наборах; видимых исследовательских строк: {sum(c['visible_rows'] for c in checks)}. Хеши модулей сборки сверены с протестированными исходниками; MT5 не подключался, ордера не отправлялись.", "",
              "Файлы: `research/level_acceptance_v1_2026-09-04/{protocol,selection}.json`, `metrics.csv`, `overview.csv`, `coverage.csv`, `routes.csv`, `program_smoke.json`, `program_rows.csv`. Повтор: сначала `--declare`, затем обычный запуск; объявление нельзя перезаписывать.", ""]
    return "\n".join(lines)


def run(declare=False):
    OUT.mkdir(parents=True, exist_ok=True)
    declaration = OUT / "protocol.json"
    current = json.loads(json.dumps(protocol()))
    if declare:
        if declaration.exists():
            raise FileExistsError("Do not overwrite protocol")
        stats.write_json(declaration, {"declared_utc": datetime.now(timezone.utc).isoformat(), "protocol": current})
        print("Declared 960 fixed combinations; no outcomes read")
        return
    if json.loads(declaration.read_text(encoding="utf-8"))["protocol"] != current:
        raise ValueError("Protocol/source changed")
    costs = costs_source.load_costs(Path("research/ic_markets_symbol_costs_2026-08-21.json"))
    settings = bridge.read_settings(Path("tests/fixtures/smoke_settings.json"))
    settings.update(analysis_mode="level_acceptance", local_horizon_min_bars=1, local_horizon_max_bars=3)
    bridge.SUPPRESS_PROGRESS = True
    observations, coverage, checks, program_rows, boundaries, route_counts = {}, [], [], [], {}, {}
    for tf in calendar.TIMEFRAMES:
        series = {symbol: [b for b in bridge.read_mt5_cache(Path("x64/Release/data/mt5_cache"), symbol, tf)
                           if calendar.EARLIEST - 100 * stats.DAY <= b["time"] < calendar.CUTOFF] for symbol in calendar.SYMBOLS}
        boundaries[tf] = calendar.common_boundaries(series)
        for symbol, bars in series.items():
            events, audit = detector.detect(bars, bridge.TF_MINUTES[tf], symbol)
            coverage.append({"tf": tf, "symbol": symbol, "bars": len(bars), "events": len(events),
                             "first": stats.iso(bars[0]["time"]), "last": stats.iso(bars[-1]["time"]), "cost_bps": costs[symbol]})
            for row in audit:
                route_counts[row["status"]] = route_counts.get(row["status"], 0) + 1
            for key, values in observations_for(bars, events, tf, symbol, boundaries[tf], costs[symbol]).items():
                observations.setdefault(key, []).extend(values)
            app_rows, summary = bridge.analysis_function_for("level_acceptance")(symbol, "MT5 cached read-only", tf, bars, settings)
            assert all(r["analysis_mode"] == "level_acceptance" and r["backtest_sl_atr"] == "" and r["backtest_tp_atr"] == ""
                       and not bridge.candidate_is_autotrade_eligible(r) for r in app_rows)
            visible = bridge.filter_display_rows(app_rows, settings)
            checks.append({"tf": tf, "symbol": symbol, "raw_rows": len(app_rows), "visible_rows": len(visible), "summary": summary})
            for row in visible:
                row.pop("_curve_points", None)
            program_rows.extend(visible)
            print(f"{tf} {symbol}: bars={len(bars)}, events={len(events)}, app_rows={len(visible)}", flush=True)
    observations = {key: stats.purge(events) for key, events in observations.items()}
    rows, selected = development(observations)
    stats.write_json(OUT / "selection.json", {"saved_utc": datetime.now(timezone.utc).isoformat(), "selected": selected, "uses_oldtest": False})
    diagnostics = {key: stats.describe([e for e in observations[key] if e["split"] == 3]) for key in selected.values() if key}
    metrics = [{"variant": key, "period": name, **stats.describe([e for e in events if e["split"] == split])}
               for key, events in observations.items() for split, name in enumerate(stats.SPLIT_NAMES)]
    overview = []
    for tf in calendar.TIMEFRAMES:
        horizon = 2 if tf == "D1" else 3
        for source in detector.SOURCE_LABELS:
            for branch in ("rejection", "acceptance"):
                events = stats.purge([e for values in observations.values() for e in values
                                      if e["tf"] == tf and e["source"] == source and e["branch"] == branch
                                      and e["pattern"].endswith("_base") and e["horizon"] == horizon and e["split"] == 3])
                overview.append({"tf": tf, "source": source, "branch": branch, **stats.describe(events)})
    hashes = {}
    for filename in ("mt5_time_pattern_bridge.py", "flag_patterns.py", "sharp_sweep_patterns.py", "level_acceptance_patterns.py"):
        hashes[filename] = hashlib.sha256((Path("bridge") / filename).read_bytes()).hexdigest()
        assert hashes[filename] == hashlib.sha256((Path("x64/Release/bridge") / filename).read_bytes()).hexdigest()
    stats.write_json(OUT / "program_smoke.json", {"status": "PASS", "datasets": len(checks), "visible_rows": len(program_rows),
                                               "shipped_hashes": hashes, "no_broker_connection_or_orders": True, "checks": checks})
    for name, values in (("development", rows), ("metrics", metrics), ("overview", overview), ("coverage", coverage),
                         ("routes", [{"status": k, "n": v} for k, v in route_counts.items()]), ("program_rows", program_rows)):
        stats.write_csv(OUT / f"{name}.csv", values)
    REPORT.write_text(report_text(rows, selected, diagnostics, overview, coverage, route_counts, checks), encoding="utf-8")
    print(f"Selection: {selected}; passed={sum(r['gate'] for r in rows)}; report={REPORT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--declare", action="store_true")
    run(parser.parse_args().declare)
