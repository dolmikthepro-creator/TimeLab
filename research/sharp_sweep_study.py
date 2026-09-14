"""Fixed-rule descriptive study + real application handler smoke, cache only.

No optimization, broker connection, portfolio construction or live orders.
Declare before running; preserve both detector and study hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import sharp_sweep_patterns as sweeps
from bridge import flag_patterns as common
from bridge import mt5_time_pattern_bridge as bridge
from research import flag_pattern_study as calendar
from research import alternative_pattern_search_v6 as stats
from research import spike_retrace_strategy_test as costs_source

OUT = Path("research/sharp_sweeps_v1_2026-09-04")
REPORT = Path("reports/sharp_sweeps_v1_2026-09-04.md")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol():
    return {"version": sweeps.VERSION, "spec": sweeps.SPEC, "catalog": sweeps.pattern_catalog(),
            "timeframes": calendar.TIMEFRAMES, "symbols": calendar.SYMBOLS,
            "horizons": {tf: calendar.horizons(tf) for tf in calendar.TIMEFRAMES},
            "source_hashes": {p: sha(p) for p in (sweeps.__file__, common.__file__, bridge.__file__, calendar.__file__, stats.__file__, __file__,
                                                 "research/ic_markets_symbol_costs_2026-08-21.json")},
            "cutoff_exclusive": stats.iso(calendar.CUTOFF), "earliest": stats.iso(calendar.EARLIEST),
            "split": "Common calendar per TF, 50/20/15/15%, six longer-history majors set dates; USDCAD included with these same dates.",
            "selection": "NONE. 288 fixed combinations, all exported. No thresholds tuned and no profitable/70% strategy declared.",
            "execution": "Next open after confirmation; exit close at horizon. No overlapping observations per pair/variant. Same 23-02 UTC exclusion as app. No SL/TP, historical spread or swap. Fixed cost snapshot and 2x stress.",
            "inference": "Exploratory previously examined data. Monthly shared-pair bootstrap in overview, no multiplicity adjustment or independent replication. No claim of 70% probability.",
            "seed": 26090482}


def observations_for(bars, events, tf, symbol, boundaries, cost_bps):
    times = np.asarray([b["time"] for b in bars], dtype=np.int64)
    tf_minutes = bridge.TF_MINUTES[tf]
    result = {}
    for key, spec in sweeps.pattern_catalog().items():
        for horizon in calendar.horizons(tf):
            variant = f"{tf}:{key}:h{horizon}"
            found = []
            for event in events:
                if not sweeps.matches(event, spec):
                    continue
                signal = event["signal_index"]
                entry, final = signal + 1, signal + horizon
                if final >= len(bars) or not common.valid_span(times, signal, final, tf_minutes):
                    continue
                if not bridge.local_trade_time_allowed(bars[entry], tf_minutes, horizon):
                    continue
                entry_ms, exit_ms = int(times[entry]), int(times[final]) + tf_minutes * 60_000
                split = calendar.interval_split(entry_ms, exit_ms, boundaries)
                if split is None:
                    continue
                price, close, atr, side = bars[entry]["open"], bars[final]["close"], event["atr"], event["prediction"]
                gross, cost = stats.signed_return(side, price, close, atr, cost_bps)
                high = max(b["high"] for b in bars[entry:final + 1])
                low = min(b["low"] for b in bars[entry:final + 1])
                found.append({"variant": variant, "pattern": key, "symbol": symbol, "tf": tf,
                              "family": event["family"], "volume_filter": spec["volume_filter"], "prediction": side,
                              "horizon": horizon, "split": split, "signal_ms": int(times[signal]),
                              "origin_ms": int(times[event["origin_index"]]), "entry_ms": entry_ms, "exit_ms": exit_ms,
                              "month": stats.iso(entry_ms)[:7], "year": stats.iso(entry_ms)[:4],
                              "entry_price": price, "exit_price": close, "atr": atr, "level": event["level"],
                              "gross_atr": gross, "net_atr": gross - cost, "net2_atr": gross - 2 * cost,
                              "net_bps": side * (close - price) / price * 10000 - cost_bps,
                              "mfe_atr": max(0, (high - price if side > 0 else price - low) / atr),
                              "mae_atr": max(0, (price - low if side > 0 else high - price) / atr)})
            result[variant] = stats.purge(found)
    return result


def report(overview, coverage, bounds, checks):
    lines = ["# Режим «Резкие выносы»: что добавлено и что проверено", "", "4 сентября 2026", "",
             "## Как включить", "",
             "Открой обновлённый `x64/Release/TimePatern.exe`. В «Режим анализа» выбери «Резкие выносы (без SL/TP)», затем инструмент, таймфрейм и «Запустить анализ». Поля «Гор. мин / макс» задают горизонт после подтверждения; «N мин / макс» не меняют фиксированные правила этого режима. Можно включить «Все ТФ». TICK в программе имеет минутную шкалу; отдельная тиковая проверка в этом отчёте не проводилась.", "",
             "12 видов: три типа × верхний/нижний × без фильтра/с фильтром объёма. Верхний вынос → гипотеза SHORT, нижний → LONG. Это заранее заданная гипотеза дальнейшего отката, а не обещание разворота. Строки с отрицательной статистикой остаются видны; редкие помечаются [мало данных]. Пустой период — пустое значение, не 0%.", "",
             "## Точные условия", "",
             "ATR20 — средний true range предыдущих 20 закрытых свечей, без текущей. Уровень — максимум/минимум предыдущих 20 свечей, тоже без текущей. Пропуск intraday-бара прерывает ожидание возврата; D1 допускает интервалы до четырёх суток. Для новой исходной свечи гэп между open и предыдущим close не должен превышать 0,5 ATR.", "",
             "| Тип | Условия верхнего выноса | Когда появляется SHORT |",
             "|---|---|---|",
             "| Длинная верхняя тень (`wick`) | Open внутри предыдущего диапазона; high выше его максимума на ≥0,1 ATR; размер свечи ≥1,5 ATR; верхняя тень ≥40% её размера | Эта же свеча закрылась ниже старого максимума на ≥0,05 ATR |",
             "| Ложный пробой (`failed_breakout`) | Open внутри старого диапазона; растущее тело ≥1,5 ATR; close выше максимума на ≥0,1 ATR и в верхних 20% свечи | В течение 1–3 следующих свечей первая падающая свеча закрылась ниже замороженного уровня на ≥0,05 исходного ATR |",
             "| Импульс и откат (`spike_retrace`) | Растущее тело ≥2 ATR, занимает ≥75% свечи; верхняя тень ≤10% свечи. Пробой старого уровня не обязателен | В течение 1–3 следующих свечей первая падающая свеча закрылась на ≥50% тела исходного импульса ниже его close |", "",
             "Для нижнего выноса все условия зеркальные и проверяется LONG. Свеча, вынесшая оба 20-барных экстремума, не считается направленным выносом/пробоем. Для каждой из двух многошаговых моделей одновременно отслеживается один эпизод; после истечения трёх баров поздний возврат его не восстанавливает. Семейства могут пересекаться — складывать их сделки без отдельного правила конфликтов нельзя.", "",
             "Объёмный вариант дополнительно требует на ИСХОДНОЙ свече одновременно объём ≥2 предыдущей свечи и ≥1,5 среднего за предыдущие 20 свечей. Объём свечи подтверждения не заменяет это условие. Нет объёма — остаётся базовый вариант, объёмный не срабатывает.", "",
             "Условный вход только на open СЛЕДУЮЩЕЙ свечи после подтверждения. Попадание — положительное движение в заданном направлении от этого входа до close горизонта; ноль считается промахом. Сам откат, использованный для подтверждения, не засчитывается как прибыль. SL/TP и trailing в этом режиме не подбираются; автоторговля явно заблокирована, даже для вручную подделанного статуса confirmed.", "",
             "## Историческая проверка", "",
             f"Прочитано {sum(c['bars'] for c in coverage):,} свечей, {len(coverage)} наборов (7 мажоров × 8 TF). Обнаружено {sum(c['events'] for c in coverage):,} подтверждённых событий до календарного отбора и фильтра удержания; пересечения семейств возможны. Проверены 288 комбинаций правил/TF/горизонтов. **Никакая комбинация не отбиралась как победитель.**", "",
             "- Только существующий MT5-кэш; обновления истории и торговых подключений не было. Бары начиная с 27.08.2026 исключены. Данные ранее уже исследовались: OldTest ниже — поздний исторический отрезок, не новый независимый тест.",
             "- Общие календарные границы внутри каждого TF: Train 50%, Validation 20%, Calibration 15%, OldTest 15%. Их задают шесть длинных историй; USDCAD проверяется на тех же датах, но его история короче. Начало не раньше 2010. Исходы через границу периода исключены.",
             "- Горизонты 1/3/6 баров; D1 1/2/3. Одновременные наблюдения одной пары и варианта исключены. Удержание, пересекающее 23:00–02:00 UTC, исключено как в программе; это особенно сокращает H4.",
             "- net ATR — среднее движение после модельных spread+commission+slippage из снимка 21.08.2026; рядом стресс 2×. Это НЕ доходность счёта, НЕ R риска и НЕ фактический заработок. Исторические bid/ask, swap и исполнимость цены не восстановлены.",
             "- В таблице верхние и нижние события объединены и дополнительно очищены от перекрытий внутри семейства. Показаны все три семейства, без выбора лучшего. 95% интервалы получены 4000 пересэмплированиями общих календарных месяцев всех пар; при малом числе месяцев/событий ненадёжны. Поправка на перебор и предыдущие исследования не применялась: проценты не доказывают преимущество.", "",
             "### Поздняя история: ещё 3 свечи после подтверждения (D1 — 2)", "",
             "`Тень` = wick; `Возврат` = failed_breakout; `Импульс` = spike_retrace. Фильтр объёма не применён. N — уже после всех фильтров.", "",
             "| TF | Тип | N | Направление угадано | 95% интервал | net ATR | net ATR при 2× затратах |", "|---|---|---:|---:|---:|---:|---:|"]
    labels = {"wick": "Тень", "failed_breakout": "Возврат", "spike_retrace": "Импульс"}
    for row in overview:
        if row["volume_filter"] != "base":
            continue
        lines.append(f"| {row['tf']} | {labels[row['family']]} | {row['n']} | {stats.f(row['hit_pct'])}% | {stats.f(row['hit_cluster_lo'])}…{stats.f(row['hit_cluster_hi'])}% | {stats.f(row['net_atr'],4)} | {stats.f(row['net2_atr'],4)} |")
    lines += ["", "### Те же правила с высоким объёмом исходной свечи", "",
              "| TF | Тип | N | Направление угадано | net ATR | net ATR при 2× затратах |", "|---|---|---:|---:|---:|---:|"]
    for row in overview:
        if row["volume_filter"] == "volume":
            lines.append(f"| {row['tf']} | {labels[row['family']]} | {row['n']} | {stats.f(row['hit_pct'])}% | {stats.f(row['net_atr'],4)} | {stats.f(row['net2_atr'],4)} |")
    lines += ["", "## Даты и техническая проверка", "", "| TF | Train с | Validation с | Calibration с | OldTest с | Конец, исключая |", "|---|---|---|---|---|---|"]
    for tf, values in bounds.items():
        lines.append("| " + tf + " | " + " | ".join(stats.iso(t)[:10] for t in values) + " |")
    lines += ["", f"Настоящий обработчик режима проверен на {len(checks)} наборах: {sum(c['visible_rows'] for c in checks)} непустых исследовательских строк. Он использует пользовательское деление 60/20/20 и горизонты 1–3; поэтому его количества не равны сводной таблице. Отдельно проверены побайтовые хеши модулей исходников и сборки. UI-мышью в этой проверке не управляли; проверены сборка и обработчик расчёта.", "",
              "## Почему это не детектор «манипуляций»", "",
              "Возврат через цену пробоя — наблюдаемая форма ложного пробоя, описанная, например, в [учебных материалах Fidelity](https://media.fidelity.com/assets/Fidelity.com_VMS/904/347/TA_Session_3_Identifying_Chart_Patterns.pdf). Но намерения участников, наличие чужих стопов и причину движения эти OHLCV-условия не устанавливают. FX является внебиржевым рынком со множеством площадок — см. [BIS о структуре FX](https://www.bis.org/publications/working-paper-1094-foreign-exchange-market). Поэтому объём конкретного источника здесь используется как локальный признак активности, а не доказательство совокупного денежного объёма всего рынка.", "",
              "## Файлы и повторение", "",
              "`bridge/sharp_sweep_patterns.py` — общий детектор. `research/sharp_sweeps_v1_2026-09-04`: protocol.json, observations.csv (цены/ATR/время/MFE/MAE), metrics.csv (все периоды всех 288 комбинаций), overview.csv, coverage.csv, audit.csv (включая истёкшие/незавершённые эпизоды), program_smoke.json и program_rows.csv. Сводки описательные; число срабатываний нельзя автоматически трактовать как число независимых сделок портфеля.", "",
              "Первый запуск: `py -X utf8 research/sharp_sweep_study.py --declare`, затем `py -X utf8 research/sharp_sweep_study.py`. Объявление нельзя перезаписывать; изменив правила, нужно создавать новую версию исследования. `py -X utf8 -m unittest discover -s tests` — регрессионные тесты.", ""]
    return "\n".join(lines)


def run(declare=False):
    OUT.mkdir(parents=True, exist_ok=True)
    declaration = OUT / "protocol.json"
    current = json.loads(json.dumps(protocol()))
    if declare:
        if declaration.exists():
            raise FileExistsError("Do not overwrite declared protocol")
        stats.write_json(declaration, {"declared_utc": datetime.now(timezone.utc).isoformat(), "protocol": current})
        print("Declared 288 fixed combinations; no outcomes read")
        return
    if json.loads(declaration.read_text(encoding="utf-8"))["protocol"] != current:
        raise ValueError("Source/protocol differs from declaration")
    costs = costs_source.load_costs(Path("research/ic_markets_symbol_costs_2026-08-21.json"))
    settings = bridge.read_settings(Path("tests/fixtures/smoke_settings.json"))
    settings.update(analysis_mode="sharp_sweeps", local_horizon_min_bars=1, local_horizon_max_bars=3)
    bridge.SUPPRESS_PROGRESS = True
    observations, coverage, audit, checks, program_rows, bounds = {}, [], [], [], [], {}
    for tf in calendar.TIMEFRAMES:
        series = {symbol: [b for b in bridge.read_mt5_cache(Path("x64/Release/data/mt5_cache"), symbol, tf)
                           if calendar.EARLIEST - 100 * stats.DAY <= b["time"] < calendar.CUTOFF] for symbol in calendar.SYMBOLS}
        bounds[tf] = calendar.common_boundaries(series)
        for symbol, bars in series.items():
            events, routes = sweeps.detect_sweeps(bars, bridge.TF_MINUTES[tf])
            coverage.append({"tf": tf, "symbol": symbol, "bars": len(bars), "events": len(events),
                             "first": stats.iso(bars[0]["time"]), "last": stats.iso(bars[-1]["time"]), "cost_bps": costs[symbol],
                             "bars_sha256": hashlib.sha256(json.dumps(bars, sort_keys=True).encode()).hexdigest()})
            for key, values in observations_for(bars, events, tf, symbol, bounds[tf], costs[symbol]).items():
                observations.setdefault(key, []).extend(values)
            audit.extend({"tf": tf, "symbol": symbol, **r} for r in routes)
            rows, summary = bridge.analysis_function_for("sharp_sweeps")(symbol, "MT5 cached read-only", tf, bars, settings)
            assert all(r["analysis_mode"] == "sharp_sweeps" and r["direction"] in ("LONG", "SHORT") and r["backtest_strength"] == "research_only"
                       and r["backtest_sl_atr"] == "" and r["backtest_tp_atr"] == "" and not bridge.candidate_is_autotrade_eligible(r) for r in rows)
            visible = bridge.filter_display_rows(rows, settings)
            checks.append({"tf": tf, "symbol": symbol, "raw_rows": len(rows), "visible_rows": len(visible), "summary": summary})
            for row in visible:
                row.pop("_curve_points", None)
            program_rows.extend(visible)
            print(f"{tf} {symbol}: {len(bars)} bars, {len(events)} events, {len(visible)} app rows", flush=True)
    metrics = [{"variant": key, "period": name, **stats.describe([e for e in events if e["split"] == split])}
               for key, events in observations.items() for split, name in enumerate(stats.SPLIT_NAMES)]
    overview = []
    rng = np.random.default_rng(26090482)
    for tf in calendar.TIMEFRAMES:
        horizon = 2 if tf == "D1" else 3
        months = stats.month_axis(stats.iso(bounds[tf][3])[:7], str(np.datetime64(stats.iso(bounds[tf][4] - 1)[:7], "M") + 1))
        for family in sweeps.FAMILIES:
            for volume_filter in ("base", "volume"):
                events = stats.purge([e for values in observations.values() for e in values
                                      if e["tf"] == tf and e["family"] == family and e["volume_filter"] == volume_filter
                                      and e["horizon"] == horizon and e["split"] == 3])
                overview.append({"tf": tf, "family": family, "volume_filter": volume_filter,
                                 **stats.describe(events), **stats.cluster_bootstrap(events, months, rng)})
    hashes = {}
    for filename in ("mt5_time_pattern_bridge.py", "flag_patterns.py", "sharp_sweep_patterns.py"):
        hashes[filename] = sha(Path("bridge") / filename)
        assert hashes[filename] == sha(Path("x64/Release/bridge") / filename), f"Deployment mismatch: {filename}"
    stats.write_json(OUT / "program_smoke.json", {"status": "PASS", "datasets": len(checks), "visible_rows": len(program_rows),
                                               "shipped_hashes": hashes, "no_broker_connection_or_orders": True, "checks": checks})
    for name, rows in (("metrics", metrics), ("overview", overview), ("coverage", coverage), ("audit", audit),
                       ("program_rows", program_rows), ("observations", [e for values in observations.values() for e in values])):
        stats.write_csv(OUT / f"{name}.csv", rows)
    stats.write_json(OUT / "boundaries.json", bounds)
    REPORT.write_text(report(overview, coverage, bounds, checks), encoding="utf-8")
    print(f"Saved {REPORT}; {len(program_rows)} app rows; {len(metrics)} period statistics", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--declare", action="store_true")
    run(parser.parse_args().declare)
