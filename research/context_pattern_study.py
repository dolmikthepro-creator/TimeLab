"""Frozen 192-rule study with matched clock-time controls and monthly maxT."""
from __future__ import annotations
import argparse
import bisect
import hashlib
import json
import math
from pathlib import Path
import sys
from datetime import datetime, timezone
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import context_patterns as detector, market_context, flag_patterns as common
from bridge import mt5_time_pattern_bridge as bridge
from bridge import level_acceptance_v2 as corrected, level_acceptance_patterns as old_levels
from research import flag_pattern_study as calendar, alternative_pattern_search_v6 as stats
from research import spike_retrace_strategy_test as costs_source

OUT = Path("research/context_patterns_2026-09-05")
REPORT = Path("reports/context_patterns_2026-09-05.md")
SEED = 26090501


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol():
    modules = (detector, common, market_context, bridge, corrected, old_levels, calendar, stats, costs_source)
    return {"version": detector.VERSION, "spec": detector.SPEC, "catalog": detector.pattern_catalog(),
            "timeframes": calendar.TIMEFRAMES, "symbols": calendar.SYMBOLS, "cutoff": stats.iso(calendar.CUTOFF),
            "hashes": {str(Path(m.__file__).resolve()): sha(m.__file__) for m in modules},
            "runner_sha": sha(__file__), "cost_sha": sha("research/ic_markets_symbol_costs_2026-08-21.json"),
            "horizons": {tf: calendar.horizons(tf) for tf in calendar.TIMEFRAMES}, "seed": SEED,
            "selection": "Per TF choose highest minimum Train/Val/Cal hit among rules with N>=50/20/20, hit>52%, net2>0 in each. Freeze before OldTest summaries. No post-Test replacement.",
            "controls": "Same symbol, phase, calendar month, UTC hour and horizon. Same predicted side; control ATR20 within 0.8..1.25 of event ATR. Exclude signal bars of any family; nearest time, ties earlier, no duplicate control index per rule/horizon. No outcome-dependent matching. Purge event overlaps first. Paired contrast uses only matched events.",
            "inference": "4000 shared calendar-month resamples; maxT sign flips jointly across all rules and three development endpoints: hit-50%, net2, matched hit delta. Assumes symmetric monthly sums. Does not adjust prior search waves. All data were explored before; not untouched holdout.",
            "execution": "Next open after closed signal; exit close at horizon. App 23-02 UTC liquidity gate, intraday gap rejection, D1 <=4-day gaps. Fixed spread/commission/slippage snapshot; no swap or historical spreads. No trades."}


def observations_for(bars, events, tf, symbol, boundaries, costs):
    a = common.arrays_from_bars(bars)
    n, duration = len(bars), bridge.TF_MINUTES[tf] * 60_000
    bad = np.r_[0, np.cumsum(~common.valid_steps(a["time"], bridge.TF_MINUTES[tf]))]
    excluded = {e["signal_index"] for e in events}
    result = {}
    for horizon in calendar.horizons(tf):
        signal_indices = np.arange(20, n - horizon)
        entry_times = a["time"][signal_indices + 1]
        exit_times = a["time"][signal_indices + horizon] + duration
        splits = np.searchsorted(boundaries, entry_times, side="right") - 1
        valid_split = (splits >= 0) & (splits < 4)
        end_bounds = np.asarray(boundaries)[np.clip(splits + 1, 0, 4)]
        minute = (entry_times % market_context.DAY) // 60_000
        liquid = np.ones(len(signal_indices), bool) if tf == "D1" else ((minute >= 120) & (minute + horizon * bridge.TF_MINUTES[tf] <= 1380))
        valid = valid_split & (exit_times <= end_bounds) & liquid & (bad[signal_indices + horizon] == bad[signal_indices])
        indices = signal_indices[valid]
        split_by_index = dict(zip(map(int, indices), map(int, splits[valid])))
        pools = {}
        group_by_index = {}
        for i in indices:
            i = int(i)
            entry_ms = int(a["time"][i + 1])
            # UTC calendar month is independent of the local machine timezone.
            group = (split_by_index[i], stats.iso(entry_ms)[:7], entry_ms // 3_600_000 % 24)
            group_by_index[i] = group
            if i not in excluded and np.isfinite(a["atr"][i]) and a["atr"][i] > 0:
                pools.setdefault(group, []).append(i)
        for pattern, spec in detector.pattern_catalog().items():
            key = f"{tf}:{pattern}:h{horizon}"
            values, used, last_exit = [], set(), -1
            for event in events:
                i = event["signal_index"]
                if event["family"] != spec["family"] or event["prediction"] != spec["side"] or i not in split_by_index:
                    continue
                if i + 1 <= last_exit:
                    continue
                last_exit = i + horizon
                price, close, atr, prediction = float(a["open"][i + 1]), float(a["close"][i + horizon]), event["atr"], event["prediction"]
                gross, cost = stats.signed_return(prediction, price, close, atr, costs)
                entry_ms = int(a["time"][i + 1])
                value = {"variant": key, "tf": tf, "symbol": symbol, "family": event["family"], "horizon": horizon,
                         "prediction": prediction, "signal_ms": int(a["time"][i]), "entry_ms": entry_ms,
                         "exit_ms": int(a["time"][i + horizon]) + duration, "entry_price": price, "exit_price": close,
                         "atr": atr, "split": split_by_index[i], "month": stats.iso(entry_ms)[:7], "year": stats.iso(entry_ms)[:4],
                         "gross_atr": gross, "net_atr": gross - cost, "net2_atr": gross - 2 * cost,
                         "net_bps": prediction * (close-price) / price * 10000 - costs}
                candidates = pools.get(group_by_index[i], [])
                pos = bisect.bisect_left(candidates, i)
                left, right, matched = pos - 1, pos, None
                while left >= 0 or right < len(candidates):
                    if right == len(candidates) or left >= 0 and i - candidates[left] <= candidates[right] - i:
                        candidate = candidates[left]
                        left -= 1
                    else:
                        candidate = candidates[right]
                        right += 1
                    if candidate not in used and .8 * atr <= a["atr"][candidate] <= 1.25 * atr:
                        matched = candidate
                        used.add(candidate)
                        break
                value.update(control_signal_ms=None, control_hit=None, hit_delta=None)
                if matched is not None:
                    cp, cc = float(a["open"][matched + 1]), float(a["close"][matched + horizon])
                    control_hit = float(prediction * (cc-cp) > 0)
                    value.update(control_signal_ms=int(a["time"][matched]), control_hit=control_hit,
                                 hit_delta=float(gross > 0)-control_hit)
                values.append(value)
            result[key] = values
    return result


def describe(events):
    values = stats.describe(events)
    matched = [e for e in events if e["control_hit"] is not None]
    values.update(matched_n=len(matched),
                  matched_hit=100*np.mean([e["gross_atr"] > 0 for e in matched]) if matched else math.nan,
                  control_hit=100*np.mean([e["control_hit"] for e in matched]) if matched else math.nan,
                  hit_delta=100*np.mean([e["hit_delta"] for e in matched]) if matched else math.nan)
    return values


def select(observations):
    rows, selected = [], {}
    for key, events in observations.items():
        parts = [describe([e for e in events if e["split"] == split]) for split in range(3)]
        row = {"variant": key, "tf": key.split(":")[0]}
        for name, part in zip(stats.SPLIT_NAMES[:3], parts):
            row.update({f"{name}_{k}": v for k, v in part.items()})
        row["sample_gate"] = all(p["n"] >= n for p, n in zip(parts, (50, 20, 20)))
        row["hit_floor"] = min(p["hit_pct"] for p in parts) if all(p["n"] for p in parts) else math.nan
        row["net2_floor"] = min(p["net2_atr"] for p in parts) if all(p["n"] for p in parts) else math.nan
        row["gate"] = bool(row["sample_gate"] and row["hit_floor"] > 52 and row["net2_floor"] > 0)
        rows.append(row)
    for tf in calendar.TIMEFRAMES:
        pool = [r for r in rows if r["tf"] == tf and r["gate"]]
        selected[tf] = max(pool, key=lambda r: (r["hit_floor"], r["net2_floor"], r["variant"]))["variant"] if pool else None
    return rows, selected


def multiplicity(observations):
    months = stats.month_axis("2010-01", "2026-09")
    matrix, identities = [], []
    for key, events in observations.items():
        dev = [e for e in events if e["split"] < 3]
        for endpoint in ("hit_excess", "net2_atr", "hit_delta"):
            part = [e for e in dev if e["hit_delta"] is not None] if endpoint == "hit_delta" else dev
            sums, _ = stats.month_sums(part, months, endpoint)
            norm = np.sqrt(np.sum(sums**2))
            matrix.append(sums / norm if norm else sums)
            identities.append((key, endpoint))
    values = np.column_stack(matrix)
    observed = values.sum(axis=0)
    rng = np.random.default_rng(SEED)
    simulated = rng.choice(np.array([-1., 1.]), (4000, len(months))) @ values
    maxima = simulated.max(axis=1)
    return [{"variant": key, "endpoint": endpoint, "p_raw": (1+np.sum(simulated[:,i] >= observed[i]))/4001,
             "p_maxT": (1+np.sum(maxima >= observed[i]))/4001} for i, (key, endpoint) in enumerate(identities)]


def report(rows, selected, metrics, coverage, audit, overview, corrections, pair_checks, app_count):
    selected_keys = set(k for k in selected.values() if k)
    lines = ["# Касания и сжатие: новые паттерны и исправления приложения", "", "5 сентября 2026", "",
             "## Что изменилось", "", "В программу добавлен режим **«Касания и сжатие (без SL/TP)»**. Выберите его в списке режима, инструмент, TF и горизонт, затем запустите анализ. В строках показано направление, статистика и отметка «мало данных», «нет преимущества на разработке» либо «нужна независимая проверка». Отметка не является торговым допуском. Все исследовательские режимы заблокированы для автоторговли.", "",
             "Режим «Принятие/возврат уровня» переведён на v2: закрытие против принятого уровня немедленно завершает эпизод; повторный выход больше не оживляет неудачный ретест. Аналогично закрывается провалившийся возврат. Уровни дня требуют ≥80% баров; недели — хотя бы четыре таких дня; воскресный неполный день может быть пропущен в пользу пятницы, разрыв максимум четыре дня. Азия 00–07 UTC используется только при TF≤H1 и ≥80% покрытия, H4/D1 больше не подменяют её неполными или восьмичасовыми барами. Старая версия сохранена в level_acceptance_patterns.py для аудита, приложение использует level_acceptance_v2.py.", "",
             "## Четыре конкретные гипотезы", "",
             "1. **Первое касание:** цена впервые за UTC-день касается high/low предыдущего полного дня с допуском 0,05 ATR20. Предыдущий close находится внутри уровня, open внутри диапазона дня; свеча закрывается против движения минимум на 0,2 ATR внутрь. Верхний уровень → SHORT, нижний → LONG.",
             "2. **Повторное касание:** то же, но до него уже было касание любого исхода. Для нового контакта цена должна отойти внутрь на ≥0,5 ATR, пройти ≥2 бара и снова приблизиться. Последовательные свечи у уровня не считаются независимыми касаниями. На D1 дневные касания отключены. При пропуске начала UTC-дня или внутридневном разрыве касания до следующего дня отключены: неизвестно, были ли контакты в пропущенной истории. На открытии дня после разрыва контакт считается, но сигнал не выдаётся.",
             "3. **Сжатие → пробой:** предыдущие 6 свечей имеют общий диапазон ≤1,5 ATR20 и средний TR ≤0,65 ATR20, измеренного ДО сжатия. Следующая свеча открылась внутри, закрылась за границей на ≥0,1 ATR и в направленных 35% своего диапазона. Прогноз по пробою.",
             "4. **Неудачный пробой сжатия:** после пункта 3 в течение трёх свечей первое противоположное закрытие возвращается внутрь замороженного диапазона на ≥0,05 исходного ATR от пробитой границы. Прогноз против пробоя. Первоначальный пробой остаётся отдельным событием независимо от будущего.", "",
             "Условный вход на open СЛЕДУЮЩЕЙ свечи после сигнала. Результат — close через 1/3/6 баров, D1 1/2/3. Ноль считается промахом. Стопы и тейки не выбирались. Условие «цена когда-нибудь сходила в нужную сторону» не использовалось.", "",
             "## Как проверено", "",
             f"8 направленных правил × 8 TF × 3 горизонта = {len(rows)} зарегистрированных комбинаций (12 дневных касаний на D1 структурно недоступны). {sum(r['bars'] for r in coverage):,} баров, 56 наборов семи FX-мажоров. Кэш не обновлялся; бары начиная с 27.08.2026 исключены. Эта история уже исследовалась: поздний период не является новым независимым подтверждением.", "",
             "- Общие календарные периоды каждого TF — 50/20/15/15% как в предыдущих исследованиях. В каждой паре неперекрывающиеся окна одного варианта; выход через границу периода исключён. Удержание 23–02 UTC исключено по правилу программы, что особенно сокращает H4: все восемь вариантов H4 +6 баров недоступны из-за 24-часового удержания. Номинальные 192 комбинации включают недоступные ячейки, это не 192 содержательных теста.",
             "- До просмотра итогов позднего периода допускаются только правила с N≥50/20/20, точностью >52% и положительным net при двойных затратах в Train/Validation/Calibration. Выбирается максимум худшей точности, затем худшего net2; выбор записывается в selection.json.",
             "- Контроль — ближайшее по времени событию обычное окно того же инструмента, периода, календарного месяца и UTC-часа, с тем же направлением/горизонтом и ATR 0,8–1,25 исходного. Сигнальные бары всех четырёх семейств исключены. Окно контроля не используется повторно внутри варианта; сравнение только по сопоставленным наблюдениям. Контроль может находиться раньше или позже сигнала: это ретроспективная оценка добавочной информации, не торговый признак.",
             "- Поправка maxT по 4000 общим месячным сменам знака применяется к 192×3 показателям разработки: попадание минус 50%, net2, разница попаданий с контролем. Предполагает симметрию месячных сумм; предыдущие волны перебора поправкой не покрыты. Контрольные окна могут пересекаться между вариантами, обычный биномиальный интервал не учитывает зависимости пар.",
             "- Затраты фиксированы снимком spread/commission/slippage 21.08.2026, отдельно удвоены. Исторические bid/ask, swap, динамика спреда не восстановлены. ATR — единица движения цены, не доходность депозита.", "",
             "## Выбор до позднего периода", "", "| TF | Выбранное правило | Train / Val / Cal: N и % | OldTest N / % | net2 ATR | maxT p для net2 |", "|---|---|---|---:|---:|---:|"]
    for tf, key in selected.items():
        if not key:
            lines.append(f"| {tf} | Нет прошедшего | — | — | — | — |")
            continue
        dev = next(r for r in rows if r["variant"] == key)
        old = next(r for r in metrics if r["variant"] == key and r["period"] == "OldTest")
        p = next(r["p_maxT"] for r in corrections if r["variant"] == key and r["endpoint"] == "net2_atr")
        sample = " / ".join(f"{dev[s+'_n']} и {stats.f(dev[s+'_hit_pct'])}%" for s in stats.SPLIT_NAMES[:3])
        lines.append(f"| {tf} | {key} | {sample} | {old['n']} / {stats.f(old['hit_pct'])}% | {stats.f(old['net2_atr'],4)} | {stats.f(p,4)} |")
    lines += ["", f"Всего допуск разработки прошли {sum(r['gate'] for r in rows)} из {len(rows)} правил. Любое положительное число в позднем периоде само по себе не является подтверждённой стратегией.", "",
              "## Все конструкции на позднем участке", "", "Для наглядности обе стороны объединены, +3 бара (D1 +2), перекрытия повторно исключены. Это заранее заданная сводка, не новый отбор.", "",
              "| TF | Конструкция | N | % попаданий | net2 ATR | Сопоставлено N | % на сопоставленных | % контроля | Разница, п.п. |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in overview:
        lines.append(f"| {row['tf']} | {detector.FAMILIES[row['family']]} | {row['n']} | {stats.f(row['hit_pct'])} | {stats.f(row['net2_atr'],4)} | {row['matched_n']} | {stats.f(row['matched_hit'])} | {stats.f(row['control_hit'])} | {stats.f(row['hit_delta'])} |")
    lines += ["", "## Проверка исключением пар", "", "| Выбранное правило | Исключена пара | OldTest N | % | net2 ATR |", "|---|---|---:|---:|---:|"]
    for row in pair_checks:
        lines.append(f"| {row['variant']} | {row['excluded']} | {row['n']} | {stats.f(row['hit_pct'])} | {stats.f(row['net2_atr'],4)} |")
    lines += ["", "## Аудит исправленного старого режима", "", "Полный H1-кэш до прежней границы; числа — события до фильтра удержания, не прибыль. v2 меняет правила распознавания, поэтому старый отчёт нельзя переносить на новую сборку.", "", "| Пара | Эпизодов v1 | Эпизодов v2 | Прекращено неудачных принятий v2 |", "|---|---:|---:|---:|"]
    for row in audit:
        lines.append(f"| {row['symbol']} | {row['old']} | {row['new']} | {row['acceptance_failed']} |")
    lines += ["", f"Обработчик нового режима проверен на 56 наборах, экспортировано {app_count} строк. Дополнительно обработчик исправленного режима проверен на семи H1-наборах. Модули в сборке совпадают с исходниками. UI мышью не проверялся; сборка и фактические обработчики протестированы.", "",
              "Все числовые результаты, контрольные окна и цены сохранены в research/context_patterns_2026-09-05: protocol.json, selection.json, observations.csv, metrics.csv, overview.csv, multiplicity.csv, leave_pair_out.csv, coverage.csv, level_v2_audit.csv, program_smoke.json. Повторный запуск требует неизменных хешей. Данные после cutoff и forward/shadow-конфигурации не изменялись.", "",
              "Публикация [New York Fed об уровнях](https://www.newyorkfed.org/medialibrary/media/research/epr/00v06n2/0007osle.pdf) служит мотивацией проверки уровней; её выводы по историческим данным не подтверждают наши новые правила. В данном отчёте доказательства — только собственные расчёты выше.", ""]
    return "\n".join(lines)


def run(declare=False):
    OUT.mkdir(parents=True, exist_ok=True)
    current = json.loads(json.dumps(protocol()))
    path = OUT / "protocol.json"
    if declare:
        if path.exists():
            raise FileExistsError("Protocol already declared")
        stats.write_json(path, {"utc": datetime.now(timezone.utc).isoformat(), "protocol": current})
        print("Declared 192 combinations, 576 inference endpoints; no outcomes read", flush=True)
        return
    if json.loads(path.read_text(encoding="utf-8"))["protocol"] != current:
        raise ValueError("Protocol changed")
    costs = costs_source.load_costs(Path("research/ic_markets_symbol_costs_2026-08-21.json"))
    observations, coverage, audit, checks, app_rows = {}, [], [], [], []
    bridge.SUPPRESS_PROGRESS = True
    settings = bridge.read_settings(Path("tests/fixtures/smoke_settings.json"))
    settings.update(analysis_mode="context_patterns", local_horizon_min_bars=1, local_horizon_max_bars=3)
    for tf in calendar.TIMEFRAMES:
        series = {s: [b for b in bridge.read_mt5_cache(Path("x64/Release/data/mt5_cache"), s, tf)
                      if calendar.EARLIEST - 100 * stats.DAY <= b["time"] < calendar.CUTOFF] for s in calendar.SYMBOLS}
        bounds = calendar.common_boundaries(series)
        for symbol, bars in series.items():
            events = detector.detect(bars, bridge.TF_MINUTES[tf])
            coverage.append({"tf": tf, "symbol": symbol, "bars": len(bars), "events": len(events),
                             "first": stats.iso(bars[0]["time"]), "last": stats.iso(bars[-1]["time"]),
                             "boundaries": "/".join(stats.iso(t) for t in bounds),
                             "bars_sha": hashlib.sha256(json.dumps(bars, sort_keys=True).encode()).hexdigest()})
            part = observations_for(bars, events, tf, symbol, bounds, costs[symbol])
            for key, values in part.items():
                observations.setdefault(key, []).extend(values)
            rows, _ = bridge.analyze_context_symbol(symbol, "MT5 cached read-only", tf, bars, settings)
            for row in rows:
                assert row["backtest_sl_atr"] == "" and not bridge.candidate_is_autotrade_eligible(row)
                row.pop("_curve_points", None)
            app_rows.extend(rows)
            checks.append({"tf": tf, "symbol": symbol, "rows": len(rows)})
            if tf == "H1":
                old, _ = old_levels.detect(bars, 60, symbol)
                new, routes = corrected.detect(bars, 60, symbol)
                revised, _ = bridge.analyze_level_acceptance_symbol(symbol, "MT5 cached read-only", tf, bars, settings)
                assert all(r["feature_suffix"].startswith("level_acceptance_v2") and not bridge.candidate_is_autotrade_eligible(r) for r in revised)
                audit.append({"symbol": symbol, "old": len(old), "new": len(new), "program_rows_v2": len(revised),
                              "acceptance_failed": sum(r["status"] == "acceptance_failed" for r in routes)})
            print(f"{tf} {symbol}: {len(bars)} bars, {len(events)} events, {len(rows)} app rows", flush=True)
    rows, selected = select(observations)
    stats.write_json(OUT / "selection.json", {"utc": datetime.now(timezone.utc).isoformat(), "selected": selected, "uses_oldtest": False})
    print(f"Frozen selection: {selected}", flush=True)
    corrections = multiplicity(observations)
    metrics = [{"variant": key, "period": name, **describe([e for e in events if e["split"] == i])}
               for key, events in observations.items() for i, name in enumerate(stats.SPLIT_NAMES)]
    pair_checks = []
    for key in selected.values():
        if key:
            for symbol in calendar.SYMBOLS:
                pair_checks.append({"variant": key, "excluded": symbol, **describe([e for e in observations[key] if e["split"] == 3 and e["symbol"] != symbol])})
    overview = []
    for tf in calendar.TIMEFRAMES:
        h = 2 if tf == "D1" else 3
        for family in detector.FAMILIES:
            part = stats.purge([e for values in observations.values() for e in values if e["tf"] == tf and e["family"] == family and e["horizon"] == h and e["split"] == 3])
            overview.append({"tf": tf, "family": family, **describe(part)})
    hashes = {}
    for module in (bridge, detector, common, market_context, corrected, old_levels):
        path = Path(module.__file__)
        hashes[path.name] = sha(path)
        assert sha(Path("x64/Release/bridge") / path.name) == hashes[path.name], f"Stale deployment: {path.name}"
    stats.write_json(OUT / "program_smoke.json", {"status": "PASS", "checks": checks, "rows": len(app_rows), "hashes": hashes, "no_orders": True})
    for name, values in (("development", rows), ("metrics", metrics), ("coverage", coverage), ("level_v2_audit", audit), ("overview", overview),
                         ("multiplicity", corrections), ("leave_pair_out", pair_checks), ("program_rows", app_rows),
                         ("observations", [e for values in observations.values() for e in values])):
        stats.write_csv(OUT / f"{name}.csv", values)
    REPORT.write_text(report(rows, selected, metrics, coverage, audit, overview, corrections, pair_checks, len(app_rows)), encoding="utf-8")
    print(f"Saved {REPORT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--declare", action="store_true")
    run(parser.parse_args().declare)
