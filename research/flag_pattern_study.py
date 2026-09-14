"""Historical flag study using the exact detector shipped with the application."""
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
from bridge import flag_patterns as flags
from bridge import mt5_time_pattern_bridge as bridge
from research import alternative_pattern_search_v6 as stats
from research import spike_retrace_strategy_test as costs_source

TIMEFRAMES = ("M1", "M2", "M5", "M15", "M30", "H1", "H4", "D1")
SYMBOLS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD")
CUTOFF = stats.CUTOFF  # 2026-08-27 00:00 UTC; preserve later observations.
EARLIEST = stats.BOUNDARIES[0]
MIN_COUNTS = (40, 15, 15)
SEED = 26090471
OUT = Path("research/flags_v1_2026-09-04")


def horizons(tf: str) -> tuple[int, ...]:
    return (1, 2, 3) if tf == "D1" else (1, 3, 6)


def protocol() -> dict:
    return {
        "declared_spec": flags.SPEC, "detector_version": flags.VERSION,
        "detector_sha256": hashlib.sha256(Path(flags.__file__).read_bytes()).hexdigest(),
        "research_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "costs_sha256": hashlib.sha256(Path("research/ic_markets_symbol_costs_2026-08-21.json").read_bytes()).hexdigest(),
        "timeframes": TIMEFRAMES, "symbols": SYMBOLS, "cutoff": stats.iso(CUTOFF),
        "catalog": flags.pattern_catalog(), "horizons": {tf: horizons(tf) for tf in TIMEFRAMES},
        "splits": "Within each TF use dates common to six long-history majors (exclude USDCAD only from determining date boundaries), >=2010. Boundaries at 50%,70%,85% of these common dates. Same dates for all pairs within TF. Outcome cannot cross a boundary. No data refresh.",
        "selection": "Within TF: require Train/Val/Cal counts >=40/15/15, direction hit>50% and mean net at 2x costs>0 in all three. Rank eligible by worst development hit, then worst net2. OldTest never selects.",
        "inference": "Exploratory monthly common sign-flip maxT across 288 rules/horizons and two endpoints (direction minus 50%, net2). Not a correction for previous search waves. Previously seen history, not fresh holdout.",
        "resamples": stats.BOOTSTRAPS, "seed": SEED,
        "execution": "First next-bar open after closed formation/breakout. No SL/TP or intrabar entries. Same liquidity exclusion as app (23-02 UTC). D1 permits <=4-day gaps. Costs: fixed snapshot, no historical spreads or swap. One nonoverlapping observation per pair/variant/horizon.",
    }


def common_boundaries(series: dict) -> tuple[int, ...]:
    day_sets = [{int(b["time"]) // stats.DAY for b in bars if EARLIEST <= int(b["time"]) < CUTOFF}
                for symbol, bars in series.items() if symbol != "USDCAD"]
    if len(day_sets) != 6:
        raise ValueError("Need all six long-history majors to set shared date boundaries")
    days = sorted(set.intersection(*day_sets))
    if len(days) < 20:
        raise ValueError("Insufficient common history")
    return tuple(days[i] * stats.DAY for i in (0, int(len(days) * .5), int(len(days) * .7), int(len(days) * .85))) + (min(CUTOFF, (days[-1] + 1) * stats.DAY),)


def interval_split(entry: int, exit_time: int, boundaries: tuple[int, ...]) -> int | None:
    for split in range(4):
        if boundaries[split] <= entry < exit_time <= boundaries[split + 1]:
            return split
    return None


def observations_for(bars: list[dict], forms: list[dict], tf: str, symbol: str, boundaries: tuple, cost_bps: float) -> dict:
    a = flags.arrays_from_bars(bars)
    catalog = flags.pattern_catalog()
    observations = {f"{tf}:{key}:h{h}": [] for key in catalog for h in horizons(tf)}
    duration = bridge.TF_MINUTES[tf] * 60_000
    for key, spec in catalog.items():
        for h in horizons(tf):
            variant = f"{tf}:{key}:h{h}"
            for form in forms:
                if not flags.matches(form, spec):
                    continue
                signal = form["setup_index"] if spec["stage"] == "formed" else form["resolution_index"]
                entry, final = signal + 1, signal + h
                if final >= len(bars) or not flags.valid_span(a["time"], signal, final, bridge.TF_MINUTES[tf]):
                    continue
                if not bridge.local_trade_time_allowed(bars[entry], bridge.TF_MINUTES[tf], h):
                    continue
                entry_time = int(a["time"][entry])
                exit_time = int(a["time"][final]) + duration
                split = interval_split(entry_time, exit_time, boundaries)
                if split is None:
                    continue
                price, close, atr, side = float(a["open"][entry]), float(a["close"][final]), form["atr"], form["side"]
                gross, cost = stats.signed_return(side, price, close, atr, cost_bps)
                high = float(np.max(a["high"][entry:final + 1]))
                low = float(np.min(a["low"][entry:final + 1]))
                observations[variant].append({
                    "variant": variant, "symbol": symbol, "tf": tf, "pattern": key, "stage": spec["stage"],
                    "horizon": h, "split": split, "prediction": side, "signal_ms": int(a["time"][signal]),
                    "entry_ms": entry_time, "exit_ms": exit_time, "entry_utc": stats.iso(entry_time),
                    "month": stats.iso(entry_time)[:7], "year": stats.iso(entry_time)[:4],
                    "entry_price": price, "exit_price": close, "atr": atr,
                    "gross_atr": gross, "cost_atr": cost, "net_atr": gross - cost, "net2_atr": gross - 2 * cost,
                    "net_bps": side * (close - price) / price * 10000 - cost_bps,
                    "mfe_atr": max(0, (high - price if side > 0 else price - low) / atr),
                    "mae_atr": max(0, (price - low if side > 0 else high - price) / atr),
                    "pole_atr": form["pole_atr"], "flag_bars": form["flag_bars"], "retracement": form["retracement"],
                })
    return {key: stats.purge(events) for key, events in observations.items()}


def development(observations: dict) -> tuple[list[dict], dict]:
    rows = []
    for key, events in observations.items():
        tf = key.split(":")[0]
        row = {"variant": key, "tf": tf}
        metrics = [stats.describe([e for e in events if e["split"] == s]) for s in range(3)]
        for name, values in zip(stats.SPLIT_NAMES, metrics):
            row.update({f"{name}_{k}": v for k, v in values.items()})
        row["sample_gate"] = int(all(m["n"] >= n for m, n in zip(metrics, MIN_COUNTS)))
        row["hit_floor"] = min(m["hit_pct"] for m in metrics) if all(m["n"] for m in metrics) else math.nan
        row["net2_floor"] = min(m["net2_atr"] for m in metrics) if all(m["n"] for m in metrics) else math.nan
        row["economic_gate"] = int(row["sample_gate"] and row["hit_floor"] > 50 and row["net2_floor"] > 0)
        rows.append(row)
    selected = {}
    for tf in TIMEFRAMES:
        pool = [r for r in rows if r["tf"] == tf and r["economic_gate"]]
        selected[tf] = max(pool, key=lambda r: (r["hit_floor"], r["net2_floor"], r["variant"]))["variant"] if pool else None
    return rows, selected


def multiplicity(observations: dict) -> list[dict]:
    months = stats.month_axis("2010-01", "2026-09")
    matrix, identities = [], []
    for key, events in observations.items():
        dev = [e for e in events if e["split"] < 3]
        for endpoint in ("hit_excess", "net2_atr"):
            sums, _ = stats.month_sums(dev, months, endpoint)
            denominator = float(np.sqrt(np.sum(sums ** 2)))
            matrix.append(sums / denominator if denominator else sums)
            identities.append((key, endpoint))
    values = np.column_stack(matrix)
    observed = values.sum(axis=0)
    rng = np.random.default_rng(SEED)
    simulated = rng.choice(np.asarray([-1., 1.]), size=(stats.BOOTSTRAPS, len(months))) @ values
    maxima = simulated.max(axis=1)
    return [{"variant": key, "endpoint": endpoint, "t": float(observed[i]),
             "p_raw": float((1 + np.sum(simulated[:, i] >= observed[i])) / (stats.BOOTSTRAPS + 1)),
             "p_maxT_576": float((1 + np.sum(maxima >= observed[i])) / (stats.BOOTSTRAPS + 1))}
            for i, (key, endpoint) in enumerate(identities)]


def report(rows, selected, diagnostics, coverage, boundaries, overview, routes, adjustments) -> str:
    out = ["# Флаги v1: режим программы и историческая проверка", "", "Дата: 4 сентября 2026. Семь FX-мажоров; M1, M2, M5, M15, M30, H1, H4, D1.", "",
           "## Что добавлено в программу", "",
           "В списке «Режим анализа» появился **«Флаги (без SL/TP)»**. После выбора инструмента и таймфрейма запускается обычный анализ. «Горизонт» задаёт число баров после сигнала. Поля длины локальных N-bar не меняют фиксированную геометрию флага. Двойной клик открывает обычные модельные кривые результата. Кандидаты остаются research_only: оптимизация SL/TP и автоторговля заблокированы.", "",
           "12 видов: бычий/медвежий × [сформировался: без объёма / сухой откат; пробит: без объёма / сухой откат / высокий объём пробоя / оба фильтра]. Прогноз всегда продолжение импульса, а не знак, подобранный по прибыли.", "",
           "## Точная формула", "",
           "1. Древко: 1–5 свечей, направленное движение от open первой до close последней ≥2 ATR20. ATR берётся до начала древка. Эффективность движения ≥65% суммы true range древка; close в крайних 20% диапазона древка.",
           "2. Откат: 3–12 баров; глубина от close древка 10–50% его движения; благоприятное расширение не больше 10%; полный диапазон флага ≤50% древка; средний true range ≤70% среднего TR древка.",
           "3. Канал: наклон по серединам high/low, параллельные внешние границы по всем теням. Дрейф канала −50%…+5% древка; различие наклонов high/low за флаг ≤15% древка. Это конкретная алгоритмическая модель, не все визуальные флаги.",
           "4. Геометрия фиксируется при первом подходящем формировании. С этого момента отдельный сигнал «сформирован» существует независимо от будущего исхода.",
           "5. Сигнал «пробит»: первое закрытие за направленной границей канала +0,05 исходного ATR. Если первым было закрытие за противоположной границей −0,05 ATR, эпизод не станет успешным задним числом. Дедлайн — 13-й бар после древка. Один активный эпизод на инструмент.",
           "6. Сухой откат: средний объём флага ≤75% среднего объёма древка. Высокий объём пробоя: ≥1,5 медианы объёмов зафиксированного флага. Отсутствующий объём не исключает базовую форму, но не проходит объёмные фильтры.", "",
           "После закрытия сигнального бара условный вход на следующем open. Горизонты 1/3/6 баров; D1 — 1/2/3 торговых бара. Измеряется close в конце горизонта, а также MFE/MAE. Рост после бычьего и падение после медвежьего считаются попаданием; ноль — промах. Никакого входа задним числом внутри свечи пробоя.", "",
           "## Методика и ограничения", "",
           "- 12 правил × 8 TF × 3 горизонта = **288 комбинаций**. Правила и метод выбора сохранены в protocol.json до запуска; используется тот же bridge/flag_patterns.py, что в приложении.",
           "- Все данные уже исторические и ранее просматривались. С 27.08.2026 бары исключены до поиска, кэш не обновлялся. M1/M2 имеют короткую историю: красивые проценты там не подтверждают многолетнюю устойчивость.",
           "- Для каждого TF свои общие для пар календарные границы 50%/20%/15%/15% по доступным общим дням шести длинных историй. USDCAD включён в расчёт, но не сокращает всем остальным историю. Начало не раньше 2010. Исходы через границу периода исключены.",
           "- Выбор только на Train/Validation/Calibration: минимум 40/15/15 случаев, точность >50% и положительное среднее при 2× затратах в каждом периоде. Затем максимум худшей точности. Выбор сохраняется до статистики OldTest. В приложении действуют пользовательское деление Train/Validation/Test и пороги отображения, поэтому числа интерфейса могут отличаться от данного отчёта.",
           "- Одна неперекрывающаяся позиция на пару/комбинацию. Часы 23:00–02:00 исключены из удержания как в программе. Intraday-разрывы истории исключены, D1 допускает выходные/праздничные разрывы до 4 дней.",
           "- Затраты — фиксированный снимок spread+комиссия+slippage 21.08.2026, отдельно стресс ×2. Исторические bid/ask и swap не восстановлены. ATR здесь не R риска и не доходность депозита; стопов нет, долларовый заработок не оценивается.",
           "- 95% интервалы: 4000 повторов по общим календарным месяцам всех пар. Если период содержит мало месяцев, такой интервал сам по себе ненадёжен. Поправка maxT sign-flip: 288 × 2 показателя разработки, общий знак месяца для всех пар/TF. Предполагается симметрия месячных сумм при нулевой гипотезе; более ранние поиски поправкой не покрыты.", "",
           "## Базовая форма: сформированный флаг против подтверждённого пробоя", "",
           "Обзор объединяет бычьи и медвежьи события без объёмных фильтров, горизонт +3 бара (D1 +2). Это описательная сводка, не дополнительный выбранный кандидат. Показан только OldTest.", "",
           "| TF | Сформирован: N | Точность | Пробит: N | Точность | Пробит: net ATR | При 2× затратах |", "|---|---:|---:|---:|---:|---:|---:|"]
    for tf in TIMEFRAMES:
        formed, breakout = overview[tf]["formed"], overview[tf]["breakout"]
        out.append(f"| {tf} | {formed['n']} | {stats.f(formed['hit_pct'])}% | {breakout['n']} | {stats.f(breakout['hit_pct'])}% | {stats.f(breakout['net_atr'], 4)} | {stats.f(breakout['net2_atr'], 4)} |")
    out += ["", "## Выбор по разработке — без пересмотра после OldTest", "",
            "| TF | Выбранный код | OldTest N | Точность | 95% кластерный интервал точности | Среднее net ATR и его 95% интервал | maxT p net2 разработки |", "|---|---|---:|---:|---:|---:|---:|"]
    for tf, key in selected.items():
        if key is None:
            out.append(f"| {tf} | Нет прошедшего кандидата | — | — | — | — | — |")
            continue
        d = diagnostics[key]["OldTest"]
        p = next(r["p_maxT_576"] for r in adjustments if r["variant"] == key and r["endpoint"] == "net2_atr")
        out.append(f"| {tf} | {key} | {d['n']} | {stats.f(d['hit_pct'])}% | {stats.f(d['hit_cluster_lo'])}…{stats.f(d['hit_cluster_hi'])}% | {stats.f(d['net_atr'],4)} [{stats.f(d['net_ci_lo'],4)}…{stats.f(d['net_ci_hi'],4)}] | {stats.f(p,4)} |")
    out += ["", "## Даты разделения", "", "| TF | Train с | Validation с | Calibration с | OldTest с | Конец исключая |", "|---|---|---|---|---|---|"]
    for tf, b in boundaries.items():
        out.append("| " + tf + " | " + " | ".join(stats.iso(t)[:10] for t in b) + " |")
    out += ["", "## Что случилось со сформированными каналами", "",
            "Все доступные старые периоды вместе; это исход геометрии канала, не число прибыльных сделок. Даже пробой по импульсу может затем принести убыток. Pending/gap не считаются выигрышем или проигрышем.", "",
            "| TF | Статус | Количество |", "|---|---|---:|"]
    for row in routes:
        out.append(f"| {row['tf']} | {row['status']} | {row['n']} |")
    out += ["", "## Все комбинации", "", "| Код | Train N / % | Val N / % | Cal N / % | Допуск разработки | OldTest N / % | OldTest net ATR |", "|---|---:|---:|---:|---|---:|---:|"]
    for row in rows:
        key = row["variant"]
        d = diagnostics[key]["OldTest"]
        out.append(f"| {key} | {row['Train_n']} / {stats.f(row['Train_hit_pct'])} | {row['Validation_n']} / {stats.f(row['Validation_hit_pct'])} | {row['Calibration_n']} / {stats.f(row['Calibration_hit_pct'])} | {'да' if row['economic_gate'] else 'нет'} | {d['n']} / {stats.f(d['hit_pct'])} | {stats.f(d['net_atr'],4)} |")
    out += ["", "## Файлы и повторение", "",
            "Результаты: research/flags_v1_2026-09-04/{protocol,selection}.json; development.csv; diagnostics.csv; observations.csv; formation_audit.csv; routes.csv; pair_year.csv; coverage.csv; multiplicity.csv; overview.json. Observations содержит цены входа/выхода, ATR, MFE/MAE; formation_audit сохраняет также неудачные формирования.", "",
            "Запуск: `py research/flag_pattern_study.py --declare`, затем `py research/flag_pattern_study.py`. Объявление нельзя перезаписать. Последующие повторы используют тот же протокол. Для UI-проверки есть экспорт отдельных строк через общий обработчик программы; торговые функции в исследовании не вызываются.", ""]
    return "\n".join(out)


def run(declare: bool):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "protocol.json"
    current = json.loads(json.dumps(protocol()))
    if declare:
        if path.exists():
            raise FileExistsError("Existing declaration must not be overwritten")
        stats.write_json(path, {"declared_utc": datetime.now(timezone.utc).isoformat(), "protocol": current})
        print("Declared 288 fixed combinations, no historical outcomes read")
        return
    if json.loads(path.read_text(encoding="utf-8"))["protocol"] != current:
        raise ValueError("Protocol or detector changed after declaration")
    costs = costs_source.load_costs(Path("research/ic_markets_symbol_costs_2026-08-21.json"))
    cache = Path("x64/Release/data/mt5_cache")
    observations, boundaries, coverage, audit_rows, route_rows = {}, {}, [], [], []
    for tf in TIMEFRAMES:
        series = {s: [b for b in bridge.read_mt5_cache(cache, s, tf) if EARLIEST - 100 * stats.DAY <= int(b["time"]) < CUTOFF] for s in SYMBOLS}
        boundaries[tf] = common_boundaries(series)
        route_counts = {}
        for symbol, bars in series.items():
            forms, audits = flags.detect_flags(bars, bridge.TF_MINUTES[tf])
            coverage.append({"tf": tf, "symbol": symbol, "bars": len(bars), "first": stats.iso(bars[0]["time"]), "last": stats.iso(bars[-1]["time"]),
                             "sha256_filtered_bars": hashlib.sha256(json.dumps(bars, sort_keys=True).encode()).hexdigest(), "formations": len(forms), "cost_bps": costs[symbol]})
            part = observations_for(bars, forms, tf, symbol, boundaries[tf], costs[symbol])
            for key, events in part.items():
                observations.setdefault(key, []).extend(events)
            for record in audits:
                audit_rows.append({"tf": tf, "symbol": symbol, "pole_utc": stats.iso(bars[record['pole_end']]["time"]),
                                   "setup_utc": stats.iso(bars[record["setup_index"]]["time"]) if record["setup_index"] >= 0 else "", **record})
            for record in forms:
                route_counts[record["status"]] = route_counts.get(record["status"], 0) + 1
            print(f"{tf} {symbol}: bars={len(bars)}, formations={len(forms)}, breakouts={sum(f['status']=='breakout' for f in forms)}", flush=True)
        route_rows += [{"tf": tf, "status": status, "n": n} for status, n in sorted(route_counts.items())]
    rows, selected = development(observations)
    stats.write_json(OUT / "selection.json", {"saved_utc": datetime.now(timezone.utc).isoformat(), "selected": selected, "uses_oldtest": False})
    stats.write_csv(OUT / "development.csv", rows)
    print(f"Selected before OldTest statistics: {selected}", flush=True)
    adjustments = multiplicity(observations)
    diagnostics, pair_year, overview = {}, [], {}
    rng = np.random.default_rng(SEED)
    for key, events in observations.items():
        tf = key.split(":")[0]
        b = boundaries[tf]
        diagnostics[key] = {name: stats.describe([e for e in events if e["split"] == split]) for split, name in enumerate(stats.SPLIT_NAMES)}
        old = [e for e in events if e["split"] == 3]
        months = stats.month_axis(stats.iso(b[3])[:7], str(np.datetime64(stats.iso(b[4] - 1)[:7], "M") + 1))
        diagnostics[key]["OldTest"].update(stats.cluster_bootstrap(old, months, rng))
        for period, part in (("Development", [e for e in events if e["split"] < 3]), ("OldTest", old)):
            for field, groups in (("symbol", SYMBOLS), ("year", sorted({e["year"] for e in part}))):
                for group in groups:
                    for excluded in (False, True):
                        subset = [e for e in part if (e[field] == group) != excluded]
                        pair_year.append({"variant": key, "period": period, "field": field, "group": group, "excluded": int(excluded), **stats.describe(subset)})
    for tf in TIMEFRAMES:
        h = 2 if tf == "D1" else 3
        overview[tf] = {stage: stats.describe([e for direction in ("bull", "bear") for e in observations[f"{tf}:flag_{direction}_{stage}_base:h{h}"] if e["split"] == 3]) for stage in ("formed", "breakout")}
    stats.write_json(OUT / "overview.json", overview)
    stats.write_json(OUT / "boundaries.json", boundaries)
    stats.write_csv(OUT / "coverage.csv", coverage)
    stats.write_csv(OUT / "observations.csv", [e for events in observations.values() for e in events])
    stats.write_csv(OUT / "formation_audit.csv", audit_rows)
    stats.write_csv(OUT / "routes.csv", route_rows)
    stats.write_csv(OUT / "multiplicity.csv", adjustments)
    stats.write_csv(OUT / "pair_year.csv", pair_year)
    stats.write_csv(OUT / "diagnostics.csv", [{"variant": key, "period": name, **m} for key, periods in diagnostics.items() for name, m in periods.items()])
    target = Path("reports/flag_pattern_study_2026-09-04.md")
    target.write_text(report(rows, selected, diagnostics, coverage, boundaries, overview, route_rows, adjustments), encoding="utf-8")
    print(f"Complete: {target}, {len(rows)} combinations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declare", action="store_true")
    run(parser.parse_args().declare)
