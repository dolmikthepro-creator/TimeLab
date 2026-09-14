from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge
from research import search_high_accuracy_patterns as search
from research import tick_recheck_weekday as tick_source


SPLIT_NAMES = {0: "Train", 1: "Validation", 2: "Calibration", 3: "Final Test"}
RECHECK_STATUSES = {"STRONG", "PROMISING", "RARE_HIGH_HIT"}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("empty\n", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def basic_metric(data: search.EventData, selection: np.ndarray, relation: int) -> dict:
    positions = search.purge_positions(data, selection)
    if not len(positions):
        return {
            "events": 0,
            "hit_pct": 0.0,
            "mean_r": 0.0,
            "wilson_low_pct": 0.0,
            "wilson_high_pct": 0.0,
            "p_hit": 1.0,
        }
    values = relation * data.r[positions].astype(np.float64)
    wins = int(np.count_nonzero(values > 0.0))
    low, high = search.wilson_interval(wins, len(values))
    return {
        "events": len(values),
        "hit_pct": 100.0 * wins / len(values),
        "mean_r": float(np.mean(values)),
        "wilson_low_pct": 100.0 * low,
        "wilson_high_pct": 100.0 * high,
        "p_hit": search.binomial_p_above_half(wins, len(values)),
    }


def event_metadata(
    data: search.EventData,
    series: list[tuple[int, str, dict]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays_by_pair = {pair_id: arrays for pair_id, _, arrays in series}
    times = np.empty(len(data.r), dtype=np.int64)
    hours = np.empty(len(data.r), dtype=np.int16)
    run3_aligned = np.empty(len(data.r), dtype=np.float64)
    side_close = np.empty(len(data.r), dtype=np.float64)
    for position in range(len(data.r)):
        pair_id = int(data.pair[position])
        index = int(data.signal_index[position])
        arrays = arrays_by_pair[pair_id]
        side = float(data.side[position])
        times[position] = int(arrays["time"][index + 1])
        hours[position] = int(arrays["entry_hour"][index])
        run3_aligned[position] = side * float(arrays["run_move3"][index])
        close_position = float(arrays["close_position"][index])
        side_close[position] = close_position if side > 0.0 else 1.0 - close_position
    return times, hours, np.column_stack((run3_aligned, side_close))


def candidate_breakdowns(
    cache_root: Path,
    candidates: list[dict],
) -> tuple[list[dict], list[dict], list[dict], dict[str, tuple[search.EventData, list]]]:
    pair_rows: list[dict] = []
    side_rows: list[dict] = []
    year_rows: list[dict] = []
    cached: dict[str, tuple[list, dict]] = {}
    reconstructed: dict[str, tuple[search.EventData, list]] = {}
    anchors = {anchor.key: anchor for anchor in search.ANCHORS}
    for candidate in candidates:
        timeframe = str(candidate["timeframe"])
        if timeframe not in cached:
            series, _ = search.load_timeframe_series(cache_root, timeframe)
            cached[timeframe] = (series, {pair_id: symbol for pair_id, symbol, _ in series})
        series, symbols = cached[timeframe]
        data = search.build_event_data(
            series,
            timeframe,
            anchors[str(candidate["anchor"])],
            int(candidate["horizon_bars"]),
        )
        if data is None:
            continue
        keys = tuple(key for key in str(candidate["condition_keys"]).split("|") if key)
        base_mask = search.mask_for_conditions(data, keys)
        relation = 1 if candidate["relation"] == "CONTINUATION" else -1
        reconstructed[str(candidate["candidate_id"])] = (data, series)
        times, _, _ = event_metadata(data, series)

        for split_id, split_name in SPLIT_NAMES.items():
            split_mask = base_mask & (data.split == split_id)
            for pair_id, symbol in symbols.items():
                result = basic_metric(data, split_mask & (data.pair == pair_id), relation)
                pair_rows.append({
                    "candidate_id": candidate["candidate_id"],
                    "status": candidate["status"],
                    "timeframe": timeframe,
                    "split": split_name,
                    "symbol": symbol,
                    **{key: round(float(value), 8) if isinstance(value, float) else value for key, value in result.items()},
                })

            for predicted_side, side_name in ((1, "UP"), (-1, "DOWN")):
                side_mask = relation * data.side == predicted_side
                result = basic_metric(data, split_mask & side_mask, relation)
                side_rows.append({
                    "candidate_id": candidate["candidate_id"],
                    "status": candidate["status"],
                    "timeframe": timeframe,
                    "split": split_name,
                    "predicted_side": side_name,
                    **{key: round(float(value), 8) if isinstance(value, float) else value for key, value in result.items()},
                })

        years = np.asarray([
            datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc).year for value in times
        ], dtype=np.int16)
        for year in np.unique(years[base_mask]):
            result = basic_metric(data, base_mask & (years == year), relation)
            if result["events"]:
                year_rows.append({
                    "candidate_id": candidate["candidate_id"],
                    "status": candidate["status"],
                    "timeframe": timeframe,
                    "year": int(year),
                    **{key: round(float(value), 8) if isinstance(value, float) else value for key, value in result.items()},
                })
    return pair_rows, side_rows, year_rows, reconstructed


def h1_sensitivity(
    data: search.EventData,
    series: list[tuple[int, str, dict]],
) -> list[dict]:
    _, hours, custom = event_metadata(data, series)
    run3 = custom[:, 0]
    close_edge = custom[:, 1]
    variants = [
        ("base_hour22", "Серия ≥2, вход 22:00 UTC", hours == 22),
        ("run075_close90", "+ движение 3 баров ≥0,75 ATR; close ≥90%", (hours == 22) & (run3 >= 0.75) & (close_edge >= 0.90)),
        ("run100_close85", "+ движение ≥1 ATR; close ≥85%", (hours == 22) & (run3 >= 1.00) & (close_edge >= 0.85)),
        ("run100_close90", "+ движение ≥1 ATR; close ≥90%", (hours == 22) & (run3 >= 1.00) & (close_edge >= 0.90)),
        ("run100_close95_frozen", "+ движение ≥1 ATR; close ≥95% (замороженный)", (hours == 22) & (run3 >= 1.00) & (close_edge >= 0.95)),
        ("run125_close95", "+ движение ≥1,25 ATR; close ≥95%", (hours == 22) & (run3 >= 1.25) & (close_edge >= 0.95)),
        ("run150_close95", "+ движение ≥1,5 ATR; close ≥95%", (hours == 22) & (run3 >= 1.50) & (close_edge >= 0.95)),
        ("hour20_frozen_shape", "Та же форма, но вход 20:00", (hours == 20) & (run3 >= 1.00) & (close_edge >= 0.95)),
        ("hour21_frozen_shape", "Та же форма, но вход 21:00", (hours == 21) & (run3 >= 1.00) & (close_edge >= 0.95)),
        ("hour20_22_frozen_shape", "Та же форма, вход 20:00–22:00", (hours >= 20) & (hours <= 22) & (run3 >= 1.00) & (close_edge >= 0.95)),
    ]
    rows: list[dict] = []
    for key, label, mask in variants:
        row = {"variant": key, "label": label}
        for split_id, split_name in SPLIT_NAMES.items():
            result = basic_metric(data, mask & (data.split == split_id), -1)
            prefix = split_name.lower().replace(" ", "_")
            for field, value in result.items():
                row[f"{prefix}_{field}"] = round(float(value), 8) if isinstance(value, float) else value
        rows.append(row)
    return rows


def tick_h1_worker(payload: tuple[str, str, str, str]) -> dict:
    tick_root_text, symbol, start, end = payload
    files = tick_source.indexed_files(Path(tick_root_text), symbol, start, end)
    if not files:
        return {"symbol": symbol, "files": 0, "bars": 0, "events": 0}
    bars = tick_source.hourly_bid_bars(files)
    arrays = search.enrich_arrays(bars, "H1")
    mask, side = search.anchor_mask_and_side(
        arrays, next(anchor for anchor in search.ANCHORS if anchor.key == "same_color_run")
    )
    close_position = arrays["close_position"]
    side_close = np.where(side > 0, close_position, 1.0 - close_position)
    aligned_run3 = side * arrays["run_move3"]
    mask &= (
        (aligned_run3 >= 1.0)
        & (side_close >= 0.95)
        & (arrays["entry_hour"] == 22)
    )
    indices = np.flatnonzero(mask)
    indices = indices[indices + 1 < len(arrays["time"])]
    exact = arrays["time"][indices + 1] - arrays["time"][indices] == 3_600_000
    indices = indices[exact]
    selected: list[int] = []
    last_exit = -1
    for raw_index in indices:
        index = int(raw_index)
        if index + 1 <= last_exit:
            continue
        selected.append(index)
        last_exit = index + 1
    indices = np.asarray(selected, dtype=np.int64)
    predicted = -side[indices].astype(np.int8)
    atr = arrays["atr"][indices]
    bid_move = predicted * (arrays["close"][indices + 1] - arrays["open"][indices + 1])
    bid_r = np.divide(bid_move, atr, out=np.full(len(indices), np.nan), where=atr > 0.0)

    by_day: dict[str, list[int]] = defaultdict(list)
    for row, index in enumerate(indices):
        day = datetime.fromtimestamp(int(arrays["time"][index + 1]) / 1000.0, tz=timezone.utc).date().isoformat()
        by_day[day].append(row)
    files_by_day = dict(files)
    executable_hits: list[bool] = []
    midpoint_hits: list[bool] = []
    spreads: list[float] = []
    exact_rows: list[dict] = []
    for day, event_rows in by_day.items():
        path = files_by_day.get(day)
        if path is None:
            continue
        times, bids, asks = tick_source.read_ticks(path)
        for event_row in event_rows:
            index = int(indices[event_row])
            entry_ms = int(arrays["time"][index + 1])
            exit_ms = entry_ms + 3_600_000
            entry_tick = int(np.searchsorted(times, entry_ms, side="left"))
            exit_tick = int(np.searchsorted(times, exit_ms, side="left")) - 1
            if entry_tick < 0 or exit_tick <= entry_tick or entry_tick >= len(times) or exit_tick >= len(times):
                continue
            trade_side = int(predicted[event_row])
            entry_mid = (float(bids[entry_tick]) + float(asks[entry_tick])) * 0.5
            exit_mid = (float(bids[exit_tick]) + float(asks[exit_tick])) * 0.5
            midpoint_hit = trade_side * (exit_mid - entry_mid) > 0.0
            if trade_side > 0:
                executable_hit = float(bids[exit_tick]) > float(asks[entry_tick])
            else:
                executable_hit = float(asks[exit_tick]) < float(bids[entry_tick])
            spread_bps = (float(asks[entry_tick]) - float(bids[entry_tick])) / entry_mid * 10_000.0
            executable_hits.append(executable_hit)
            midpoint_hits.append(midpoint_hit)
            spreads.append(spread_bps)
            exact_rows.append({
                "symbol": symbol,
                "day": day,
                "entry_time_ms": entry_ms,
                "predicted_side": "UP" if trade_side > 0 else "DOWN",
                "bid_bar_r": float(bid_r[event_row]),
                "midpoint_hit": int(midpoint_hit),
                "executable_hit": int(executable_hit),
                "entry_spread_bps": spread_bps,
            })
    finite_r = bid_r[np.isfinite(bid_r)]
    return {
        "symbol": symbol,
        "files": len(files),
        "bars": len(bars),
        "events": len(indices),
        "bid_bar_hit_pct": 100.0 * float(np.mean(finite_r > 0.0)) if len(finite_r) else 0.0,
        "bid_bar_mean_r": float(np.mean(finite_r)) if len(finite_r) else 0.0,
        "exact_events": len(executable_hits),
        "midpoint_hit_pct": 100.0 * float(np.mean(midpoint_hits)) if midpoint_hits else 0.0,
        "executable_hit_pct": 100.0 * float(np.mean(executable_hits)) if executable_hits else 0.0,
        "median_entry_spread_bps": float(np.median(spreads)) if spreads else 0.0,
        "event_rows": exact_rows,
    }


def fmt(value: object, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def generate_report(
    path: Path,
    candidates: list[dict],
    pair_rows: list[dict],
    side_rows: list[dict],
    year_rows: list[dict],
    sensitivity_rows: list[dict],
    tick_rows: list[dict],
    tick_start: str,
    tick_end: str,
) -> None:
    main = next(row for row in candidates if row["status"] == "STRONG")
    main_id = str(main["candidate_id"])
    final_pairs = [row for row in pair_rows if row["candidate_id"] == main_id and row["split"] == "Final Test"]
    main_sides = [row for row in side_rows if row["candidate_id"] == main_id]
    main_years = [row for row in year_rows if row["candidate_id"] == main_id]
    total_tick_events = sum(int(row.get("exact_events", 0)) for row in tick_rows)
    tick_wins_mid = sum(round(float(row.get("midpoint_hit_pct", 0.0)) * int(row.get("exact_events", 0)) / 100.0) for row in tick_rows)
    tick_wins_exec = sum(round(float(row.get("executable_hit_pct", 0.0)) * int(row.get("exact_events", 0)) / 100.0) for row in tick_rows)
    pooled_mid = 100.0 * tick_wins_mid / total_tick_events if total_tick_events else 0.0
    pooled_exec = 100.0 * tick_wins_exec / total_tick_events if total_tick_events else 0.0

    lines = [
        "# Повторная проверка лучших кандидатов 70%-поиска",
        "",
        "## Чёткий итог",
        "",
        "После удаления 23:00–02:00 UTC и разрывов истории ни один крупный паттерн не удержал 70%.",
        "",
        f"Лучший достаточно большой результат — **{fmt(main['test_hit_pct'])}% на {main['test_events']} Final Test-событиях**. Это H1-разворот последнего ликвидного часа, а не 70%-паттерн. Его 95% интервал: {fmt(main['test_wilson_low_pct'])}–{fmt(main['test_wilson_high_pct'])}%.",
        "",
        "## Точная формула H1",
        "",
        "1. Сигнальная H1-свеча закрывается в 22:00 UTC; прогноз относится к бару 22:00–23:00 UTC.",
        "2. Минимум две последние свечи одного цвета; совокупный ход последних трёх свечей не меньше 1 ATR20 в их направлении.",
        "3. Сигнальная свеча закрылась в последних 5% собственного диапазона по направлению импульса.",
        "4. Прогноз: следующий H1-бар закроется **против импульса**.",
        "",
        "Это паттерн истощения перед ежедневным неликвидным интервалом. Вход рассматривается на открытии 22:00; бары после 23:00 в расчёт не входят.",
        "",
        "## H1 по мажорам — Final Test",
        "",
        "| Пара | N | Hit | Mean R | 95% Hit CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in final_pairs:
        if int(row["events"]) == 0:
            continue
        lines.append(
            f"| {row['symbol']} | {row['events']} | {fmt(row['hit_pct'])}% | {fmt(row['mean_r'], 4)} | {fmt(row['wilson_low_pct'])}–{fmt(row['wilson_high_pct'])}% |"
        )

    lines.extend([
        "",
        "## H1 по направлению и выборкам",
        "",
        "| Выборка | Прогноз | N | Hit | Mean R |",
        "|---|---|---:|---:|---:|",
    ])
    for row in main_sides:
        if int(row["events"]) == 0:
            continue
        lines.append(
            f"| {row['split']} | {'рост' if row['predicted_side'] == 'UP' else 'падение'} | {row['events']} | {fmt(row['hit_pct'])}% | {fmt(row['mean_r'], 4)} |"
        )

    lines.extend([
        "",
        "## Соседние пороги H1",
        "",
        "Эта таблица — проверка чувствительности после выбора формулы, не новый отбор паттерна.",
        "",
        "| Вариант | Train | Validation | Calibration | Final Test | Test N |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in sensitivity_rows:
        lines.append(
            f"| {row['label']} | {fmt(row['train_hit_pct'])}% | {fmt(row['validation_hit_pct'])}% | "
            f"{fmt(row['calibration_hit_pct'])}% | {fmt(row['final_test_hit_pct'])}% | {row['final_test_events']} |"
        )

    lines.extend([
        "",
        "## Независимая пересборка H1 из bid/ask-тиков",
        "",
        f"Период: {tick_start}..{tick_end}. H1-бары заново собраны из read-only parquet-тиков; для исполнимого Hit покупка считается от ask к bid, продажа — от bid к ask.",
        "",
        "| Пара | Файлов | Сигналов | Hit bid-бар | Hit midpoint | Hit после спреда | Median spread bps |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in tick_rows:
        lines.append(
            f"| {row['symbol']} | {row.get('files', 0)} | {row.get('exact_events', 0)} | "
            f"{fmt(row.get('bid_bar_hit_pct', 0.0))}% | {fmt(row.get('midpoint_hit_pct', 0.0))}% | "
            f"{fmt(row.get('executable_hit_pct', 0.0))}% | {fmt(row.get('median_entry_spread_bps', 0.0), 3)} |"
        )
    lines.extend([
        "",
        f"Итого по тикам: N={total_tick_events}, midpoint Hit={fmt(pooled_mid)}%, Hit после фактического bid/ask={fmt(pooled_exec)}%.",
        "",
        "## Результаты по календарным годам H1",
        "",
        "| Год | N | Hit | Mean R |",
        "|---:|---:|---:|---:|",
    ])
    for row in main_years:
        lines.append(f"| {row['year']} | {row['events']} | {fmt(row['hit_pct'])}% | {fmt(row['mean_r'], 4)} |")

    lines.extend([
        "",
        "## Редкий D1-кандидат",
        "",
        "D1 дал 73,47% на Final Test, но всего N=49 и только четыре пары имели достаточное число событий. Формула: диапазон ≥0,75 ATR и тело ≥25% диапазона; тело ≥1,5 ATR; хвост по направлению ≤20%; закрытие находится в крайних 20% 100-дневного диапазона; прогноз — продолжение через два дня.",
        "",
        "Его нельзя называть подтверждённым 70%-паттерном: нижняя 95% граница Hit равна 59,74%, а выборка меньше заранее установленного минимума 100.",
        "",
        "## Вывод",
        "",
        "- Надёжная цель 70% не достигнута.",
        "- H1-паттерн последнего ликвидного часа — лучший новый кандидат для наблюдения, ориентир исторической точности около 62–64%, не гарантия.",
        "- D1-продолжение после экстремальной свечи выглядит интересно, но пока слишком редко.",
        "- Любые 80–90%, появлявшиеся до фильтра ликвидности, были артефактом 23:00–02:00 UTC и в программу не добавляются.",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    final_rows = read_csv(Path(args.final_csv))
    candidates = [row for row in final_rows if row.get("status") in RECHECK_STATUSES]
    pair_rows, side_rows, year_rows, reconstructed = candidate_breakdowns(Path(args.cache_root), candidates)
    main = next(row for row in candidates if row["status"] == "STRONG")
    main_data, main_series = reconstructed[str(main["candidate_id"])]
    sensitivity_rows = h1_sensitivity(main_data, main_series)

    work = [
        (args.tick_root, symbol, args.tick_start, args.tick_end)
        for symbol in search.CORE_MAJORS
    ]
    tick_rows: list[dict] = []
    tick_events: list[dict] = []
    workers = max(1, min(int(args.workers), len(work)))
    if workers == 1:
        results = [tick_h1_worker(item) for item in work]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(tick_h1_worker, item): item[1] for item in work}
            for future in as_completed(futures):
                symbol = futures[future]
                result = future.result()
                results.append(result)
                print(f"TICKS {symbol}: {result.get('exact_events', 0)} events", flush=True)
    for result in results:
        tick_events.extend(result.pop("event_rows", []))
        tick_rows.append(result)
    tick_rows.sort(key=lambda row: search.CORE_MAJORS.index(str(row["symbol"])))

    prefix = Path(args.output_prefix)
    write_csv(prefix.with_name(f"{prefix.name}_pairs.csv"), pair_rows)
    write_csv(prefix.with_name(f"{prefix.name}_sides.csv"), side_rows)
    write_csv(prefix.with_name(f"{prefix.name}_years.csv"), year_rows)
    write_csv(prefix.with_name(f"{prefix.name}_sensitivity.csv"), sensitivity_rows)
    write_csv(prefix.with_name(f"{prefix.name}_tick_summary.csv"), tick_rows)
    write_csv(prefix.with_name(f"{prefix.name}_tick_events.csv"), tick_events)
    generate_report(
        Path(args.report),
        candidates,
        pair_rows,
        side_rows,
        year_rows,
        sensitivity_rows,
        tick_rows,
        args.tick_start,
        args.tick_end,
    )
    print(f"REPORT {Path(args.report).resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness and tick recheck for high-accuracy patterns")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--final-csv", required=True)
    parser.add_argument("--tick-root", required=True)
    parser.add_argument("--tick-start", default="2026-04-01")
    parser.add_argument("--tick-end", default="2026-08-21")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
