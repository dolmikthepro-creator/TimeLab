from __future__ import annotations

import argparse
import csv
import math
import sys
from html import escape
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import search_high_accuracy_patterns as search


SPLITS = ((0, "Train"), (1, "Validation"), (2, "Calibration"), (3, "Final Test"))
HOURS = tuple(range(2, 23))


def metric(data: search.EventData, selection: np.ndarray, relation: int = -1) -> dict:
    positions = search.purge_positions(data, selection)
    if not len(positions):
        return {
            "events": 0,
            "wins": 0,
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
        "events": int(len(values)),
        "wins": wins,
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
    hours = np.empty(len(data.r), dtype=np.int16)
    run3_aligned = np.empty(len(data.r), dtype=np.float64)
    close_at_impulse_edge = np.empty(len(data.r), dtype=np.float64)
    for position in range(len(data.r)):
        pair_id = int(data.pair[position])
        index = int(data.signal_index[position])
        arrays = arrays_by_pair[pair_id]
        side = float(data.side[position])
        hours[position] = int(arrays["entry_hour"][index])
        run3_aligned[position] = side * float(arrays["run_move3"][index])
        close_position = float(arrays["close_position"][index])
        close_at_impulse_edge[position] = close_position if side > 0.0 else 1.0 - close_position
    return hours, run3_aligned, close_at_impulse_edge


def rounded(value: object) -> object:
    if isinstance(value, (float, np.floating)):
        return round(float(value), 10)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter=";", fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: rounded(value) for key, value in row.items()} for row in rows])


def normal_survival(z_value: float) -> float:
    return 0.5 * math.erfc(z_value / math.sqrt(2.0))


def difference_test(left: dict, right: dict) -> dict:
    left_n = int(left["events"])
    right_n = int(right["events"])
    if not left_n or not right_n:
        return {"difference_pp": 0.0, "z": 0.0, "one_sided_p": 1.0}
    left_p = int(left["wins"]) / left_n
    right_p = int(right["wins"]) / right_n
    pooled = (int(left["wins"]) + int(right["wins"])) / (left_n + right_n)
    denominator = math.sqrt(max(0.0, pooled * (1.0 - pooled) * (1.0 / left_n + 1.0 / right_n)))
    z_value = (left_p - right_p) / denominator if denominator > 0.0 else 0.0
    return {
        "difference_pp": 100.0 * (left_p - right_p),
        "z": z_value,
        "one_sided_p": normal_survival(z_value),
    }


def fmt_pct(value: float) -> str:
    return f"{value:.2f}%"


def fmt_p(value: float) -> str:
    if value < 0.0001:
        return "<0.0001"
    return f"{value:.4f}"


def cell_color(hit_pct: float) -> str:
    if hit_pct < 45.0:
        return "#fca5a5"
    if hit_pct < 50.0:
        return "#fecaca"
    if hit_pct < 52.0:
        return "#e2e8f0"
    if hit_pct < 55.0:
        return "#dcfce7"
    if hit_pct < 60.0:
        return "#bbf7d0"
    if hit_pct < 65.0:
        return "#86efac"
    if hit_pct < 70.0:
        return "#4ade80"
    return "#16a34a"


def svg_text(x: float, y: float, text: str, **attributes: object) -> str:
    rendered = " ".join(f'{key.replace("_", "-")}="{escape(str(value))}"' for key, value in attributes.items())
    return f'<text x="{x}" y="{y}" {rendered}>{escape(text)}</text>'


def render_svg(
    path: Path,
    rows: list[dict],
    hour22: dict,
    other_final: dict,
    final_rank: int,
    comparison: dict,
) -> None:
    width = 1180
    row_height = 34
    table_y = 300
    height = table_y + row_height * (len(rows) + 1) + 65
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
        '<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-opacity="0.12"/></filter>',
        "</defs>",
        f'<rect width="{width}" height="{height}" fill="#f8fafc"/>',
        svg_text(45, 55, "Контроль времени: одна H1-форма на каждом часу", font_family="Segoe UI, Arial", font_size="27", font_weight="700", fill="#0f172a"),
        svg_text(45, 84, "Не меняем свечи и правила — меняем только час входа, 02:00–22:00 UTC", font_family="Segoe UI, Arial", font_size="15", fill="#475569"),
    ]

    cards = [
        (45, "22:00 · Final Test", f'{hour22["final_test_hit_pct"]:.2f}% · N={hour22["final_test_events"]}', "#14532d"),
        (320, "Место среди 21 часа", f"{final_rank} из {len(rows)}", "#0f172a"),
        (595, "Поправка Holm", f'q = {fmt_p(float(hour22["final_test_holm_p"]))}', "#0f172a"),
        (870, "Все другие часы", f'{other_final["hit_pct"]:.2f}% · N={other_final["events"]}', "#0f172a"),
    ]
    for x_value, label, value, color in cards:
        parts.append(f'<rect x="{x_value}" y="112" width="250" height="88" rx="12" fill="#ffffff" filter="url(#shadow)"/>')
        parts.append(svg_text(x_value + 17, 140, label, font_family="Segoe UI, Arial", font_size="13", fill="#64748b"))
        parts.append(svg_text(x_value + 17, 177, value, font_family="Segoe UI, Arial", font_size="24", font_weight="700", fill=color))

    direction = "+" if comparison["difference_pp"] >= 0.0 else ""
    parts.extend([
        svg_text(45, 232, f'Разница 22:00 против остальных: {direction}{comparison["difference_pp"]:.2f} п.п.; p={fmt_p(comparison["one_sided_p"])}', font_family="Segoe UI, Arial", font_size="15", font_weight="600", fill="#334155"),
        '<rect x="45" y="250" width="17" height="17" rx="3" fill="#fca5a5"/>',
        svg_text(69, 264, "<50%", font_family="Segoe UI, Arial", font_size="12", fill="#475569"),
        '<rect x="130" y="250" width="17" height="17" rx="3" fill="#e2e8f0"/>',
        svg_text(154, 264, "≈50%", font_family="Segoe UI, Arial", font_size="12", fill="#475569"),
        '<rect x="222" y="250" width="17" height="17" rx="3" fill="#86efac"/>',
        svg_text(246, 264, "60–65%", font_family="Segoe UI, Arial", font_size="12", fill="#475569"),
        '<rect x="330" y="250" width="17" height="17" rx="3" fill="#16a34a"/>',
        svg_text(354, 264, "≥70%", font_family="Segoe UI, Arial", font_size="12", fill="#475569"),
        '<rect x="435" y="247" width="19" height="23" rx="3" fill="#fffbeb" stroke="#d97706" stroke-width="2"/>',
        svg_text(463, 264, "выбранный час 22:00", font_family="Segoe UI, Arial", font_size="12", fill="#475569"),
    ])

    columns = [
        (45, 80, "UTC"),
        (130, 205, "Train"),
        (340, 205, "Validation"),
        (550, 205, "Calibration"),
        (760, 205, "FINAL TEST"),
        (970, 165, "Final Holm q"),
    ]
    for x_value, column_width, label in columns:
        parts.append(f'<rect x="{x_value}" y="{table_y}" width="{column_width}" height="30" rx="4" fill="#1e293b"/>')
        parts.append(svg_text(x_value + column_width / 2, table_y + 20, label, text_anchor="middle", font_family="Segoe UI, Arial", font_size="12", font_weight="700", fill="#ffffff"))

    for row_index, row in enumerate(rows):
        y_value = table_y + 34 + row_index * row_height
        selected = int(row["hour_utc"]) == 22
        if selected:
            parts.append(f'<rect x="39" y="{y_value - 2}" width="1102" height="32" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="2"/>')
        parts.append(f'<rect x="45" y="{y_value}" width="80" height="28" rx="4" fill="{("#fef3c7" if selected else "#ffffff")}"/>')
        parts.append(svg_text(85, y_value + 19, f'{int(row["hour_utc"]):02d}:00', text_anchor="middle", font_family="Segoe UI, Arial", font_size="13", font_weight=("700" if selected else "600"), fill="#0f172a"))
        for column_index, prefix in enumerate(("train", "validation", "calibration", "final_test")):
            x_value = 130 + column_index * 210
            hit = float(row[f"{prefix}_hit_pct"])
            events = int(row[f"{prefix}_events"])
            fill = cell_color(hit)
            text_fill = "#ffffff" if hit >= 70.0 else "#0f172a"
            parts.append(f'<rect x="{x_value}" y="{y_value}" width="205" height="28" rx="4" fill="{fill}"/>')
            parts.append(svg_text(x_value + 62, y_value + 19, f"{hit:.1f}%", text_anchor="middle", font_family="Segoe UI, Arial", font_size="13", font_weight="700", fill=text_fill))
            parts.append(svg_text(x_value + 147, y_value + 19, f"N={events}", text_anchor="middle", font_family="Segoe UI, Arial", font_size="11", fill=text_fill))
        q_value = float(row["final_test_holm_p"])
        q_fill = "#dcfce7" if q_value <= 0.05 else "#ffffff"
        parts.append(f'<rect x="970" y="{y_value}" width="165" height="28" rx="4" fill="{q_fill}"/>')
        parts.append(svg_text(1052.5, y_value + 19, fmt_p(q_value), text_anchor="middle", font_family="Segoe UI, Arial", font_size="12", font_weight=("700" if q_value <= 0.05 else "500"), fill="#0f172a"))

    parts.append(svg_text(45, height - 22, "Hit = направление следующей H1-свечи против импульса; N = число независимых событий.", font_family="Segoe UI, Arial", font_size="12", fill="#64748b"))
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def render_report(
    path: Path,
    svg_path: Path,
    csv_path: Path,
    rows: list[dict],
    hour22: dict,
    other_final: dict,
    other_all: dict,
    final_rank: int,
    p_rank: int,
    comparison: dict,
    pair_rows: list[dict],
) -> None:
    final_hit = float(hour22["final_test_hit_pct"])
    final_n = int(hour22["final_test_events"])
    final_low = float(hour22["final_test_wilson_low_pct"])
    final_high = float(hour22["final_test_wilson_high_pct"])
    final_q = float(hour22["final_test_holm_p"])
    if final_q <= 0.05 and comparison["one_sided_p"] <= 0.05:
        verdict = (
            "Час **22:00 UTC действительно выделяется**: результат выше 50% после поправки на 21 час "
            "и выше объединённого результата остальных часов."
        )
    elif final_q <= 0.05:
        verdict = (
            "Результат **22:00 UTC выше случайных 50% после поправки на 21 час**, но его отличие от "
            "всех остальных часов вместе недостаточно убедительно."
        )
    else:
        verdict = (
            "После поправки на перебор 21 часа **22:00 UTC не подтверждён статистически**. "
            "Наблюдаемое преимущество нужно считать гипотезой."
        )

    lines = [
        "# Контрольный тест H1-паттерна по часам",
        "",
        "## Короткий ответ",
        "",
        verdict,
        "",
        (
            f"На отдельном Final Test час **22:00 дал {final_hit:.2f}% ({final_n} случаев)**, "
            f"95% интервал **{final_low:.2f}–{final_high:.2f}%**. Он занял **{final_rank}-е место из "
            f"{len(rows)}** по Hit и {p_rank}-е место по статистической силе. Holm q = "
            f"**{fmt_p(final_q)}**."
        ),
        "",
        f"![Наглядная проверка H1-паттерна по часам]({svg_path.name})",
        "",
        "## Что именно проверено",
        "",
        "Форма сигнала не менялась ни разу:",
        "",
        "1. Не менее двух H1-свечей подряд одного цвета.",
        "2. Суммарный ход последних трёх свечей — не менее 1 ATR20 в направлении серии.",
        "3. Последняя свеча закрылась в крайних 5% своего диапазона по направлению импульса.",
        "4. Прогноз — следующая H1-свеча закроется против импульса.",
        "5. Одно и то же правило проверено отдельно для каждого входа 02:00–22:00 UTC.",
        "",
        "Бары с разрывами истории, выходными и интервалом после 23:00 исключены. Пересекающиеся события удалены. "
        "Для Final Test проверено 21 временное предположение, поэтому односторонние binomial p скорректированы "
        "методом Holm.",
        "",
        "## Все часы — одна таблица",
        "",
        "| UTC | Train Hit/N | Validation Hit/N | Calibration Hit/N | Final Hit/N | Final 95% CI | Holm q | Вся история |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        mark = " **←**" if int(row["hour_utc"]) == 22 else ""
        lines.append(
            f'| {int(row["hour_utc"]):02d}:00{mark} '
            f'| {float(row["train_hit_pct"]):.2f}% / {int(row["train_events"])} '
            f'| {float(row["validation_hit_pct"]):.2f}% / {int(row["validation_events"])} '
            f'| {float(row["calibration_hit_pct"]):.2f}% / {int(row["calibration_events"])} '
            f'| **{float(row["final_test_hit_pct"]):.2f}% / {int(row["final_test_events"])}** '
            f'| {float(row["final_test_wilson_low_pct"]):.2f}–{float(row["final_test_wilson_high_pct"]):.2f}% '
            f'| {fmt_p(float(row["final_test_holm_p"]))} '
            f'| {float(row["all_hit_pct"]):.2f}% / {int(row["all_events"])} |'
        )

    lines.extend([
        "",
        "## Прямое сравнение 22:00 с другими часами",
        "",
        f'- 22:00 Final Test: **{final_hit:.2f}%**, N={final_n}.',
        f'- Все остальные часы вместе, Final Test: **{float(other_final["hit_pct"]):.2f}%**, N={int(other_final["events"])}.',
        f'- Разница: **{comparison["difference_pp"]:+.2f} процентного пункта**; односторонний тест разницы p={fmt_p(comparison["one_sided_p"])}.',
        f'- Все остальные часы вместе, вся история: {float(other_all["hit_pct"]):.2f}%, N={int(other_all["events"])}.',
        "",
        "## Проверка по мажорам в Final Test для 22:00",
        "",
        "| Пара | N | Hit | 95% CI | Mean R |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in pair_rows:
        lines.append(
            f'| {row["symbol"]} | {int(row["events"])} | {float(row["hit_pct"]):.2f}% '
            f'| {float(row["wilson_low_pct"]):.2f}–{float(row["wilson_high_pct"]):.2f}% '
            f'| {float(row["mean_r"]):.4f} |'
        )

    lines.extend([
        "",
        "## Чёткий вывод",
        "",
        "- Этот тест отвечает на вопрос **«особенный ли именно час 22:00?»**, а не подбирает новый паттерн.",
        f'- Наблюдаемая точность 22:00 — **{final_hit:.2f}%**, а не 70%. Нижняя граница 95% интервала — {final_low:.2f}%.',
        "- Поэтому режим может показывать этот сигнал как исследовательский H1-паттерн, но нельзя обещать точное движение или гарантированное направление.",
        "- Поскольку форма и час уже были найдены раньше, этот повторный анализ не создаёт новый независимый тест. Следующая по-настоящему новая проверка — только на будущих данных после 2026-08-27 без изменения условий.",
        "",
        f"Полные числа: [{csv_path.name}](../research/{csv_path.name})",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root).resolve()
    csv_path = Path(args.output_csv).resolve()
    svg_path = Path(args.svg).resolve()
    report_path = Path(args.report).resolve()

    series, coverage = search.load_timeframe_series(cache_root, "H1")
    if len(series) != len(search.CORE_MAJORS):
        loaded = {symbol for _, symbol, _ in series}
        missing = [symbol for symbol in search.CORE_MAJORS if symbol not in loaded]
        raise RuntimeError(f"H1 cache is incomplete; missing: {', '.join(missing)}")
    anchor = next(item for item in search.ANCHORS if item.key == "same_color_run")
    data = search.build_event_data(series, "H1", anchor, 1)
    if data is None:
        raise RuntimeError("No H1 events were built")

    hours, run3, close_edge = event_metadata(data, series)
    shape = (run3 >= 1.0) & (close_edge >= 0.95)
    rows: list[dict] = []
    for hour in HOURS:
        hour_mask = shape & (hours == hour)
        row: dict = {"hour_utc": hour}
        for split_id, split_name in SPLITS:
            prefix = split_name.lower().replace(" ", "_")
            result = metric(data, hour_mask & (data.split == split_id))
            for key, value in result.items():
                row[f"{prefix}_{key}"] = value
        all_result = metric(data, hour_mask)
        for key, value in all_result.items():
            row[f"all_{key}"] = value
        rows.append(row)

    search.holm_adjust(rows, "final_test_p_hit", "final_test_holm_p")
    rows.sort(key=lambda item: int(item["hour_utc"]))
    hour22 = next(row for row in rows if int(row["hour_utc"]) == 22)

    final_by_hit = sorted(rows, key=lambda item: (float(item["final_test_hit_pct"]), int(item["final_test_events"])), reverse=True)
    final_by_p = sorted(rows, key=lambda item: float(item["final_test_p_hit"]))
    final_rank = final_by_hit.index(hour22) + 1
    p_rank = final_by_p.index(hour22) + 1

    final_selection = shape & (hours == 22) & (data.split == 3)
    other_final_selection = shape & (hours != 22) & (data.split == 3)
    other_all_selection = shape & (hours != 22)
    hour22_final = metric(data, final_selection)
    other_final = metric(data, other_final_selection)
    other_all = metric(data, other_all_selection)
    comparison = difference_test(hour22_final, other_final)

    symbols = {pair_id: symbol for pair_id, symbol, _ in series}
    pair_rows: list[dict] = []
    for pair_id, symbol in symbols.items():
        result = metric(data, final_selection & (data.pair == pair_id))
        pair_rows.append({"symbol": symbol, **result})

    write_csv(csv_path, rows)
    render_svg(svg_path, rows, hour22, other_final, final_rank, comparison)
    render_report(
        report_path,
        svg_path,
        csv_path,
        rows,
        hour22,
        other_final,
        other_all,
        final_rank,
        p_rank,
        comparison,
        pair_rows,
    )
    print(f"Loaded H1 coverage rows: {len(coverage)}")
    print(
        "HOUR22 "
        f"Final={hour22['final_test_hit_pct']:.4f}% N={hour22['final_test_events']} "
        f"CI={hour22['final_test_wilson_low_pct']:.4f}-{hour22['final_test_wilson_high_pct']:.4f}% "
        f"Holm={hour22['final_test_holm_p']} rank={final_rank}/{len(rows)}"
    )
    print(
        "OTHERS "
        f"Final={other_final['hit_pct']:.4f}% N={other_final['events']} "
        f"difference={comparison['difference_pp']:+.4f}pp p={comparison['one_sided_p']:.8f}"
    )
    print(f"CSV {csv_path}")
    print(f"SVG {svg_path}")
    print(f"REPORT {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Placebo test of the frozen H1 shape at every liquid entry hour")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--svg", required=True)
    parser.add_argument("--report", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
