from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import frozen_sweep_forward_monitor as monitor
from research import search_high_accuracy_patterns as search
from research import spike_retrace_strategy_test as base


PRIMARY_HORIZONS = (24, 48)
DEVELOPMENT_SPLITS = (0, 1, 2)
NEIGHBOR_VARIANTS = (
    "atrtrend_upper_sweep",
    "trend_upper_sweep",
    "atr120_trend_0_2",
    "atr120_trend_0_1_5",
    "atr110_trend_0_2",
)


def read_semicolon_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream, delimiter=";")]


def rows_for(rows: list[dict], variant: str, split: int, horizon: int) -> list[dict]:
    return [
        row for row in rows
        if row.get("variant") == variant
        and int(float(row.get("split", -1))) == split
        and int(float(row.get("horizon", 0))) == horizon
    ]


def numeric(rows: list[dict], field: str) -> np.ndarray:
    return np.asarray([float(row[field]) for row in rows], dtype=np.float64)


def trimmed_mean(values: np.ndarray, fraction: float = 0.05) -> float:
    if len(values) == 0:
        return 0.0
    ordered = np.sort(values)
    cut = int(math.floor(len(ordered) * fraction))
    selected = ordered[cut:len(ordered) - cut] if cut and len(ordered) > 2 * cut else ordered
    return float(np.mean(selected))


def equal_group_mean(rows: list[dict], field: str, group_field: str) -> float:
    groups = sorted({str(row[group_field]) for row in rows})
    means = [
        float(np.mean([float(row[field]) for row in rows if str(row[group_field]) == group]))
        for group in groups
    ]
    return float(np.mean(means)) if means else 0.0


def robust_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {
            "events": 0, "hit_pct": 0.0, "mean_net_atr": 0.0,
            "mean_double_cost_atr": 0.0, "median_net_atr": 0.0,
            "clip1_mean_atr": 0.0, "clip2_mean_atr": 0.0,
            "trim5_mean_atr": 0.0, "remove_best_mean_atr": 0.0,
            "equal_pair_mean_atr": 0.0, "equal_month_mean_atr": 0.0,
        }
    close = numeric(rows, "close_atr")
    net = numeric(rows, "net_atr")
    double = numeric(rows, "double_cost_atr")
    without_best = np.delete(net, int(np.argmax(net))) if len(net) > 1 else np.asarray([], dtype=np.float64)
    return {
        "events": len(rows),
        "hit_pct": 100.0 * float(np.count_nonzero(close > 0.0)) / len(close),
        "mean_net_atr": float(np.mean(net)),
        "mean_double_cost_atr": float(np.mean(double)),
        "median_net_atr": float(np.median(net)),
        "clip1_mean_atr": float(np.mean(np.clip(net, -1.0, 1.0))),
        "clip2_mean_atr": float(np.mean(np.clip(net, -2.0, 2.0))),
        "trim5_mean_atr": trimmed_mean(net),
        "remove_best_mean_atr": float(np.mean(without_best)) if len(without_best) else 0.0,
        "equal_pair_mean_atr": equal_group_mean(rows, "net_atr", "symbol"),
        "equal_month_mean_atr": equal_group_mean(
            [{**row, "month": str(row["signal_date"])[:7]} for row in rows], "net_atr", "month"
        ),
    }


def split_horizon_rows(rows: list[dict], variants: tuple[str, ...]) -> list[dict]:
    result: list[dict] = []
    for variant in variants:
        for split in (*DEVELOPMENT_SPLITS, 3):
            for horizon in PRIMARY_HORIZONS:
                selected = rows_for(rows, variant, split, horizon)
                result.append({"variant": variant, "split": split, "horizon": horizon, **robust_metrics(selected)})
    return result


def variant_floors(details: list[dict], variants: tuple[str, ...]) -> list[dict]:
    result: list[dict] = []
    metric_fields = (
        "mean_net_atr", "mean_double_cost_atr", "median_net_atr",
        "clip1_mean_atr", "clip2_mean_atr", "trim5_mean_atr",
        "remove_best_mean_atr", "equal_pair_mean_atr", "equal_month_mean_atr",
    )
    for variant in variants:
        development = [row for row in details if row["variant"] == variant and int(row["split"]) < 3]
        item = {"variant": variant}
        for field in metric_fields:
            item[f"floor_{field}"] = min(float(row[field]) for row in development)
        item["outlier_robust"] = int(
            item["floor_clip1_mean_atr"] > 0.0
            and item["floor_remove_best_mean_atr"] > 0.0
            and item["floor_equal_pair_mean_atr"] > 0.0
        )
        result.append(item)
    return result


def yearly_rows(rows: list[dict], variant: str, horizon: int = 24) -> list[dict]:
    selected = [
        row for row in rows
        if row.get("variant") == variant and int(float(row.get("horizon", 0))) == horizon
    ]
    result: list[dict] = []
    years = sorted({str(row["signal_date"])[:4] for row in selected})
    for year in years:
        group = [row for row in selected if str(row["signal_date"]).startswith(year)]
        split = int(float(group[0]["split"]))
        result.append({"year": year, "split": split, **robust_metrics(group)})
    return result


def leave_one_year_out(rows: list[dict], variant: str) -> list[dict]:
    development = [row for row in rows if row.get("variant") == variant and int(float(row.get("split", -1))) < 3]
    years = sorted({str(row["signal_date"])[:4] for row in development})
    result: list[dict] = []
    for omitted in years:
        retained = [row for row in development if not str(row["signal_date"]).startswith(omitted)]
        metrics = [
            robust_metrics(rows_for(retained, variant, split, horizon))
            for split in DEVELOPMENT_SPLITS for horizon in PRIMARY_HORIZONS
        ]
        result.append({
            "omitted_year": omitted,
            "minimum_n": min(int(item["events"]) for item in metrics),
            "floor_net_atr": min(float(item["mean_net_atr"]) for item in metrics),
            "floor_double_cost_atr": min(float(item["mean_double_cost_atr"]) for item in metrics),
            "floor_clip1_atr": min(float(item["clip1_mean_atr"]) for item in metrics),
            "floor_remove_best_atr": min(float(item["remove_best_mean_atr"]) for item in metrics),
        })
    return result


def final_leave_one_pair_out(rows: list[dict], variant: str, horizon: int = 24) -> list[dict]:
    final = rows_for(rows, variant, 3, horizon)
    result: list[dict] = []
    for symbol in search.CORE_MAJORS:
        selected = [row for row in final if row["symbol"] != symbol]
        result.append({"omitted_pair": symbol, **robust_metrics(selected)})
    return result


def top_events(rows: list[dict], variant: str, horizon: int = 24, limit: int = 15) -> list[dict]:
    selected = [
        row for row in rows
        if row.get("variant") == variant and int(float(row.get("horizon", 0))) == horizon
    ]
    ordered = sorted(selected, key=lambda row: abs(float(row["net_atr"])), reverse=True)[:limit]
    return [{
        "signal_date": row["signal_date"], "symbol": row["symbol"], "split": row["split"],
        "net_atr": float(row["net_atr"]), "close_atr": float(row["close_atr"]),
        "mfe_atr": float(row["mfe_atr"]), "mae_atr": float(row["mae_atr"]),
    } for row in ordered]


def monthly_signflip_max_floor(
    rows: list[dict],
    variants_table: list[dict],
    observed_floor: float,
    iterations: int = 10000,
    seed: int = 20_260_903,
) -> dict:
    eligible_names = []
    for variant in variants_table:
        name = str(variant["variant"])
        counts = [
            len(rows_for(rows, name, split, horizon))
            for split in DEVELOPMENT_SPLITS for horizon in PRIMARY_HORIZONS
        ]
        if counts[0] >= 100 and counts[2] >= 35 and counts[4] >= 25 and min(counts) > 0:
            eligible_names.append(name)
    months = sorted({str(row["signal_date"])[:7] for row in rows if int(float(row.get("split", -1))) < 3})
    month_index = {month: index for index, month in enumerate(months)}
    groups: list[tuple[str, int, int, np.ndarray, float, int]] = []
    for name in eligible_names:
        for split in DEVELOPMENT_SPLITS:
            for horizon in PRIMARY_HORIZONS:
                selected = rows_for(rows, name, split, horizon)
                gross_by_month = np.zeros(len(months), dtype=np.float64)
                total_double_cost = 0.0
                for row in selected:
                    month = str(row["signal_date"])[:7]
                    gross_by_month[month_index[month]] += float(row["close_atr"])
                    cost = float(row["close_atr"]) - float(row["net_atr"])
                    total_double_cost += 2.0 * cost
                groups.append((name, split, horizon, gross_by_month, total_double_cost, len(selected)))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(iterations, len(months)), replace=True)
    gross_matrix = np.stack([group[3] for group in groups], axis=1)
    counts = np.asarray([group[5] for group in groups], dtype=np.float64)
    costs = np.asarray([group[4] for group in groups], dtype=np.float64)
    simulated_means = (signs @ gross_matrix - costs) / counts
    floors = []
    offset = 0
    for _name in eligible_names:
        floors.append(np.min(simulated_means[:, offset:offset + 6], axis=1))
        offset += 6
    max_floor = np.max(np.stack(floors, axis=1), axis=1)
    exceedances = int(np.count_nonzero(max_floor >= observed_floor))
    return {
        "iterations": iterations,
        "seed": seed,
        "months": len(months),
        "variants_with_sample_gate": len(eligible_names),
        "observed_selected_floor_double_cost_atr": observed_floor,
        "familywise_p_value": (exceedances + 1.0) / (iterations + 1.0),
        "null_max_floor_median": float(np.median(max_floor)),
        "null_max_floor_95pct": float(np.quantile(max_floor, 0.95)),
        "null_max_floor_99pct": float(np.quantile(max_floor, 0.99)),
    }


def report_lines(
    candidate: dict,
    details: list[dict],
    floors: list[dict],
    years: list[dict],
    year_lopo: list[dict],
    pair_lopo: list[dict],
    extremes: list[dict],
    multiple_test: dict,
) -> list[str]:
    selected = str(candidate["selected"])
    selected_floor = next(row for row in floors if row["variant"] == selected)
    final = next(row for row in details if row["variant"] == selected and int(row["split"]) == 3 and int(row["horizon"]) == 24)
    worst_final_pair = min(pair_lopo, key=lambda row: float(row["mean_net_atr"]))
    negative_years = sum(float(row["mean_net_atr"]) <= 0.0 for row in years if int(row["events"]) >= 5)
    tested_years = sum(int(row["events"]) >= 5 for row in years)
    outlier_pass = bool(selected_floor["outlier_robust"])
    multiplicity_pass = float(multiple_test["familywise_p_value"]) < 0.05
    if outlier_pass and multiplicity_pass:
        verdict = "Кандидат выдержал стресс выбросов и family-wise randomization, но новый forward всё равно обязателен."
    elif outlier_pass:
        verdict = "Кандидат устойчив к выбросам, но не прошёл формальную поправку на множественный поиск."
    else:
        verdict = "Первоначальный сильный результат ослабевает после стресс-теста выбросов или равного веса пар."
    lines = [
        "# Sweep Improvement v4 — постпроверка устойчивости",
        "",
        "## Итог",
        "",
        f"**{verdict}**",
        "",
        "Эта проверка выполнена после выбора и не меняет выбранный вариант или его параметры.",
        "",
        "## Стресс всех development-разрезов",
        "",
        "| Вариант | Raw floor | 2×cost | Clip ±1 | Clip ±2 | Trim 5% | Без лучшей | Равный вес пар | Равный вес месяцев | Outlier robust |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in floors:
        lines.append(
            f"| `{row['variant']}` | {row['floor_mean_net_atr']:+.3f} | {row['floor_mean_double_cost_atr']:+.3f} | "
            f"{row['floor_clip1_mean_atr']:+.3f} | {row['floor_clip2_mean_atr']:+.3f} | "
            f"{row['floor_trim5_mean_atr']:+.3f} | {row['floor_remove_best_mean_atr']:+.3f} | "
            f"{row['floor_equal_pair_mean_atr']:+.3f} | {row['floor_equal_month_mean_atr']:+.3f} | {row['outlier_robust']} |"
        )
    lines.extend([
        "",
        "## Поправка на 37 вариантов",
        "",
        f"- Месячный sign-flip randomization: {multiple_test['iterations']} итераций, {multiple_test['months']} месячных блоков.",
        f"- В family-wise максимум вошло вариантов с достаточной выборкой: {multiple_test['variants_with_sample_gate']}.",
        f"- Наблюдаемый floor при двойных расходах: {multiple_test['observed_selected_floor_double_cost_atr']:+.4f} ATR.",
        f"- Family-wise p-value: **{multiple_test['familywise_p_value']:.4f}**.",
        f"- 95-й процентиль максимума при нулевой гипотезе: {multiple_test['null_max_floor_95pct']:+.4f} ATR.",
        "",
        "## По годам, 24h",
        "",
        f"Из годов с N≥5 отрицательных: **{negative_years}/{tested_years}**.",
        "",
        "| Год | Split | N | Hit | Mean | Median | Clip ±1 | Без лучшей |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in years:
        lines.append(
            f"| {row['year']} | {row['split']} | {row['events']} | {row['hit_pct']:.1f}% | "
            f"{row['mean_net_atr']:+.3f} | {row['median_net_atr']:+.3f} | "
            f"{row['clip1_mean_atr']:+.3f} | {row['remove_best_mean_atr']:+.3f} |"
        )
    lines.extend([
        "",
        "## Old Final после исключения каждой пары",
        "",
        f"Исходный Final 24h: N={final['events']}, hit={final['hit_pct']:.1f}%, mean={final['mean_net_atr']:+.3f} ATR.",
        "",
        "| Исключена | N | Hit | Mean | Clip ±1 | Равный вес пар |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in pair_lopo:
        lines.append(
            f"| {row['omitted_pair']} | {row['events']} | {row['hit_pct']:.1f}% | "
            f"{row['mean_net_atr']:+.3f} | {row['clip1_mean_atr']:+.3f} | {row['equal_pair_mean_atr']:+.3f} |"
        )
    lines.extend([
        "",
        f"Худший Final-сценарий: без **{worst_final_pair['omitted_pair']}**, mean={worst_final_pair['mean_net_atr']:+.3f} ATR.",
        "",
        "## Крупнейшие абсолютные результаты, 24h",
        "",
        "| Дата | Пара | Split | Net ATR | MFE | MAE |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in extremes:
        lines.append(
            f"| {row['signal_date']} | {row['symbol']} | {row['split']} | "
            f"{row['net_atr']:+.3f} | {row['mfe_atr']:.3f} | {row['mae_atr']:.3f} |"
        )
    lines.extend([
        "",
        "## Решение",
        "",
        "- Никакие существующие shadow-параметры не изменять.",
        "- Old Final нельзя использовать для исключения NZDUSD или других пар задним числом.",
        "- Новый кандидат разрешено наблюдать только отдельным журналом с будущей границей и без автоторговли.",
        "- До нового forward считать результат гипотезой, а не доказанной стратегией.",
    ])
    return lines


def run(args: argparse.Namespace) -> None:
    observations = read_semicolon_rows(Path(args.observations).resolve())
    variants_table = read_semicolon_rows(Path(args.variants).resolve())
    candidate = json.loads(Path(args.candidate).resolve().read_text(encoding="utf-8-sig"))
    selected = str(candidate["selected"])
    variants = tuple(dict.fromkeys((selected, *NEIGHBOR_VARIANTS)))
    details = split_horizon_rows(observations, variants)
    floors = variant_floors(details, variants)
    years = yearly_rows(observations, selected)
    year_lopo = leave_one_year_out(observations, selected)
    pair_lopo = final_leave_one_pair_out(observations, selected)
    extremes = top_events(observations, selected)
    selected_floor = next(row for row in floors if row["variant"] == selected)
    multiple_test = monthly_signflip_max_floor(
        observations,
        variants_table,
        float(selected_floor["floor_mean_double_cost_atr"]),
    )
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(output_dir / "sweep_improvement_v4_postcheck_details.csv", details)
    base.write_csv(output_dir / "sweep_improvement_v4_postcheck_floors.csv", floors)
    base.write_csv(output_dir / "sweep_improvement_v4_postcheck_years.csv", years)
    base.write_csv(output_dir / "sweep_improvement_v4_postcheck_leave_one_year.csv", year_lopo)
    base.write_csv(output_dir / "sweep_improvement_v4_postcheck_final_lopo.csv", pair_lopo)
    base.write_csv(output_dir / "sweep_improvement_v4_postcheck_extremes.csv", extremes)
    (output_dir / "sweep_improvement_v4_postcheck_multiple_testing.json").write_text(
        json.dumps(multiple_test, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(report_lines(
            candidate, details, floors, years, year_lopo,
            pair_lopo, extremes, multiple_test,
        )),
        encoding="utf-8",
    )
    print(
        f"POSTCHECK selected={selected} outlier_robust={selected_floor['outlier_robust']} "
        f"familywise_p={multiple_test['familywise_p_value']:.5f}",
        flush=True,
    )
    print(f"REPORT {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-selection robustness audit for sweep improvement v4")
    parser.add_argument("--observations", required=True)
    parser.add_argument("--variants", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
