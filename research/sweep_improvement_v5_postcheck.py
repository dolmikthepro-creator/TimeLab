from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import search_high_accuracy_patterns as search
from research import spike_retrace_strategy_test as base
from research import sweep_improvement_search_v3 as v3
from research import sweep_improvement_v4_postcheck as postcheck


THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
PRIMARY_HORIZONS = (24, 48)
DEVELOPMENT_SPLITS = (0, 1, 2)


def rows_for(rows: list[dict], variant: str, split: int, horizon: int) -> list[dict]:
    return [
        row for row in rows
        if str(row["variant"]) == variant
        and int(float(row["split"])) == split
        and int(float(row["horizon"])) == horizon
    ]


def threshold_name(threshold: float) -> str:
    return f"close_quality_ge{int(round(threshold * 100)):03d}"


def threshold_rows(observations: list[dict]) -> list[dict]:
    baseline = [row for row in observations if row.get("variant") == "upper_base_v4"]
    result: list[dict] = []
    for threshold in THRESHOLDS:
        name = threshold_name(threshold)
        for row in baseline:
            quality = float(row.get("close_quality", "nan"))
            if math.isfinite(quality) and quality >= threshold:
                result.append({**row, "variant": name, "threshold": threshold})
    return result


def threshold_summary(rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    for threshold in THRESHOLDS:
        name = threshold_name(threshold)
        dev_metrics: list[dict] = []
        for split in DEVELOPMENT_SPLITS:
            for horizon in PRIMARY_HORIZONS:
                dev_metrics.append(v3.metrics(rows_for(rows, name, split, horizon)))
        final24 = v3.metrics(rows_for(rows, name, 3, 24))
        seen24 = v3.metrics([
            row for row in rows
            if row["variant"] == name
            and int(float(row["split"])) > 3
            and int(float(row["horizon"])) == 24
        ])
        result.append({
            "variant": name,
            "threshold": threshold,
            "train_24h_n": len(rows_for(rows, name, 0, 24)),
            "validation_24h_n": len(rows_for(rows, name, 1, 24)),
            "calibration_24h_n": len(rows_for(rows, name, 2, 24)),
            "development_floor_net_atr": min(float(item["mean_net_atr"]) for item in dev_metrics),
            "development_floor_double_cost_atr": min(float(item["mean_double_cost_atr"]) for item in dev_metrics),
            "development_floor_hit_pct": min(float(item["hit_pct"]) for item in dev_metrics),
            "final_24h_n": int(final24["events"]),
            "final_24h_hit_pct": float(final24["hit_pct"]),
            "final_24h_mean_net_atr": float(final24["mean_net_atr"]),
            "seen_24h_n": int(seen24["events"]),
            "seen_24h_mean_net_atr": float(seen24["mean_net_atr"]),
        })
    return result


def monthly_bootstrap_delta(
    baseline: list[dict],
    selected: list[dict],
    seed: int,
    iterations: int = 10_000,
) -> tuple[float, float, float]:
    months = sorted({str(row["signal_date"])[:7] for row in baseline})
    if not months or not selected:
        return 0.0, 0.0, 0.0
    base_groups = {
        month: np.asarray([
            float(row["double_cost_atr"])
            for row in baseline if str(row["signal_date"]).startswith(month)
        ], dtype=np.float64)
        for month in months
    }
    selected_groups = {
        month: np.asarray([
            float(row["double_cost_atr"])
            for row in selected if str(row["signal_date"]).startswith(month)
        ], dtype=np.float64)
        for month in months
    }
    rng = np.random.default_rng(seed)
    deltas = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sampled = rng.choice(months, size=len(months), replace=True)
        base_values = np.concatenate([base_groups[str(month)] for month in sampled])
        selected_parts = [selected_groups[str(month)] for month in sampled if len(selected_groups[str(month)])]
        if not selected_parts:
            deltas[index] = math.nan
            continue
        selected_values = np.concatenate(selected_parts)
        deltas[index] = float(np.mean(selected_values) - np.mean(base_values))
    deltas = deltas[np.isfinite(deltas)]
    if not len(deltas):
        return 0.0, 0.0, 0.0
    low, high = np.quantile(deltas, [0.025, 0.975])
    return float(np.mean(deltas)), float(low), float(high)


def improvement_rows(observations: list[dict]) -> list[dict]:
    result: list[dict] = []
    for split in DEVELOPMENT_SPLITS:
        for horizon in PRIMARY_HORIZONS:
            baseline = rows_for(observations, "upper_base_v4", split, horizon)
            selected = rows_for(observations, "h1_close_quality_060", split, horizon)
            point = (
                float(np.mean([float(row["double_cost_atr"]) for row in selected]))
                - float(np.mean([float(row["double_cost_atr"]) for row in baseline]))
            )
            bootstrap_mean, low, high = monthly_bootstrap_delta(
                baseline, selected, seed=20_260_903 + split * 100 + horizon
            )
            result.append({
                "split": split,
                "horizon": horizon,
                "base_n": len(baseline),
                "selected_n": len(selected),
                "point_delta_double_cost_atr": point,
                "bootstrap_mean_delta_atr": bootstrap_mean,
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
            })
    return result


def development_pair_rows(observations: list[dict], variant: str) -> list[dict]:
    result: list[dict] = []
    for symbol in search.CORE_MAJORS:
        selected = [
            row for row in observations
            if row.get("variant") == variant
            and int(float(row.get("split", -1))) in DEVELOPMENT_SPLITS
            and int(float(row.get("horizon", 0))) == 24
            and row.get("symbol") == symbol
        ]
        result.append({"symbol": symbol, **postcheck.robust_metrics(selected)})
    return result


def report_lines(
    thresholds: list[dict],
    improvements: list[dict],
    years: list[dict],
    year_lopo: list[dict],
    dev_pairs: list[dict],
    final_lopo: list[dict],
    extremes: list[dict],
    tick_summary: dict,
) -> list[str]:
    plateau = [row for row in thresholds if 0.55 <= float(row["threshold"]) <= 0.65]
    plateau_positive = all(float(row["development_floor_double_cost_atr"]) > 0.0 for row in plateau)
    positive_ci_count = sum(float(row["bootstrap_ci_low"]) > 0.0 for row in improvements)
    tested_years = [row for row in years if int(row["events"]) >= 5]
    negative_years = sum(float(row["mean_net_atr"]) <= 0.0 for row in tested_years)
    final = next(row for row in thresholds if abs(float(row["threshold"]) - 0.60) < 1e-9)
    if plateau_positive and positive_ci_count >= 4:
        verdict = "Порог 60% стоит отдельного чистого shadow: эффект образует плато, а большинство incremental-разрезов имеют положительную нижнюю bootstrap-границу."
    elif plateau_positive:
        verdict = "Порог 60% образует положительное плато, но его преимущество над v4-базой статистически не отделено во всех разрезах; только отдельный shadow, без замены базы."
    else:
        verdict = "Порог 60% не образует устойчивого соседнего плато; новый shadow добавлять не следует."
    lines = [
        "# Sweep Improvement v5 — независимая постпроверка",
        "",
        "## Итог",
        "",
        f"**{verdict}**",
        "",
        f"- Соседнее плато 55/60/65% положительно при двойных расходах: **{'да' if plateau_positive else 'нет'}**.",
        f"- Incremental bootstrap CI полностью выше нуля: **{positive_ci_count}/6** split×horizon-разрезов.",
        f"- Old Final для 60%: N={final['final_24h_n']}, hit={final['final_24h_hit_pct']:.1f}%, mean={final['final_24h_mean_net_atr']:+.3f} ATR.",
        f"- Годы с N≥5 и отрицательным 24h mean: **{negative_years}/{len(tested_years)}**.",
        "",
        "## Чувствительность порога H1 close quality",
        "",
        "Эти соседние пороги проверены после выбора 60% и служат только stress-test; они не переопределяют правило.",
        "",
        "| Порог | Train/Val/Cal N | Dev floor 2×cost | Hit floor | Old Final N/Hit/Mean | Seen N/Mean |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in thresholds:
        lines.append(
            f"| {100 * float(row['threshold']):.0f}% | {row['train_24h_n']}/{row['validation_24h_n']}/{row['calibration_24h_n']} | "
            f"{row['development_floor_double_cost_atr']:+.3f} | {row['development_floor_hit_pct']:.1f}% | "
            f"{row['final_24h_n']}/{row['final_24h_hit_pct']:.1f}%/{row['final_24h_mean_net_atr']:+.3f} | "
            f"{row['seen_24h_n']}/{row['seen_24h_mean_net_atr']:+.3f} |"
        )
    lines.extend([
        "",
        "## Прирост против v4-базы: месячный block-bootstrap",
        "",
        "| Split | H | Base N | Filter N | Δ 2×cost | Bootstrap 95% CI |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in improvements:
        lines.append(
            f"| {row['split']} | {row['horizon']}h | {row['base_n']} | {row['selected_n']} | "
            f"{row['point_delta_double_cost_atr']:+.3f} | {row['bootstrap_ci_low']:+.3f}…{row['bootstrap_ci_high']:+.3f} |"
        )
    lines.extend([
        "",
        "## Development по валютным парам, 24h",
        "",
        "| Пара | N | Hit | Mean | Clip ±1 | Без лучшей |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in dev_pairs:
        lines.append(
            f"| {row['symbol']} | {row['events']} | {row['hit_pct']:.1f}% | {row['mean_net_atr']:+.3f} | "
            f"{row['clip1_mean_atr']:+.3f} | {row['remove_best_mean_atr']:+.3f} |"
        )
    lines.extend([
        "",
        "## По годам выбранного правила, 24h",
        "",
        "| Год | Split | N | Hit | Mean | Median | Clip ±1 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in years:
        lines.append(
            f"| {row['year']} | {row['split']} | {row['events']} | {row['hit_pct']:.1f}% | "
            f"{row['mean_net_atr']:+.3f} | {row['median_net_atr']:+.3f} | {row['clip1_mean_atr']:+.3f} |"
        )
    lines.extend([
        "",
        "## Leave-one-year-out на development",
        "",
        "| Исключён год | Min N | Floor net | 2×cost | Clip ±1 | Без лучшей |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in year_lopo:
        lines.append(
            f"| {row['omitted_year']} | {row['minimum_n']} | {row['floor_net_atr']:+.3f} | "
            f"{row['floor_double_cost_atr']:+.3f} | {row['floor_clip1_atr']:+.3f} | {row['floor_remove_best_atr']:+.3f} |"
        )
    lines.extend([
        "",
        "## Old Final после исключения каждой пары",
        "",
        "| Исключена | N | Hit | Mean | Clip ±1 |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in final_lopo:
        lines.append(
            f"| {row['omitted_pair']} | {row['events']} | {row['hit_pct']:.1f}% | "
            f"{row['mean_net_atr']:+.3f} | {row['clip1_mean_atr']:+.3f} |"
        )
    lines.extend([
        "",
        "## Точное bid/ask-исполнение на доступном просмотренном участке",
        "",
        f"- Событий выбранного фильтра: {tick_summary.get('candidates', 0)}; покрыто tick-store: {tick_summary.get('exact', 0)}.",
        f"- Midpoint mean: {tick_summary.get('midpoint_mean_atr', 0.0):+.3f} ATR; исполнимый bid→ask mean: {tick_summary.get('executable_mean_atr', 0.0):+.3f} ATR.",
        f"- Исполнимый hit: {tick_summary.get('executable_hit_pct', 0.0):.1f}%. Это проверка формулы исполнения, не доказательство edge.",
        "",
        "## Крупнейшие результаты по модулю, 24h",
        "",
        "| Дата | Пара | Split | Net ATR | MFE | MAE |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in extremes:
        lines.append(
            f"| {row['signal_date']} | {row['symbol']} | {row['split']} | {row['net_atr']:+.3f} | "
            f"{row['mfe_atr']:.3f} | {row['mae_atr']:.3f} |"
        )
    lines.extend([
        "",
        "## Решение",
        "",
        "- Не заменять v4 и не включать автоторговлю.",
        "- Если создаётся v5 shadow, он должен стартовать отдельным чистым журналом с неизменяемым порогом 60%.",
        "- Основной критерий forward — не 70% raw hit, а одновременно положительное среднее после расходов, приемлемая нижняя CI и стабильность по парам.",
    ])
    return lines


def run(args: argparse.Namespace) -> None:
    observations = postcheck.read_semicolon_rows(Path(args.observations).resolve())
    candidate = json.loads(Path(args.candidate).resolve().read_text(encoding="utf-8-sig"))
    if candidate.get("selected") != "h1_close_quality_060":
        raise ValueError("v5 postcheck is frozen for h1_close_quality_060")
    derived = threshold_rows(observations)
    selected_ids = {
        (row["signal_id"], int(float(row["split"])), int(float(row["horizon"])))
        for row in observations if row.get("variant") == "h1_close_quality_060"
    }
    derived_ids = {
        (row["signal_id"], int(float(row["split"])), int(float(row["horizon"])))
        for row in derived if row.get("variant") == threshold_name(0.60)
    }
    if selected_ids != derived_ids:
        raise ValueError("derived 60% threshold does not reproduce selected observations")
    thresholds = threshold_summary(derived)
    improvements = improvement_rows(observations)
    years = postcheck.yearly_rows(observations, "h1_close_quality_060")
    year_lopo = postcheck.leave_one_year_out(observations, "h1_close_quality_060")
    dev_pairs = development_pair_rows(observations, "h1_close_quality_060")
    final_lopo = postcheck.final_leave_one_pair_out(observations, "h1_close_quality_060")
    extremes = postcheck.top_events(observations, "h1_close_quality_060")
    tick_rows = postcheck.read_semicolon_rows(Path(args.tick_rows).resolve())
    exact = [row for row in tick_rows if row.get("status") == "exact_bid_ask"]
    tick_summary = {
        "candidates": len(tick_rows),
        "exact": len(exact),
        "midpoint_mean_atr": float(np.mean([float(row["midpoint_move_atr"]) for row in exact])) if exact else 0.0,
        "executable_mean_atr": float(np.mean([float(row["executable_move_atr"]) for row in exact])) if exact else 0.0,
        "executable_hit_pct": 100.0 * sum(float(row["executable_move_atr"]) > 0.0 for row in exact) / len(exact) if exact else 0.0,
    }

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base.write_csv(output_dir / "sweep_improvement_v5_threshold_sensitivity.csv", thresholds)
    base.write_csv(output_dir / "sweep_improvement_v5_incremental_bootstrap.csv", improvements)
    base.write_csv(output_dir / "sweep_improvement_v5_years.csv", years)
    base.write_csv(output_dir / "sweep_improvement_v5_leave_one_year.csv", year_lopo)
    base.write_csv(output_dir / "sweep_improvement_v5_development_pairs.csv", dev_pairs)
    base.write_csv(output_dir / "sweep_improvement_v5_final_lopo.csv", final_lopo)
    base.write_csv(output_dir / "sweep_improvement_v5_extremes.csv", extremes)
    (output_dir / "sweep_improvement_v5_tick_summary.json").write_text(
        json.dumps(tick_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(report_lines(
            thresholds, improvements, years, year_lopo, dev_pairs,
            final_lopo, extremes, tick_summary,
        )),
        encoding="utf-8",
    )
    plateau = [row for row in thresholds if 0.55 <= float(row["threshold"]) <= 0.65]
    print(
        f"V5_POSTCHECK plateau_positive={int(all(float(row['development_floor_double_cost_atr']) > 0 for row in plateau))} "
        f"positive_incremental_ci={sum(float(row['bootstrap_ci_low']) > 0 for row in improvements)}/6 "
        f"tick_exact={len(exact)}/{len(tick_rows)}",
        flush=True,
    )
    print(f"REPORT {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent stress audit for the selected v5 close-quality filter")
    parser.add_argument("--observations", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--tick-rows", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
