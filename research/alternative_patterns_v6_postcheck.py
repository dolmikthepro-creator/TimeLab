"""Post-selection diagnostics only; no additional signal rules or retuning."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import alternative_pattern_search_v6 as v6


def load_events(path: Path) -> dict:
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            event = {**row, **{k: float(row[k]) for k in ("gross_atr", "net_atr", "net2_atr", "net_bps", "cost_atr")}, "split": int(row["split"])}
            result.setdefault(row["variant"], []).append(event)
    return result


def remove_best(events: list[dict], count: int) -> list[dict]:
    # Stress test only: never remove negative observations to improve a result.
    best = sorted((i for i, e in enumerate(events) if e["net_atr"] > 0), key=lambda i: events[i]["net_atr"], reverse=True)[:count]
    excluded = set(best)
    return [e for i, e in enumerate(events) if i not in excluded]


def stress_tests(observations: dict) -> list[dict]:
    rows = []
    for key, events in observations.items():
        for period in ("Development", "OldTest"):
            part = [e for e in events if (e["split"] < 3) == (period == "Development")]
            if not part:
                continue
            month_totals = {m: sum(e["net_atr"] for e in part if e["month"] == m) for m in {e["month"] for e in part}}
            best_month = max(month_totals, key=month_totals.get)
            scenarios = {
                "all": part,
                "remove_best_one": remove_best(part, 1),
                "remove_best_five_percent": remove_best(part, max(1, math.ceil(.05 * len(part)))),
                "remove_best_month": [e for e in part if e["month"] != best_month],
                "remove_USDCAD": [e for e in part if e["symbol"] != "USDCAD"],
            }
            for scenario, remaining in scenarios.items():
                rows.append({"variant": key, "period": period, "stress": scenario, "best_month": best_month, **v6.describe(remaining)})
    return rows


def simultaneous_incremental(observations: dict) -> list[dict]:
    """Approximate simultaneous 95% intervals over all 48 non-base deltas.

    Month bootstrap, common weights for both families and all FX pairs. Studentized
    max absolute centered bootstrap statistic. Conditional on fixed observations;
    not a correction for earlier research waves or a fresh confirmation.
    """
    months = v6.month_axis("2010-01", "2024-01")
    rng = np.random.default_rng(v6.SEED + 1)
    weights = rng.multinomial(len(months), np.full(len(months), 1 / len(months)), size=v6.BOOTSTRAPS)
    samples, means = {}, {}
    for key, events in observations.items():
        dev = [e for e in events if e["split"] < 3]
        sums, counts = v6.month_sums(dev, months, "net2_atr")
        ns = weights @ counts
        samples[key] = np.divide(weights @ sums, ns, out=np.full(v6.BOOTSTRAPS, np.nan), where=ns > 0)
        means[key] = float(sums.sum() / counts.sum()) if counts.sum() else math.nan
    rows, studentized = [], []
    for key in samples:
        if key.endswith(":base"):
            continue
        base = key.split(":")[0] + ":base"
        delta = means[key] - means[base]
        draws = samples[key] - samples[base]
        standard_error = float(np.nanstd(draws, ddof=1))
        if not math.isfinite(standard_error) or standard_error <= 0:
            continue
        studentized.append(np.abs((draws - delta) / standard_error))
        rows.append({"variant": key, "delta_net2_atr": delta, "bootstrap_se": standard_error})
    critical = float(np.nanquantile(np.nanmax(np.column_stack(studentized), axis=1), .95))
    for row in rows:
        row["comparisons"] = len(rows)
        row["critical_max_abs"] = critical
        row["simultaneous_lo"] = row["delta_net2_atr"] - critical * row["bootstrap_se"]
        row["simultaneous_hi"] = row["delta_net2_atr"] + critical * row["bootstrap_se"]
    return rows


def main():
    out = Path("research/alternative_patterns_v6_2026-09-04")
    observations = load_events(out / "observations.csv")
    stress = stress_tests(observations)
    simultaneous = simultaneous_incremental(observations)
    v6.write_csv(out / "postcheck_stress.csv", stress)
    v6.write_csv(out / "postcheck_incremental_simultaneous.csv", simultaneous)
    focus = ("H1:base", "H1:samehour_vol1", "D1:base", "D1:short", "D1:vol_med1")
    lines = ["# Дополнительная проверка v6: крупные сделки и множественный выбор", "",
             "Это post-hoc диагностика уже рассчитанных 50 вариантов. Новых правил/порогов нет; selection.json не меняется. Дополнительные интервалы НЕ являются новым независимым тестом.", "",
             "## Добавка относительно базового правила", "",
             "На 2010–2023 рассчитаны одновременные приближённые 95% интервалы изменения среднего после 2× издержек: 48 небазовых вариантов, общий месячный bootstrap, 4000 повторов, max абсолютного центрированного стандартизованного отклонения. Поправка касается только этой серии и условна на уже сформированных наблюдениях.", "",
             "| Вариант | Добавка net2 ATR | Одновременный 95% интервал |", "|---|---:|---:|"]
    for row in simultaneous:
        if row["variant"] in focus:
            lines.append(f"| {row['variant']} | {row['delta_net2_atr']:+.4f} | {row['simultaneous_lo']:+.4f}…{row['simultaneous_hi']:+.4f} |")
    qualified = [r["variant"] for r in simultaneous if r["simultaneous_lo"] > 0]
    lines += ["", "Положительная нижняя граница: " + (", ".join(qualified) if qualified else "ни у одного варианта") + ".", "",
              "## Стресс-проверка без лучших сделок", "",
              "Удаляются лучшие положительные исходы, а не убытки. Лучший месяц определяется суммой net ATR. Это диагностический стресс, не новая модель исполнения.", "",
              "| Вариант | Период | Исключение | N | Net ATR | Net2 ATR |", "|---|---|---|---:|---:|---:|"]
    for row in stress:
        if row["variant"] in focus:
            lines.append(f"| {row['variant']} | {row['period']} | {row['stress']} | {row['n']} | {v6.f(row['net_atr'], 4)} | {v6.f(row['net2_atr'], 4)} |")
    lines += ["", "Все 50 вариантов сохранены в postcheck_stress.csv и postcheck_incremental_simultaneous.csv. Параметры основных и теневых наблюдателей не менялись.", ""]
    Path("reports/alternative_patterns_v6_postcheck_2026-09-04.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Positive simultaneous incremental lower bound: {qualified}")


if __name__ == "__main__":
    main()
