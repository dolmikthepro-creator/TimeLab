"""Fixed, historical-only alternatives to H1 exhaustion and D1 continuation.

No MT5 connection, cache refresh, order placement or live-monitor mutation.
Run --declare first; the run refuses a changed protocol. These are exploratory
re-tests of previously searched history, NOT an untouched out-of-sample test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import mt5_time_pattern_bridge as bridge
from research import search_high_accuracy_patterns as search
from research import spike_retrace_strategy_test as costs_source

HOUR = 3_600_000
DAY = 24 * HOUR
SPLIT_NAMES = ("Train", "Validation", "Calibration", "OldTest")
BOUNDARY_DATES = ("2010-01-01", "2018-01-01", "2021-01-01", "2024-01-01", "2026-08-27")
BOUNDARIES = tuple(int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000) for d in BOUNDARY_DATES)
CUTOFF = BOUNDARIES[-1]
MIN_COUNTS = {"H1": (60, 25, 25), "D1": (40, 15, 15)}
SEED = 20260904
BOOTSTRAPS = 4000


@dataclass(frozen=True)
class Rule:
    key: str
    label: str
    # Each condition: field, inclusive lower limit, inclusive upper limit.
    conditions: tuple[tuple[str, float | None, float | None], ...] = ()


H1_RULES = (
    Rule("base", "Базовый разворот H1 в 22:00"),
    Rule("samehour_vol1", "Объём ≥ обычного для этого часа", (("samehour_volume", 1, None),)),
    Rule("samehour_vol15", "Объём ≥1,5× обычного для этого часа", (("samehour_volume", 1.5, None),)),
    Rule("samehour_quiet", "Объём ≤ обычного для этого часа", (("samehour_volume", None, 1),)),
    Rule("prev_vol15", "Объём ≥1,5× предыдущей свечи", (("volume_prev_ratio", 1.5, None),)),
    Rule("prev_vol2", "Объём ≥2× предыдущей свечи", (("volume_prev_ratio", 2, None),)),
    Rule("streak3", "Не менее 3 одноцветных свечей", (("streak", 3, None),)),
    Rule("run15", "Импульс 3 свечей ≥1,5 ATR", (("aligned_run3", 1.5, None),)),
    Rule("run2", "Импульс 3 свечей ≥2 ATR", (("aligned_run3", 2, None),)),
    Rule("range1", "Последняя свеча ≥1 ATR по диапазону", (("range_atr", 1, None),)),
    Rule("body05", "Тело последней свечи ≥0,5 ATR", (("body_atr", .5, None),)),
    Rule("close98", "Закрытие в крайних 2% свечи", (("direction_close", .98, None),)),
    Rule("body_fraction75", "Тело занимает ≥75% свечи", (("body_fraction", .75, None),)),
    Rule("atr_normal", "ATR20 ≤1,2 ATR100", (("atr_ratio100", None, 1.2),)),
    Rule("atr_rising", "ATR20 ≥ATR100", (("atr_ratio100", 1, None),)),
    Rule("day_stretch15", "От открытия дня прошли ≥1,5 ATR в сторону импульса", (("aligned_day", 1.5, None),)),
    Rule("close_break20", "Закрытие за экстремумом предыдущих 20 H1", (("close_break20", 1, None),)),
    Rule("prior_follow", "Предшествующие 3 H1 двигались в сторону импульса", (("aligned_prior3", 0, None),)),
    Rule("prior_against", "Предшествующие 3 H1 двигались против импульса", (("aligned_prior3", None, 0),)),
    Rule("mon_wed", "Вход понедельник–среда", (("entry_weekday", 0, 2),)),
    Rule("thu_fri", "Вход четверг–пятница", (("entry_weekday", 3, 4),)),
    Rule("long", "Только покупка после падения", (("prediction", 1, 1),)),
    Rule("short", "Только продажа после роста", (("prediction", -1, -1),)),
    Rule("run15_volume15", "Импульс ≥1,5 ATR и объём ≥1,5× этого часа", (("aligned_run3", 1.5, None), ("samehour_volume", 1.5, None))),
    Rule("run15_normal", "Импульс ≥1,5 ATR и ATR20 ≤1,2 ATR100", (("aligned_run3", 1.5, None), ("atr_ratio100", None, 1.2))),
)

D1_RULES = (
    Rule("base", "Базовое продолжение сильного D1"),
    Rule("vol_med1", "Объём ≥ медианы 20 D1", (("volume_median_ratio", 1, None),)),
    Rule("vol_med15", "Объём ≥1,5× медианы 20 D1", (("volume_median_ratio", 1.5, None),)),
    Rule("prev_vol15", "Объём ≥1,5× предыдущего D1", (("volume_prev_ratio", 1.5, None),)),
    Rule("prev_vol2", "Объём ≥2× предыдущего D1", (("volume_prev_ratio", 2, None),)),
    Rule("close_break20", "Закрытие за экстремумом 20 D1", (("close_break20", 1, None),)),
    Rule("close_break100", "Закрытие за экстремумом 100 D1", (("close_break100", 1, None),)),
    Rule("prior_follow", "Предыдущие 5 D1 двигались в сторону сигнала", (("aligned_prior5", 0, None),)),
    Rule("prior_moderate", "Предыдущие 5 D1: 0…2 ATR в сторону сигнала", (("aligned_prior5", 0, 2),)),
    Rule("prior_against", "Предыдущие 5 D1 двигались против сигнала", (("aligned_prior5", None, 0),)),
    Rule("atr_normal", "ATR20 ≤1,2 ATR100", (("atr_ratio100", None, 1.2),)),
    Rule("atr_high", "ATR20 ≥1,2 ATR100", (("atr_ratio100", 1.2, None),)),
    Rule("quiet5", "Средний TR5 ≤ATR20", (("tr5_ratio20", None, 1),)),
    Rule("body2", "Тело ≥2 ATR", (("body_atr", 2, None),)),
    Rule("wick10", "Хвост в сторону движения ≤10%", (("forward_wick", None, .1),)),
    Rule("outside", "Outside bar: расширен диапазон с двух сторон", (("outside", 1, None),)),
    Rule("previous_inside", "Перед сигналом был inside bar", (("previous_inside", 1, None),)),
    Rule("mon_wed", "Сигнал понедельник–среда", (("signal_weekday", 0, 2),)),
    Rule("thu_fri", "Сигнал четверг–пятница", (("signal_weekday", 3, 4),)),
    Rule("long", "Только продолжение роста", (("prediction", 1, 1),)),
    Rule("short", "Только продолжение падения", (("prediction", -1, -1),)),
    Rule("break20_volume15", "Пробой 20 D1 и объём ≥1,5 медианы", (("close_break20", 1, None), ("volume_median_ratio", 1.5, None))),
    Rule("break20_trend", "Пробой 20 D1 и предыдущие 5 D1 в ту же сторону", (("close_break20", 1, None), ("aligned_prior5", 0, None))),
    Rule("range_cap3", "Диапазон сигнала ≤3 ATR", (("range_atr", None, 3),)),
    Rule("break20_normal", "Пробой 20 D1 и ATR20 ≤1,2 ATR100", (("close_break20", 1, None), ("atr_ratio100", None, 1.2))),
)
RULES = {"H1": H1_RULES, "D1": D1_RULES}


def iso(timestamp: int) -> str:
    return datetime.fromtimestamp(int(timestamp) / 1000, timezone.utc).isoformat()


def protocol() -> dict:
    return {
        "version": 6, "families": {tf: [asdict(r) for r in rules] for tf, rules in RULES.items()},
        "symbols": search.CORE_MAJORS, "boundaries_utc": BOUNDARY_DATES,
        "minimum_development_counts": MIN_COUNTS, "seed": SEED, "resamples": BOOTSTRAPS,
        "selection": "Development only: sample gate, rank by worst split mean at 2x costs. No OldTest field. Baseline can win.",
        "inference": "Monthly calendar clusters shared across pairs and rules. Exploratory maxT sign flip across all 50 rules and two endpoints (net 2x costs, hit minus 0.5).",
        "warning": "All history is previously seen. No new clean holdout. Not a pre-registration of the original families. No sweep changes. No real orders.",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def same_hour_volume(times: np.ndarray, volume: np.ndarray, period: int = 20) -> np.ndarray:
    """Median of previous `period` observations of the same UTC opening hour."""
    result = np.full(len(times), np.nan)
    hours = (times // HOUR) % 24
    for hour in range(24):
        pos = np.flatnonzero(hours == hour)
        prior = search.previous.rolling_median_previous(volume[pos], period)
        result[pos] = search.finite_divide(volume[pos], prior)
    return result


def add_features(a: dict, tf: str) -> np.ndarray:
    side = np.sign(a["body"]).astype(np.int8)
    a["prediction"] = -side if tf == "H1" else side
    a["aligned_run3"] = side * a["run_move3"]
    a["aligned_prior3"] = side * a["prior_move3"]
    a["aligned_prior5"] = side * a["prior_move5"]
    a["aligned_day"] = side * a["day_move"]
    a["forward_wick"] = np.where(side > 0, a["upper_wick_fraction"], a["lower_wick_fraction"])
    a["signal_weekday"] = (a["time"] // DAY + 3) % 7
    for period in (20, 100):
        a[f"close_break{period}"] = np.where(side > 0, a["close"] > a[f"prior_high{period}"], a["close"] < a[f"prior_low{period}"])
    valid = np.isfinite(a["atr"]) & (a["atr"] > 0) & (a["range"] > 0) & (side != 0)
    if tf == "H1":
        a["samehour_volume"] = same_hour_volume(a["time"], a["volume"])
        continuous = np.zeros(len(side), dtype=bool)
        continuous[2:] = a["time"][2:] - a["time"][:-2] == 2 * HOUR
        return valid & continuous & (a["streak"] >= 2) & (np.abs(a["run_move2"]) >= .5) & (a["aligned_run3"] >= 1) & (a["direction_close"] >= .95) & (a["entry_hour"] == 22)
    position = np.where(side > 0, a["position100"], 1 - a["position100"])
    return valid & (a["range_atr"] >= .75) & (a["body_fraction"] >= .25) & (a["body_atr"] >= 1.5) & (a["forward_wick"] <= .2) & (position >= .8)


def rule_mask(a: dict, rule: Rule) -> np.ndarray:
    mask = np.ones(len(a["time"]), dtype=bool)
    for field, lower, upper in rule.conditions:
        values = a[field]
        mask &= np.isfinite(values)
        if lower is not None:
            mask &= values >= lower
        if upper is not None:
            mask &= values <= upper
    return mask


def split_for_interval(entry: int, exit_exclusive: int) -> int | None:
    for split in range(4):
        if BOUNDARIES[split] <= entry < exit_exclusive <= BOUNDARIES[split + 1]:
            return split
    return None


def candidate_indices(a: dict, mask: np.ndarray, tf: str) -> list[tuple[int, int, int]]:
    """Returns (signal, final_bar, split), without accessing future prices."""
    horizon = 1 if tf == "H1" else 2
    duration = HOUR if tf == "H1" else DAY
    result = []
    for signal in np.flatnonzero(mask):
        final = int(signal) + horizon
        if final >= len(a["time"]):
            continue
        steps = np.diff(a["time"][signal:final + 1])
        if tf == "H1" and not np.all(steps == HOUR):
            continue
        if tf == "D1" and not np.all((steps >= DAY) & (steps <= 4 * DAY) & (steps % DAY == 0)):
            continue
        entry = int(a["time"][signal + 1])
        exit_time = int(a["time"][final]) + duration
        split = split_for_interval(entry, exit_time)
        if split is not None:
            result.append((int(signal), final, split))
    return result


def purge(events: list[dict]) -> list[dict]:
    """At most one open observation per pair and rule; re-entry at exit allowed."""
    next_free: dict[str, int] = {}
    result = []
    for event in sorted(events, key=lambda e: (e["entry_ms"], e["symbol"])):
        symbol = event["symbol"]
        if event["entry_ms"] >= next_free.get(symbol, 0):
            result.append(event)
            next_free[symbol] = event["exit_ms"]
    return result


def signed_return(prediction: int, entry: float, close: float, atr: float, cost_bps: float) -> tuple[float, float]:
    return prediction * (close - entry) / atr, entry * cost_bps / 10000 / atr


def collect(cache: Path, costs: dict) -> tuple[dict[str, list[dict]], list[dict]]:
    observations = {f"{tf}:{r.key}": [] for tf, rules in RULES.items() for r in rules}
    coverage = []
    for tf in RULES:
        for symbol in search.CORE_MAJORS:
            # Exclude live/new-forward bars BEFORE any feature calculation.
            bars = [b for b in bridge.read_mt5_cache(cache, symbol, tf) if BOUNDARIES[0] - 200 * DAY <= int(b["time"]) < CUTOFF]
            coverage.append({"symbol": symbol, "tf": tf, "bars": len(bars), "first": iso(bars[0]["time"]) if bars else "", "last": iso(bars[-1]["time"]) if bars else "", "cost_bps": costs.get(symbol)})
            if len(bars) < 101:
                print(f"SKIP {symbol} {tf}: insufficient bars", flush=True)
                continue
            if symbol not in costs or not math.isfinite(costs[symbol]) or costs[symbol] <= 0:
                raise ValueError(f"Missing or invalid cost for {symbol}")
            a = search.enrich_arrays(bars, tf)
            baseline = add_features(a, tf)
            for rule in RULES[tf]:
                key = f"{tf}:{rule.key}"
                for signal, final, split in candidate_indices(a, baseline & rule_mask(a, rule), tf):
                    entry = signal + 1
                    entry_time = int(a["time"][entry])
                    gross, cost = signed_return(int(a["prediction"][signal]), float(a["open"][entry]), float(a["close"][final]), float(a["atr"][signal]), costs[symbol])
                    if not math.isfinite(gross + cost):
                        continue
                    observations[key].append({
                        "variant": key, "symbol": symbol, "tf": tf, "split": split,
                        "signal_ms": int(a["time"][signal]), "entry_ms": entry_time,
                        "exit_ms": int(a["time"][final]) + (HOUR if tf == "H1" else DAY),
                        "entry_utc": iso(entry_time), "month": iso(entry_time)[:7], "year": iso(entry_time)[:4],
                        "prediction": int(a["prediction"][signal]), "gross_atr": gross,
                        "cost_atr": cost, "net_atr": gross - cost, "net2_atr": gross - 2 * cost,
                        "net_bps": gross * float(a["atr"][signal]) / float(a["open"][entry]) * 10000 - costs[symbol],
                        "signal_atr": float(a["atr"][signal]), "entry_price": float(a["open"][entry]),
                        "exit_price": float(a["close"][final]),
                    })
            print(f"Loaded {symbol} {tf}: {len(bars)} bars; {int(baseline.sum())} base signals", flush=True)
    return {key: purge(events) for key, events in observations.items()}, coverage


def describe(events: list[dict]) -> dict:
    n = len(events)
    if not n:
        return {"n": 0, **{k: math.nan for k in ("hit_pct", "hit_lower", "hit_upper", "net_hit_pct", "gross_atr", "net_atr", "net2_atr", "net_bps", "pf")}}
    gross = np.asarray([e["gross_atr"] for e in events])
    net = np.asarray([e["net_atr"] for e in events])
    hits = int(np.sum(gross > 0))
    lower, upper = search.wilson_interval(hits, n)
    loss = -net[net < 0].sum()
    return {"n": n, "hit_pct": hits / n * 100, "hit_lower": lower * 100, "hit_upper": upper * 100,
            "net_hit_pct": float(np.mean(net > 0) * 100), "gross_atr": float(gross.mean()),
            "net_atr": float(net.mean()), "net2_atr": float(np.mean([e["net2_atr"] for e in events])),
            "net_bps": float(np.mean([e["net_bps"] for e in events])), "pf": float(net[net > 0].sum() / loss) if loss else math.nan}


def month_axis(start: str, end_exclusive: str) -> list[str]:
    return [str(m) for m in np.arange(np.datetime64(start, "M"), np.datetime64(end_exclusive, "M"))]


def month_sums(events: list[dict], months: list[str], endpoint: str) -> tuple[np.ndarray, np.ndarray]:
    lookup = {m: i for i, m in enumerate(months)}
    sums = np.zeros(len(months))
    counts = np.zeros(len(months))
    for e in events:
        if e["month"] not in lookup:
            continue
        i = lookup[e["month"]]
        value = float(e["gross_atr"] > 0) - .5 if endpoint == "hit_excess" else e[endpoint]
        sums[i] += value
        counts[i] += 1
    return sums, counts


def cluster_bootstrap(events: list[dict], months: list[str], rng: np.random.Generator, baseline: list[dict] | None = None) -> dict:
    """Same resampled calendar months for all pairs, and both sides of a delta."""
    if not events:
        return {k: math.nan for k in ("net_ci_lo", "net_ci_hi", "hit_cluster_lo", "hit_cluster_hi", "delta_ci_lo", "delta_ci_hi")}
    sums, counts = month_sums(events, months, "net_atr")
    hit_sums, _ = month_sums(events, months, "hit_excess")
    weights = rng.multinomial(len(months), np.full(len(months), 1 / len(months)), size=BOOTSTRAPS)
    ns = weights @ counts
    net = np.divide(weights @ sums, ns, out=np.full(BOOTSTRAPS, np.nan), where=ns > 0)
    hit = np.divide(weights @ hit_sums, ns, out=np.full(BOOTSTRAPS, np.nan), where=ns > 0) + .5
    result = dict(zip(("net_ci_lo", "net_ci_hi"), map(float, np.nanquantile(net, [.025, .975]))))
    result.update(zip(("hit_cluster_lo", "hit_cluster_hi"), map(float, np.nanquantile(hit, [.025, .975]) * 100)))
    if baseline is not None:
        base_sums, base_counts = month_sums(baseline, months, "net_atr")
        base_ns = weights @ base_counts
        base_net = np.divide(weights @ base_sums, base_ns, out=np.full(BOOTSTRAPS, np.nan), where=base_ns > 0)
        result.update(zip(("delta_ci_lo", "delta_ci_hi"), map(float, np.nanquantile(net - base_net, [.025, .975]))))
    return result


def development_rows(observations: dict) -> list[dict]:
    rows = []
    for tf, rules in RULES.items():
        for rule in rules:
            key = f"{tf}:{rule.key}"
            events = [e for e in observations[key] if e["split"] < 3]
            row = {"variant": key, "label": rule.label, "tf": tf, **describe(events)}
            counts = []
            scores = []
            for split in range(3):
                stats = describe([e for e in events if e["split"] == split])
                row.update({f"{SPLIT_NAMES[split]}_{field}": value for field, value in stats.items()})
                counts.append(stats["n"])
                scores.append(stats["net2_atr"])
            row["sample_gate"] = int(all(n >= minimum for n, minimum in zip(counts, MIN_COUNTS[tf])))
            row["development_floor2"] = min(scores) if all(math.isfinite(s) for s in scores) else -math.inf
            pair_stats = [describe([e for e in events if e["symbol"] == s]) for s in search.CORE_MAJORS]
            row["positive_pairs2"] = sum(s["n"] >= 10 and s["net2_atr"] > 0 for s in pair_stats)
            row["lopo_floor2"] = min(describe([e for e in events if e["symbol"] != s])["net2_atr"] for s in search.CORE_MAJORS) if events else math.nan
            row["economic_gate"] = int(bool(row["sample_gate"]) and row["development_floor2"] > 0 and row["lopo_floor2"] > 0 and row["positive_pairs2"] >= 4)
            rows.append(row)
    return rows


def select_development(rows: list[dict], tf: str) -> dict | None:
    # Explicitly no OldTest / final statistic is used.
    pool = [r for r in rows if r["tf"] == tf and r["sample_gate"]]
    return max(pool, key=lambda r: (r["development_floor2"], r["net2_atr"], r["n"], r["variant"])) if pool else None


def multiplicity(observations: dict, rng: np.random.Generator) -> list[dict]:
    months = month_axis("2010-01", "2024-01")
    columns, ids = [], []
    for key, events in observations.items():
        dev = [e for e in events if e["split"] < 3]
        for endpoint in ("net2_atr", "hit_excess"):
            sums, _ = month_sums(dev, months, endpoint)
            denom = float(np.sqrt(np.sum(sums ** 2)))
            columns.append(sums / denom if denom > 0 else np.zeros(len(months)))
            ids.append((key, endpoint))
    matrix = np.column_stack(columns)
    observed = matrix.sum(axis=0)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(BOOTSTRAPS, len(months)))
    null = signs @ matrix
    max_null = np.max(null, axis=1)
    return [{"variant": key, "endpoint": endpoint, "t_cluster": float(observed[i]),
             "p_unadjusted": float((1 + np.sum(null[:, i] >= observed[i])) / (BOOTSTRAPS + 1)),
             "p_maxT_100": float((1 + np.sum(max_null >= observed[i])) / (BOOTSTRAPS + 1))}
            for i, (key, endpoint) in enumerate(ids)]


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def f(value, digits=2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and math.isfinite(value) else "—"


def report_text(rows, selected, diagnostics, coverage, adjustments, robustness, protocol_hash) -> str:
    lines = ["# Дополнительный поиск паттернов v6 — 4 сентября 2026", "",
             "## Что именно проверено", "",
             "50 заранее перечисленных в этой серии вариантов: 25 для H1-разворота в 22:00 UTC и 25 для D1-продолжения. Перебора пар, часов, горизонтов, стопов и тейков в этой серии нет. Все семь FX-мажоров включены; USDCAD имеет историю только с 2025 года и не участвует в подборе.", "",
             "Это повторное исследование уже просмотренной истории, а не новый независимый тест. Числа ниже не доказывают будущую доходность или вероятность 70%.", "",
             "### Базовые правила", "",
             "**H1, разворот.** К 22:00 UTC закончилась серия как минимум из двух одноцветных часовых свечей; движение последних двух ≥0,5 ATR20 по модулю; движение последних трёх ≥1 ATR20 в сторону последней свечи; закрытие последней свечи в крайних 5% её диапазона по направлению движения. Три свечи идут непрерывно. После роста прогнозируем падение, после падения — рост. Условный вход по open следующей H1 в 22:00, выход по close этой H1 перед 23:00.", "",
             "**D1, продолжение.** Диапазон ≥0,75 ATR20, тело ≥25% диапазона и ≥1,5 ATR20; хвост в сторону движения ≤20%; close находится в направленных крайних 20% диапазона предыдущих 100 D1 (или дальше). Покупка после роста, продажа после падения. Вход по open следующего D1, выход по close второго следующего D1. Это два торговых бара, не обязательно 48 часов.", "",
             "ATR20 — средний true range предыдущих 20 баров без сигнального. Все уровни и медианы рассчитываются только по уже закрытым барам. Часы трактуются как UTC согласно меткам локального кэша; отдельной проверки исторических часовых сдвигов источника здесь нет.", "",
             "## Протокол и ограничения", "",
             "- Единые календарные периоды для всех пар: Train 2010–2017, Validation 2018–2020, Calibration 2021–2023; OldTest 2024–26.08.2026. Исход целиком внутри своего периода. Новые бары с 27.08.2026 исключены до расчёта признаков.",
             "- Лучший вариант выбирается только по худшему из трёх средних результатов разработки с удвоенными издержками. Требуется минимум 60/25/25 наблюдений H1 или 40/15/15 D1. OldTest не участвует в выборе; базовый вариант тоже может победить.",
             "- Одна неперекрывающаяся позиция на пару и вариант. Между парами сигналы могут совпадать; для bootstrap используются общие календарные месяцы, а не независимые сделки.",
             "- Издержки: снимок spread + комиссия + slippage от 21.08.2026. Это НЕ исторические bid/ask, не реальные спреды в 22:00. Swap/финансирование и ограничения исполнения не включены. Для D1 есть переносы; для H1 особенно важна проверка времени rollover.",
             "- Точность = доля положительных движений от входа до выхода до издержек, нули считаются промахом. Доля плюсовых сделок после издержек — отдельный показатель. ATR-результат не является R-доходностью: стопа здесь нет. Долларовый доход и просадка портфеля не рассчитываются.",
             "- Интервалы: 4000 повторов bootstrap по общим месяцам. Дополнительно приближённый односторонний maxT sign-flip по 50 вариантам × 2 показателям разработки (среднее после 2× издержек и точность против 50%). Предполагается симметрия месячных сумм при нулевой гипотезе. Поправка НЕ охватывает все прежние серии поиска.", "",
             f"Хэш зафиксированного протокола: `{protocol_hash}`.", "", "## Победители разработки и исходные варианты", "",
             "В таблице OldTest — старая диагностическая история. Рост процента без достаточного числа наблюдений и устойчивого среднего не считается улучшением.", "",
             "| Вариант | Период | N | Верное направление | Плюс после затрат | Среднее ATR после затрат | При 2× затратах |",
             "|---|---|---:|---:|---:|---:|---:|",
             ]
    focus = list(dict.fromkeys(["H1:base", "D1:base"] + [s["variant"] for s in selected.values() if s]))
    by_key = {r["variant"]: r for r in rows}
    for key in focus:
        for name in (*SPLIT_NAMES, "Development"):
            r = diagnostics[key][name]
            lines.append(f"| {key} | {name} | {r['n']} | {f(r['hit_pct'])}% | {f(r['net_hit_pct'])}% | {f(r['net_atr'], 4)} | {f(r['net2_atr'], 4)} |")
    for tf, choice in selected.items():
        lines += ["", f"### {tf}: результат выбора", ""]
        if choice is None:
            lines.append("Ни один вариант не набрал минимальное число наблюдений по всем периодам.")
            continue
        key = choice["variant"]
        stats = diagnostics[key]["OldTest"]
        p = next(a for a in adjustments if a["variant"] == key and a["endpoint"] == "net2_atr")
        delta = diagnostics[key]["Development"].get("delta_ci_lo", math.nan), diagnostics[key]["Development"].get("delta_ci_hi", math.nan)
        lines += [f"Выбран **{key}: {choice['label']}**. Условия базового правила сохраняются полностью.", "",
                  f"Худшее среднее разработки при 2× затратах: {f(choice['development_floor2'], 4)} ATR. Минимум среднего при исключении одной пары: {f(choice['lopo_floor2'], 4)} ATR. Пар с ≥10 наблюдениями и положительным средним при 2× затратах: {choice['positive_pairs2']}. Экономический фильтр разработки пройден: {'да' if choice['economic_gate'] else 'нет'}.", "",
                  f"OldTest: {stats['n']} наблюдений, направление {f(stats['hit_pct'])}%; кластерный 95% интервал точности {f(stats['hit_cluster_lo'])}…{f(stats['hit_cluster_hi'])}%. Среднее {f(stats['net_atr'], 4)} ATR, кластерный 95% интервал {f(stats['net_ci_lo'], 4)}…{f(stats['net_ci_hi'], 4)} ATR.", "",
                  f"95% кластерный интервал добавки к базовому среднему на разработке: {f(delta[0], 4)}…{f(delta[1], 4)} ATR. Приближённое maxT p для положительного среднего при 2× затратах: {f(p['p_maxT_100'], 4)}. Это разведочный показатель, не подтверждение будущей прибыли."]
    lines += ["", "## Все 50 вариантов — без скрытия неудачных", "",
              "Ранжирование ниже фиксировано по семейству и порядку протокола, не по красивому результату OldTest. Минимум — худшее среднее трёх периодов разработки при 2× затратах.", "",
              "| Код | Дополнительное условие | Dev N | Dev точность | Мин. Dev ATR | Допуск N | OldTest N | OldTest точность | OldTest net ATR |",
              "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        old = diagnostics[r["variant"]]["OldTest"]
        lines.append(f"| {r['variant']} | {r['label']} | {r['n']} | {f(r['hit_pct'])}% | {f(r['development_floor2'], 4)} | {'да' if r['sample_gate'] else 'нет'} | {old['n']} | {f(old['hit_pct'])}% | {f(old['net_atr'], 4)} |")
    lines += ["", "## По парам: исходные правила и выбранные варианты на OldTest", "",
              "| Вариант | Пара | N | Точность | Среднее net ATR |", "|---|---|---:|---:|---:|"]
    for r in robustness:
        if r["variant"] in focus and r["kind"] == "pair" and r["period"] == "OldTest":
            lines.append(f"| {r['variant']} | {r['group']} | {r['n']} | {f(r['hit_pct'])}% | {f(r['net_atr'], 4)} |")
    lines += ["", "## Покрытие и воспроизводимость", "", "| Пара | TF | Баров (с прогревом) | Начало | Последний допустимый бар |", "|---|---|---:|---|---|"]
    for c in coverage:
        lines.append(f"| {c['symbol']} | {c['tf']} | {c['bars']} | {c['first'][:10]} | {c['last'][:10]} |")
    lines += ["", "Артефакты: `research/alternative_patterns_v6_2026-09-04/`: protocol.json, selection.json (сохранён до OldTest-статистики), development.csv, diagnostics.csv, observations.csv, multiplicity.csv, robustness.csv, coverage.csv. В robustness.csv есть разбиения по парам/годам и исключение одной пары/года. В наблюдениях сохранены время, направление, цены и использованный ATR.", "",
              "Запуск: `py research/alternative_pattern_search_v6.py --declare`, затем `py research/alternative_pattern_search_v6.py`. Повторное объявление протокола запрещено; повторный расчёт с тем же протоколом допустим. Все старые live/shadow-настройки остаются без изменений.", ""]
    return "\n".join(lines)


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    current = clean_json(protocol())
    canonical = json.loads(json.dumps(current))
    if args.declare:
        if protocol_path.exists():
            raise FileExistsError("Protocol already declared; do not overwrite a historical declaration")
        write_json(protocol_path, {"declared_utc": datetime.now(timezone.utc).isoformat(), "protocol": current})
        print(f"Declared {sum(map(len, RULES.values()))} fixed variants without reading outcomes: {protocol_path}")
        return
    declared = json.loads(protocol_path.read_text(encoding="utf-8"))
    if declared["protocol"] != canonical:
        raise ValueError("Protocol changed after declaration; create a separately documented experiment")
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    observations, coverage = collect(Path(args.cache), costs_source.load_costs(Path(args.costs)))
    rows = development_rows(observations)
    selected = {tf: select_development(rows, tf) for tf in RULES}
    write_json(out / "selection.json", {"selected_utc": datetime.now(timezone.utc).isoformat(), "protocol_hash": protocol_hash, "uses_OldTest": False, "selected": selected})
    write_csv(out / "development.csv", rows)
    print("Development selection frozen before OldTest diagnostics", flush=True)
    rng = np.random.default_rng(SEED)
    adjustments = multiplicity(observations, rng)
    diagnostics = {}
    robustness = []
    for key, events in observations.items():
        tf = key.split(":")[0]
        diagnostics[key] = {}
        for split, name in enumerate(SPLIT_NAMES):
            subset = [e for e in events if e["split"] == split]
            diagnostics[key][name] = describe(subset)
        for name, subset in (("Development", [e for e in events if e["split"] < 3]), ("OldTest", [e for e in events if e["split"] == 3])):
            months = month_axis("2010-01", "2024-01") if name == "Development" else month_axis("2024-01", "2026-09")
            base = [e for e in observations[f"{tf}:base"] if (e["split"] < 3) == (name == "Development")]
            diagnostics[key][name] = {**describe(subset), **cluster_bootstrap(subset, months, rng, base)}
            for field, groups in (("symbol", search.CORE_MAJORS), ("year", sorted({e["year"] for e in subset}))):
                for group in groups:
                    for excluded in (False, True):
                        part = [e for e in subset if (e[field] == group) != excluded]
                        kind = ("leave_one_" if excluded else "") + ("pair" if field == "symbol" else "year")
                        robustness.append({"variant": key, "period": name, "kind": kind, "group": group, **describe(part)})
    write_csv(out / "diagnostics.csv", [{"variant": key, "period": name, **stats} for key, periods in diagnostics.items() for name, stats in periods.items()])
    write_csv(out / "observations.csv", [e for events in observations.values() for e in events])
    write_csv(out / "coverage.csv", coverage)
    write_csv(out / "multiplicity.csv", adjustments)
    write_csv(out / "robustness.csv", robustness)
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(report_text(rows, selected, diagnostics, coverage, adjustments, robustness, protocol_hash), encoding="utf-8")
    print(json.dumps(clean_json({"selected": {tf: s["variant"] if s else None for tf, s in selected.items()}, "report": str(report), "economic_gate_count": sum(r["economic_gate"] for r in rows)}), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declare", action="store_true")
    parser.add_argument("--cache", default="x64/Release/data/mt5_cache")
    parser.add_argument("--costs", default="research/ic_markets_symbol_costs_2026-08-21.json")
    parser.add_argument("--out", default="research/alternative_patterns_v6_2026-09-04")
    parser.add_argument("--report", default="reports/alternative_pattern_search_v6_2026-09-04.md")
    run(parser.parse_args())
