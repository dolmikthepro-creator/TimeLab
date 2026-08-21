from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from bridge import mt5_time_pattern_bridge as bridge


WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт"]


def one_sided_mean_p_value(values: list[float]) -> float:
    if len(values) < 2:
        return 1.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    if variance <= 0.0:
        return 0.0 if mean > 0.0 else 1.0
    z_score = mean / math.sqrt(variance / len(values))
    return 0.5 * math.erfc(z_score / math.sqrt(2.0))


def add_fdr_q_values(rows: list[dict]) -> None:
    ordered = sorted(enumerate(rows), key=lambda item: float(item[1]["validation_p_value"]))
    running = 1.0
    for reverse_rank in range(len(ordered) - 1, -1, -1):
        original_index, row = ordered[reverse_rank]
        rank = reverse_rank + 1
        adjusted = min(1.0, float(row["validation_p_value"]) * len(ordered) / rank)
        running = min(running, adjusted)
        rows[original_index]["validation_fdr_q"] = running


def period_code(day: str, dev_end: str, validation_end: str, internal_test_end: str) -> str | None:
    if day <= dev_end:
        return "development"
    if day <= validation_end:
        return "validation"
    if day <= internal_test_end:
        return "internal_test"
    return None


def directional_pnls(raw_returns: list[float], direction: str, notional: float, cost: float) -> list[float]:
    multiplier = 1.0 if direction == "LONG" else -1.0
    return [value * multiplier * notional - cost for value in raw_returns]


def load_day_bars(cache_root: Path, symbol: str, timeframe: str, end_day: str) -> dict[str, dict[int, dict]]:
    bars = bridge.read_mt5_cache(cache_root, symbol, timeframe)
    out: dict[str, dict[int, dict]] = defaultdict(dict)
    for bar in bars:
        dt = datetime.fromtimestamp(int(bar["time"]) / 1000.0, tz=timezone.utc)
        day = dt.date().isoformat()
        if day > end_day or dt.weekday() >= 5:
            continue
        out[day][dt.hour * 60 + dt.minute] = bar
    complete_days = set(bridge.sufficiently_complete_intraday_days(out, bridge.TF_MINUTES[timeframe]))
    return {day: minute_bars for day, minute_bars in out.items() if day in complete_days}


def search_symbol(
    cache_root: Path,
    symbol: str,
    timeframe: str,
    dev_end: str,
    validation_end: str,
    internal_test_end: str,
    notional: float,
    cost: float,
    min_period_trades: int,
) -> list[dict]:
    tf_minutes = bridge.TF_MINUTES[timeframe]
    day_bars = load_day_bars(cache_root, symbol, timeframe, internal_test_end)
    days = sorted(day_bars)
    rows: list[dict] = []
    for weekday in range(5):
        weekday_days = [
            day for day in days
            if datetime.strptime(day, "%Y-%m-%d").weekday() == weekday
        ]
        for start_minute in range(bridge.LIQUID_START_MINUTE, bridge.LIQUID_END_MINUTE, tf_minutes):
            max_duration = min(12 * 60, bridge.LIQUID_END_MINUTE - start_minute)
            for duration in range(tf_minutes, max_duration + 1, tf_minutes):
                end_minute = start_minute + duration - tf_minutes
                returns = {"development": [], "validation": [], "internal_test": []}
                yearly_returns: dict[str, list[float]] = defaultdict(list)
                for day in weekday_days:
                    code = period_code(day, dev_end, validation_end, internal_test_end)
                    if code is None:
                        continue
                    first_bar = day_bars[day].get(start_minute)
                    last_bar = day_bars[day].get(end_minute)
                    if first_bar is None or last_bar is None or float(first_bar["open"]) <= 0.0:
                        continue
                    raw_return = (float(last_bar["close"]) - float(first_bar["open"])) / float(first_bar["open"])
                    returns[code].append(raw_return)
                    yearly_returns[day[:4]].append(raw_return)

                if any(len(returns[name]) < min_period_trades for name in returns):
                    continue
                direction = bridge.select_train_direction(returns["development"])
                metrics = {
                    name: bridge.sample_metrics(values, direction, notional, cost)
                    for name, values in returns.items()
                }
                if any(metrics[name]["ev"] <= 0.0 for name in metrics):
                    continue

                yearly_ev = []
                for values in yearly_returns.values():
                    if values:
                        yearly_ev.append(bridge.sample_metrics(values, direction, notional, cost)["ev"])
                positive_years_pct = 100.0 * sum(value > 0.0 for value in yearly_ev) / len(yearly_ev) if yearly_ev else 0.0
                if positive_years_pct < 60.0:
                    continue

                validation_pnls = directional_pnls(returns["validation"], direction, notional, cost)
                internal_pnls = directional_pnls(returns["internal_test"], direction, notional, cost)
                validation_p_value = one_sided_mean_p_value(validation_pnls + internal_pnls)
                minimum_ev = min(metrics[name]["ev"] for name in metrics)
                rows.append({
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "weekday": weekday,
                    "weekday_label": WEEKDAYS[weekday],
                    "start_minute": start_minute,
                    "duration_minutes": duration,
                    "window": f"{WEEKDAYS[weekday]} {bridge.format_minutes(start_minute)}-{bridge.format_minutes(start_minute + duration)}",
                    "direction": direction,
                    "development_trades": metrics["development"]["count"],
                    "development_ev_usd": round(metrics["development"]["ev"], 6),
                    "development_pf": round(metrics["development"]["pf"], 6),
                    "validation_trades": metrics["validation"]["count"],
                    "validation_ev_usd": round(metrics["validation"]["ev"], 6),
                    "validation_pf": round(metrics["validation"]["pf"], 6),
                    "internal_test_trades": metrics["internal_test"]["count"],
                    "internal_test_ev_usd": round(metrics["internal_test"]["ev"], 6),
                    "internal_test_pf": round(metrics["internal_test"]["pf"], 6),
                    "positive_years_pct": round(positive_years_pct, 2),
                    "worst_year_ev_usd": round(min(yearly_ev), 6),
                    "validation_p_value": validation_p_value,
                    "validation_fdr_q": 1.0,
                    "minimum_period_ev_usd": round(minimum_ev, 6),
                    "score": round(minimum_ev * math.sqrt(len(validation_pnls) + len(internal_pnls)), 6),
                    "analysis_mode": "weekday_time_windows",
                    "pattern_key": f"weekday_time_{weekday}_{start_minute}_{duration}",
                    "feature_suffix": "base",
                })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--timeframe", default="H1")
    parser.add_argument("--dev-end", default="2017-12-31")
    parser.add_argument("--validation-end", default="2019-12-31")
    parser.add_argument("--internal-test-end", default="2021-12-31")
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-period-trades", type=int, default=80)
    args = parser.parse_args()

    settings = {
        "commission_per_lot_usd": 7.0,
        "lot_notional_usd": 100000.0,
        "backtest_spread_bps": 0.8,
        "backtest_slippage_bps": 0.2,
    }
    notional = 5000.0
    cost = bridge.estimated_round_trip_cost(settings, notional)
    rows: list[dict] = []
    symbols = [value.strip().upper() for value in args.symbols.split(",") if value.strip()]
    for symbol in symbols:
        print(f"SEARCH {symbol} {args.timeframe}", flush=True)
        rows.extend(search_symbol(
            Path(args.cache_root), symbol, args.timeframe.upper(), args.dev_end,
            args.validation_end, args.internal_test_end, notional, cost, args.min_period_trades,
        ))
    add_fdr_q_values(rows)
    rows.sort(key=lambda row: (float(row["validation_fdr_q"]), -float(row["score"])))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["symbol"]
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(f"ROWS {len(rows)} OUTPUT {output}")
    for row in rows[:30]:
        print(
            row["window"], row["symbol"], row["direction"],
            "EV", row["development_ev_usd"], row["validation_ev_usd"], row["internal_test_ev_usd"],
            "PF", row["internal_test_pf"], "years", row["positive_years_pct"],
            "q", round(float(row["validation_fdr_q"]), 6),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
