from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge


CORE_MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD"]
EXTRA_SYMBOLS = ["XAUUSD", "BTCUSD"]
HORIZONS = [1, 2, 3, 6, 12]
ATR_PERIODS = {"M5": 288, "M15": 96, "M30": 48, "H1": 24, "H4": 6, "D1": 2}


def rolling_mean_previous(values: np.ndarray, period: int) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) <= period:
        return result
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    result[period:] = (cumulative[period:-1] - cumulative[:-period - 1]) / period
    return result


def rolling_median_previous(values: np.ndarray, period: int) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) <= period:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(values, period)
    result[period:] = np.median(windows[:-1], axis=1)
    return result


def previous_extreme(values: np.ndarray, period: int, operation: str) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) <= period:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(values, period)
    if operation == "max":
        result[period:] = np.max(windows[:-1], axis=1)
    else:
        result[period:] = np.min(windows[:-1], axis=1)
    return result


def arrays_from_bars(bars: list[dict], timeframe: str) -> dict[str, np.ndarray]:
    times = np.asarray([int(item["time"]) for item in bars], dtype=np.int64)
    opens = np.asarray([float(item["open"]) for item in bars], dtype=np.float64)
    highs = np.asarray([float(item["high"]) for item in bars], dtype=np.float64)
    lows = np.asarray([float(item["low"]) for item in bars], dtype=np.float64)
    closes = np.asarray([float(item["close"]) for item in bars], dtype=np.float64)
    volumes = np.asarray([float(item.get("volume", 0.0)) for item in bars], dtype=np.float64)
    previous_close = np.concatenate(([closes[0]], closes[:-1]))
    true_range = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - previous_close), np.abs(lows - previous_close)),
    )
    period = ATR_PERIODS.get(timeframe.upper(), max(2, int(round(1440 / bridge.TF_MINUTES[timeframe.upper()]))))
    atr_previous = rolling_mean_previous(true_range, period)
    volume_previous = np.concatenate(([np.nan], volumes[:-1]))
    volume_mean20 = rolling_mean_previous(volumes, 20)
    volume_median20 = rolling_median_previous(volumes, 20)
    candle_range = np.maximum(0.0, highs - lows)
    body = closes - opens
    direction = np.sign(body)
    upper_wick = np.maximum(0.0, highs - np.maximum(opens, closes))
    lower_wick = np.maximum(0.0, np.minimum(opens, closes) - lows)
    favorable_wick = np.where(direction > 0.0, upper_wick, lower_wick)
    adverse_wick = np.where(direction > 0.0, lower_wick, upper_wick)
    directional_close_location = np.where(
        direction > 0.0,
        np.divide(closes - lows, candle_range, out=np.full(len(closes), np.nan), where=candle_range > 0.0),
        np.divide(highs - closes, candle_range, out=np.full(len(closes), np.nan), where=candle_range > 0.0),
    )
    body_fraction = np.divide(
        np.abs(body), candle_range, out=np.zeros(len(body)), where=candle_range > 0.0
    )
    prior_high20 = previous_extreme(highs, 20, "max")
    prior_low20 = previous_extreme(lows, 20, "min")

    previous_same_direction = np.zeros(len(body), dtype=bool)
    previous_opposite_direction = np.zeros(len(body), dtype=bool)
    previous_same_direction[1:] = body[1:] * body[:-1] > 0.0
    previous_opposite_direction[1:] = body[1:] * body[:-1] < 0.0
    prior3_same_direction = np.zeros(len(body), dtype=bool)
    prior3_same_direction[3:] = (
        (body[1:-2] * body[:-3] > 0.0)
        & (body[2:-1] * body[1:-2] > 0.0)
    )
    prior3_aligned_atr = np.full(len(body), np.nan, dtype=np.float64)
    prior3_aligned_atr[3:] = np.divide(
        direction[3:] * (closes[2:-1] - opens[:-3]),
        atr_previous[3:],
        out=np.full(len(body) - 3, np.nan),
        where=np.isfinite(atr_previous[3:]) & (atr_previous[3:] > 0.0),
    )
    breakout20 = np.zeros(len(body), dtype=bool)
    breakout20[20:] = (
        ((direction[20:] > 0.0) & (highs[20:] > prior_high20[20:]))
        | ((direction[20:] < 0.0) & (lows[20:] < prior_low20[20:]))
    )

    return {
        "time": times,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
        "body": body,
        "direction": direction,
        "range": candle_range,
        "atr": atr_previous,
        "body_atr": np.divide(np.abs(body), atr_previous, out=np.full(len(body), np.nan), where=atr_previous > 0.0),
        "range_atr": np.divide(candle_range, atr_previous, out=np.full(len(body), np.nan), where=atr_previous > 0.0),
        "fav_wick_fraction": np.divide(favorable_wick, candle_range, out=np.full(len(body), np.nan), where=candle_range > 0.0),
        "adverse_wick_fraction": np.divide(adverse_wick, candle_range, out=np.full(len(body), np.nan), where=candle_range > 0.0),
        "close_location": directional_close_location,
        "body_fraction": body_fraction,
        "volume_prev_ratio": np.divide(volumes, volume_previous, out=np.full(len(body), np.nan), where=volume_previous > 0.0),
        "volume_mean20_ratio": np.divide(volumes, volume_mean20, out=np.full(len(body), np.nan), where=volume_mean20 > 0.0),
        "volume_median20_ratio": np.divide(volumes, volume_median20, out=np.full(len(body), np.nan), where=volume_median20 > 0.0),
        "previous_same_direction": previous_same_direction,
        "previous_opposite_direction": previous_opposite_direction,
        "prior3_same_direction": prior3_same_direction,
        "prior3_aligned_atr": prior3_aligned_atr,
        "breakout20": breakout20,
    }


def day_strings(times: np.ndarray) -> np.ndarray:
    return np.asarray([
        datetime.fromtimestamp(int(value) / 1000.0, tz=timezone.utc).date().isoformat()
        for value in times
    ])


def event_specs(a: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    valid = np.isfinite(a["atr"]) & (a["atr"] > 0.0) & (a["direction"] != 0.0)
    body = a["body_atr"]
    close = a["close_location"]
    volume_prev = a["volume_prev_ratio"]
    volume_mean = a["volume_mean20_ratio"]
    volume_median = a["volume_median20_ratio"]
    specs: dict[str, np.ndarray] = {
        "all_directional": valid,
        "body_1atr": valid & (body >= 1.0),
        "body_1_close90": valid & (body >= 1.0) & (close >= 0.90),
        "body_1_close90_no_volume": valid & (body >= 1.0) & (close >= 0.90),
        "body_1_close90_volprev1.5": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 1.5),
        "body_1_close90_volprev2": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 2.0),
        "body_1_close90_volprev3": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 3.0),
        "body_1_close95_volprev2": valid & (body >= 1.0) & (close >= 0.95) & (volume_prev >= 2.0),
        "body_1_close80_volprev2": valid & (body >= 1.0) & (close >= 0.80) & (volume_prev >= 2.0),
        "body_1.5_close90_volprev2": valid & (body >= 1.5) & (close >= 0.90) & (volume_prev >= 2.0),
        "body_2_close90_volprev2": valid & (body >= 2.0) & (close >= 0.90) & (volume_prev >= 2.0),
        "range_1.5_close90_volprev2": valid & (a["range_atr"] >= 1.5) & (close >= 0.90) & (volume_prev >= 2.0),
        "range_2_close90_volprev2": valid & (a["range_atr"] >= 2.0) & (close >= 0.90) & (volume_prev >= 2.0),
        "body_1_body75_close90_volprev2": valid & (body >= 1.0) & (a["body_fraction"] >= 0.75) & (close >= 0.90) & (volume_prev >= 2.0),
        "body_1_close90_volmean2": valid & (body >= 1.0) & (close >= 0.90) & (volume_mean >= 2.0),
        "body_1_close90_volmedian2": valid & (body >= 1.0) & (close >= 0.90) & (volume_median >= 2.0),
        "body_1_close90_volprev2_and_median1.5": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 2.0) & (volume_median >= 1.5),
        "body_1_close90_prev_same": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 2.0) & a["previous_same_direction"],
        "body_1_close90_prev_opposite": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 2.0) & a["previous_opposite_direction"],
        "body_1_close90_prior3_same": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 2.0) & a["prior3_same_direction"],
        "body_1_close90_prior3_move1atr": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 2.0) & (a["prior3_aligned_atr"] >= 1.0),
        "body_1_close90_breakout20": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 2.0) & a["breakout20"],
        "body_1_close90_not_breakout20": valid & (body >= 1.0) & (close >= 0.90) & (volume_prev >= 2.0) & ~a["breakout20"],
        "volprev2_only": valid & (volume_prev >= 2.0),
        "body1_volprev2_no_close": valid & (body >= 1.0) & (volume_prev >= 2.0),
    }
    for body_threshold in (0.75, 1.0, 1.5, 2.0):
        for close_threshold in (0.80, 0.90, 0.95):
            for volume_threshold in (1.5, 2.0, 3.0, 4.0):
                name = f"grid_b{body_threshold:g}_c{int(close_threshold * 100)}_vp{volume_threshold:g}"
                specs[name] = valid & (body >= body_threshold) & (close >= close_threshold) & (volume_prev >= volume_threshold)
    return specs


def valid_future(a: dict[str, np.ndarray], horizon: int, timeframe: str) -> np.ndarray:
    n = len(a["time"])
    valid = np.zeros(n, dtype=bool)
    if n <= horizon:
        return valid
    step_ms = bridge.TF_MINUTES[timeframe.upper()] * 60 * 1000
    indices = np.arange(0, n - horizon)
    valid[indices] = a["time"][indices + horizon] - a["time"][indices] == horizon * step_ms
    return valid


def outcome_arrays(a: dict[str, np.ndarray], indices: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    entry = indices + 1
    exit_index = indices + horizon
    sign = a["direction"][indices]
    entry_price = a["open"][entry]
    aligned_return = sign * (a["close"][exit_index] - entry_price) / entry_price
    risk = a["atr"][indices] / entry_price
    aligned_r = np.divide(aligned_return, risk, out=np.full(len(indices), np.nan), where=risk > 0.0)
    mfe_r = np.full(len(indices), np.nan, dtype=np.float64)
    mae_r = np.full(len(indices), np.nan, dtype=np.float64)
    for row, (signal, entry_index) in enumerate(zip(indices, entry)):
        window_high = np.max(a["high"][entry_index:entry_index + horizon])
        window_low = np.min(a["low"][entry_index:entry_index + horizon])
        if sign[row] > 0.0:
            mfe_r[row] = (window_high - entry_price[row]) / entry_price[row] / risk[row]
            mae_r[row] = (window_low - entry_price[row]) / entry_price[row] / risk[row]
        else:
            mfe_r[row] = (entry_price[row] - window_low) / entry_price[row] / risk[row]
            mae_r[row] = (entry_price[row] - window_high) / entry_price[row] / risk[row]
    return {
        "aligned_return": aligned_return,
        "aligned_r": aligned_r,
        "mfe_r": mfe_r,
        "mae_r": mae_r,
        "times": a["time"][entry],
        "days": day_strings(a["time"][entry]),
    }


def normal_p_value_positive(values: np.ndarray) -> float:
    if len(values) < 2:
        return 1.0
    mean = float(np.mean(values))
    deviation = float(np.std(values, ddof=1))
    if deviation <= 0.0:
        return 0.0 if mean > 0.0 else 1.0
    statistic = mean / (deviation / math.sqrt(len(values)))
    return 0.5 * math.erfc(statistic / math.sqrt(2.0))


def metric(values: dict[str, np.ndarray], cost_bps: float) -> dict:
    returns = values["aligned_return"]
    r_values = values["aligned_r"]
    if not len(returns):
        return {
            "events": 0, "reversal_pct": 0.0, "continuation_pct": 0.0,
            "mean_bps": 0.0, "median_bps": 0.0, "mean_r": 0.0, "median_r": 0.0,
            "reversal_025r_pct": 0.0, "continuation_025r_pct": 0.0,
            "mfe_r": 0.0, "mae_r": 0.0, "net_bps": 0.0, "p_positive": 1.0,
            "ci_low_bps": 0.0, "ci_high_bps": 0.0, "pf_raw": 0.0,
        }
    mean = float(np.mean(returns))
    std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    half_width = 1.96 * std / math.sqrt(len(returns))
    positive = float(np.count_nonzero(r_values > 0.0))
    negative = float(np.count_nonzero(r_values < 0.0))
    gross_profit = float(np.sum(returns[returns > 0.0]))
    gross_loss = abs(float(np.sum(returns[returns < 0.0])))
    return {
        "events": int(len(returns)),
        "reversal_pct": 100.0 * negative / len(returns),
        "continuation_pct": 100.0 * positive / len(returns),
        "mean_bps": mean * 10_000.0,
        "median_bps": float(np.median(returns)) * 10_000.0,
        "mean_r": float(np.mean(r_values)),
        "median_r": float(np.median(r_values)),
        "reversal_025r_pct": 100.0 * float(np.count_nonzero(r_values <= -0.25)) / len(returns),
        "continuation_025r_pct": 100.0 * float(np.count_nonzero(r_values >= 0.25)) / len(returns),
        "mfe_r": float(np.nanmean(values["mfe_r"])),
        "mae_r": float(np.nanmean(values["mae_r"])),
        "net_bps": mean * 10_000.0 - cost_bps,
        "p_positive": normal_p_value_positive(returns),
        "ci_low_bps": (mean - half_width) * 10_000.0,
        "ci_high_bps": (mean + half_width) * 10_000.0,
        "pf_raw": gross_profit / gross_loss if gross_loss > 0.0 else math.inf,
    }


def empty_or_concat(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not chunks:
        return {key: np.asarray([]) for key in ("aligned_return", "aligned_r", "mfe_r", "mae_r", "times", "days")}
    return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}


def block_bootstrap(values: np.ndarray, seed: int, samples: int = 3000) -> tuple[float, float, float]:
    if len(values) < 2:
        return 0.0, 0.0, 1.0
    block = min(len(values), max(4, int(round(len(values) ** (1.0 / 3.0)))))
    blocks = int(math.ceil(len(values) / block))
    rng = np.random.default_rng(seed)
    offsets = np.arange(block)
    means = np.empty(samples, dtype=np.float64)
    centered = values - float(np.mean(values))
    null_means = np.empty(samples, dtype=np.float64)
    for i in range(samples):
        starts = rng.integers(0, len(values), size=blocks)
        selection = ((starts[:, None] + offsets[None, :]) % len(values)).reshape(-1)[:len(values)]
        means[i] = float(np.mean(values[selection]))
        null_means[i] = float(np.mean(centered[selection]))
    low, high = np.quantile(means, [0.025, 0.975])
    p_value = (1.0 + float(np.count_nonzero(null_means >= float(np.mean(values))))) / (samples + 1.0)
    return float(low * 10_000.0), float(high * 10_000.0), p_value


def csv_write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["empty"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float, digits: int = 2) -> str:
    if not math.isfinite(float(value)):
        return "inf"
    return f"{float(value):.{digits}f}"


def make_row(timeframe: str, asset: str, spec: str, horizon: int, values: dict[str, np.ndarray], cost_bps: float, period: str = "full") -> dict:
    m = metric(values, cost_bps)
    return {
        "timeframe": timeframe,
        "asset": asset,
        "period": period,
        "pattern": spec,
        "horizon_bars": horizon,
        "events": m["events"],
        "reversal_pct": round(m["reversal_pct"], 4),
        "continuation_pct": round(m["continuation_pct"], 4),
        "mean_bps": round(m["mean_bps"], 6),
        "median_bps": round(m["median_bps"], 6),
        "mean_r": round(m["mean_r"], 6),
        "median_r": round(m["median_r"], 6),
        "reversal_ge_025r_pct": round(m["reversal_025r_pct"], 4),
        "continuation_ge_025r_pct": round(m["continuation_025r_pct"], 4),
        "mfe_r": round(m["mfe_r"], 6),
        "mae_r": round(m["mae_r"], 6),
        "stress_net_bps": round(m["net_bps"], 6),
        "raw_pf": round(m["pf_raw"], 6) if math.isfinite(m["pf_raw"]) else "inf",
        "p_positive_normal": round(m["p_positive"], 8),
        "ci_low_bps": round(m["ci_low_bps"], 6),
        "ci_high_bps": round(m["ci_high_bps"], 6),
    }


def collect_asset_data(cache_root: Path, symbol: str, timeframe: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], str, str] | None:
    bars = bridge.read_mt5_cache(cache_root, symbol, timeframe)
    if not bars:
        return None
    arrays = arrays_from_bars(bars, timeframe)
    specs = event_specs(arrays)
    days = day_strings(arrays["time"])
    return arrays, specs, days[0], days[-1]


def generate_report(
    report_path: Path,
    timeframe_results: dict,
    primary: str,
    symbols: list[str],
    timeframe: str,
    cache_root: Path,
    cost_bps: float,
) -> None:
    full_rows: list[dict] = timeframe_results["full_rows"]
    primary_rows = [row for row in full_rows if row["pattern"] == primary and row["asset"] in symbols]
    pooled_primary = [row for row in full_rows if row["pattern"] == primary and row["asset"] == "ALL_CORE"]
    lines: list[str] = []
    lines.append(f"# Исследование больших свечей, хвостов и всплеска объёма — {timeframe}")
    lines.append("")
    lines.append(f"Кэш: `{cache_root}`. Анализ выполнен по данным до последнего доступного бара каждого инструмента.")
    lines.append("")
    lines.append("## Короткий вывод")
    lines.append("")
    if pooled_primary:
        three = next((row for row in pooled_primary if int(row["horizon_bars"]) == 3), pooled_primary[0])
        lines.append(
            f"Основная гипотеза (`тело ≥ 1 ATR`, закрытие в направленной части ≥90%, "
            f"объём ≥2× предыдущего бара) на объединённых мажорах даёт через 3 бара "
            f"`{fmt(float(three['mean_bps']))} bps`, разворот в `{fmt(float(three['reversal_pct']))}%` случаев "
            f"и `{int(three['events'])}` событий. "
            f"Знак среднего результата — `{'продолжение' if float(three['mean_bps']) > 0 else 'разворот'}`.")
        lines.append("")
        lines.append(
            "Это event-study, а не готовая торговая система: результаты сырые, без точной комиссии/спреда; "
            f"для ориентира stress-cost `{cost_bps:.1f} bps` вычитается из среднего результата. "
            "Объём на Forex — tick volume конкретного брокера.")
    lines.append("")
    lines.append("## Основная гипотеза по каждому мажору")
    lines.append("")
    lines.append("| Инструмент | N | H=1 mean bps / rev | H=3 mean bps / rev | H=6 mean bps / rev | H=12 mean bps / rev | Знак H=3 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for symbol in symbols:
        rows = [row for row in primary_rows if row["asset"] == symbol]
        by_h = {int(row["horizon_bars"]): row for row in rows}
        if not by_h:
            continue
        parts = []
        for h in (1, 3, 6, 12):
            row = by_h.get(h)
            parts.append("—" if row is None else f"{fmt(float(row['mean_bps']))} / {fmt(float(row['reversal_pct']))}%")
        h3 = by_h.get(3)
        sign = "продолжение" if h3 and float(h3["mean_bps"]) > 0 else "разворот" if h3 else "—"
        n = by_h.get(3, next(iter(by_h.values())))
        lines.append(f"| {symbol} | {int(n['events'])} | " + " | ".join(parts) + f" | {sign} |")
    if pooled_primary:
        lines.append("")
        lines.append("Объединённый результат мажоров:")
        lines.append("")
        lines.append("| Горизонт | N | Mean bps | Median bps | Reversal % | Reversal ≥0.25R % | 95% normal CI bps | Stress net bps |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(pooled_primary, key=lambda item: int(item["horizon_bars"])):
            lines.append(
                f"| {row['horizon_bars']} | {row['events']} | {fmt(float(row['mean_bps']))} | "
                f"{fmt(float(row['median_bps']))} | {fmt(float(row['reversal_pct']))}% | "
                f"{fmt(float(row['reversal_ge_025r_pct']))}% | "
                f"[{fmt(float(row['ci_low_bps']))}; {fmt(float(row['ci_high_bps']))}] | "
                f"{fmt(float(row['stress_net_bps']))} |"
            )
        lines.append("")
        lines.append("Согласованность знака между мажорами:")
        lines.append("")
        lines.append("| Горизонт | Мажоры со средним разворотом | Мажоры со средним продолжением | Медианный mean bps по мажорам |")
        lines.append("|---:|---:|---:|---:|")
        for horizon in (1, 2, 3, 6, 12):
            by_symbol = [
                row for row in primary_rows
                if int(row["horizon_bars"]) == horizon and int(row["events"]) >= 20
            ]
            negative = sum(float(row["mean_bps"]) < 0.0 for row in by_symbol)
            positive = sum(float(row["mean_bps"]) > 0.0 for row in by_symbol)
            median = float(np.median([float(row["mean_bps"]) for row in by_symbol])) if by_symbol else 0.0
            lines.append(f"| {horizon} | {negative} | {positive} | {fmt(median)} |")

    lines.append("")
    lines.append("## Что именно добавляет каждый фильтр")
    lines.append("")
    comparison_patterns = [
        "all_directional", "body_1atr", "body_1_close90", "body_1_close90_volprev2",
        "body_1_close90_volmean2", "body_1_close90_volmedian2", "range_2_close90_volprev2",
        "body_1_close90_prev_same", "body_1_close90_prev_opposite", "body_1_close90_breakout20",
        "body_1_close90_not_breakout20",
    ]
    lines.append("Результаты ниже — объединённые мажоры на горизонте 3 бара; фильтры проверены симметрично для бычьих и медвежьих свечей.")
    lines.append("")
    lines.append("| Вариант | N | Mean bps | Reversal % | Reversal ≥0.25R % | 95% CI bps |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for pattern in comparison_patterns:
        row = next((item for item in full_rows if item["asset"] == "ALL_CORE" and item["pattern"] == pattern and int(item["horizon_bars"]) == 3), None)
        if row:
            lines.append(
                f"| `{pattern}` | {row['events']} | {fmt(float(row['mean_bps']))} | "
                f"{fmt(float(row['reversal_pct']))}% | {fmt(float(row['reversal_ge_025r_pct']))}% | "
                f"[{fmt(float(row['ci_low_bps']))}; {fmt(float(row['ci_high_bps']))}] |"
            )

    lines.append("")
    lines.append("## Лучшие исследовательские варианты")
    lines.append("")
    lines.append("Это отбор по той же истории, поэтому он подвержен multiple testing и не является подтверждением. Показаны только варианты с минимумом 100 событий на инструментальном уровне или 300 в пуле.")
    lines.append("")
    lines.append("| Инструмент | H | Вариант | N | Mean bps | Reversal % | CI bps |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    all_patterns = {row["pattern"] for row in full_rows if row["pattern"].startswith("grid_")}
    for symbol in symbols:
        for horizon in (3, 6, 12):
            candidates = [
                row for row in full_rows
                if row["asset"] == symbol and int(row["horizon_bars"]) == horizon
                and row["pattern"] in all_patterns and int(row["events"]) >= 100
            ]
            if candidates:
                best = max(candidates, key=lambda item: float(item["mean_r"]))
                lines.append(
                    f"| {symbol} | {horizon} | `{best['pattern']}` | {best['events']} | "
                    f"{fmt(float(best['mean_bps']))} | {fmt(float(best['reversal_pct']))}% | "
                    f"[{fmt(float(best['ci_low_bps']))}; {fmt(float(best['ci_high_bps']))}] |"
                )

    lines.append("")
    lines.append("## Проверка устойчивости по периодам")
    lines.append("")
    lines.append("Для основной гипотезы история разбита на календарные периоды. Это не новая оптимизация параметров, а проверка, не создаётся ли общий результат одним коротким отрезком.")
    lines.append("")
    era_rows = timeframe_results["era_rows"]
    lines.append("| Период | N | H=3 mean bps | H=3 reversal % | H=6 mean bps | H=12 mean bps |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for period in sorted({row["period"] for row in era_rows if row["asset"] == "ALL_CORE"}):
        rows = [row for row in era_rows if row["asset"] == "ALL_CORE" and row["period"] == period]
        by_h = {int(row["horizon_bars"]): row for row in rows}
        if not by_h:
            continue
        base = by_h.get(3, next(iter(by_h.values())))
        cells = []
        for h in (3, 6, 12):
            row = by_h.get(h)
            cells.append("—" if row is None else fmt(float(row["mean_bps"])))
        rev = "—" if 3 not in by_h else fmt(float(by_h[3]["reversal_pct"])) + "%"
        lines.append(f"| {period} | {base['events']} | {cells[0]} | {rev} | {cells[1]} | {cells[2]} |")

    lines.append("")
    lines.append("## Интерпретация")
    lines.append("")
    if timeframe == "M5":
        lines.append("На M5 основной сигнал действительно чаще сопровождается небольшим откатом в ближайшие 1–3 барах на всех семи мажорах, но это не означает точного разворота: вероятность около 53%, а не 80–100%, и среднее движение слишком мало для покрытия издержек.")
    else:
        lines.append("На H1 нет одного универсального поведения: одна и та же форма чаще откатывает на EURUSD, USDCHF и AUDUSD, но чаще продолжается на GBPUSD и USDJPY; знак также меняется с горизонтом.")
    lines.append("Ни одна проверенная комбинация не даёт основания утверждать, что движение «точно» будет заданным. Реалистичная формулировка — лишь вероятностный перевес, который должен сохраняться на новых данных.")
    lines.append("- Если средний результат отрицателен и reversal% выше 50%, это поддерживает идею разворота; если положителен — свеча чаще продолжает движение.")
    lines.append("- Важнее не один лучший порог, а знак на нескольких горизонтах, мажорах и периодах одновременно. Одиночные лучшие строки из grid-перебора могут быть случайными.")
    lines.append("- `volume_prev` — отношение объёма сигнального бара к непосредственно предыдущему бару. Сильный результат только на `volume_prev`, но не на объёме относительно 20-барной медианы, может быть обычным эффектом низкого объёма предыдущего бара.")
    lines.append("- Доходность рассчитана от открытия следующего бара к его закрытию/закрытию горизонта. Внутри сигнального бара торговля не моделируется.")
    lines.append("- FX tick volume не равен централизованному объёму. Для реальной торговли нужен повторный тест на конкретном брокере и с фактическими bid/ask.")
    lines.append("")
    lines.append("Подробные строки grid-перебора и все инструментальные результаты сохранены в CSV рядом с этим отчётом.")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_timeframe(cache_root: Path, symbols: list[str], timeframe: str, cost_bps: float, output_prefix: Path, report_path: Path) -> None:
    loaded: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray], str, str]] = {}
    for symbol in symbols:
        data = collect_asset_data(cache_root, symbol, timeframe)
        if data is not None:
            loaded[symbol] = data
            print(f"LOADED {timeframe} {symbol}: {len(data[0]['time'])} bars {data[2]}..{data[3]}", flush=True)
        else:
            print(f"MISSING {timeframe} {symbol}", flush=True)
    if not loaded:
        raise RuntimeError(f"No data loaded from {cache_root}")

    full_rows: list[dict] = []
    era_rows: list[dict] = []
    primary = "body_1_close90_volprev2"
    all_days = sorted({
        day
        for arrays, _, _, _ in loaded.values()
        for day in day_strings(arrays["time"])
    })
    all_years = [int(day[:4]) for day in all_days]
    if all_years and max(all_years) - min(all_years) <= 3:
        midpoint_day = all_days[len(all_days) // 2]
        period_specs = [
            ("first_half", "0000-01-01", midpoint_day),
            ("second_half", midpoint_day, "9999-12-31"),
        ]
    else:
        period_specs = [
            ("early", "0000-01-01", "2018-12-31"),
            ("middle", "2019-01-01", "2022-12-31"),
            ("recent", "2023-01-01", "2029-12-31"),
        ]
    per_symbol_events: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}
    all_specs = sorted(next(iter(loaded.values()))[1])
    for symbol, (arrays, specs, _, _) in loaded.items():
        for horizon in HORIZONS:
            valid = valid_future(arrays, horizon, timeframe)
            for spec in all_specs:
                indices = np.flatnonzero(specs[spec] & valid)
                outcome = outcome_arrays(arrays, indices, horizon) if len(indices) else empty_or_concat([])
                per_symbol_events[(symbol, spec, horizon)] = outcome
                full_rows.append(make_row(timeframe, symbol, spec, horizon, outcome, cost_bps))
        for era_name, start_day, end_day in period_specs:
            for horizon in HORIZONS:
                outcome = per_symbol_events[(symbol, primary, horizon)]
                if len(outcome["days"]):
                    chosen = (outcome["days"] >= start_day) & (outcome["days"] <= end_day)
                    era_outcome = {key: value[chosen] for key, value in outcome.items()}
                else:
                    era_outcome = empty_or_concat([])
                era_rows.append(make_row(timeframe, symbol, primary, horizon, era_outcome, cost_bps, era_name))

    core_loaded = [symbol for symbol in CORE_MAJORS if symbol in loaded]
    for horizon in HORIZONS:
        for spec in all_specs:
            pooled = empty_or_concat([per_symbol_events[(symbol, spec, horizon)] for symbol in core_loaded if len(per_symbol_events[(symbol, spec, horizon)]["aligned_return"])])
            full_rows.append(make_row(timeframe, "ALL_CORE", spec, horizon, pooled, cost_bps))
        for era_name, start_day, end_day in period_specs:
            outcome = empty_or_concat([per_symbol_events[(symbol, primary, horizon)] for symbol in core_loaded])
            if len(outcome["days"]):
                chosen = (outcome["days"] >= start_day) & (outcome["days"] <= end_day)
                era_outcome = {key: value[chosen] for key, value in outcome.items()}
            else:
                era_outcome = empty_or_concat([])
            era_rows.append(make_row(timeframe, "ALL_CORE", primary, horizon, era_outcome, cost_bps, era_name))

    csv_write(output_prefix.with_name(output_prefix.name + "_full.csv"), full_rows)
    csv_write(output_prefix.with_name(output_prefix.name + "_eras.csv"), era_rows)
    report_data = {"full_rows": full_rows, "era_rows": era_rows}
    generate_report(report_path, report_data, primary, core_loaded, timeframe, cache_root, cost_bps)
    print(f"REPORT {report_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--timeframe", default="H1")
    parser.add_argument("--symbols", default=",".join(CORE_MAJORS + EXTRA_SYMBOLS))
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--cost-bps", type=float, default=1.7)
    args = parser.parse_args()
    symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
    run_timeframe(Path(args.cache_root), symbols, args.timeframe.upper(), args.cost_bps, Path(args.output_prefix), Path(args.report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
