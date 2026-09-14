from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge


CORE_MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD"]
TIMEFRAMES = ["M1", "M2", "M5", "M15", "M30", "H1", "H4", "D1"]
HORIZONS = [1, 2, 3, 6, 12]
ATR_PERIOD = 20
DAY_MS = 24 * 60 * 60 * 1000


@dataclass(frozen=True)
class Pattern:
    key: str
    label: str
    hypothesis: str
    mask: np.ndarray
    prediction: np.ndarray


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


def previous_extreme(values: np.ndarray, period: int, use_max: bool) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) <= period:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(values, period)
    operation = np.max if use_max else np.min
    result[period:] = operation(windows[:-1], axis=1)
    return result


def arrays_from_bars(bars: list[dict]) -> dict[str, np.ndarray]:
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
    atr = rolling_mean_previous(true_range, ATR_PERIOD)
    candle_range = np.maximum(0.0, highs - lows)
    body = closes - opens
    direction = np.sign(body)
    upper_wick = np.maximum(0.0, highs - np.maximum(opens, closes))
    lower_wick = np.maximum(0.0, np.minimum(opens, closes) - lows)
    upper_fraction = np.divide(
        upper_wick, candle_range, out=np.full(len(bars), np.nan), where=candle_range > 0.0
    )
    lower_fraction = np.divide(
        lower_wick, candle_range, out=np.full(len(bars), np.nan), where=candle_range > 0.0
    )
    body_fraction = np.divide(
        np.abs(body), candle_range, out=np.full(len(bars), np.nan), where=candle_range > 0.0
    )
    close_position = np.divide(
        closes - lows, candle_range, out=np.full(len(bars), np.nan), where=candle_range > 0.0
    )
    direction_close = np.where(
        direction > 0.0,
        close_position,
        1.0 - close_position,
    )
    range_atr = np.divide(
        candle_range, atr, out=np.full(len(bars), np.nan), where=atr > 0.0
    )
    body_atr = np.divide(
        np.abs(body), atr, out=np.full(len(bars), np.nan), where=atr > 0.0
    )
    previous_volume = np.concatenate(([np.nan], volumes[:-1]))
    volume_mean20 = rolling_mean_previous(volumes, 20)
    volume_median20 = rolling_median_previous(volumes, 20)
    volume_prev_ratio = np.divide(
        volumes, previous_volume, out=np.full(len(bars), np.nan), where=previous_volume > 0.0
    )
    volume_mean_ratio = np.divide(
        volumes, volume_mean20, out=np.full(len(bars), np.nan), where=volume_mean20 > 0.0
    )
    volume_median_ratio = np.divide(
        volumes, volume_median20, out=np.full(len(bars), np.nan), where=volume_median20 > 0.0
    )
    prior_high20 = previous_extreme(highs, 20, True)
    prior_low20 = previous_extreme(lows, 20, False)
    prior_move3 = np.full(len(bars), np.nan, dtype=np.float64)
    prior_move3[3:] = np.divide(
        closes[2:-1] - opens[:-3],
        atr[3:],
        out=np.full(len(bars) - 3, np.nan),
        where=atr[3:] > 0.0,
    )
    run3_same = np.zeros(len(bars), dtype=bool)
    run3_same[2:] = (body[2:] * body[1:-1] > 0.0) & (body[1:-1] * body[:-2] > 0.0)
    run3_move = np.full(len(bars), np.nan, dtype=np.float64)
    run3_move[2:] = np.divide(
        closes[2:] - opens[:-2],
        atr[2:],
        out=np.full(len(bars) - 2, np.nan),
        where=atr[2:] > 0.0,
    )
    previous_body = np.concatenate(([np.nan], body[:-1]))
    previous_open = np.concatenate(([np.nan], opens[:-1]))
    previous_close_body = np.concatenate(([np.nan], closes[:-1]))
    previous_high = np.concatenate(([np.nan], highs[:-1]))
    previous_low = np.concatenate(([np.nan], lows[:-1]))
    return {
        "time": times,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
        "atr": atr,
        "range": candle_range,
        "body": body,
        "direction": direction,
        "upper_wick_fraction": upper_fraction,
        "lower_wick_fraction": lower_fraction,
        "body_fraction": body_fraction,
        "close_position": close_position,
        "direction_close": direction_close,
        "range_atr": range_atr,
        "body_atr": body_atr,
        "volume_prev_ratio": volume_prev_ratio,
        "volume_mean_ratio": volume_mean_ratio,
        "volume_median_ratio": volume_median_ratio,
        "prior_high20": prior_high20,
        "prior_low20": prior_low20,
        "prior_move3": prior_move3,
        "run3_same": run3_same,
        "run3_move": run3_move,
        "previous_body": previous_body,
        "previous_open": previous_open,
        "previous_close_body": previous_close_body,
        "previous_high": previous_high,
        "previous_low": previous_low,
    }


def build_patterns(a: dict[str, np.ndarray]) -> list[Pattern]:
    n = len(a["time"])
    valid = (
        np.isfinite(a["atr"])
        & (a["atr"] > 0.0)
        & np.isfinite(a["range_atr"])
        & (a["range"] > 0.0)
    )
    lower_dominant = a["lower_wick_fraction"] > a["upper_wick_fraction"]
    upper_dominant = a["upper_wick_fraction"] > a["lower_wick_fraction"]
    loose_lower = valid & (a["range_atr"] >= 0.75) & lower_dominant & (a["lower_wick_fraction"] >= 0.50)
    loose_upper = valid & (a["range_atr"] >= 0.75) & upper_dominant & (a["upper_wick_fraction"] >= 0.50)
    mid_lower = loose_lower & (a["close_position"] >= 0.50)
    mid_upper = loose_upper & (a["close_position"] <= 0.50)
    edge_lower = loose_lower & (a["close_position"] >= 0.75)
    edge_upper = loose_upper & (a["close_position"] <= 0.25)
    edge65_lower = loose_lower & (a["close_position"] >= 0.65)
    edge65_upper = loose_upper & (a["close_position"] <= 0.35)
    edge85_lower = loose_lower & (a["close_position"] >= 0.85)
    edge85_upper = loose_upper & (a["close_position"] <= 0.15)
    wick40_edge_lower = valid & (a["range_atr"] >= 0.75) & lower_dominant & (a["lower_wick_fraction"] >= 0.40) & (a["close_position"] >= 0.75)
    wick40_edge_upper = valid & (a["range_atr"] >= 0.75) & upper_dominant & (a["upper_wick_fraction"] >= 0.40) & (a["close_position"] <= 0.25)
    wick60_edge_lower = valid & (a["range_atr"] >= 0.75) & lower_dominant & (a["lower_wick_fraction"] >= 0.60) & (a["close_position"] >= 0.75)
    wick60_edge_upper = valid & (a["range_atr"] >= 0.75) & upper_dominant & (a["upper_wick_fraction"] >= 0.60) & (a["close_position"] <= 0.25)
    strict_lower = (
        valid
        & (a["range_atr"] >= 1.0)
        & (a["lower_wick_fraction"] >= 0.60)
        & (a["upper_wick_fraction"] <= 0.10)
        & (a["body_fraction"] <= 0.30)
        & (a["close_position"] >= 0.70)
    )
    strict_upper = (
        valid
        & (a["range_atr"] >= 1.0)
        & (a["upper_wick_fraction"] >= 0.60)
        & (a["lower_wick_fraction"] <= 0.10)
        & (a["body_fraction"] <= 0.30)
        & (a["close_position"] <= 0.30)
    )
    false_lower = (
        valid
        & np.isfinite(a["prior_low20"])
        & (a["low"] < a["prior_low20"])
        & (a["close"] > a["prior_low20"])
        & (a["lower_wick_fraction"] >= 0.35)
        & (a["close_position"] >= 0.55)
        & (a["range_atr"] >= 0.75)
    )
    false_upper = (
        valid
        & np.isfinite(a["prior_high20"])
        & (a["high"] > a["prior_high20"])
        & (a["close"] < a["prior_high20"])
        & (a["upper_wick_fraction"] >= 0.35)
        & (a["close_position"] <= 0.45)
        & (a["range_atr"] >= 0.75)
    )

    patterns: list[Pattern] = []

    def symmetric(
        key: str,
        label: str,
        hypothesis: str,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> None:
        prediction = np.zeros(n, dtype=np.float64)
        prediction[lower & ~upper] = 1.0
        prediction[upper & ~lower] = -1.0
        patterns.append(Pattern(key, label, hypothesis, prediction != 0.0, prediction))

    def direct(key: str, label: str, hypothesis: str, mask: np.ndarray, prediction: np.ndarray) -> None:
        clean_prediction = np.where(mask, prediction, 0.0).astype(np.float64)
        patterns.append(Pattern(key, label, hypothesis, mask & (clean_prediction != 0.0), clean_prediction))

    symmetric(
        "wick_dominant50",
        "Доминирующий хвост ≥50% диапазона",
        "движение от хвоста",
        loose_lower,
        loose_upper,
    )
    symmetric(
        "wick_close_mid",
        "Хвост ≥50%, закрытие за серединой",
        "движение от хвоста",
        mid_lower,
        mid_upper,
    )
    symmetric(
        "wick_close_edge75",
        "Хвост ≥50%, закрытие в противоположной четверти",
        "движение от хвоста",
        edge_lower,
        edge_upper,
    )
    symmetric(
        "wick_close_edge65",
        "Хвост ≥50%, закрытие дальше 65% от хвоста",
        "движение от хвоста",
        edge65_lower,
        edge65_upper,
    )
    symmetric(
        "wick_close_edge85",
        "Хвост ≥50%, закрытие дальше 85% от хвоста",
        "движение от хвоста",
        edge85_lower,
        edge85_upper,
    )
    symmetric(
        "wick40_close_edge75",
        "Хвост ≥40%, закрытие в противоположной четверти",
        "движение от хвоста",
        wick40_edge_lower,
        wick40_edge_upper,
    )
    symmetric(
        "wick60_close_edge75",
        "Хвост ≥60%, закрытие в противоположной четверти",
        "движение от хвоста",
        wick60_edge_lower,
        wick60_edge_upper,
    )
    direct(
        "lower_wick_close75",
        "Большой нижний хвост, закрытие в верхней четверти",
        "рост",
        edge_lower,
        np.ones(n),
    )
    direct(
        "upper_wick_close25",
        "Большой верхний хвост, закрытие в нижней четверти",
        "падение",
        edge_upper,
        -np.ones(n),
    )
    symmetric(
        "pinbar_strict",
        "Строгий pin-bar: хвост ≥60%, тело ≤30%, противоположный хвост ≤10%",
        "движение от хвоста",
        strict_lower,
        strict_upper,
    )
    symmetric(
        "wick_edge75_volmedian1.5",
        "Хвост у края + объём ≥1,5× медианы 20",
        "движение от хвоста",
        edge_lower & (a["volume_median_ratio"] >= 1.5),
        edge_upper & (a["volume_median_ratio"] >= 1.5),
    )
    symmetric(
        "wick_edge75_volmedian2",
        "Хвост у края + объём ≥2× медианы 20",
        "движение от хвоста",
        edge_lower & (a["volume_median_ratio"] >= 2.0),
        edge_upper & (a["volume_median_ratio"] >= 2.0),
    )
    symmetric(
        "wick_edge75_volprev2",
        "Хвост у края + объём ≥2× предыдущего бара",
        "движение от хвоста",
        edge_lower & (a["volume_prev_ratio"] >= 2.0),
        edge_upper & (a["volume_prev_ratio"] >= 2.0),
    )
    symmetric(
        "wick_edge75_volprev1.5",
        "Хвост у края + объём ≥1,5× предыдущего бара",
        "движение от хвоста",
        edge_lower & (a["volume_prev_ratio"] >= 1.5),
        edge_upper & (a["volume_prev_ratio"] >= 1.5),
    )
    symmetric(
        "wick_edge75_volprev3",
        "Хвост у края + объём ≥3× предыдущего бара",
        "движение от хвоста",
        edge_lower & (a["volume_prev_ratio"] >= 3.0),
        edge_upper & (a["volume_prev_ratio"] >= 3.0),
    )
    symmetric(
        "wick_after_move1atr",
        "Хвост после движения к нему ≥1 ATR за 3 бара",
        "разворот предыдущего движения",
        mid_lower & (a["prior_move3"] <= -1.0),
        mid_upper & (a["prior_move3"] >= 1.0),
    )
    symmetric(
        "wick_after_move1atr_volmedian1.5",
        "Хвост после движения ≥1 ATR + объём ≥1,5× медианы",
        "разворот предыдущего движения",
        mid_lower & (a["prior_move3"] <= -1.0) & (a["volume_median_ratio"] >= 1.5),
        mid_upper & (a["prior_move3"] >= 1.0) & (a["volume_median_ratio"] >= 1.5),
    )
    symmetric(
        "false_breakout20",
        "Ложный пробой экстремума 20 баров с возвратом внутрь",
        "движение от ложного пробоя",
        false_lower,
        false_upper,
    )
    symmetric(
        "false_breakout20_volmedian1.5",
        "Ложный пробой 20 + объём ≥1,5× медианы",
        "движение от ложного пробоя",
        false_lower & (a["volume_median_ratio"] >= 1.5),
        false_upper & (a["volume_median_ratio"] >= 1.5),
    )

    directional_valid = valid & (a["direction"] != 0.0)
    large_body = directional_valid & (a["body_atr"] >= 1.0) & (a["direction_close"] >= 0.90)
    directional_breakout = (
        ((a["direction"] > 0.0) & (a["high"] > a["prior_high20"]))
        | ((a["direction"] < 0.0) & (a["low"] < a["prior_low20"]))
    )
    aligned_prior_move = a["direction"] * a["prior_move3"]
    direct(
        "large_body_close90",
        "Тело ≥1 ATR, закрытие у края ≥90%",
        "продолжение свечи; отрицательный результат означает откат",
        large_body,
        a["direction"],
    )
    direct(
        "large_body_close90_volmedian1.5",
        "Большая свеча у края + объём ≥1,5× медианы 20",
        "продолжение свечи; отрицательный результат означает откат",
        large_body & (a["volume_median_ratio"] >= 1.5),
        a["direction"],
    )
    direct(
        "large_body_close90_volprev2",
        "Большая свеча у края + объём ≥2× предыдущего бара",
        "продолжение свечи; отрицательный результат означает откат",
        large_body & (a["volume_prev_ratio"] >= 2.0),
        a["direction"],
    )
    direct(
        "large_body_after_move1atr",
        "Большая свеча у края после движения того же знака ≥1 ATR",
        "продолжение; отрицательный результат означает истощение",
        large_body & (aligned_prior_move >= 1.0),
        a["direction"],
    )
    direct(
        "large_body_breakout20",
        "Большая свеча у края с пробоем экстремума 20 баров",
        "продолжение пробоя",
        large_body & directional_breakout,
        a["direction"],
    )
    outside = (
        directional_valid
        & (a["high"] > a["previous_high"])
        & (a["low"] < a["previous_low"])
        & (a["range_atr"] >= 1.0)
        & (a["body_fraction"] >= 0.50)
        & (a["direction_close"] >= 0.75)
    )
    direct(
        "outside_bar_close75",
        "Outside bar ≥1 ATR, тело ≥50%, закрытие у края",
        "продолжение направления outside bar",
        outside,
        a["direction"],
    )
    bullish_engulf = (
        (a["body"] > 0.0)
        & (a["previous_body"] < 0.0)
        & (a["open"] <= a["previous_close_body"])
        & (a["close"] >= a["previous_open"])
    )
    bearish_engulf = (
        (a["body"] < 0.0)
        & (a["previous_body"] > 0.0)
        & (a["open"] >= a["previous_close_body"])
        & (a["close"] <= a["previous_open"])
    )
    engulf = directional_valid & (a["body_atr"] >= 0.75) & (bullish_engulf | bearish_engulf)
    direct(
        "engulfing_body075",
        "Поглощение тела противоположной свечи, тело ≥0,75 ATR",
        "продолжение направления поглощения",
        engulf,
        a["direction"],
    )
    direct(
        "engulfing_body075_volmedian1.5",
        "Поглощение ≥0,75 ATR + объём ≥1,5× медианы",
        "продолжение направления поглощения",
        engulf & (a["volume_median_ratio"] >= 1.5),
        a["direction"],
    )
    stall = (
        valid
        & (a["range_atr"] >= 1.0)
        & (a["body_fraction"] <= 0.25)
        & (a["volume_median_ratio"] >= 1.5)
        & (np.abs(a["prior_move3"]) >= 1.0)
    )
    direct(
        "high_volume_stall_after_move",
        "Широкий бар с малым телом на высоком объёме после движения",
        "разворот предыдущего движения",
        stall,
        -np.sign(a["prior_move3"]),
    )
    run3_base = (
        directional_valid
        & a["run3_same"]
        & (np.abs(a["run3_move"]) >= 1.0)
    )
    direct(
        "three_bar_run_reversal",
        "Три бара одного знака с общим движением ≥1 ATR",
        "разворот серии",
        run3_base,
        -a["direction"],
    )
    direct(
        "three_bar_run_volmedian1.25_reversal",
        "Три бара одного знака ≥1 ATR, объём последнего ≥1,25× медианы",
        "разворот серии",
        run3_base & (a["volume_median_ratio"] >= 1.25),
        -a["direction"],
    )
    run3 = run3_base & (a["volume_median_ratio"] >= 1.5)
    direct(
        "three_bar_run_high_volume_reversal",
        "Три бара одного знака ≥1 ATR, объём последнего ≥1,5× медианы",
        "разворот серии",
        run3,
        -a["direction"],
    )
    direct(
        "three_bar_run_volmedian2_reversal",
        "Три бара одного знака ≥1 ATR, объём последнего ≥2× медианы",
        "разворот серии",
        run3_base & (a["volume_median_ratio"] >= 2.0),
        -a["direction"],
    )
    volume_impulse = (
        directional_valid
        & (a["body_atr"] >= 0.50)
        & (a["volume_median_ratio"] >= 2.0)
    )
    direct(
        "volume2_body05_direction",
        "Объём ≥2× медианы и тело ≥0,5 ATR",
        "продолжение направления свечи",
        volume_impulse,
        a["direction"],
    )
    return patterns


def maximum_allowed_span_ms(timeframe: str, horizon: int) -> int:
    step_ms = bridge.TF_MINUTES[timeframe] * 60 * 1000
    if timeframe == "D1":
        return horizon * step_ms * 2 + 4 * DAY_MS
    return horizon * step_ms + 4 * DAY_MS


def select_non_overlapping_indices(
    mask: np.ndarray,
    times: np.ndarray,
    horizon: int,
    timeframe: str,
) -> np.ndarray:
    candidates = np.flatnonzero(mask)
    candidates = candidates[candidates + horizon < len(times)]
    selected: list[int] = []
    last_exit = -1
    max_span = maximum_allowed_span_ms(timeframe, horizon)
    for raw_index in candidates:
        index = int(raw_index)
        entry_index = index + 1
        exit_index = index + horizon
        if entry_index <= last_exit:
            continue
        if int(times[exit_index]) - int(times[index]) > max_span:
            continue
        selected.append(index)
        last_exit = exit_index
    return np.asarray(selected, dtype=np.int64)


def event_outcomes(
    a: dict[str, np.ndarray],
    pattern: Pattern,
    indices: np.ndarray,
    horizon: int,
) -> dict[str, np.ndarray]:
    if not len(indices):
        return empty_outcomes()
    entries = indices + 1
    exits = indices + horizon
    prediction = pattern.prediction[indices]
    entry_price = a["open"][entries]
    atr = a["atr"][indices]
    raw_move = prediction * (a["close"][exits] - entry_price)
    returns = np.divide(raw_move, entry_price, out=np.full(len(indices), np.nan), where=entry_price > 0.0)
    r_values = np.divide(raw_move, atr, out=np.full(len(indices), np.nan), where=atr > 0.0)
    mfe = np.full(len(indices), np.nan, dtype=np.float64)
    mae = np.full(len(indices), np.nan, dtype=np.float64)
    touch = np.zeros(len(indices), dtype=np.int8)
    threshold_r = 0.25
    for row, (entry_index, signal_index, side) in enumerate(zip(entries, indices, prediction)):
        future_highs = a["high"][entry_index:entry_index + horizon]
        future_lows = a["low"][entry_index:entry_index + horizon]
        if side > 0.0:
            mfe[row] = (float(np.max(future_highs)) - entry_price[row]) / atr[row]
            mae[row] = (entry_price[row] - float(np.min(future_lows))) / atr[row]
            favorable_level = entry_price[row] + threshold_r * atr[row]
            adverse_level = entry_price[row] - threshold_r * atr[row]
            favorable_hits = future_highs >= favorable_level
            adverse_hits = future_lows <= adverse_level
        else:
            mfe[row] = (entry_price[row] - float(np.min(future_lows))) / atr[row]
            mae[row] = (float(np.max(future_highs)) - entry_price[row]) / atr[row]
            favorable_level = entry_price[row] - threshold_r * atr[row]
            adverse_level = entry_price[row] + threshold_r * atr[row]
            favorable_hits = future_lows <= favorable_level
            adverse_hits = future_highs >= adverse_level
        for favorable, adverse in zip(favorable_hits, adverse_hits):
            if favorable and adverse:
                touch[row] = 2
                break
            if favorable:
                touch[row] = 1
                break
            if adverse:
                touch[row] = -1
                break
    count = len(a["time"])
    split = np.where(indices < int(count * 0.60), 0, np.where(indices < int(count * 0.80), 1, 2)).astype(np.int8)
    era = np.where(indices < int(count / 3), 0, np.where(indices < int(2 * count / 3), 1, 2)).astype(np.int8)
    return {
        "return": returns,
        "r": r_values,
        "mfe": mfe,
        "mae": mae,
        "touch": touch,
        "split": split,
        "era": era,
        "side": prediction.astype(np.int8),
        "time": a["time"][entries],
    }


def empty_outcomes() -> dict[str, np.ndarray]:
    return {
        "return": np.asarray([], dtype=np.float64),
        "r": np.asarray([], dtype=np.float64),
        "mfe": np.asarray([], dtype=np.float64),
        "mae": np.asarray([], dtype=np.float64),
        "touch": np.asarray([], dtype=np.int8),
        "split": np.asarray([], dtype=np.int8),
        "era": np.asarray([], dtype=np.int8),
        "side": np.asarray([], dtype=np.int8),
        "time": np.asarray([], dtype=np.int64),
    }


def concatenate_outcomes(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    nonempty = [chunk for chunk in chunks if len(chunk["r"])]
    if not nonempty:
        return empty_outcomes()
    return {key: np.concatenate([chunk[key] for chunk in nonempty]) for key in nonempty[0]}


def subset_outcomes(values: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {key: array[mask] for key, array in values.items()}


def reverse_outcomes(values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    reversed_values = {key: array.copy() for key, array in values.items()}
    reversed_values["return"] = -values["return"]
    reversed_values["r"] = -values["r"]
    reversed_values["mfe"] = values["mae"].copy()
    reversed_values["mae"] = values["mfe"].copy()
    reversed_values["side"] = -values["side"]
    reversed_touch = values["touch"].copy()
    decisive = (reversed_touch == 1) | (reversed_touch == -1)
    reversed_touch[decisive] = -reversed_touch[decisive]
    reversed_values["touch"] = reversed_touch
    return reversed_values


def normal_p_value_positive(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) < 2:
        return 1.0
    mean = float(np.mean(finite))
    deviation = float(np.std(finite, ddof=1))
    if deviation <= 0.0:
        return 0.0 if mean > 0.0 else 1.0
    statistic = mean / (deviation / math.sqrt(len(finite)))
    return 0.5 * math.erfc(statistic / math.sqrt(2.0))


def metrics(values: dict[str, np.ndarray]) -> dict[str, float | int]:
    finite = np.isfinite(values["r"]) & np.isfinite(values["return"])
    returns = values["return"][finite]
    r_values = values["r"][finite]
    mfe = values["mfe"][finite]
    mae = values["mae"][finite]
    touch = values["touch"][finite]
    if not len(r_values):
        return {
            "events": 0,
            "hit_pct": 0.0,
            "mean_bps": 0.0,
            "median_bps": 0.0,
            "mean_r": 0.0,
            "median_r": 0.0,
            "ci_low_r": 0.0,
            "ci_high_r": 0.0,
            "ci_low_bps": 0.0,
            "ci_high_bps": 0.0,
            "mfe_mean_r": 0.0,
            "mae_mean_r": 0.0,
            "reach_025r_pct": 0.0,
            "adverse_025r_pct": 0.0,
            "first_touch_win_pct": 0.0,
            "first_touch_resolved_pct": 0.0,
            "first_touch_ambiguous_pct": 0.0,
            "p_positive": 1.0,
        }
    mean_r = float(np.mean(r_values))
    mean_return = float(np.mean(returns))
    r_std = float(np.std(r_values, ddof=1)) if len(r_values) > 1 else 0.0
    return_std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    r_half = 1.96 * r_std / math.sqrt(len(r_values))
    return_half = 1.96 * return_std / math.sqrt(len(returns))
    resolved = (touch == 1) | (touch == -1)
    resolved_count = int(np.count_nonzero(resolved))
    return {
        "events": int(len(r_values)),
        "hit_pct": 100.0 * float(np.count_nonzero(r_values > 0.0)) / len(r_values),
        "mean_bps": mean_return * 10_000.0,
        "median_bps": float(np.median(returns)) * 10_000.0,
        "mean_r": mean_r,
        "median_r": float(np.median(r_values)),
        "ci_low_r": mean_r - r_half,
        "ci_high_r": mean_r + r_half,
        "ci_low_bps": (mean_return - return_half) * 10_000.0,
        "ci_high_bps": (mean_return + return_half) * 10_000.0,
        "mfe_mean_r": float(np.mean(mfe)),
        "mae_mean_r": float(np.mean(mae)),
        "reach_025r_pct": 100.0 * float(np.count_nonzero(mfe >= 0.25)) / len(mfe),
        "adverse_025r_pct": 100.0 * float(np.count_nonzero(mae >= 0.25)) / len(mae),
        "first_touch_win_pct": (
            100.0 * float(np.count_nonzero(touch[resolved] == 1)) / resolved_count
            if resolved_count else 0.0
        ),
        "first_touch_resolved_pct": 100.0 * resolved_count / len(touch),
        "first_touch_ambiguous_pct": 100.0 * float(np.count_nonzero(touch == 2)) / len(touch),
        "p_positive": normal_p_value_positive(r_values),
    }


def metric_fields(prefix: str, result: dict[str, float | int]) -> dict[str, float | int]:
    fields: dict[str, float | int] = {}
    for key, value in result.items():
        name = f"{prefix}{key}" if prefix else key
        fields[name] = int(value) if key == "events" else round(float(value), 8)
    return fields


def result_row(
    timeframe: str,
    asset: str,
    pattern: Pattern,
    horizon: int,
    values: dict[str, np.ndarray],
) -> dict:
    row = {
        "timeframe": timeframe,
        "asset": asset,
        "pattern": pattern.key,
        "label": pattern.label,
        "hypothesis": pattern.hypothesis,
        "horizon_bars": horizon,
    }
    row.update(metric_fields("", metrics(values)))
    for split_id, prefix in ((0, "train_"), (1, "validation_"), (2, "test_")):
        row.update(metric_fields(prefix, metrics(subset_outcomes(values, values["split"] == split_id))))
    train_result = metrics(subset_outcomes(values, values["split"] == 0))
    use_hypothesis = float(train_result["mean_r"]) >= 0.0
    selected = values if use_hypothesis else reverse_outcomes(values)
    row["selected_relation"] = "hypothesis" if use_hypothesis else "opposite"
    row.update(metric_fields("selected_", metrics(selected)))
    for split_id, prefix in ((0, "selected_train_"), (1, "selected_validation_"), (2, "selected_test_")):
        row.update(metric_fields(prefix, metrics(subset_outcomes(selected, selected["split"] == split_id))))
    row.update(metric_fields("selected_oos_", metrics(subset_outcomes(selected, selected["split"] != 0))))
    return row


def benjamini_hochberg(rows: list[dict]) -> None:
    pooled = [row for row in rows if row["asset"] == "ALL_CORE"]
    if not pooled:
        return
    order = sorted(range(len(pooled)), key=lambda index: float(pooled[index]["selected_oos_p_positive"]))
    adjusted = [1.0] * len(pooled)
    running = 1.0
    total = len(pooled)
    for reverse_rank in range(total - 1, -1, -1):
        index = order[reverse_rank]
        rank = reverse_rank + 1
        raw = min(1.0, float(pooled[index]["selected_oos_p_positive"]) * total / rank)
        running = min(running, raw)
        adjusted[index] = running
    for row, q_value in zip(pooled, adjusted):
        row["fdr_q"] = round(q_value, 8)


def add_pool_consistency(
    pooled_row: dict,
    values: dict[str, np.ndarray],
    symbol_chunks: dict[str, dict[str, np.ndarray]],
) -> None:
    selected_values = values if pooled_row["selected_relation"] == "hypothesis" else reverse_outcomes(values)
    selected_chunks = {
        symbol: chunk if pooled_row["selected_relation"] == "hypothesis" else reverse_outcomes(chunk)
        for symbol, chunk in symbol_chunks.items()
    }
    eligible = {
        symbol: chunk for symbol, chunk in selected_chunks.items()
        if int(metrics(chunk)["events"]) >= 20
    }
    pooled_row["pairs_eligible"] = len(eligible)
    pooled_row["pairs_positive_mean"] = sum(float(metrics(chunk)["mean_r"]) > 0.0 for chunk in eligible.values())
    pooled_row["pairs_hit_above50"] = sum(float(metrics(chunk)["hit_pct"]) > 50.0 for chunk in eligible.values())
    pooled_row["eras_positive_mean"] = sum(
        float(metrics(subset_outcomes(selected_values, selected_values["era"] == era))["mean_r"]) > 0.0
        for era in (0, 1, 2)
        if int(metrics(subset_outcomes(selected_values, selected_values["era"] == era))["events"]) >= 30
    )
    lower = metrics(subset_outcomes(selected_values, selected_values["side"] > 0))
    upper = metrics(subset_outcomes(selected_values, selected_values["side"] < 0))
    pooled_row["up_side_events"] = int(lower["events"])
    pooled_row["up_side_mean_r"] = round(float(lower["mean_r"]), 8)
    pooled_row["up_side_hit_pct"] = round(float(lower["hit_pct"]), 8)
    pooled_row["down_side_events"] = int(upper["events"])
    pooled_row["down_side_mean_r"] = round(float(upper["mean_r"]), 8)
    pooled_row["down_side_hit_pct"] = round(float(upper["hit_pct"]), 8)


def csv_write(path: Path, rows: list[dict]) -> None:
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


def modern_filter(bars: list[dict], timeframe: str, min_year: int) -> list[dict]:
    if timeframe not in ("H4", "D1"):
        return bars
    threshold = int(datetime(min_year, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    return [bar for bar in bars if int(bar["time"]) >= threshold]


def fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def stable_candidate(row: dict) -> bool:
    return (
        row["asset"] == "ALL_CORE"
        and int(row.get("events", 0)) >= 200
        and int(row.get("pairs_eligible", 0)) >= 5
        and int(row.get("pairs_positive_mean", 0)) >= 5
        and int(row.get("eras_positive_mean", 0)) >= 2
        and float(row.get("selected_hit_pct", 0.0)) >= 51.5
        and float(row.get("selected_first_touch_win_pct", 0.0)) >= 51.5
        and float(row.get("selected_train_mean_r", 0.0)) >= 0.005
        and float(row.get("selected_validation_mean_r", 0.0)) >= 0.005
        and float(row.get("selected_test_mean_r", 0.0)) >= 0.005
        and float(row.get("selected_test_hit_pct", 0.0)) >= 51.0
        and float(row.get("selected_ci_low_r", 0.0)) > 0.0
        and float(row.get("fdr_q", 1.0)) <= 0.10
    )


def generate_report(
    report_path: Path,
    rows: list[dict],
    coverage: list[dict],
    timeframes: list[str],
) -> None:
    pooled = [row for row in rows if row["asset"] == "ALL_CORE"]
    stable = [row for row in pooled if stable_candidate(row)]
    for row in pooled:
        row["stable_directional"] = "yes" if stable_candidate(row) else "no"
    pattern_labels = {}
    for row in rows:
        pattern_labels.setdefault(row["pattern"], (row["label"], row["hypothesis"]))

    lines = [
        "# Детальная проверка свечных хвостов, объёма и контекста по всем таймфреймам",
        "",
        f"Таймфреймы: {', '.join(timeframes)}. Инструменты: {', '.join(CORE_MAJORS)}.",
        "Все сигналы фиксируются после закрытия свечи; расчёт начинается с открытия следующего бара. SL/TP не оптимизируются.",
        "ATR и объёмные пороги рассчитаны только по предыдущим 20 закрытым барам.",
        "",
        "## Покрытие данных",
        "",
        "| TF | Минимальная дата | Максимальная дата | Баров всего |",
        "|---|---|---|---:|",
    ]
    for timeframe in timeframes:
        items = [item for item in coverage if item["timeframe"] == timeframe]
        if not items:
            continue
        lines.append(
            f"| {timeframe} | {min(item['first_date'] for item in items)} | "
            f"{max(item['last_date'] for item in items)} | {sum(int(item['bars']) for item in items)} |"
        )

    lines.extend([
        "",
        "## Зафиксированные формы",
        "",
        "| Код | Конкретное условие | Проверяемое направление |",
        "|---|---|---|",
    ])
    for key, (label, hypothesis) in pattern_labels.items():
        lines.append(f"| `{key}` | {label} | {hypothesis} |")

    lines.extend([
        "",
        "## Устойчивые направленные тенденции",
        "",
        "Направление (`по гипотезе` или `противоположно`) выбирается только на Train. Строка попадает сюда, если на выбранной стороне Hit и first-touch не ниже 51,5%, среднее движение не ниже 0,005R в Train, Validation и Final Test, Test Hit не ниже 51%, знак положителен минимум в 5 мажорах и 2 исторических третях, 95% интервал среднего R выше нуля и FDR q≤0,10 на объединённых Validation+Test.",
        "",
        "| TF | Паттерн | Выбранная сторона | H | N | Hit | Mean R | Mean bps | First ±0,25R | Пары + | Test R / hit |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in sorted(stable, key=lambda item: (timeframes.index(item["timeframe"]), -float(item["mean_r"])))[:80]:
        lines.append(
            f"| {row['timeframe']} | `{row['pattern']}` | "
            f"{'по гипотезе' if row['selected_relation'] == 'hypothesis' else 'противоположно'} | "
            f"{row['horizon_bars']} | {row['selected_events']} | "
            f"{fmt(row['selected_hit_pct'], 2)}% | {fmt(row['selected_mean_r'], 4)} | "
            f"{fmt(row['selected_mean_bps'], 3)} | {fmt(row['selected_first_touch_win_pct'], 2)}% | "
            f"{row['pairs_positive_mean']}/{row['pairs_eligible']} | "
            f"{fmt(row['selected_test_mean_r'], 4)} / {fmt(row['selected_test_hit_pct'], 2)}% |"
        )
    if not stable:
        lines.append("| — | Условий, прошедших все критерии, нет | — | — | — | — | — | — | — | — | — |")

    lines.extend([
        "",
        "## Лучшее по каждому таймфрейму, даже если критерии устойчивости не пройдены",
        "",
        "| TF | Паттерн | Сторона | H | N | Hit | Mean R | 95% CI R | Пары + | Train/Val/Test mean R | Статус |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for timeframe in timeframes:
        candidates = [
            row for row in pooled
            if row["timeframe"] == timeframe and int(row["events"]) >= 100
            and int(row.get("pairs_eligible", 0)) >= 4
        ]
        if not candidates:
            continue
        best = max(
            candidates,
            key=lambda item: (
                int(stable_candidate(item)),
                sum(
                    float(item[f"selected_{split}_mean_r"]) > 0.0 and float(item[f"selected_{split}_hit_pct"]) > 50.0
                    for split in ("train", "validation", "test")
                ),
                min(float(item["selected_train_hit_pct"]), float(item["selected_validation_hit_pct"]), float(item["selected_test_hit_pct"])),
                float(item["selected_first_touch_win_pct"]),
                float(item["selected_mean_r"]),
            ),
        )
        lines.append(
            f"| {timeframe} | `{best['pattern']}` | "
            f"{'по гипотезе' if best['selected_relation'] == 'hypothesis' else 'противоположно'} | "
            f"{best['horizon_bars']} | {best['selected_events']} | "
            f"{fmt(best['selected_hit_pct'], 2)}% | {fmt(best['selected_mean_r'], 4)} | "
            f"[{fmt(best['selected_ci_low_r'], 4)}; {fmt(best['selected_ci_high_r'], 4)}] | "
            f"{best['pairs_positive_mean']}/{best['pairs_eligible']} | "
            f"{fmt(best['selected_train_mean_r'], 4)}/{fmt(best['selected_validation_mean_r'], 4)}/{fmt(best['selected_test_mean_r'], 4)} | "
            f"{'устойчивый' if stable_candidate(best) else 'исследовательский'} |"
        )

    lines.extend([
        "",
        "## Как читать результат",
        "",
        "- `Hit` — доля случаев, когда цена на закрытии горизонта была в проверяемом направлении.",
        "- `Mean R` — среднее движение в долях ATR20 сигнальной свечи.",
        "- `First ±0,25R` — среди разрешимых по OHLC случаев доля, где цена сначала прошла 0,25 ATR в ожидаемую сторону, а не против неё; бары, коснувшиеся обеих границ, помечены неоднозначными.",
        "- Для больших направленных свечей отрицательный Mean R означает откат, даже если гипотеза подписана как продолжение.",
        "- Это исследование направления без SL/TP. Средние bps сырые и не включают спред, комиссию, проскальзывание и swap.",
        "- Tick volume относится к конкретному брокеру и не является централизованным валютным объёмом.",
        "",
        "Полная таблица содержит результаты отдельно по каждому мажору, Train/Validation/Test, двум сторонам и историческим третям.",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root)
    symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
    timeframes = [item.strip().upper() for item in args.timeframes.split(",") if item.strip()]
    rows: list[dict] = []
    coverage: list[dict] = []
    pooled_chunks: dict[tuple[str, str, int], dict[str, dict[str, np.ndarray]]] = {}
    representative_patterns: dict[tuple[str, str], Pattern] = {}

    for timeframe in timeframes:
        for symbol in symbols:
            bars = bridge.read_mt5_cache(cache_root, symbol, timeframe)
            bars = modern_filter(bars, timeframe, int(args.min_year))
            if len(bars) <= ATR_PERIOD + max(HORIZONS):
                print(f"MISSING {timeframe} {symbol}", flush=True)
                continue
            first_date = datetime.fromtimestamp(int(bars[0]["time"]) / 1000.0, tz=timezone.utc).date().isoformat()
            last_date = datetime.fromtimestamp(int(bars[-1]["time"]) / 1000.0, tz=timezone.utc).date().isoformat()
            coverage.append({
                "timeframe": timeframe,
                "symbol": symbol,
                "bars": len(bars),
                "first_date": first_date,
                "last_date": last_date,
            })
            print(f"LOADED {timeframe} {symbol}: {len(bars)} {first_date}..{last_date}", flush=True)
            arrays = arrays_from_bars(bars)
            patterns = build_patterns(arrays)
            for pattern in patterns:
                representative_patterns[(timeframe, pattern.key)] = pattern
                for horizon in HORIZONS:
                    indices = select_non_overlapping_indices(
                        pattern.mask,
                        arrays["time"],
                        horizon,
                        timeframe,
                    )
                    outcomes = event_outcomes(arrays, pattern, indices, horizon)
                    rows.append(result_row(timeframe, symbol, pattern, horizon, outcomes))
                    pooled_chunks.setdefault((timeframe, pattern.key, horizon), {})[symbol] = outcomes

    for (timeframe, pattern_key, horizon), by_symbol in pooled_chunks.items():
        pattern = representative_patterns[(timeframe, pattern_key)]
        pooled = concatenate_outcomes(list(by_symbol.values()))
        row = result_row(timeframe, "ALL_CORE", pattern, horizon, pooled)
        add_pool_consistency(row, pooled, by_symbol)
        rows.append(row)

    benjamini_hochberg(rows)
    for row in rows:
        if row["asset"] == "ALL_CORE":
            row["stable_directional"] = "yes" if stable_candidate(row) else "no"
    output_prefix = Path(args.output_prefix)
    csv_write(output_prefix.with_name(f"{output_prefix.name}_full.csv"), rows)
    csv_write(output_prefix.with_name(f"{output_prefix.name}_coverage.csv"), coverage)
    generate_report(Path(args.report), rows, coverage, timeframes)
    print(f"REPORT {Path(args.report).resolve()}", flush=True)
    print(f"FULL {output_prefix.with_name(f'{output_prefix.name}_full.csv').resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-timeframe candle wick and volume event study")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--symbols", default=",".join(CORE_MAJORS))
    parser.add_argument("--timeframes", default=",".join(TIMEFRAMES))
    parser.add_argument("--min-year", default="2010")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--report", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
