from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge
from research import candle_wick_volume_multitf_study as previous


CORE_MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD"]
TIMEFRAMES = ["M1", "M2", "M5", "M15", "M30", "H1", "H4", "D1"]
HIGHER_TIMEFRAMES = ["H1", "H4", "D1"]
HORIZONS_BY_TF = {
    "M1": [1, 3, 6, 12],
    "M2": [1, 3, 6, 12],
    "M5": [1, 3, 6, 12],
    "M15": [1, 2, 3, 6],
    "M30": [1, 2, 3, 6],
    "H1": [1, 2, 3, 6],
    "H4": [1, 2, 3],
    "D1": [1, 2, 3],
}
SPLIT_EDGES = (0.50, 0.70, 0.85)
DAY_MS = 24 * 60 * 60 * 1000
MIN_YEAR = 2010


@dataclass(frozen=True)
class Anchor:
    key: str
    label: str
    hypothesis: str


@dataclass(frozen=True)
class Condition:
    key: str
    group: str
    label: str


@dataclass
class EventData:
    timeframe: str
    anchor: Anchor
    horizon: int
    r: np.ndarray
    split: np.ndarray
    pair: np.ndarray
    signal_index: np.ndarray
    side: np.ndarray
    conditions: dict[str, np.ndarray]
    condition_catalog: list[Condition]


ANCHORS = [
    Anchor(
        "impulse_edge",
        "Направленная свеча: тело ≥0,5 ATR, закрытие дальше 70% диапазона",
        "продолжение направления свечи",
    ),
    Anchor(
        "wide_directional",
        "Широкая направленная свеча: диапазон ≥0,75 ATR, тело ≥25%",
        "продолжение направления свечи",
    ),
    Anchor(
        "wick_rejection",
        "Доминирующий хвост ≥35%, закрытие дальше 55% от хвоста",
        "движение от хвоста",
    ),
    Anchor(
        "breakout20",
        "Бар пробивает экстремум предыдущих 20 баров в сторону тела",
        "продолжение пробоя",
    ),
    Anchor(
        "false_breakout20",
        "Прокол экстремума 20 баров и закрытие обратно внутри",
        "движение от ложного пробоя",
    ),
    Anchor(
        "same_color_run",
        "Минимум две свечи одного знака, суммарно ≥0,5 ATR",
        "продолжение серии",
    ),
    Anchor(
        "outside_or_engulfing",
        "Outside bar или поглощение тела предыдущей свечи",
        "продолжение направления сигнальной свечи",
    ),
    Anchor(
        "compression_breakout",
        "Пробой диапазона 5 баров после сжатия",
        "продолжение пробоя",
    ),
    Anchor(
        "stall_after_move",
        "Широкий бар с малым телом после движения ≥0,5 ATR",
        "продолжение предшествующего движения",
    ),
    Anchor(
        "volume_climax",
        "Диапазон ≥0,75 ATR и объём ≥1,5 медианы 20",
        "продолжение направления тела",
    ),
    Anchor(
        "daily_stretch_cross",
        "Первое пересечение движения 0,75 ATR от открытия UTC-дня",
        "продолжение внутридневного движения",
    ),
    Anchor(
        "inside_bar_breakout",
        "Пробой предыдущего inside bar закрытием",
        "продолжение пробоя",
    ),
]


def shifted(values: np.ndarray, offset: int, fill: float = np.nan) -> np.ndarray:
    result = np.full(len(values), fill, dtype=np.float64)
    if offset > 0 and len(values) > offset:
        result[offset:] = values[:-offset]
    return result


def rolling_previous(values: np.ndarray, period: int, operation: Callable) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) <= period:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(values, period)
    result[period:] = operation(windows[:-1], axis=1)
    return result


def finite_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.full(len(numerator), np.nan, dtype=np.float64),
        where=np.isfinite(denominator) & (denominator != 0.0),
    )


def enrich_arrays(bars: list[dict], timeframe: str) -> dict[str, np.ndarray]:
    a = previous.arrays_from_bars(bars)
    count = len(a["time"])
    previous_close = np.concatenate(([a["close"][0]], a["close"][:-1]))
    true_range = np.maximum(
        a["high"] - a["low"],
        np.maximum(np.abs(a["high"] - previous_close), np.abs(a["low"] - previous_close)),
    )
    a["atr100"] = previous.rolling_mean_previous(true_range, 100)
    a["tr_mean5"] = previous.rolling_mean_previous(true_range, 5)
    a["atr_ratio100"] = finite_divide(a["atr"], a["atr100"])
    a["tr5_ratio20"] = finite_divide(a["tr_mean5"], a["atr"])

    for period in (5, 10, 20, 50, 100):
        prior_high = previous.previous_extreme(a["high"], period, True)
        prior_low = previous.previous_extreme(a["low"], period, False)
        a[f"prior_high{period}"] = prior_high
        a[f"prior_low{period}"] = prior_low
        prior_width = prior_high - prior_low
        a[f"position{period}"] = finite_divide(a["close"] - prior_low, prior_width)
        a[f"prior_range{period}_atr"] = finite_divide(prior_width, a["atr"])

    for period in (2, 3, 5, 10, 20):
        prior_move = np.full(count, np.nan, dtype=np.float64)
        if count > period:
            prior_move[period:] = finite_divide(
                a["close"][period - 1:-1] - a["open"][:-period],
                a["atr"][period:],
            )
        a[f"prior_move{period}"] = prior_move
        run_move = np.full(count, np.nan, dtype=np.float64)
        if count >= period:
            run_move[period - 1:] = finite_divide(
                a["close"][period - 1:] - a["open"][:count - period + 1],
                a["atr"][period - 1:],
            )
        a[f"run_move{period}"] = run_move

    direction = a["direction"].astype(np.int8)
    streak = np.zeros(count, dtype=np.int16)
    if count:
        streak[0] = 1 if direction[0] else 0
    for index in range(1, count):
        if direction[index] and direction[index] == direction[index - 1]:
            streak[index] = streak[index - 1] + 1
        elif direction[index]:
            streak[index] = 1
    a["streak"] = streak

    previous_high = shifted(a["high"], 1)
    previous_low = shifted(a["low"], 1)
    previous_open = shifted(a["open"], 1)
    previous_close_body = shifted(a["close"], 1)
    previous2_high = shifted(a["high"], 2)
    previous2_low = shifted(a["low"], 2)
    a["outside"] = (a["high"] > previous_high) & (a["low"] < previous_low)
    bullish_engulf = (
        (a["body"] > 0.0)
        & ((previous_close_body - previous_open) < 0.0)
        & (a["open"] <= previous_close_body)
        & (a["close"] >= previous_open)
    )
    bearish_engulf = (
        (a["body"] < 0.0)
        & ((previous_close_body - previous_open) > 0.0)
        & (a["open"] >= previous_close_body)
        & (a["close"] <= previous_open)
    )
    a["engulfing"] = bullish_engulf | bearish_engulf
    a["previous_inside"] = (previous_high < previous2_high) & (previous_low > previous2_low)

    day_id = a["time"] // DAY_MS
    day_open = np.empty(count, dtype=np.float64)
    if count:
        start = 0
        while start < count:
            end = start + 1
            while end < count and day_id[end] == day_id[start]:
                end += 1
            day_open[start:end] = a["open"][start]
            start = end
    a["day_move"] = finite_divide(a["close"] - day_open, a["atr"])
    previous_day_move = shifted(a["day_move"], 1)
    if count:
        day_changes = np.flatnonzero(day_id[1:] != day_id[:-1]) + 1
        previous_day_move[day_changes] = 0.0
        previous_day_move[0] = 0.0
    a["previous_day_move"] = previous_day_move

    entry_time = a["time"] + bridge.TF_MINUTES[timeframe] * 60 * 1000
    a["entry_hour"] = ((entry_time // (60 * 60 * 1000)) % 24).astype(np.int8)
    a["entry_minute"] = ((entry_time // (60 * 1000)) % (24 * 60)).astype(np.int16)
    epoch_day = entry_time // DAY_MS
    a["entry_weekday"] = ((epoch_day + 3) % 7).astype(np.int8)
    return a


def modern_filter(bars: list[dict], timeframe: str) -> list[dict]:
    if timeframe not in ("H4", "D1"):
        return bars
    threshold = int(datetime(MIN_YEAR, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    return [bar for bar in bars if int(bar["time"]) >= threshold]


def load_arrays(cache_root: Path, symbol: str, timeframe: str) -> dict[str, np.ndarray] | None:
    bars = modern_filter(bridge.read_mt5_cache(cache_root, symbol, timeframe), timeframe)
    if len(bars) < 150:
        return None
    return enrich_arrays(bars, timeframe)


def align_higher_context(
    target: dict[str, np.ndarray],
    target_tf: str,
    higher: dict[str, np.ndarray] | None,
    higher_tf: str,
) -> None:
    prefix = higher_tf.lower()
    count = len(target["time"])
    for name in ("body_sign", "move3", "move5", "position20", "range_atr", "volume_median_ratio"):
        target[f"{prefix}_{name}"] = np.full(count, np.nan, dtype=np.float64)
    if higher is None:
        return
    signal_close = target["time"] + bridge.TF_MINUTES[target_tf] * 60 * 1000
    higher_close = higher["time"] + bridge.TF_MINUTES[higher_tf] * 60 * 1000
    indices = np.searchsorted(higher_close, signal_close, side="right") - 1
    valid = indices >= 0
    selected = indices[valid]
    target[f"{prefix}_body_sign"][valid] = np.sign(higher["body"][selected])
    target[f"{prefix}_move3"][valid] = higher["run_move3"][selected]
    target[f"{prefix}_move5"][valid] = higher["run_move5"][selected]
    target[f"{prefix}_position20"][valid] = higher["position20"][selected]
    target[f"{prefix}_range_atr"][valid] = higher["range_atr"][selected]
    target[f"{prefix}_volume_median_ratio"][valid] = higher["volume_median_ratio"][selected]


def anchor_mask_and_side(a: dict[str, np.ndarray], anchor: Anchor) -> tuple[np.ndarray, np.ndarray]:
    count = len(a["time"])
    direction = np.sign(a["body"]).astype(np.int8)
    valid = np.isfinite(a["atr"]) & (a["atr"] > 0.0) & (a["range"] > 0.0)
    side = direction.copy()
    mask = np.zeros(count, dtype=bool)

    if anchor.key == "impulse_edge":
        mask = valid & (direction != 0) & (a["body_atr"] >= 0.50) & (a["direction_close"] >= 0.70)
    elif anchor.key == "wide_directional":
        mask = valid & (direction != 0) & (a["range_atr"] >= 0.75) & (a["body_fraction"] >= 0.25)
    elif anchor.key == "wick_rejection":
        lower = (
            valid
            & (a["range_atr"] >= 0.50)
            & (a["lower_wick_fraction"] >= 0.35)
            & (a["lower_wick_fraction"] > a["upper_wick_fraction"])
            & (a["close_position"] >= 0.55)
        )
        upper = (
            valid
            & (a["range_atr"] >= 0.50)
            & (a["upper_wick_fraction"] >= 0.35)
            & (a["upper_wick_fraction"] > a["lower_wick_fraction"])
            & (a["close_position"] <= 0.45)
        )
        side = np.zeros(count, dtype=np.int8)
        side[lower & ~upper] = 1
        side[upper & ~lower] = -1
        mask = side != 0
    elif anchor.key == "breakout20":
        bullish = direction > 0
        bearish = direction < 0
        mask = valid & (
            (bullish & (a["high"] > a["prior_high20"]))
            | (bearish & (a["low"] < a["prior_low20"]))
        )
    elif anchor.key == "false_breakout20":
        lower = (
            valid
            & (a["low"] < a["prior_low20"])
            & (a["close"] > a["prior_low20"])
            & (a["lower_wick_fraction"] >= 0.25)
        )
        upper = (
            valid
            & (a["high"] > a["prior_high20"])
            & (a["close"] < a["prior_high20"])
            & (a["upper_wick_fraction"] >= 0.25)
        )
        side = np.zeros(count, dtype=np.int8)
        side[lower & ~upper] = 1
        side[upper & ~lower] = -1
        mask = side != 0
    elif anchor.key == "same_color_run":
        mask = valid & (direction != 0) & (a["streak"] >= 2) & (np.abs(a["run_move2"]) >= 0.50)
    elif anchor.key == "outside_or_engulfing":
        mask = valid & (direction != 0) & (a["outside"] | a["engulfing"])
    elif anchor.key == "compression_breakout":
        bullish = (direction > 0) & (a["close"] > a["prior_high5"])
        bearish = (direction < 0) & (a["close"] < a["prior_low5"])
        mask = valid & (a["prior_range5_atr"] <= 2.50) & (bullish | bearish)
    elif anchor.key == "stall_after_move":
        prior_side = np.where(
            np.isfinite(a["prior_move3"]), np.sign(a["prior_move3"]), 0.0
        ).astype(np.int8)
        side = prior_side
        mask = (
            valid
            & (prior_side != 0)
            & (np.abs(a["prior_move3"]) >= 0.50)
            & (a["range_atr"] >= 0.75)
            & (a["body_fraction"] <= 0.35)
        )
    elif anchor.key == "volume_climax":
        mask = (
            valid
            & (direction != 0)
            & (a["range_atr"] >= 0.75)
            & (a["volume_median_ratio"] >= 1.50)
        )
    elif anchor.key == "daily_stretch_cross":
        side = np.where(np.isfinite(a["day_move"]), np.sign(a["day_move"]), 0.0).astype(np.int8)
        mask = (
            valid
            & (side != 0)
            & (np.abs(a["day_move"]) >= 0.75)
            & (np.abs(a["previous_day_move"]) < 0.75)
        )
    elif anchor.key == "inside_bar_breakout":
        bullish = (direction > 0) & (a["close"] > shifted(a["high"], 1))
        bearish = (direction < 0) & (a["close"] < shifted(a["low"], 1))
        mask = valid & a["previous_inside"] & (bullish | bearish)
    return mask & (side != 0), side


def condition_catalog() -> list[Condition]:
    catalog: list[Condition] = []

    def add(key: str, group: str, label: str) -> None:
        catalog.append(Condition(key, group, label))

    add("side_up", "side", "направление основы вверх")
    add("side_down", "side", "направление основы вниз")
    add("body_with_side", "body_relation", "тело сигнального бара совпадает с основным направлением")
    add("body_against_side", "body_relation", "тело сигнального бара противоположно основному направлению")
    for threshold in (0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00):
        add(f"body_atr_ge_{threshold:g}", "body_atr_min", f"тело ≥{threshold:g} ATR20")
    for low, high in ((0.00, 0.50), (0.50, 1.00), (1.00, 1.50), (1.50, 2.00), (2.00, 99.0)):
        label = f"тело {low:g}–{high:g} ATR20" if high < 90 else f"тело ≥{low:g} ATR20"
        add(f"body_atr_bin_{low:g}_{high:g}", "body_atr_bin", label)
    for threshold in (0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00):
        add(f"range_atr_ge_{threshold:g}", "range_atr_min", f"диапазон ≥{threshold:g} ATR20")
    for threshold in (0.15, 0.25, 0.35, 0.50):
        add(f"body_fraction_le_{threshold:g}", "body_fraction_max", f"тело ≤{threshold * 100:.0f}% диапазона")
    for threshold in (0.40, 0.60, 0.75, 0.85, 0.90):
        add(f"body_fraction_ge_{threshold:g}", "body_fraction_min", f"тело ≥{threshold * 100:.0f}% диапазона")
    for threshold in (0.75, 0.85, 0.90, 0.95):
        add(f"side_close_ge_{threshold:g}", "side_close", f"закрытие в последних {(1-threshold)*100:.0f}% по основному направлению")
    for threshold in (0.40, 0.50, 0.60, 0.70):
        add(f"back_wick_ge_{threshold:g}", "back_wick", f"хвост позади направления ≥{threshold * 100:.0f}% диапазона")
    for threshold in (0.05, 0.10, 0.20, 0.30):
        add(f"front_wick_le_{threshold:g}", "front_wick", f"хвост впереди направления ≤{threshold * 100:.0f}% диапазона")
    for threshold in (1.25, 1.50, 2.00, 2.50, 3.00, 4.00):
        add(f"volmedian_ge_{threshold:g}", "volume_median", f"объём ≥{threshold:g}× медианы 20")
    for low, high in ((0.0, 0.75), (0.75, 1.25), (1.25, 1.75), (1.75, 2.50), (2.50, 99.0)):
        label = f"объём {low:g}–{high:g}× медианы 20" if high < 90 else f"объём ≥{low:g}× медианы 20"
        add(f"volmedian_bin_{low:g}_{high:g}", "volume_median_bin", label)
    for threshold in (1.50, 2.00, 3.00, 4.00):
        add(f"volprev_ge_{threshold:g}", "volume_previous", f"объём ≥{threshold:g}× предыдущего бара")

    for period in (3, 5, 10, 20):
        for threshold in (0.50, 1.00, 1.50, 2.00):
            add(
                f"prior{period}_aligned_ge_{threshold:g}",
                f"prior{period}_move",
                f"до сигнала движение за {period} баров ≥{threshold:g} ATR по основному направлению",
            )
            add(
                f"prior{period}_opposite_ge_{threshold:g}",
                f"prior{period}_move",
                f"до сигнала движение за {period} баров ≥{threshold:g} ATR против основного направления",
            )
    for threshold in (3, 4, 5, 6):
        add(f"streak_ge_{threshold}", "streak", f"серия одного цвета ≥{threshold} баров")
    for period in (3, 5, 10):
        for threshold in (1.00, 1.50, 2.00, 3.00):
            add(
                f"run{period}_aligned_ge_{threshold:g}",
                f"run{period}",
                f"движение вместе с сигналом за {period} баров ≥{threshold:g} ATR по основному направлению",
            )

    for period in (5, 20, 50, 100):
        add(f"break_extreme_{period}", f"extreme_{period}", f"прокол экстремума предыдущих {period} баров")
        add(f"close_break_{period}", f"extreme_{period}", f"закрытие за экстремумом предыдущих {period} баров")
        for threshold in (0.80, 0.90, 0.95):
            add(
                f"position{period}_aligned_ge_{threshold:g}",
                f"position_{period}",
                f"закрытие в крайних {(1-threshold)*100:.0f}% диапазона {period} баров по направлению",
            )
            add(
                f"position{period}_opposite_ge_{threshold:g}",
                f"position_{period}",
                f"закрытие в крайних {(1-threshold)*100:.0f}% диапазона {period} баров против направления",
            )

    for threshold in (1.00, 1.50, 2.00, 3.00):
        add(f"prior_range5_le_{threshold:g}", "compression5", f"диапазон предыдущих 5 баров ≤{threshold:g} ATR")
    for threshold in (0.70, 0.85, 1.20, 1.50):
        relation = "≤" if threshold < 1.0 else "≥"
        add(f"tr5_ratio_{'le' if threshold < 1 else 'ge'}_{threshold:g}", "tr5_regime", f"средний TR5 {relation}{threshold:g}× ATR20")
        add(f"atr100_ratio_{'le' if threshold < 1 else 'ge'}_{threshold:g}", "atr100_regime", f"ATR20 {relation}{threshold:g}× ATR100")

    session_specs = (
        ("asia", "вход 00:00–05:59 UTC"),
        ("london_open", "вход 06:00–09:59 UTC"),
        ("london_mid", "вход 10:00–12:59 UTC"),
        ("new_york", "вход 13:00–16:59 UTC"),
        ("late", "вход 17:00–21:59 UTC"),
        ("rollover", "вход 22:00–23:59 UTC"),
    )
    for key, label in session_specs:
        add(f"session_{key}", "session", label)
    for start in range(0, 24, 3):
        add(f"hour_{start:02d}_{start+2:02d}", "session", f"вход {start:02d}:00–{start+2:02d}:59 UTC")
    for weekday, label in enumerate(("понедельник", "вторник", "среда", "четверг", "пятница")):
        add(f"weekday_{weekday}", "weekday", label)

    for prefix, title in (("h1", "H1"), ("h4", "H4"), ("d1", "D1")):
        add(f"{prefix}_body_aligned", f"{prefix}_body", f"последний закрытый {title}-бар совпадает с направлением")
        add(f"{prefix}_body_opposite", f"{prefix}_body", f"последний закрытый {title}-бар противоположен направлению")
        for period in (3, 5):
            for threshold in (0.50, 1.00):
                add(
                    f"{prefix}_move{period}_aligned_ge_{threshold:g}",
                    f"{prefix}_move{period}",
                    f"движение {title} за {period} бара ≥{threshold:g} ATR по направлению",
                )
                add(
                    f"{prefix}_move{period}_opposite_ge_{threshold:g}",
                    f"{prefix}_move{period}",
                    f"движение {title} за {period} бара ≥{threshold:g} ATR против направления",
                )
        for threshold in (0.80, 0.90):
            add(
                f"{prefix}_position20_aligned_ge_{threshold:g}",
                f"{prefix}_position20",
                f"{title} у края 20-барного диапазона по направлению ({threshold:.0%})",
            )
            add(
                f"{prefix}_position20_opposite_ge_{threshold:g}",
                f"{prefix}_position20",
                f"{title} у противоположного края 20-барного диапазона ({threshold:.0%})",
            )
    return catalog


CATALOG = condition_catalog()


def build_condition_masks(
    a: dict[str, np.ndarray], indices: np.ndarray, side: np.ndarray
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    s = side.astype(np.float64)
    body_sign = np.sign(a["body"][indices])
    body_atr = a["body_atr"][indices]
    range_atr = a["range_atr"][indices]
    body_fraction = a["body_fraction"][indices]
    close_position = a["close_position"][indices]
    side_close = np.where(s > 0.0, close_position, 1.0 - close_position)
    front_wick = np.where(s > 0.0, a["upper_wick_fraction"][indices], a["lower_wick_fraction"][indices])
    back_wick = np.where(s > 0.0, a["lower_wick_fraction"][indices], a["upper_wick_fraction"][indices])

    result["side_up"] = s > 0.0
    result["side_down"] = s < 0.0
    result["body_with_side"] = body_sign == s
    result["body_against_side"] = body_sign == -s
    for threshold in (0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00):
        result[f"body_atr_ge_{threshold:g}"] = body_atr >= threshold
    for low, high in ((0.00, 0.50), (0.50, 1.00), (1.00, 1.50), (1.50, 2.00), (2.00, 99.0)):
        result[f"body_atr_bin_{low:g}_{high:g}"] = (body_atr >= low) & (body_atr < high)
    for threshold in (0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00):
        result[f"range_atr_ge_{threshold:g}"] = range_atr >= threshold
    for threshold in (0.15, 0.25, 0.35, 0.50):
        result[f"body_fraction_le_{threshold:g}"] = body_fraction <= threshold
    for threshold in (0.40, 0.60, 0.75, 0.85, 0.90):
        result[f"body_fraction_ge_{threshold:g}"] = body_fraction >= threshold
    for threshold in (0.75, 0.85, 0.90, 0.95):
        result[f"side_close_ge_{threshold:g}"] = side_close >= threshold
    for threshold in (0.40, 0.50, 0.60, 0.70):
        result[f"back_wick_ge_{threshold:g}"] = back_wick >= threshold
    for threshold in (0.05, 0.10, 0.20, 0.30):
        result[f"front_wick_le_{threshold:g}"] = front_wick <= threshold
    volume_median = a["volume_median_ratio"][indices]
    volume_previous = a["volume_prev_ratio"][indices]
    for threshold in (1.25, 1.50, 2.00, 2.50, 3.00, 4.00):
        result[f"volmedian_ge_{threshold:g}"] = volume_median >= threshold
    for low, high in ((0.0, 0.75), (0.75, 1.25), (1.25, 1.75), (1.75, 2.50), (2.50, 99.0)):
        result[f"volmedian_bin_{low:g}_{high:g}"] = (volume_median >= low) & (volume_median < high)
    for threshold in (1.50, 2.00, 3.00, 4.00):
        result[f"volprev_ge_{threshold:g}"] = volume_previous >= threshold

    for period in (3, 5, 10, 20):
        aligned = s * a[f"prior_move{period}"][indices]
        for threshold in (0.50, 1.00, 1.50, 2.00):
            result[f"prior{period}_aligned_ge_{threshold:g}"] = aligned >= threshold
            result[f"prior{period}_opposite_ge_{threshold:g}"] = aligned <= -threshold
    for threshold in (3, 4, 5, 6):
        result[f"streak_ge_{threshold}"] = (a["streak"][indices] >= threshold) & (body_sign == s)
    for period in (3, 5, 10):
        aligned = s * a[f"run_move{period}"][indices]
        for threshold in (1.00, 1.50, 2.00, 3.00):
            result[f"run{period}_aligned_ge_{threshold:g}"] = aligned >= threshold

    for period in (5, 20, 50, 100):
        breaks = np.where(s > 0.0, a["high"][indices] > a[f"prior_high{period}"][indices], a["low"][indices] < a[f"prior_low{period}"][indices])
        close_break = np.where(s > 0.0, a["close"][indices] > a[f"prior_high{period}"][indices], a["close"][indices] < a[f"prior_low{period}"][indices])
        result[f"break_extreme_{period}"] = breaks
        result[f"close_break_{period}"] = close_break
        position = a[f"position{period}"][indices]
        aligned_position = np.where(s > 0.0, position, 1.0 - position)
        for threshold in (0.80, 0.90, 0.95):
            result[f"position{period}_aligned_ge_{threshold:g}"] = aligned_position >= threshold
            result[f"position{period}_opposite_ge_{threshold:g}"] = aligned_position <= (1.0 - threshold)

    prior_range5 = a["prior_range5_atr"][indices]
    for threshold in (1.00, 1.50, 2.00, 3.00):
        result[f"prior_range5_le_{threshold:g}"] = prior_range5 <= threshold
    tr5_ratio = a["tr5_ratio20"][indices]
    atr100_ratio = a["atr_ratio100"][indices]
    for threshold in (0.70, 0.85, 1.20, 1.50):
        if threshold < 1.0:
            result[f"tr5_ratio_le_{threshold:g}"] = tr5_ratio <= threshold
            result[f"atr100_ratio_le_{threshold:g}"] = atr100_ratio <= threshold
        else:
            result[f"tr5_ratio_ge_{threshold:g}"] = tr5_ratio >= threshold
            result[f"atr100_ratio_ge_{threshold:g}"] = atr100_ratio >= threshold

    hour = a["entry_hour"][indices]
    result["session_asia"] = (hour >= 0) & (hour <= 5)
    result["session_london_open"] = (hour >= 6) & (hour <= 9)
    result["session_london_mid"] = (hour >= 10) & (hour <= 12)
    result["session_new_york"] = (hour >= 13) & (hour <= 16)
    result["session_late"] = (hour >= 17) & (hour <= 21)
    result["session_rollover"] = (hour >= 22) & (hour <= 23)
    for start in range(0, 24, 3):
        result[f"hour_{start:02d}_{start+2:02d}"] = (hour >= start) & (hour <= start + 2)
    weekday = a["entry_weekday"][indices]
    for value in range(5):
        result[f"weekday_{value}"] = weekday == value

    for prefix in ("h1", "h4", "d1"):
        higher_body = a[f"{prefix}_body_sign"][indices]
        result[f"{prefix}_body_aligned"] = higher_body == s
        result[f"{prefix}_body_opposite"] = higher_body == -s
        for period in (3, 5):
            aligned_move = s * a[f"{prefix}_move{period}"][indices]
            for threshold in (0.50, 1.00):
                result[f"{prefix}_move{period}_aligned_ge_{threshold:g}"] = aligned_move >= threshold
                result[f"{prefix}_move{period}_opposite_ge_{threshold:g}"] = aligned_move <= -threshold
        higher_position = a[f"{prefix}_position20"][indices]
        aligned_position = np.where(s > 0.0, higher_position, 1.0 - higher_position)
        for threshold in (0.80, 0.90):
            result[f"{prefix}_position20_aligned_ge_{threshold:g}"] = aligned_position >= threshold
            result[f"{prefix}_position20_opposite_ge_{threshold:g}"] = aligned_position <= (1.0 - threshold)

    for key, mask in result.items():
        result[key] = np.asarray(mask, dtype=bool)
    return result


def concatenate_event_parts(parts: list[dict], timeframe: str, anchor: Anchor, horizon: int) -> EventData | None:
    if not parts:
        return None
    condition_keys = [condition.key for condition in CATALOG]
    return EventData(
        timeframe=timeframe,
        anchor=anchor,
        horizon=horizon,
        r=np.concatenate([part["r"] for part in parts]),
        split=np.concatenate([part["split"] for part in parts]),
        pair=np.concatenate([part["pair"] for part in parts]),
        signal_index=np.concatenate([part["signal_index"] for part in parts]),
        side=np.concatenate([part["side"] for part in parts]),
        conditions={key: np.concatenate([part["conditions"][key] for part in parts]) for key in condition_keys},
        condition_catalog=CATALOG,
    )


def build_event_data(
    series: list[tuple[int, str, dict[str, np.ndarray]]],
    timeframe: str,
    anchor: Anchor,
    horizon: int,
) -> EventData | None:
    parts: list[dict] = []
    step_ms = bridge.TF_MINUTES[timeframe] * 60 * 1000
    for pair_id, _, a in series:
        mask, side_all = anchor_mask_and_side(a, anchor)
        indices = np.flatnonzero(mask)
        indices = indices[indices + horizon < len(a["time"])]
        if not len(indices):
            continue
        elapsed = a["time"][indices + horizon] - a["time"][indices]
        if timeframe == "D1":
            valid_time = elapsed <= horizon * step_ms * 2 + 4 * DAY_MS
        else:
            # Every forecast must represent the stated wall-clock horizon. This removes
            # weekend/data gaps and the broker's 23:00-02:00 thin-liquidity interval.
            entry_minute = a["entry_minute"][indices]
            duration = horizon * bridge.TF_MINUTES[timeframe]
            valid_time = (
                (elapsed == horizon * step_ms)
                & (entry_minute >= bridge.LIQUID_START_MINUTE)
                & (entry_minute + duration <= bridge.LIQUID_END_MINUTE)
            )
        indices = indices[valid_time]
        if not len(indices):
            continue
        side = side_all[indices].astype(np.int8)
        entry = indices + 1
        exit_indices = indices + horizon
        raw_move = side * (a["close"][exit_indices] - a["open"][entry])
        r = finite_divide(raw_move.astype(np.float64), a["atr"][indices])
        finite = np.isfinite(r)
        indices = indices[finite]
        side = side[finite]
        r = r[finite]
        count = len(a["time"])
        split = np.where(
            indices < int(count * SPLIT_EDGES[0]),
            0,
            np.where(indices < int(count * SPLIT_EDGES[1]), 1, np.where(indices < int(count * SPLIT_EDGES[2]), 2, 3)),
        ).astype(np.int8)
        parts.append({
            "r": r.astype(np.float32),
            "split": split,
            "pair": np.full(len(indices), pair_id, dtype=np.int8),
            "signal_index": indices.astype(np.int32),
            "side": side,
            "conditions": build_condition_masks(a, indices, side),
        })
    return concatenate_event_parts(parts, timeframe, anchor, horizon)


def wilson_interval(wins: int, count: int, z: float = 1.96) -> tuple[float, float]:
    if count <= 0:
        return 0.0, 0.0
    proportion = wins / count
    denominator = 1.0 + z * z / count
    center = (proportion + z * z / (2.0 * count)) / denominator
    half = z * math.sqrt(proportion * (1.0 - proportion) / count + z * z / (4.0 * count * count)) / denominator
    return center - half, center + half


def normal_p_positive(values: np.ndarray) -> float:
    if len(values) < 2:
        return 1.0
    mean = float(np.mean(values))
    deviation = float(np.std(values, ddof=1))
    if deviation <= 0.0:
        return 0.0 if mean > 0.0 else 1.0
    statistic = mean / (deviation / math.sqrt(len(values)))
    return 0.5 * math.erfc(statistic / math.sqrt(2.0))


def binomial_p_above_half(wins: int, count: int) -> float:
    """Exact one-sided P(X >= wins), X~Binomial(count, 0.5)."""
    if count <= 0 or wins <= count / 2:
        return 1.0
    log_probability = (
        math.lgamma(count + 1.0)
        - math.lgamma(wins + 1.0)
        - math.lgamma(count - wins + 1.0)
        - count * math.log(2.0)
    )
    term = math.exp(log_probability)
    total = term
    for value in range(wins, count):
        term *= (count - value) / (value + 1.0)
        total += term
    return min(1.0, total)


def purge_positions(data: EventData, selection: np.ndarray) -> np.ndarray:
    positions: list[np.ndarray] = []
    for pair_id in range(len(CORE_MAJORS)):
        pair_positions = np.flatnonzero(selection & (data.pair == pair_id))
        if not len(pair_positions):
            continue
        chosen: list[int] = []
        last_exit = -1
        for position in pair_positions:
            signal_index = int(data.signal_index[position])
            entry_index = signal_index + 1
            if entry_index <= last_exit:
                continue
            chosen.append(int(position))
            last_exit = signal_index + data.horizon
        positions.append(np.asarray(chosen, dtype=np.int64))
    if not positions:
        return np.asarray([], dtype=np.int64)
    return np.concatenate(positions)


def metric(
    data: EventData,
    mask: np.ndarray,
    relation: int,
    split_id: int,
    purge: bool = True,
) -> dict:
    selection = mask & (data.split == split_id)
    positions = purge_positions(data, selection) if purge else np.flatnonzero(selection)
    if not len(positions):
        return {
            "events": 0,
            "hit_pct": 0.0,
            "mean_r": 0.0,
            "median_r": 0.0,
            "ci_low_r": 0.0,
            "ci_high_r": 0.0,
            "wilson_low_pct": 0.0,
            "wilson_high_pct": 0.0,
            "pairs_eligible": 0,
            "pairs_hit_above50": 0,
            "pairs_positive_mean": 0,
            "p_positive": 1.0,
            "p_hit": 1.0,
            "up_events": 0,
            "up_hit_pct": 0.0,
            "down_events": 0,
            "down_hit_pct": 0.0,
        }
    values = relation * data.r[positions].astype(np.float64)
    wins = int(np.count_nonzero(values > 0.0))
    count = len(values)
    mean = float(np.mean(values))
    deviation = float(np.std(values, ddof=1)) if count > 1 else 0.0
    half = 1.96 * deviation / math.sqrt(count) if count > 1 else 0.0
    wilson_low, wilson_high = wilson_interval(wins, count)
    pair_eligible = 0
    pair_hit = 0
    pair_mean = 0
    for pair_id in range(len(CORE_MAJORS)):
        pair_values = values[data.pair[positions] == pair_id]
        minimum = 8 if split_id in (1, 2, 3) else 15
        if len(pair_values) < minimum:
            continue
        pair_eligible += 1
        pair_hit += float(np.mean(pair_values > 0.0)) > 0.50
        pair_mean += float(np.mean(pair_values)) > 0.0
    sides = relation * data.side[positions]
    up = values[sides > 0]
    down = values[sides < 0]
    return {
        "events": count,
        "hit_pct": 100.0 * wins / count,
        "mean_r": mean,
        "median_r": float(np.median(values)),
        "ci_low_r": mean - half,
        "ci_high_r": mean + half,
        "wilson_low_pct": 100.0 * wilson_low,
        "wilson_high_pct": 100.0 * wilson_high,
        "pairs_eligible": pair_eligible,
        "pairs_hit_above50": pair_hit,
        "pairs_positive_mean": pair_mean,
        "p_positive": normal_p_positive(values),
        "p_hit": binomial_p_above_half(wins, count),
        "up_events": len(up),
        "up_hit_pct": 100.0 * float(np.mean(up > 0.0)) if len(up) else 0.0,
        "down_events": len(down),
        "down_hit_pct": 100.0 * float(np.mean(down > 0.0)) if len(down) else 0.0,
    }


def quick_train_score(data: EventData, mask: np.ndarray, minimum: int) -> tuple[float, int, dict] | None:
    positions = np.flatnonzero(mask & (data.split == 0))
    if len(positions) < minimum:
        return None
    raw = data.r[positions].astype(np.float64)
    continuation_wins = int(np.count_nonzero(raw > 0.0))
    reversal_wins = int(np.count_nonzero(raw < 0.0))
    relation = 1 if continuation_wins >= reversal_wins else -1
    values = relation * raw
    wins = int(np.count_nonzero(values > 0.0))
    low, _ = wilson_interval(wins, len(values))
    eligible = 0
    positive = 0
    for pair_id in range(len(CORE_MAJORS)):
        pair_values = values[data.pair[positions] == pair_id]
        if len(pair_values) < 15:
            continue
        eligible += 1
        positive += float(np.mean(pair_values > 0.0)) > 0.50
    if eligible < 4 or positive < max(3, eligible - 2):
        return None
    hit = wins / len(values)
    mean = float(np.mean(values))
    if hit < 0.53 or mean <= 0.0:
        return None
    score = low + 0.002 * math.log10(len(values)) + 0.003 * positive / eligible
    return score, relation, {
        "events": len(values),
        "hit_pct": 100.0 * hit,
        "mean_r": mean,
        "wilson_low_pct": 100.0 * low,
        "pairs_eligible": eligible,
        "pairs_hit_above50": positive,
    }


def minimum_train_events(timeframe: str) -> int:
    if timeframe in ("M1", "M2", "M5", "M15", "M30"):
        return 250
    if timeframe == "H1":
        return 180
    if timeframe == "H4":
        return 70
    return 35


def minimum_split_events(timeframe: str, split_id: int) -> int:
    base = {
        "M1": 70,
        "M2": 70,
        "M5": 70,
        "M15": 70,
        "M30": 70,
        "H1": 55,
        "H4": 22,
        "D1": 12,
    }[timeframe]
    return base if split_id == 1 else max(10, int(base * 0.65))


def mask_for_conditions(data: EventData, keys: tuple[str, ...]) -> np.ndarray:
    mask = np.ones(len(data.r), dtype=bool)
    for key in keys:
        mask &= data.conditions[key]
    return mask


def beam_search(data: EventData, beam_width: int, max_depth: int) -> list[dict]:
    minimum = minimum_train_events(data.timeframe)
    catalog_by_key = {condition.key: condition for condition in data.condition_catalog}
    active_conditions = [
        condition for condition in data.condition_catalog
        if np.count_nonzero(data.conditions[condition.key] & (data.split == 0)) >= minimum
    ]
    all_candidates: dict[tuple[str, ...], dict] = {}
    beam: list[dict] = [{"keys": tuple(), "groups": frozenset(), "mask": np.ones(len(data.r), dtype=bool)}]
    for depth in range(1, max_depth + 1):
        expanded: list[dict] = []
        seen: set[tuple[str, ...]] = set()
        for parent in beam:
            for condition in active_conditions:
                if condition.group in parent["groups"] or condition.key in parent["keys"]:
                    continue
                keys = tuple(sorted((*parent["keys"], condition.key)))
                if keys in seen:
                    continue
                seen.add(keys)
                mask = parent["mask"] & data.conditions[condition.key]
                scored = quick_train_score(data, mask, minimum)
                if scored is None:
                    continue
                score, relation, quick = scored
                candidate = {
                    "keys": keys,
                    "groups": frozenset(catalog_by_key[key].group for key in keys),
                    "mask": mask,
                    "score": score,
                    "relation": relation,
                    "quick": quick,
                }
                expanded.append(candidate)
                previous_candidate = all_candidates.get(keys)
                if previous_candidate is None or score > previous_candidate["score"]:
                    all_candidates[keys] = candidate
        expanded.sort(key=lambda item: (item["score"], item["quick"]["events"]), reverse=True)
        beam = expanded[:beam_width]
        if not beam:
            break
    ranked = sorted(all_candidates.values(), key=lambda item: (item["score"], item["quick"]["events"]), reverse=True)
    return ranked[: max(beam_width * 4, 80)]


def prefixed_metrics(prefix: str, values: dict) -> dict:
    return {
        f"{prefix}_{key}": (round(float(value), 8) if isinstance(value, (float, np.floating)) else int(value))
        for key, value in values.items()
    }


def evaluate_development_candidates(data: EventData, candidates: list[dict]) -> list[dict]:
    labels = {condition.key: condition.label for condition in data.condition_catalog}
    rows: list[dict] = []
    for candidate in candidates:
        mask = candidate["mask"]
        relation = int(candidate["relation"])
        train = metric(data, mask, relation, 0, purge=True)
        validation = metric(data, mask, relation, 1, purge=True)
        calibration = metric(data, mask, relation, 2, purge=True)
        if train["events"] < minimum_train_events(data.timeframe):
            continue
        if validation["events"] < minimum_split_events(data.timeframe, 1):
            continue
        if calibration["events"] < minimum_split_events(data.timeframe, 2):
            continue
        if min(train["hit_pct"], validation["hit_pct"], calibration["hit_pct"]) < 52.0:
            continue
        if min(train["mean_r"], validation["mean_r"], calibration["mean_r"]) <= 0.0:
            continue
        if validation["pairs_eligible"] >= 5 and validation["pairs_hit_above50"] < 4:
            continue
        if calibration["pairs_eligible"] >= 5 and calibration["pairs_hit_above50"] < 4:
            continue
        keys = tuple(candidate["keys"])
        combined_events = validation["events"] + calibration["events"]
        combined_hit = (
            validation["hit_pct"] * validation["events"]
            + calibration["hit_pct"] * calibration["events"]
        ) / combined_events
        development_floor = min(train["hit_pct"], validation["hit_pct"], calibration["hit_pct"])
        row = {
            "timeframe": data.timeframe,
            "anchor": data.anchor.key,
            "anchor_label": data.anchor.label,
            "anchor_hypothesis": data.anchor.hypothesis,
            "horizon_bars": data.horizon,
            "relation": "CONTINUATION" if relation > 0 else "REVERSAL",
            "condition_keys": "|".join(keys),
            "conditions": "; ".join(labels[key] for key in keys),
            "condition_count": len(keys),
            "development_floor_hit_pct": round(development_floor, 8),
            "development_oos_hit_pct": round(combined_hit, 8),
            "development_score": round(
                development_floor
                + 0.20 * min(validation["wilson_low_pct"], calibration["wilson_low_pct"])
                + 0.02 * math.log10(max(10, combined_events)),
                8,
            ),
        }
        row.update(prefixed_metrics("train", train))
        row.update(prefixed_metrics("validation", validation))
        row.update(prefixed_metrics("calibration", calibration))
        rows.append(row)
    rows.sort(
        key=lambda row: (
            float(row["development_score"]),
            float(row["development_floor_hit_pct"]),
            int(row["calibration_events"]),
        ),
        reverse=True,
    )
    return rows[:12]


def load_timeframe_series(cache_root: Path, timeframe: str) -> tuple[list[tuple[int, str, dict]], list[dict]]:
    result: list[tuple[int, str, dict]] = []
    coverage: list[dict] = []
    current_minutes = bridge.TF_MINUTES[timeframe]
    for pair_id, symbol in enumerate(CORE_MAJORS):
        arrays = load_arrays(cache_root, symbol, timeframe)
        if arrays is None:
            continue
        for higher_tf in HIGHER_TIMEFRAMES:
            if bridge.TF_MINUTES[higher_tf] <= current_minutes:
                align_higher_context(arrays, timeframe, None, higher_tf)
                continue
            higher = load_arrays(cache_root, symbol, higher_tf)
            align_higher_context(arrays, timeframe, higher, higher_tf)
        first_date = datetime.fromtimestamp(int(arrays["time"][0]) / 1000.0, tz=timezone.utc).date().isoformat()
        last_date = datetime.fromtimestamp(int(arrays["time"][-1]) / 1000.0, tz=timezone.utc).date().isoformat()
        coverage.append({
            "timeframe": timeframe,
            "symbol": symbol,
            "bars": len(arrays["time"]),
            "first_date": first_date,
            "last_date": last_date,
        })
        result.append((pair_id, symbol, arrays))
    return result, coverage


def search_timeframe_worker(payload: tuple[str, str, int, int]) -> dict:
    cache_root_text, timeframe, beam_width, max_depth = payload
    cache_root = Path(cache_root_text)
    series, coverage = load_timeframe_series(cache_root, timeframe)
    rows: list[dict] = []
    search_stats = {"datasets": 0, "beam_candidates": 0, "development_candidates": 0}
    for anchor in ANCHORS:
        for horizon in HORIZONS_BY_TF[timeframe]:
            data = build_event_data(series, timeframe, anchor, horizon)
            if data is None or len(data.r) < minimum_train_events(timeframe):
                continue
            search_stats["datasets"] += 1
            candidates = beam_search(data, beam_width, max_depth)
            search_stats["beam_candidates"] += len(candidates)
            accepted = evaluate_development_candidates(data, candidates)
            search_stats["development_candidates"] += len(accepted)
            rows.extend(accepted)
    rows.sort(key=lambda row: float(row["development_score"]), reverse=True)
    return {"timeframe": timeframe, "rows": rows, "coverage": coverage, "stats": search_stats}


def candidate_identity(row: dict) -> tuple:
    return (
        row["timeframe"],
        row["anchor"],
        int(row["horizon_bars"]),
        row["relation"],
        row["condition_keys"],
    )


def freeze_candidates(rows: list[dict], max_total: int = 48, max_per_tf: int = 6) -> list[dict]:
    eligible = [
        row for row in rows
        if float(row["development_oos_hit_pct"]) >= 54.0
        and float(row["development_floor_hit_pct"]) >= 52.0
        and int(row["validation_events"]) >= minimum_split_events(str(row["timeframe"]), 1)
        and int(row["calibration_events"]) >= minimum_split_events(str(row["timeframe"]), 2)
    ]
    eligible.sort(
        key=lambda row: (
            float(row["development_score"]),
            float(row["development_oos_hit_pct"]),
            int(row["validation_events"]) + int(row["calibration_events"]),
        ),
        reverse=True,
    )
    selected: list[dict] = []
    tf_counts: dict[str, int] = {}
    family_counts: dict[tuple, int] = {}
    for row in eligible:
        timeframe = str(row["timeframe"])
        family = (timeframe, str(row["anchor"]), int(row["horizon_bars"]), str(row["relation"]))
        if tf_counts.get(timeframe, 0) >= max_per_tf or family_counts.get(family, 0) >= 1:
            continue
        frozen = dict(row)
        frozen["candidate_id"] = f"{timeframe.lower()}_{row['anchor']}_{row['horizon_bars']}_{str(row['relation']).lower()}_{len(selected)+1:02d}"
        selected.append(frozen)
        tf_counts[timeframe] = tf_counts.get(timeframe, 0) + 1
        family_counts[family] = family_counts.get(family, 0) + 1
        if len(selected) >= max_total:
            break
    return selected


def evaluate_test_worker(payload: tuple[str, str, list[dict]]) -> list[dict]:
    cache_root_text, timeframe, candidates = payload
    series, _ = load_timeframe_series(Path(cache_root_text), timeframe)
    grouped: dict[tuple[str, int], list[dict]] = {}
    for candidate in candidates:
        grouped.setdefault((str(candidate["anchor"]), int(candidate["horizon_bars"])), []).append(candidate)
    anchors = {anchor.key: anchor for anchor in ANCHORS}
    results: list[dict] = []
    for (anchor_key, horizon), group in grouped.items():
        data = build_event_data(series, timeframe, anchors[anchor_key], horizon)
        if data is None:
            continue
        for candidate in group:
            keys = tuple(key for key in str(candidate["condition_keys"]).split("|") if key)
            mask = mask_for_conditions(data, keys)
            relation = 1 if candidate["relation"] == "CONTINUATION" else -1
            test = metric(data, mask, relation, 3, purge=True)
            result = dict(candidate)
            result.update(prefixed_metrics("test", test))
            results.append(result)
    return results


def holm_adjust(rows: list[dict], p_key: str, output_key: str) -> None:
    order = sorted(range(len(rows)), key=lambda index: float(rows[index].get(p_key, 1.0)))
    running = 0.0
    count = len(rows)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (count - rank) * float(rows[index].get(p_key, 1.0)))
        running = max(running, adjusted)
        rows[index][output_key] = round(running, 8)


def classify_result(row: dict) -> str:
    events = int(row.get("test_events", 0))
    hit = float(row.get("test_hit_pct", 0.0))
    pairs_eligible = int(row.get("test_pairs_eligible", 0))
    pairs_hit = int(row.get("test_pairs_hit_above50", 0))
    q_value = float(row.get("test_holm_p", 1.0))
    mean_r = float(row.get("test_mean_r", 0.0))
    lower = float(row.get("test_wilson_low_pct", 0.0))
    if events >= 100 and hit >= 70.0 and lower > 60.0 and pairs_eligible >= 5 and pairs_hit >= 4 and q_value <= 0.05 and mean_r > 0.0:
        return "CONFIRMED_70"
    if events >= 100 and hit >= 60.0 and lower > 53.0 and pairs_eligible >= 5 and pairs_hit >= 4 and q_value <= 0.05 and mean_r > 0.0:
        return "STRONG"
    if events >= 80 and hit >= 55.0 and pairs_eligible >= 4 and pairs_hit >= 3 and mean_r > 0.0:
        return "PROMISING"
    if hit >= 65.0 and events < 100:
        return "RARE_HIGH_HIT"
    return "NOT_REPLICATED"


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


def write_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8-sig")


def fmt(value: object, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def relation_text(row: dict) -> str:
    return "по основе" if row["relation"] == "CONTINUATION" else "против основы"


def horizon_text(timeframe: str, horizon: int) -> str:
    minutes = bridge.TF_MINUTES[timeframe] * horizon
    if minutes < 60:
        return f"{minutes} мин"
    if minutes < 1440:
        return f"{minutes / 60:g} ч"
    return f"{minutes / 1440:g} дн"


def generate_svg(path: Path, rows: list[dict]) -> None:
    selected = sorted(
        rows,
        key=lambda row: (float(row.get("test_hit_pct", 0.0)), int(row.get("test_events", 0))),
        reverse=True,
    )[:12]
    width = 1180
    row_height = 52
    top = 85
    height = top + row_height * max(1, len(selected)) + 70
    left = 260
    chart_width = 820
    colors = {"train": "#64748b", "validation": "#38bdf8", "calibration": "#a78bfa", "test": "#22c55e"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#07111f"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#e2e8f0}.muted{fill:#94a3b8}.small{font-size:12px}.label{font-size:14px;font-weight:600}.title{font-size:24px;font-weight:700}</style>',
        '<text x="40" y="40" class="title">Точность замороженных паттернов: Train → Validation → Calibration → Test</text>',
        '<text x="40" y="64" class="muted small">Вертикальная линия — 50%. Зелёный столбец — ранее не открывавшийся Final Test.</text>',
    ]
    for tick in (50, 55, 60, 65, 70, 75):
        x = left + (tick - 45) / 35 * chart_width
        lines.append(f'<line x1="{x:.1f}" y1="75" x2="{x:.1f}" y2="{height-45}" stroke="{("#f59e0b" if tick == 50 else "#1e293b")}" stroke-width="{2 if tick == 50 else 1}"/>')
        lines.append(f'<text x="{x:.1f}" y="{height-22}" text-anchor="middle" class="muted small">{tick}%</text>')
    for row_index, row in enumerate(selected):
        y = top + row_index * row_height
        label = f"{row['timeframe']} · {row['anchor']} · H{row['horizon_bars']}"
        lines.append(f'<text x="40" y="{y+19}" class="label">{label}</text>')
        lines.append(f'<text x="40" y="{y+37}" class="muted small">Test N={row.get("test_events", 0)} · {row.get("status", "")}</text>')
        for offset, split in enumerate(("train", "validation", "calibration", "test")):
            value = float(row.get(f"{split}_hit_pct", 0.0))
            bar_y = y + 4 + offset * 10
            start_x = left + (50 - 45) / 35 * chart_width
            end_x = left + (max(45.0, min(80.0, value)) - 45) / 35 * chart_width
            x = min(start_x, end_x)
            bar_width = max(2.0, abs(end_x - start_x))
            lines.append(f'<rect x="{x:.1f}" y="{bar_y}" width="{bar_width:.1f}" height="7" rx="3" fill="{colors[split]}"/>')
            lines.append(f'<text x="{end_x+6:.1f}" y="{bar_y+7}" class="small">{value:.1f}</text>')
    lines.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_report(
    path: Path,
    rows: list[dict],
    development_rows: list[dict],
    coverage: list[dict],
    stats: list[dict],
    svg_path: Path,
) -> None:
    confirmed70 = [row for row in rows if row["status"] == "CONFIRMED_70"]
    strong = [row for row in rows if row["status"] == "STRONG"]
    promising = [row for row in rows if row["status"] == "PROMISING"]
    rare = [row for row in rows if row["status"] == "RARE_HIGH_HIT"]
    ranked = sorted(
        rows,
        key=lambda row: (
            row["status"] == "CONFIRMED_70",
            row["status"] == "STRONG",
            row["status"] == "PROMISING",
            float(row.get("test_hit_pct", 0.0)),
            int(row.get("test_events", 0)),
        ),
        reverse=True,
    )
    total_bars = sum(int(item["bars"]) for item in coverage)
    total_beam = sum(int(item["beam_candidates"]) for item in stats)
    total_datasets = sum(int(item["datasets"]) for item in stats)
    best = ranked[0] if ranked else None

    if confirmed70:
        short_answer = (
            f"Найдено {len(confirmed70)} паттернов, которые удержали не менее 70% на Final Test и прошли ограничения по выборке, парам и множественной проверке."
        )
    elif best:
        short_answer = (
            "Надёжный универсальный паттерн с точностью около 70% не найден. "
            f"Лучший замороженный кандидат на Final Test дал {fmt(best['test_hit_pct'])}% при N={best['test_events']}; "
            f"его статус — `{best['status']}`."
        )
    else:
        short_answer = "Ни один кандидат не прошёл трёхступенчатый отбор до Final Test."

    relative_svg = svg_path.name
    lines = [
        "# Поиск направленных паттернов с целью 70%",
        "",
        f"Дата расчёта: {datetime.now(timezone.utc).date().isoformat()}. Мажоры: {', '.join(CORE_MAJORS)}. TF: {', '.join(TIMEFRAMES)}.",
        "",
        "## Итог без украшений",
        "",
        short_answer,
        "",
        "70% считается подтверждённым только если Final Test содержит минимум 100 независимых событий, нижняя 95% граница точности выше 60%, эффект виден минимум на 5 парах, минимум 4 пары имеют Hit >50%, среднее движение положительно и Holm p≤0,05.",
        "",
        f"![Сравнение точности выборок]({relative_svg})",
        "",
        "## Лучшие формулы после заморозки",
        "",
        "| Статус | TF | Основа | Дополнительные условия | Прогноз | Горизонт | Train | Val | Cal | Final Test | Test N | 95% Hit CI | Пары >50 | Mean R | Holm p |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ranked[:30]:
        lines.append(
            f"| `{row['status']}` | {row['timeframe']} | {row['anchor_label']} | {row['conditions']} | "
            f"{relation_text(row)} | {horizon_text(str(row['timeframe']), int(row['horizon_bars']))} | "
            f"{fmt(row['train_hit_pct'])}% | {fmt(row['validation_hit_pct'])}% | {fmt(row['calibration_hit_pct'])}% | "
            f"**{fmt(row['test_hit_pct'])}%** | {row['test_events']} | "
            f"{fmt(row['test_wilson_low_pct'])}–{fmt(row['test_wilson_high_pct'])}% | "
            f"{row['test_pairs_hit_above50']}/{row['test_pairs_eligible']} | {fmt(row['test_mean_r'], 4)} | {fmt(row['test_holm_p'], 4)} |"
        )
    if not ranked:
        lines.append("| — | — | Кандидатов нет | — | — | — | — | — | — | — | — | — | — | — | — |")

    lines.extend([
        "",
        "## Как точно читать лучший паттерн",
        "",
    ])
    if best:
        direction = "в направлении основы" if best["relation"] == "CONTINUATION" else "против направления основы"
        lines.extend([
            f"Основа: **{best['anchor_label']}**.",
            "",
            f"Дополнительно должны одновременно выполняться условия: **{best['conditions']}**.",
            "",
            f"После закрытия сигнального бара прогнозируется движение **{direction}** через {horizon_text(str(best['timeframe']), int(best['horizon_bars']))}. "
            f"На Final Test: {fmt(best['test_hit_pct'])}% ({best['test_events']} независимых случаев), mean {fmt(best['test_mean_r'], 4)} ATR. "
            f"После движения вверх Hit={fmt(best['test_up_hit_pct'])}% при N={best['test_up_events']}; после движения вниз Hit={fmt(best['test_down_hit_pct'])}% при N={best['test_down_events']}.",
        ])
    else:
        lines.append("Нет формулы, которую можно честно вынести в этот раздел.")

    lines.extend([
        "",
        "## Что было перебрано",
        "",
        f"Обработано {total_bars:,} баров, {total_datasets} сочетаний `TF × основа × горизонт`; beam-поиск перед строгими фильтрами сохранил {total_beam:,} лучших сочетаний из существенно большего числа проверенных масок.",
        "",
        "Каждая формула могла объединять до трёх условий из разных групп:",
        "",
        "- размер тела/диапазона, доля тела и положение закрытия;",
        "- верхний/нижний хвост и отсутствие хвоста по направлению;",
        "- tick volume к предыдущему бару и медиане 20;",
        "- движение за 3/5/10/20 баров, длина серии, пробой 5/20/50/100;",
        "- сжатие/расширение ATR20 относительно ATR100;",
        "- направление отдельно вверх и вниз, день недели, шесть сессий и трёхчасовые окна UTC;",
        "- контекст последних полностью закрытых H1/H4/D1-баров без использования незакрытой старшей свечи.",
        "",
        "Проверялись продолжение и разворот основы на нескольких горизонтах. Направление выбиралось только на Train.",
        "",
        "## Защита от случайных 70%",
        "",
        "1. Train 50% — поиск формул и выбор продолжения/разворота.",
        "2. Validation 20% — первая проверка.",
        "3. Calibration 15% — повторный отбор без открытия конца истории.",
        "4. Формулы замораживались глобально: не более одной на семейство `TF × основа × горизонт × направление` и не более шести на TF.",
        "5. Final Test 15% открывался только после заморозки. Пересекающиеся события удалялись отдельно для каждой формулы.",
        "6. На Final Test применена поправка Holm ко всем одновременно открытым кандидатам.",
        "7. Для внутридневных TF допускались только непрерывные бары и прогнозы, целиком лежащие в ликвидном окне 02:00–23:00 UTC; участок 23:00–02:00 и переходы через выходные исключены.",
        "",
        "Даже этот Final Test не заменяет новый forward-тест: предыдущие исследования уже смотрели части той же исторической базы, хотя конкретные новые комбинации до этого запуска не подбирались.",
        "",
        "## Кандидаты с высокой цифрой, но недостаточным основанием",
        "",
    ])
    if rare:
        lines.append("| TF | Формула | Final Hit | N | Почему не подтверждено |")
        lines.append("|---|---|---:|---:|---|")
        for row in sorted(rare, key=lambda item: float(item["test_hit_pct"]), reverse=True)[:15]:
            lines.append(
                f"| {row['timeframe']} | {row['anchor_label']}; {row['conditions']}; {relation_text(row)} | "
                f"{fmt(row['test_hit_pct'])}% | {row['test_events']} | меньше 100 независимых Test-событий и/или слабая согласованность пар |"
            )
    else:
        lines.append("На замороженном Final Test даже редких кандидатов ≥65% не осталось.")

    lines.extend([
        "",
        "## Покрытие",
        "",
        "| TF | Первая дата | Последняя дата | Баров |",
        "|---|---|---|---:|",
    ])
    for timeframe in TIMEFRAMES:
        items = [item for item in coverage if item["timeframe"] == timeframe]
        if not items:
            continue
        lines.append(
            f"| {timeframe} | {min(item['first_date'] for item in items)} | {max(item['last_date'] for item in items)} | {sum(int(item['bars']) for item in items):,} |"
        )

    lines.extend([
        "",
        "## Практический вывод",
        "",
    ])
    if confirmed70:
        lines.append("Формулы со статусом `CONFIRMED_70` можно добавить в режим поиска паттернов как исследовательские сигналы без SL/TP, но перед реальной торговлей всё равно нужен новый неизменяемый forward-тест.")
    elif strong:
        lines.append("Цель 70% не достигнута. Формулы `STRONG` можно наблюдать в forward-тесте, но нельзя честно называть 70-процентными.")
    elif promising:
        lines.append("Цель 70% не достигнута. Лучшие формулы остаются исследовательскими; менять их пороги после просмотра Final Test нельзя.")
    else:
        lines.append("Новые сложные фильтры не дали надёжного преимущества над уже найденным импульсным откатом около 53–55%. Искать 70% дальнейшим перебором той же истории означает в основном увеличивать переобучение; следующий честный шаг — новая история/другой брокер/forward-тест.")

    lines.extend([
        "",
        "Полные файлы рядом с отчётом: development-кандидаты, замороженный список и результаты Final Test в CSV/JSON.",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root).resolve()
    timeframes = [item.strip().upper() for item in args.timeframes.split(",") if item.strip()]
    output_prefix = Path(args.output_prefix)
    work = [(str(cache_root), timeframe, int(args.beam_width), int(args.max_depth)) for timeframe in timeframes]
    development_rows: list[dict] = []
    coverage: list[dict] = []
    stats: list[dict] = []
    workers = max(1, min(int(args.workers), len(work)))
    if workers == 1:
        for item in work:
            print(f"SEARCH {item[1]}", flush=True)
            result = search_timeframe_worker(item)
            development_rows.extend(result["rows"])
            coverage.extend(result["coverage"])
            stats.append({"timeframe": result["timeframe"], **result["stats"]})
            print(f"DONE {item[1]} {result['stats']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(search_timeframe_worker, item): item[1] for item in work}
            for future in as_completed(futures):
                timeframe = futures[future]
                result = future.result()
                development_rows.extend(result["rows"])
                coverage.extend(result["coverage"])
                stats.append({"timeframe": result["timeframe"], **result["stats"]})
                print(f"DONE {timeframe} {result['stats']}", flush=True)

    development_rows.sort(key=lambda row: float(row["development_score"]), reverse=True)
    development_path = output_prefix.with_name(f"{output_prefix.name}_development.csv")
    coverage_path = output_prefix.with_name(f"{output_prefix.name}_coverage.csv")
    frozen_path = output_prefix.with_name(f"{output_prefix.name}_frozen.json")
    write_csv(development_path, development_rows)
    write_csv(coverage_path, coverage)
    frozen = freeze_candidates(development_rows, int(args.max_frozen), int(args.max_per_tf))
    protocol = {
        "protocol": (
            "Train 50%; Validation 20%; Calibration 15%; formulas frozen before Final Test 15%; "
            "intraday events require exact bar continuity and full 02:00-23:00 UTC liquid window"
        ),
        "split_edges": SPLIT_EDGES,
        "max_conditions": int(args.max_depth),
        "beam_width": int(args.beam_width),
        "candidate_count": len(frozen),
        "candidates": frozen,
    }
    write_json(frozen_path, protocol)
    print(f"FROZEN {len(frozen)} candidates before opening Final Test", flush=True)

    by_tf: dict[str, list[dict]] = {}
    for candidate in frozen:
        by_tf.setdefault(str(candidate["timeframe"]), []).append(candidate)
    test_work = [(str(cache_root), timeframe, candidates) for timeframe, candidates in by_tf.items()]
    test_rows: list[dict] = []
    if workers == 1:
        for item in test_work:
            print(f"TEST {item[1]} {len(item[2])}", flush=True)
            test_rows.extend(evaluate_test_worker(item))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(evaluate_test_worker, item): item[1] for item in test_work}
            for future in as_completed(futures):
                timeframe = futures[future]
                values = future.result()
                test_rows.extend(values)
                print(f"TESTED {timeframe} {len(values)}", flush=True)
    holm_adjust(test_rows, "test_p_hit", "test_holm_p")
    for row in test_rows:
        row["status"] = classify_result(row)
    test_rows.sort(
        key=lambda row: (
            row["status"] == "CONFIRMED_70",
            row["status"] == "STRONG",
            row["status"] == "PROMISING",
            float(row.get("test_hit_pct", 0.0)),
        ),
        reverse=True,
    )
    final_path = output_prefix.with_name(f"{output_prefix.name}_final_test.csv")
    stats_path = output_prefix.with_name(f"{output_prefix.name}_search_stats.json")
    svg_path = Path(args.svg)
    write_csv(final_path, test_rows)
    write_json(stats_path, stats)
    generate_svg(svg_path, test_rows)
    generate_report(Path(args.report), test_rows, development_rows, coverage, stats, svg_path)
    print(f"REPORT {Path(args.report).resolve()}", flush=True)
    print(f"FINAL {final_path.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nested interpretable search for high-accuracy FX patterns")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--timeframes", default=",".join(TIMEFRAMES))
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--svg", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--beam-width", type=int, default=24)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--max-frozen", type=int, default=48)
    parser.add_argument("--max-per-tf", type=int, default=6)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
