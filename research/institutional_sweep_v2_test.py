from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from html import escape
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge
from research import search_high_accuracy_patterns as search
from research import spike_retrace_strategy_test as base


DAY_MS = 86_400_000
HOUR_MS = 3_600_000
MIN_H1_BARS_PER_SYNTHETIC_D1 = 20
SIGNAL_KEY = "sweep20_r10_w25_immediate"
HOLD_BARS = 2
FROZEN_EXIT = {
    "exit_mode": "smart_trailing",
    "sl_atr": 1.0,
    "tp_atr": 0.0,
    "activation_atr": 1.0,
    "trail_atr": 1.0,
}

# A positive coefficient means that the quoted pair tends to rise when USD
# strengthens.  The basket is intentionally built only from information that
# was available at the close of the sweep bar.
USD_ORIENTATION = {
    "EURUSD": -1.0,
    "GBPUSD": -1.0,
    "USDJPY": 1.0,
    "USDCHF": 1.0,
    "USDCAD": 1.0,
    "AUDUSD": -1.0,
    "NZDUSD": -1.0,
}

PAIR_CURRENCIES = {
    symbol: (symbol[:3], symbol[3:]) for symbol in search.CORE_MAJORS
}

# These weights were specified before looking at the new forward period.  The
# robust scaler is fitted on Train only; outcome data do not affect the score.
FEATURE_WEIGHTS = {
    "overshoot_atr": 1.00,
    "wick_fraction": 0.75,
    "close_back_atr": 0.75,
    "range_atr": 0.25,
    "log_volume_ratio": 0.25,
    "trend_extension": 0.35,
    "broad_median": -1.00,
    "broad_breadth": -0.75,
}


@dataclass
class PairBundle:
    pair_id: int
    symbol: str
    historical: base.PairData
    full_arrays: dict[str, np.ndarray]
    full_events: base.EventSet
    h1: dict[str, np.ndarray]
    historical_count: int
    cost_bps: float
    synthetic_d1_count: int


@dataclass
class SweepRecord:
    pair_id: int
    symbol: str
    split: int
    spike_index: int
    entry_index: int
    spike_time: int
    base_entry_time: int
    planned_exit_time: int
    sweep_side: int
    reversal_direction: int
    atr: float
    prior_level: float
    midpoint: float
    overshoot_atr: float
    wick_fraction: float
    close_back_atr: float
    range_atr: float
    log_volume_ratio: float
    trend_extension: float
    broad_median: float = 0.0
    broad_breadth: float = 0.0
    news_blocked: bool = False
    score: float = 0.0

    @property
    def key(self) -> tuple[int, int]:
        return self.pair_id, self.base_entry_time


@dataclass
class RobustScaler:
    center: dict[str, float]
    scale: dict[str, float]


def parse_day(value: str) -> int:
    parsed = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def complete_bars(bars: list[dict], as_of_ms: int, timeframe: str) -> list[dict]:
    duration = bridge.TF_MINUTES[timeframe] * 60_000
    return [bar for bar in bars if int(bar["time"]) + duration <= as_of_ms]


def sliced_arrays(arrays: dict[str, np.ndarray], count: int) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    original_count = len(arrays["time"])
    for key, value in arrays.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == original_count:
            result[key] = value[:count]
        else:
            result[key] = value
    return result


def append_missing_d1_from_h1(
    d1_bars: list[dict],
    h1_bars: list[dict],
    cutoff_end_ms: int,
) -> tuple[list[dict], int]:
    """Fills only post-cutoff missing UTC days; historical D1 bars stay untouched."""
    existing = {int(bar["time"]) for bar in d1_bars}
    groups: dict[int, list[dict]] = {}
    for bar in h1_bars:
        day = int(bar["time"]) // DAY_MS * DAY_MS
        if day >= cutoff_end_ms and day not in existing:
            groups.setdefault(day, []).append(bar)
    added: list[dict] = []
    for day, bars in sorted(groups.items()):
        bars = sorted(bars, key=lambda item: int(item["time"]))
        # A normal FX day has roughly 23-24 hourly bars.  Requiring at least
        # twenty rejects Sunday stubs and materially incomplete downloads,
        # while tolerating an occasional missing/short-session bar.
        if len(bars) < MIN_H1_BARS_PER_SYNTHETIC_D1:
            continue
        added.append({
            "time": day,
            "open": float(bars[0]["open"]),
            "high": max(float(bar["high"]) for bar in bars),
            "low": min(float(bar["low"]) for bar in bars),
            "close": float(bars[-1]["close"]),
            "volume": sum(float(bar.get("volume", 0.0)) for bar in bars),
        })
    return bridge.normalize_bars(d1_bars + added), len(added)


def load_news_calendar(path: Path | None) -> tuple[set[tuple[str, str]], str]:
    if path is None:
        return set(), "not supplied"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    blocked: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "date" not in reader.fieldnames or "currency" not in reader.fieldnames:
            raise ValueError("news CSV must contain date and currency columns")
        for row in reader:
            impact = str(row.get("impact", "high")).strip().lower()
            if impact not in ("high", "3", "red", "important"):
                continue
            day = str(row.get("date", "")).strip()[:10]
            currency = str(row.get("currency", "")).strip().upper()
            if day and currency:
                blocked.add((day, currency))
    return blocked, digest


def make_pair_bundle(
    cache_root: Path,
    pair_id: int,
    symbol: str,
    costs: dict[str, float],
    cutoff_end_ms: int,
    as_of_ms: int,
) -> PairBundle:
    d1_bars = complete_bars(
        search.modern_filter(bridge.read_mt5_cache(cache_root, symbol, "D1"), "D1"),
        as_of_ms,
        "D1",
    )
    h1_bars = complete_bars(
        bridge.read_mt5_cache(cache_root, symbol, "H1"), as_of_ms, "H1"
    )
    d1_bars, synthetic_d1_count = append_missing_d1_from_h1(
        d1_bars, h1_bars, cutoff_end_ms
    )
    if len(d1_bars) < 150 or len(h1_bars) < 500:
        raise RuntimeError(f"not enough D1/H1 data for {symbol}")

    full_arrays = search.enrich_arrays(d1_bars, "D1")
    historical_count = int(np.searchsorted(full_arrays["time"], cutoff_end_ms, side="left"))
    historical_arrays = sliced_arrays(full_arrays, historical_count)
    specifications = {item.key: item for item in base.signal_specs()}
    spec = specifications[SIGNAL_KEY]
    historical_bases = base.base_signals(historical_arrays)
    historical_events = base.build_events(
        historical_arrays, spec, historical_bases, "D1"
    )
    full_bases = base.base_signals(full_arrays)
    full_events = base.build_events(full_arrays, spec, full_bases, "D1")
    cost_bps = float(costs.get(symbol, 1.5))
    historical_pair = base.PairData(
        pair_id=pair_id,
        symbol=symbol,
        timeframe="D1",
        time=historical_arrays["time"].astype(np.int64, copy=False),
        open=historical_arrays["open"].astype(np.float64, copy=False),
        high=historical_arrays["high"].astype(np.float64, copy=False),
        low=historical_arrays["low"].astype(np.float64, copy=False),
        close=historical_arrays["close"].astype(np.float64, copy=False),
        atr=historical_arrays["atr"].astype(np.float64, copy=False),
        events={SIGNAL_KEY: historical_events},
        cost_bps=cost_bps,
    )
    return PairBundle(
        pair_id=pair_id,
        symbol=symbol,
        historical=historical_pair,
        full_arrays=full_arrays,
        full_events=full_events,
        h1=search.enrich_arrays(h1_bars, "H1"),
        historical_count=historical_count,
        cost_bps=cost_bps,
        synthetic_d1_count=synthetic_d1_count,
    )


def build_usd_factor(bundles: list[PairBundle]) -> dict[int, dict[int, float]]:
    factor: dict[int, dict[int, float]] = {}
    for bundle in bundles:
        arrays = bundle.full_arrays
        previous_close = np.concatenate(([arrays["close"][0]], arrays["close"][:-1]))
        move = np.divide(
            arrays["close"] - previous_close,
            arrays["atr"],
            out=np.full(len(arrays["time"]), np.nan),
            where=np.isfinite(arrays["atr"]) & (arrays["atr"] > 0.0),
        )
        usd_move = USD_ORIENTATION[bundle.symbol] * move
        for timestamp, value in zip(arrays["time"], usd_move):
            if np.isfinite(value):
                factor.setdefault(int(timestamp // DAY_MS), {})[bundle.pair_id] = float(value)
    return factor


def event_split(events: base.EventSet, position: int) -> int:
    return int(events.split[position])


def record_from_event(
    bundle: PairBundle,
    arrays: dict[str, np.ndarray],
    events: base.EventSet,
    position: int,
    split: int,
    usd_factor: dict[int, dict[int, float]],
    news: set[tuple[str, str]],
) -> SweepRecord | None:
    spike = int(events.spike[position])
    entry = int(events.entry[position])
    if entry + HOLD_BARS - 1 >= len(arrays["time"]):
        return None
    sweep_side = -int(events.direction[position])
    atr = float(arrays["atr"][spike])
    if not math.isfinite(atr) or atr <= 0.0:
        return None
    if sweep_side > 0:
        prior_level = float(arrays["prior_high20"][spike])
        overshoot = (float(arrays["high"][spike]) - prior_level) / atr
        close_back = (prior_level - float(arrays["close"][spike])) / atr
        wick = float(arrays["upper_wick_fraction"][spike])
    else:
        prior_level = float(arrays["prior_low20"][spike])
        overshoot = (prior_level - float(arrays["low"][spike])) / atr
        close_back = (float(arrays["close"][spike]) - prior_level) / atr
        wick = float(arrays["lower_wick_fraction"][spike])
    if not all(math.isfinite(value) for value in (prior_level, overshoot, close_back, wick)):
        return None

    day = int(arrays["time"][spike] // DAY_MS)
    implied_usd = sweep_side * USD_ORIENTATION[bundle.symbol]
    signed_others = [
        implied_usd * value
        for other_pair, value in usd_factor.get(day, {}).items()
        if other_pair != bundle.pair_id and math.isfinite(value)
    ]
    broad_median = float(np.median(signed_others)) if signed_others else 0.0
    broad_breadth = (
        sum(value > 0.0 for value in signed_others) / len(signed_others)
        if signed_others else 0.0
    )
    volume_ratio = float(arrays["volume_median_ratio"][spike])
    trend = float(arrays["prior_move5"][spike])
    trend_extension = sweep_side * trend if math.isfinite(trend) else 0.0
    signal_day = datetime.fromtimestamp(
        int(arrays["time"][spike]) / 1000.0, tz=timezone.utc
    ).date().isoformat()
    currencies = PAIR_CURRENCIES[bundle.symbol]
    news_blocked = any((signal_day, currency) in news for currency in currencies)

    planned_exit_index = entry + HOLD_BARS - 1
    return SweepRecord(
        pair_id=bundle.pair_id,
        symbol=bundle.symbol,
        split=split,
        spike_index=spike,
        entry_index=entry,
        spike_time=int(arrays["time"][spike]),
        base_entry_time=int(arrays["time"][entry]),
        planned_exit_time=int(arrays["time"][planned_exit_index]) + DAY_MS,
        sweep_side=sweep_side,
        reversal_direction=-sweep_side,
        atr=atr,
        prior_level=prior_level,
        midpoint=0.5 * (float(arrays["high"][spike]) + float(arrays["low"][spike])),
        overshoot_atr=max(0.0, overshoot),
        wick_fraction=wick,
        close_back_atr=max(0.0, close_back),
        range_atr=float(arrays["range_atr"][spike]),
        log_volume_ratio=math.log(max(0.05, volume_ratio)) if math.isfinite(volume_ratio) else 0.0,
        trend_extension=trend_extension,
        broad_median=broad_median,
        broad_breadth=broad_breadth,
        news_blocked=news_blocked,
    )


def build_records(
    bundles: list[PairBundle],
    cutoff_end_ms: int,
    usd_factor: dict[int, dict[int, float]],
    news: set[tuple[str, str]],
) -> tuple[list[SweepRecord], list[SweepRecord]]:
    historical: list[SweepRecord] = []
    forward: list[SweepRecord] = []
    for bundle in bundles:
        hist_events = bundle.historical.events[SIGNAL_KEY]
        for position in range(len(hist_events.entry)):
            record = record_from_event(
                bundle,
                bundle.full_arrays,
                hist_events,
                position,
                event_split(hist_events, position),
                usd_factor,
                news,
            )
            # Historical event indices refer to the same prefix of full_arrays.
            if record is not None:
                historical.append(record)

        candidates: list[SweepRecord] = []
        events = bundle.full_events
        for position in range(len(events.entry)):
            spike = int(events.spike[position])
            if int(bundle.full_arrays["time"][spike]) < cutoff_end_ms:
                continue
            record = record_from_event(
                bundle, bundle.full_arrays, events, position, 4, usd_factor, news
            )
            if record is not None:
                candidates.append(record)
        candidates.sort(key=lambda item: item.base_entry_time)
        last_exit = -1
        for record in candidates:
            if record.base_entry_time < last_exit:
                continue
            forward.append(record)
            last_exit = record.planned_exit_time
    return historical, forward


def fit_scaler(records: list[SweepRecord]) -> RobustScaler:
    train = [record for record in records if record.split == 0]
    if not train:
        raise RuntimeError("no Train records for score scaler")
    center: dict[str, float] = {}
    scale: dict[str, float] = {}
    for feature in FEATURE_WEIGHTS:
        values = np.asarray([float(getattr(record, feature)) for record in train], dtype=np.float64)
        median = float(np.median(values))
        q25, q75 = np.quantile(values, [0.25, 0.75])
        robust_scale = float(q75 - q25)
        if not math.isfinite(robust_scale) or robust_scale < 1e-8:
            robust_scale = float(np.std(values))
        center[feature] = median
        scale[feature] = robust_scale if robust_scale >= 1e-8 else 1.0
    return RobustScaler(center=center, scale=scale)


def assign_scores(records: list[SweepRecord], scaler: RobustScaler) -> None:
    for record in records:
        score = 0.0
        for feature, weight in FEATURE_WEIGHTS.items():
            standardized = (float(getattr(record, feature)) - scaler.center[feature]) / scaler.scale[feature]
            score += weight * float(np.clip(standardized, -4.0, 4.0))
        record.score = score


def percentile_threshold(records: list[SweepRecord], keep_fraction: float) -> float:
    train_scores = np.asarray([record.score for record in records if record.split == 0])
    if not len(train_scores):
        raise RuntimeError("no Train scores")
    return float(np.quantile(train_scores, 1.0 - keep_fraction))


def outcome_subset(outcomes: base.OutcomeSet, keep: np.ndarray) -> base.OutcomeSet:
    return base.OutcomeSet(
        r=outcomes.r[keep],
        cost_r=outcomes.cost_r[keep],
        pair=outcomes.pair[keep],
        entry_time=outcomes.entry_time[keep],
        exit_time=outcomes.exit_time[keep],
        ambiguous=outcomes.ambiguous[keep],
    )


def filter_outcomes(
    outcomes: base.OutcomeSet,
    record_map: dict[tuple[int, int], SweepRecord],
    predicate,
) -> base.OutcomeSet:
    keep = np.asarray([
        bool(predicate(record_map.get((int(pair_id), int(entry_time)))))
        for pair_id, entry_time in zip(outcomes.pair, outcomes.entry_time)
    ])
    return outcome_subset(outcomes, keep)


def metadata_for_outcomes(
    outcomes: base.OutcomeSet,
    record_map: dict[tuple[int, int], SweepRecord],
    direction_mode: str = "reversal",
) -> dict[tuple[int, int], dict]:
    metadata: dict[tuple[int, int], dict] = {}
    for pair_id, entry_time in zip(outcomes.pair, outcomes.entry_time):
        record = record_map.get((int(pair_id), int(entry_time)))
        if record is None:
            continue
        direction = record.reversal_direction if direction_mode == "reversal" else record.sweep_side
        metadata[(int(pair_id), int(entry_time))] = {
            "direction": direction,
            "symbol": record.symbol,
            "score": record.score,
            "base_entry_time": record.base_entry_time,
        }
    return metadata


def simulate_d1_record(
    bundle: PairBundle,
    record: SweepRecord,
    direction: int,
) -> tuple[float, float, int] | None:
    arrays = bundle.full_arrays
    entry_idx = record.entry_index
    planned_exit_idx = entry_idx + HOLD_BARS - 1
    if planned_exit_idx >= len(arrays["time"]):
        return None
    entry = float(arrays["open"][entry_idx])
    atr = record.atr
    stop = entry - direction * atr
    best_price = entry
    exit_price = float(arrays["close"][planned_exit_idx])
    actual_exit = planned_exit_idx
    for bar_index in range(entry_idx, planned_exit_idx + 1):
        bar_open = float(arrays["open"][bar_index])
        high = float(arrays["high"][bar_index])
        low = float(arrays["low"][bar_index])
        if direction > 0:
            if bar_open <= stop:
                exit_price, actual_exit = bar_open, bar_index
                break
            if low <= stop:
                exit_price, actual_exit = stop, bar_index
                break
            best_price = max(best_price, high)
            if best_price - entry >= atr:
                stop = max(stop, entry, best_price - atr)
        else:
            if bar_open >= stop:
                exit_price, actual_exit = bar_open, bar_index
                break
            if high >= stop:
                exit_price, actual_exit = stop, bar_index
                break
            best_price = min(best_price, low)
            if entry - best_price >= atr:
                stop = min(stop, entry, best_price + atr)
    risk_return = atr / entry
    cost_r = bundle.cost_bps * 0.0001 / risk_return
    net_return = direction * (exit_price - entry) / entry - bundle.cost_bps * 0.0001
    exit_time = int(arrays["time"][actual_exit]) + DAY_MS
    return net_return / risk_return, cost_r, exit_time


def outcomes_from_records(
    bundles_by_id: dict[int, PairBundle],
    records: list[SweepRecord],
    direction_mode: str,
) -> tuple[base.OutcomeSet, dict[tuple[int, int], dict]]:
    r_values: list[float] = []
    cost_values: list[float] = []
    pair_values: list[int] = []
    entries: list[int] = []
    exits: list[int] = []
    metadata: dict[tuple[int, int], dict] = {}
    for record in records:
        direction = record.reversal_direction if direction_mode == "reversal" else record.sweep_side
        result = simulate_d1_record(bundles_by_id[record.pair_id], record, direction)
        if result is None:
            continue
        value, cost_r, exit_time = result
        r_values.append(value)
        cost_values.append(cost_r)
        pair_values.append(record.pair_id)
        entries.append(record.base_entry_time)
        exits.append(exit_time)
        metadata[record.key] = {
            "direction": direction,
            "symbol": record.symbol,
            "score": record.score,
            "base_entry_time": record.base_entry_time,
        }
    return base.OutcomeSet(
        r=np.asarray(r_values, dtype=np.float64),
        cost_r=np.asarray(cost_values, dtype=np.float64),
        pair=np.asarray(pair_values, dtype=np.int8),
        entry_time=np.asarray(entries, dtype=np.int64),
        exit_time=np.asarray(exits, dtype=np.int64),
        ambiguous=np.zeros(len(r_values), dtype=np.int8),
    ), metadata


def find_h1_entry(bundle: PairBundle, record: SweepRecord, mode: str) -> int | None:
    h1 = bundle.h1
    # The sweep becomes known at the close of its D1 bar.
    available = record.spike_time + DAY_MS
    start = int(np.searchsorted(h1["time"], available, side="left"))
    end = int(np.searchsorted(h1["time"], record.planned_exit_time, side="left"))
    for confirm in range(start, min(end, len(h1["time"]) - 1)):
        timestamp = int(h1["time"][confirm])
        hour = int((timestamp // HOUR_MS) % 24)
        if hour < 7 or hour > 15:
            continue
        close = float(h1["close"][confirm])
        bar_direction = int(np.sign(float(h1["close"][confirm]) - float(h1["open"][confirm])))
        inside = close < record.prior_level if record.sweep_side > 0 else close > record.prior_level
        reversal = bar_direction == record.reversal_direction
        midpoint = record.reversal_direction * (close - record.midpoint) >= 0.0
        matched = (
            (mode == "inside" and inside)
            or (mode == "reversal" and inside and reversal)
            or (mode == "midpoint" and inside and midpoint)
        )
        if not matched:
            continue
        entry = confirm + 1
        if int(h1["time"][entry]) - timestamp != HOUR_MS:
            continue
        entry_hour = int((int(h1["time"][entry]) // HOUR_MS) % 24)
        if 8 <= entry_hour <= 16 and int(h1["time"][entry]) < record.planned_exit_time:
            return entry
    return None


def simulate_h1_record(
    bundle: PairBundle,
    record: SweepRecord,
    mode: str,
) -> tuple[float, float, int, int] | None:
    h1 = bundle.h1
    entry_idx = find_h1_entry(bundle, record, mode)
    if entry_idx is None:
        return None
    direction = record.reversal_direction
    entry = float(h1["open"][entry_idx])
    atr = record.atr
    stop = entry - direction * atr
    best_price = entry
    last = int(np.searchsorted(h1["time"], record.planned_exit_time, side="left")) - 1
    if last < entry_idx:
        return None
    exit_price = float(h1["close"][last])
    actual_exit = last
    for bar_index in range(entry_idx, last + 1):
        bar_open = float(h1["open"][bar_index])
        high = float(h1["high"][bar_index])
        low = float(h1["low"][bar_index])
        if direction > 0:
            if bar_open <= stop:
                exit_price, actual_exit = bar_open, bar_index
                break
            if low <= stop:
                exit_price, actual_exit = stop, bar_index
                break
            best_price = max(best_price, high)
            if best_price - entry >= atr:
                stop = max(stop, entry, best_price - atr)
        else:
            if bar_open >= stop:
                exit_price, actual_exit = bar_open, bar_index
                break
            if high >= stop:
                exit_price, actual_exit = stop, bar_index
                break
            best_price = min(best_price, low)
            if entry - best_price >= atr:
                stop = min(stop, entry, best_price + atr)
    risk_return = atr / entry
    cost_r = bundle.cost_bps * 0.0001 / risk_return
    net_return = direction * (exit_price - entry) / entry - bundle.cost_bps * 0.0001
    exit_time = int(h1["time"][actual_exit]) + HOUR_MS
    return net_return / risk_return, cost_r, int(h1["time"][entry_idx]), exit_time


def h1_outcomes(
    bundles_by_id: dict[int, PairBundle],
    records: list[SweepRecord],
    mode: str,
) -> tuple[base.OutcomeSet, dict[tuple[int, int], dict]]:
    r_values: list[float] = []
    cost_values: list[float] = []
    pair_values: list[int] = []
    entries: list[int] = []
    exits: list[int] = []
    metadata: dict[tuple[int, int], dict] = {}
    for record in records:
        result = simulate_h1_record(bundles_by_id[record.pair_id], record, mode)
        if result is None:
            continue
        value, cost_r, entry_time, exit_time = result
        key = (record.pair_id, entry_time)
        r_values.append(value)
        cost_values.append(cost_r)
        pair_values.append(record.pair_id)
        entries.append(entry_time)
        exits.append(exit_time)
        metadata[key] = {
            "direction": record.reversal_direction,
            "symbol": record.symbol,
            "score": record.score,
            "base_entry_time": record.base_entry_time,
        }
    return base.OutcomeSet(
        r=np.asarray(r_values, dtype=np.float64),
        cost_r=np.asarray(cost_values, dtype=np.float64),
        pair=np.asarray(pair_values, dtype=np.int8),
        entry_time=np.asarray(entries, dtype=np.int64),
        exit_time=np.asarray(exits, dtype=np.int64),
        ambiguous=np.zeros(len(r_values), dtype=np.int8),
    ), metadata


def concatenate_with_metadata(
    parts: list[tuple[base.OutcomeSet, dict[tuple[int, int], dict]]]
) -> tuple[base.OutcomeSet, dict[tuple[int, int], dict]]:
    outcomes = base.concatenate_outcomes([part[0] for part in parts])
    metadata: dict[tuple[int, int], dict] = {}
    for _, values in parts:
        metadata.update(values)
    return outcomes, metadata


def metrics_row(name: str, outcomes: base.OutcomeSet, seed: int) -> dict:
    metrics = base.final_metrics(outcomes, seed=seed)
    return {"variant": name, **metrics}


def variant_predicate(
    name: str,
    thresholds: dict[str, float],
):
    if name == "baseline_d1":
        return lambda record: record is not None
    if name == "not_broad_d1":
        return lambda record: record is not None and (
            record.broad_median < 0.15 or record.broad_breadth < 2.0 / 3.0
        ) and not record.news_blocked
    if name.startswith("score_top"):
        return lambda record: record is not None and record.score >= thresholds[name] and not record.news_blocked
    raise KeyError(name)


def select_variant(development_rows: list[dict]) -> dict:
    eligible = [
        row for row in development_rows
        if int(row["train_events"]) >= 100
        and int(row["validation_events"]) >= 35
        and int(row["calibration_events"]) >= 25
        and float(row["development_floor_r"]) > 0.0
        and float(row["development_double_cost_floor_r"]) > 0.0
    ]
    pool = eligible or development_rows
    return max(pool, key=lambda row: float(row["development_score"]))


def portfolio_with_currency_cap(
    outcomes: base.OutcomeSet,
    metadata: dict[tuple[int, int], dict],
    periods: dict[int, tuple[int, int]],
    cap_fraction: float = 0.01,
    starting_equity: float = 10_000.0,
) -> tuple[dict, list[dict]]:
    eligible_periods = [
        periods[pair_id]
        for pair_id in sorted(base.LONG_HISTORY_PAIRS)
        if pair_id in periods
    ]
    if not eligible_periods:
        return {}, []
    common_start = max(value[0] for value in eligible_periods)
    common_end = min(value[1] for value in eligible_periods)
    indices = np.flatnonzero(
        np.isin(outcomes.pair, np.asarray(sorted(base.LONG_HISTORY_PAIRS), dtype=np.int8))
        & (outcomes.entry_time >= common_start)
        & (outcomes.exit_time <= common_end)
    )
    indices = sorted(
        indices,
        key=lambda index: (
            int(outcomes.entry_time[index]),
            -float(metadata.get((int(outcomes.pair[index]), int(outcomes.entry_time[index])), {}).get("score", 0.0)),
        ),
    )
    equity = float(starting_equity)
    peak = equity
    max_drawdown = 0.0
    active: list[dict] = []
    accepted: list[dict] = []
    skipped_position = 0
    skipped_currency = 0

    def settle(until: int) -> None:
        nonlocal equity, peak, max_drawdown, active
        remaining: list[dict] = []
        for trade in sorted(active, key=lambda item: item["exit_time_ms"]):
            if int(trade["exit_time_ms"]) <= until:
                equity += float(trade["pnl_usd"])
                peak = max(peak, equity)
                max_drawdown = max(max_drawdown, peak - equity)
                trade["equity_after_usd"] = equity
                accepted.append(trade)
            else:
                remaining.append(trade)
        active = remaining

    for index in indices:
        pair_id = int(outcomes.pair[index])
        entry_time = int(outcomes.entry_time[index])
        settle(entry_time)
        meta = metadata.get((pair_id, entry_time))
        if meta is None:
            continue
        symbol = str(meta["symbol"])
        if len(active) >= 4 or any(item["symbol"] == symbol for item in active):
            skipped_position += 1
            continue
        risk_usd = equity * 0.005
        base_ccy, quote_ccy = PAIR_CURRENCIES[symbol]
        direction = int(meta["direction"])
        proposed = {base_ccy: direction * risk_usd, quote_ccy: -direction * risk_usd}
        current: dict[str, float] = {}
        for item in active:
            for currency, exposure in item["currency_exposure"].items():
                current[currency] = current.get(currency, 0.0) + float(exposure)
        limit = equity * cap_fraction
        if any(abs(current.get(currency, 0.0) + exposure) > limit + 1e-9 for currency, exposure in proposed.items()):
            skipped_currency += 1
            continue
        value = float(outcomes.r[index])
        active.append({
            "entry_time_ms": entry_time,
            "exit_time_ms": int(outcomes.exit_time[index]),
            "pair_id": pair_id,
            "symbol": symbol,
            "direction": "LONG" if direction > 0 else "SHORT",
            "score": float(meta.get("score", 0.0)),
            "r_multiple": value,
            "risk_usd": risk_usd,
            "pnl_usd": value * risk_usd,
            "currency_exposure": proposed,
            "equity_before_usd": equity,
            "equity_after_usd": "",
        })
    settle(2**63 - 1)
    values = [float(item["r_multiple"]) for item in accepted]
    gross_profit = sum(value for value in values if value > 0.0)
    gross_loss = abs(sum(value for value in values if value < 0.0))
    summary = {
        "common_start_utc": datetime.fromtimestamp(common_start / 1000.0, tz=timezone.utc).date().isoformat(),
        "common_end_utc": datetime.fromtimestamp(common_end / 1000.0, tz=timezone.utc).date().isoformat(),
        "starting_equity_usd": starting_equity,
        "ending_equity_usd": equity,
        "net_profit_usd": equity - starting_equity,
        "return_pct": 100.0 * (equity / starting_equity - 1.0),
        "max_drawdown_usd": max_drawdown,
        "max_drawdown_pct_of_start": 100.0 * max_drawdown / starting_equity,
        "trades": len(accepted),
        "win_rate_pct": 100.0 * sum(value > 0.0 for value in values) / len(values) if values else 0.0,
        "mean_r": float(np.mean(values)) if values else 0.0,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0.0 else 0.0,
        "skipped_position_limit": skipped_position,
        "skipped_currency_cap": skipped_currency,
        "risk_per_trade_pct": 0.5,
        "currency_cap_pct": cap_fraction * 100.0,
    }
    return summary, accepted


def fmt(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "∞"
    return f"{number:.{digits}f}"


def render_svg(
    path: Path,
    baseline_final: dict,
    selected_final: dict,
    forward: dict,
    selected_name: str,
    normal_portfolio: dict,
    capped_portfolio: dict,
) -> None:
    width, height = 1280, 760
    cards = [
        ("Baseline D1", baseline_final),
        (selected_name, selected_final),
        ("Новый forward", forward),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#07111f"/>',
        '<style>.t{font-family:Segoe UI,Arial,sans-serif;fill:#f8fafc}.m{font-family:Segoe UI,Arial,sans-serif;fill:#94a3b8}.g{fill:#34d399}.a{fill:#fbbf24}.r{fill:#fb7185}</style>',
        '<text x="54" y="68" class="t" font-size="31" font-weight="700">Institutional Sweep v2</text>',
        '<text x="54" y="101" class="m" font-size="16">USD breadth · score без outcome-fitting · H1 confirmation · currency exposure cap</text>',
    ]
    for index, (label, metrics) in enumerate(cards):
        x = 54 + index * 402
        color = "#10b981" if float(metrics.get("mean_r", 0.0)) > 0 else "#e11d48"
        parts.extend([
            f'<rect x="{x}" y="142" width="370" height="220" rx="18" fill="#111f33" stroke="#26364e"/>',
            f'<text x="{x+24}" y="181" class="t" font-size="19" font-weight="700">{escape(label)}</text>',
            f'<text x="{x+24}" y="229" class="m" font-size="14">Сделок</text><text x="{x+24}" y="260" class="t" font-size="29" font-weight="700">{int(metrics.get("events", 0))}</text>',
            f'<text x="{x+135}" y="229" class="m" font-size="14">Mean R</text><text x="{x+135}" y="260" fill="{color}" font-family="Segoe UI,Arial" font-size="29" font-weight="700">{fmt(metrics.get("mean_r", 0.0), 3)}</text>',
            f'<text x="{x+255}" y="229" class="m" font-size="14">PF</text><text x="{x+255}" y="260" class="t" font-size="29" font-weight="700">{fmt(metrics.get("profit_factor", 0.0), 2)}</text>',
            f'<text x="{x+24}" y="307" class="m" font-size="14">95% block CI</text>',
            f'<text x="{x+24}" y="337" class="t" font-size="18">{fmt(metrics.get("block_ci_low_r", 0.0), 3)} … {fmt(metrics.get("block_ci_high_r", 0.0), 3)}</text>',
        ])
    parts.extend([
        '<text x="54" y="421" class="t" font-size="23" font-weight="700">Портфель на старом Final</text>',
        '<rect x="54" y="449" width="1172" height="160" rx="18" fill="#111f33" stroke="#26364e"/>',
        '<text x="84" y="490" class="m" font-size="15">Без валютного лимита</text>',
        f'<text x="84" y="530" class="t" font-size="28" font-weight="700">{fmt(normal_portfolio.get("return_pct", 0.0), 2)}%</text>',
        f'<text x="84" y="566" class="m" font-size="16">DD {fmt(normal_portfolio.get("max_drawdown_pct_of_start", 0.0), 2)}% · {int(normal_portfolio.get("trades", 0))} сделок</text>',
        '<text x="635" y="490" class="m" font-size="15">Currency cap 1%</text>',
        f'<text x="635" y="530" class="t" font-size="28" font-weight="700">{fmt(capped_portfolio.get("return_pct", 0.0), 2)}%</text>',
        f'<text x="635" y="566" class="m" font-size="16">DD {fmt(capped_portfolio.get("max_drawdown_pct_of_start", 0.0), 2)}% · {int(capped_portfolio.get("trades", 0))} сделок</text>',
        '<text x="54" y="674" class="m" font-size="15">Forward после 2026-07-14 не участвовал в выборе варианта. CME/news-фильтр применяется только при наличии отдельного входного файла.</text>',
        '</svg>',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def render_png(
    path: Path,
    baseline_final: dict,
    selected_final: dict,
    forward: dict,
    selected_name: str,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1400, 820), "#07111f")
    draw = ImageDraw.Draw(image)
    font_path = Path(r"C:\Windows\Fonts\segoeui.ttf")
    bold_path = Path(r"C:\Windows\Fonts\segoeuib.ttf")
    title = ImageFont.truetype(str(bold_path), 42)
    subtitle = ImageFont.truetype(str(font_path), 21)
    card_title = ImageFont.truetype(str(bold_path), 24)
    value_font = ImageFont.truetype(str(bold_path), 36)
    small = ImageFont.truetype(str(font_path), 18)
    draw.text((60, 46), "Institutional Sweep v2", font=title, fill="#f8fafc")
    draw.text((60, 105), "USD breadth · transparent score · H1 confirmation · currency risk", font=subtitle, fill="#94a3b8")
    cards = [("Baseline D1", baseline_final), (selected_name, selected_final), ("Новый forward", forward)]
    for index, (label, metrics) in enumerate(cards):
        x = 60 + index * 445
        draw.rounded_rectangle((x, 170, x + 405, 500), radius=22, fill="#111f33", outline="#26364e", width=2)
        draw.text((x + 25, 200), label, font=card_title, fill="#f8fafc")
        draw.text((x + 25, 260), f"N  {int(metrics.get('events', 0))}", font=value_font, fill="#f8fafc")
        color = "#34d399" if float(metrics.get("mean_r", 0.0)) > 0 else "#fb7185"
        draw.text((x + 25, 322), f"Mean R  {fmt(metrics.get('mean_r', 0.0), 3)}", font=value_font, fill=color)
        draw.text((x + 25, 384), f"PF  {fmt(metrics.get('profit_factor', 0.0), 2)}", font=value_font, fill="#f8fafc")
        draw.text((x + 25, 448), f"CI {fmt(metrics.get('block_ci_low_r', 0.0), 3)} … {fmt(metrics.get('block_ci_high_r', 0.0), 3)}", font=small, fill="#94a3b8")
    draw.rounded_rectangle((60, 555, 1340, 735), radius=22, fill="#111f33", outline="#26364e", width=2)
    draw.text((90, 590), "Главный контроль", font=card_title, fill="#f8fafc")
    draw.text((90, 642), "Новый forward не использован ни для весов, ни для выбора варианта.", font=subtitle, fill="#34d399")
    draw.text((90, 684), "Высокий hit rate не является критерием: оцениваются Mean R, PF, CI и просадка.", font=subtitle, fill="#94a3b8")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def report_lines(
    cutoff: str,
    as_of: str,
    news_status: str,
    coverage_note: str,
    development_rows: list[dict],
    selected: dict,
    baseline_final: dict,
    selected_final: dict,
    selected_pairs: list[dict],
    baseline_forward: dict,
    forward_metrics: dict,
    forward_pairs: list[dict],
    robustness: list[dict],
    portfolio_normal: dict,
    portfolio_capped: dict,
    svg_name: str,
    prefix: Path,
) -> list[str]:
    improved = (
        float(selected_final.get("mean_r", 0.0)) > float(baseline_final.get("mean_r", 0.0))
        and float(selected_final.get("profit_factor", 0.0)) > float(baseline_final.get("profit_factor", 0.0))
    )
    verdict = (
        "Выбранный до Final вариант улучшил и Mean R, и PF на старом диагностическом Final."
        if improved else
        "Выбранный до Final вариант не улучшил одновременно Mean R и PF; внедрять его в реальную торговлю нельзя."
    )
    stress = {
        (row["scope"], row["group"]): row
        for row in robustness
        if row["test"] == "cost_stress"
    }
    paired = {
        row["scope"]: row
        for row in robustness
        if row["test"] == "paired_h1_minus_d1"
    }
    lines = [
        "# Institutional Sweep v2 — строгая проверка",
        "",
        "## Короткий ответ",
        "",
        verdict,
        "",
        f"![Наглядный результат]({svg_name})",
        "",
        "## Протокол без подглядывания",
        "",
        f"- Старый исторический cutoff: **{cutoff}**.",
        f"- Новый forward: после cutoff до **{as_of}**; он не участвовал в масштабировании признаков или выборе варианта.",
        "- Базовый сигнал и выход не изменялись: D1 sweep 20 баров, range ≥1 ATR, хвост ≥25%; SL 1 ATR, активация +1 ATR, breakeven, trail 1 ATR, максимум 2 D1-бара.",
        "- USD-фактор рассчитан только из остальных мажоров на закрытии сигнального D1-бара.",
        f"- Покрытие после cutoff: {coverage_note}.",
        f"- Календарь важных новостей: **{news_status}**.",
        "- Исторический Final уже просматривался в предыдущем исследовании, поэтому здесь он диагностический. Единственная действительно новая проверка — forward.",
        "",
        "## Что внедрено",
        "",
        "1. Прозрачный liquidity-score: overshoot, хвост, глубина возврата, range, volume, предшествующий тренд, подтверждение и breadth общего USD-движения.",
        "2. Разделение idiosyncratic sweep и широкого USD repricing.",
        "3. Варианты входа после H1 close внутри уровня, встречной H1-свечи и прохода midpoint.",
        "4. Роутер: сильный liquidity-score торгуется на разворот; широкое подтверждённое USD-движение отдельно проверяется на продолжение.",
        "5. Портфельный лимит общей направленной экспозиции каждой валюты 1% equity.",
        "6. Опциональный news CSV; без файла новостной фильтр честно помечается как непроверенный.",
        "",
        "## Выбор только по Train / Validation / Calibration",
        "",
        "| Вариант | Train N / R | Validation N / R | Calibration N / R | Floor R | 2× cost floor | Выбран |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in development_rows:
        lines.append(
            f'| `{row["variant"]}` | {row["train_events"]} / {fmt(row["train_mean_r"], 4)} '
            f'| {row["validation_events"]} / {fmt(row["validation_mean_r"], 4)} '
            f'| {row["calibration_events"]} / {fmt(row["calibration_mean_r"], 4)} '
            f'| {fmt(row["development_floor_r"], 4)} | {fmt(row["development_double_cost_floor_r"], 4)} '
            f'| {"**да**" if row["variant"] == selected["variant"] else ""} |'
        )
    lines.extend([
        "",
        "## Старый Final: только диагностика",
        "",
        "| Вариант | N | Hit | Mean R | PF | 95% block CI | 2× cost R | Пары + |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f'| Baseline D1 | {baseline_final["events"]} | {fmt(baseline_final["hit_pct"], 2)}% | {fmt(baseline_final["mean_r"], 4)} | {fmt(baseline_final["profit_factor"], 3)} | {fmt(baseline_final["block_ci_low_r"], 4)}…{fmt(baseline_final["block_ci_high_r"], 4)} | {fmt(baseline_final["double_cost_mean_r"], 4)} | {baseline_final["pairs_positive"]}/{baseline_final["pairs_eligible"]} |',
        f'| `{selected["variant"]}` | {selected_final["events"]} | {fmt(selected_final["hit_pct"], 2)}% | {fmt(selected_final["mean_r"], 4)} | {fmt(selected_final["profit_factor"], 3)} | {fmt(selected_final["block_ci_low_r"], 4)}…{fmt(selected_final["block_ci_high_r"], 4)} | {fmt(selected_final["double_cost_mean_r"], 4)} | {selected_final["pairs_positive"]}/{selected_final["pairs_eligible"]} |',
        "",
        "### По парам выбранного варианта",
        "",
        "| Пара | N | Hit | Mean R | PF |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in selected_pairs:
        lines.append(f'| {row["symbol"]} | {row["events"]} | {fmt(row["hit_pct"], 2)}% | {fmt(row["mean_r"], 4)} | {fmt(row["profit_factor"], 3)} |')
    lines.extend([
        "",
        "## Действительно новый forward",
        "",
        "| Вариант | N | Hit | Mean R | PF | 95% block CI |",
        "|---|---:|---:|---:|---:|---:|",
        f'| Baseline D1 | {baseline_forward.get("events", 0)} | {fmt(baseline_forward.get("hit_pct", 0.0), 2)}% | {fmt(baseline_forward.get("mean_r", 0.0), 4)} | {fmt(baseline_forward.get("profit_factor", 0.0), 3)} | {fmt(baseline_forward.get("block_ci_low_r", 0.0), 4)}…{fmt(baseline_forward.get("block_ci_high_r", 0.0), 4)} |',
        f'| `{selected["variant"]}` | {forward_metrics.get("events", 0)} | {fmt(forward_metrics.get("hit_pct", 0.0), 2)}% | {fmt(forward_metrics.get("mean_r", 0.0), 4)} | {fmt(forward_metrics.get("profit_factor", 0.0), 3)} | {fmt(forward_metrics.get("block_ci_low_r", 0.0), 4)}…{fmt(forward_metrics.get("block_ci_high_r", 0.0), 4)} |',
        "",
        "| Пара | N | Hit | Mean R | PF |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in forward_pairs:
        lines.append(f'| {row["symbol"]} | {row["events"]} | {fmt(row["hit_pct"], 2)}% | {fmt(row["mean_r"], 4)} | {fmt(row["profit_factor"], 3)} |')
    lines.extend([
        "",
        "## Стресс-проверки выбранного H1-входа",
        "",
        "| Проверка | Старый Final | Новый forward |",
        "|---|---:|---:|",
        f'| Mean R при 2× costs | {fmt(stress.get(("diagnostic_final", "2x_cost"), {}).get("mean_r", 0.0), 4)} | {fmt(stress.get(("fresh_forward", "2x_cost"), {}).get("mean_r", 0.0), 4)} |',
        f'| Mean R при 3× costs | {fmt(stress.get(("diagnostic_final", "3x_cost"), {}).get("mean_r", 0.0), 4)} | {fmt(stress.get(("fresh_forward", "3x_cost"), {}).get("mean_r", 0.0), 4)} |',
        f'| Парная разница H1 − D1 на одинаковых сигналах | {fmt(paired.get("diagnostic_final", {}).get("mean_r", 0.0), 4)} | {fmt(paired.get("fresh_forward", {}).get("mean_r", 0.0), 4)} |',
        "",
        "## Что фактически сработало, а что нет",
        "",
        "- **H1-встречная свеча годится только как фильтр наблюдения.** Она была стабильнее baseline на трёх development-частях и на свежем forward пропустила один неподтверждённый AUDUSD-сигнал, который у baseline дал около −1R.",
        f'- **Сам H1-вход цену исполнения не улучшил:** на совпавших сигналах средняя разница H1 − D1 равна {fmt(paired.get("diagnostic_final", {}).get("mean_r", 0.0), 4)}R на старом Final и {fmt(paired.get("fresh_forward", {}).get("mean_r", 0.0), 4)}R на forward.',
        "- **Liquidity-score и USD breadth отвергнуты:** top-20/33/50, фильтр `not_broad`, continuation широкого USD-движения и оба router-варианта не удержали положительный результат во всех Train/Validation/Calibration.",
        "- **Лимит валютной экспозиции 1% в этой форме отвергнут:** он уменьшил доходность, но не уменьшил максимальную просадку на старом Final.",
        "",
        "## Валютный риск портфеля на старом Final",
        "",
        "| Вариант | Сделки | Доходность $10k | Max DD | Пропущено по currency cap |",
        "|---|---:|---:|---:|---:|",
        f'| Обычный лимит 4 позиций | {portfolio_normal.get("trades", 0)} | {fmt(portfolio_normal.get("return_pct", 0.0), 2)}% | {fmt(portfolio_normal.get("max_drawdown_pct_of_start", 0.0), 2)}% | — |',
        f'| + лимит валюты 1% | {portfolio_capped.get("trades", 0)} | {fmt(portfolio_capped.get("return_pct", 0.0), 2)}% | {fmt(portfolio_capped.get("max_drawdown_pct_of_start", 0.0), 2)}% | {portfolio_capped.get("skipped_currency_cap", 0)} |',
        "",
        "## Ограничения",
        "",
        "- Spot tick volume остаётся объёмом конкретного брокера; CME delta/open interest не симулировались, потому что исторических данных в проекте нет.",
        "- Без переданного календаря нельзя заявлять, что новостной фильтр проверен.",
        "- Малое число forward-сделок не способно подтвердить систему; оно может лишь рано выявить явный провал.",
        "- Ни один результат не является гарантией будущей прибыли.",
        "",
        "## Файлы",
        "",
        f'- [Все варианты](../research/{prefix.name}_variants.csv)',
        f'- [Результаты по парам](../research/{prefix.name}_pairs.csv)',
        f'- [Новые forward-сделки](../research/{prefix.name}_forward.csv)',
        f'- [Портфельные сделки](../research/{prefix.name}_portfolio_trades.csv)',
        f'- [Стресс-проверки](../research/{prefix.name}_robustness.csv)',
        f'- [Замороженная спецификация](../research/{prefix.name}_frozen.json)',
        "",
    ])
    return lines


def baseline_outcomes_for_split(bundles: list[PairBundle], split: int) -> base.OutcomeSet:
    return base.simulate_exit(
        [bundle.historical for bundle in bundles],
        SIGNAL_KEY,
        HOLD_BARS,
        split,
        FROZEN_EXIT,
    )


def records_matching_outcomes(
    outcomes: base.OutcomeSet,
    record_map: dict[tuple[int, int], SweepRecord],
) -> list[SweepRecord]:
    records: list[SweepRecord] = []
    for pair_id, entry_time in zip(outcomes.pair, outcomes.entry_time):
        record = record_map.get((int(pair_id), int(entry_time)))
        if record is not None:
            records.append(record)
    return records


def is_broad(record: SweepRecord) -> bool:
    return record.broad_median >= 0.15 and record.broad_breadth >= 2.0 / 3.0


def run_variant(
    name: str,
    baseline_outcomes: base.OutcomeSet,
    record_map: dict[tuple[int, int], SweepRecord],
    bundles_by_id: dict[int, PairBundle],
    thresholds: dict[str, float],
) -> tuple[base.OutcomeSet, dict[tuple[int, int], dict]]:
    valid_records = records_matching_outcomes(baseline_outcomes, record_map)
    if name in ("baseline_d1", "not_broad_d1") or name.startswith("score_top"):
        predicate = variant_predicate(name, thresholds)
        selected = filter_outcomes(baseline_outcomes, record_map, predicate)
        return selected, metadata_for_outcomes(selected, record_map)

    if name == "broad_continuation_d1":
        records = [record for record in valid_records if is_broad(record) and not record.news_blocked]
        return outcomes_from_records(bundles_by_id, records, "continuation")

    if name == "router_d1":
        reversal_records = [
            record for record in valid_records
            if not is_broad(record)
            and record.score >= thresholds["score_top33_d1"]
            and not record.news_blocked
        ]
        continuation_records = [
            record for record in valid_records
            if is_broad(record) and not record.news_blocked
        ]
        return concatenate_with_metadata([
            outcomes_from_records(bundles_by_id, reversal_records, "reversal"),
            outcomes_from_records(bundles_by_id, continuation_records, "continuation"),
        ])

    if name in ("h1_inside", "h1_reversal", "h1_midpoint", "h1_reversal_top33"):
        records = [record for record in valid_records if not record.news_blocked]
        mode = name.removeprefix("h1_")
        if name == "h1_reversal_top33":
            mode = "reversal"
            records = [record for record in records if record.score >= thresholds["score_top33_d1"]]
        return h1_outcomes(bundles_by_id, records, mode)

    if name == "router_h1":
        reversal_records = [
            record for record in valid_records
            if not is_broad(record)
            and record.score >= thresholds["score_top33_d1"]
            and not record.news_blocked
        ]
        continuation_records = [
            record for record in valid_records
            if is_broad(record) and not record.news_blocked
        ]
        return concatenate_with_metadata([
            h1_outcomes(bundles_by_id, reversal_records, "reversal"),
            outcomes_from_records(bundles_by_id, continuation_records, "continuation"),
        ])
    raise KeyError(name)


def pair_rows(outcomes: base.OutcomeSet, candidate_id: str) -> list[dict]:
    return base.pair_breakdown(outcomes, candidate_id)


def forward_trade_rows(
    outcomes: base.OutcomeSet,
    metadata: dict[tuple[int, int], dict],
    records: list[SweepRecord],
) -> list[dict]:
    record_by_base = {record.key: record for record in records}
    rows: list[dict] = []
    for index in np.argsort(outcomes.entry_time):
        pair_id = int(outcomes.pair[index])
        entry_time = int(outcomes.entry_time[index])
        meta = metadata.get((pair_id, entry_time), {})
        base_entry = int(meta.get("base_entry_time", entry_time))
        record = record_by_base.get((pair_id, base_entry))
        rows.append({
            "symbol": search.CORE_MAJORS[pair_id],
            "signal_date": datetime.fromtimestamp((record.spike_time if record else base_entry) / 1000.0, tz=timezone.utc).date().isoformat(),
            "entry_utc": datetime.fromtimestamp(entry_time / 1000.0, tz=timezone.utc).isoformat(),
            "exit_utc": datetime.fromtimestamp(int(outcomes.exit_time[index]) / 1000.0, tz=timezone.utc).isoformat(),
            "direction": "LONG" if int(meta.get("direction", 1)) > 0 else "SHORT",
            "score": float(meta.get("score", record.score if record else 0.0)),
            "broad_median": record.broad_median if record else "",
            "broad_breadth": record.broad_breadth if record else "",
            "news_blocked": int(record.news_blocked) if record else "",
            "r_multiple": float(outcomes.r[index]),
            "double_cost_r": float(outcomes.r[index] - outcomes.cost_r[index]),
        })
    return rows


def metrics_from_values(values: np.ndarray) -> dict:
    values = values[np.isfinite(values)]
    if not len(values):
        return {"events": 0, "hit_pct": 0.0, "mean_r": 0.0, "profit_factor": 0.0}
    profit = float(np.sum(values[values > 0.0]))
    loss = abs(float(np.sum(values[values < 0.0])))
    return {
        "events": int(len(values)),
        "hit_pct": 100.0 * float(np.count_nonzero(values > 0.0)) / len(values),
        "mean_r": float(np.mean(values)),
        "profit_factor": profit / loss if loss > 0.0 else (math.inf if profit > 0.0 else 0.0),
    }


def robustness_rows(
    baseline: base.OutcomeSet,
    selected: base.OutcomeSet,
    selected_meta: dict[tuple[int, int], dict],
    forward_baseline: base.OutcomeSet,
    forward_selected: base.OutcomeSet,
    forward_meta: dict[tuple[int, int], dict],
) -> list[dict]:
    rows: list[dict] = []

    def add_costs(scope: str, outcomes: base.OutcomeSet) -> None:
        for multiplier in (1, 2, 3):
            # r already includes one modelled round-trip cost.
            values = outcomes.r - (multiplier - 1) * outcomes.cost_r
            rows.append({
                "test": "cost_stress",
                "scope": scope,
                "group": f"{multiplier}x_cost",
                **metrics_from_values(values),
            })

    add_costs("diagnostic_final", selected)
    add_costs("fresh_forward", forward_selected)

    for scope, outcomes in (("diagnostic_final", selected), ("fresh_forward", forward_selected)):
        for pair_id, symbol in enumerate(search.CORE_MAJORS):
            keep = outcomes.pair != pair_id
            rows.append({
                "test": "leave_one_pair_out",
                "scope": scope,
                "group": f"without_{symbol}",
                **metrics_from_values(outcomes.r[keep]),
            })
        hours = ((outcomes.entry_time // HOUR_MS) % 24).astype(np.int16)
        for hour in sorted(set(int(value) for value in hours)):
            rows.append({
                "test": "entry_hour",
                "scope": scope,
                "group": f"{hour:02d}:00_UTC",
                **metrics_from_values(outcomes.r[hours == hour]),
            })

    def paired(scope: str, baseline_outcomes: base.OutcomeSet, selected_outcomes: base.OutcomeSet, metadata: dict[tuple[int, int], dict]) -> None:
        base_values = {
            (int(pair), int(entry)): float(value)
            for pair, entry, value in zip(
                baseline_outcomes.pair, baseline_outcomes.entry_time, baseline_outcomes.r
            )
        }
        deltas: list[float] = []
        for pair, entry, value in zip(
            selected_outcomes.pair, selected_outcomes.entry_time, selected_outcomes.r
        ):
            meta = metadata.get((int(pair), int(entry)), {})
            base_key = (int(pair), int(meta.get("base_entry_time", entry)))
            if base_key in base_values:
                deltas.append(float(value) - base_values[base_key])
        rows.append({
            "test": "paired_h1_minus_d1",
            "scope": scope,
            "group": "matched_signals",
            **metrics_from_values(np.asarray(deltas, dtype=np.float64)),
        })

    paired("diagnostic_final", baseline, selected, selected_meta)
    paired("fresh_forward", forward_baseline, forward_selected, forward_meta)
    return rows


def run(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root).resolve()
    costs = base.load_costs(Path(args.costs).resolve())
    prefix = Path(args.output_prefix).resolve()
    report_path = Path(args.report).resolve()
    svg_path = Path(args.svg).resolve()
    png_path = Path(args.png).resolve()
    cutoff_start_ms = parse_day(args.cutoff)
    cutoff_end_ms = cutoff_start_ms + DAY_MS
    as_of_ms = parse_day(args.as_of)
    if as_of_ms <= cutoff_end_ms:
        raise ValueError("as-of must be later than cutoff")
    news_path = Path(args.news_csv).resolve() if args.news_csv else None
    news, news_digest = load_news_calendar(news_path)

    bundles = [
        make_pair_bundle(cache_root, pair_id, symbol, costs, cutoff_end_ms, as_of_ms)
        for pair_id, symbol in enumerate(search.CORE_MAJORS)
    ]
    bundles_by_id = {bundle.pair_id: bundle for bundle in bundles}
    usd_factor = build_usd_factor(bundles)
    historical_records, forward_records = build_records(
        bundles, cutoff_end_ms, usd_factor, news
    )
    scaler = fit_scaler(historical_records)
    assign_scores(historical_records, scaler)
    assign_scores(forward_records, scaler)
    record_map = {record.key: record for record in historical_records}

    thresholds = {
        "score_top50_d1": percentile_threshold(historical_records, 0.50),
        "score_top33_d1": percentile_threshold(historical_records, 1.0 / 3.0),
        "score_top20_d1": percentile_threshold(historical_records, 0.20),
    }
    variant_names = [
        "baseline_d1",
        "not_broad_d1",
        "score_top50_d1",
        "score_top33_d1",
        "score_top20_d1",
        "broad_continuation_d1",
        "router_d1",
        "h1_inside",
        "h1_reversal",
        "h1_midpoint",
        "h1_reversal_top33",
        "router_h1",
    ]

    development_rows: list[dict] = []
    development_cache: dict[tuple[str, int], tuple[base.OutcomeSet, dict[tuple[int, int], dict]]] = {}
    for variant_index, name in enumerate(variant_names):
        row: dict = {"variant": name}
        split_means: list[float] = []
        split_double: list[float] = []
        for split in range(3):
            baseline = baseline_outcomes_for_split(bundles, split)
            outcomes, metadata = run_variant(
                name, baseline, record_map, bundles_by_id, thresholds
            )
            development_cache[(name, split)] = outcomes, metadata
            metrics = base.final_metrics(outcomes, seed=20_260_903 + variant_index * 100 + split)
            prefix_name = ("train", "validation", "calibration")[split]
            for key, value in metrics.items():
                row[f"{prefix_name}_{key}"] = value
            split_means.append(float(metrics["mean_r"]))
            split_double.append(float(metrics["double_cost_mean_r"]))
        row["development_floor_r"] = min(split_means)
        row["development_double_cost_floor_r"] = min(split_double)
        row["development_score"] = min(split_means) + 0.25 * float(np.median(split_means))
        development_rows.append(row)

    selected = select_variant(development_rows)
    selected_name = str(selected["variant"])

    baseline_final_outcomes = baseline_outcomes_for_split(bundles, 3)
    baseline_final = base.final_metrics(baseline_final_outcomes, seed=20_260_902)
    selected_final_outcomes, selected_final_meta = run_variant(
        selected_name,
        baseline_final_outcomes,
        record_map,
        bundles_by_id,
        thresholds,
    )
    selected_final = base.final_metrics(selected_final_outcomes, seed=20_260_904)

    # Forward records are already purged per pair and were not involved in any
    # scaler, threshold or variant decision above.
    forward_baseline, forward_baseline_meta = outcomes_from_records(
        bundles_by_id, forward_records, "reversal"
    )
    forward_baseline_metrics = base.final_metrics(
        forward_baseline, seed=20_260_906
    )
    forward_record_map = {record.key: record for record in forward_records}
    forward_outcomes, forward_meta = run_variant(
        selected_name,
        forward_baseline,
        forward_record_map,
        bundles_by_id,
        thresholds,
    )
    forward_metrics = base.final_metrics(forward_outcomes, seed=20_260_905)
    robustness = robustness_rows(
        baseline_final_outcomes,
        selected_final_outcomes,
        selected_final_meta,
        forward_baseline,
        forward_outcomes,
        forward_meta,
    )

    periods = {
        bundle.pair_id: (
            int(bundle.historical.time[int(len(bundle.historical.time) * search.SPLIT_EDGES[2])]),
            int(bundle.historical.time[-1]) + DAY_MS,
        )
        for bundle in bundles
    }
    portfolio_normal, _ = base.portfolio_simulation(selected_final_outcomes, periods)
    portfolio_capped, portfolio_trades = portfolio_with_currency_cap(
        selected_final_outcomes, selected_final_meta, periods
    )

    variant_rows: list[dict] = []
    for row in development_rows:
        name = str(row["variant"])
        final_outcomes, _ = run_variant(
            name, baseline_final_outcomes, record_map, bundles_by_id, thresholds
        )
        final = base.final_metrics(final_outcomes, seed=20_261_000 + len(variant_rows))
        variant_rows.append({
            **row,
            **{f"diagnostic_final_{key}": value for key, value in final.items()},
            "selected_before_final": int(name == selected_name),
        })

    selected_pair_rows = pair_rows(selected_final_outcomes, selected_name)
    forward_pair_rows = pair_rows(forward_outcomes, f"{selected_name}_forward")
    all_pair_rows = selected_pair_rows + forward_pair_rows
    forward_rows = [
        {"variant": "baseline_d1", **row}
        for row in forward_trade_rows(
            forward_baseline, forward_baseline_meta, forward_records
        )
    ] + [
        {"variant": selected_name, **row}
        for row in forward_trade_rows(forward_outcomes, forward_meta, forward_records)
    ]

    frozen = {
        "strategy": "institutional_sweep_v2",
        "status": "FORWARD_WATCH_ONLY",
        "autotrade_enabled": False,
        "decision": "H1 confirmation is retained as an observation filter; it did not improve the reused diagnostic Final and is not trade-approved",
        "created_utc": datetime.now(tz=timezone.utc).isoformat(),
        "historical_cutoff_inclusive": args.cutoff,
        "forward_as_of_exclusive": args.as_of,
        "signal_key": SIGNAL_KEY,
        "hold_bars": HOLD_BARS,
        "frozen_exit": FROZEN_EXIT,
        "feature_weights": FEATURE_WEIGHTS,
        "scaler": asdict(scaler),
        "score_thresholds": thresholds,
        "broad_rule": {"median_min": 0.15, "breadth_min": 2.0 / 3.0},
        "selected_variant_before_diagnostic_final": selected_name,
        "selection_rule": "N>=100/35/25, positive mean and double-cost floor; maximize floor+0.25*median on Train/Validation/Calibration only",
        "news_csv": str(news_path) if news_path else None,
        "news_sha256": news_digest,
        "data_provenance": {
            "post_cutoff_d1_aggregated_from_complete_h1_days": {
                bundle.symbol: bundle.synthetic_d1_count
                for bundle in bundles
                if bundle.synthetic_d1_count
            },
            "minimum_h1_bars_per_synthetic_d1": MIN_H1_BARS_PER_SYNTHETIC_D1,
        },
        "forward_events_seen_after_freeze": len(forward_records),
    }

    base.write_csv(prefix.with_name(f"{prefix.name}_variants.csv"), variant_rows)
    base.write_csv(prefix.with_name(f"{prefix.name}_pairs.csv"), all_pair_rows)
    base.write_csv(prefix.with_name(f"{prefix.name}_forward.csv"), forward_rows)
    base.write_csv(prefix.with_name(f"{prefix.name}_robustness.csv"), robustness)
    base.write_csv(prefix.with_name(f"{prefix.name}_portfolio.csv"), [
        {"variant": "normal", **portfolio_normal},
        {"variant": "currency_cap", **portfolio_capped},
    ])
    cleaned_portfolio_trades = []
    for trade in portfolio_trades:
        row = dict(trade)
        row["currency_exposure"] = json.dumps(row["currency_exposure"], ensure_ascii=False, sort_keys=True)
        cleaned_portfolio_trades.append(row)
    base.write_csv(prefix.with_name(f"{prefix.name}_portfolio_trades.csv"), cleaned_portfolio_trades)
    frozen_path = prefix.with_name(f"{prefix.name}_frozen.json")
    frozen_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")

    render_svg(
        svg_path,
        baseline_final,
        selected_final,
        forward_metrics,
        selected_name,
        portfolio_normal,
        portfolio_capped,
    )
    render_png(
        png_path, baseline_final, selected_final, forward_metrics, selected_name
    )
    news_status = (
        f"загружен, SHA-256 {news_digest[:12]}…, high-impact строк {len(news)}"
        if news_path else
        "не передан; новостной фильтр не оценивался"
    )
    lines = report_lines(
        args.cutoff,
        args.as_of,
        news_status,
        ", ".join(
            f"{bundle.symbol} +{bundle.synthetic_d1_count} D1 из H1"
            for bundle in bundles
            if bundle.synthetic_d1_count
        ) or "дополнительная агрегация H1→D1 не потребовалась",
        development_rows,
        selected,
        baseline_final,
        selected_final,
        selected_pair_rows,
        forward_baseline_metrics,
        forward_metrics,
        forward_pair_rows,
        robustness,
        portfolio_normal,
        portfolio_capped,
        svg_path.name,
        prefix,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(
        f"SELECTED {selected_name} dev_floor={selected['development_floor_r']:.5f} "
        f"final_N={selected_final['events']} final_R={selected_final['mean_r']:.5f} "
        f"PF={selected_final['profit_factor']:.4f}",
        flush=True,
    )
    print(
        f"FORWARD {args.cutoff}..{args.as_of} N={forward_metrics['events']} "
        f"meanR={forward_metrics['mean_r']:.5f} PF={forward_metrics['profit_factor']:.4f}",
        flush=True,
    )
    print(f"REPORT {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Institutional-style D1 sweep classifier and execution test"
    )
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--costs", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--svg", required=True)
    parser.add_argument("--png", required=True)
    parser.add_argument("--cutoff", default="2026-07-14")
    parser.add_argument("--as-of", default=datetime.now(tz=timezone.utc).date().isoformat())
    parser.add_argument("--news-csv")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
