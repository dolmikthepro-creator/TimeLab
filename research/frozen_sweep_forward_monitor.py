from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge
from research import institutional_sweep_v2_test as study
from research import search_high_accuracy_patterns as search
from research import spike_retrace_strategy_test as base


MONITOR_VERSION = 3
HORIZONS = (6, 12, 24, 48)
MFE_THRESHOLDS = (0.5, 1.0, 1.5)
CONFIRMATION_WINDOW_BARS = 48
TARGET_CONFIRMED_SIGNALS = 50

FROZEN_SIGNAL_FLOAT_FIELDS = (
    "atr", "prior_level", "midpoint", "tick_volume", "volume_median_ratio",
    "atr_ratio100", "overshoot_atr", "wick_fraction", "close_back_atr",
    "range_atr", "log_volume_ratio", "trend_extension", "broad_median",
    "broad_breadth", "frozen_score",
)
FROZEN_SIGNAL_INT_FIELDS = ("signal_time_ms", "known_time_ms")
FROZEN_SIGNAL_TEXT_FIELDS = ("signal_date", "sweep", "predicted_direction")


@dataclass(frozen=True)
class NewsEvent:
    day: str
    currency: str
    impact: str
    event: str
    source: str
    timestamp_ms: int | None = None


def utc_iso(timestamp_ms: int | None) -> str:
    if timestamp_ms is None:
        return ""
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).isoformat()


def parse_iso_utc(value: str) -> int | None:
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.astimezone(timezone.utc).timestamp() * 1000)


def read_delimited_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        return [
            {str(key or "").strip(): str(value or "").strip() for key, value in row.items()}
            for row in csv.DictReader(stream, dialect=dialect)
        ]


def load_news_events(path: Path | None) -> tuple[list[NewsEvent], str]:
    if path is None:
        return [], "not supplied"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = read_delimited_rows(path)
    events: list[NewsEvent] = []
    for row in rows:
        impact = row.get("impact", "high").lower()
        if impact not in {"high", "3", "red", "important"}:
            continue
        currency = row.get("currency", "").upper()
        if len(currency) != 3:
            continue
        timestamp_text = (
            row.get("datetime_utc")
            or row.get("timestamp_utc")
            or row.get("datetime")
            or ""
        )
        if not timestamp_text and row.get("date") and row.get("time_utc"):
            timestamp_text = f"{row['date']}T{row['time_utc']}+00:00"
        timestamp_ms = parse_iso_utc(timestamp_text) if timestamp_text else None
        day = (row.get("date") or "")[:10]
        if timestamp_ms is not None:
            day = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).date().isoformat()
        if not day:
            continue
        events.append(NewsEvent(
            day=day,
            currency=currency,
            impact=impact,
            event=row.get("event", "high-impact event") or "high-impact event",
            source=row.get("source", ""),
            timestamp_ms=timestamp_ms,
        ))
    events.sort(key=lambda item: (item.day, item.timestamp_ms or -1, item.currency, item.event))
    return events, digest


def classify_news(
    signal: dict,
    entry_time_ms: int | None,
    events: list[NewsEvent],
    calendar_supplied: bool,
) -> tuple[str, int, str]:
    if not calendar_supplied:
        return "no_calendar", 0, ""
    currencies = set(study.PAIR_CURRENCIES[signal["symbol"]])
    spike = int(signal["signal_time_ms"])
    known = int(signal["known_time_ms"])
    entry = int(entry_time_ms) if entry_time_ms is not None else known
    signal_day = datetime.fromtimestamp(spike / 1000.0, tz=timezone.utc).date().isoformat()
    known_day = datetime.fromtimestamp(known / 1000.0, tz=timezone.utc).date().isoformat()
    entry_day = datetime.fromtimestamp(entry / 1000.0, tz=timezone.utc).date().isoformat()
    tags: set[str] = set()
    matched: list[str] = []
    for event in events:
        if event.currency not in currencies:
            continue
        tag = ""
        if event.timestamp_ms is not None:
            timestamp = int(event.timestamp_ms)
            if spike - study.DAY_MS <= timestamp < spike:
                tag = "pre_signal_24h"
            elif spike <= timestamp < known:
                tag = "during_signal_bar"
            elif known <= timestamp < entry:
                tag = "between_signal_and_entry"
            elif entry <= timestamp < entry + study.DAY_MS:
                tag = "after_entry_24h"
        else:
            if event.day == signal_day:
                tag = "signal_day_date_only"
            elif event.day == known_day:
                tag = "post_signal_date_only"
            elif event.day == entry_day:
                tag = "entry_date_only"
        if not tag:
            continue
        tags.add(tag)
        when = utc_iso(event.timestamp_ms) if event.timestamp_ms is not None else event.day
        matched.append(f"{event.currency}:{event.event}@{when}")
    context = "+".join(sorted(tags)) if tags else "none"
    return context, len(matched), " | ".join(matched)


def frozen_digest(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8-sig")), hashlib.sha256(raw).hexdigest()


def score_from_frozen(features: dict[str, float], frozen: dict) -> float:
    weights = frozen["feature_weights"]
    center = frozen["scaler"]["center"]
    scale = frozen["scaler"]["scale"]
    score = 0.0
    for name, weight in weights.items():
        denominator = max(1e-12, float(scale[name]))
        standardized = (float(features[name]) - float(center[name])) / denominator
        score += float(weight) * float(np.clip(standardized, -4.0, 4.0))
    return score


def detect_sweep_signals(
    bundle: study.PairBundle,
    monitor_start_ms: int,
    as_of_ms: int,
    usd_factor: dict[int, dict[int, float]],
    frozen: dict,
) -> list[dict]:
    arrays = bundle.full_arrays
    masks = base.base_signals(arrays)
    mask, sweep_sides = masks["sweep20_r10_w25"]
    signals: list[dict] = []
    for spike in np.flatnonzero(mask):
        spike = int(spike)
        signal_time = int(arrays["time"][spike])
        known_time = signal_time + study.DAY_MS
        if signal_time < monitor_start_ms or known_time > as_of_ms:
            continue
        side = int(sweep_sides[spike])
        if side == 0:
            continue
        atr = float(arrays["atr"][spike])
        if not math.isfinite(atr) or atr <= 0.0:
            continue
        if side > 0:
            prior_level = float(arrays["prior_high20"][spike])
            overshoot = (float(arrays["high"][spike]) - prior_level) / atr
            close_back = (prior_level - float(arrays["close"][spike])) / atr
            wick = float(arrays["upper_wick_fraction"][spike])
            sweep_label = "UPPER"
        else:
            prior_level = float(arrays["prior_low20"][spike])
            overshoot = (prior_level - float(arrays["low"][spike])) / atr
            close_back = (float(arrays["close"][spike]) - prior_level) / atr
            wick = float(arrays["lower_wick_fraction"][spike])
            sweep_label = "LOWER"
        if not all(math.isfinite(value) for value in (prior_level, overshoot, close_back, wick)):
            continue
        day_key = signal_time // study.DAY_MS
        implied_usd = side * study.USD_ORIENTATION[bundle.symbol]
        signed_others = [
            implied_usd * value
            for other_pair, value in usd_factor.get(day_key, {}).items()
            if other_pair != bundle.pair_id and math.isfinite(value)
        ]
        broad_median = float(np.median(signed_others)) if signed_others else 0.0
        broad_breadth = (
            sum(value > 0.0 for value in signed_others) / len(signed_others)
            if signed_others else 0.0
        )
        volume_ratio = float(arrays["volume_median_ratio"][spike])
        atr_ratio100 = float(arrays["atr_ratio100"][spike])
        trend = float(arrays["prior_move5"][spike])
        features = {
            "overshoot_atr": max(0.0, overshoot),
            "wick_fraction": wick,
            "close_back_atr": max(0.0, close_back),
            "range_atr": float(arrays["range_atr"][spike]),
            "log_volume_ratio": math.log(max(0.05, volume_ratio)) if math.isfinite(volume_ratio) else 0.0,
            "trend_extension": side * trend if math.isfinite(trend) else 0.0,
            "broad_median": broad_median,
            "broad_breadth": broad_breadth,
        }
        signal_day = datetime.fromtimestamp(signal_time / 1000.0, tz=timezone.utc).date().isoformat()
        signals.append({
            "signal_id": f"{bundle.symbol}:{signal_day}:{sweep_label}",
            "pair_id": bundle.pair_id,
            "symbol": bundle.symbol,
            "signal_time_ms": signal_time,
            "known_time_ms": known_time,
            "signal_date": signal_day,
            "sweep": sweep_label,
            "predicted_direction": "LONG" if -side > 0 else "SHORT",
            "direction": -side,
            "atr": atr,
            "prior_level": prior_level,
            "midpoint": 0.5 * (float(arrays["high"][spike]) + float(arrays["low"][spike])),
            "tick_volume": float(arrays["volume"][spike]),
            "volume_median_ratio": volume_ratio,
            "atr_ratio100": atr_ratio100,
            **features,
            "frozen_score": score_from_frozen(features, frozen),
        })
    return signals


def first_h1_at_or_after(h1: dict[str, np.ndarray], timestamp_ms: int) -> int | None:
    index = int(np.searchsorted(h1["time"], timestamp_ms, side="left"))
    return index if index < len(h1["time"]) else None


def find_h1_reversal_confirmation(
    h1: dict[str, np.ndarray], signal: dict
) -> tuple[int | None, int | None, int]:
    start = first_h1_at_or_after(h1, int(signal["known_time_ms"]))
    if start is None:
        return None, None, 0
    observed = min(CONFIRMATION_WINDOW_BARS, len(h1["time"]) - start)
    window_end = min(len(h1["time"]), start + CONFIRMATION_WINDOW_BARS)
    for confirm in range(start, max(start, window_end - 1)):
        entry = confirm + 1
        if entry >= window_end:
            break
        timestamp = int(h1["time"][confirm])
        if int(h1["time"][entry]) - timestamp != study.HOUR_MS:
            continue
        hour = int((timestamp // study.HOUR_MS) % 24)
        entry_hour = int((int(h1["time"][entry]) // study.HOUR_MS) % 24)
        if hour < 7 or hour > 15 or entry_hour < 8 or entry_hour > 16:
            continue
        close = float(h1["close"][confirm])
        bar_direction = int(np.sign(float(h1["close"][confirm]) - float(h1["open"][confirm])))
        inside = (
            close < float(signal["prior_level"])
            if signal["sweep"] == "UPPER"
            else close > float(signal["prior_level"])
        )
        if inside and bar_direction == int(signal["direction"]):
            return confirm, entry, observed
    return None, None, observed


def confirmation_close_quality(
    h1: dict[str, np.ndarray], confirm_index: int, direction: int
) -> float | None:
    high = float(h1["high"][confirm_index])
    low = float(h1["low"][confirm_index])
    close = float(h1["close"][confirm_index])
    bar_range = high - low
    if not all(math.isfinite(value) for value in (high, low, close)) or bar_range <= 0.0:
        return None
    quality = (close - low) / bar_range if direction > 0 else (high - close) / bar_range
    return min(1.0, max(0.0, quality))


def frozen_confirmation_close_quality(
    previous: dict | None,
    h1: dict[str, np.ndarray],
    confirm_index: int | None,
    direction: int,
) -> float | str:
    if previous:
        value = previous.get("h1_close_quality", "")
        if value not in (None, ""):
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                parsed = math.nan
            if math.isfinite(parsed):
                return parsed
    if confirm_index is None:
        return ""
    computed = confirmation_close_quality(h1, confirm_index, direction)
    return "" if computed is None else computed


def excursion_row(
    signal: dict,
    h1: dict[str, np.ndarray],
    entry_index: int,
    entry_mode: str,
    horizon: int,
    cost_bps: float,
) -> dict:
    entry_time = int(h1["time"][entry_index])
    available = max(0, len(h1["time"]) - entry_index)
    row = {
        "signal_id": signal["signal_id"],
        "symbol": signal["symbol"],
        "signal_date": signal["signal_date"],
        "entry_mode": entry_mode,
        "entry_utc": utc_iso(entry_time),
        "direction": signal["predicted_direction"],
        "horizon_market_hours": horizon,
        "available_market_hours": available,
        "complete": int(available >= horizon),
        "news_context": signal.get("news_context", "no_calendar"),
    }
    if available < horizon:
        return row
    stop = entry_index + horizon
    highs = h1["high"][entry_index:stop].astype(np.float64, copy=False)
    lows = h1["low"][entry_index:stop].astype(np.float64, copy=False)
    closes = h1["close"][entry_index:stop].astype(np.float64, copy=False)
    entry_price = float(h1["open"][entry_index])
    atr = float(signal["atr"])
    direction = int(signal["direction"])
    if direction > 0:
        favorable = highs - entry_price
        adverse = entry_price - lows
    else:
        favorable = entry_price - lows
        adverse = highs - entry_price
    mfe_index = int(np.argmax(favorable))
    mae_index = int(np.argmax(adverse))
    mfe_atr = max(0.0, float(favorable[mfe_index]) / atr)
    mae_atr = max(0.0, float(adverse[mae_index]) / atr)
    close_atr = direction * (float(closes[-1]) - entry_price) / atr
    risk_return = atr / entry_price
    cost_atr = cost_bps * 0.0001 / risk_return
    exit_time = int(h1["time"][stop - 1]) + study.HOUR_MS
    row.update({
        "exit_utc": utc_iso(exit_time),
        "elapsed_clock_hours": (exit_time - entry_time) / study.HOUR_MS,
        "entry_price": entry_price,
        "atr": atr,
        "close_move_atr": close_atr,
        "close_net_atr": close_atr - cost_atr,
        "direction_hit": int(close_atr > 0.0),
        "mfe_atr": mfe_atr,
        "mae_atr": mae_atr,
        "mfe_time_market_hours": mfe_index + 1,
        "mae_time_market_hours": mae_index + 1,
        "cost_atr": cost_atr,
    })
    for threshold in MFE_THRESHOLDS:
        suffix = str(threshold).replace(".", "_")
        row[f"mfe_ge_{suffix}_atr"] = int(mfe_atr >= threshold)
        row[f"mae_ge_{suffix}_atr"] = int(mae_atr >= threshold)
    return row


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
    ) / denominator
    return 100.0 * max(0.0, center - margin), 100.0 * min(1.0, center + margin)


def summarize_excursions(rows: list[dict]) -> list[dict]:
    summaries: list[dict] = []
    for mode in ("baseline_next_h1", "h1_reversal"):
        for horizon in HORIZONS:
            selected = [
                row for row in rows
                if row["entry_mode"] == mode
                and int(row["horizon_market_hours"]) == horizon
                and int(row.get("complete", 0)) == 1
            ]
            values = np.asarray([float(row["close_move_atr"]) for row in selected], dtype=np.float64)
            net = np.asarray([float(row["close_net_atr"]) for row in selected], dtype=np.float64)
            mfe = np.asarray([float(row["mfe_atr"]) for row in selected], dtype=np.float64)
            mae = np.asarray([float(row["mae_atr"]) for row in selected], dtype=np.float64)
            hits = int(np.count_nonzero(values > 0.0))
            ci_low, ci_high = wilson_interval(hits, len(selected))
            summary = {
                "entry_mode": mode,
                "horizon_market_hours": horizon,
                "events": len(selected),
                "direction_hit_pct": 100.0 * hits / len(selected) if selected else 0.0,
                "hit_ci_low_pct": ci_low,
                "hit_ci_high_pct": ci_high,
                "mean_close_atr": float(np.mean(values)) if len(values) else 0.0,
                "median_close_atr": float(np.median(values)) if len(values) else 0.0,
                "mean_net_atr": float(np.mean(net)) if len(net) else 0.0,
                "mean_mfe_atr": float(np.mean(mfe)) if len(mfe) else 0.0,
                "mean_mae_atr": float(np.mean(mae)) if len(mae) else 0.0,
            }
            for threshold in MFE_THRESHOLDS:
                suffix = str(threshold).replace(".", "_")
                field = f"mfe_ge_{suffix}_atr"
                summary[f"mfe_ge_{suffix}_atr_pct"] = (
                    100.0 * sum(int(row[field]) for row in selected) / len(selected)
                    if selected else 0.0
                )
            summaries.append(summary)
    return summaries


def grouped_excursion_summaries(
    rows: list[dict],
    group_field: str,
    entry_mode: str = "h1_reversal",
    horizon: int = 24,
) -> list[dict]:
    eligible = [
        row for row in rows
        if row["entry_mode"] == entry_mode
        and int(row["horizon_market_hours"]) == horizon
        and int(row.get("complete", 0)) == 1
    ]
    groups = sorted({str(row.get(group_field, "unknown")) for row in eligible})
    result: list[dict] = []
    for group in groups:
        selected = [row for row in eligible if str(row.get(group_field, "unknown")) == group]
        close = np.asarray([float(row["close_move_atr"]) for row in selected], dtype=np.float64)
        net = np.asarray([float(row["close_net_atr"]) for row in selected], dtype=np.float64)
        mfe = np.asarray([float(row["mfe_atr"]) for row in selected], dtype=np.float64)
        mae = np.asarray([float(row["mae_atr"]) for row in selected], dtype=np.float64)
        hits = int(np.count_nonzero(close > 0.0))
        ci_low, ci_high = wilson_interval(hits, len(selected))
        result.append({
            "group_type": group_field,
            "group": group,
            "entry_mode": entry_mode,
            "horizon_market_hours": horizon,
            "events": len(selected),
            "direction_hit_pct": 100.0 * hits / len(selected),
            "hit_ci_low_pct": ci_low,
            "hit_ci_high_pct": ci_high,
            "mean_close_atr": float(np.mean(close)),
            "mean_net_atr": float(np.mean(net)),
            "mean_mfe_atr": float(np.mean(mfe)),
            "mean_mae_atr": float(np.mean(mae)),
        })
    return result


def write_csv_atomic(path: Path, rows: list[dict], default_fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = list(default_fields)
    for row in rows:
        for key in row:
            if key not in fields and not key.startswith("_"):
                fields.append(key)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    temporary.replace(path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def preserve_first_seen(signal_rows: list[dict], journal_path: Path, now_iso: str) -> list[dict]:
    old: dict[str, dict] = {}
    if journal_path.is_file():
        for row in read_delimited_rows(journal_path):
            if row.get("signal_id"):
                old[row["signal_id"]] = row
    for row in signal_rows:
        previous = old.get(str(row["signal_id"]), {})
        row["first_seen_utc"] = previous.get("first_seen_utc") or now_iso
        row["last_updated_utc"] = now_iso
    return signal_rows


def freeze_signal_features(signal: dict, previous: dict | None) -> dict:
    """Keep the exact D1 information that was observable when a signal first appeared."""
    if not previous:
        return signal
    for field in FROZEN_SIGNAL_FLOAT_FIELDS:
        value = previous.get(field, "")
        if value in (None, ""):
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed):
            signal[field] = parsed
    for field in FROZEN_SIGNAL_INT_FIELDS:
        value = previous.get(field, "")
        if value in (None, ""):
            continue
        try:
            signal[field] = int(float(value))
        except (TypeError, ValueError):
            continue
    for field in FROZEN_SIGNAL_TEXT_FIELDS:
        value = previous.get(field, "")
        if value not in (None, ""):
            signal[field] = str(value)
    return signal


def format_float(value: object, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def report_lines(
    state: dict,
    signals: list[dict],
    excursions: list[dict],
    summaries: list[dict],
    breakdowns: list[dict],
    news_path: Path | None,
    news_count: int,
    refresh_messages: list[str],
) -> list[str]:
    confirmed = [row for row in signals if str(row["status"]).startswith("confirmed")]
    pending = [row for row in signals if row["status"] in {"pending_h1", "awaiting_h1_data"}]
    expired = [row for row in signals if row["status"] == "expired_no_confirmation"]
    target = int(state["target_confirmed_signals"])
    lines = [
        "# Frozen Sweep Forward Monitor",
        "",
        "## Состояние",
        "",
        f"- Статус: **{state['status']}**.",
        f"- Чистый forward начинается: **{state['monitor_start']}**.",
        f"- Данные учтены строго до: **{state['as_of_exclusive']} UTC**.",
        f"- D1 sweep-сигналов: **{len(signals)}**; H1 подтверждено: **{len(confirmed)}**; без подтверждения: **{len(expired)}**; ожидают: **{len(pending)}**.",
        f"- До контрольной точки: **{max(0, target - len(confirmed))}** подтверждённых сигналов из {target}.",
        "- Параметры заблокированы; автоторговля отключена.",
        "- D1-характеристики сигнала фиксируются при первом обнаружении и не меняются при последующих ревизиях истории брокером.",
        "",
        "## MFE / MAE без SL и TP",
        "",
        "`baseline_next_h1` — вход на первом доступном H1 после закрытия D1. `h1_reversal` — вход после замороженного H1-подтверждения.",
        "",
        "| Вход | Горизонт | N | Направление | 95% CI | Среднее close, ATR | Net, ATR | MFE | MAE | MFE≥1 ATR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| `{row['entry_mode']}` | {row['horizon_market_hours']}h | {row['events']} | "
            f"{format_float(row['direction_hit_pct'], 1)}% | "
            f"{format_float(row['hit_ci_low_pct'], 1)}…{format_float(row['hit_ci_high_pct'], 1)}% | "
            f"{format_float(row['mean_close_atr'])} | {format_float(row['mean_net_atr'])} | "
            f"{format_float(row['mean_mfe_atr'])} | {format_float(row['mean_mae_atr'])} | "
            f"{format_float(row['mfe_ge_1_0_atr_pct'], 1)}% |"
        )
    lines.extend([
        "",
        "MFE/MAE используют максимум и минимум H1-бара; порядок достижения экстремумов внутри одной свечи неизвестен. Поэтому это исследование направления, а не симуляция стопов.",
        "",
        "## H1-подтверждение через 24 часа по группам",
        "",
        "| Разрез | Группа | N | Направление | 95% CI | Среднее close, ATR | MFE | MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in breakdowns:
        lines.append(
            f"| {row['group_type']} | {row['group']} | {row['events']} | "
            f"{format_float(row['direction_hit_pct'], 1)}% | "
            f"{format_float(row['hit_ci_low_pct'], 1)}…{format_float(row['hit_ci_high_pct'], 1)}% | "
            f"{format_float(row['mean_close_atr'])} | {format_float(row['mean_mfe_atr'])} | "
            f"{format_float(row['mean_mae_atr'])} |"
        )
    if not breakdowns:
        lines.append("| — | — | 0 | — | — | — | — | — |")
    lines.extend([
        "",
        "## Журнал сигналов",
        "",
        "| Сигнал | Направление | Статус | H1-вход | News |",
        "|---|---|---|---|---|",
    ])
    for row in signals[-30:]:
        lines.append(
            f"| {row['signal_id']} | {row['predicted_direction']} | {row['status']} | "
            f"{row.get('h1_entry_utc') or '—'} | {row.get('news_context', 'no_calendar')} |"
        )
    if not signals:
        lines.append("| — | — | Новых сигналов после заморозки пока нет | — | — |")
    lines.extend([
        "",
        "## Новости",
        "",
    ])
    if news_path is None:
        lines.append("Календарь не передан. Новостная классификация помечена `no_calendar` и не влияет на сигналы.")
    else:
        lines.append(
            f"Подключён `{news_path}`; high-impact событий: {news_count}; SHA-256 записан в state. События только классифицируют наблюдения и ничего не исключают."
        )
    lines.extend([
        "",
        "## Правило решения",
        "",
        "До 50 подтверждённых новых сигналов параметры не меняются. После контрольной точки оцениваются Mean/Median ATR, Wilson CI направления, устойчивость по парам и стоимость исполнения. Достижение 70% само по себе не означает торговый допуск.",
        "",
        "## Файлы",
        "",
        "- `signals.csv` — каждый D1-вынос, включая неподтверждённые.",
        "- `excursions.csv` — MFE/MAE на 6/12/24/48 рыночных часах.",
        "- `summary.csv` — агрегированная статистика.",
        "- `breakdowns.csv` — 24-часовой результат по парам и новостным классам.",
        "- `state.json` — неизменяемая граница forward и состояние накопления.",
        "- `mt5_refresh.log` — сообщения последнего обновления котировок.",
    ])
    if refresh_messages:
        lines.extend(["", "## Обновление MT5", ""])
        issues = [
            message for message in refresh_messages
            if any(marker in message.lower() for marker in ("не удалось", "нет доступной", "внимание", "ошибка"))
        ]
        if issues:
            lines.extend(f"- {message}" for message in issues)
        else:
            lines.append("D1/H1-кэш семи мажоров обновлён без зарегистрированных ошибок. Полный журнал сохранён в `mt5_refresh.log`.")
    return lines


def refresh_mt5_cache(cache_root: Path) -> list[str]:
    messages: list[str] = []
    for timeframe in ("D1", "H1"):
        _, update_messages = bridge.fetch_mt5_bars(
            list(search.CORE_MAJORS), timeframe, None, None, cache_root, 0.0, 100.0
        )
        messages.extend(update_messages)
    return messages


def build_state(
    old_state: dict | None,
    frozen_hash: str,
    monitor_start: str,
    as_of: str,
    target: int,
    signals: list[dict],
    excursions: list[dict],
    news_hash: str,
    now_iso: str,
) -> dict:
    confirmed = sum(str(row["status"]).startswith("confirmed") for row in signals)
    complete_48 = sum(
        int(row.get("complete", 0)) == 1
        and row["entry_mode"] == "h1_reversal"
        and int(row["horizon_market_hours"]) == 48
        for row in excursions
    )
    return {
        "monitor_version": MONITOR_VERSION,
        "strategy": "institutional_sweep_v2_h1_reversal",
        "status": "READY_FOR_LOCKED_REVIEW" if confirmed >= target else "COLLECTING_FORWARD",
        "autotrade_enabled": False,
        "parameters_locked": True,
        "signal_features_locked_at_first_seen": True,
        "created_utc": (old_state or {}).get("created_utc", now_iso),
        "last_run_utc": now_iso,
        "monitor_start": monitor_start,
        "as_of_exclusive": as_of,
        "frozen_spec_sha256": frozen_hash,
        "news_csv_sha256": news_hash,
        "target_confirmed_signals": target,
        "raw_sweep_signals": len(signals),
        "confirmed_signals": confirmed,
        "complete_48h_confirmed_signals": complete_48,
        "remaining_to_target": max(0, target - confirmed),
        "horizons_market_hours": list(HORIZONS),
        "confirmation_window_market_hours": CONFIRMATION_WINDOW_BARS,
        "entry_rule": "first 08:00-16:00 UTC H1 open after a 07:00-15:00 UTC opposite candle closes back inside the swept D1 level",
    }


def run(args: argparse.Namespace) -> dict:
    cache_root = Path(args.cache_root).resolve()
    frozen_path = Path(args.frozen_spec).resolve()
    costs_path = Path(args.costs).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen, frozen_hash = frozen_digest(frozen_path)
    if frozen.get("selected_variant_before_diagnostic_final") != "h1_reversal":
        raise ValueError("frozen spec is not the h1_reversal observation candidate")
    monitor_start_ms = study.parse_day(args.monitor_start)
    as_of_ms = study.parse_day(args.as_of)
    if as_of_ms < monitor_start_ms:
        raise ValueError("as-of must not be earlier than monitor-start")

    state_path = output_dir / "state.json"
    old_state = json.loads(state_path.read_text(encoding="utf-8-sig")) if state_path.is_file() else None
    if old_state:
        if old_state.get("monitor_start") != args.monitor_start:
            raise ValueError("monitor-start is frozen in existing state.json")
        if old_state.get("frozen_spec_sha256") != frozen_hash:
            raise ValueError("frozen strategy specification changed")
        if not args.allow_backfill and str(old_state.get("as_of_exclusive", "")) > args.as_of:
            raise ValueError("as-of cannot move backwards without --allow-backfill")

    refresh_messages = refresh_mt5_cache(cache_root) if args.refresh_mt5 else []
    costs = base.load_costs(costs_path)
    historical_cutoff_end = study.parse_day(str(frozen["historical_cutoff_inclusive"])) + study.DAY_MS
    bundles = [
        study.make_pair_bundle(cache_root, pair_id, symbol, costs, historical_cutoff_end, as_of_ms)
        for pair_id, symbol in enumerate(search.CORE_MAJORS)
    ]
    usd_factor = study.build_usd_factor(bundles)
    news_path = Path(args.news_csv).resolve() if args.news_csv else None
    news_events, news_hash = load_news_events(news_path)
    calendar_supplied = news_path is not None
    now_iso = datetime.now(tz=timezone.utc).isoformat()

    journal_path = output_dir / "signals.csv"
    old_signal_rows = {
        row["signal_id"]: row
        for row in (read_delimited_rows(journal_path) if journal_path.is_file() else [])
        if row.get("signal_id")
    }

    signal_rows: list[dict] = []
    excursion_rows: list[dict] = []
    for bundle in bundles:
        detected = detect_sweep_signals(
            bundle, monitor_start_ms, as_of_ms, usd_factor, frozen
        )
        for signal in detected:
            previous_signal = old_signal_rows.get(str(signal["signal_id"]))
            freeze_signal_features(signal, previous_signal)
            baseline_entry = first_h1_at_or_after(bundle.h1, int(signal["known_time_ms"]))
            confirm_index, h1_entry, observed = find_h1_reversal_confirmation(bundle.h1, signal)
            signal["h1_close_quality"] = frozen_confirmation_close_quality(
                previous_signal, bundle.h1, confirm_index, int(signal["direction"])
            )
            news_entry_time = (
                int(bundle.h1["time"][h1_entry])
                if h1_entry is not None else
                (int(bundle.h1["time"][baseline_entry]) if baseline_entry is not None else None)
            )
            news_context, news_matches, news_details = classify_news(
                signal, news_entry_time, news_events, calendar_supplied
            )
            signal["news_context"] = news_context
            signal["news_matches"] = news_matches
            signal["news_details"] = news_details
            signal["h1_window_observed_bars"] = observed
            signal["baseline_entry_utc"] = (
                utc_iso(int(bundle.h1["time"][baseline_entry]))
                if baseline_entry is not None else ""
            )
            signal["confirmation_close_utc"] = (
                utc_iso(int(bundle.h1["time"][confirm_index]) + study.HOUR_MS)
                if confirm_index is not None else ""
            )
            signal["h1_entry_utc"] = (
                utc_iso(int(bundle.h1["time"][h1_entry])) if h1_entry is not None else ""
            )
            if h1_entry is not None:
                available = len(bundle.h1["time"]) - h1_entry
                signal["status"] = "confirmed_complete_48h" if available >= 48 else "confirmed_observing"
            elif baseline_entry is None:
                signal["status"] = "awaiting_h1_data"
            elif observed >= CONFIRMATION_WINDOW_BARS:
                signal["status"] = "expired_no_confirmation"
            else:
                signal["status"] = "pending_h1"

            if baseline_entry is not None:
                for horizon in HORIZONS:
                    excursion_rows.append(excursion_row(
                        signal, bundle.h1, baseline_entry, "baseline_next_h1", horizon,
                        float(costs.get(bundle.symbol, 1.5)),
                    ))
            if h1_entry is not None:
                for horizon in HORIZONS:
                    excursion_rows.append(excursion_row(
                        signal, bundle.h1, h1_entry, "h1_reversal", horizon,
                        float(costs.get(bundle.symbol, 1.5)),
                    ))
            signal_rows.append({
                key: value for key, value in signal.items()
                if key not in {"pair_id", "direction"}
            })

    signal_rows.sort(key=lambda row: (row["signal_time_ms"], row["symbol"], row["signal_id"]))
    excursion_rows.sort(key=lambda row: (
        row["signal_date"], row["symbol"], row["entry_mode"], int(row["horizon_market_hours"])
    ))
    preserve_first_seen(signal_rows, journal_path, now_iso)
    summaries = summarize_excursions(excursion_rows)
    breakdowns = (
        grouped_excursion_summaries(excursion_rows, "symbol")
        + grouped_excursion_summaries(excursion_rows, "news_context")
    )
    state = build_state(
        old_state, frozen_hash, args.monitor_start, args.as_of,
        int(args.target_confirmed), signal_rows, excursion_rows, news_hash, now_iso,
    )

    write_csv_atomic(journal_path, signal_rows, [
        "signal_id", "symbol", "signal_date", "predicted_direction", "status",
        "known_time_ms", "baseline_entry_utc", "confirmation_close_utc", "h1_entry_utc",
        "h1_close_quality",
        "news_context", "news_matches", "news_details", "first_seen_utc", "last_updated_utc",
    ])
    write_csv_atomic(output_dir / "excursions.csv", excursion_rows, [
        "signal_id", "symbol", "signal_date", "entry_mode", "entry_utc", "direction",
        "horizon_market_hours", "complete", "close_move_atr", "close_net_atr", "mfe_atr", "mae_atr",
    ])
    write_csv_atomic(output_dir / "summary.csv", summaries, [
        "entry_mode", "horizon_market_hours", "events", "direction_hit_pct",
        "hit_ci_low_pct", "hit_ci_high_pct", "mean_close_atr", "mean_net_atr", "mean_mfe_atr", "mean_mae_atr",
    ])
    write_csv_atomic(output_dir / "breakdowns.csv", breakdowns, [
        "group_type", "group", "entry_mode", "horizon_market_hours", "events",
        "direction_hit_pct", "hit_ci_low_pct", "hit_ci_high_pct", "mean_close_atr",
        "mean_net_atr", "mean_mfe_atr", "mean_mae_atr",
    ])
    write_text_atomic(state_path, json.dumps(state, ensure_ascii=False, indent=2))
    write_text_atomic(
        output_dir / "mt5_refresh.log",
        "\n".join(refresh_messages) if refresh_messages else "MT5 refresh was not requested for this run.",
    )
    write_text_atomic(
        output_dir / "report.md",
        "\n".join(report_lines(
            state, signal_rows, excursion_rows, summaries, breakdowns, news_path,
            len(news_events), refresh_messages,
        )),
    )
    print(
        f"FORWARD_MONITOR raw={state['raw_sweep_signals']} confirmed={state['confirmed_signals']} "
        f"complete48={state['complete_48h_confirmed_signals']} remaining={state['remaining_to_target']}",
        flush=True,
    )
    print(f"REPORT {output_dir / 'report.md'}", flush=True)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Frozen D1 sweep forward watcher with H1 confirmation and no-SL/TP excursion study"
    )
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--costs", required=True)
    parser.add_argument("--frozen-spec", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--monitor-start", required=True)
    parser.add_argument("--as-of", default=datetime.now(tz=timezone.utc).date().isoformat())
    parser.add_argument("--news-csv")
    parser.add_argument("--target-confirmed", type=int, default=TARGET_CONFIRMED_SIGNALS)
    parser.add_argument("--refresh-mt5", action="store_true")
    parser.add_argument("--allow-backfill", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
