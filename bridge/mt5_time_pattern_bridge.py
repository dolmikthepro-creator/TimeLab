from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import math
import os
import sqlite3
import sys
import traceback
from array import array
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

if __package__:
    from . import flag_patterns as flags
    from . import sharp_sweep_patterns as sweeps
    from . import level_acceptance_v2 as level_acceptance
    from . import context_patterns, ev_patterns, trend_reversal_patterns, mtf_reversal_patterns, trend_following_patterns, research_score
else:
    import flag_patterns as flags
    import sharp_sweep_patterns as sweeps
    import level_acceptance_v2 as level_acceptance
    import context_patterns, ev_patterns, trend_reversal_patterns, mtf_reversal_patterns, trend_following_patterns, research_score

try:
    import MetaTrader5 as mt5
except Exception:  # pragma: no cover - reported at runtime.
    mt5 = None

try:
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover - reported at runtime.
    pq = None


TF_MINUTES = {
    "TICK": 1,
    "M1": 1,
    "M2": 2,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}

GLOBAL_TIMEFRAMES = ["TICK", "M1", "M2", "M5", "M15", "M30", "H1", "H4", "D1"]
SUPPRESS_PROGRESS = False
STRATEGY_SCHEMA_VERSION = 9

LIQUID_START_MINUTE = 2 * 60
LIQUID_END_MINUTE = 23 * 60
EXCLUDED_LIQUIDITY_TEXT = "23:00-02:00"
IC_MARKETS_TERMINAL_DIR = Path(r"C:\Program Files\MetaTrader 5 IC Markets Global")
IC_MARKETS_TERMINAL_EXE = IC_MARKETS_TERMINAL_DIR / "terminal64.exe"


RESULT_COLUMNS = [
    "symbol",
    "source",
    "timeframe",
    "window",
    "direction",
    "atr24_regime",
    "adx_regime",
    "di_bias",
    "candle_shape",
    "wick_profile",
    "leader_symbol",
    "leader_lookback_bars",
    "leader_threshold_atr",
    "lead_lag_delay_bars",
    "in_rate",
    "out_rate",
    "ev_in_usd",
    "ev_oos_usd",
    "validation_rate",
    "ev_validation_usd",
    "all_rate",
    "in_obs",
    "out_obs",
    "validation_obs",
    "avg_move_in_pct",
    "avg_move_out_pct",
    "avg_pnl_in_usd",
    "avg_pnl_out_usd",
    "total_pnl_out_usd",
    "score",
    "profit_factor_oos",
    "max_drawdown_oos_usd",
    "oos_win_rate_ci_low",
    "oos_win_rate_ci_high",
    "stability_score",
    "walk_forward_positive_pct",
    "curve_file",
    "analysis_mode",
    "pattern_key",
    "feature_suffix",
    "horizon_bars",
    "start_minute",
    "duration_minutes",
    "weekday",
    "backtest_sl_atr",
    "backtest_tp_atr",
    "backtest_ev_usd",
    "backtest_win_rate",
    "backtest_trades",
    "backtest_total_pnl_usd",
    "backtest_test_ev_usd",
    "backtest_test_win_rate",
    "backtest_test_trades",
    "backtest_ambiguous_trades",
    "backtest_status",
    "backtest_signature",
    "backtest_validation_ev_usd",
    "backtest_validation_win_rate",
    "backtest_validation_trades",
    "split_train_last_day",
    "split_validation_last_day",
    "data_first_time_ms",
    "data_last_time_ms",
    "strategy_schema_version",
    "pattern_impulse_threshold",
    "pattern_squeeze_threshold",
    "pattern_wide_threshold",
    "feature_atr_low_bound",
    "feature_atr_high_bound",
    "backtest_validation_avg_r",
    "backtest_validation_positive_folds_pct",
    "backtest_validation_worst_fold_r",
    "backtest_walk_forward_positive_pct",
    "backtest_walk_forward_worst_r",
    "backtest_walk_forward_parameter_stability_pct",
    "backtest_parameter_plateau_avg_r",
    "backtest_parameter_plateau_positive_pct",
    "backtest_test_avg_r",
    "backtest_test_profit_factor",
    "backtest_test_max_drawdown_r",
    "backtest_test_effective_trades",
    "backtest_test_block_ci_low",
    "backtest_test_block_ci_high",
    "backtest_test_positive_folds_pct",
    "backtest_test_worst_fold_r",
    "backtest_test_stress_avg_r",
    "backtest_strength",
]


def log(message: str) -> None:
    print(message, flush=True)


def progress(percent: float, message: str) -> None:
    if SUPPRESS_PROGRESS:
        return
    safe_percent = max(0, min(100, int(round(percent))))
    safe_message = str(message).replace("\r", " ").replace("\n", " ").replace("|", "/")
    print(f"PROGRESS|{safe_percent}|{safe_message}", flush=True)


def normalize_base(symbol: str) -> str:
    return "".join(ch for ch in symbol.upper().strip() if ch.isalnum())


def timeframe_to_mt5(timeframe: str):
    if mt5 is None:
        return None

    mapping = {
        "TICK": mt5.TIMEFRAME_M1,
        "M1": mt5.TIMEFRAME_M1,
        "M2": mt5.TIMEFRAME_M2,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    return mapping.get(timeframe)


def normalized_path(path: Path | str) -> str:
    return str(Path(path).resolve()).casefold()


def initialize_ic_markets_mt5() -> tuple[bool, list[str]]:
    messages: list[str] = []
    if mt5 is None:
        messages.append("MT5: пакет MetaTrader5 не найден в Python.")
        return False, messages

    if not IC_MARKETS_TERMINAL_EXE.is_file():
        messages.append(f"MT5: терминал IC Markets не найден: {IC_MARKETS_TERMINAL_EXE}")
        return False, messages

    messages.append(f"MT5: принудительный терминал IC Markets: {IC_MARKETS_TERMINAL_EXE}")
    if not mt5.initialize(path=str(IC_MARKETS_TERMINAL_EXE)):
        messages.append(f"MT5: терминал IC Markets не подключился: {mt5.last_error()}")
        return False, messages

    terminal = mt5.terminal_info()
    if terminal is None:
        messages.append(f"MT5: терминал подключился, но terminal_info() пустой: {mt5.last_error()}")
        mt5.shutdown()
        return False, messages

    actual_dir = normalized_path(getattr(terminal, "path", ""))
    expected_dir = normalized_path(IC_MARKETS_TERMINAL_DIR)
    if actual_dir != expected_dir:
        messages.append(
            f"MT5: запрещен другой терминал. Ожидался {IC_MARKETS_TERMINAL_DIR}, "
            f"фактически подключен {getattr(terminal, 'path', '')}."
        )
        mt5.shutdown()
        return False, messages

    return True, messages


def rates_to_bars(rates) -> list[dict]:
    out = []
    if rates is None:
        return out
    for r in rates:
        out.append(
            {
                "time": int(r["time"]) * 1000,
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["tick_volume"]),
            }
        )
    out.sort(key=lambda item: item["time"])
    dedup = {}
    for bar in out:
        dedup[bar["time"]] = bar
    return [dedup[key] for key in sorted(dedup)]


ANALYSIS_MODES = ("time_windows", "weekday_time_windows", "local_nbar", "streak_reversal",
                  "level_structure", "cross_asset_lead_lag", "pattern_search", "flag_patterns",
                  "sharp_sweeps", "level_acceptance", "context_patterns", "ev_patterns",
                  "trend_reversal", "mtf_reversal", "trend_following")


def selected_analysis_modes(settings: dict) -> list[str]:
    values = settings.get("analysis_modes", [settings.get("analysis_mode", "time_windows")])
    if not isinstance(values, list) or not values:
        raise ValueError("Выберите хотя бы один режим исследования (analysis_modes — список).")
    modes = list(dict.fromkeys(str(value).strip().lower() for value in values))
    unknown = [mode for mode in modes if mode not in ANALYSIS_MODES]
    if unknown:
        raise ValueError(f"Неизвестные режимы исследования: {', '.join(unknown)}")
    return modes


def modes_for_timeframe(modes: list[str], timeframe: str, selected_timeframes: list[str]) -> list[str]:
    required = {"mtf_reversal": "M15", "trend_reversal": "H1"}
    return [mode for mode in modes if (timeframe == required[mode] if mode in required
                                      else timeframe in selected_timeframes)]


def read_settings(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        settings = json.load(f)

    settings.setdefault("symbols", ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD", "XAUUSD", "BTCUSD"])
    settings.setdefault("analysis_mode", "time_windows")
    settings["analysis_modes"] = selected_analysis_modes(settings)
    settings["analysis_mode"] = settings["analysis_modes"][0]
    settings.setdefault("timeframe", "H1")
    settings.setdefault("global_timeframes", False)
    settings.setdefault("source", "mt5_ticks")
    settings.setdefault("tick_store_path", r"C:\Users\User\source\repos\PairsAnalysisApplication\MainApplication\bin\Release\net8.0-windows\tick_store_v2")
    settings.setdefault("margin_usd", 50.0)
    settings.setdefault("leverage", 100.0)
    settings.setdefault("commission_per_lot_usd", 7.0)
    settings.setdefault("lot_notional_usd", 100000.0)
    settings.setdefault("backtest_spread_bps", 0.8)
    settings.setdefault("backtest_slippage_bps", 0.2)
    settings.setdefault("risk_per_trade_pct", 0.5)
    settings.setdefault("max_daily_loss_pct", 2.0)
    settings.setdefault("max_total_risk_pct", 2.0)
    settings.setdefault("max_open_positions", 5)
    settings.setdefault("max_positions_per_symbol", 1)
    settings.setdefault("max_entry_spread_bps", 10.0)
    settings.setdefault("backtest_starting_equity_usd", 10000.0)
    settings.setdefault("backtest_bootstrap_samples", 2000)
    settings.setdefault("backtest_min_effective_trades", 100)
    settings.setdefault("backtest_min_plateau_positive_pct", 60.0)
    settings.setdefault("backtest_min_validation_positive_folds_pct", 60.0)
    settings.setdefault("backtest_min_test_positive_folds_pct", 60.0)
    settings.setdefault("backtest_min_test_profit_factor", 1.10)
    settings.setdefault("backtest_max_pretest_jaccard", 0.80)
    settings.setdefault("backtest_max_pretest_containment", 0.95)
    settings.setdefault("analysis_lookback_days", 0)
    settings.setdefault("backtest_exit_mode", "fixed_tp")
    settings.setdefault("cross_leader_lookback_min_bars", 1)
    settings.setdefault("cross_leader_lookback_max_bars", 3)
    settings.setdefault("cross_delay_min_bars", 0)
    settings.setdefault("cross_delay_max_bars", 2)
    settings.setdefault("cross_thresholds_atr", [0.5, 1.0, 1.5])
    if "split_in_sample_pct" in settings or "split_out_sample_pct" in settings:
        in_pct = max(0.0, float(settings.get("split_in_sample_pct", 60.0)))
        out_pct = max(0.0, float(settings.get("split_out_sample_pct", 40.0)))
        total_pct = in_pct + out_pct
        settings["split_in_sample"] = in_pct / total_pct if total_pct > 0.0 else 0.60
    else:
        settings.setdefault("split_in_sample", 0.60)
    settings["split_in_sample"] = min(0.95, max(0.05, float(settings["split_in_sample"])))
    settings["split_out_sample"] = 1.0 - settings["split_in_sample"]
    remaining = settings["split_out_sample"]
    settings["split_validation"] = remaining * 0.5
    settings["split_test"] = remaining - settings["split_validation"]
    settings["max_window_hours"] = 24.0
    settings["local_min_bars"] = max(1, min(20, int(float(settings.get("local_min_bars", 2)))))
    settings["local_max_bars"] = max(settings["local_min_bars"], min(30, int(float(settings.get("local_max_bars", 5)))))
    legacy_horizon = max(1, min(100, int(float(settings.get("local_horizon_bars", 3)))))
    if "local_horizon_min_bars" in settings or "local_horizon_max_bars" in settings:
        horizon_min = max(1, min(100, int(float(settings.get("local_horizon_min_bars", legacy_horizon)))))
        horizon_max = max(1, min(100, int(float(settings.get("local_horizon_max_bars", legacy_horizon)))))
    else:
        horizon_min = legacy_horizon
        horizon_max = legacy_horizon
    if horizon_max < horizon_min:
        horizon_min, horizon_max = horizon_max, horizon_min
    settings["local_horizon_min_bars"] = horizon_min
    settings["local_horizon_max_bars"] = horizon_max
    settings["local_horizon_bars"] = horizon_max
    settings["min_observations"] = 20
    settings["min_in_sample_trades"] = max(1, int(float(settings.get("min_in_sample_trades", 30))))
    settings["min_oos_trades"] = max(0, int(float(settings.get("min_oos_trades", 0))))
    settings["min_oos_win_rate_pct"] = max(0.0, min(100.0, float(settings.get("min_oos_win_rate_pct", 0.0))))
    settings["min_display_trades_each_sample"] = max(0, int(float(settings.get("min_display_trades_each_sample", 150))))
    settings["require_nonnegative_ev"] = bool(settings.get("require_nonnegative_ev", True))
    settings["level_zone_atr_mult"] = max(0.05, min(2.0, float(settings.get("level_zone_atr_mult", 0.25))))
    settings["level_swing_bars"] = max(2, min(12, int(float(settings.get("level_swing_bars", 3)))))
    settings["level_max_age_bars"] = max(100, min(10000, int(float(settings.get("level_max_age_bars", 2000)))))
    settings["level_cluster_atr_mult"] = max(0.05, min(2.0, float(settings.get("level_cluster_atr_mult", 0.35))))
    settings["level_max_role_flips"] = max(0, min(4, int(float(settings.get("level_max_role_flips", 1)))))
    settings.setdefault("row_limit", 600)
    # Old saved settings/research scripts retain their original selection policy.
    settings.setdefault("result_selection", "legacy_ranked")
    if settings["result_selection"] not in ("legacy_ranked", "profitable_all_samples"):
        raise ValueError("Unknown result_selection policy")
    requested_timeframes = settings.get("timeframes")
    if settings.get("global_timeframes"):
        requested_timeframes = requested_timeframes or GLOBAL_TIMEFRAMES
    if not isinstance(requested_timeframes, list):
        requested_timeframes = [settings.get("timeframe", "H1")]
    clean_timeframes: list[str] = []
    for value in requested_timeframes:
        tf = str(value or "").strip().upper()
        if tf and tf not in clean_timeframes:
            clean_timeframes.append(tf)
    if not clean_timeframes:
        clean_timeframes = ["H1"]
    settings["timeframes"] = clean_timeframes
    settings["timeframe"] = clean_timeframes[0]
    settings["max_workers"] = int(float(settings.get("max_workers", 0) or 0))
    settings["risk_per_trade_pct"] = min(5.0, max(0.01, float(settings.get("risk_per_trade_pct", 0.5))))
    settings["max_daily_loss_pct"] = min(20.0, max(0.1, float(settings.get("max_daily_loss_pct", 2.0))))
    settings["max_total_risk_pct"] = min(20.0, max(settings["risk_per_trade_pct"], float(settings.get("max_total_risk_pct", 2.0))))
    settings["max_open_positions"] = max(1, min(100, int(float(settings.get("max_open_positions", 5)))))
    settings["max_positions_per_symbol"] = max(1, min(20, int(float(settings.get("max_positions_per_symbol", 1)))))
    settings["max_entry_spread_bps"] = min(1000.0, max(0.0, float(settings.get("max_entry_spread_bps", 10.0))))
    settings["backtest_starting_equity_usd"] = max(100.0, float(settings.get("backtest_starting_equity_usd", 10000.0)))
    settings["backtest_bootstrap_samples"] = max(200, min(10000, int(float(settings.get("backtest_bootstrap_samples", 2000)))))
    settings["backtest_min_effective_trades"] = max(1, int(float(settings.get("backtest_min_effective_trades", 100))))
    settings["backtest_min_plateau_positive_pct"] = min(100.0, max(0.0, float(settings.get("backtest_min_plateau_positive_pct", 60.0))))
    settings["backtest_min_validation_positive_folds_pct"] = min(100.0, max(0.0, float(settings.get("backtest_min_validation_positive_folds_pct", 60.0))))
    settings["backtest_min_test_positive_folds_pct"] = min(100.0, max(0.0, float(settings.get("backtest_min_test_positive_folds_pct", 60.0))))
    settings["backtest_min_test_profit_factor"] = max(1.0, float(settings.get("backtest_min_test_profit_factor", 1.10)))
    settings["backtest_max_pretest_jaccard"] = min(1.0, max(0.0, float(settings.get("backtest_max_pretest_jaccard", 0.80))))
    settings["backtest_max_pretest_containment"] = min(1.0, max(0.0, float(settings.get("backtest_max_pretest_containment", 0.95))))
    settings["analysis_lookback_days"] = max(0, int(float(settings.get("analysis_lookback_days", 0) or 0)))
    settings["backtest_exit_mode"] = str(settings.get("backtest_exit_mode", "fixed_tp")).strip().lower()
    if settings["backtest_exit_mode"] not in ("fixed_tp", "atr_trailing"):
        settings["backtest_exit_mode"] = "fixed_tp"
    settings["cross_leader_lookback_min_bars"] = max(1, min(10, int(float(settings.get("cross_leader_lookback_min_bars", 1)))))
    settings["cross_leader_lookback_max_bars"] = max(
        settings["cross_leader_lookback_min_bars"],
        min(10, int(float(settings.get("cross_leader_lookback_max_bars", 3)))),
    )
    settings["cross_delay_min_bars"] = max(0, min(20, int(float(settings.get("cross_delay_min_bars", 0)))))
    settings["cross_delay_max_bars"] = max(
        settings["cross_delay_min_bars"],
        min(20, int(float(settings.get("cross_delay_max_bars", 2)))),
    )
    thresholds = settings.get("cross_thresholds_atr", [0.5, 1.0, 1.5])
    if not isinstance(thresholds, list):
        thresholds = [thresholds]
    settings["cross_thresholds_atr"] = sorted({
        round(max(0.05, min(10.0, float(value))), 4)
        for value in thresholds
    }) or [0.5, 1.0, 1.5]
    settings["time_shift_hours"] = 0.0
    settings["history_from"] = ""
    settings["history_to"] = ""
    return settings


def parse_date_bound(value: str | None, is_end: bool) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        dt = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ValueError(f"Неверная дата '{text}'. Используй формат YYYY-MM-DD.") from exc
    if is_end:
        dt += timedelta(days=1)
    return dt


def filter_bars_by_period(bars: list[dict], start_dt: datetime | None, end_dt: datetime | None) -> list[dict]:
    if start_dt is None and end_dt is None:
        return bars
    start_ms = int(start_dt.timestamp() * 1000) if start_dt is not None else None
    end_ms = int(end_dt.timestamp() * 1000) if end_dt is not None else None
    filtered = []
    for bar in bars:
        time_ms = int(bar["time"])
        if start_ms is not None and time_ms < start_ms:
            continue
        if end_ms is not None and time_ms >= end_ms:
            continue
        filtered.append(bar)
    return filtered


def normalize_bars(bars: list[dict]) -> list[dict]:
    merged: dict[int, dict] = {}
    for bar in bars:
        try:
            time_ms = int(bar["time"])
            open_price = float(bar["open"])
            high_price = float(bar["high"])
            low_price = float(bar["low"])
            close_price = float(bar["close"])
            volume = float(bar.get("volume", 0.0))
        except (TypeError, ValueError, KeyError):
            continue

        if time_ms <= 0 or open_price <= 0.0 or close_price <= 0.0:
            continue

        merged[time_ms] = {
            "time": time_ms,
            "open": open_price,
            "high": high_price,
            "low": low_price,
            "close": close_price,
            "volume": volume,
        }

    return [merged[key] for key in sorted(merged)]


def sufficiently_complete_intraday_days(day_bars: dict[str, dict[int, object]], tf_minutes: int) -> list[str]:
    """Exclude sparse MT5 history that is labelled intraday but contains daily-like bars."""
    if tf_minutes >= 1440:
        return sorted(day_bars)
    expected_liquid_bars = max(1, (LIQUID_END_MINUTE - LIQUID_START_MINUTE) // max(1, tf_minutes))
    minimum_bars = max(2, int(math.ceil(expected_liquid_bars * 0.60)))
    return sorted(
        day
        for day, minute_bars in day_bars.items()
        if sum(LIQUID_START_MINUTE <= minute < LIQUID_END_MINUTE for minute in minute_bars) >= minimum_bars
    )


def mt5_cache_file(cache_root: Path, symbol: str, timeframe: str) -> Path:
    return cache_root / normalize_base(symbol) / f"{timeframe.upper()}.csv"


def read_mt5_cache(cache_root: Path | None, symbol: str, timeframe: str) -> list[dict]:
    if cache_root is None:
        return []

    path = mt5_cache_file(cache_root, symbol, timeframe)
    if not path.is_file():
        return []

    bars: list[dict] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                bars.append(
                    {
                        "time": int(row["time"]),
                        "open": float(row["open"]),
                        "high": float(row["high"]),
                        "low": float(row["low"]),
                        "close": float(row["close"]),
                        "volume": float(row.get("volume") or 0.0),
                    }
                )
    except Exception:
        return []

    return normalize_bars(bars)


def write_mt5_cache(cache_root: Path | None, symbol: str, timeframe: str, bars: list[dict]) -> Path | None:
    if cache_root is None:
        return None

    path = mt5_cache_file(cache_root, symbol, timeframe)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    clean = normalize_bars(bars)
    with temporary.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["time", "open", "high", "low", "close", "volume"], delimiter=";")
        writer.writeheader()
        for bar in clean:
            writer.writerow(bar)
    temporary.replace(path)
    return path


def fetch_mt5_bars_chunked(resolved_symbol: str, tf_const, chunk_size: int = 10_000, max_chunks: int = 1_000) -> tuple[list[dict], str | None, bool]:
    bars: list[dict] = []
    start_pos = 0
    last_oldest_time: int | None = None

    for _ in range(max_chunks):
        rates = mt5.copy_rates_from_pos(resolved_symbol, tf_const, start_pos, chunk_size)
        if rates is None:
            if start_pos == 0:
                return [], str(mt5.last_error()), False
            break
        if len(rates) == 0:
            return normalize_bars(bars), None, True

        chunk = rates_to_bars(rates)
        if not chunk:
            break

        oldest_time = int(chunk[0]["time"])
        if last_oldest_time is not None and oldest_time >= last_oldest_time:
            break

        bars.extend(chunk)
        last_oldest_time = oldest_time

        if len(rates) < chunk_size:
            return normalize_bars(bars), None, True
        start_pos += len(rates)

    return normalize_bars(bars), None, False


def mt5_cache_manifest_file(cache_root: Path, symbol: str, timeframe: str) -> Path:
    return mt5_cache_file(cache_root, symbol, timeframe).with_suffix(".meta.json")


def mt5_cache_is_complete(cache_root: Path | None, symbol: str, timeframe: str) -> bool:
    if cache_root is None:
        return False
    path = mt5_cache_manifest_file(cache_root, symbol, timeframe)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return bool(data.get("complete"))
    except Exception:
        return False


def write_mt5_cache_manifest(cache_root: Path | None, symbol: str, timeframe: str, bars: list[dict], complete: bool) -> None:
    if cache_root is None:
        return
    path = mt5_cache_manifest_file(cache_root, symbol, timeframe)
    payload = {
        "complete": bool(complete),
        "count": len(bars),
        "first_time_ms": int(bars[0]["time"]) if bars else 0,
        "last_time_ms": int(bars[-1]["time"]) if bars else 0,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(path, payload)


def parquet_file_date(path: Path):
    try:
        return datetime.strptime(path.stem, "%Y-%m-%d").date()
    except ValueError:
        return None


def read_tick_index_files(tick_root: Path, symbol: str) -> list[Path]:
    db_path = tick_root.parent / "range_revert_ticks.db"
    if not db_path.is_file():
        return []

    files: list[Path] = []
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        cur = con.cursor()
        for (file_path,) in cur.execute(
            "select FilePath from TickFiles where upper(Symbol)=upper(?) and Status='OK' order by TradeDate",
            (symbol,),
        ):
            candidate = Path(file_path)
            if not candidate.is_absolute():
                candidate = tick_root / candidate
            if candidate.is_file():
                files.append(candidate)
        con.close()
    except Exception:
        return []
    return files


def find_mt5_symbol(base_symbol: str, all_symbols) -> str | None:
    base = normalize_base(base_symbol)
    by_upper = {s.name.upper(): s.name for s in all_symbols}
    if base_symbol.upper() in by_upper:
        return by_upper[base_symbol.upper()]

    candidates = []
    for s in all_symbols:
        name_upper = s.name.upper()
        if name_upper == base or name_upper.startswith(base):
            visible_bonus = 0 if getattr(s, "visible", False) else 1
            exact_bonus = 0 if name_upper == base else 1
            candidates.append((visible_bonus, exact_bonus, len(s.name), s.name))

    if not candidates:
        for s in all_symbols:
            compact = normalize_base(s.name)
            if compact.startswith(base):
                visible_bonus = 0 if getattr(s, "visible", False) else 1
                candidates.append((visible_bonus, 2, len(s.name), s.name))

    if not candidates:
        return None

    candidates.sort()
    return candidates[0][3]


def fetch_mt5_bars(
    symbols: list[str],
    timeframe: str,
    start_dt: datetime | None,
    end_dt: datetime | None,
    cache_root: Path | None,
    progress_start: float = 5.0,
    progress_end: float = 35.0,
) -> tuple[dict[str, list[dict]], list[str]]:
    messages: list[str] = []
    bars_by_symbol: dict[str, list[dict]] = {}

    initialized, init_messages = initialize_ic_markets_mt5()
    messages.extend(init_messages)
    if not initialized:
        return bars_by_symbol, messages

    try:
        account = mt5.account_info()
        terminal = mt5.terminal_info()
        if account is not None:
            messages.append(f"MT5: аккаунт {account.login}, сервер {account.server}.")
            broker_text = normalize_base(f"{getattr(account, 'server', '')} {getattr(account, 'company', '')}")
            if "ICMARKET" not in broker_text:
                messages.append("MT5: внимание, текущий аккаунт не похож на IC Markets. Проверь терминал, если нужен именно этот брокер.")
        if terminal is not None:
            messages.append(f"MT5: терминал {terminal.name}, путь {terminal.path}.")

        all_symbols = mt5.symbols_get() or []
        tf_const = timeframe_to_mt5(timeframe)

        total_symbols = max(1, len(symbols))
        for symbol_index, base in enumerate(symbols, start=1):
            progress(progress_start + (progress_end - progress_start) * (symbol_index - 1) / total_symbols, f"Загрузка MT5 {symbol_index}/{total_symbols}: {base}")
            cached_bars = read_mt5_cache(cache_root, base, timeframe)
            resolved = find_mt5_symbol(base, all_symbols)
            if not resolved:
                messages.append(f"MT5: символ {base} не найден в обзоре рынка/списке терминала.")
                if cached_bars:
                    bars_by_symbol[base] = filter_bars_by_period(cached_bars, start_dt, end_dt)
                    messages.append(f"MT5 cache: {base} {timeframe}, используется ранее сохраненный кэш: {len(cached_bars)} свечей.")
                continue

            if not mt5.symbol_select(resolved, True):
                messages.append(f"MT5: не удалось выбрать символ {resolved}: {mt5.last_error()}")
                if cached_bars:
                    bars_by_symbol[base] = filter_bars_by_period(cached_bars, start_dt, end_dt)
                    messages.append(f"MT5 cache: {base} {timeframe}, используется ранее сохраненный кэш: {len(cached_bars)} свечей.")
                continue

            cache_complete = bool(cached_bars) and mt5_cache_is_complete(cache_root, base, timeframe)
            refresh_chunks = 1 if cache_complete else 1_000
            terminal_bars, fetch_error, terminal_complete = fetch_mt5_bars_chunked(resolved, tf_const, max_chunks=refresh_chunks)
            merged_bars = normalize_bars(cached_bars + terminal_bars)

            if terminal_bars:
                if merged_bars != cached_bars:
                    cache_path = write_mt5_cache(cache_root, base, timeframe, merged_bars)
                    if cache_path is not None:
                        messages.append(f"MT5 cache: {base} {timeframe}, обновлен {cache_path}, в кэше {len(merged_bars)} свечей.")
                else:
                    messages.append(f"MT5 cache: {base} {timeframe}, кэш актуален: {len(merged_bars)} свечей.")
            elif fetch_error:
                messages.append(f"MT5: не удалось загрузить {resolved} {timeframe}: {fetch_error}")

            if merged_bars:
                write_mt5_cache_manifest(cache_root, base, timeframe, merged_bars, cache_complete or terminal_complete)

            if not merged_bars:
                messages.append(f"MT5: нет доступной истории для {resolved} {timeframe}; проверь Max bars in chart в терминале.")
                continue

            out = filter_bars_by_period(merged_bars, start_dt, end_dt)
            bars_by_symbol[base] = out
            if not out:
                messages.append(f"MT5: {base} -> {resolved}, после фильтра периода свечей не осталось.")
                continue
            first = datetime.fromtimestamp(out[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
            last = datetime.fromtimestamp(out[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
            messages.append(f"MT5: {base} -> {resolved}, из MT5 загружено {len(terminal_bars)}, для анализа {len(out)} свечей, период {first}..{last}.")
            progress(progress_start + (progress_end - progress_start) * symbol_index / total_symbols, f"MT5 готово {symbol_index}/{total_symbols}: {base}")
    finally:
        mt5.shutdown()

    return bars_by_symbol, messages


def resolve_tick_symbol_dir(tick_root: Path, base_symbol: str) -> Path | None:
    direct = tick_root / base_symbol
    if direct.is_dir():
        return direct

    base = normalize_base(base_symbol)
    if not tick_root.is_dir():
        return None

    candidates = []
    for child in tick_root.iterdir():
        if child.is_dir() and normalize_base(child.name).startswith(base):
            candidates.append((len(child.name), child))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def parquet_file_to_bars(path: Path, timeframe_minutes: int) -> list[dict]:
    if pq is None:
        raise RuntimeError("pyarrow не установлен, parquet-тики читать нельзя.")

    table = pq.read_table(path, columns=["time_msc", "bid", "ask"], memory_map=True)
    if table.num_rows == 0:
        return []

    time_msc = np.asarray(table["time_msc"].to_numpy(zero_copy_only=False), dtype=np.int64)
    bid = np.asarray(table["bid"].to_numpy(zero_copy_only=False), dtype=np.float64)
    ask = np.asarray(table["ask"].to_numpy(zero_copy_only=False), dtype=np.float64)

    valid = np.isfinite(bid) & np.isfinite(ask) & (bid > 0.0) & (ask > 0.0)
    if not np.any(valid):
        return []

    time_msc = time_msc[valid]
    mid = (bid[valid] + ask[valid]) * 0.5

    if time_msc.size > 1 and np.any(time_msc[1:] < time_msc[:-1]):
        order = np.argsort(time_msc, kind="stable")
        time_msc = time_msc[order]
        mid = mid[order]

    bucket_ms = timeframe_minutes * 60 * 1000
    bucket = (time_msc // bucket_ms) * bucket_ms
    starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    counts = np.diff(np.r_[starts, len(bucket)])
    ends = starts + counts - 1

    highs = np.maximum.reduceat(mid, starts)
    lows = np.minimum.reduceat(mid, starts)

    bars = []
    for idx, start in enumerate(starts):
        bars.append(
            {
                "time": int(bucket[start]),
                "open": float(mid[start]),
                "high": float(highs[idx]),
                "low": float(lows[idx]),
                "close": float(mid[ends[idx]]),
                "volume": float(counts[idx]),
            }
        )
    return bars


def fetch_tick_bars(
    symbols: list[str],
    timeframe: str,
    tick_store_path: str,
    start_dt: datetime | None,
    end_dt: datetime | None,
    progress_start: float = 5.0,
    progress_end: float = 35.0,
) -> tuple[dict[str, list[dict]], list[str]]:
    messages: list[str] = []
    bars_by_symbol: dict[str, list[dict]] = {}
    root = Path(tick_store_path)
    tf_minutes = TF_MINUTES[timeframe]

    if pq is None:
        messages.append("Ticks: pyarrow не найден. Установи его в Python, чтобы читать parquet.")
        return bars_by_symbol, messages

    if not root.is_dir():
        messages.append(f"Ticks: папка не найдена: {root}")
        return bars_by_symbol, messages

    total_symbols = max(1, len(symbols))
    for symbol_index, symbol in enumerate(symbols, start=1):
        progress(progress_start + (progress_end - progress_start) * (symbol_index - 1) / total_symbols, f"Чтение тиков {symbol_index}/{total_symbols}: {symbol}")
        symbol_dir = resolve_tick_symbol_dir(root, symbol)
        if symbol_dir is None:
            messages.append(f"Ticks: для {symbol} нет папки в {root}.")
            continue

        files_all = read_tick_index_files(root, symbol)
        if not files_all:
            files_all = sorted(symbol_dir.rglob("*.parquet"))
        files = []
        start_date = start_dt.date() if start_dt is not None else None
        end_date = (end_dt - timedelta(days=1)).date() if end_dt is not None else None
        for file_path in files_all:
            file_date = parquet_file_date(file_path)
            if file_date is not None:
                if start_date is not None and file_date < start_date:
                    continue
                if end_date is not None and file_date > end_date:
                    continue
            files.append(file_path)
        if not files:
            messages.append(f"Ticks: для {symbol} нет parquet-файлов в {symbol_dir}.")
            continue

        merged: dict[int, dict] = {}
        failed = 0
        for file_path in files:
            try:
                file_bars = parquet_file_to_bars(file_path, tf_minutes)
            except Exception:
                failed += 1
                continue

            for bar in file_bars:
                key = bar["time"]
                existing = merged.get(key)
                if existing is None:
                    merged[key] = bar
                else:
                    existing["high"] = max(existing["high"], bar["high"])
                    existing["low"] = min(existing["low"], bar["low"])
                    existing["close"] = bar["close"]
                    existing["volume"] += bar["volume"]

        bars = [merged[key] for key in sorted(merged)]
        bars = filter_bars_by_period(bars, start_dt, end_dt)
        bars_by_symbol[symbol] = bars
        if bars:
            first = datetime.fromtimestamp(bars[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
            last = datetime.fromtimestamp(bars[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
            messages.append(f"Ticks: {symbol}, файлов {len(files)}, свечей {len(bars)}, период {first}..{last}, ошибок чтения {failed}.")
        else:
            messages.append(f"Ticks: {symbol}, файлов {len(files)}, но свечи не построились, ошибок чтения {failed}.")
        progress(progress_start + (progress_end - progress_start) * symbol_index / total_symbols, f"Тики готовы {symbol_index}/{total_symbols}: {symbol}")

    return bars_by_symbol, messages


def merge_sources(mt5_bars: list[dict], tick_bars: list[dict]) -> list[dict]:
    merged = {bar["time"]: dict(bar) for bar in mt5_bars}
    for bar in tick_bars:
        merged[bar["time"]] = dict(bar)
    return [merged[key] for key in sorted(merged)]


def format_minutes(total_minutes: int) -> str:
    total_minutes %= 1440
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"


def is_liquid_window(start_minute: int, duration_minutes: int) -> bool:
    end_minute = start_minute + duration_minutes
    return start_minute >= LIQUID_START_MINUTE and end_minute <= LIQUID_END_MINUTE


def trade_pnl_usd(raw_return: float, direction: str, notional: float, commission_per_trade: float) -> tuple[float, float]:
    directional_return = raw_return if direction == "LONG" else -raw_return
    pnl = directional_return * notional - commission_per_trade
    return directional_return, pnl


def estimated_round_trip_cost(settings: dict, notional: float) -> float:
    lot_notional = max(1.0, float(settings.get("lot_notional_usd", 100000.0)))
    commission = float(settings.get("commission_per_lot_usd", 7.0)) * (notional / lot_notional)
    spread_bps = max(0.0, float(settings.get("backtest_spread_bps", 0.8)))
    slippage_bps = max(0.0, float(settings.get("backtest_slippage_bps", 0.2)))
    return commission + notional * (spread_bps + slippage_bps) * 0.0001


def calc_direction_stats(
    returns: list[float],
    direction: str,
    notional: float,
    commission_per_trade: float,
) -> tuple[float, float, float, float]:
    if not returns:
        return 0.0, 0.0, 0.0, 0.0

    directional = []
    pnl = []
    for raw_return in returns:
        directional_return, trade_pnl = trade_pnl_usd(raw_return, direction, notional, commission_per_trade)
        directional.append(directional_return)
        pnl.append(trade_pnl)

    wins = sum(1 for value in pnl if value > 0.0)
    rate = wins * 100.0 / len(pnl)
    avg_move_pct = sum(directional) * 100.0 / len(directional)
    avg_pnl = sum(pnl) / len(pnl)
    total_pnl = sum(pnl)
    return rate, avg_move_pct, avg_pnl, total_pnl


def pattern_direction_metrics(
    selected_returns: list[float],
    notional: float,
    commission: float,
) -> dict:
    """Direction-first metrics for research-only patterns.

    Hit and its confidence interval answer only whether the endpoint moved in
    the predicted direction. EV, PF and drawdown still include modeled costs,
    so a small but correctly signed move is not presented as a profitable
    trade. This separation is intentional because pattern_search does not
    choose exits.
    """
    directional = sample_metrics(selected_returns, "LONG", 1.0, 0.0)
    costed = sample_metrics(selected_returns, "LONG", notional, commission)
    costed["rate"] = directional["rate"]
    costed["ci_low"] = directional["ci_low"]
    costed["ci_high"] = directional["ci_high"]
    return costed


def chronological_day_split(days: list[str], settings: dict) -> tuple[set[str], set[str], set[str], tuple[int, int]]:
    """Return chronological Train/Validation/Test day sets with every partition non-empty."""
    if len(days) < 3:
        return set(), set(), set(), (0, 0)
    train_fraction = float(settings.get("split_in_sample", 0.60))
    train_end = max(1, min(int(math.floor(len(days) * train_fraction)), len(days) - 2))
    remaining = len(days) - train_end
    validation_count = max(1, remaining // 2)
    validation_end = min(len(days) - 1, train_end + validation_count)
    return set(days[:train_end]), set(days[train_end:validation_end]), set(days[validation_end:]), (train_end, validation_end)


def split_provenance(days: list[str], bounds: tuple[int, int], bars: list[dict]) -> dict:
    train_end, validation_end = bounds
    return {
        "split_train_last_day": days[train_end - 1] if train_end > 0 else "",
        "split_validation_last_day": days[validation_end - 1] if validation_end > 0 else "",
        "data_first_time_ms": int(bars[0]["time"]) if bars else 0,
        "data_last_time_ms": int(bars[-1]["time"]) if bars else 0,
        "strategy_schema_version": STRATEGY_SCHEMA_VERSION,
    }


def attach_provenance(rows: list[dict], days: list[str], bounds: tuple[int, int], bars: list[dict]) -> None:
    values = split_provenance(days, bounds, bars)
    for row in rows:
        row.update(values)


def candidate_day_split(candidate: dict, bars: list[dict], settings: dict) -> tuple[set[str], set[str], set[str]]:
    days = sorted({bar_day_minute(bar)[0] for bar in bars})
    train_last = str(candidate.get("split_train_last_day", "")).strip()
    validation_last = str(candidate.get("split_validation_last_day", "")).strip()
    if train_last and validation_last and train_last <= validation_last:
        train = {day for day in days if day <= train_last}
        validation = {day for day in days if train_last < day <= validation_last}
        test = {day for day in days if day > validation_last}
        if train and validation and test:
            return train, validation, test
    train, validation, test, _ = chronological_day_split(days, settings)
    return train, validation, test


def sample_metrics(raw_returns: list[float], direction: str, notional: float, commission: float) -> dict:
    if not raw_returns:
        return {"count": 0, "rate": 0.0, "ev": 0.0, "total": 0.0, "pf": 0.0, "drawdown": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    direction_multiplier = 1.0 if direction == "LONG" else -1.0
    wins = 0
    losses = gross_profit = total = 0.0
    cumulative = peak = drawdown = 0.0
    pnl_array = None
    if len(raw_returns) >= 64:
        values = np.asarray(raw_returns, dtype=np.float64) * direction_multiplier * notional - commission
        if np.all(np.isfinite(values)):
            pnl_array = values
    if pnl_array is not None:
        # cumsum keeps the original chronological addition order (unlike np.sum).
        equity = np.r_[0.0, np.cumsum(pnl_array)]
        total = float(equity[-1])
        positive = pnl_array[pnl_array > 0.0]
        negative = -pnl_array[pnl_array < 0.0]
        wins = len(positive)
        gross_profit = float(np.cumsum(positive)[-1]) if len(positive) else 0.0
        losses = float(np.cumsum(negative)[-1]) if len(negative) else 0.0
        drawdown = float(np.max(np.maximum.accumulate(equity) - equity))
    else:
        for raw_return in raw_returns:
            pnl = raw_return * direction_multiplier * notional - commission
            total += pnl
            if pnl > 0.0:
                wins += 1
                gross_profit += pnl
            elif pnl < 0.0:
                losses -= pnl
            cumulative += pnl
            peak = max(peak, cumulative)
            drawdown = max(drawdown, peak - cumulative)
    n = len(raw_returns)
    probability = wins / n
    # Wilson 95% interval is stable for both small and large samples.
    z = 1.959963984540054
    denominator = 1.0 + z * z / n
    center = (probability + z * z / (2.0 * n)) / denominator
    margin = z * math.sqrt((probability * (1.0 - probability) + z * z / (4.0 * n)) / n) / denominator
    return {
        "count": n,
        "rate": probability * 100.0,
        "ev": total / n,
        "total": total,
        "pf": gross_profit / losses if losses > 1e-12 else (999.0 if gross_profit > 0.0 else 0.0),
        "drawdown": drawdown,
        "ci_low": max(0.0, center - margin) * 100.0,
        "ci_high": min(1.0, center + margin) * 100.0,
    }


def select_train_direction(raw_returns: list[float]) -> str:
    """Choose the higher-EV side using Train only, irrespective of win count."""
    return "LONG" if sum(raw_returns) >= 0.0 else "SHORT"


def reliability_fields(
    train_returns: list[float],
    validation_returns: list[float],
    test_returns: list[float],
    direction: str,
    notional: float,
    commission: float,
    train_metrics: dict | None = None,
    validation_metrics: dict | None = None,
    test_metrics: dict | None = None,
) -> dict:
    train = train_metrics or sample_metrics(train_returns, direction, notional, commission)
    validation = validation_metrics or sample_metrics(validation_returns, direction, notional, commission)
    test = test_metrics or sample_metrics(test_returns, direction, notional, commission)
    positive_samples = sum(item["ev"] > 0.0 for item in (train, validation, test))
    stability = 100.0 * positive_samples / 3.0
    combined = train_returns + validation_returns + test_returns
    fold_evs = []
    if combined:
        fold_count = min(5, len(combined))
        for fold in range(fold_count):
            start = fold * len(combined) // fold_count
            end = (fold + 1) * len(combined) // fold_count
            if end > start:
                fold_total = 0.0
                direction_multiplier = 1.0 if direction == "LONG" else -1.0
                for index in range(start, end):
                    fold_total += combined[index] * direction_multiplier * notional - commission
                fold_evs.append(fold_total / (end - start))
    walk_forward_positive = 100.0 * sum(value > 0.0 for value in fold_evs) / len(fold_evs) if fold_evs else 0.0
    return {
        "validation_rate": round(validation["rate"], 2),
        "_ev_samples": (train["ev"], validation["ev"], test["ev"]),
        "ev_validation_usd": round(validation["ev"], 2),
        "validation_obs": validation["count"],
        "profit_factor_oos": round(test["pf"], 3),
        "max_drawdown_oos_usd": round(test["drawdown"], 2),
        "oos_win_rate_ci_low": round(test["ci_low"], 2),
        "oos_win_rate_ci_high": round(test["ci_high"], 2),
        "stability_score": round(stability, 2),
        "walk_forward_positive_pct": round(walk_forward_positive, 2),
        **research_score.development_score(train_returns, validation_returns, direction, notional, commission),
    }


def row_float(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def row_int(row: dict, key: str, default: int = 0) -> int:
    try:
        return int(float(row.get(key, default)))
    except (TypeError, ValueError):
        return default


def optional_float(row: dict, key: str) -> float | None:
    try:
        text = str(row.get(key, "")).strip()
        if not text:
            return None
        value = float(text)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def saves_all_profitable(settings: dict) -> bool:
    return settings.get("result_selection") == "profitable_all_samples"


def row_has_positive_ev_on_all_samples(row: dict) -> bool:
    if any(row_int(row, key) <= 0 for key in ("in_obs", "validation_obs", "out_obs")):
        return False
    # Test is explicitly a user-requested historical filter, never a Score input.
    values = row.get("_ev_samples", tuple(optional_float(row, key) for key in
                                         ("ev_in_usd", "ev_validation_usd", "ev_oos_usd")))
    return len(values) == 3 and all(value is not None and math.isfinite(value) and value > 0.0
                                   for value in values)


def row_passes_display_gate(row: dict, settings: dict) -> bool:
    if saves_all_profitable(settings):
        return row_has_positive_ev_on_all_samples(row)
    if bool(settings.get("require_nonnegative_ev", True)):
        # Final Test remains invisible to candidate selection.
        if row_float(row, "ev_in_usd") < 0.0 or row_float(row, "ev_validation_usd") < 0.0:
            return False

    min_trades = int(settings.get("min_display_trades_each_sample", 150))
    if min_trades > 0:
        if row_int(row, "in_obs") + row_int(row, "validation_obs") < min_trades:
            return False

    return True


def filter_display_rows(rows: list[dict], settings: dict) -> list[dict]:
    if saves_all_profitable(settings):
        return [row for row in rows if row_has_positive_ev_on_all_samples(row)]
    if len(settings.get("analysis_modes", [])) > 1:
        return [row for row in rows if filter_display_rows([row],
                {**settings, "analysis_modes": [], "analysis_mode": row.get("analysis_mode", "time_windows")})]
    # Pattern Search is an event-study mode.  It must show both positive and
    # negative validation results so the user can judge whether the event is
    # continuation or reversal; the strict EV gate belongs to the trading
    # candidate modes.
    mode = str(settings.get("analysis_mode", "")).lower()
    if mode in ("flag_patterns", "sharp_sweeps", "level_acceptance", "context_patterns", "ev_patterns", "trend_reversal", "mtf_reversal", "trend_following"):
        # This is a catalogue, not trading admission. Sparse events remain
        # visible with an explicit small-sample warning and their real counts.
        return [r for r in rows if sum(row_int(r, k) for k in ("in_obs", "validation_obs", "out_obs")) > 0]
    if mode == "pattern_search":
        minimum = max(10, int(settings.get("min_observations", 20)))
        return [
            row for row in rows
            if row_int(row, "in_obs") >= minimum and row_int(row, "validation_obs") >= minimum
        ]
    return [row for row in rows if row_passes_display_gate(row, settings)]


def result_rank_key(row: dict) -> tuple[float, float, int, float]:
    if row.get("score_version") == research_score.VERSION:
        return (row_float(row, "score"), row_float(row, "score_edge", -math.inf),
                row_int(row, "validation_obs"), row_float(row, "score_conservative_edge", -math.inf))
    if str(row.get("analysis_mode", "")).lower() in ("ev_patterns", "trend_reversal", "mtf_reversal", "trend_following"):
        # No win-rate or Test endpoint is involved in EV catalogue truncation.
        enough = row_int(row, "in_obs") >= 30 and row_int(row, "validation_obs") >= 10
        floor = min(row_float(row, "ev_in_usd"), row_float(row, "ev_validation_usd"))
        return (float(enough), floor, row_int(row, "validation_obs"), row_float(row, "ev_validation_usd"))
    return (
        row_float(row, "score"),
        row_float(row, "validation_rate"),
        row_int(row, "validation_obs"),
        row_float(row, "ev_validation_usd"),
    )


def select_result_rows(rows: list[dict], settings: dict, balanced: bool = True) -> list[dict]:
    if saves_all_profitable(settings):
        return sorted(filter_display_rows(rows, settings), key=result_rank_key, reverse=True)
    if not balanced:
        return sorted(rows, key=result_rank_key, reverse=True)[:int(settings["row_limit"])]
    return select_balanced_result_rows(rows, int(settings["row_limit"]))


def select_balanced_result_rows(rows: list[dict], row_limit: int) -> list[dict]:
    """Keeps Train/Validation leaders from every symbol/timeframe group."""
    limit = max(0, int(row_limit))
    if limit <= 0 or not rows:
        return []
    ordered = sorted(rows, key=result_rank_key, reverse=True)
    if len(ordered) <= limit:
        return ordered

    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in ordered:
        groups[(str(row.get("symbol", "")), str(row.get("timeframe", "")), str(row.get("analysis_mode", "")))].append(row)

    balanced_budget = max(1, limit // 2)
    quota = max(1, balanced_budget // len(groups))
    selected_ids: set[int] = set()
    for group_rows in groups.values():
        selected_ids.update(id(row) for row in group_rows[:quota])

    for row in ordered:
        if len(selected_ids) >= limit:
            break
        selected_ids.add(id(row))
    return [row for row in ordered if id(row) in selected_ids][:limit]


def bar_day_minute(bar: dict) -> tuple[str, int]:
    dt = datetime.fromtimestamp(int(bar["time"]) / 1000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d"), dt.hour * 60 + dt.minute


def local_trade_time_allowed(entry_bar: dict, tf_minutes: int, horizon_bars: int) -> bool:
    if tf_minutes >= 1440:
        return True
    _, entry_minute = bar_day_minute(entry_bar)
    return is_liquid_window(entry_minute, max(tf_minutes, horizon_bars * tf_minutes))


def rolling_mean_optional(values: list[float | None], period: int) -> list[float | None]:
    period = max(1, int(period))
    out: list[float | None] = [None] * len(values)
    total = 0.0
    valid = 0
    for i, value in enumerate(values):
        if value is not None and math.isfinite(value):
            total += value
            valid += 1

        if i >= period:
            old = values[i - period]
            if old is not None and math.isfinite(old):
                total -= old
                valid -= 1

        if i + 1 >= period and valid == period:
            out[i] = total / period
    return out


def percentile_bounds(values: list[float | None], low_pct: float = 33.0, high_pct: float = 67.0) -> tuple[float | None, float | None]:
    clean = [float(value) for value in values if value is not None and math.isfinite(value)]
    if len(clean) < 10:
        return None, None

    low = float(np.percentile(np.asarray(clean, dtype=np.float64), low_pct))
    high = float(np.percentile(np.asarray(clean, dtype=np.float64), high_pct))
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        return None, None
    return low, high


def classify_atr24(value: float | None, low_bound: float | None, high_bound: float | None) -> tuple[str, str]:
    if value is None or low_bound is None or high_bound is None or not math.isfinite(value):
        return "atr_na", "ATR24 нет данных"
    if value <= low_bound:
        return "atr_low", "ATR24 низкий"
    if value >= high_bound:
        return "atr_high", "ATR24 высокий"
    return "atr_mid", "ATR24 средний"


def classify_adx(value: float | None) -> tuple[str, str]:
    if value is None or not math.isfinite(value):
        return "adx_na", "ADX нет данных"
    if value < 15.0:
        return "adx_flat", "ADX флет"
    if value < 25.0:
        return "adx_mid", "ADX средний"
    if value < 35.0:
        return "adx_trend", "ADX тренд"
    return "adx_strong", "ADX сильный тренд"


def classify_di(plus_di: float | None, minus_di: float | None) -> tuple[str, str]:
    if plus_di is None or minus_di is None or not math.isfinite(plus_di) or not math.isfinite(minus_di):
        return "di_na", "DI нет данных"
    difference = plus_di - minus_di
    if abs(difference) < 5.0:
        return "di_neutral", "DI нейтрально"
    if difference > 0.0:
        return "di_plus", "DI+ сильнее"
    return "di_minus", "DI- сильнее"


def classify_candle_shape(bar: dict) -> tuple[str, str, str, str]:
    open_price = float(bar["open"])
    high_price = float(bar["high"])
    low_price = float(bar["low"])
    close_price = float(bar["close"])
    candle_range = max(0.0, high_price - low_price)
    if candle_range <= 0.0:
        return "body_flat", "нет диапазона", "wick_none", "хвостов нет"

    body = abs(close_price - open_price)
    upper_wick = max(0.0, high_price - max(open_price, close_price))
    lower_wick = max(0.0, min(open_price, close_price) - low_price)
    body_pct = body / candle_range
    upper_pct = upper_wick / candle_range
    lower_pct = lower_wick / candle_range
    body_floor = max(body, candle_range * 0.03)
    upper_body_ratio = upper_wick / body_floor
    lower_body_ratio = lower_wick / body_floor

    if body_pct <= 0.15:
        body_key, body_label = "body_tiny", "очень малое тело"
    elif body_pct <= 0.25:
        body_key, body_label = "body_small", "малое тело"
    elif body_pct >= 0.65:
        body_key, body_label = "body_large", "большое тело"
    else:
        body_key, body_label = "body_mid", "среднее тело"

    if upper_body_ratio >= 2.0 and lower_body_ratio >= 2.0 and upper_pct >= 0.25 and lower_pct >= 0.25:
        wick_key, wick_label = "wick_both", "оба хвоста сильные"
    elif upper_body_ratio >= 3.0 and upper_pct >= 0.35 and upper_wick > lower_wick * 1.2:
        wick_key, wick_label = "wick_upper_x3", "верхний хвост x3+"
    elif lower_body_ratio >= 3.0 and lower_pct >= 0.35 and lower_wick > upper_wick * 1.2:
        wick_key, wick_label = "wick_lower_x3", "нижний хвост x3+"
    elif upper_pct >= 0.35 and upper_wick > lower_wick * 1.5:
        wick_key, wick_label = "wick_upper_dom", "верхний хвост сильнее"
    elif lower_pct >= 0.35 and lower_wick > upper_wick * 1.5:
        wick_key, wick_label = "wick_lower_dom", "нижний хвост сильнее"
    else:
        wick_key, wick_label = "wick_neutral", "без явного хвоста"

    return body_key, body_label, wick_key, wick_label


def build_local_features(
    bars: list[dict],
    tf_minutes: int,
    calibration_end: int | None = None,
    frozen_atr_bounds: tuple[float | None, float | None] | None = None,
) -> tuple[list[dict], tuple[float | None, float | None]]:
    n = len(bars)
    true_ranges: list[float | None] = []
    plus_dm: list[float | None] = []
    minus_dm: list[float | None] = []

    for i, bar in enumerate(bars):
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        if i == 0:
            previous_high = high
            previous_low = low
            previous_close = close
        else:
            previous = bars[i - 1]
            previous_high = float(previous["high"])
            previous_low = float(previous["low"])
            previous_close = float(previous["close"])

        true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        up_move = high - previous_high
        down_move = previous_low - low
        true_ranges.append(max(0.0, true_range))
        plus_dm.append(up_move if up_move > down_move and up_move > 0.0 else 0.0)
        minus_dm.append(down_move if down_move > up_move and down_move > 0.0 else 0.0)

    atr_period = max(2, min(1440, int(round(1440 / max(1, tf_minutes)))))
    atr_values = rolling_mean_optional(true_ranges, atr_period)
    atr_pct: list[float | None] = []
    for i, value in enumerate(atr_values):
        close = float(bars[i]["close"])
        atr_pct.append(value * 100.0 / close if value is not None and close > 0.0 else None)

    calibration = atr_pct[:calibration_end] if calibration_end is not None else atr_pct
    atr_low, atr_high = frozen_atr_bounds if frozen_atr_bounds is not None else percentile_bounds(calibration)

    adx_period = 14
    tr_avg = rolling_mean_optional(true_ranges, adx_period)
    plus_avg = rolling_mean_optional(plus_dm, adx_period)
    minus_avg = rolling_mean_optional(minus_dm, adx_period)
    plus_di_values: list[float | None] = []
    minus_di_values: list[float | None] = []
    dx_values: list[float | None] = []
    for tr_value, plus_value, minus_value in zip(tr_avg, plus_avg, minus_avg):
        if tr_value is None or plus_value is None or minus_value is None or tr_value <= 0.0:
            plus_di_values.append(None)
            minus_di_values.append(None)
            dx_values.append(None)
            continue

        plus_value_di = 100.0 * plus_value / tr_value
        minus_value_di = 100.0 * minus_value / tr_value
        denominator = plus_value_di + minus_value_di
        dx = 100.0 * abs(plus_value_di - minus_value_di) / denominator if denominator > 0.0 else None
        plus_di_values.append(plus_value_di)
        minus_di_values.append(minus_value_di)
        dx_values.append(dx)

    adx_values = rolling_mean_optional(dx_values, adx_period)

    features: list[dict] = []
    feature_cache: dict[tuple[str, ...], dict] = {}
    for i, bar in enumerate(bars):
        atr_key, atr_label = classify_atr24(atr_pct[i], atr_low, atr_high)
        adx_key, adx_label = classify_adx(adx_values[i])
        di_key, di_label = classify_di(plus_di_values[i], minus_di_values[i])
        body_key, body_label, wick_key, wick_label = classify_candle_shape(bar)
        feature_key = (atr_key, adx_key, di_key, body_key, wick_key)
        if feature_key not in feature_cache:
            feature_cache[feature_key] = {
                "atr_key": atr_key,
                "atr_label": atr_label,
                "adx_key": adx_key,
                "adx_label": adx_label,
                "di_key": di_key,
                "di_label": di_label,
                "body_key": body_key,
                "body_label": body_label,
                "wick_key": wick_key,
                "wick_label": wick_label,
            }
        features.append(feature_cache[feature_key])
    return features, (atr_low, atr_high)


def local_feature_variants(feature: dict) -> list[dict]:
    variants = [
        {
            "suffix": "base",
            "atr24_regime": "Любой",
            "adx_regime": "Любой",
            "di_bias": "Любой",
            "candle_shape": "Любая",
            "wick_profile": "Любой",
        }
    ]

    if feature["atr_key"] != "atr_na":
        variants.append(
            {
                "suffix": f"atr_{feature['atr_key']}",
                "atr24_regime": feature["atr_label"],
                "adx_regime": "Любой",
                "di_bias": "Любой",
                "candle_shape": "Любая",
                "wick_profile": "Любой",
            }
        )

    if feature["adx_key"] != "adx_na":
        variants.append(
            {
                "suffix": f"adx_{feature['adx_key']}_{feature['di_key']}",
                "atr24_regime": "Любой",
                "adx_regime": feature["adx_label"],
                "di_bias": feature["di_label"],
                "candle_shape": "Любая",
                "wick_profile": "Любой",
            }
        )

    variants.append(
        {
            "suffix": f"shape_{feature['body_key']}_{feature['wick_key']}",
            "atr24_regime": "Любой",
            "adx_regime": "Любой",
            "di_bias": "Любой",
            "candle_shape": feature["body_label"],
            "wick_profile": feature["wick_label"],
        }
    )

    if feature["atr_key"] != "atr_na" and feature["adx_key"] != "adx_na":
        variants.append(
            {
                "suffix": (
                    f"ctx_{feature['atr_key']}_{feature['adx_key']}_{feature['di_key']}_"
                    f"{feature['body_key']}_{feature['wick_key']}"
                ),
                "atr24_regime": feature["atr_label"],
                "adx_regime": feature["adx_label"],
                "di_bias": feature["di_label"],
                "candle_shape": feature["body_label"],
                "wick_profile": feature["wick_label"],
            }
        )

    return variants


class LocalCandidateStats:
    __slots__ = (
        "label",
        "horizon",
        "atr24_regime",
        "adx_regime",
        "di_bias",
        "candle_shape",
        "wick_profile",
        "in_count",
        "validation_count",
        "out_count",
        "in_sum",
        "validation_long_pnl_sum",
        "validation_short_pnl_sum",
        "out_sum",
        "in_long_votes",
        "in_short_votes",
        "in_long_wins",
        "validation_long_wins",
        "out_long_wins",
        "in_short_wins",
        "validation_short_wins",
        "out_short_wins",
    )

    def __init__(self, label: str, horizon: int, variant: dict):
        self.label = label
        self.horizon = horizon
        self.atr24_regime = variant["atr24_regime"]
        self.adx_regime = variant["adx_regime"]
        self.di_bias = variant["di_bias"]
        self.candle_shape = variant["candle_shape"]
        self.wick_profile = variant["wick_profile"]
        self.in_count = 0
        self.validation_count = 0
        self.out_count = 0
        self.in_sum = 0.0
        self.validation_long_pnl_sum = 0.0
        self.validation_short_pnl_sum = 0.0
        self.out_sum = 0.0
        self.in_long_votes = 0
        self.in_short_votes = 0
        self.in_long_wins = 0
        self.validation_long_wins = 0
        self.out_long_wins = 0
        self.in_short_wins = 0
        self.validation_short_wins = 0
        self.out_short_wins = 0


class StreakReversalStats:
    __slots__ = (
        "label",
        "outcome_label",
        "next_bar_number",
        "direction",
        "atr24_regime",
        "in_count",
        "out_count",
        "in_sum",
        "out_sum",
        "in_wins",
        "out_wins",
        "in_returns",
        "validation_returns",
        "out_returns",
    )

    def __init__(self, label: str, outcome_label: str, next_bar_number: int, direction: str, atr24_regime: str):
        self.label = label
        self.outcome_label = outcome_label
        self.next_bar_number = next_bar_number
        self.direction = direction
        self.atr24_regime = atr24_regime
        self.in_count = 0
        self.out_count = 0
        self.in_sum = 0.0
        self.out_sum = 0.0
        self.in_wins = 0
        self.out_wins = 0
        self.in_returns = array("d")
        self.validation_returns = array("d")
        self.out_returns = array("d")


def local_thresholds(bars: list[dict], n_bars: int) -> tuple[float, float, float]:
    returns = []
    ranges = []
    for end_idx in range(n_bars - 1, len(bars)):
        first = bars[end_idx - n_bars + 1]
        last = bars[end_idx]
        if first["open"] <= 0:
            continue
        returns.append(abs((last["close"] - first["open"]) / first["open"]))
        high = max(float(bar["high"]) for bar in bars[end_idx - n_bars + 1 : end_idx + 1])
        low = min(float(bar["low"]) for bar in bars[end_idx - n_bars + 1 : end_idx + 1])
        ranges.append((high - low) / first["open"])

    if not returns or not ranges:
        return 0.0, 0.0, 0.0

    impulse = float(np.percentile(np.asarray(returns, dtype=np.float64), 70))
    squeeze = float(np.percentile(np.asarray(ranges, dtype=np.float64), 30))
    wide = float(np.percentile(np.asarray(ranges, dtype=np.float64), 70))
    return impulse, squeeze, wide


class LocalPatternEntries:
    """Compact indices/bit masks instead of per-candle strings and dictionaries."""
    def __init__(self, indices, codes, labels):
        self.indices = array("I", np.asarray(indices, dtype=np.uint32).tobytes())
        self.codes = codes.tobytes()
        self.lookup = tuple(tuple(label for bit, label in enumerate(labels) if code & (1 << bit))
                            for code in range(256))

    def __iter__(self):
        return ((index, self.lookup[code]) for index, code in zip(self.indices, self.codes))


def prepare_local_pattern_entries(prices, n_bars, train_end, max_end):
    """Same definitions and Train percentiles as local_thresholds/local_pattern_matches."""
    opens, highs, lows, closes = prices
    n = int(n_bars)
    first_open = opens[:len(opens)-n+1]
    last_close = closes[n-1:]
    valid = first_open > 0.0
    denominator = np.where(valid, first_open, 1.0)
    returns = (last_close - first_open) / denominator
    high = np.lib.stride_tricks.sliding_window_view(highs, n).max(axis=1)
    low = np.lib.stride_tricks.sliding_window_view(lows, n).min(axis=1)
    ranges = (high-low) / denominator
    calibration_count = max(0, train_end-n+1)
    calibration = valid[:calibration_count]
    if np.any(calibration):
        thresholds = (float(np.percentile(np.abs(returns[:calibration_count][calibration]), 70)),
                      float(np.percentile(ranges[:calibration_count][calibration], 30)),
                      float(np.percentile(ranges[:calibration_count][calibration], 70)))
    else:
        thresholds = (0.0, 0.0, 0.0)

    def all_true(values, width):
        failures = np.r_[0, np.cumsum(~values, dtype=np.int64)]
        return failures[width:] == failures[:-width]

    up = closes > opens if n == 1 else all_true(closes[1:] > closes[:-1], n-1)
    down = closes < opens if n == 1 else all_true(closes[1:] < closes[:-1], n-1)
    impulse, squeeze, wide = thresholds
    masks = (up, down, all_true(closes > opens, n), all_true(closes < opens, n),
             (impulse > 0.0) & (returns >= impulse), (impulse > 0.0) & (returns <= -impulse),
             (squeeze > 0.0) & (ranges <= squeeze), (wide > 0.0) & (ranges >= wide))
    codes = np.zeros(len(returns), dtype=np.uint8)
    for bit, mask in enumerate(masks):
        codes |= mask.astype(np.uint8) << bit
    codes[~valid] = 0
    codes = codes[:max(0, max_end-n+2)]
    matched = np.flatnonzero(codes)
    labels = ((f"close_up_{n}", f"{n} close-up"), (f"close_down_{n}", f"{n} close-down"),
              (f"bullish_{n}", f"{n} бычьих свечей"), (f"bearish_{n}", f"{n} медвежьих свечей"),
              (f"impulse_up_{n}", f"импульс вверх {n} бар."), (f"impulse_down_{n}", f"импульс вниз {n} бар."),
              (f"squeeze_{n}", f"сжатие {n} бар."), (f"wide_{n}", f"широкий диапазон {n} бар."))
    return thresholds, LocalPatternEntries(matched+n-1, codes[matched], labels)


def local_pattern_matches(bars: list[dict], end_idx: int, n_bars: int, thresholds: tuple[float, float, float]) -> list[tuple[str, str]]:
    segment = bars[end_idx - n_bars + 1 : end_idx + 1]
    if len(segment) != n_bars or segment[0]["open"] <= 0:
        return []

    impulse_threshold, squeeze_threshold, wide_threshold = thresholds
    matches: list[tuple[str, str]] = []

    if n_bars == 1:
        close_up = segment[0]["close"] > segment[0]["open"]
        close_down = segment[0]["close"] < segment[0]["open"]
    else:
        close_up = all(segment[i]["close"] > segment[i - 1]["close"] for i in range(1, n_bars))
        close_down = all(segment[i]["close"] < segment[i - 1]["close"] for i in range(1, n_bars))

    bullish = all(bar["close"] > bar["open"] for bar in segment)
    bearish = all(bar["close"] < bar["open"] for bar in segment)
    pattern_return = (segment[-1]["close"] - segment[0]["open"]) / segment[0]["open"]
    high = max(float(bar["high"]) for bar in segment)
    low = min(float(bar["low"]) for bar in segment)
    range_pct = (high - low) / segment[0]["open"]

    if close_up:
        matches.append((f"close_up_{n_bars}", f"{n_bars} close-up"))
    if close_down:
        matches.append((f"close_down_{n_bars}", f"{n_bars} close-down"))
    if bullish:
        matches.append((f"bullish_{n_bars}", f"{n_bars} бычьих свечей"))
    if bearish:
        matches.append((f"bearish_{n_bars}", f"{n_bars} медвежьих свечей"))
    if impulse_threshold > 0.0 and pattern_return >= impulse_threshold:
        matches.append((f"impulse_up_{n_bars}", f"импульс вверх {n_bars} бар."))
    if impulse_threshold > 0.0 and pattern_return <= -impulse_threshold:
        matches.append((f"impulse_down_{n_bars}", f"импульс вниз {n_bars} бар."))
    if squeeze_threshold > 0.0 and range_pct <= squeeze_threshold:
        matches.append((f"squeeze_{n_bars}", f"сжатие {n_bars} бар."))
    if wide_threshold > 0.0 and range_pct >= wide_threshold:
        matches.append((f"wide_{n_bars}", f"широкий диапазон {n_bars} бар."))

    return matches


def streak_reversal_match(bars: list[dict], end_idx: int, n_bars: int) -> tuple[str, str, str] | None:
    segment = bars[end_idx - n_bars + 1 : end_idx + 1]
    if len(segment) != n_bars:
        return None

    bullish = all(float(bar["close"]) > float(bar["open"]) for bar in segment)
    if bullish:
        return f"bull_streak_{n_bars}", f"{n_bars} бычьих свечей", "bull"

    bearish = all(float(bar["close"]) < float(bar["open"]) for bar in segment)
    if bearish:
        return f"bear_streak_{n_bars}", f"{n_bars} медвежьих свечей", "bear"

    return None


def parse_streak_reversal_key(pattern_key: str) -> tuple[int, str, str] | None:
    parts = str(pattern_key).split("_")
    if len(parts) not in (3, 4) or parts[1] != "streak":
        return None
    streak_side = parts[0]
    if streak_side not in ("bull", "bear"):
        return None
    try:
        n_bars = int(parts[2])
    except ValueError:
        return None
    if n_bars <= 0:
        return None
    outcome = parts[3] if len(parts) == 4 else "reverse"
    if outcome not in ("continue", "reverse"):
        return None
    return n_bars, streak_side, outcome


def fixed_atr_price_values(bars: list[dict], period: int = 24) -> list[float | None]:
    true_ranges: list[float | None] = []
    for i, bar in enumerate(bars):
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        previous_close = close if i == 0 else float(bars[i - 1]["close"])
        true_ranges.append(max(high - low, abs(high - previous_close), abs(low - previous_close)))
    return rolling_mean_optional(true_ranges, max(1, int(period)))


def classify_streak_atr_size(ratio: float | None) -> tuple[str, str]:
    if ratio is None or not math.isfinite(ratio):
        return "atr_size_na", "ATR24 нет данных"
    if ratio < 0.50:
        return "atr_size_tiny", "Серия <0.50 ATR24"
    if ratio < 1.00:
        return "atr_size_small", "Серия 0.50-1.00 ATR24"
    if ratio < 1.50:
        return "atr_size_mid", "Серия 1.00-1.50 ATR24"
    if ratio < 2.50:
        return "atr_size_large", "Серия 1.50-2.50 ATR24"
    return "atr_size_extreme", "Серия >2.50 ATR24"


def streak_atr_variants(bars: list[dict], end_idx: int, n_bars: int, atr_values: list[float | None]) -> list[tuple[str, str]]:
    variants = [("base", "Любой размер")]
    if end_idx >= len(atr_values):
        variants.append(("atr_size_na", "ATR24 нет данных"))
        return variants

    atr_value = atr_values[end_idx]
    if atr_value is None or atr_value <= 0.0:
        variants.append(("atr_size_na", "ATR24 нет данных"))
        return variants

    first = bars[end_idx - n_bars + 1]
    last = bars[end_idx]
    series_move = abs(float(last["close"]) - float(first["open"]))
    variants.append(classify_streak_atr_size(series_move / atr_value))
    return variants


def streak_outcome_specs(streak_side: str) -> list[tuple[str, str, str]]:
    if streak_side == "bull":
        return [("continue", "продолжение вверх", "LONG"), ("reverse", "разворот вниз", "SHORT")]
    return [("continue", "продолжение вниз", "SHORT"), ("reverse", "разворот вверх", "LONG")]


LEVEL_TIMEFRAME_MAP = {
    "TICK": "M15",
    "M1": "M15",
    "M2": "M15",
    "M5": "H1",
    "M15": "H1",
    "M30": "H4",
    "H1": "H4",
    "H4": "D1",
    "D1": "D1",
}


def level_timeframe_for(entry_timeframe: str, settings: dict) -> str:
    configured = str(settings.get("level_timeframe", "") or "").upper()
    if configured in TF_MINUTES:
        return configured
    return LEVEL_TIMEFRAME_MAP.get(str(entry_timeframe).upper(), "H1")


def aggregate_bars_to_timeframe(bars: list[dict], timeframe: str) -> list[dict]:
    timeframe = str(timeframe).upper()
    minutes = TF_MINUTES.get(timeframe, 60)
    bucket_ms = minutes * 60 * 1000
    merged: dict[int, dict] = {}
    for bar in normalize_bars(sorted(bars, key=lambda item: item["time"])):
        bucket = (int(bar["time"]) // bucket_ms) * bucket_ms
        existing = merged.get(bucket)
        if existing is None:
            merged[bucket] = {
                "time": bucket,
                "open": float(bar["open"]),
                "high": float(bar["high"]),
                "low": float(bar["low"]),
                "close": float(bar["close"]),
                "volume": float(bar.get("volume", 0.0)),
            }
        else:
            existing["high"] = max(existing["high"], float(bar["high"]))
            existing["low"] = min(existing["low"], float(bar["low"]))
            existing["close"] = float(bar["close"])
            existing["volume"] += float(bar.get("volume", 0.0))
    return [merged[key] for key in sorted(merged)]


def level_feature_suffix(zone_mult: float, cluster_mult: float) -> str:
    return f"zone_{zone_mult:.2f}_cluster_{cluster_mult:.2f}".replace(".", "p")


def level_strength_bucket(touches: int) -> tuple[str, str]:
    if touches <= 1:
        return "s1", "сила 1"
    if touches == 2:
        return "s2", "сила 2"
    return "s3p", "сила 3+"


def level_confirmation_label(key: str) -> str:
    return {
        "touch": "чистое касание без подтверждения",
        "wick": "отбой длинным хвостом",
        "falsebreak": "ложный пробой + возврат",
        "closeback": "закрытие за дальней границей зоны",
        "breakdown": "пробой поддержки вниз",
        "breakout": "пробой сопротивления вверх",
    }.get(key, key)


def level_strength_label(key: str) -> str:
    return {
        "s1": "сила 1",
        "s2": "сила 2",
        "s3p": "сила 3+",
        "all": "любая сила",
    }.get(key, key)


def level_role_label(key: str) -> str:
    return {
        "original": "исходная роль",
        "flipped": "ретест после смены роли",
    }.get(key, key)


def parse_level_pattern_key(pattern_key: str) -> tuple[str, str, str, str, str] | None:
    parts = str(pattern_key).split(":")
    if len(parts) != 6 or parts[0] != "level2":
        return None
    level_tf, side, confirmation, strength_key, role_key = parts[1], parts[2], parts[3], parts[4], parts[5]
    if level_tf not in TF_MINUTES or side not in ("support", "resistance"):
        return None
    if confirmation not in ("touch", "wick", "falsebreak", "closeback", "breakdown", "breakout"):
        return None
    if strength_key not in ("s1", "s2", "s3p", "all"):
        return None
    if role_key not in ("original", "flipped"):
        return None
    return level_tf, side, confirmation, strength_key, role_key


def build_confirmed_level_pivots(level_bars: list[dict], level_timeframe: str, settings: dict) -> list[dict]:
    swing = int(settings.get("level_swing_bars", 3))
    zone_mult = float(settings.get("level_zone_atr_mult", 0.25))
    tf_minutes = TF_MINUTES.get(level_timeframe, 60)
    atr_values = fixed_atr_price_values(level_bars, 24)
    pivots: list[dict] = []
    if len(level_bars) < swing * 2 + 3:
        return pivots

    for i in range(swing, len(level_bars) - swing - 1):
        left = level_bars[i - swing : i]
        right = level_bars[i + 1 : i + swing + 1]
        bar = level_bars[i]
        high = float(bar["high"])
        low = float(bar["low"])
        atr_value = atr_values[i] if i < len(atr_values) else None
        fallback_width = max(high - low, high * 0.0001, 1e-9)
        half_width = max(fallback_width * 0.25, (atr_value or fallback_width) * zone_mult)
        confirm_idx = i + swing
        if confirm_idx + 1 < len(level_bars):
            available_time = int(level_bars[confirm_idx + 1]["time"])
        else:
            available_time = int(level_bars[confirm_idx]["time"]) + tf_minutes * 60 * 1000

        if all(high > float(item["high"]) for item in left) and all(high >= float(item["high"]) for item in right):
            pivots.append(
                {
                    "side": "resistance",
                    "price": high,
                    "half_width": half_width,
                    "atr": float(atr_value or fallback_width),
                    "pivot_time": int(bar["time"]),
                    "available_time": available_time,
                }
            )
        if all(low < float(item["low"]) for item in left) and all(low <= float(item["low"]) for item in right):
            pivots.append(
                {
                    "side": "support",
                    "price": low,
                    "half_width": half_width,
                    "atr": float(atr_value or fallback_width),
                    "pivot_time": int(bar["time"]),
                    "available_time": available_time,
                }
            )
    return pivots


def merge_level_pivot(zones: list[dict], pivot: dict, cluster_mult: float, next_zone_id: int) -> int:
    side = str(pivot["side"])
    price = float(pivot["price"])
    half_width = float(pivot["half_width"])
    atr_value = max(float(pivot.get("atr", half_width)), 1e-12)
    candidates: list[tuple[float, dict]] = []
    for zone in zones:
        if not zone.get("active", True) or zone["side"] != side:
            continue
        merge_distance = max(
            float(zone["half_width"]) + half_width,
            atr_value * cluster_mult,
        )
        distance = abs(float(zone["price"]) - price)
        if distance <= merge_distance:
            candidates.append((distance / max(merge_distance, 1e-12), zone))

    if not candidates:
        zones.append(
            {
                "zone_id": next_zone_id,
                "side": side,
                "price": price,
                "half_width": half_width,
                "low": price - half_width,
                "high": price + half_width,
                "pivot_count": 1,
                "reaction_count": 0,
                "touch_count": 0,
                "engaged": False,
                "role_key": "original",
                "role_flips": 0,
                "active": True,
                "next_active_time": int(pivot["available_time"]),
                "last_evidence_time": int(pivot["available_time"]),
            }
        )
        return next_zone_id + 1

    _, zone = min(candidates, key=lambda item: item[0])
    old_count = int(zone["pivot_count"])
    new_count = old_count + 1
    old_low = float(zone["low"])
    old_high = float(zone["high"])
    new_price = (float(zone["price"]) * old_count + price) / new_count
    union_low = min(old_low, price - half_width)
    union_high = max(old_high, price + half_width)
    zone["price"] = new_price
    zone["half_width"] = max(new_price - union_low, union_high - new_price)
    zone["low"] = new_price - float(zone["half_width"])
    zone["high"] = new_price + float(zone["half_width"])
    zone["pivot_count"] = new_count
    zone["last_evidence_time"] = int(pivot["available_time"])
    return next_zone_id


def level_touch_distance(bar: dict, level: dict) -> float | None:
    high = float(bar["high"])
    low = float(bar["low"])
    if low <= level["high"] and high >= level["low"]:
        close = float(bar["close"])
        return abs(close - float(level["price"]))
    return None


def classify_level_confirmation(bar: dict, level: dict) -> tuple[str, str, str] | None:
    open_price = float(bar["open"])
    high = float(bar["high"])
    low = float(bar["low"])
    close = float(bar["close"])
    candle_range = max(high - low, 1e-12)
    body = max(abs(close - open_price), candle_range * 0.05)
    upper_wick = max(0.0, high - max(open_price, close))
    lower_wick = max(0.0, min(open_price, close) - low)
    zone_low = float(level["low"])
    zone_high = float(level["high"])

    if low > zone_high or high < zone_low:
        return None

    rebound_direction = "LONG" if level["side"] == "support" else "SHORT"
    if level["side"] == "support":
        if close < zone_low:
            return "breakdown", level_confirmation_label("breakdown"), "SHORT"
        if low < zone_low and close >= zone_low:
            return "falsebreak", level_confirmation_label("falsebreak"), "LONG"
        if low <= zone_high and close > zone_high:
            return "closeback", level_confirmation_label("closeback"), "LONG"
        if lower_wick >= body * 1.5 and close > open_price:
            return "wick", "отбой нижним хвостом", "LONG"
    else:
        if close > zone_high:
            return "breakout", level_confirmation_label("breakout"), "LONG"
        if high > zone_high and close <= zone_high:
            return "falsebreak", level_confirmation_label("falsebreak"), "SHORT"
        if high >= zone_low and close < zone_low:
            return "closeback", level_confirmation_label("closeback"), "SHORT"
        if upper_wick >= body * 1.5 and close < open_price:
            return "wick", "отбой верхним хвостом", "SHORT"
    return "touch", level_confirmation_label("touch"), rebound_direction


def select_touched_level(levels: list[dict], side: str, bar: dict, signal_time: int) -> dict | None:
    candidates = []
    for level in levels:
        if (
            not level.get("active", True)
            or level["side"] != side
            or int(level.get("next_active_time", 0)) > signal_time
        ):
            continue
        distance = level_touch_distance(bar, level)
        if distance is None:
            continue
        decisive_break = (
            (side == "support" and float(bar["close"]) < float(level["low"]))
            or (side == "resistance" and float(bar["close"]) > float(level["high"]))
        )
        if level.get("engaged", False) and not decisive_break:
            continue
        evidence = int(level.get("pivot_count", 1)) + int(level.get("reaction_count", 0))
        candidates.append((-evidence, distance, level))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def rearm_level_zones(levels: list[dict], bar: dict) -> None:
    high = float(bar["high"])
    low = float(bar["low"])
    for level in levels:
        if not level.get("active", True) or not level.get("engaged", False):
            continue
        rearm_distance = float(level.get("half_width", 0.0)) * 0.25
        if level["side"] == "support" and low > float(level["high"]) + rearm_distance:
            level["engaged"] = False
        elif level["side"] == "resistance" and high < float(level["low"]) - rearm_distance:
            level["engaged"] = False


def apply_level_break_transition(
    level: dict,
    confirmation_key: str,
    signal_time: int,
    next_time: int,
    max_role_flips: int,
) -> None:
    if confirmation_key not in ("breakdown", "breakout"):
        level["touch_count"] = int(level.get("touch_count", 0)) + 1
        level["engaged"] = True
        if confirmation_key in ("wick", "falsebreak", "closeback"):
            level["reaction_count"] = int(level.get("reaction_count", 0)) + 1
        return

    level["active"] = False
    if int(level.get("role_flips", 0)) >= max_role_flips:
        return

    level["side"] = "resistance" if level["side"] == "support" else "support"
    level["role_key"] = "flipped"
    level["role_flips"] = int(level.get("role_flips", 0)) + 1
    level["touch_count"] = 0
    level["reaction_count"] = 0
    level["engaged"] = False
    level["next_active_time"] = max(signal_time + 1, next_time)
    level["last_evidence_time"] = signal_time
    level["active"] = True


def level_trade_events(
    bars: list[dict],
    timeframe: str,
    settings: dict,
    horizon_values: list[int] | None = None,
    latest_signal_only: bool = False,
) -> tuple[list[dict], str, int]:
    entry_bars = normalize_bars(sorted(bars, key=lambda item: item["time"]))
    if len(entry_bars) < 50:
        return [], level_timeframe_for(timeframe, settings), 0

    level_tf = level_timeframe_for(timeframe, settings)
    level_bars = aggregate_bars_to_timeframe(entry_bars, level_tf)
    pivots = build_confirmed_level_pivots(level_bars, level_tf, settings)
    if not pivots:
        return [], level_tf, 0

    tf_minutes = TF_MINUTES.get(timeframe, 60)
    if horizon_values is None:
        min_horizon = int(settings.get("local_horizon_min_bars", settings.get("local_horizon_bars", 3)))
        max_horizon = int(settings.get("local_horizon_max_bars", settings.get("local_horizon_bars", min_horizon)))
        horizon_values = list(range(min_horizon, max_horizon + 1))
    horizon_values = [max(1, int(value)) for value in horizon_values]
    max_horizon = max(horizon_values) if horizon_values else 1
    zone_mult = float(settings.get("level_zone_atr_mult", 0.25))
    cluster_mult = float(settings.get("level_cluster_atr_mult", 0.35))
    feature_suffix = level_feature_suffix(zone_mult, cluster_mult)
    level_tf_minutes = TF_MINUTES.get(level_tf, 60)
    max_age_ms = int(settings.get("level_max_age_bars", 2000)) * level_tf_minutes * 60 * 1000
    max_role_flips = int(settings.get("level_max_role_flips", 1))
    pivots.sort(key=lambda item: int(item["available_time"]))
    zones: list[dict] = []
    pivot_index = 0
    next_zone_id = 1

    events: list[dict] = []
    last_signal_idx = len(entry_bars) - 2 if latest_signal_only else len(entry_bars) - max_horizon - 1
    if last_signal_idx < 0:
        return [], level_tf, 0

    for signal_idx in range(0, last_signal_idx + 1):
        signal_bar = entry_bars[signal_idx]
        signal_time = int(signal_bar["time"])
        rearm_level_zones(zones, signal_bar)
        oldest_allowed = signal_time - max_age_ms
        for zone in zones:
            if zone.get("active", True) and int(zone.get("last_evidence_time", 0)) < oldest_allowed:
                zone["active"] = False
        while pivot_index < len(pivots) and int(pivots[pivot_index]["available_time"]) <= signal_time:
            next_zone_id = merge_level_pivot(zones, pivots[pivot_index], cluster_mult, next_zone_id)
            pivot_index += 1

        selected_levels = [
            (side, side_label, select_touched_level(zones, side, signal_bar, signal_time))
            for side, side_label in (
                ("support", "поддержка"),
                ("resistance", "сопротивление"),
            )
        ]

        for side, side_label, level in selected_levels:
            if level is None:
                continue
            confirmation = classify_level_confirmation(signal_bar, level)
            if confirmation is None:
                continue
            confirmation_key, confirmation_label, direction = confirmation
            strength_count = int(level.get("pivot_count", 1)) + int(level.get("reaction_count", 0))
            strength_key, strength_label = level_strength_bucket(strength_count)
            role_key = str(level.get("role_key", "original"))
            role_label = level_role_label(role_key)
            next_time = (
                int(entry_bars[signal_idx + 1]["time"])
                if signal_idx + 1 < len(entry_bars)
                else signal_time + tf_minutes * 60 * 1000
            )
            apply_level_break_transition(level, confirmation_key, signal_time, next_time, max_role_flips)

            entry_idx = signal_idx + 1
            if entry_idx >= len(entry_bars) or float(entry_bars[entry_idx]["open"]) <= 0.0:
                continue
            entry_day, entry_minute = bar_day_minute(entry_bars[entry_idx])
            if latest_signal_only and signal_idx != last_signal_idx:
                continue

            for horizon in horizon_values:
                exit_idx = signal_idx + horizon
                if exit_idx >= len(entry_bars):
                    if not latest_signal_only:
                        continue
                    exit_idx = entry_idx
                if tf_minutes < 1440 and not is_liquid_window(entry_minute, max(tf_minutes, horizon * tf_minutes)):
                    continue
                if latest_signal_only:
                    future_return = 0.0
                else:
                    future_return = (float(entry_bars[exit_idx]["close"]) - float(entry_bars[entry_idx]["open"])) / float(entry_bars[entry_idx]["open"])
                for variant_strength_key, variant_strength_label in (
                    (strength_key, strength_label),
                    ("all", level_strength_label("all")),
                ):
                    pattern_key = f"level2:{level_tf}:{side}:{confirmation_key}:{variant_strength_key}:{role_key}"
                    events.append(
                        {
                            "candidate_key": (pattern_key, horizon, feature_suffix),
                            "pattern_key": pattern_key,
                            "feature_suffix": feature_suffix,
                            "horizon": horizon,
                            "direction": direction,
                            "side_label": side_label,
                            "confirmation_label": confirmation_label,
                            "strength_label": variant_strength_label,
                            "role_label": role_label,
                            "zone_label": f"{level_tf} кластер {zone_mult:.2f} ATR24, объединение {cluster_mult:.2f} ATR24",
                            "zone_id": int(level["zone_id"]),
                            "entry_idx": entry_idx,
                            "exit_idx": exit_idx,
                            "entry_day": entry_day,
                            "future_return": future_return,
                        }
                    )
    return events, level_tf, next_zone_id - 1


def analyze_symbol(
    symbol: str,
    source_label: str,
    timeframe: str,
    bars: list[dict],
    settings: dict,
    progress_start: float = 40.0,
    progress_end: float = 95.0,
) -> tuple[list[dict], str]:
    tf_minutes = TF_MINUTES[timeframe]
    split = float(settings["split_in_sample"])
    max_window_hours = float(settings["max_window_hours"])
    min_observations = int(settings["min_observations"])
    min_in_trades = int(settings.get("min_in_sample_trades", max(5, min_observations // 3)))
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    commission_per_trade = estimated_round_trip_cost(settings, notional)
    time_shift_ms = int(float(settings.get("time_shift_hours", 0.0)) * 3600 * 1000)

    if not bars:
        return [], f"{symbol}: нет свечей для анализа."

    day_bars: dict[str, dict[int, dict]] = defaultdict(dict)
    for bar in sorted(bars, key=lambda b: b["time"]):
        shifted_ms = int(bar["time"]) + time_shift_ms
        dt = datetime.fromtimestamp(shifted_ms / 1000, tz=timezone.utc)
        day = dt.strftime("%Y-%m-%d")
        minute = dt.hour * 60 + dt.minute
        day_bars[day][minute] = bar

    all_days = sorted(day_bars)
    days = sufficiently_complete_intraday_days(day_bars, tf_minutes)
    if len(days) < 3:
        return [], f"{symbol}: слишком мало дней для Train/Validation/Test."

    in_days, validation_days, out_days, (split_idx, validation_idx) = chronological_day_split(days, settings)

    if timeframe == "TICK" or tf_minutes in (1, 5):
        scan_step_minutes = 15
    elif tf_minutes == 2:
        scan_step_minutes = 10
    else:
        scan_step_minutes = tf_minutes
    max_steps = max(1, int(math.floor(max_window_hours * 60 / scan_step_minutes)))
    if tf_minutes >= 1440:
        max_steps = 1

    rows = []
    progress_interval = max(1, max_steps // 20)
    for duration_steps in range(1, max_steps + 1):
        if duration_steps == 1 or duration_steps == max_steps or duration_steps % progress_interval == 0:
            progress(progress_start + (progress_end - progress_start) * (duration_steps - 1) / max_steps, f"Анализ окон {symbol}: шаг {duration_steps}/{max_steps}")
        duration = duration_steps * scan_step_minutes
        if duration > 1440:
            break

        for start_min in range(0, 1440 - duration + 1, scan_step_minutes):
            if not is_liquid_window(start_min, duration):
                continue

            end_min = start_min + duration - tf_minutes
            in_returns: list[float] = []
            validation_returns: list[float] = []
            out_returns: list[float] = []
            raw_points: list[tuple[str, str, float]] = []

            for day in days:
                bars_for_day = day_bars[day]
                first_bar = bars_for_day.get(start_min)
                last_bar = bars_for_day.get(end_min)
                if first_bar is None or last_bar is None or first_bar["open"] <= 0:
                    continue

                ret = (last_bar["close"] - first_bar["open"]) / first_bar["open"]
                if day in in_days:
                    in_returns.append(ret)
                    raw_points.append((day, "IN", ret))
                elif day in validation_days:
                    validation_returns.append(ret)
                    raw_points.append((day, "VALIDATION", ret))
                elif day in out_days:
                    out_returns.append(ret)
                    raw_points.append((day, "OOS", ret))

            total_obs = len(in_returns) + len(validation_returns) + len(out_returns)
            if total_obs < min_observations or len(in_returns) < min_in_trades or not validation_returns or not out_returns:
                continue

            direction = select_train_direction(in_returns)

            in_rate, avg_move_in, avg_pnl_in, _ = calc_direction_stats(in_returns, direction, notional, commission_per_trade)
            validation_rate, _, avg_pnl_validation, _ = calc_direction_stats(validation_returns, direction, notional, commission_per_trade)
            out_rate, avg_move_out, avg_pnl_out, total_pnl_out = calc_direction_stats(out_returns, direction, notional, commission_per_trade)
            all_rate, _, _, _ = calc_direction_stats(in_returns + validation_returns + out_returns, direction, notional, commission_per_trade)
            ev_in = avg_pnl_in
            ev_oos = avg_pnl_out

            curve_points = []
            cumulative = 0.0
            for point_day, point_period, point_return in raw_points:
                directional_return, pnl = trade_pnl_usd(point_return, direction, notional, commission_per_trade)
                cumulative += pnl
                curve_points.append(
                    {
                        "date": point_day,
                        "period": point_period,
                        "return_pct": round(directional_return * 100.0, 6),
                        "pnl_usd": round(pnl, 4),
                        "cum_pnl_usd": round(cumulative, 4),
                    }
                )

            row = {
                    "symbol": symbol,
                    "source": source_label,
                    "timeframe": timeframe,
                    "window": f"{format_minutes(start_min)}-{format_minutes(start_min + duration)}",
                    "direction": direction,
                    "atr24_regime": "Любой",
                    "adx_regime": "Любой",
                    "di_bias": "Любой",
                    "candle_shape": "Любая",
                    "wick_profile": "Любой",
                    "in_rate": round(in_rate, 2),
                    "out_rate": round(out_rate, 2),
                    "all_rate": round(all_rate, 2),
                    "in_obs": len(in_returns),
                    "out_obs": len(out_returns),
                    "validation_rate": round(validation_rate, 2),
                    "ev_validation_usd": round(avg_pnl_validation, 2),
                    "validation_obs": len(validation_returns),
                    "avg_move_in_pct": round(avg_move_in, 5),
                    "avg_move_out_pct": round(avg_move_out, 5),
                    "ev_in_usd": round(ev_in, 2),
                    "ev_oos_usd": round(ev_oos, 2),
                    "avg_pnl_in_usd": round(avg_pnl_in, 2),
                    "avg_pnl_out_usd": round(avg_pnl_out, 2),
                    "total_pnl_out_usd": round(total_pnl_out, 2),
                    "_curve_points": curve_points,
                    "analysis_mode": "time_windows",
                    "pattern_key": f"time_{start_min}_{duration}",
                    "feature_suffix": "base",
                    "horizon_bars": "",
                    "start_minute": start_min,
                    "duration_minutes": duration,
                    "backtest_sl_atr": "",
                    "backtest_tp_atr": "",
                    "backtest_ev_usd": "",
                }
            row.update(reliability_fields(in_returns, validation_returns, out_returns, direction, notional, commission_per_trade))
            rows.append(row)

    progress(progress_end, f"Анализ окон готов: {symbol}")

    first_dt = datetime.fromtimestamp(bars[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    last_dt = datetime.fromtimestamp(bars[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    summary = (
        f"{symbol}: свечей {len(bars)}, полных дней {len(days)} из {len(all_days)}, "
        f"Train {days[0]}..{days[split_idx - 1]}, Validation {days[split_idx]}..{days[validation_idx - 1]}, "
        f"Test {days[validation_idx]}..{days[-1]}, период свечей {first_dt}..{last_dt}."
    )
    attach_provenance(rows, days, (split_idx, validation_idx), bars)
    return rows, summary


def analyze_weekday_time_symbol(
    symbol: str,
    source_label: str,
    timeframe: str,
    bars: list[dict],
    settings: dict,
    progress_start: float = 40.0,
    progress_end: float = 95.0,
) -> tuple[list[dict], str]:
    tf_minutes = TF_MINUTES[timeframe]
    max_window_hours = float(settings["max_window_hours"])
    min_observations = int(settings["min_observations"])
    min_in_trades = int(settings.get("min_in_sample_trades", max(5, min_observations // 3)))
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    cost = estimated_round_trip_cost(settings, notional)
    weekday_labels = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]

    clean = normalize_bars(sorted(bars, key=lambda bar: bar["time"]))
    if not clean:
        return [], f"{symbol}: нет свечей для анализа по дням недели."

    day_bars: dict[str, dict[int, dict]] = defaultdict(dict)
    weekday_by_day: dict[str, int] = {}
    for bar in clean:
        dt = datetime.fromtimestamp(int(bar["time"]) / 1000.0, tz=timezone.utc)
        day = dt.date().isoformat()
        day_bars[day][dt.hour * 60 + dt.minute] = bar
        weekday_by_day[day] = dt.weekday()
    all_days = sorted(day_bars)
    days = sufficiently_complete_intraday_days(day_bars, tf_minutes)
    if len(days) < 3:
        return [], f"{symbol}: слишком мало дней для Train/Validation/Test."

    train_days, validation_days, test_days, bounds = chronological_day_split(days, settings)
    if timeframe == "TICK" or tf_minutes in (1, 5):
        scan_step_minutes = 15
    elif tf_minutes == 2:
        scan_step_minutes = 10
    else:
        scan_step_minutes = tf_minutes
    max_steps = max(1, int(math.floor(max_window_hours * 60 / scan_step_minutes)))
    if tf_minutes >= 1440:
        max_steps = 1

    active_weekdays = sorted({weekday_by_day[day] for day in days})
    weekday_days = {
        weekday: [day for day in days if weekday_by_day.get(day) == weekday]
        for weekday in active_weekdays
    }
    rows: list[dict] = []
    total_tasks = max(1, len(weekday_days) * max_steps)
    completed = 0
    for weekday, matching_days in weekday_days.items():
        for duration_steps in range(1, max_steps + 1):
            completed += 1
            if completed == 1 or completed == total_tasks or completed % max(1, total_tasks // 30) == 0:
                progress(
                    progress_start + (progress_end - progress_start) * (completed - 1) / total_tasks,
                    f"День недели {symbol}: {weekday_labels[weekday]}, шаг {duration_steps}/{max_steps}",
                )
            duration = duration_steps * scan_step_minutes
            if duration > 1440:
                break
            for start_minute in range(0, 1440 - duration + 1, scan_step_minutes):
                if not is_liquid_window(start_minute, duration):
                    continue
                end_minute = start_minute + duration - tf_minutes
                period_returns = {1: [], 2: [], 3: []}
                points: list[tuple[str, str, float]] = []
                for day in matching_days:
                    first_bar = day_bars[day].get(start_minute)
                    last_bar = day_bars[day].get(end_minute)
                    if first_bar is None or last_bar is None or float(first_bar["open"]) <= 0.0:
                        continue
                    raw_return = (float(last_bar["close"]) - float(first_bar["open"])) / float(first_bar["open"])
                    if day in train_days:
                        period_code, label = 1, "IN"
                    elif day in validation_days:
                        period_code, label = 2, "VALIDATION"
                    elif day in test_days:
                        period_code, label = 3, "OOS"
                    else:
                        continue
                    period_returns[period_code].append(raw_return)
                    points.append((day, label, raw_return))

                train_returns = period_returns[1]
                validation_returns = period_returns[2]
                test_returns = period_returns[3]
                total_obs = len(train_returns) + len(validation_returns) + len(test_returns)
                if total_obs < min_observations or len(train_returns) < min_in_trades or not validation_returns or not test_returns:
                    continue

                direction = select_train_direction(train_returns)
                train_metrics = sample_metrics(train_returns, direction, notional, cost)
                validation_metrics = sample_metrics(validation_returns, direction, notional, cost)
                test_metrics = sample_metrics(test_returns, direction, notional, cost)
                if not row_passes_display_gate({
                    "ev_in_usd": train_metrics["ev"],
                    "ev_validation_usd": validation_metrics["ev"],
                    "ev_oos_usd": test_metrics["ev"],
                    "in_obs": len(train_returns),
                    "validation_obs": len(validation_returns),
                    "out_obs": len(test_returns),
                }, settings):
                    continue

                cumulative = 0.0
                curve_points = []
                for point_day, point_period, raw_return in points:
                    directional_return, pnl = trade_pnl_usd(raw_return, direction, notional, cost)
                    cumulative += pnl
                    curve_points.append({
                        "date": point_day,
                        "period": point_period,
                        "return_pct": round(directional_return * 100.0, 6),
                        "pnl_usd": round(pnl, 4),
                        "cum_pnl_usd": round(cumulative, 4),
                    })
                row = {
                    "symbol": symbol,
                    "source": source_label,
                    "timeframe": timeframe,
                    "window": f"{weekday_labels[weekday]} {format_minutes(start_minute)}-{format_minutes(start_minute + duration)}",
                    "direction": direction,
                    "atr24_regime": "Любой",
                    "adx_regime": "Любой",
                    "di_bias": "Любой",
                    "candle_shape": "Любая",
                    "wick_profile": "Любой",
                    "in_rate": round(train_metrics["rate"], 2),
                    "out_rate": round(test_metrics["rate"], 2),
                    "all_rate": round(sample_metrics(train_returns + validation_returns + test_returns, direction, notional, cost)["rate"], 2),
                    "in_obs": len(train_returns),
                    "out_obs": len(test_returns),
                    "validation_rate": round(validation_metrics["rate"], 2),
                    "ev_validation_usd": round(validation_metrics["ev"], 2),
                    "validation_obs": len(validation_returns),
                    "avg_move_in_pct": round(calc_direction_stats(train_returns, direction, notional, cost)[1], 5),
                    "avg_move_out_pct": round(calc_direction_stats(test_returns, direction, notional, cost)[1], 5),
                    "ev_in_usd": round(train_metrics["ev"], 2),
                    "ev_oos_usd": round(test_metrics["ev"], 2),
                    "avg_pnl_in_usd": round(train_metrics["ev"], 2),
                    "avg_pnl_out_usd": round(test_metrics["ev"], 2),
                    "total_pnl_out_usd": round(test_metrics["total"], 2),
                    "_curve_points": curve_points,
                    "analysis_mode": "weekday_time_windows",
                    "pattern_key": f"weekday_time_{weekday}_{start_minute}_{duration}",
                    "feature_suffix": "base",
                    "weekday": weekday,
                    "horizon_bars": "",
                    "start_minute": start_minute,
                    "duration_minutes": duration,
                    "backtest_sl_atr": "",
                    "backtest_tp_atr": "",
                    "backtest_ev_usd": "",
                }
                row.update(reliability_fields(
                    train_returns, validation_returns, test_returns, direction, notional, cost
                ))
                rows.append(row)

    progress(progress_end, f"Анализ дней недели готов: {symbol}")
    attach_provenance(rows, days, bounds, clean)
    first_day = bar_day_minute(clean[0])[0]
    last_day = bar_day_minute(clean[-1])[0]
    summary = (
        f"{symbol}: день недели и время, свечей {len(clean)}, полных дней {len(days)} из {len(all_days)}, "
        f"Train {days[0]}..{days[bounds[0] - 1]}, Validation {days[bounds[0]]}..{days[bounds[1] - 1]}, "
        f"Test {days[bounds[1]]}..{days[-1]}, период свечей {first_day}..{last_day}."
    )
    return rows, summary


def analyze_local_symbol(
    symbol: str,
    source_label: str,
    timeframe: str,
    bars: list[dict],
    settings: dict,
    progress_start: float = 40.0,
    progress_end: float = 95.0,
) -> tuple[list[dict], str]:
    tf_minutes = TF_MINUTES[timeframe]
    split = float(settings["split_in_sample"])
    min_observations = int(settings["min_observations"])
    min_in_trades = int(settings.get("min_in_sample_trades", max(5, min_observations // 3)))
    min_bars = int(settings["local_min_bars"])
    max_bars = int(settings["local_max_bars"])
    min_horizon = int(settings.get("local_horizon_min_bars", settings.get("local_horizon_bars", 3)))
    max_horizon = int(settings.get("local_horizon_max_bars", settings.get("local_horizon_bars", min_horizon)))
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    commission_per_trade = estimated_round_trip_cost(settings, notional)

    bars = normalize_bars(sorted(bars, key=lambda b: b["time"]))
    if len(bars) < max_bars + max_horizon + 2:
        return [], f"{symbol}: мало свечей для локального N-bar анализа."

    day_by_index: list[str] = []
    minute_by_index: list[int] = []
    for bar in bars:
        day, minute = bar_day_minute(bar)
        day_by_index.append(day)
        minute_by_index.append(minute)

    days = sorted(set(day_by_index))
    if len(days) < 3:
        return [], f"{symbol}: слишком мало дней для Train/Validation/Test."

    in_days, validation_days, out_days, (split_idx, validation_idx) = chronological_day_split(days, settings)
    day_period = {day: 1 for day in in_days}
    day_period.update({day: 2 for day in validation_days})
    day_period.update({day: 3 for day in out_days})
    period_by_index = [day_period.get(day, 0) for day in day_by_index]

    open_prices = [float(bar["open"]) for bar in bars]
    close_prices = [float(bar["close"]) for bar in bars]
    win_threshold = commission_per_trade / notional if notional > 0.0 else math.inf

    progress(progress_start, f"Локальный N-bar {symbol}: подготовка признаков")
    train_bar_end = next((i for i, day in enumerate(day_by_index) if day not in in_days), len(bars))
    local_features, feature_atr_bounds = build_local_features(bars, tf_minutes, calibration_end=train_bar_end)
    variants_cache: dict[int, list[dict]] = {}
    feature_variants_by_index = []
    for feature in local_features:
        identity = id(feature)
        if identity not in variants_cache:
            variants_cache[identity] = local_feature_variants(feature)
        feature_variants_by_index.append(variants_cache[identity])

    prep_end = progress_start + (progress_end - progress_start) * 0.20
    scan_start = prep_end
    max_pattern_end = len(bars) - min_horizon - 1
    pattern_entries_by_n: dict[int, LocalPatternEntries] = {}
    thresholds_by_n: dict[int, tuple[float, float, float]] = {}
    prices = (np.asarray(open_prices), np.array([float(b["high"]) for b in bars]),
              np.array([float(b["low"]) for b in bars]), np.asarray(close_prices))
    n_total = max(1, max_bars - min_bars + 1)
    for n_bars in range(min_bars, max_bars + 1):
        n_index = n_bars - min_bars
        progress(
            progress_start + (prep_end - progress_start) * n_index / n_total,
            f"Локальный N-bar {symbol}: кэш паттернов N={n_bars}",
        )
        thresholds, entries = prepare_local_pattern_entries(prices, n_bars, train_bar_end, max_pattern_end)
        thresholds_by_n[n_bars] = thresholds
        pattern_entries_by_n[n_bars] = entries

    candidates: dict[tuple[str, int, str], LocalCandidateStats] = {}
    horizon_total = max(1, max_horizon - min_horizon + 1)
    progress_total = max(1, n_total * horizon_total)
    progress_index = 0
    for n_bars in range(min_bars, max_bars + 1):
        matched_entries = pattern_entries_by_n.get(n_bars, [])
        for horizon in range(min_horizon, max_horizon + 1):
            progress_index += 1
            progress(
                scan_start + (progress_end - scan_start) * (progress_index - 1) / progress_total,
                f"Локальный N-bar {symbol}: N={n_bars}, горизонт +{horizon} ({progress_index}/{progress_total})",
            )
            last_end = len(bars) - horizon - 1
            holding_minutes = max(tf_minutes, horizon * tf_minutes)
            for end_idx, matches in matched_entries:
                if end_idx > last_end:
                    break
                entry_idx = end_idx + 1
                exit_idx = end_idx + horizon
                entry_open = open_prices[entry_idx]
                if entry_open <= 0.0:
                    continue
                if tf_minutes < 1440 and not is_liquid_window(minute_by_index[entry_idx], holding_minutes):
                    continue

                period_code = period_by_index[entry_idx]
                if period_code == 0 or period_by_index[exit_idx] != period_code:
                    continue

                future_return = (close_prices[exit_idx] - entry_open) / entry_open
                feature_variants = feature_variants_by_index[end_idx]
                long_win = future_return > win_threshold
                short_win = future_return < -win_threshold
                for key, label in matches:
                    for variant in feature_variants:
                        candidate_key = (key, horizon, variant["suffix"])
                        candidate = candidates.get(candidate_key)
                        if candidate is None:
                            candidate = LocalCandidateStats(label, horizon, variant)
                            candidates[candidate_key] = candidate

                        if period_code == 1:
                            candidate.in_count += 1
                            candidate.in_sum += future_return
                            if future_return > 0.0:
                                candidate.in_long_votes += 1
                            elif future_return < 0.0:
                                candidate.in_short_votes += 1
                            if long_win:
                                candidate.in_long_wins += 1
                            if short_win:
                                candidate.in_short_wins += 1
                        elif period_code == 2:
                            candidate.validation_count += 1
                            candidate.validation_long_pnl_sum += future_return * notional - commission_per_trade
                            candidate.validation_short_pnl_sum += -future_return * notional - commission_per_trade
                            if long_win:
                                candidate.validation_long_wins += 1
                            if short_win:
                                candidate.validation_short_wins += 1
                        else:
                            candidate.out_count += 1
                            candidate.out_sum += future_return
                            if long_win:
                                candidate.out_long_wins += 1
                            if short_win:
                                candidate.out_short_wins += 1

    progress(progress_end, f"Локальный анализ готов: {symbol}")

    rows = []
    for candidate_key, candidate in candidates.items():
        total_obs = candidate.in_count + candidate.validation_count + candidate.out_count
        if total_obs < min_observations or candidate.in_count < min_in_trades or candidate.validation_count <= 0 or candidate.out_count <= 0:
            continue

        direction = select_train_direction([candidate.in_sum])

        if direction == "LONG":
            in_wins = candidate.in_long_wins
            validation_wins = candidate.validation_long_wins
            out_wins = candidate.out_long_wins
            validation_total_pnl = candidate.validation_long_pnl_sum
            avg_move_in = candidate.in_sum * 100.0 / candidate.in_count
            avg_move_out = candidate.out_sum * 100.0 / candidate.out_count
            avg_pnl_in = candidate.in_sum * notional / candidate.in_count - commission_per_trade
            avg_pnl_out = candidate.out_sum * notional / candidate.out_count - commission_per_trade
            total_pnl_out = candidate.out_sum * notional - candidate.out_count * commission_per_trade
        else:
            in_wins = candidate.in_short_wins
            validation_wins = candidate.validation_short_wins
            out_wins = candidate.out_short_wins
            validation_total_pnl = candidate.validation_short_pnl_sum
            avg_move_in = -candidate.in_sum * 100.0 / candidate.in_count
            avg_move_out = -candidate.out_sum * 100.0 / candidate.out_count
            avg_pnl_in = -candidate.in_sum * notional / candidate.in_count - commission_per_trade
            avg_pnl_out = -candidate.out_sum * notional / candidate.out_count - commission_per_trade
            total_pnl_out = -candidate.out_sum * notional - candidate.out_count * commission_per_trade

        validation_ev = validation_total_pnl / candidate.validation_count
        if not row_passes_display_gate(
            {
                "ev_in_usd": avg_pnl_in,
                "ev_validation_usd": validation_ev,
                "ev_oos_usd": avg_pnl_out,
                "in_obs": candidate.in_count,
                "validation_obs": candidate.validation_count,
                "out_obs": candidate.out_count,
            },
            settings,
        ):
            continue

        in_rate = in_wins * 100.0 / candidate.in_count
        validation_rate = validation_wins * 100.0 / candidate.validation_count
        out_rate = out_wins * 100.0 / candidate.out_count
        all_rate = (in_wins + validation_wins + out_wins) * 100.0 / total_obs
        try:
            candidate_n_bars = int(str(candidate_key[0]).rsplit("_", 1)[1])
        except (ValueError, IndexError):
            candidate_n_bars = min_bars
        impulse_threshold, squeeze_threshold, wide_threshold = thresholds_by_n.get(candidate_n_bars, (0.0, 0.0, 0.0))
        row = {
                "symbol": symbol,
                "source": source_label,
                "timeframe": timeframe,
                "window": f"{candidate.label} -> +{candidate.horizon} бар.",
                "direction": direction,
                "atr24_regime": candidate.atr24_regime,
                "adx_regime": candidate.adx_regime,
                "di_bias": candidate.di_bias,
                "candle_shape": candidate.candle_shape,
                "wick_profile": candidate.wick_profile,
                "in_rate": round(in_rate, 2),
                "out_rate": round(out_rate, 2),
                "all_rate": round(all_rate, 2),
                "in_obs": candidate.in_count,
                "out_obs": candidate.out_count,
                "validation_rate": round(validation_rate, 2),
                "ev_validation_usd": round(validation_ev, 2),
                "validation_obs": candidate.validation_count,
                "avg_move_in_pct": round(avg_move_in, 5),
                "avg_move_out_pct": round(avg_move_out, 5),
                "ev_in_usd": round(avg_pnl_in, 2),
                "ev_oos_usd": round(avg_pnl_out, 2),
                "avg_pnl_in_usd": round(avg_pnl_in, 2),
                "avg_pnl_out_usd": round(avg_pnl_out, 2),
                "total_pnl_out_usd": round(total_pnl_out, 2),
                "_candidate_key": candidate_key,
                "_ev_samples": (avg_pnl_in, validation_ev, avg_pnl_out),
                "_curve_points": [],
                "analysis_mode": "local_nbar",
                "pattern_key": candidate_key[0],
                "feature_suffix": candidate_key[2],
                "horizon_bars": candidate.horizon,
                "pattern_impulse_threshold": impulse_threshold,
                "pattern_squeeze_threshold": squeeze_threshold,
                "pattern_wide_threshold": wide_threshold,
                "feature_atr_low_bound": feature_atr_bounds[0] if feature_atr_bounds[0] is not None else "",
                "feature_atr_high_bound": feature_atr_bounds[1] if feature_atr_bounds[1] is not None else "",
                "start_minute": "",
                "duration_minutes": "",
                "backtest_sl_atr": "",
                "backtest_tp_atr": "",
                "backtest_ev_usd": "",
            }
        rows.append(row)

    rows = filter_display_rows(rows, settings)

    selected_keys = {row["_candidate_key"] for row in rows}
    if selected_keys:
        curve_indices_by_key = {key: array("I") for key in selected_keys}
        returns_by_key = {
            key: (array("d"), array("d"), array("d"))
            for key in selected_keys
        }
        for n_bars in range(min_bars, max_bars + 1):
            matched_entries = pattern_entries_by_n.get(n_bars, [])
            for horizon in range(min_horizon, max_horizon + 1):
                last_end = len(bars) - horizon - 1
                holding_minutes = max(tf_minutes, horizon * tf_minutes)
                for end_idx, matches in matched_entries:
                    if end_idx > last_end:
                        break
                    entry_idx = end_idx + 1
                    entry_open = open_prices[entry_idx]
                    if entry_open <= 0.0:
                        continue
                    if tf_minutes < 1440 and not is_liquid_window(minute_by_index[entry_idx], holding_minutes):
                        continue
                    period_code = period_by_index[entry_idx]
                    if period_code == 0 or period_by_index[end_idx + horizon] != period_code:
                        continue

                    future_return = (close_prices[end_idx + horizon] - entry_open) / entry_open
                    point_period = "IN" if period_code == 1 else ("VALIDATION" if period_code == 2 else "OOS")
                    point_day = day_by_index[entry_idx]
                    for key, _ in matches:
                        for variant in feature_variants_by_index[end_idx]:
                            candidate_key = (key, horizon, variant["suffix"])
                            if candidate_key not in selected_keys:
                                continue
                            returns_by_key[candidate_key][period_code - 1].append(future_return)
                            curve_indices_by_key[candidate_key].append(entry_idx)

        for row in rows:
            candidate_key = row["_candidate_key"]
            train_returns, validation_returns, test_returns = returns_by_key[candidate_key]
            row["all_rate"] = round(
                sample_metrics(
                    train_returns + validation_returns + test_returns,
                    row["direction"],
                    notional,
                    commission_per_trade,
                )["rate"],
                2,
            )
            row.update(
                reliability_fields(
                    train_returns,
                    validation_returns,
                    test_returns,
                    row["direction"],
                    notional,
                    commission_per_trade,
                )
            )

    rows = select_result_rows(rows, settings)
    rows_by_horizon: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        rows_by_horizon[int(row["horizon_bars"])].append(row)
    for horizon, horizon_rows in rows_by_horizon.items():
        # Related patterns often contain the same trade. Share its immutable
        # rounded values, but accumulate each candidate's equity independently.
        # Discard the lookup at each horizon so it cannot grow across the grid.
        point_cache = {}
        for row in horizon_rows:
            cumulative = 0.0
            direction = row["direction"]
            for entry_idx in curve_indices_by_key[row["_candidate_key"]]:
                cache_key = (entry_idx, direction)
                point = point_cache.get(cache_key)
                if point is None:
                    exit_idx = entry_idx + horizon - 1
                    raw = (close_prices[exit_idx] - open_prices[entry_idx]) / open_prices[entry_idx]
                    directional, pnl = trade_pnl_usd(raw, direction, notional, commission_per_trade)
                    period = "IN" if period_by_index[entry_idx] == 1 else "VALIDATION" if period_by_index[entry_idx] == 2 else "OOS"
                    point = (pnl, day_by_index[entry_idx], period, round(directional*100, 6), round(pnl, 4))
                    point_cache[cache_key] = point
                pnl, day, period, return_pct, pnl_usd = point
                cumulative += pnl
                row["_curve_points"].append({"date": day, "period": period,
                    "return_pct": return_pct, "pnl_usd": pnl_usd, "cum_pnl_usd": round(cumulative, 4)})

    first_dt = datetime.fromtimestamp(bars[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    last_dt = datetime.fromtimestamp(bars[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    summary = (
        f"{symbol}: локальный N-bar анализ, свечей {len(bars)}, дней {len(days)}, "
        f"N={min_bars}..{max_bars}, горизонт +{min_horizon}..+{max_horizon} бар., Train {days[0]}..{days[split_idx - 1]}, Validation {days[split_idx]}..{days[validation_idx - 1]}, Test {days[validation_idx]}..{days[-1]}, "
        f"период свечей {first_dt}..{last_dt}."
    )
    attach_provenance(rows, days, (split_idx, validation_idx), bars)
    return rows, summary


def _pattern_previous_mean(values: np.ndarray, period: int) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) <= period:
        return result
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    result[period:] = (cumulative[period:-1] - cumulative[:-period - 1]) / period
    return result


def _pattern_previous_median(values: np.ndarray, period: int) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) <= period:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(values, period)
    result[period:] = np.median(windows[:-1], axis=1)
    return result


def _pattern_previous_extreme(values: np.ndarray, period: int, use_max: bool) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) <= period:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(values, period)
    result[period:] = (np.max if use_max else np.min)(windows[:-1], axis=1)
    return result


def pattern_search_masks(
    bars: list[dict],
    tf_minutes: int,
) -> tuple[list[dict], dict[str, dict]]:
    """Build candle, wick and volume events known completely at bar close.

    Every pattern carries its own event side.  Body patterns use the candle
    side; rejection patterns use the direction away from the dominant wick.
    A later row decides whether that side continues or reverses using Train
    only.  ATR and volume baselines are shifted one bar back so the current
    bar cannot alter its own threshold.
    """
    clean = normalize_bars(sorted(bars, key=lambda item: item["time"]))
    if not clean:
        return [], {}

    times = np.asarray([int(item["time"]) for item in clean], dtype=np.int64)
    opens = np.asarray([float(item["open"]) for item in clean], dtype=np.float64)
    highs = np.asarray([float(item["high"]) for item in clean], dtype=np.float64)
    lows = np.asarray([float(item["low"]) for item in clean], dtype=np.float64)
    closes = np.asarray([float(item["close"]) for item in clean], dtype=np.float64)
    volumes = np.asarray([float(item.get("volume", 0.0)) for item in clean], dtype=np.float64)
    previous_close = np.concatenate(([closes[0]], closes[:-1]))
    true_range = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - previous_close), np.abs(lows - previous_close)),
    )
    atr_period = 20
    atr = _pattern_previous_mean(true_range, atr_period)
    candle_range = np.maximum(0.0, highs - lows)
    body = closes - opens
    direction = np.sign(body)
    upper_wick = np.maximum(0.0, highs - np.maximum(opens, closes))
    lower_wick = np.maximum(0.0, np.minimum(opens, closes) - lows)
    upper_wick_fraction = np.divide(
        upper_wick, candle_range, out=np.full(len(clean), np.nan), where=candle_range > 0.0
    )
    lower_wick_fraction = np.divide(
        lower_wick, candle_range, out=np.full(len(clean), np.nan), where=candle_range > 0.0
    )
    close_position = np.divide(
        closes - lows, candle_range, out=np.full(len(clean), np.nan), where=candle_range > 0.0
    )
    close_location = np.where(
        direction > 0.0,
        np.divide(closes - lows, candle_range, out=np.full(len(clean), np.nan), where=candle_range > 0.0),
        np.divide(highs - closes, candle_range, out=np.full(len(clean), np.nan), where=candle_range > 0.0),
    )
    body_atr = np.divide(np.abs(body), atr, out=np.full(len(clean), np.nan), where=atr > 0.0)
    range_atr = np.divide(candle_range, atr, out=np.full(len(clean), np.nan), where=atr > 0.0)
    body_fraction = np.divide(np.abs(body), candle_range, out=np.zeros(len(clean)), where=candle_range > 0.0)
    volume_previous = np.concatenate(([np.nan], volumes[:-1]))
    volume_mean20 = _pattern_previous_mean(volumes, 20)
    volume_median20 = _pattern_previous_median(volumes, 20)

    previous_same = np.zeros(len(clean), dtype=bool)
    previous_opposite = np.zeros(len(clean), dtype=bool)
    previous_same[1:] = body[1:] * body[:-1] > 0.0
    previous_opposite[1:] = body[1:] * body[:-1] < 0.0
    prior3_same = np.zeros(len(clean), dtype=bool)
    prior3_same[3:] = (body[1:-2] * body[:-3] > 0.0) & (body[2:-1] * body[1:-2] > 0.0)
    prior3_move_atr = np.full(len(clean), np.nan, dtype=np.float64)
    prior3_move_atr[3:] = np.divide(
        direction[3:] * (closes[2:-1] - opens[:-3]),
        atr[3:],
        out=np.full(len(clean) - 3, np.nan),
        where=np.isfinite(atr[3:]) & (atr[3:] > 0.0),
    )
    prior3_raw_move_atr = np.full(len(clean), np.nan, dtype=np.float64)
    prior3_raw_move_atr[3:] = np.divide(
        closes[2:-1] - opens[:-3],
        atr[3:],
        out=np.full(len(clean) - 3, np.nan),
        where=np.isfinite(atr[3:]) & (atr[3:] > 0.0),
    )
    run3_same = np.zeros(len(clean), dtype=bool)
    run3_same[2:] = (body[2:] * body[1:-1] > 0.0) & (body[1:-1] * body[:-2] > 0.0)
    run3_move_atr = np.full(len(clean), np.nan, dtype=np.float64)
    run3_move_atr[2:] = np.divide(
        closes[2:] - opens[:-2],
        atr[2:],
        out=np.full(len(clean) - 2, np.nan),
        where=np.isfinite(atr[2:]) & (atr[2:] > 0.0),
    )
    run2_move_atr = np.full(len(clean), np.nan, dtype=np.float64)
    run2_move_atr[1:] = np.divide(
        closes[1:] - opens[:-1],
        atr[1:],
        out=np.full(len(clean) - 1, np.nan),
        where=np.isfinite(atr[1:]) & (atr[1:] > 0.0),
    )
    prior_high20 = _pattern_previous_extreme(highs, 20, True)
    prior_low20 = _pattern_previous_extreme(lows, 20, False)
    prior_high100 = _pattern_previous_extreme(highs, 100, True)
    prior_low100 = _pattern_previous_extreme(lows, 100, False)
    breakout20 = np.zeros(len(clean), dtype=bool)
    breakout20[20:] = (
        ((direction[20:] > 0.0) & (highs[20:] > prior_high20[20:]))
        | ((direction[20:] < 0.0) & (lows[20:] < prior_low20[20:]))
    )

    previous_open = np.concatenate(([np.nan], opens[:-1]))
    previous_close_body = np.concatenate(([np.nan], closes[:-1]))
    previous_body = np.concatenate(([np.nan], body[:-1]))
    previous_high = np.concatenate(([np.nan], highs[:-1]))
    previous_low = np.concatenate(([np.nan], lows[:-1]))

    range_valid = np.isfinite(atr) & (atr > 0.0) & (candle_range > 0.0)
    valid = range_valid & (direction != 0.0)
    volume_previous_ratio = np.divide(
        volumes, volume_previous, out=np.full(len(clean), np.nan), where=volume_previous > 0.0
    )
    volume_mean_ratio = np.divide(
        volumes, volume_mean20, out=np.full(len(clean), np.nan), where=volume_mean20 > 0.0
    )
    volume_median_ratio = np.divide(
        volumes, volume_median20, out=np.full(len(clean), np.nan), where=volume_median20 > 0.0
    )

    lower_dominant = lower_wick_fraction > upper_wick_fraction
    upper_dominant = upper_wick_fraction > lower_wick_fraction
    lower_edge75 = (
        range_valid
        & (range_atr >= 0.75)
        & lower_dominant
        & (lower_wick_fraction >= 0.50)
        & (close_position >= 0.75)
    )
    upper_edge25 = (
        range_valid
        & (range_atr >= 0.75)
        & upper_dominant
        & (upper_wick_fraction >= 0.50)
        & (close_position <= 0.25)
    )
    strict_lower = (
        range_valid
        & (range_atr >= 1.0)
        & (lower_wick_fraction >= 0.60)
        & (upper_wick_fraction <= 0.10)
        & (body_fraction <= 0.30)
        & (close_position >= 0.70)
    )
    strict_upper = (
        range_valid
        & (range_atr >= 1.0)
        & (upper_wick_fraction >= 0.60)
        & (lower_wick_fraction <= 0.10)
        & (body_fraction <= 0.30)
        & (close_position <= 0.30)
    )
    false_lower = (
        range_valid
        & np.isfinite(prior_low20)
        & (lows < prior_low20)
        & (closes > prior_low20)
        & (lower_wick_fraction >= 0.35)
        & (close_position >= 0.55)
        & (range_atr >= 0.75)
    )
    false_upper = (
        range_valid
        & np.isfinite(prior_high20)
        & (highs > prior_high20)
        & (closes < prior_high20)
        & (upper_wick_fraction >= 0.35)
        & (close_position <= 0.45)
        & (range_atr >= 0.75)
    )
    outside_bar = (
        valid
        & (highs > previous_high)
        & (lows < previous_low)
        & (range_atr >= 1.0)
        & (body_fraction >= 0.50)
        & (close_location >= 0.75)
    )
    bullish_engulf = (
        (body > 0.0)
        & (previous_body < 0.0)
        & (opens <= previous_close_body)
        & (closes >= previous_open)
    )
    bearish_engulf = (
        (body < 0.0)
        & (previous_body > 0.0)
        & (opens >= previous_close_body)
        & (closes <= previous_open)
    )
    engulfing = valid & (body_atr >= 0.75) & (bullish_engulf | bearish_engulf)
    high_volume_stall = (
        range_valid
        & (range_atr >= 1.0)
        & (body_fraction <= 0.25)
        & (volume_median_ratio >= 1.5)
        & (np.abs(prior3_raw_move_atr) >= 1.0)
    )
    three_bar_run = valid & run3_same & (np.abs(run3_move_atr) >= 1.0)
    entry_minutes = (((times + tf_minutes * 60 * 1000) // (60 * 1000)) % (24 * 60)).astype(np.int16)
    late_h1_run_exhaustion = (
        (tf_minutes == 60)
        & valid
        & previous_same
        & (direction * run2_move_atr >= 0.50)
        & (direction * run3_move_atr >= 1.0)
        & (close_location >= 0.95)
        & (entry_minutes == 22 * 60)
    )
    prior100_width = prior_high100 - prior_low100
    position100 = np.divide(
        closes - prior_low100,
        prior100_width,
        out=np.full(len(clean), np.nan),
        where=np.isfinite(prior100_width) & (prior100_width > 0.0),
    )
    directional_position100 = np.where(direction > 0.0, position100, 1.0 - position100)
    front_wick_fraction = np.where(direction > 0.0, upper_wick_fraction, lower_wick_fraction)
    daily_extreme_impulse = (
        (tf_minutes == 24 * 60)
        & valid
        & (range_atr >= 0.75)
        & (body_fraction >= 0.25)
        & (body_atr >= 1.50)
        & (front_wick_fraction <= 0.20)
        & (directional_position100 >= 0.80)
    )

    base = valid & (body_atr >= 1.0) & (close_location >= 0.90)
    specs = {
        "large_body_1atr": valid & (body_atr >= 1.0),
        "large_body_1atr_close80": valid & (body_atr >= 1.0) & (close_location >= 0.80),
        "large_body_1atr_close90": base,
        "large_body_1atr_close95": valid & (body_atr >= 1.0) & (close_location >= 0.95),
        "large_body_1atr_close90_volprev1.5": base & (volume_previous_ratio >= 1.5),
        "large_body_1atr_close90_volprev2": base & (volume_previous_ratio >= 2.0),
        "large_body_1atr_close90_volprev3": base & (volume_previous_ratio >= 3.0),
        "large_body_1atr_close90_volmean2": base & (volume_mean_ratio >= 2.0),
        "large_body_1atr_close90_volmedian2": base & (volume_median_ratio >= 2.0),
        "large_body_1.5atr_close90_volprev2": valid & (body_atr >= 1.5) & (close_location >= 0.90) & (volume_previous_ratio >= 2.0),
        "large_body_2atr_close90_volprev2": valid & (body_atr >= 2.0) & (close_location >= 0.90) & (volume_previous_ratio >= 2.0),
        "wide_range_1.5atr_close90_volprev2": valid & (range_atr >= 1.5) & (close_location >= 0.90) & (volume_previous_ratio >= 2.0),
        "wide_range_2atr_close90_volprev2": valid & (range_atr >= 2.0) & (close_location >= 0.90) & (volume_previous_ratio >= 2.0),
        "body75_close90_volprev2": valid & (body_atr >= 1.0) & (body_fraction >= 0.75) & (close_location >= 0.90) & (volume_previous_ratio >= 2.0),
        "close90_volprev2_and_median1.5": base & (volume_previous_ratio >= 2.0) & (volume_median_ratio >= 1.5),
        "close90_volprev2_previous_same": base & (volume_previous_ratio >= 2.0) & previous_same,
        "close90_volprev2_previous_opposite": base & (volume_previous_ratio >= 2.0) & previous_opposite,
        "close90_volprev2_prior3_same": base & (volume_previous_ratio >= 2.0) & prior3_same,
        "close90_volprev2_prior3_move1atr": base & (volume_previous_ratio >= 2.0) & (prior3_move_atr >= 1.0),
        "close90_volprev2_breakout20": base & (volume_previous_ratio >= 2.0) & breakout20,
        "close90_volprev2_not_breakout20": base & (volume_previous_ratio >= 2.0) & ~breakout20,
        "large_body_close90_after_move1atr": base & (prior3_move_atr >= 1.0),
        "large_body_close90_breakout20": base & breakout20,
        "lower_wick_close75": lower_edge75,
        "upper_wick_close25": upper_edge25,
        "rejection_wick_close75": lower_edge75 | upper_edge25,
        "pinbar_strict": strict_lower | strict_upper,
        "rejection_wick_close75_volprev1.5": (lower_edge75 | upper_edge25) & (volume_previous_ratio >= 1.5),
        "rejection_wick_close75_volprev2": (lower_edge75 | upper_edge25) & (volume_previous_ratio >= 2.0),
        "rejection_wick_close75_volprev3": (lower_edge75 | upper_edge25) & (volume_previous_ratio >= 3.0),
        "rejection_wick_close75_volmedian1.5": (lower_edge75 | upper_edge25) & (volume_median_ratio >= 1.5),
        "rejection_wick_after_move1atr": (
            (lower_edge75 & (prior3_raw_move_atr <= -1.0))
            | (upper_edge25 & (prior3_raw_move_atr >= 1.0))
        ),
        "false_breakout20_rejection": false_lower | false_upper,
        "outside_bar_close75": outside_bar,
        "engulfing_body075": engulfing,
        "high_volume_stall_after_move": high_volume_stall,
        "three_bar_run_reversal_context": three_bar_run,
        "three_bar_run_volmedian1.25": three_bar_run & (volume_median_ratio >= 1.25),
        "three_bar_run_volmedian1.5": three_bar_run & (volume_median_ratio >= 1.5),
        "three_bar_run_volmedian2": three_bar_run & (volume_median_ratio >= 2.0),
        "late_h1_run_exhaustion": late_h1_run_exhaustion,
        "daily_extreme_impulse_continuation": daily_extreme_impulse,
        "volume_prev2_only": valid & (volume_previous_ratio >= 2.0),
        "large_body_1atr_volprev2_no_close": valid & (body_atr >= 1.0) & (volume_previous_ratio >= 2.0),
    }
    rejection_sign = np.where(lower_edge75, 1.0, np.where(upper_edge25, -1.0, 0.0))
    pinbar_sign = np.where(strict_lower, 1.0, np.where(strict_upper, -1.0, 0.0))
    false_breakout_sign = np.where(false_lower, 1.0, np.where(false_upper, -1.0, 0.0))
    event_signs = {
        "lower_wick_close75": np.where(lower_edge75, 1.0, 0.0),
        "upper_wick_close25": np.where(upper_edge25, -1.0, 0.0),
        "rejection_wick_close75": rejection_sign,
        "pinbar_strict": pinbar_sign,
        "rejection_wick_close75_volprev1.5": rejection_sign,
        "rejection_wick_close75_volprev2": rejection_sign,
        "rejection_wick_close75_volprev3": rejection_sign,
        "rejection_wick_close75_volmedian1.5": rejection_sign,
        "rejection_wick_after_move1atr": rejection_sign,
        "false_breakout20_rejection": false_breakout_sign,
        "high_volume_stall_after_move": np.sign(prior3_raw_move_atr),
    }
    labels = {
        "large_body_1atr": "Большое тело ≥1 ATR",
        "large_body_1atr_close80": "Большое тело ≥1 ATR, закрытие у края ≥80%",
        "large_body_1atr_close90": "Большое тело ≥1 ATR, закрытие у края ≥90%",
        "large_body_1atr_close95": "Большое тело ≥1 ATR, закрытие у края ≥95%",
        "large_body_1atr_close90_volprev1.5": "Большое тело + край 90% + объём ≥1,5× предыдущего",
        "large_body_1atr_close90_volprev2": "Большое тело + край 90% + объём ≥2× предыдущего",
        "large_body_1atr_close90_volprev3": "Большое тело + край 90% + объём ≥3× предыдущего",
        "large_body_1atr_close90_volmean2": "Большое тело + край 90% + объём ≥2× среднего 20",
        "large_body_1atr_close90_volmedian2": "Большое тело + край 90% + объём ≥2× медианы 20",
        "large_body_1.5atr_close90_volprev2": "Тело ≥1,5 ATR + край 90% + объём ≥2× предыдущего",
        "large_body_2atr_close90_volprev2": "Тело ≥2 ATR + край 90% + объём ≥2× предыдущего",
        "wide_range_1.5atr_close90_volprev2": "Диапазон ≥1,5 ATR + край 90% + объём ≥2× предыдущего",
        "wide_range_2atr_close90_volprev2": "Диапазон ≥2 ATR + край 90% + объём ≥2× предыдущего",
        "body75_close90_volprev2": "Тело ≥75% диапазона + край 90% + объём ≥2× предыдущего",
        "close90_volprev2_and_median1.5": "Край 90% + объём ≥2× предыдущего и ≥1,5× медианы 20",
        "close90_volprev2_previous_same": "Край 90% + объём ≥2× предыдущего, предыдущий бар того же знака",
        "close90_volprev2_previous_opposite": "Край 90% + объём ≥2× предыдущего, предыдущий бар противоположного знака",
        "close90_volprev2_prior3_same": "Край 90% + объём ≥2× предыдущего, до него 3 бара того же знака",
        "close90_volprev2_prior3_move1atr": "Край 90% + объём ≥2× предыдущего, до него движение ≥1 ATR",
        "close90_volprev2_breakout20": "Край 90% + объём ≥2× предыдущего + пробой экстремума 20",
        "close90_volprev2_not_breakout20": "Край 90% + объём ≥2× предыдущего без пробоя экстремума 20",
        "large_body_close90_after_move1atr": "Большая свеча у края после движения того же знака ≥1 ATR",
        "large_body_close90_breakout20": "Большая свеча у края с пробоем экстремума 20",
        "lower_wick_close75": "Нижний хвост ≥50%, закрытие в верхней четверти",
        "upper_wick_close25": "Верхний хвост ≥50%, закрытие в нижней четверти",
        "rejection_wick_close75": "Доминирующий хвост ≥50%, закрытие в противоположной четверти",
        "pinbar_strict": "Строгий pin-bar: хвост ≥60%, тело ≤30%, второй хвост ≤10%",
        "rejection_wick_close75_volprev1.5": "Хвост у края + объём ≥1,5× предыдущего",
        "rejection_wick_close75_volprev2": "Хвост у края + объём ≥2× предыдущего",
        "rejection_wick_close75_volprev3": "Хвост у края + объём ≥3× предыдущего",
        "rejection_wick_close75_volmedian1.5": "Хвост у края + объём ≥1,5× медианы 20",
        "rejection_wick_after_move1atr": "Хвост после движения к нему ≥1 ATR за 3 бара",
        "false_breakout20_rejection": "Ложный пробой экстремума 20 с возвратом внутрь",
        "outside_bar_close75": "Outside bar ≥1 ATR, тело ≥50%, закрытие у края",
        "engulfing_body075": "Поглощение тела противоположной свечи, тело ≥0,75 ATR",
        "high_volume_stall_after_move": "Широкий бар с малым телом и высоким объёмом после движения",
        "three_bar_run_reversal_context": "Три бара одного знака с общим движением ≥1 ATR",
        "three_bar_run_volmedian1.25": "Три бара ≥1 ATR, объём последнего ≥1,25× медианы",
        "three_bar_run_volmedian1.5": "Три бара ≥1 ATR, объём последнего ≥1,5× медианы",
        "three_bar_run_volmedian2": "Три бара ≥1 ATR, объём последнего ≥2× медианы",
        "late_h1_run_exhaustion": "H1: серия ≥2, ход 3 баров ≥1 ATR, close 95%, вход 22:00 UTC",
        "daily_extreme_impulse_continuation": "D1: тело ≥1,5 ATR у края 100 дней, малый хвост по направлению",
        "volume_prev2_only": "Объём ≥2× предыдущего без фильтра формы",
        "large_body_1atr_volprev2_no_close": "Большое тело ≥1 ATR + объём ≥2× предыдущего без фильтра хвоста",
    }
    fixed_relations = {
        "late_h1_run_exhaustion": "REVERSAL",
        "daily_extreme_impulse_continuation": "CONTINUATION",
    }
    fixed_horizons = {
        "late_h1_run_exhaustion": 1,
        "daily_extreme_impulse_continuation": 2,
    }
    return clean, {
        key: {
            "mask": mask,
            "label": labels.get(key, key),
            "event_sign": event_signs.get(key, direction),
            "fixed_relation": fixed_relations.get(key, ""),
            "fixed_horizon": fixed_horizons.get(key, 0),
        }
        for key, mask in specs.items()
    }


def flag_pattern_masks(bars: list[dict], tf_minutes: int) -> tuple[list[dict], dict]:
    clean = normalize_bars(sorted(bars, key=lambda item: item["time"]))
    formations, _ = flags.detect_flags(clean, tf_minutes)
    return clean, flags.patterns_from_formations(formations, len(clean))


def analyze_flag_symbol(symbol, source_label, timeframe, bars, settings, progress_start=40.0, progress_end=95.0):
    return analyze_pattern_symbol(symbol, source_label, timeframe, bars,
                                  {**settings, "analysis_mode": "flag_patterns"}, progress_start, progress_end)


def sharp_sweep_masks(bars: list[dict], tf_minutes: int) -> tuple[list[dict], dict]:
    clean = normalize_bars(sorted(bars, key=lambda item: item["time"]))
    events, _ = sweeps.detect_sweeps(clean, tf_minutes)
    return clean, sweeps.patterns_from_events(events, len(clean))


def analyze_sharp_sweep_symbol(symbol, source_label, timeframe, bars, settings, progress_start=40.0, progress_end=95.0):
    return analyze_pattern_symbol(symbol, source_label, timeframe, bars,
                                  {**settings, "analysis_mode": "sharp_sweeps"}, progress_start, progress_end)


def level_acceptance_masks(bars: list[dict], tf_minutes: int, symbol: str) -> tuple[list[dict], dict]:
    clean = normalize_bars(sorted(bars, key=lambda item: item["time"]))
    events, _ = level_acceptance.detect(clean, tf_minutes, symbol)
    return clean, level_acceptance.patterns_from_events(events, len(clean))


def analyze_level_acceptance_symbol(symbol, source_label, timeframe, bars, settings, progress_start=40.0, progress_end=95.0):
    return analyze_pattern_symbol(symbol, source_label, timeframe, bars,
                                  {**settings, "analysis_mode": "level_acceptance"}, progress_start, progress_end)


def context_pattern_masks(bars, tf_minutes):
    clean = normalize_bars(bars)
    events = context_patterns.detect(clean, tf_minutes)
    return clean, context_patterns.patterns_from_events(events, len(clean))


def analyze_context_symbol(symbol, source_label, timeframe, bars, settings, progress_start=40., progress_end=95.):
    return analyze_pattern_symbol(symbol, source_label, timeframe, bars,
                                  {**settings, "analysis_mode": "context_patterns"}, progress_start, progress_end)


def analyze_ev_symbol(symbol, source_label, timeframe, bars, settings, progress_start=40., progress_end=95.):
    return analyze_pattern_symbol(symbol, source_label, timeframe, bars,
                                  {**settings, "analysis_mode": "ev_patterns"}, progress_start, progress_end)


def analyze_trend_reversal_symbol(symbol, source_label, timeframe, bars, settings, progress_start=40., progress_end=95.):
    if timeframe != "H1":
        return [], f"{symbol}: развороты после тренда v1 поддерживают H1; выбран {timeframe}."
    return analyze_pattern_symbol(symbol, source_label, timeframe, bars,
                                  {**settings, "analysis_mode": "trend_reversal"}, progress_start, progress_end)


def analyze_mtf_reversal_symbol(symbol, source_label, timeframe, bars, settings, progress_start=40., progress_end=95.):
    if timeframe != "M15":
        return [], f"{symbol}: для сравнения H1/M15 выберите M15; H1 и H4 строятся из полных M15-свечей."
    return analyze_pattern_symbol(symbol, source_label, timeframe, bars,
                                  {**settings, "analysis_mode": "mtf_reversal"}, progress_start, progress_end)


def analyze_trend_following_symbol(symbol, source_label, timeframe, bars, settings,
                                  progress_start=40.0, progress_end=95.0):
    return analyze_pattern_symbol(symbol, source_label, timeframe, bars,
                                  {**settings, "analysis_mode": "trend_following"}, progress_start, progress_end)


def analyze_pattern_symbol(
    symbol: str,
    source_label: str,
    timeframe: str,
    bars: list[dict],
    settings: dict,
    progress_start: float = 40.0,
    progress_end: float = 95.0,
) -> tuple[list[dict], str]:
    """Find directional patterns without selecting SL/TP parameters."""
    mode = str(settings.get("analysis_mode", "")).lower()
    is_flags = mode == "flag_patterns"
    is_sweeps = mode == "sharp_sweeps"
    is_level_acceptance = mode == "level_acceptance"
    is_context = mode == "context_patterns"
    is_ev = mode == "ev_patterns"
    is_trend_reversal = mode == "trend_reversal"
    is_mtf = mode == "mtf_reversal"
    is_trend_following = mode == "trend_following"
    is_catalog = is_flags or is_sweeps or is_level_acceptance or is_context or is_ev or is_trend_reversal or is_mtf or is_trend_following
    mode_label = "Возврат/принятие уровня v2" if is_level_acceptance else "Резкие выносы v1" if is_sweeps else "Флаги v1" if is_flags else "поиск паттернов"
    if is_context:
        mode_label = "Касания и сжатие v1"
    if is_ev:
        mode_label = "Паттерны по EV v1"
    if is_trend_following:
        mode_label = "Следование по тренду SMA20/50"
    if is_trend_reversal:
        mode_label = "Развороты после тренда H1 · исследование"
        if timeframe != "H1":
            return [], f"{symbol}: развороты после тренда v1 поддерживают только H1."
    if is_mtf:
        mode_label = "Сравнение H1/M15 и старшего тренда"
        if timeframe != "M15":
            return [], f"{symbol}: MTF-режиму нужны исходные M15; H1/H4 строятся автоматически."
    tf_minutes = TF_MINUTES[timeframe]
    min_horizon = int(settings.get("local_horizon_min_bars", settings.get("local_horizon_bars", 1)))
    max_horizon = int(settings.get("local_horizon_max_bars", settings.get("local_horizon_bars", 3)))
    min_horizon = max(1, min(100, min_horizon))
    max_horizon = max(min_horizon, min(100, max_horizon))
    min_observations = max(10, int(settings.get("min_observations", 20)))
    min_train = max(min_observations, int(settings.get("min_in_sample_trades", 30)))
    min_validation = max(10, min_observations // 2)
    min_test = max(10, min_observations // 2)
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    commission = estimated_round_trip_cost(settings, notional)
    if is_trend_following:
        clean = normalize_bars(bars)
        patterns = trend_following_patterns.patterns_from_events(trend_following_patterns.detect(clean, tf_minutes), len(clean))
    elif is_mtf:
        clean = normalize_bars(bars)
        patterns = mtf_reversal_patterns.patterns_from_events(mtf_reversal_patterns.detect(clean, tf_minutes), len(clean))
    elif is_trend_reversal:
        clean = normalize_bars(bars)
        patterns = trend_reversal_patterns.patterns_from_events(trend_reversal_patterns.detect(clean, tf_minutes), len(clean))
    elif is_ev:
        clean = normalize_bars(bars)
        patterns = ev_patterns.patterns_from_events(ev_patterns.detect(clean, tf_minutes), len(clean))
    elif is_context:
        clean, patterns = context_pattern_masks(bars, tf_minutes)
    elif is_level_acceptance:
        clean, patterns = level_acceptance_masks(bars, tf_minutes, symbol)
    else:
        provider = sharp_sweep_masks if is_sweeps else flag_pattern_masks if is_flags else pattern_search_masks
        clean, patterns = provider(bars, tf_minutes)
    if not clean:
        return [], f"{symbol}: нет свечей для поиска паттернов."

    days = sorted({bar_day_minute(bar)[0] for bar in clean})
    if len(days) < 3:
        return [], f"{symbol}: слишком мало дней для Train/Validation/Test."
    train_days, validation_days, test_days, bounds = chronological_day_split(days, settings)
    period_by_day = {day: "IN" for day in train_days}
    period_by_day.update({day: "VALIDATION" for day in validation_days})
    period_by_day.update({day: "OOS" for day in test_days})
    step_ms = tf_minutes * 60 * 1000
    event_times = np.asarray([b["time"] for b in clean], dtype=np.int64) if is_catalog else None
    rows: list[dict] = []
    pattern_items = list(patterns.items())
    total = max(1, len(pattern_items) * (max_horizon - min_horizon + 1))
    progress_index = 0

    for pattern_key, pattern in pattern_items:
        mask = pattern["mask"]
        label = pattern["label"]
        event_sign_values = pattern["event_sign"]
        for horizon in range(min_horizon, max_horizon + 1):
            progress_index += 1
            progress(
                progress_start + (progress_end - progress_start) * (progress_index - 1) / total,
                f"Поиск паттернов {symbol}: {pattern_key}, горизонт +{horizon}",
            )
            fixed_horizon = int(pattern.get("fixed_horizon", 0) or 0)
            if fixed_horizon and horizon != fixed_horizon:
                continue
            period_returns: dict[str, list[float]] = {"IN": [], "VALIDATION": [], "OOS": []}
            curve_points_by_period: dict[str, list[dict]] = {"IN": [], "VALIDATION": [], "OOS": []}
            last_exit = -1
            for end_idx in np.flatnonzero(mask):
                end_idx = int(end_idx)
                entry_idx = end_idx + 1
                exit_idx = end_idx + horizon
                if exit_idx >= len(clean):
                    continue
                if is_catalog and not flags.valid_span(event_times, end_idx, exit_idx, tf_minutes):
                    continue
                if not is_catalog and int(clean[exit_idx]["time"]) - int(clean[end_idx]["time"]) != horizon * step_ms:
                    continue
                if not local_trade_time_allowed(clean[entry_idx], tf_minutes, horizon):
                    continue
                entry_day = bar_day_minute(clean[entry_idx])[0]
                exit_day = bar_day_minute(clean[exit_idx])[0]
                period = period_by_day.get(entry_day, "")
                if not period or period != period_by_day.get(exit_day, ""):
                    continue
                # One independent observation per event window avoids counting
                # a cluster of consecutive signals as independent trades.
                if entry_idx <= last_exit:
                    continue
                last_exit = exit_idx
                entry_open = float(clean[entry_idx]["open"])
                if entry_open <= 0.0:
                    continue
                raw_return = (float(clean[exit_idx]["close"]) - entry_open) / entry_open
                event_sign = float(event_sign_values[end_idx])
                if event_sign == 0.0:
                    continue
                aligned_return = event_sign * raw_return
                period_returns[period].append(aligned_return)
                curve_points_by_period[period].append({"date": entry_day, "aligned_return": aligned_return})

            train = period_returns["IN"]
            validation = period_returns["VALIDATION"]
            test = period_returns["OOS"]
            enough_sample = len(train) >= min_train and len(validation) >= min_validation and len(test) >= min_test
            if is_catalog and not (train or validation or test):
                continue
            if not is_catalog and not enough_sample:
                continue

            behavior = str(pattern.get("fixed_relation", "")).strip().upper()
            if behavior not in ("CONTINUATION", "REVERSAL"):
                behavior = "CONTINUATION" if sum(train) >= 0.0 else "REVERSAL"
            multiplier = 1.0 if behavior == "CONTINUATION" else -1.0
            selected_train = [value * multiplier for value in train]
            selected_validation = [value * multiplier for value in validation]
            selected_test = [value * multiplier for value in test]
            train_metrics = pattern_direction_metrics(selected_train, notional, commission)
            validation_metrics = pattern_direction_metrics(selected_validation, notional, commission)
            test_metrics = pattern_direction_metrics(selected_test, notional, commission)
            train_rate = float(train_metrics["rate"])
            validation_rate = float(validation_metrics["rate"])
            test_rate = float(test_metrics["rate"])
            avg_move_in = sum(selected_train) / max(1, len(selected_train))
            avg_move_out = sum(selected_test) / max(1, len(selected_test))
            avg_pnl_in = float(train_metrics["ev"])
            avg_pnl_validation = float(validation_metrics["ev"])
            avg_pnl_out = float(test_metrics["ev"])
            total_pnl_out = float(test_metrics["total"])
            if saves_all_profitable(settings) and not row_has_positive_ev_on_all_samples({
                "_ev_samples": (avg_pnl_in, avg_pnl_validation, avg_pnl_out),
                "in_obs": len(train), "validation_obs": len(validation), "out_obs": len(test),
            }):
                continue
            combined = selected_train + selected_validation + selected_test
            all_rate = float(pattern_direction_metrics(combined, notional, commission)["rate"])
            curve_points = []
            cumulative = 0.0
            for period_name in ("IN", "VALIDATION", "OOS"):
                for point in curve_points_by_period[period_name]:
                    selected_return = point["aligned_return"] * multiplier
                    _, pnl = trade_pnl_usd(selected_return, "LONG", notional, commission)
                    cumulative += pnl
                    curve_points.append({
                        "date": point["date"],
                        "period": period_name,
                        "return_pct": round(selected_return * 100.0, 6),
                        "pnl_usd": round(pnl, 4),
                        "cum_pnl_usd": round(cumulative, 4),
                    })

            row = {
                "symbol": symbol,
                "source": source_label,
                "timeframe": timeframe,
                "window": f"{label} -> {pattern.get('trade_direction', behavior).lower()} +{horizon} бар.",
                "direction": pattern.get("trade_direction", behavior),
                "atr24_regime": "Любой",
                "adx_regime": "Любой",
                "di_bias": "Любой",
                "candle_shape": pattern.get("candle_shape", "Импульс → флаг" if is_flags else "Большая свеча"),
                "wick_profile": pattern.get("wick_profile", "Закрытие у направленного края"),
                "in_rate": round(train_rate, 2),
                "out_rate": round(test_rate, 2),
                "all_rate": round(all_rate, 2),
                "in_obs": len(train),
                "out_obs": len(test),
                "validation_rate": round(validation_rate, 2),
                "ev_validation_usd": round(avg_pnl_validation, 2),
                "validation_obs": len(validation),
                "avg_move_in_pct": round(avg_move_in * 100.0, 5),
                "avg_move_out_pct": round(avg_move_out * 100.0, 5),
                "ev_in_usd": round(avg_pnl_in, 2),
                "ev_oos_usd": round(avg_pnl_out, 2),
                "avg_pnl_in_usd": round(avg_pnl_in, 2),
                "avg_pnl_out_usd": round(avg_pnl_out, 2),
                "total_pnl_out_usd": round(total_pnl_out, 2),
                "_curve_points": curve_points,
                "analysis_mode": mode if is_catalog else "pattern_search",
                "pattern_key": pattern_key,
                "feature_suffix": mtf_reversal_patterns.VERSION + "_no_sl_tp" if is_mtf else trend_reversal_patterns.VERSION + "_no_sl_tp" if is_trend_reversal else ev_patterns.VERSION + "_no_sl_tp" if is_ev else context_patterns.VERSION + "_no_sl_tp" if is_context else level_acceptance.VERSION + "_no_sl_tp" if is_level_acceptance else sweeps.VERSION + "_no_sl_tp" if is_sweeps else "flags_v1_no_sl_tp" if is_flags else "event_study_no_sl_tp",
                "horizon_bars": horizon,
                "backtest_sl_atr": "",
                "backtest_tp_atr": "",
                "backtest_status": "manual_sl_tp",
                "backtest_strength": "research_only",
            }
            row.update(reliability_fields(
                selected_train,
                selected_validation,
                selected_test,
                "LONG",
                notional,
                commission,
                train_metrics=train_metrics,
                validation_metrics=validation_metrics,
                test_metrics=test_metrics,
            ))
            if is_trend_following:
                row["feature_suffix"] = trend_following_patterns.VERSION + "_no_sl_tp"
            if is_catalog:
                if not enough_sample:
                    row["window"] += " [мало данных]"
                elif is_context or is_level_acceptance or is_ev:
                    row["window"] += (" [нет преимущества на разработке]" if avg_pnl_in <= 0 or avg_pnl_validation <= 0
                                      else " [нужна независимая проверка]")
                # Missing observations are not a measured 0% hit rate or $0 EV.
                if not train:
                    for key in ("in_rate", "avg_move_in_pct", "ev_in_usd", "avg_pnl_in_usd"):
                        row[key] = ""
                if not validation:
                    row["validation_rate"] = row["ev_validation_usd"] = ""
                if not test:
                    for key in ("out_rate", "avg_move_out_pct", "ev_oos_usd", "avg_pnl_out_usd", "total_pnl_out_usd", "profit_factor_oos", "max_drawdown_oos_usd", "oos_win_rate_ci_low", "oos_win_rate_ci_high"):
                        row[key] = ""
            rows.append(row)

    progress(progress_end, f"Поиск паттернов готов: {symbol}")
    first_dt = datetime.fromtimestamp(clean[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    last_dt = datetime.fromtimestamp(clean[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    best = max(rows, key=result_rank_key, default=None)
    best_text = f", лучший вариант {best['pattern_key']} +{best['horizon_bars']} ({best['direction']})" if best else ""
    summary = (
        f"{symbol}: {mode_label} без SL/TP, свечей {len(clean)}, дней {len(days)}, "
        f"горизонт +{min_horizon}..+{max_horizon} бар., Train {days[bounds[0] - 1]}, "
        f"Validation {days[bounds[0]]}..{days[bounds[1] - 1]}, Test {days[bounds[1]]}..{days[-1]}, "
        f"период свечей {first_dt}..{last_dt}{best_text}."
    )
    attach_provenance(rows, days, bounds, clean)
    return rows, summary


def analyze_streak_reversal_symbol(
    symbol: str,
    source_label: str,
    timeframe: str,
    bars: list[dict],
    settings: dict,
    progress_start: float = 40.0,
    progress_end: float = 95.0,
) -> tuple[list[dict], str]:
    tf_minutes = TF_MINUTES[timeframe]
    split = float(settings["split_in_sample"])
    min_observations = int(settings["min_observations"])
    min_in_trades = int(settings.get("min_in_sample_trades", max(5, min_observations // 3)))
    min_bars = int(settings["local_min_bars"])
    max_bars = int(settings["local_max_bars"])
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    commission_per_trade = estimated_round_trip_cost(settings, notional)

    bars = normalize_bars(sorted(bars, key=lambda b: b["time"]))
    if len(bars) < max_bars + 2:
        return [], f"{symbol}: мало свечей для анализа серий свечей."

    day_by_index: list[str] = []
    minute_by_index: list[int] = []
    for bar in bars:
        day, minute = bar_day_minute(bar)
        day_by_index.append(day)
        minute_by_index.append(minute)

    days = sorted(set(day_by_index))
    if len(days) < 3:
        return [], f"{symbol}: слишком мало дней для Train/Validation/Test."

    in_days, validation_days, out_days, (split_idx, validation_idx) = chronological_day_split(days, settings)
    day_period = {day: 1 for day in in_days}
    day_period.update({day: 2 for day in validation_days})
    day_period.update({day: 3 for day in out_days})
    period_by_index = [day_period.get(day, 0) for day in day_by_index]

    open_prices = [float(bar["open"]) for bar in bars]
    close_prices = [float(bar["close"]) for bar in bars]
    atr24_values = fixed_atr_price_values(bars, 24)
    candidates: dict[tuple[str, str, str], StreakReversalStats] = {}

    n_total = max(1, max_bars - min_bars + 1)
    for n_bars in range(min_bars, max_bars + 1):
        n_index = n_bars - min_bars + 1
        progress(
            progress_start + (progress_end - progress_start) * (n_index - 1) / n_total,
            f"Серии свечей {symbol}: N={n_bars} ({n_index}/{n_total})",
        )
        last_end = len(bars) - 2
        for end_idx in range(n_bars - 1, last_end + 1):
            match = streak_reversal_match(bars, end_idx, n_bars)
            if match is None:
                continue

            signal_key, label, streak_side = match
            entry_idx = end_idx + 1
            entry_open = open_prices[entry_idx]
            if entry_open <= 0.0:
                continue
            if tf_minutes < 1440 and not is_liquid_window(minute_by_index[entry_idx], tf_minutes):
                continue

            period_code = period_by_index[entry_idx]
            if period_code == 0:
                continue

            future_return = (close_prices[entry_idx] - entry_open) / entry_open
            variants = streak_atr_variants(bars, end_idx, n_bars, atr24_values)
            for feature_suffix, atr_label in variants:
                for outcome_key, outcome_label, direction in streak_outcome_specs(streak_side):
                    pattern_key = f"{signal_key}_{outcome_key}"
                    candidate_key = (pattern_key, outcome_key, feature_suffix)
                    candidate = candidates.get(candidate_key)
                    if candidate is None:
                        candidate = StreakReversalStats(label, outcome_label, n_bars + 1, direction, atr_label)
                        candidates[candidate_key] = candidate

                    directional_return, _ = trade_pnl_usd(future_return, direction, notional, commission_per_trade)
                    is_directional_bar = directional_return > 0.0
                    if period_code == 1:
                        candidate.in_returns.append(future_return)
                        candidate.in_count += 1
                        candidate.in_sum += future_return
                        if is_directional_bar:
                            candidate.in_wins += 1
                    elif period_code == 2:
                        candidate.validation_returns.append(future_return)
                    else:
                        candidate.out_returns.append(future_return)
                        candidate.out_count += 1
                        candidate.out_sum += future_return
                        if is_directional_bar:
                            candidate.out_wins += 1

    progress(progress_end, f"Анализ серий свечей готов: {symbol}")

    rows = []
    for candidate_key, candidate in candidates.items():
        total_obs = len(candidate.in_returns) + len(candidate.validation_returns) + len(candidate.out_returns)
        if total_obs < min_observations or len(candidate.in_returns) < min_in_trades or not candidate.validation_returns or not candidate.out_returns:
            continue

        if candidate.direction == "LONG":
            avg_move_in = candidate.in_sum * 100.0 / candidate.in_count
            avg_move_out = candidate.out_sum * 100.0 / candidate.out_count
            avg_pnl_in = candidate.in_sum * notional / candidate.in_count - commission_per_trade
            avg_pnl_out = candidate.out_sum * notional / candidate.out_count - commission_per_trade
            total_pnl_out = candidate.out_sum * notional - candidate.out_count * commission_per_trade
        else:
            avg_move_in = -candidate.in_sum * 100.0 / candidate.in_count
            avg_move_out = -candidate.out_sum * 100.0 / candidate.out_count
            avg_pnl_in = -candidate.in_sum * notional / candidate.in_count - commission_per_trade
            avg_pnl_out = -candidate.out_sum * notional / candidate.out_count - commission_per_trade
            total_pnl_out = -candidate.out_sum * notional - candidate.out_count * commission_per_trade

        in_rate = candidate.in_wins * 100.0 / candidate.in_count
        out_rate = candidate.out_wins * 100.0 / candidate.out_count
        all_rate = sample_metrics(candidate.in_returns + candidate.validation_returns + candidate.out_returns, candidate.direction, notional, commission_per_trade)["rate"]
        validation_stats = sample_metrics(candidate.validation_returns, candidate.direction, notional, commission_per_trade)
        reliability = reliability_fields(candidate.in_returns, candidate.validation_returns, candidate.out_returns, candidate.direction, notional, commission_per_trade)
        row = {
                "symbol": symbol,
                "source": source_label,
                "timeframe": timeframe,
                "window": f"После {candidate.label}: {candidate.next_bar_number}-я свеча, {candidate.outcome_label}",
                "direction": candidate.direction,
                "atr24_regime": candidate.atr24_regime,
                "adx_regime": "Любой",
                "di_bias": "Любой",
                "candle_shape": "Любая",
                "wick_profile": "Любой",
                "in_rate": round(in_rate, 2),
                "out_rate": round(out_rate, 2),
                "all_rate": round(all_rate, 2),
                "in_obs": candidate.in_count,
                "out_obs": candidate.out_count,
                "validation_rate": round(validation_stats["rate"], 2),
                "ev_validation_usd": round(validation_stats["ev"], 2),
                "validation_obs": validation_stats["count"],
                "avg_move_in_pct": round(avg_move_in, 5),
                "avg_move_out_pct": round(avg_move_out, 5),
                "ev_in_usd": round(avg_pnl_in, 2),
                "ev_oos_usd": round(avg_pnl_out, 2),
                "avg_pnl_in_usd": round(avg_pnl_in, 2),
                "avg_pnl_out_usd": round(avg_pnl_out, 2),
                "total_pnl_out_usd": round(total_pnl_out, 2),
                "_candidate_key": candidate_key,
                "_curve_points": [],
                "analysis_mode": "streak_reversal",
                "pattern_key": candidate_key[0],
                "feature_suffix": candidate_key[2],
                "horizon_bars": 1,
                "start_minute": "",
                "duration_minutes": "",
                "backtest_sl_atr": "",
                "backtest_tp_atr": "",
                "backtest_ev_usd": "",
            }
        row.update(reliability)
        rows.append(row)

    rows = filter_display_rows(rows, settings)
    rows = select_result_rows(rows, settings, balanced=False)

    selected_keys = {row["_candidate_key"] for row in rows}
    if selected_keys:
        curves_by_key: dict[tuple[str, str, str], list[dict]] = {key: [] for key in selected_keys}
        cumulative_by_key = {key: 0.0 for key in selected_keys}
        for n_bars in range(min_bars, max_bars + 1):
            last_end = len(bars) - 2
            for end_idx in range(n_bars - 1, last_end + 1):
                match = streak_reversal_match(bars, end_idx, n_bars)
                if match is None:
                    continue
                signal_key, _, streak_side = match
                entry_idx = end_idx + 1
                entry_open = open_prices[entry_idx]
                if entry_open <= 0.0:
                    continue
                if tf_minutes < 1440 and not is_liquid_window(minute_by_index[entry_idx], tf_minutes):
                    continue
                period_code = period_by_index[entry_idx]
                if period_code == 0:
                    continue

                future_return = (close_prices[entry_idx] - entry_open) / entry_open
                point_period = "IN" if period_code == 1 else ("VALIDATION" if period_code == 2 else "OOS")
                point_day = day_by_index[entry_idx]
                variants = streak_atr_variants(bars, end_idx, n_bars, atr24_values)
                for feature_suffix, _ in variants:
                    for outcome_key, _, _ in streak_outcome_specs(streak_side):
                        candidate_key = (f"{signal_key}_{outcome_key}", outcome_key, feature_suffix)
                        if candidate_key not in selected_keys:
                            continue
                        direction = direction_by_key[candidate_key]
                        directional_return, pnl = trade_pnl_usd(future_return, direction, notional, commission_per_trade)
                        cumulative_by_key[candidate_key] += pnl
                        curves_by_key[candidate_key].append(
                            {
                                "date": point_day,
                                "period": point_period,
                                "return_pct": round(directional_return * 100.0, 6),
                                "pnl_usd": round(pnl, 4),
                                "cum_pnl_usd": round(cumulative_by_key[candidate_key], 4),
                            }
                        )

        for row in rows:
            row["_curve_points"] = curves_by_key.get(row["_candidate_key"], [])

    first_dt = datetime.fromtimestamp(bars[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    last_dt = datetime.fromtimestamp(bars[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    summary = (
        f"{symbol}: анализ серий свечей без look-forward, свечей {len(bars)}, дней {len(days)}, "
        f"N={min_bars}..{max_bars}, результат = следующая свеча, ATR24 = 24 бара выбранного ТФ, "
        f"Train {days[0]}..{days[split_idx - 1]}, Validation {days[split_idx]}..{days[validation_idx - 1]}, Test {days[validation_idx]}..{days[-1]}, "
        f"период свечей {first_dt}..{last_dt}."
    )
    attach_provenance(rows, days, (split_idx, validation_idx), bars)
    return rows, summary


def analyze_level_symbol(
    symbol: str,
    source_label: str,
    timeframe: str,
    bars: list[dict],
    settings: dict,
    progress_start: float = 40.0,
    progress_end: float = 95.0,
) -> tuple[list[dict], str]:
    split = float(settings["split_in_sample"])
    min_observations = int(settings["min_observations"])
    min_in_trades = int(settings.get("min_in_sample_trades", max(5, min_observations // 3)))
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    commission_per_trade = estimated_round_trip_cost(settings, notional)

    bars = normalize_bars(sorted(bars, key=lambda b: b["time"]))
    if len(bars) < 80:
        return [], f"{symbol}: мало свечей для уровневого анализа."

    day_by_index: list[str] = []
    for bar in bars:
        day, _ = bar_day_minute(bar)
        day_by_index.append(day)

    days = sorted(set(day_by_index))
    if len(days) < 3:
        return [], f"{symbol}: слишком мало дней для Train/Validation/Test."

    in_days, validation_days, out_days, (split_idx, validation_idx) = chronological_day_split(days, settings)

    progress(progress_start, f"Уровневый анализ {symbol}: построение уровней")
    events, level_tf, level_count = level_trade_events(bars, timeframe, settings)
    progress(progress_end, f"Уровневый анализ готов: {symbol}")
    if not events:
        return [], f"{symbol}: уровневый анализ, уровней {level_count}, сигналов не найдено."

    stats: dict[tuple[str, int, str], dict] = {}
    ordered_events: list[dict] = []
    for event in events:
        entry_day = str(event["entry_day"])
        exit_idx = int(event.get("exit_idx", -1))
        if exit_idx < 0 or exit_idx >= len(day_by_index):
            continue
        exit_day = day_by_index[exit_idx]
        if entry_day in in_days:
            period_code = 1
            period_label = "IN"
            if exit_day not in in_days:
                continue
        elif entry_day in validation_days:
            period_code = 2
            period_label = "VALIDATION"
            if exit_day not in validation_days:
                continue
        elif entry_day in out_days:
            period_code = 3
            period_label = "OOS"
            if exit_day not in out_days:
                continue
        else:
            continue

        direction = str(event["direction"])
        directional_return, pnl = trade_pnl_usd(float(event["future_return"]), direction, notional, commission_per_trade)
        key = event["candidate_key"]
        item = stats.get(key)
        if item is None:
            item = {
                "direction": direction,
                "side_label": event["side_label"],
                "confirmation_label": event["confirmation_label"],
                "strength_label": event["strength_label"],
                "role_label": event["role_label"],
                "zone_label": event["zone_label"],
                "horizon": int(event["horizon"]),
                "in_count": 0,
                "out_count": 0,
                "in_sum": 0.0,
                "out_sum": 0.0,
                "in_wins": 0,
                "out_wins": 0,
                "in_returns": [],
                "validation_returns": [],
                "out_returns": [],
            }
            stats[key] = item

        if period_code == 1:
            item["in_returns"].append(float(event["future_return"]))
            item["in_count"] += 1
            item["in_sum"] += float(event["future_return"])
            if pnl > 0.0:
                item["in_wins"] += 1
        elif period_code == 2:
            item["validation_returns"].append(float(event["future_return"]))
        else:
            item["out_returns"].append(float(event["future_return"]))
            item["out_count"] += 1
            item["out_sum"] += float(event["future_return"])
            if pnl > 0.0:
                item["out_wins"] += 1

        enriched = dict(event)
        enriched["period_label"] = period_label
        enriched["directional_return"] = directional_return
        enriched["pnl"] = pnl
        ordered_events.append(enriched)

    rows = []
    for key, item in stats.items():
        in_count = int(item["in_count"])
        out_count = int(item["out_count"])
        total_obs = len(item["in_returns"]) + len(item["validation_returns"]) + len(item["out_returns"])
        if total_obs < min_observations or len(item["in_returns"]) < min_in_trades or not item["validation_returns"] or not item["out_returns"]:
            continue

        direction = str(item["direction"])
        if direction == "LONG":
            avg_move_in = item["in_sum"] * 100.0 / in_count
            avg_move_out = item["out_sum"] * 100.0 / out_count
            avg_pnl_in = item["in_sum"] * notional / in_count - commission_per_trade
            avg_pnl_out = item["out_sum"] * notional / out_count - commission_per_trade
            total_pnl_out = item["out_sum"] * notional - out_count * commission_per_trade
        else:
            avg_move_in = -item["in_sum"] * 100.0 / in_count
            avg_move_out = -item["out_sum"] * 100.0 / out_count
            avg_pnl_in = -item["in_sum"] * notional / in_count - commission_per_trade
            avg_pnl_out = -item["out_sum"] * notional / out_count - commission_per_trade
            total_pnl_out = -item["out_sum"] * notional - out_count * commission_per_trade

        in_rate = item["in_wins"] * 100.0 / in_count
        out_rate = item["out_wins"] * 100.0 / out_count
        all_rate = sample_metrics(item["in_returns"] + item["validation_returns"] + item["out_returns"], direction, notional, commission_per_trade)["rate"]
        validation_stats = sample_metrics(item["validation_returns"], direction, notional, commission_per_trade)
        reliability = reliability_fields(item["in_returns"], item["validation_returns"], item["out_returns"], direction, notional, commission_per_trade)
        pattern_key, horizon, feature_suffix = key
        row = {
                "symbol": symbol,
                "source": source_label,
                "timeframe": timeframe,
                "window": f"{level_tf} {item['side_label']}: {item['confirmation_label']}, {item['strength_label']}, {item['role_label']} -> +{horizon} бар.",
                "direction": direction,
                "atr24_regime": item["zone_label"],
                "adx_regime": item["strength_label"],
                "di_bias": item["side_label"],
                "candle_shape": item["confirmation_label"],
                "wick_profile": "зона уровня",
                "in_rate": round(in_rate, 2),
                "out_rate": round(out_rate, 2),
                "all_rate": round(all_rate, 2),
                "in_obs": in_count,
                "out_obs": out_count,
                "validation_rate": round(validation_stats["rate"], 2),
                "ev_validation_usd": round(validation_stats["ev"], 2),
                "validation_obs": validation_stats["count"],
                "avg_move_in_pct": round(avg_move_in, 5),
                "avg_move_out_pct": round(avg_move_out, 5),
                "ev_in_usd": round(avg_pnl_in, 2),
                "ev_oos_usd": round(avg_pnl_out, 2),
                "avg_pnl_in_usd": round(avg_pnl_in, 2),
                "avg_pnl_out_usd": round(avg_pnl_out, 2),
                "total_pnl_out_usd": round(total_pnl_out, 2),
                "_candidate_key": key,
                "_curve_points": [],
                "analysis_mode": "level_structure",
                "pattern_key": pattern_key,
                "feature_suffix": feature_suffix,
                "horizon_bars": horizon,
                "start_minute": "",
                "duration_minutes": "",
                "backtest_sl_atr": "",
                "backtest_tp_atr": "",
                "backtest_ev_usd": "",
            }
        row.update(reliability)
        rows.append(row)

    rows = filter_display_rows(rows, settings)
    rows = select_result_rows(rows, settings, balanced=False)

    selected_keys = {row["_candidate_key"] for row in rows}
    if selected_keys:
        curves_by_key: dict[tuple[str, int, str], list[dict]] = {key: [] for key in selected_keys}
        cumulative_by_key = {key: 0.0 for key in selected_keys}
        for event in ordered_events:
            key = event["candidate_key"]
            if key not in selected_keys:
                continue
            cumulative_by_key[key] += float(event["pnl"])
            curves_by_key[key].append(
                {
                    "date": event["entry_day"],
                    "period": event["period_label"],
                    "return_pct": round(float(event["directional_return"]) * 100.0, 6),
                    "pnl_usd": round(float(event["pnl"]), 4),
                    "cum_pnl_usd": round(cumulative_by_key[key], 4),
                }
            )
        for row in rows:
            row["_curve_points"] = curves_by_key.get(row["_candidate_key"], [])

    first_dt = datetime.fromtimestamp(bars[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    last_dt = datetime.fromtimestamp(bars[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    summary = (
        f"{symbol}: структурный уровневый анализ v2, вход {timeframe}, уровни {level_tf}, кластеров {level_count}, "
        f"сигналов {len(events)}, Train {days[0]}..{days[split_idx - 1]}, Validation {days[split_idx]}..{days[validation_idx - 1]}, Test {days[validation_idx]}..{days[-1]}, "
        f"период свечей {first_dt}..{last_dt}."
    )
    attach_provenance(rows, days, (split_idx, validation_idx), bars)
    return rows, summary


def cross_asset_candidate_trades(
    candidate: dict,
    target_bars: list[dict],
    leader_bars: list[dict],
    settings: dict,
    leader_atr_values: list[float | None] | np.ndarray | None = None,
    target_arrays: dict[str, np.ndarray] | None = None,
    leader_arrays: dict[str, np.ndarray] | None = None,
) -> list[tuple[int, int]]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "M5")).upper()
    tf_minutes = TF_MINUTES.get(timeframe, 5)
    step_ms = tf_minutes * 60 * 1000
    lookback = max(1, int(float(candidate.get("leader_lookback_bars") or 1)))
    delay = max(0, int(float(candidate.get("lead_lag_delay_bars") or 0)))
    horizon = max(1, int(float(candidate.get("horizon_bars") or 1)))
    threshold = max(0.0, float(candidate.get("leader_threshold_atr") or 0.5))
    direction = str(candidate.get("direction", "LONG")).upper()

    if target_arrays is None or leader_arrays is None:
        target_bars = normalize_bars(sorted(target_bars, key=lambda item: item["time"]))
        leader_bars = normalize_bars(sorted(leader_bars, key=lambda item: item["time"]))
        target_arrays = {
            "time": np.asarray([int(bar["time"]) for bar in target_bars], dtype=np.int64),
        }
        leader_arrays = {
            "time": np.asarray([int(bar["time"]) for bar in leader_bars], dtype=np.int64),
            "open": np.asarray([float(bar["open"]) for bar in leader_bars], dtype=np.float64),
            "close": np.asarray([float(bar["close"]) for bar in leader_bars], dtype=np.float64),
        }
    target_times = target_arrays["time"]
    leader_times = leader_arrays["time"]
    leader_open = leader_arrays["open"]
    leader_close = leader_arrays["close"]
    if len(target_times) < horizon or len(leader_times) < lookback + delay + 1:
        return []
    atr_source = leader_atr_values if leader_atr_values is not None else fixed_atr_price_values(leader_bars, 24)
    leader_atr = np.asarray([
        float(value) if value is not None and value > 0.0 else np.nan
        for value in atr_source
    ], dtype=np.float64)

    end_idx = np.arange(lookback - 1, len(leader_bars), dtype=np.int64)
    start_idx = end_idx - lookback + 1
    end_times = leader_times[end_idx]
    move_atr = (leader_close[end_idx] - leader_open[start_idx]) / leader_atr[end_idx]
    valid = (end_times - leader_times[start_idx] == (lookback - 1) * step_ms) & np.isfinite(move_atr)
    direction_mask = move_atr >= threshold if direction == "LONG" else move_atr <= -threshold
    valid &= direction_mask
    if tf_minutes < 1440:
        start_minutes = (leader_times[start_idx] // 60000) % 1440
        valid &= (start_minutes >= LIQUID_START_MINUTE) & (
            start_minutes + lookback * tf_minutes <= LIQUID_END_MINUTE
        )

    entry_times = end_times + (delay + 1) * step_ms
    exit_times = entry_times + (horizon - 1) * step_ms
    entry_pos = np.searchsorted(target_times, entry_times)
    exit_pos = np.searchsorted(target_times, exit_times)
    entry_safe = np.minimum(entry_pos, len(target_times) - 1)
    exit_safe = np.minimum(exit_pos, len(target_times) - 1)
    valid &= (entry_pos < len(target_times)) & (target_times[entry_safe] == entry_times)
    valid &= (exit_pos < len(target_times)) & (target_times[exit_safe] == exit_times)
    valid &= exit_safe - entry_safe == horizon - 1
    if tf_minutes < 1440:
        entry_minutes = (entry_times // 60000) % 1440
        valid &= (entry_minutes >= LIQUID_START_MINUTE) & (
            entry_minutes + horizon * tf_minutes <= LIQUID_END_MINUTE
        )
    return [
        (int(entry), int(exit))
        for entry, exit in zip(entry_safe[valid], exit_safe[valid])
    ]


def analyze_cross_asset_pair(
    source_name: str,
    timeframe: str,
    target_symbol: str,
    leader_symbol: str,
    target_bars: list[dict],
    leader_bars: list[dict],
    target_arrays: dict[str, np.ndarray],
    leader_arrays: dict[str, np.ndarray],
    leader_atr: np.ndarray,
    period_by_index: np.ndarray,
    days: list[str],
    bounds: tuple[int, int],
    settings: dict,
) -> list[dict]:
    tf_minutes = TF_MINUTES[timeframe]
    step_ms = tf_minutes * 60 * 1000
    target_times = target_arrays["time"]
    target_open = target_arrays["open"]
    target_close = target_arrays["close"]
    leader_times = leader_arrays["time"]
    leader_open = leader_arrays["open"]
    leader_close = leader_arrays["close"]
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    cost = estimated_round_trip_cost(settings, notional)
    min_observations = int(settings["min_observations"])
    min_in_trades = int(settings.get("min_in_sample_trades", 30))
    rows: list[dict] = []

    lookback_values = range(
        int(settings["cross_leader_lookback_min_bars"]),
        int(settings["cross_leader_lookback_max_bars"]) + 1,
    )
    delay_values = range(int(settings["cross_delay_min_bars"]), int(settings["cross_delay_max_bars"]) + 1)
    horizon_values = range(
        int(settings.get("local_horizon_min_bars", 1)),
        int(settings.get("local_horizon_max_bars", 3)) + 1,
    )
    thresholds = [float(value) for value in settings["cross_thresholds_atr"]]

    for lookback in lookback_values:
        if len(leader_bars) < lookback:
            continue
        end_idx = np.arange(lookback - 1, len(leader_bars), dtype=np.int64)
        start_idx = end_idx - lookback + 1
        end_times = leader_times[end_idx]
        move_atr = (leader_close[end_idx] - leader_open[start_idx]) / leader_atr[end_idx]
        leader_valid = (end_times - leader_times[start_idx] == (lookback - 1) * step_ms) & np.isfinite(move_atr)
        if tf_minutes < 1440:
            start_minutes = (leader_times[start_idx] // 60000) % 1440
            leader_valid &= (start_minutes >= LIQUID_START_MINUTE) & (
                start_minutes + lookback * tf_minutes <= LIQUID_END_MINUTE
            )

        for delay in delay_values:
            entry_times = end_times + (delay + 1) * step_ms
            entry_pos = np.searchsorted(target_times, entry_times)
            entry_safe = np.minimum(entry_pos, len(target_times) - 1)
            exact_entry = (entry_pos < len(target_times)) & (target_times[entry_safe] == entry_times)
            entry_period = period_by_index[entry_safe]
            if tf_minutes < 1440:
                entry_minutes = (entry_times // 60000) % 1440
                liquid_entry = entry_minutes >= LIQUID_START_MINUTE
            else:
                entry_minutes = np.zeros_like(entry_times)
                liquid_entry = np.ones_like(exact_entry)

            for horizon in horizon_values:
                exit_times = entry_times + (horizon - 1) * step_ms
                exit_pos = np.searchsorted(target_times, exit_times)
                exit_safe = np.minimum(exit_pos, len(target_times) - 1)
                exact_exit = (exit_pos < len(target_times)) & (target_times[exit_safe] == exit_times)
                valid = leader_valid & exact_entry & exact_exit & (exit_safe - entry_safe == horizon - 1)
                valid &= (entry_period > 0) & (entry_period == period_by_index[exit_safe]) & (target_open[entry_safe] > 0.0)
                if tf_minutes < 1440:
                    valid &= liquid_entry & (entry_minutes + horizon * tf_minutes <= LIQUID_END_MINUTE)
                valid_indices = np.flatnonzero(valid)
                if not len(valid_indices):
                    continue

                valid_move = move_atr[valid_indices]
                valid_period = entry_period[valid_indices]
                valid_returns = (
                    target_close[exit_safe[valid_indices]] - target_open[entry_safe[valid_indices]]
                ) / target_open[entry_safe[valid_indices]]

                for direction, signed_move, side_label in (
                    ("LONG", valid_move, "рост"),
                    ("SHORT", -valid_move, "падение"),
                ):
                    direction_multiplier = 1.0 if direction == "LONG" else -1.0
                    for threshold in thresholds:
                        event = signed_move >= threshold
                        if not np.any(event):
                            continue
                        event_returns = valid_returns[event]
                        event_period = valid_period[event]
                        train_returns = event_returns[event_period == 1]
                        validation_returns = event_returns[event_period == 2]
                        test_returns = event_returns[event_period == 3]
                        total_obs = len(train_returns) + len(validation_returns) + len(test_returns)
                        if total_obs < min_observations or len(train_returns) < min_in_trades or not len(validation_returns) or not len(test_returns):
                            continue

                        train_pnl = train_returns * direction_multiplier * notional - cost
                        validation_pnl = validation_returns * direction_multiplier * notional - cost
                        test_pnl = test_returns * direction_multiplier * notional - cost
                        train_ev = float(np.mean(train_pnl))
                        validation_ev = float(np.mean(validation_pnl))
                        test_ev = float(np.mean(test_pnl))
                        if not row_passes_display_gate(
                            {
                                "ev_in_usd": train_ev,
                                "ev_validation_usd": validation_ev,
                                "ev_oos_usd": test_ev,
                                "in_obs": len(train_returns),
                                "validation_obs": len(validation_returns),
                                "out_obs": len(test_returns),
                            },
                            settings,
                        ):
                            continue

                        in_rate = float(np.mean(train_pnl > 0.0) * 100.0)
                        validation_rate = float(np.mean(validation_pnl > 0.0) * 100.0)
                        out_rate = float(np.mean(test_pnl > 0.0) * 100.0)
                        all_pnl = np.concatenate((train_pnl, validation_pnl, test_pnl))
                        threshold_text = f"{threshold:.2f}".rstrip("0").rstrip(".").replace(".", ",")
                        delay_text = "сразу" if delay == 0 else f"через {delay * tf_minutes} мин"
                        row = {
                            "symbol": target_symbol,
                            "source": source_label(source_name),
                            "timeframe": timeframe,
                            "window": f"{leader_symbol} {side_label} >= {threshold_text} ATR24 за {lookback} бар. -> {delay_text}, +{horizon} бар.",
                            "direction": direction,
                            "atr24_regime": f"Лидер >= {threshold_text} ATR24",
                            "adx_regime": "Любой",
                            "di_bias": "Наследование направления",
                            "candle_shape": "Любая",
                            "wick_profile": "Любой",
                            "leader_symbol": leader_symbol,
                            "leader_lookback_bars": lookback,
                            "leader_threshold_atr": threshold,
                            "lead_lag_delay_bars": delay,
                            "in_rate": round(in_rate, 2),
                            "out_rate": round(out_rate, 2),
                            "all_rate": round(float(np.mean(all_pnl > 0.0) * 100.0), 2),
                            "in_obs": len(train_returns),
                            "out_obs": len(test_returns),
                            "validation_rate": round(validation_rate, 2),
                            "ev_validation_usd": round(validation_ev, 2),
                            "validation_obs": len(validation_returns),
                            "avg_move_in_pct": round(float(np.mean(train_returns)) * direction_multiplier * 100.0, 5),
                            "avg_move_out_pct": round(float(np.mean(test_returns)) * direction_multiplier * 100.0, 5),
                            "ev_in_usd": round(train_ev, 2),
                            "ev_oos_usd": round(test_ev, 2),
                            "avg_pnl_in_usd": round(train_ev, 2),
                            "avg_pnl_out_usd": round(test_ev, 2),
                            "total_pnl_out_usd": round(float(np.sum(test_pnl)), 2),
                            "analysis_mode": "cross_asset_lead_lag",
                            "pattern_key": f"cross_{leader_symbol}_{lookback}_{direction}_{threshold:g}_{delay}",
                            "feature_suffix": "inherited_direction",
                            "horizon_bars": horizon,
                            "start_minute": "",
                            "duration_minutes": "",
                            "backtest_sl_atr": "",
                            "backtest_tp_atr": "",
                            "backtest_ev_usd": "",
                            "_curve_points": [],
                        }
                        row["_ev_samples"] = (train_ev, validation_ev, test_ev)
                        row.update(research_score.development_score(train_returns, validation_returns, direction, notional, cost))
                        row.update(split_provenance(days, bounds, target_bars))
                        rows.append(row)
    return rows


def analyze_cross_asset_symbols(
    source_name: str,
    timeframe: str,
    bars_by_symbol: dict[str, list[dict]],
    settings: dict,
    progress_start: float = 40.0,
    progress_end: float = 95.0,
) -> tuple[list[dict], list[str]]:
    tf_minutes = TF_MINUTES[timeframe]
    step_ms = tf_minutes * 60 * 1000
    lookback_values = range(
        int(settings["cross_leader_lookback_min_bars"]),
        int(settings["cross_leader_lookback_max_bars"]) + 1,
    )
    delay_values = range(int(settings["cross_delay_min_bars"]), int(settings["cross_delay_max_bars"]) + 1)
    horizon_values = range(
        int(settings.get("local_horizon_min_bars", 1)),
        int(settings.get("local_horizon_max_bars", 3)) + 1,
    )
    thresholds = [float(value) for value in settings["cross_thresholds_atr"]]
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    cost = estimated_round_trip_cost(settings, notional)
    min_observations = int(settings["min_observations"])
    min_in_trades = int(settings.get("min_in_sample_trades", 30))

    clean = {
        str(symbol).upper(): normalize_bars(sorted(bars, key=lambda item: item["time"]))
        for symbol, bars in bars_by_symbol.items()
        if bars
    }
    symbols = sorted(clean)
    if len(symbols) < 2:
        return [], ["Межрыночный анализ: нужны как минимум два инструмента с историей."]

    leader_atr_cache = {
        symbol: np.asarray([
            float(value) if value is not None and value > 0.0 else np.nan
            for value in fixed_atr_price_values(clean[symbol], 24)
        ], dtype=np.float64)
        for symbol in symbols
    }
    array_cache = {
        symbol: {
            "time": np.asarray([int(bar["time"]) for bar in clean[symbol]], dtype=np.int64),
            "open": np.asarray([float(bar["open"]) for bar in clean[symbol]], dtype=np.float64),
            "close": np.asarray([float(bar["close"]) for bar in clean[symbol]], dtype=np.float64),
        }
        for symbol in symbols
    }
    rows: list[dict] = []
    summaries: list[str] = []
    pair_total = max(1, len(symbols) * (len(symbols) - 1))
    pair_index = 0
    for target_symbol in symbols:
        target_bars = clean[target_symbol]
        target_times = array_cache[target_symbol]["time"]
        target_open = array_cache[target_symbol]["open"]
        target_close = array_cache[target_symbol]["close"]
        target_days = [bar_day_minute(bar)[0] for bar in target_bars]
        days = sorted(set(target_days))
        if len(days) < 3:
            summaries.append(f"{target_symbol}: слишком мало дней для межрыночного Train/Validation/Test.")
            continue
        train_days, validation_days, test_days, bounds = chronological_day_split(days, settings)
        period_by_index = np.asarray(
            [1 if day in train_days else (2 if day in validation_days else (3 if day in test_days else 0)) for day in target_days],
            dtype=np.int8,
        )
        target_rows: list[dict] = []
        leaders_to_scan = [symbol for symbol in symbols if symbol != target_symbol]
        pair_workers = resolve_max_workers(settings, len(leaders_to_scan))

        if pair_workers > 1:
            with ThreadPoolExecutor(max_workers=pair_workers) as executor:
                futures = {
                    executor.submit(
                        analyze_cross_asset_pair,
                        source_name,
                        timeframe,
                        target_symbol,
                        leader_symbol,
                        target_bars,
                        clean[leader_symbol],
                        array_cache[target_symbol],
                        array_cache[leader_symbol],
                        leader_atr_cache[leader_symbol],
                        period_by_index,
                        days,
                        bounds,
                        settings,
                    ): leader_symbol
                    for leader_symbol in leaders_to_scan
                }
                for future in as_completed(futures):
                    leader_symbol = futures[future]
                    pair_index += 1
                    progress(
                        progress_start + (progress_end - progress_start) * pair_index / pair_total,
                        f"Межрыночный анализ {pair_index}/{pair_total}: {leader_symbol} -> {target_symbol}",
                    )
                    target_rows.extend(future.result())
            leaders_to_scan = []

        for leader_symbol in leaders_to_scan:
            pair_index += 1
            progress(
                progress_start + (progress_end - progress_start) * (pair_index - 1) / pair_total,
                f"Межрыночный анализ {pair_index}/{pair_total}: {leader_symbol} -> {target_symbol}",
            )
            leader_bars = clean[leader_symbol]
            leader_times = array_cache[leader_symbol]["time"]
            leader_open = array_cache[leader_symbol]["open"]
            leader_close = array_cache[leader_symbol]["close"]
            leader_atr = leader_atr_cache[leader_symbol]

            for lookback in lookback_values:
                if len(leader_bars) < lookback:
                    continue
                end_idx = np.arange(lookback - 1, len(leader_bars), dtype=np.int64)
                start_idx = end_idx - lookback + 1
                end_times = leader_times[end_idx]
                continuous = end_times - leader_times[start_idx] == (lookback - 1) * step_ms
                move_atr = (leader_close[end_idx] - leader_open[start_idx]) / leader_atr[end_idx]
                leader_valid = continuous & np.isfinite(move_atr)
                if tf_minutes < 1440:
                    start_minutes = (leader_times[start_idx] // 60000) % 1440
                    leader_valid &= (start_minutes >= LIQUID_START_MINUTE) & (
                        start_minutes + lookback * tf_minutes <= LIQUID_END_MINUTE
                    )

                for delay in delay_values:
                    entry_times = end_times + (delay + 1) * step_ms
                    entry_pos = np.searchsorted(target_times, entry_times)
                    entry_safe = np.minimum(entry_pos, len(target_times) - 1)
                    exact_entry = (entry_pos < len(target_times)) & (target_times[entry_safe] == entry_times)
                    for horizon in horizon_values:
                        exit_times = entry_times + (horizon - 1) * step_ms
                        exit_pos = np.searchsorted(target_times, exit_times)
                        exit_safe = np.minimum(exit_pos, len(target_times) - 1)
                        exact_exit = (exit_pos < len(target_times)) & (target_times[exit_safe] == exit_times)
                        valid = leader_valid & exact_entry & exact_exit & (exit_safe - entry_safe == horizon - 1)
                        if tf_minutes < 1440:
                            entry_minutes = (entry_times // 60000) % 1440
                            valid &= (entry_minutes >= LIQUID_START_MINUTE) & (
                                entry_minutes + horizon * tf_minutes <= LIQUID_END_MINUTE
                            )
                        valid &= (period_by_index[entry_safe] > 0) & (
                            period_by_index[entry_safe] == period_by_index[exit_safe]
                        ) & (target_open[entry_safe] > 0.0)
                        if not np.any(valid):
                            continue
                        future_returns = (target_close[exit_safe] - target_open[entry_safe]) / target_open[entry_safe]

                        for direction, side_mask, side_label in (
                            ("LONG", move_atr > 0.0, "рост"),
                            ("SHORT", move_atr < 0.0, "падение"),
                        ):
                            direction_multiplier = 1.0 if direction == "LONG" else -1.0
                            for threshold in thresholds:
                                event_mask = valid & side_mask & (np.abs(move_atr) >= threshold)
                                if not np.any(event_mask):
                                    continue
                                train_returns = future_returns[event_mask & (period_by_index[entry_safe] == 1)]
                                validation_returns = future_returns[event_mask & (period_by_index[entry_safe] == 2)]
                                test_returns = future_returns[event_mask & (period_by_index[entry_safe] == 3)]
                                total_obs = len(train_returns) + len(validation_returns) + len(test_returns)
                                if total_obs < min_observations or len(train_returns) < min_in_trades or not len(validation_returns) or not len(test_returns):
                                    continue

                                train_pnl = train_returns * direction_multiplier * notional - cost
                                validation_pnl = validation_returns * direction_multiplier * notional - cost
                                test_pnl = test_returns * direction_multiplier * notional - cost
                                train_ev = float(np.mean(train_pnl))
                                validation_ev = float(np.mean(validation_pnl))
                                test_ev = float(np.mean(test_pnl))
                                if not row_passes_display_gate(
                                    {
                                        "ev_in_usd": train_ev,
                                        "ev_validation_usd": validation_ev,
                                        "ev_oos_usd": test_ev,
                                        "in_obs": len(train_returns),
                                        "validation_obs": len(validation_returns),
                                        "out_obs": len(test_returns),
                                    },
                                    settings,
                                ):
                                    continue

                                in_rate = float(np.mean(train_pnl > 0.0) * 100.0)
                                validation_rate = float(np.mean(validation_pnl > 0.0) * 100.0)
                                out_rate = float(np.mean(test_pnl > 0.0) * 100.0)
                                all_pnl = np.concatenate((train_pnl, validation_pnl, test_pnl))
                                all_rate = float(np.mean(all_pnl > 0.0) * 100.0)
                                avg_move_in = float(np.mean(train_returns) * direction_multiplier * 100.0)
                                avg_move_out = float(np.mean(test_returns) * direction_multiplier * 100.0)
                                total_pnl_out = float(np.sum(test_pnl))
                                delay_text = "сразу" if delay == 0 else f"через {delay * tf_minutes} мин"
                                threshold_text = f"{threshold:.2f}".rstrip("0").rstrip(".").replace(".", ",")
                                row = {
                                    "symbol": target_symbol,
                                    "source": source_label(source_name),
                                    "timeframe": timeframe,
                                    "window": (
                                        f"{leader_symbol} {side_label} >= {threshold_text} ATR24 за {lookback} бар. "
                                        f"-> {delay_text}, +{horizon} бар."
                                    ),
                                    "direction": direction,
                                    "atr24_regime": f"Лидер >= {threshold_text} ATR24",
                                    "adx_regime": "Любой",
                                    "di_bias": "Наследование направления",
                                    "candle_shape": "Любая",
                                    "wick_profile": "Любой",
                                    "leader_symbol": leader_symbol,
                                    "leader_lookback_bars": lookback,
                                    "leader_threshold_atr": threshold,
                                    "lead_lag_delay_bars": delay,
                                    "in_rate": round(in_rate, 2),
                                    "out_rate": round(out_rate, 2),
                                    "all_rate": round(all_rate, 2),
                                    "in_obs": len(train_returns),
                                    "out_obs": len(test_returns),
                                    "validation_rate": round(validation_rate, 2),
                                    "ev_validation_usd": round(validation_ev, 2),
                                    "validation_obs": len(validation_returns),
                                    "avg_move_in_pct": round(avg_move_in, 5),
                                    "avg_move_out_pct": round(avg_move_out, 5),
                                    "ev_in_usd": round(train_ev, 2),
                                    "ev_oos_usd": round(test_ev, 2),
                                    "avg_pnl_in_usd": round(train_ev, 2),
                                    "avg_pnl_out_usd": round(test_ev, 2),
                                    "total_pnl_out_usd": round(total_pnl_out, 2),
                                    "analysis_mode": "cross_asset_lead_lag",
                                    "pattern_key": f"cross_{leader_symbol}_{lookback}_{direction}_{threshold:g}_{delay}",
                                    "feature_suffix": "inherited_direction",
                                    "horizon_bars": horizon,
                                    "start_minute": "",
                                    "duration_minutes": "",
                                    "backtest_sl_atr": "",
                                    "backtest_tp_atr": "",
                                    "backtest_ev_usd": "",
                                    "_curve_points": [],
                                }
                                row["_ev_samples"] = (train_ev, validation_ev, test_ev)
                                row.update(research_score.development_score(train_returns, validation_returns, direction, notional, cost))
                                row.update(split_provenance(days, bounds, target_bars))
                                target_rows.append(row)

        rows.extend(target_rows)
        first_dt = datetime.fromtimestamp(target_bars[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        last_dt = datetime.fromtimestamp(target_bars[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        summaries.append(
            f"{target_symbol}: межрыночное наследование, лидеров {len(symbols) - 1}, "
            f"Train {days[0]}..{days[bounds[0] - 1]}, Validation {days[bounds[0]]}..{days[bounds[1] - 1]}, "
            f"Test {days[bounds[1]]}..{days[-1]}, период свечей {first_dt}..{last_dt}."
        )

    rows = select_result_rows(filter_display_rows(rows, settings), settings)
    for row in rows:
        target_bars = clean.get(str(row["symbol"]).upper(), [])
        leader_bars = clean.get(str(row["leader_symbol"]).upper(), [])
        trades = cross_asset_candidate_trades(
            row,
            target_bars,
            leader_bars,
            settings,
            leader_atr_cache.get(str(row["leader_symbol"]).upper()),
            array_cache.get(str(row["symbol"]).upper()),
            array_cache.get(str(row["leader_symbol"]).upper()),
        )
        train_days, validation_days, test_days = candidate_day_split(row, target_bars, settings)
        direction = str(row["direction"])
        cumulative = 0.0
        curve_points = []
        period_returns = {"IN": [], "VALIDATION": [], "OOS": []}
        for entry_idx, exit_idx in trades:
            entry_day = bar_day_minute(target_bars[entry_idx])[0]
            exit_day = bar_day_minute(target_bars[exit_idx])[0]
            if entry_day != exit_day and tf_minutes < 1440:
                continue
            if entry_day in train_days:
                period = "IN"
            elif entry_day in validation_days:
                period = "VALIDATION"
            elif entry_day in test_days:
                period = "OOS"
            else:
                continue
            raw_return = (float(target_bars[exit_idx]["close"]) - float(target_bars[entry_idx]["open"])) / float(target_bars[entry_idx]["open"])
            directional_return, pnl = trade_pnl_usd(raw_return, direction, notional, cost)
            period_returns[period].append(raw_return)
            cumulative += pnl
            curve_points.append({
                "date": entry_day,
                "period": period,
                "return_pct": round(directional_return * 100.0, 6),
                "pnl_usd": round(pnl, 4),
                "cum_pnl_usd": round(cumulative, 4),
            })
        row["_curve_points"] = curve_points
        row.update(reliability_fields(
            period_returns["IN"],
            period_returns["VALIDATION"],
            period_returns["OOS"],
            direction,
            notional,
            cost,
        ))

    progress(progress_end, "Межрыночный анализ готов")
    return rows, summaries


def write_results(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        columns = RESULT_COLUMNS + research_score.FIELDS
        writer = csv.DictWriter(f, fieldnames=columns, delimiter=";")
        writer.writeheader()
        for row in rows:
            values = {column: row.get(column, "") for column in columns}
            # Preserve the sign of tiny positive EVs instead of rounding them to zero.
            if "_ev_samples" in row:
                for key, value in zip(("ev_in_usd", "ev_validation_usd", "ev_oos_usd"), row["_ev_samples"]):
                    if values[key] != "":
                        values[key] = value
            writer.writerow(values)


def safe_file_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))


def write_curve_files(results_path: Path, rows: list[dict], start_index: int = 1) -> None:
    curves_dir = results_path.parent / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, start=start_index):
        curve_points = row.get("_curve_points") or []
        file_name = "_".join(
            [
                f"{index:04d}",
                safe_file_part(row.get("symbol", "")),
                safe_file_part(row.get("timeframe", "")),
                # Keep paths short inside dated history folders (Windows graph reader).
            ]
        )
        curve_path = curves_dir / f"{file_name}.csv"
        with curve_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["date", "period", "return_pct", "pnl_usd", "cum_pnl_usd"], delimiter=";")
            writer.writeheader()
            for point in curve_points:
                writer.writerow(point)
        row["curve_file"] = str(curve_path.resolve())


def write_summary(path: Path, settings: dict, messages: list[str], rows: list[dict], symbol_summaries: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    best_by_symbol: dict[str, dict] = {}
    for row in rows:
        current = best_by_symbol.get(row["symbol"])
        if current is None or row["score"] > current["score"]:
            best_by_symbol[row["symbol"]] = row

    with path.open("w", encoding="utf-8-sig") as f:
        f.write("Time Pattern Lab\n")
        f.write(f"Дата запуска: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Режимы: {', '.join(settings.get('analysis_modes', [settings.get('analysis_mode', 'time_windows')]))}\n")
        f.write("Score v2 (0–100): Train/Validation после затрат, размер выборки, блоки, просадка, 2× расходы и удаление лучших 5%. Test не участвует. Это рейтинг разработки, не вероятность прибыли.\n")
        if saves_all_profitable(settings):
            f.write("Сохранение: все рассчитанные кандидаты с EV > 0 на Train, Validation и Test, без лимита строк. Test используется в этом историческом фильтре, но не в Score; независимым подтверждением после такого отбора он не является.\n")
        f.write(f"Источник: {settings['source']}, таймфрейм: {settings['timeframe']}, Train/Validation/Test: {settings['split_in_sample']:.0%}/{settings['split_validation']:.0%}/{settings['split_test']:.0%}\n")
        if str(settings.get("history_from", "")).strip() or str(settings.get("history_to", "")).strip():
            f.write(f"Период истории: {settings.get('history_from') or 'начало'}..{settings.get('history_to') or 'сегодня'}\n")
        f.write(f"Маржа: ${float(settings['margin_usd']):.2f}, плечо: {float(settings['leverage']):.2f}, расчетный объем: ${float(settings['margin_usd']) * float(settings['leverage']):.2f}\n")
        f.write(f"Комиссия: ${float(settings.get('commission_per_lot_usd', 7.0)):.2f} за 1 лот валюты; 1 лот = ${float(settings.get('lot_notional_usd', 100000.0)):.0f} notional.\n")
        f.write("\nИсточники данных:\n")
        for message in messages:
            f.write(f"- {message}\n")

        f.write("\nПокрытие по символам:\n")
        for summary in symbol_summaries:
            f.write(f"- {summary}\n")

        f.write("\nЛучшая сводка по каждой паре:\n")
        if not best_by_symbol:
            f.write("- Паттерны не найдены. Уменьши минимум наблюдений или проверь историю.\n")
        for symbol in sorted(best_by_symbol):
            row = best_by_symbol[symbol]
            if str(row.get("analysis_mode", "")).lower() in ("pattern_search", "flag_patterns", "sharp_sweeps", "level_acceptance", "context_patterns", "ev_patterns", "trend_reversal", "mtf_reversal", "trend_following"):
                direction = "продолжение" if row.get("direction") == "CONTINUATION" else "разворот"
                f.write(
                    f"- {symbol}: {row['window']}; Train {row['in_rate']}%, "
                    f"Validation {row.get('validation_rate', 0)}%, Test {row['out_rate']}%, "
                    f"EV Test ${row['ev_oos_usd']}. SL/TP не подбирались автоматически.\n"
                )
                continue
            direction = "рост" if row["direction"] == "LONG" else "падение"
            f.write(
                f"- {symbol}: {row['window']} чаще дает {direction}; "
                f"in-sample {row['in_rate']}% ({row['in_obs']} сделок), "
                f"validation {row.get('validation_rate', 0)}% ({row.get('validation_obs', 0)} сделок), "
                f"final Test {row['out_rate']}% ({row['out_obs']} сделок), EV Test ${row['ev_oos_usd']}.\n"
            )

        f.write("\nВажно: основной EV модельный: notional = margin * leverage и комиссия учтена. В SL/TP-бэктесте дополнительно применяется стресс спреда и проскальзывания; swap без точной истории не моделируется.\n")


def source_for_timeframe(timeframe: str) -> str:
    return "ticks" if str(timeframe).upper() == "TICK" else "mt5"


def source_label(source: str) -> str:
    return {"mt5": "MT5", "ticks": "Ticks->M1", "mt5_ticks": "MT5+Ticks->M1"}.get(source, source)


def resolve_max_workers(settings: dict, task_count: int) -> int:
    if task_count <= 1:
        return 1
    cpu_count = os.cpu_count() or 1
    requested = int(settings.get("max_workers", 0) or 0)
    if requested <= 0:
        requested = cpu_count
    return max(1, min(task_count, requested, cpu_count))


def analysis_function_for(mode: str):
    if mode == "trend_following":
        return analyze_trend_following_symbol
    if mode == "mtf_reversal":
        return analyze_mtf_reversal_symbol
    if mode == "trend_reversal":
        return analyze_trend_reversal_symbol
    if mode == "ev_patterns":
        return analyze_ev_symbol
    if mode == "context_patterns":
        return analyze_context_symbol
    if mode == "level_acceptance":
        return analyze_level_acceptance_symbol
    if mode == "sharp_sweeps":
        return analyze_sharp_sweep_symbol
    if mode == "flag_patterns":
        return analyze_flag_symbol
    if mode == "pattern_search":
        return analyze_pattern_symbol
    if mode == "weekday_time_windows":
        return analyze_weekday_time_symbol
    if mode == "local_nbar":
        return analyze_local_symbol
    if mode == "streak_reversal":
        return analyze_streak_reversal_symbol
    if mode == "level_structure":
        return analyze_level_symbol
    return analyze_symbol


def analyze_worker(payload: tuple[str, str, str, list[dict], dict, str]) -> tuple[str, str, list[dict], str]:
    global SUPPRESS_PROGRESS
    SUPPRESS_PROGRESS = True
    symbol, source_name, timeframe, bars, settings, analysis_mode = payload
    worker_settings = dict(settings)
    worker_settings["timeframe"] = timeframe
    worker_settings["source"] = source_name
    worker_settings["analysis_mode"] = analysis_mode
    worker_settings["analysis_modes"] = [analysis_mode]
    label = source_label(source_name)
    rows, summary = analysis_function_for(analysis_mode)(symbol, label, timeframe, bars, worker_settings, 0.0, 100.0)
    return symbol, timeframe, rows, summary


def analyze_loaded_symbols(
    tasks: list[tuple[str, str, str, list[dict], dict, str]],
    settings: dict,
    progress_start: float,
    progress_end: float,
) -> tuple[list[dict], list[str]]:
    if not tasks:
        return [], []

    rows: list[dict] = []
    summaries: list[str] = []
    max_workers = resolve_max_workers(settings, len(tasks))

    if max_workers <= 1:
        total = len(tasks)
        for index, task in enumerate(tasks, start=1):
            symbol, _, timeframe, _, _, _ = task
            task_start = progress_start + (progress_end - progress_start) * (index - 1) / total
            task_end = progress_start + (progress_end - progress_start) * index / total
            progress(task_start, f"Анализ {index}/{total}: {symbol} {timeframe}")
            task_rows, summary = analysis_function_for(task[5])(
                task[0],
                source_label(task[1]),
                task[2],
                task[3],
                task[4],
                task_start,
                task_end,
            )
            rows.extend(task_rows)
            summaries.append(summary)
            log(f"Анализ {summary} Найдено строк: {len(task_rows)}.")
        return rows, summaries

    progress(progress_start, f"Параллельный анализ: задач {len(tasks)}, процессов {max_workers}")
    completed = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(analyze_worker, task) for task in tasks]
        total = len(futures)
        for future in as_completed(futures):
            completed += 1
            try:
                symbol, timeframe, task_rows, summary = future.result()
            except Exception as exc:
                log(f"Анализ: ошибка в задаче {completed}/{total}: {exc}")
                progress(progress_start + (progress_end - progress_start) * completed / total, f"Анализ {completed}/{total}: ошибка")
                continue
            rows.extend(task_rows)
            summaries.append(summary)
            log(f"Анализ {summary} Найдено строк: {len(task_rows)}.")
            progress(
                progress_start + (progress_end - progress_start) * completed / total,
                f"Анализ {completed}/{total}: {symbol} {timeframe}",
            )

    return rows, summaries


def read_basket(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict):
        candidates = data.get("candidates", [])
    else:
        candidates = data
    return [item for item in candidates if isinstance(item, dict)]


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8-sig") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def write_basket(path: Path, candidates: list[dict]) -> None:
    atomic_write_json(path, {"candidates": candidates})


def compute_atr_price_values(bars: list[dict], tf_minutes: int) -> list[float | None]:
    true_ranges: list[float | None] = []
    for i, bar in enumerate(bars):
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        previous_close = close if i == 0 else float(bars[i - 1]["close"])
        true_ranges.append(max(high - low, abs(high - previous_close), abs(low - previous_close)))
    period = max(2, min(1440, int(round(1440 / max(1, tf_minutes)))))
    return rolling_mean_optional(true_ranges, period)


def atr_before_entry(atr_values: list[float | None], entry_idx: int) -> float | None:
    """ATR known at the entry open; the entry candle itself is not yet complete."""
    previous_idx = int(entry_idx) - 1
    if previous_idx < 0 or previous_idx >= len(atr_values):
        return None
    return atr_values[previous_idx]


def candidate_identity(candidate: dict) -> str:
    keys = [
        "symbol",
        "timeframe",
        "window",
        "direction",
        "analysis_mode",
        "pattern_key",
        "feature_suffix",
        "horizon_bars",
        "start_minute",
        "duration_minutes",
        "weekday",
        "leader_symbol",
        "leader_lookback_bars",
        "leader_threshold_atr",
        "lead_lag_delay_bars",
    ]
    return "|".join(str(candidate.get(key, "")) for key in keys)


def candidate_comment(candidate: dict) -> str:
    digest = hashlib.sha1(candidate_identity(candidate).encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"TimeLab {digest}"[:31]


def live_signal_key(candidate: dict, signal_time_ms: int) -> str:
    value = f"{candidate_identity(candidate)}|{int(signal_time_ms)}"
    return hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()


def read_processed_signals(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return {str(row.get("signal_key", "")) for row in csv.DictReader(f, delimiter=";") if row.get("signal_key")}
    except Exception:
        return set()


def read_processed_signal_metadata(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    out: dict[str, dict] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f, delimiter=";"):
                comment = str(row.get("comment", "")).strip()
                if comment:
                    out[comment] = row
    except Exception:
        return {}
    return out


def append_processed_signal(path: Path, signal_key: str, candidate: dict, signal_time_ms: int, ticket: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    fields = ["signal_key", "recorded_at", "signal_time_ms", "exit_time_ms", "symbol", "timeframe", "candidate", "ticket", "comment", "holding_minutes"]
    if exists:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source, delimiter=";")
            old_fields = list(reader.fieldnames or [])
            old_rows = list(reader)
        if any(field not in old_fields for field in fields):
            temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
            with temporary.open("w", encoding="utf-8-sig", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=fields, delimiter=";", extrasaction="ignore")
                writer.writeheader()
                writer.writerows(old_rows)
            temporary.replace(path)
    with path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        if not exists:
            writer.writeheader()
        holding_minutes = candidate_holding_minutes(candidate)
        writer.writerow({
            "signal_key": signal_key,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "signal_time_ms": int(signal_time_ms),
            "exit_time_ms": int(signal_time_ms) + holding_minutes * 60 * 1000,
            "symbol": candidate.get("symbol", ""),
            "timeframe": candidate.get("timeframe", ""),
            "candidate": candidate.get("window", ""),
            "ticket": int(ticket),
            "comment": candidate_comment(candidate),
            "holding_minutes": holding_minutes,
        })


def local_candidate_trades(candidate: dict, bars: list[dict], settings: dict) -> list[tuple[int, int]]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    tf_minutes = TF_MINUTES.get(timeframe, 60)
    pattern_key = str(candidate.get("pattern_key", ""))
    feature_suffix = str(candidate.get("feature_suffix", "base"))
    horizon = int(float(candidate.get("horizon_bars") or settings.get("local_horizon_bars", 3)))
    try:
        n_bars = int(pattern_key.rsplit("_", 1)[1])
    except Exception:
        return []

    bars = normalize_bars(sorted(bars, key=lambda b: b["time"]))
    if len(bars) < n_bars + horizon + 2:
        return []

    minute_by_index = [bar_day_minute(bar)[1] for bar in bars]
    day_by_index = [bar_day_minute(bar)[0] for bar in bars]
    days = sorted(set(day_by_index))
    train_days, _, _, _ = chronological_day_split(days, settings)
    train_bar_end = next((i for i, day in enumerate(day_by_index) if day not in train_days), len(bars))
    atr_low = optional_float(candidate, "feature_atr_low_bound")
    atr_high = optional_float(candidate, "feature_atr_high_bound")
    frozen_atr_bounds = (atr_low, atr_high) if atr_low is not None and atr_high is not None else None
    features, _ = build_local_features(
        bars,
        tf_minutes,
        calibration_end=train_bar_end,
        frozen_atr_bounds=frozen_atr_bounds,
    )
    variants_by_index = [local_feature_variants(feature) for feature in features]
    frozen_thresholds = (
        optional_float(candidate, "pattern_impulse_threshold"),
        optional_float(candidate, "pattern_squeeze_threshold"),
        optional_float(candidate, "pattern_wide_threshold"),
    )
    thresholds = (
        (float(frozen_thresholds[0]), float(frozen_thresholds[1]), float(frozen_thresholds[2]))
        if all(value is not None for value in frozen_thresholds)
        else local_thresholds(bars[:train_bar_end], n_bars)
    )
    trades: list[tuple[int, int]] = []
    last_end = len(bars) - horizon - 1
    holding_minutes = max(tf_minutes, horizon * tf_minutes)
    for end_idx in range(n_bars - 1, last_end + 1):
        entry_idx = end_idx + 1
        if bars[entry_idx]["open"] <= 0.0:
            continue
        if tf_minutes < 1440 and not is_liquid_window(minute_by_index[entry_idx], holding_minutes):
            continue
        matches = local_pattern_matches(bars, end_idx, n_bars, thresholds)
        if not any(key == pattern_key for key, _ in matches):
            continue
        if not any(variant["suffix"] == feature_suffix for variant in variants_by_index[end_idx]):
            continue
        trades.append((entry_idx, end_idx + horizon))
    return trades


def streak_reversal_candidate_trades(candidate: dict, bars: list[dict], settings: dict) -> list[tuple[int, int]]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    tf_minutes = TF_MINUTES.get(timeframe, 60)
    pattern_key = str(candidate.get("pattern_key", ""))
    feature_suffix = str(candidate.get("feature_suffix", "base"))
    parsed = parse_streak_reversal_key(pattern_key)
    if parsed is None:
        return []
    n_bars, streak_side, _ = parsed
    signal_key = f"{streak_side}_streak_{n_bars}"
    horizon = 1

    bars = normalize_bars(sorted(bars, key=lambda b: b["time"]))
    if len(bars) < n_bars + 1:
        return []

    minute_by_index = [bar_day_minute(bar)[1] for bar in bars]
    atr24_values = fixed_atr_price_values(bars, 24)
    trades: list[tuple[int, int]] = []
    last_end = len(bars) - horizon - 1
    for end_idx in range(n_bars - 1, last_end + 1):
        entry_idx = end_idx + 1
        if bars[entry_idx]["open"] <= 0.0:
            continue
        if tf_minutes < 1440 and not is_liquid_window(minute_by_index[entry_idx], tf_minutes):
            continue
        match = streak_reversal_match(bars, end_idx, n_bars)
        if match is None or match[0] != signal_key:
            continue
        variants = streak_atr_variants(bars, end_idx, n_bars, atr24_values)
        if not any(suffix == feature_suffix for suffix, _ in variants):
            continue
        trades.append((entry_idx, entry_idx))
    return trades


def level_candidate_trades(candidate: dict, bars: list[dict], settings: dict) -> list[tuple[int, int]]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    pattern_key = str(candidate.get("pattern_key", ""))
    feature_suffix = str(candidate.get("feature_suffix", ""))
    parsed = parse_level_pattern_key(pattern_key)
    if parsed is None:
        return []
    try:
        horizon = int(float(candidate.get("horizon_bars") or settings.get("local_horizon_bars", 3)))
    except Exception:
        horizon = 1

    events, _, _ = level_trade_events(
        bars,
        timeframe,
        settings,
        horizon_values=[horizon],
    )
    trades: list[tuple[int, int]] = []
    for event in events:
        if event["pattern_key"] != pattern_key:
            continue
        if feature_suffix and event["feature_suffix"] != feature_suffix:
            continue
        trades.append((int(event["entry_idx"]), int(event["exit_idx"])))
    return trades


def time_window_candidate_trades(candidate: dict, bars: list[dict], settings: dict) -> list[tuple[int, int]]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    tf_minutes = TF_MINUTES.get(timeframe, 60)
    try:
        start_minute = int(float(candidate.get("start_minute")))
        duration = int(float(candidate.get("duration_minutes")))
    except Exception:
        return []
    if tf_minutes < 1440 and not is_liquid_window(start_minute, duration):
        return []
    end_minute = start_minute + duration - tf_minutes

    bars = normalize_bars(sorted(bars, key=lambda b: b["time"]))
    day_bars: dict[str, dict[int, int]] = defaultdict(dict)
    for index, bar in enumerate(bars):
        day, minute = bar_day_minute(bar)
        day_bars[day][minute] = index

    trades: list[tuple[int, int]] = []
    for day in sorted(day_bars):
        entry_idx = day_bars[day].get(start_minute)
        exit_idx = day_bars[day].get(end_minute)
        if entry_idx is None or exit_idx is None or exit_idx < entry_idx:
            continue
        trades.append((entry_idx, exit_idx))
    return trades


def weekday_time_candidate_trades(candidate: dict, bars: list[dict], settings: dict) -> list[tuple[int, int]]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    tf_minutes = TF_MINUTES.get(timeframe, 60)
    try:
        weekday = int(float(candidate.get("weekday")))
        start_minute = int(float(candidate.get("start_minute")))
        duration = int(float(candidate.get("duration_minutes")))
    except (TypeError, ValueError):
        return []
    if weekday < 0 or weekday > 6 or duration <= 0:
        return []
    if tf_minutes < 1440 and not is_liquid_window(start_minute, duration):
        return []
    end_minute = start_minute + duration - tf_minutes

    clean = normalize_bars(sorted(bars, key=lambda bar: bar["time"]))
    day_bars: dict[str, dict[int, int]] = defaultdict(dict)
    for index, bar in enumerate(clean):
        dt = datetime.fromtimestamp(int(bar["time"]) / 1000.0, tz=timezone.utc)
        if dt.weekday() == weekday:
            day_bars[dt.date().isoformat()][dt.hour * 60 + dt.minute] = index

    trades: list[tuple[int, int]] = []
    for day in sorted(day_bars):
        entry_idx = day_bars[day].get(start_minute)
        exit_idx = day_bars[day].get(end_minute)
        if entry_idx is not None and exit_idx is not None and exit_idx >= entry_idx:
            trades.append((entry_idx, exit_idx))
    return trades


def candidate_trades(
    candidate: dict,
    bars: list[dict],
    settings: dict,
    related_bars: list[dict] | None = None,
) -> list[tuple[int, int]]:
    mode = str(candidate.get("analysis_mode", "")).lower()
    if mode == "local_nbar":
        return local_candidate_trades(candidate, bars, settings)
    if mode == "streak_reversal":
        return streak_reversal_candidate_trades(candidate, bars, settings)
    if mode == "level_structure":
        return level_candidate_trades(candidate, bars, settings)
    if mode == "level_rebound":
        return []
    if mode == "time_windows":
        return time_window_candidate_trades(candidate, bars, settings)
    if mode == "weekday_time_windows":
        return weekday_time_candidate_trades(candidate, bars, settings)
    if mode == "cross_asset_lead_lag":
        return cross_asset_candidate_trades(candidate, bars, related_bars or [], settings)
    return []


def pretest_candidate_score(candidate: dict) -> float:
    """Ranks duplicates without reading any final-test statistic."""
    train_ev = max(0.0, row_float(candidate, "ev_in_usd"))
    validation_ev = max(0.0, row_float(candidate, "ev_validation_usd"))
    validation_observations = max(1, row_int(candidate, "validation_obs"))
    return min(train_ev, validation_ev) * math.sqrt(validation_observations)


def pretest_signal_times(
    trades: list[tuple[int, int]],
    bars: list[dict],
    train_days: set[str],
    validation_days: set[str],
) -> set[int]:
    allowed_days = train_days | validation_days
    return {
        int(bars[entry_idx]["time"])
        for entry_idx, exit_idx in trades
        if bar_day_minute(bars[entry_idx])[0] in allowed_days
        and bar_day_minute(bars[exit_idx])[0] in allowed_days
    }


def pretest_duplicate_map(
    candidates: list[dict],
    signal_sets: list[set[int]],
    max_jaccard: float = 0.80,
    max_containment: float = 0.95,
) -> dict[int, tuple[int, float, float]]:
    """Finds correlated candidates using Train and Validation entry times only."""
    ranked_indices = sorted(
        range(len(candidates)),
        key=lambda index: (pretest_candidate_score(candidates[index]), -index),
        reverse=True,
    )
    kept_indices: list[int] = []
    duplicates: dict[int, tuple[int, float, float]] = {}
    for index in ranked_indices:
        candidate = candidates[index]
        signals = signal_sets[index]
        for kept_index in kept_indices:
            kept = candidates[kept_index]
            if (
                str(candidate.get("symbol", "")).upper() != str(kept.get("symbol", "")).upper()
                or str(candidate.get("timeframe", "")).upper() != str(kept.get("timeframe", "")).upper()
                or str(candidate.get("direction", "")).upper() != str(kept.get("direction", "")).upper()
            ):
                continue
            kept_signals = signal_sets[kept_index]
            if not signals or not kept_signals:
                continue
            intersection = len(signals & kept_signals)
            union = len(signals | kept_signals)
            jaccard = intersection / union if union else 0.0
            containment = intersection / min(len(signals), len(kept_signals))
            if jaccard >= max_jaccard or containment >= max_containment:
                duplicates[index] = (kept_index, jaccard, containment)
                break
        else:
            kept_indices.append(index)
    return duplicates


def simulate_sl_tp_trade(
    bars: list[dict],
    entry_idx: int,
    exit_idx: int,
    direction: str,
    sl_mult: float,
    tp_mult: float,
    atr_price: float,
    notional: float,
    commission_per_trade: float,
) -> tuple[float | None, bool]:
    pnl, ambiguous, _, _ = simulate_sl_tp_trade_outcome(
        bars,
        entry_idx,
        exit_idx,
        direction,
        sl_mult,
        tp_mult,
        atr_price,
        notional,
        commission_per_trade,
    )
    return pnl, ambiguous


def simulate_sl_tp_trade_outcome(
    bars: list[dict],
    entry_idx: int,
    exit_idx: int,
    direction: str,
    sl_mult: float,
    tp_mult: float,
    atr_price: float,
    notional: float,
    commission_per_trade: float,
) -> tuple[float | None, bool, float | None, int]:
    entry = float(bars[entry_idx]["open"])
    if entry <= 0.0 or atr_price <= 0.0:
        return None, False, None, exit_idx
    if direction == "LONG":
        sl_price = entry - atr_price * sl_mult
        tp_price = entry + atr_price * tp_mult
    else:
        sl_price = entry + atr_price * sl_mult
        tp_price = entry - atr_price * tp_mult

    exit_price = float(bars[exit_idx]["close"])
    actual_exit_idx = exit_idx
    ambiguous = False
    for current_idx in range(entry_idx, exit_idx + 1):
        bar = bars[current_idx]
        bar_open = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        if direction == "LONG":
            if bar_open <= sl_price:
                exit_price = bar_open
                actual_exit_idx = current_idx
                break
            if bar_open >= tp_price:
                exit_price = bar_open
                actual_exit_idx = current_idx
                break
            if low <= sl_price and high >= tp_price:
                ambiguous = True
            if low <= sl_price:
                exit_price = sl_price
                actual_exit_idx = current_idx
                break
            if high >= tp_price:
                exit_price = tp_price
                actual_exit_idx = current_idx
                break
        else:
            if bar_open >= sl_price:
                exit_price = bar_open
                actual_exit_idx = current_idx
                break
            if bar_open <= tp_price:
                exit_price = bar_open
                actual_exit_idx = current_idx
                break
            if high >= sl_price and low <= tp_price:
                ambiguous = True
            if high >= sl_price:
                exit_price = sl_price
                actual_exit_idx = current_idx
                break
            if low <= tp_price:
                exit_price = tp_price
                actual_exit_idx = current_idx
                break

    raw_return = (exit_price - entry) / entry
    _, pnl = trade_pnl_usd(raw_return, direction, notional, commission_per_trade)
    return pnl, ambiguous, raw_return, actual_exit_idx


def simulate_atr_trailing_trade_outcome(
    bars: list[dict],
    entry_idx: int,
    exit_idx: int,
    direction: str,
    sl_mult: float,
    trailing_mult: float,
    atr_price: float,
    notional: float,
    commission_per_trade: float,
) -> tuple[float | None, bool, float | None, int]:
    entry = float(bars[entry_idx]["open"])
    if entry <= 0.0 or atr_price <= 0.0 or trailing_mult <= 0.0:
        return None, False, None, exit_idx

    trailing_distance = atr_price * trailing_mult
    stop_price = entry - atr_price * sl_mult if direction == "LONG" else entry + atr_price * sl_mult
    exit_price = float(bars[exit_idx]["close"])
    actual_exit_idx = exit_idx

    for current_idx in range(entry_idx, exit_idx + 1):
        bar = bars[current_idx]
        bar_open = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        if direction == "LONG":
            if bar_open <= stop_price:
                exit_price = bar_open
                actual_exit_idx = current_idx
                break
            if low <= stop_price:
                exit_price = stop_price
                actual_exit_idx = current_idx
                break
            # The completed bar can move only the next bar's stop.
            stop_price = max(stop_price, high - trailing_distance)
        else:
            if bar_open >= stop_price:
                exit_price = bar_open
                actual_exit_idx = current_idx
                break
            if high >= stop_price:
                exit_price = stop_price
                actual_exit_idx = current_idx
                break
            stop_price = min(stop_price, low + trailing_distance)

    raw_return = (exit_price - entry) / entry
    _, pnl = trade_pnl_usd(raw_return, direction, notional, commission_per_trade)
    return pnl, False, raw_return, actual_exit_idx


def load_bars_for_candidate(candidate: dict, settings: dict, data_dir: Path) -> list[dict]:
    symbol = str(candidate.get("symbol", "")).upper()
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    source = "ticks" if timeframe == "TICK" else "mt5"
    if source == "mt5":
        cached = read_mt5_cache(data_dir / "mt5_cache", symbol, timeframe)
        if cached:
            return cached
        fetched, _ = fetch_mt5_bars([symbol], timeframe, None, None, data_dir / "mt5_cache", 5.0, 10.0)
        return fetched.get(symbol, [])
    tick_data, _ = fetch_tick_bars([symbol], timeframe, settings["tick_store_path"], None, None, 5.0, 10.0)
    return tick_data.get(symbol, [])


BACKTEST_RESULT_FIELDS = (
    "backtest_exit_mode",
    "backtest_sl_atr",
    "backtest_tp_atr",
    "backtest_trailing_atr",
    "backtest_ev_usd",
    "backtest_win_rate",
    "backtest_trades",
    "backtest_total_pnl_usd",
    "backtest_validation_ev_usd",
    "backtest_validation_win_rate",
    "backtest_validation_trades",
    "backtest_test_ev_usd",
    "backtest_test_win_rate",
    "backtest_test_trades",
    "backtest_ambiguous_trades",
    "backtest_validation_avg_r",
    "backtest_validation_positive_folds_pct",
    "backtest_validation_worst_fold_r",
    "backtest_walk_forward_positive_pct",
    "backtest_walk_forward_worst_r",
    "backtest_walk_forward_parameter_stability_pct",
    "backtest_parameter_plateau_avg_r",
    "backtest_parameter_plateau_positive_pct",
    "backtest_test_avg_r",
    "backtest_test_profit_factor",
    "backtest_test_max_drawdown_r",
    "backtest_test_avg_r_ci_low",
    "backtest_test_avg_r_ci_high",
    "backtest_test_effective_trades",
    "backtest_test_block_ci_low",
    "backtest_test_block_ci_high",
    "backtest_test_positive_folds_pct",
    "backtest_test_worst_fold_r",
    "backtest_test_stress_avg_r",
    "backtest_strength",
    "backtest_signature",
    "backtest_duplicate_of",
    "backtest_duplicate_jaccard",
    "backtest_duplicate_containment",
)


def clear_candidate_backtest(candidate: dict) -> None:
    for field in BACKTEST_RESULT_FIELDS:
        candidate.pop(field, None)
    candidate["backtest_status"] = "stale"
    candidate["strategy_schema_version"] = STRATEGY_SCHEMA_VERSION


def candidate_backtest_signature(candidate: dict, settings: dict, bars: list[dict]) -> str:
    payload = {
        "schema": STRATEGY_SCHEMA_VERSION,
        "candidate": candidate_identity(candidate),
        "first": int(bars[0]["time"]) if bars else 0,
        "last": int(bars[-1]["time"]) if bars else 0,
        "count": len(bars),
        "train_last": candidate.get("split_train_last_day", ""),
        "validation_last": candidate.get("split_validation_last_day", ""),
        "commission": settings.get("commission_per_lot_usd", 7.0),
        "spread": settings.get("backtest_spread_bps", 0.8),
        "slippage": settings.get("backtest_slippage_bps", 0.2),
        "max_pretest_jaccard": settings.get("backtest_max_pretest_jaccard", 0.80),
        "max_pretest_containment": settings.get("backtest_max_pretest_containment", 0.95),
        "exit_mode": settings.get("backtest_exit_mode", "fixed_tp"),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def candidate_is_autotrade_eligible(candidate: dict) -> bool:
    if str(candidate.get("analysis_mode", "")).lower() in ("pattern_search", "flag_patterns", "sharp_sweeps", "level_acceptance", "context_patterns", "ev_patterns", "trend_reversal", "mtf_reversal", "trend_following"):
        return False
    return (
        str(candidate.get("backtest_status", "")) == "valid"
        and str(candidate.get("backtest_strength", "")) == "confirmed"
        and str(candidate.get("backtest_exit_mode", "fixed_tp")) == "fixed_tp"
        and int(float(candidate.get("strategy_schema_version", 0) or 0)) == STRATEGY_SCHEMA_VERSION
        and bool(str(candidate.get("backtest_signature", "")).strip())
        and bool(str(candidate.get("backtest_sl_atr", "")).strip())
        and bool(str(candidate.get("backtest_tp_atr", "")).strip())
    )


def pnl_summary(pnls: list[float]) -> tuple[float, float, float]:
    if not pnls:
        return 0.0, 0.0, 0.0
    return (
        sum(pnls) / len(pnls),
        sum(value > 0.0 for value in pnls) * 100.0 / len(pnls),
        sum(pnls),
    )


def simulate_candidate_period(
    trades: list[tuple[int, int]],
    bars: list[dict],
    atr_values: list[float | None],
    days: set[str],
    direction: str,
    sl_mult: float,
    tp_mult: float,
    notional: float,
    cost: float,
) -> tuple[list[float], int]:
    pnls, _, ambiguous_count, _ = simulate_candidate_period_details(
        trades,
        bars,
        atr_values,
        days,
        direction,
        sl_mult,
        tp_mult,
        notional,
        cost,
    )
    return pnls, ambiguous_count


def prepare_candidate_period_trades(trades, bars, atr_values, days):
    """Reuse date/ATR eligibility across every SL/TP pair in a grid."""
    prepared = []
    for entry_idx, exit_idx in trades:
        if entry_idx >= len(atr_values) or exit_idx >= len(bars):
            continue
        if bar_day_minute(bars[entry_idx])[0] not in days or bar_day_minute(bars[exit_idx])[0] not in days:
            continue
        atr_price = atr_before_entry(atr_values, entry_idx)
        if atr_price is None or atr_price <= 0.0:
            continue
        prepared.append((entry_idx, exit_idx, atr_price))
    return prepared


def simulate_candidate_period_details(
    trades: list[tuple[int, int]],
    bars: list[dict],
    atr_values: list[float | None],
    days: set[str],
    direction: str,
    sl_mult: float,
    tp_mult: float,
    notional: float,
    cost: float,
    include_outcomes: bool = False,
    exit_mode: str = "fixed_tp",
    *,
    prepared_trades: list[tuple[int, int, float]] | None = None,
) -> tuple[list[float], list[float], int, list[dict]]:
    pnls: list[float] = []
    r_multiples: list[float] = []
    outcomes: list[dict] = []
    ambiguous_count = 0
    if prepared_trades is None:
        prepared_trades = prepare_candidate_period_trades(trades, bars, atr_values, days)
    for entry_idx, exit_idx, atr_price in prepared_trades:
        if exit_mode == "atr_trailing":
            pnl, ambiguous, raw_return, actual_exit_idx = simulate_atr_trailing_trade_outcome(
                bars, entry_idx, exit_idx, direction, sl_mult, tp_mult, atr_price, notional, cost
            )
        else:
            pnl, ambiguous, raw_return, actual_exit_idx = simulate_sl_tp_trade_outcome(
                bars, entry_idx, exit_idx, direction, sl_mult, tp_mult, atr_price, notional, cost
            )
        entry_price = float(bars[entry_idx]["open"])
        risk_return = atr_price * sl_mult / entry_price if entry_price > 0.0 else 0.0
        if pnl is not None and raw_return is not None and risk_return > 0.0:
            r_multiple = (pnl / notional) / risk_return
            pnls.append(pnl)
            r_multiples.append(r_multiple)
            ambiguous_count += int(ambiguous)
            if include_outcomes:
                outcomes.append(
                    {
                        "entry_idx": entry_idx,
                        "exit_idx": actual_exit_idx,
                        "planned_exit_idx": exit_idx,
                        "r_multiple": r_multiple,
                        "pnl_usd_fixed": pnl,
                        "ambiguous": int(ambiguous),
                    }
                )
    return pnls, r_multiples, ambiguous_count, outcomes


def risk_statistics(r_multiples: list[float]) -> tuple[float, float, float]:
    if not r_multiples:
        return 0.0, 0.0, 0.0
    gross_profit = sum(value for value in r_multiples if value > 0.0)
    gross_loss = abs(sum(value for value in r_multiples if value < 0.0))
    profit_factor = gross_profit / gross_loss if gross_loss > 0.0 else (math.inf if gross_profit > 0.0 else 0.0)
    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for value in r_multiples:
        equity += value
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    return sum(r_multiples) / len(r_multiples), profit_factor, max_drawdown


def mean_confidence_interval(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, mean
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    margin = 1.96 * math.sqrt(variance / len(values))
    return mean - margin, mean + margin


def effective_nonoverlapping_count(outcomes: list[dict]) -> int:
    """Maximum number of non-overlapping planned trade intervals."""
    selected = 0
    last_exit = -1
    intervals = sorted(
        (
            int(item["entry_idx"]),
            int(item.get("planned_exit_idx", item["exit_idx"])),
        )
        for item in outcomes
    )
    intervals.sort(key=lambda item: (item[1], item[0]))
    for entry_idx, exit_idx in intervals:
        if entry_idx > last_exit:
            selected += 1
            last_exit = exit_idx
    return selected


def block_bootstrap_mean_ci(
    values: list[float],
    block_length: int,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) < 2:
        return values[0], values[0]
    array = np.asarray(values, dtype=np.float64)
    block_length = max(1, min(len(array), int(block_length)))
    block_count = int(math.ceil(len(array) / block_length))
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    starts = rng.integers(0, len(array), size=(int(samples), block_count, 1))
    offsets = np.arange(block_length, dtype=np.int64).reshape(1, 1, block_length)
    indices = (starts + offsets) % len(array)
    sampled = array[indices.reshape(int(samples), -1)[:, : len(array)]]
    means = sampled.mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def split_days_into_folds(days: set[str], fold_count: int) -> list[set[str]]:
    ordered = sorted(days)
    if not ordered:
        return []
    count = max(1, min(int(fold_count), len(ordered)))
    folds = []
    for fold in range(count):
        start = fold * len(ordered) // count
        end = (fold + 1) * len(ordered) // count
        if end > start:
            folds.append(set(ordered[start:end]))
    return folds


def period_fold_r_statistics(
    trades: list[tuple[int, int]],
    bars: list[dict],
    atr_values: list[float | None],
    days: set[str],
    direction: str,
    sl_mult: float,
    tp_mult: float,
    notional: float,
    cost: float,
    fold_count: int,
    exit_mode: str = "fixed_tp",
) -> tuple[float, float, int]:
    fold_averages: list[float] = []
    for fold_days in split_days_into_folds(days, fold_count):
        _, fold_rs, _, _ = simulate_candidate_period_details(
            trades,
            bars,
            atr_values,
            fold_days,
            direction,
            sl_mult,
            tp_mult,
            notional,
            cost,
            exit_mode=exit_mode,
        )
        if fold_rs:
            fold_averages.append(sum(fold_rs) / len(fold_rs))
    if not fold_averages:
        return 0.0, 0.0, 0
    positive_pct = 100.0 * sum(value > 0.0 for value in fold_averages) / len(fold_averages)
    return positive_pct, min(fold_averages), len(fold_averages)


def select_robust_grid_result(grid_results: dict[tuple[float, float], dict], grid: list[float]) -> dict | None:
    best = None
    index_by_value = {value: index for index, value in enumerate(grid)}
    for (sl_mult, tp_mult), result in grid_results.items():
        sl_index = index_by_value[sl_mult]
        tp_index = index_by_value[tp_mult]
        neighbors = [
            grid_results[(grid[near_sl], grid[near_tp])]
            for near_sl in range(max(0, sl_index - 1), min(len(grid), sl_index + 2))
            for near_tp in range(max(0, tp_index - 1), min(len(grid), tp_index + 2))
            if (grid[near_sl], grid[near_tp]) in grid_results
        ]
        neighbor_rs = sorted(float(item["avg_r"]) for item in neighbors)
        robust_avg_r = float(np.median(np.asarray(neighbor_rs, dtype=np.float64)))
        positive_pct = 100.0 * sum(value > 0.0 for value in neighbor_rs) / len(neighbor_rs)
        candidate = dict(result)
        candidate["plateau_avg_r"] = robust_avg_r
        candidate["plateau_positive_pct"] = positive_pct
        candidate["plateau_neighbors"] = len(neighbor_rs)
        quality = (robust_avg_r, positive_pct, float(result["avg_r"]), float(result["win_rate"]))
        if best is None or quality > best["quality"]:
            candidate["quality"] = quality
            best = candidate
    return best


def optimize_robust_sl_tp(
    trades: list[tuple[int, int]],
    bars: list[dict],
    atr_values: list[float | None],
    days: set[str],
    direction: str,
    grid: list[float],
    notional: float,
    cost: float,
    exit_mode: str = "fixed_tp",
) -> dict | None:
    grid_results: dict[tuple[float, float], dict] = {}
    prepared_trades = prepare_candidate_period_trades(trades, bars, atr_values, days)
    for sl_mult in grid:
        for tp_mult in grid:
            pnls, r_multiples, ambiguous_count, _ = simulate_candidate_period_details(
                trades,
                bars,
                atr_values,
                days,
                direction,
                sl_mult,
                tp_mult,
                notional,
                cost,
                exit_mode=exit_mode,
                prepared_trades=prepared_trades,
            )
            if not pnls or not r_multiples:
                continue
            ev = sum(pnls) / len(pnls)
            avg_r, _, _ = risk_statistics(r_multiples)
            win_rate = sum(value > 0.0 for value in pnls) * 100.0 / len(pnls)
            grid_results[(sl_mult, tp_mult)] = {
                "sl": sl_mult,
                "tp": tp_mult,
                "ev": ev,
                "win_rate": win_rate,
                "total_pnl": sum(pnls),
                "trades": len(pnls),
                "avg_r": avg_r,
                "ambiguous": ambiguous_count,
                "exit_mode": exit_mode,
            }
    return select_robust_grid_result(grid_results, grid)


def anchored_walk_forward_statistics(
    trades: list[tuple[int, int]],
    bars: list[dict],
    atr_values: list[float | None],
    train_days: set[str],
    validation_days: set[str],
    direction: str,
    grid: list[float],
    notional: float,
    cost: float,
    min_plateau_positive_pct: float,
    fold_count: int = 3,
    exit_mode: str = "fixed_tp",
) -> tuple[float, float, float, int]:
    training_days = set(train_days)
    fold_results: list[float] = []
    selected_parameters: list[tuple[float, float]] = []
    for fold_days in split_days_into_folds(validation_days, fold_count):
        best = optimize_robust_sl_tp(
            trades, bars, atr_values, training_days, direction, grid, notional, cost, exit_mode
        )
        if (
            best is None
            or best["plateau_avg_r"] <= 0.0
            or best["plateau_positive_pct"] < min_plateau_positive_pct
        ):
            fold_results.append(0.0)
            training_days.update(fold_days)
            continue
        _, fold_rs, _, _ = simulate_candidate_period_details(
            trades,
            bars,
            atr_values,
            fold_days,
            direction,
            best["sl"],
            best["tp"],
            notional,
            cost,
            exit_mode=exit_mode,
        )
        fold_results.append(sum(fold_rs) / len(fold_rs) if fold_rs else 0.0)
        selected_parameters.append((float(best["sl"]), float(best["tp"])))
        training_days.update(fold_days)
    if not fold_results:
        return 0.0, 0.0, 0.0, 0
    positive_pct = 100.0 * sum(value > 0.0 for value in fold_results) / len(fold_results)
    parameter_stability_pct = 0.0
    if selected_parameters:
        counts: dict[tuple[float, float], int] = defaultdict(int)
        for value in selected_parameters:
            counts[value] += 1
        parameter_stability_pct = 100.0 * max(counts.values()) / len(selected_parameters)
    return positive_pct, min(fold_results), parameter_stability_pct, len(fold_results)


def write_portfolio_backtest(output_path: Path, events: list[dict], settings: dict) -> tuple[Path, Path, dict]:
    summary_path = output_path.with_name(f"{output_path.stem}_portfolio.csv")
    trades_path = output_path.with_name(f"{output_path.stem}_portfolio_trades.csv")
    starting_equity = float(settings["backtest_starting_equity_usd"])
    equity = starting_equity
    peak_equity = equity
    max_drawdown_pct = 0.0
    active: list[tuple[int, int, dict]] = []
    active_by_symbol: dict[str, int] = defaultdict(int)
    active_risk_usd = 0.0
    realized_by_day: dict[str, float] = defaultdict(float)
    accepted_rows: list[dict] = []
    rejected_conflict = 0
    rejected_risk = 0
    rejected_daily_loss = 0
    sequence = 0

    def settle(event: dict) -> None:
        nonlocal equity, peak_equity, max_drawdown_pct, active_risk_usd
        pnl_usd = float(event["pnl_usd"])
        equity += pnl_usd
        peak_equity = max(peak_equity, equity)
        if peak_equity > 0.0:
            max_drawdown_pct = max(max_drawdown_pct, (peak_equity - equity) * 100.0 / peak_equity)
        active_risk_usd = max(0.0, active_risk_usd - float(event["risk_usd"]))
        active_by_symbol[event["symbol"]] = max(0, active_by_symbol[event["symbol"]] - 1)
        exit_day = datetime.fromtimestamp(int(event["exit_time_ms"]) / 1000.0, tz=timezone.utc).date().isoformat()
        realized_by_day[exit_day] += pnl_usd
        event["equity_after_usd"] = round(equity, 2)
        accepted_rows.append(event)

    period_events = [item for item in events if "test_period_start_ms" in item and "test_period_end_ms" in item]
    if period_events:
        common_start_ms = max(int(item["test_period_start_ms"]) for item in period_events)
        common_end_ms = min(int(item["test_period_end_ms"]) for item in period_events)
    else:
        common_start_ms = min((int(item["entry_time_ms"]) for item in events), default=0)
        common_end_ms = max((int(item["exit_time_ms"]) for item in events), default=0)
    common_events = [
        item
        for item in events
        if common_start_ms <= int(item["entry_time_ms"])
        and int(item["exit_time_ms"]) <= common_end_ms
    ]
    ordered_events = sorted(
        common_events,
        key=lambda item: (
            int(item["entry_time_ms"]),
            -float(item.get("priority_score", item.get("validation_avg_r", 0.0))),
            str(item.get("candidate", "")),
        ),
    )
    for source_event in ordered_events:
        entry_time_ms = int(source_event["entry_time_ms"])
        while active and active[0][0] <= entry_time_ms:
            _, _, finished = heapq.heappop(active)
            settle(finished)

        symbol = str(source_event["symbol"])
        entry_day = datetime.fromtimestamp(entry_time_ms / 1000.0, tz=timezone.utc).date().isoformat()
        max_daily_loss = equity * float(settings["max_daily_loss_pct"]) / 100.0
        if realized_by_day[entry_day] <= -max_daily_loss:
            rejected_daily_loss += 1
            continue
        if len(active) >= int(settings["max_open_positions"]) or active_by_symbol[symbol] >= int(settings["max_positions_per_symbol"]):
            rejected_conflict += 1
            continue

        risk_usd = equity * float(settings["risk_per_trade_pct"]) / 100.0
        max_total_risk = equity * float(settings["max_total_risk_pct"]) / 100.0
        if risk_usd <= 0.0 or active_risk_usd + risk_usd > max_total_risk + 1e-9:
            rejected_risk += 1
            continue

        event = dict(source_event)
        event["risk_usd"] = round(risk_usd, 6)
        event["pnl_usd"] = round(float(event["r_multiple"]) * risk_usd, 6)
        event["equity_before_usd"] = round(equity, 2)
        event["equity_after_usd"] = ""
        sequence += 1
        active_risk_usd += risk_usd
        active_by_symbol[symbol] += 1
        heapq.heappush(active, (int(event["exit_time_ms"]), sequence, event))

    while active:
        _, _, finished = heapq.heappop(active)
        settle(finished)

    accepted_rows.sort(key=lambda item: (int(item["exit_time_ms"]), int(item["entry_time_ms"])))
    wins = sum(float(item["pnl_usd"]) > 0.0 for item in accepted_rows)
    gross_profit = sum(max(0.0, float(item["pnl_usd"])) for item in accepted_rows)
    gross_loss = abs(sum(min(0.0, float(item["pnl_usd"])) for item in accepted_rows))
    summary = {
        "common_oos_start_utc": datetime.fromtimestamp(common_start_ms / 1000.0, tz=timezone.utc).date().isoformat() if common_start_ms else "",
        "common_oos_end_utc": datetime.fromtimestamp(common_end_ms / 1000.0, tz=timezone.utc).date().isoformat() if common_end_ms else "",
        "starting_equity_usd": round(starting_equity, 2),
        "ending_equity_usd": round(equity, 2),
        "net_profit_usd": round(equity - starting_equity, 2),
        "return_pct": round((equity - starting_equity) * 100.0 / starting_equity, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "trades": len(accepted_rows),
        "win_rate_pct": round(wins * 100.0 / len(accepted_rows), 2) if accepted_rows else 0.0,
        "average_r": round(sum(float(item["r_multiple"]) for item in accepted_rows) / len(accepted_rows), 4) if accepted_rows else 0.0,
        "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss > 0.0 else ("inf" if gross_profit > 0.0 else 0.0),
        "rejected_symbol_or_position_limit": rejected_conflict,
        "rejected_total_risk": rejected_risk,
        "rejected_daily_loss": rejected_daily_loss,
    }
    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary), delimiter=";")
        writer.writeheader()
        writer.writerow(summary)
    trade_fields = [
        "entry_time_ms", "exit_time_ms", "symbol", "timeframe", "candidate", "direction",
        "r_multiple", "risk_usd", "pnl_usd", "equity_before_usd", "equity_after_usd",
    ]
    with trades_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=trade_fields, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(accepted_rows)
    return summary_path, trades_path, summary


def backtest_basket(settings_path: Path, basket_path: Path, output_path: Path) -> int:
    settings = read_settings(settings_path)
    candidates = read_basket(basket_path)
    if not candidates:
        log("Корзина пуста.")
        return 2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_dir = Path(settings.get("cache_data_dir", settings_path.parent))
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    lot_notional = max(1.0, float(settings.get("lot_notional_usd", 100000.0)))
    commission_per_lot = float(settings.get("commission_per_lot_usd", 7.0))
    commission_per_trade = commission_per_lot * (notional / lot_notional)
    spread_bps = max(0.0, float(settings.get("backtest_spread_bps", 0.8)))
    slippage_bps = max(0.0, float(settings.get("backtest_slippage_bps", 0.2)))
    stressed_cost = commission_per_trade + notional * (spread_bps + slippage_bps) * 0.0001
    grid = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    exit_mode = str(settings.get("backtest_exit_mode", "fixed_tp"))
    exit_label = "SL + ATR trailing" if exit_mode == "atr_trailing" else "SL/TP"
    rows = []
    portfolio_events: list[dict] = []

    prepared: list[dict] = []
    bars_cache: dict[tuple[str, str, str], list[dict]] = {}
    for index, candidate in enumerate(candidates, start=1):
        clear_candidate_backtest(candidate)
        symbol = str(candidate.get("symbol", ""))
        timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
        progress(2 + 10 * (index - 1) / max(1, len(candidates)), f"Подготовка сигналов {index}/{len(candidates)}: {symbol}")
        if str(candidate.get("analysis_mode", "")).lower() in ("pattern_search", "flag_patterns", "sharp_sweeps", "level_acceptance", "context_patterns", "ev_patterns", "trend_reversal", "mtf_reversal", "trend_following"):
            # This mode deliberately does not optimize exits. Keep the
            # candidate visible in the basket, but make the boundary explicit
            # so it cannot silently turn into an SL/TP or live-trading signal.
            prepared.append(
                {
                    "candidate": candidate,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "bars": [],
                    "trades": [],
                    "train_days": set(),
                    "validation_days": set(),
                    "test_days": set(),
                    "manual_sl_tp": True,
                }
            )
            continue
        history_key = (symbol.upper(), timeframe, str(candidate.get("source", "")).upper())
        if history_key not in bars_cache:
            bars_cache[history_key] = load_bars_for_candidate(candidate, settings, data_dir)
        bars = bars_cache[history_key]
        related_bars: list[dict] | None = None
        if str(candidate.get("analysis_mode", "")).lower() == "cross_asset_lead_lag":
            leader_symbol = str(candidate.get("leader_symbol", "")).upper()
            leader_key = (leader_symbol, timeframe, str(candidate.get("source", "")).upper())
            if leader_key not in bars_cache:
                leader_candidate = dict(candidate)
                leader_candidate["symbol"] = leader_symbol
                bars_cache[leader_key] = load_bars_for_candidate(leader_candidate, settings, data_dir)
            related_bars = bars_cache[leader_key]
        trades = candidate_trades(candidate, bars, settings, related_bars)
        train_days, validation_days, test_days = candidate_day_split(candidate, bars, settings)
        prepared.append(
            {
                "candidate": candidate,
                "symbol": symbol,
                "timeframe": timeframe,
                "bars": bars,
                "trades": trades,
                "train_days": train_days,
                "validation_days": validation_days,
                "test_days": test_days,
            }
        )

    signal_sets = [
        pretest_signal_times(
            item["trades"], item["bars"], item["train_days"], item["validation_days"]
        ) if item["bars"] else set()
        for item in prepared
    ]
    duplicate_map = pretest_duplicate_map(
        candidates,
        signal_sets,
        float(settings["backtest_max_pretest_jaccard"]),
        float(settings["backtest_max_pretest_containment"]),
    )

    atr_cache: dict[tuple[int, int], list[float | None]] = {}
    for prepared_index, item in enumerate(prepared):
        candidate = item["candidate"]
        symbol = item["symbol"]
        timeframe = item["timeframe"]
        bars = item["bars"]
        trades = item["trades"]
        train_days = item["train_days"]
        validation_days = item["validation_days"]
        test_days = item["test_days"]
        if item.get("manual_sl_tp"):
            candidate["backtest_status"] = "manual_sl_tp"
            candidate["backtest_strength"] = "research_only"
            rows.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "window": candidate.get("window", ""),
                    "direction": candidate.get("direction", ""),
                    "exit_mode": "manual",
                    "trades": "",
                    "sl_atr": "",
                    "tp_atr": "",
                    "trailing_atr": "",
                    "ev_usd": "",
                    "win_rate": "",
                    "total_pnl_usd": "",
                    "validation_trades": "",
                    "validation_ev_usd": "",
                    "validation_win_rate": "",
                    "validation_avg_r": "",
                    "validation_positive_folds_pct": "",
                    "validation_worst_fold_r": "",
                    "validation_folds": "",
                    "walk_forward_positive_pct": "",
                    "walk_forward_worst_r": "",
                    "walk_forward_parameter_stability_pct": "",
                    "walk_forward_folds": "",
                    "plateau_avg_r": "",
                    "plateau_positive_pct": "",
                    "plateau_neighbors": "",
                    "test_trades": "",
                    "test_ev_usd": "",
                    "test_win_rate": "",
                    "test_avg_r": "",
                    "test_profit_factor": "",
                    "test_max_drawdown_r": "",
                    "test_avg_r_ci_low": "",
                    "test_avg_r_ci_high": "",
                    "test_effective_trades": "",
                    "test_bootstrap_block_length": "",
                    "test_block_ci_low": "",
                    "test_block_ci_high": "",
                    "test_positive_folds_pct": "",
                    "test_worst_fold_r": "",
                    "test_folds": "",
                    "test_stress_avg_r": "",
                    "strength": "research_only",
                    "ambiguous_test_trades": "",
                }
            )
            continue
        if prepared_index in duplicate_map:
            kept_index, jaccard, containment = duplicate_map[prepared_index]
            candidate["backtest_status"] = "pretest_duplicate"
            candidate["backtest_duplicate_of"] = candidate_identity(candidates[kept_index])
            candidate["backtest_duplicate_jaccard"] = round(jaccard, 4)
            candidate["backtest_duplicate_containment"] = round(containment, 4)
            continue

        progress(
            12 + 83 * prepared_index / max(1, len(prepared)),
            f"Бэктест {exit_label} {prepared_index + 1}/{len(prepared)}: {symbol}",
        )
        tf_minutes = TF_MINUTES.get(timeframe, 60)
        atr_key = (id(bars), tf_minutes)
        if atr_key not in atr_cache:
            atr_cache[atr_key] = compute_atr_price_values(bars, tf_minutes) if bars else []
        atr_values = atr_cache[atr_key]
        direction = str(candidate.get("direction", "LONG")).upper()
        signature = candidate_backtest_signature(candidate, settings, bars)

        if not bars or not trades or not train_days or not validation_days or not test_days:
            candidate["backtest_status"] = "insufficient_data"
            continue

        best = optimize_robust_sl_tp(
            trades, bars, atr_values, train_days, direction, grid, notional, stressed_cost, exit_mode
        )

        if best is not None and best["ev"] > 0.0:
            if (
                best["plateau_avg_r"] <= 0.0
                or best["plateau_positive_pct"] < float(settings["backtest_min_plateau_positive_pct"])
            ):
                candidate["backtest_status"] = "parameter_unstable"
                continue
            validation_pnls, validation_rs, _, _ = simulate_candidate_period_details(
                trades,
                bars,
                atr_values,
                validation_days,
                direction,
                best["sl"],
                best["tp"],
                notional,
                stressed_cost,
                exit_mode=exit_mode,
            )
            validation_ev, validation_win_rate, _ = pnl_summary(validation_pnls)
            validation_avg_r, _, _ = risk_statistics(validation_rs)
            validation_positive_folds_pct, validation_worst_fold_r, validation_fold_count = period_fold_r_statistics(
                trades,
                bars,
                atr_values,
                validation_days,
                direction,
                best["sl"],
                best["tp"],
                notional,
                stressed_cost,
                3,
                exit_mode,
            )
            (
                walk_forward_positive_pct,
                walk_forward_worst_r,
                walk_forward_parameter_stability_pct,
                walk_forward_fold_count,
            ) = anchored_walk_forward_statistics(
                trades,
                bars,
                atr_values,
                train_days,
                validation_days,
                direction,
                grid,
                notional,
                stressed_cost,
                float(settings["backtest_min_plateau_positive_pct"]),
                3,
                exit_mode,
            )
            if (
                not validation_pnls
                or validation_ev <= 0.0
                or validation_avg_r <= 0.0
                or validation_positive_folds_pct < float(settings["backtest_min_validation_positive_folds_pct"])
                or walk_forward_positive_pct < float(settings["backtest_min_validation_positive_folds_pct"])
            ):
                candidate["backtest_status"] = "validation_failed"
                continue

            test_pnls, test_rs, test_ambiguous, test_outcomes = simulate_candidate_period_details(
                trades,
                bars,
                atr_values,
                test_days,
                direction,
                best["sl"],
                best["tp"],
                notional,
                stressed_cost,
                include_outcomes=True,
                exit_mode=exit_mode,
            )
            test_ev, test_win_rate, _ = pnl_summary(test_pnls)
            test_avg_r, test_profit_factor, test_max_drawdown_r = risk_statistics(test_rs)
            test_avg_r_ci_low, test_avg_r_ci_high = mean_confidence_interval(test_rs)
            test_effective_trades = effective_nonoverlapping_count(test_outcomes)
            bootstrap_block_length = max(1, int(math.ceil(len(test_rs) / max(1, test_effective_trades))))
            bootstrap_seed = int(signature[:16], 16)
            test_block_ci_low, test_block_ci_high = block_bootstrap_mean_ci(
                test_rs,
                bootstrap_block_length,
                int(settings["backtest_bootstrap_samples"]),
                bootstrap_seed,
            )
            test_positive_folds_pct, test_worst_fold_r, test_fold_count = period_fold_r_statistics(
                trades,
                bars,
                atr_values,
                test_days,
                direction,
                best["sl"],
                best["tp"],
                notional,
                stressed_cost,
                4,
                exit_mode,
            )
            _, stress_rs, _, _ = simulate_candidate_period_details(
                trades,
                bars,
                atr_values,
                test_days,
                direction,
                best["sl"],
                best["tp"],
                notional,
                stressed_cost * 2.0,
                exit_mode=exit_mode,
            )
            test_stress_avg_r, _, _ = risk_statistics(stress_rs)
            if not test_pnls or test_ev <= 0.0 or test_avg_r <= 0.0:
                candidate["backtest_status"] = "test_failed"
                candidate["backtest_test_ev_usd"] = round(test_ev, 2)
                candidate["backtest_test_win_rate"] = round(test_win_rate, 2)
                candidate["backtest_test_trades"] = len(test_pnls)
                candidate["backtest_ambiguous_trades"] = test_ambiguous
                continue
            candidate["backtest_exit_mode"] = exit_mode
            candidate["backtest_sl_atr"] = round(best["sl"], 4)
            if exit_mode == "atr_trailing":
                candidate["backtest_tp_atr"] = ""
                candidate["backtest_trailing_atr"] = round(best["tp"], 4)
            else:
                candidate["backtest_tp_atr"] = round(best["tp"], 4)
                candidate["backtest_trailing_atr"] = ""
            candidate["backtest_ev_usd"] = round(best["ev"], 2)
            candidate["backtest_win_rate"] = round(best["win_rate"], 2)
            candidate["backtest_trades"] = int(best["trades"])
            candidate["backtest_total_pnl_usd"] = round(best["total_pnl"], 2)
            candidate["backtest_validation_ev_usd"] = round(validation_ev, 2)
            candidate["backtest_validation_win_rate"] = round(validation_win_rate, 2)
            candidate["backtest_validation_trades"] = len(validation_pnls)
            candidate["backtest_validation_avg_r"] = round(validation_avg_r, 4)
            candidate["backtest_validation_positive_folds_pct"] = round(validation_positive_folds_pct, 2)
            candidate["backtest_validation_worst_fold_r"] = round(validation_worst_fold_r, 4)
            candidate["backtest_walk_forward_positive_pct"] = round(walk_forward_positive_pct, 2)
            candidate["backtest_walk_forward_worst_r"] = round(walk_forward_worst_r, 4)
            candidate["backtest_walk_forward_parameter_stability_pct"] = round(walk_forward_parameter_stability_pct, 2)
            candidate["backtest_parameter_plateau_avg_r"] = round(best["plateau_avg_r"], 4)
            candidate["backtest_parameter_plateau_positive_pct"] = round(best["plateau_positive_pct"], 2)
            candidate["backtest_test_ev_usd"] = round(test_ev, 2)
            candidate["backtest_test_win_rate"] = round(test_win_rate, 2)
            candidate["backtest_test_trades"] = len(test_pnls)
            candidate["backtest_ambiguous_trades"] = test_ambiguous
            candidate["backtest_test_avg_r"] = round(test_avg_r, 4)
            candidate["backtest_test_profit_factor"] = round(test_profit_factor, 4) if math.isfinite(test_profit_factor) else "inf"
            candidate["backtest_test_max_drawdown_r"] = round(test_max_drawdown_r, 4)
            candidate["backtest_test_avg_r_ci_low"] = round(test_avg_r_ci_low, 4)
            candidate["backtest_test_avg_r_ci_high"] = round(test_avg_r_ci_high, 4)
            candidate["backtest_test_effective_trades"] = test_effective_trades
            candidate["backtest_test_block_ci_low"] = round(test_block_ci_low, 4)
            candidate["backtest_test_block_ci_high"] = round(test_block_ci_high, 4)
            candidate["backtest_test_positive_folds_pct"] = round(test_positive_folds_pct, 2)
            candidate["backtest_test_worst_fold_r"] = round(test_worst_fold_r, 4)
            candidate["backtest_test_stress_avg_r"] = round(test_stress_avg_r, 4)
            confirmed = (
                test_effective_trades >= int(settings["backtest_min_effective_trades"])
                and test_block_ci_low > 0.0
                and test_profit_factor >= float(settings["backtest_min_test_profit_factor"])
                and test_positive_folds_pct >= float(settings["backtest_min_test_positive_folds_pct"])
                and test_stress_avg_r > 0.0
            )
            candidate["backtest_strength"] = "confirmed" if confirmed else "unconfirmed"
            candidate["backtest_signature"] = signature
            candidate["backtest_status"] = "valid"
            rows.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "window": candidate.get("window", ""),
                    "direction": direction,
                    "exit_mode": exit_mode,
                    "trades": best["trades"],
                    "sl_atr": best["sl"],
                    "tp_atr": best["tp"] if exit_mode == "fixed_tp" else "",
                    "trailing_atr": best["tp"] if exit_mode == "atr_trailing" else "",
                    "ev_usd": round(best["ev"], 2),
                    "win_rate": round(best["win_rate"], 2),
                    "total_pnl_usd": round(best["total_pnl"], 2),
                    "validation_trades": len(validation_pnls),
                    "validation_ev_usd": round(validation_ev, 2),
                    "validation_win_rate": round(validation_win_rate, 2),
                    "validation_avg_r": round(validation_avg_r, 4),
                    "validation_positive_folds_pct": round(validation_positive_folds_pct, 2),
                    "validation_worst_fold_r": round(validation_worst_fold_r, 4),
                    "validation_folds": validation_fold_count,
                    "walk_forward_positive_pct": round(walk_forward_positive_pct, 2),
                    "walk_forward_worst_r": round(walk_forward_worst_r, 4),
                    "walk_forward_parameter_stability_pct": round(walk_forward_parameter_stability_pct, 2),
                    "walk_forward_folds": walk_forward_fold_count,
                    "plateau_avg_r": round(best["plateau_avg_r"], 4),
                    "plateau_positive_pct": round(best["plateau_positive_pct"], 2),
                    "plateau_neighbors": best["plateau_neighbors"],
                    "test_trades": len(test_pnls),
                    "test_ev_usd": round(test_ev, 2),
                    "test_win_rate": round(test_win_rate, 2),
                    "test_avg_r": round(test_avg_r, 4),
                    "test_profit_factor": round(test_profit_factor, 4) if math.isfinite(test_profit_factor) else "inf",
                    "test_max_drawdown_r": round(test_max_drawdown_r, 4),
                    "test_avg_r_ci_low": round(test_avg_r_ci_low, 4),
                    "test_avg_r_ci_high": round(test_avg_r_ci_high, 4),
                    "test_effective_trades": test_effective_trades,
                    "test_bootstrap_block_length": bootstrap_block_length,
                    "test_block_ci_low": round(test_block_ci_low, 4),
                    "test_block_ci_high": round(test_block_ci_high, 4),
                    "test_positive_folds_pct": round(test_positive_folds_pct, 2),
                    "test_worst_fold_r": round(test_worst_fold_r, 4),
                    "test_folds": test_fold_count,
                    "test_stress_avg_r": round(test_stress_avg_r, 4),
                    "strength": candidate["backtest_strength"],
                    "ambiguous_test_trades": test_ambiguous,
                }
            )
            test_bar_times = [
                int(bar["time"])
                for bar in bars
                if bar_day_minute(bar)[0] in test_days
            ]
            test_period_start_ms = min(test_bar_times)
            test_period_end_ms = max(test_bar_times) + tf_minutes * 60 * 1000
            for outcome in test_outcomes:
                portfolio_events.append(
                    {
                        "entry_time_ms": int(bars[outcome["entry_idx"]]["time"]),
                        "exit_time_ms": int(bars[outcome["exit_idx"]]["time"]) + tf_minutes * 60 * 1000,
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "candidate": candidate.get("window", ""),
                        "direction": direction,
                        "r_multiple": round(float(outcome["r_multiple"]), 8),
                        "validation_avg_r": validation_avg_r,
                        "priority_score": candidate_priority_score(candidate),
                        "strength": candidate["backtest_strength"],
                        "test_period_start_ms": test_period_start_ms,
                        "test_period_end_ms": test_period_end_ms,
                    }
                )
        elif best is None:
            candidate["backtest_status"] = "no_trades"
        else:
            candidate["backtest_status"] = "train_failed"

    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "symbol", "timeframe", "window", "direction", "exit_mode", "trades", "sl_atr", "tp_atr", "trailing_atr",
            "ev_usd", "win_rate", "total_pnl_usd", "validation_trades", "validation_ev_usd",
            "validation_win_rate", "validation_avg_r", "validation_positive_folds_pct",
            "validation_worst_fold_r", "validation_folds", "walk_forward_positive_pct",
            "walk_forward_worst_r", "walk_forward_parameter_stability_pct", "walk_forward_folds",
            "plateau_avg_r", "plateau_positive_pct",
            "plateau_neighbors", "test_trades", "test_ev_usd", "test_win_rate", "test_avg_r",
            "test_profit_factor", "test_max_drawdown_r", "test_avg_r_ci_low", "test_avg_r_ci_high",
            "test_effective_trades", "test_bootstrap_block_length", "test_block_ci_low",
            "test_block_ci_high", "test_positive_folds_pct", "test_worst_fold_r", "test_folds",
            "test_stress_avg_r", "strength", "ambiguous_test_trades",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    write_basket(basket_path, candidates)
    portfolio_summary_path, portfolio_trades_path, portfolio_summary = write_portfolio_backtest(
        output_path, portfolio_events, settings
    )
    confirmed_prefix = output_path.with_name(f"{output_path.stem}_confirmed.csv")
    confirmed_summary_path, confirmed_trades_path, confirmed_summary = write_portfolio_backtest(
        confirmed_prefix,
        [event for event in portfolio_events if event.get("strength") == "confirmed"],
        settings,
    )
    progress(100, "Бэктест корзины готов")
    confirmed_count = sum(candidate.get("backtest_strength") == "confirmed" for candidate in candidates)
    log(
        f"Бэктест готов. Кандидатов: {len(candidates)}, исследовательских положительных: {len(rows)}, "
        f"предтестовых дублей исключено: {len(duplicate_map)}, "
        f"подтвержденных для автотрейда: {confirmed_count}."
    )
    log(f"CSV: {output_path}")
    log(f"Портфель OOS: {portfolio_summary_path}")
    log(f"Сделки портфеля OOS: {portfolio_trades_path}")
    log(
        f"Портфель OOS: {portfolio_summary['trades']} сделок, "
        f"доходность {portfolio_summary['return_pct']}%, "
        f"макс. просадка {portfolio_summary['max_drawdown_pct']}%."
    )
    log(f"Торговый портфель подтвержденных кандидатов: {confirmed_summary_path}")
    log(f"Сделки подтвержденного портфеля: {confirmed_trades_path}")
    log(
        f"Подтвержденный портфель OOS: {confirmed_summary['trades']} сделок, "
        f"доходность {confirmed_summary['return_pct']}%."
    )
    return 0 if rows else 2


def replicate_frozen_basket(
    settings_path: Path,
    basket_path: Path,
    cache_root: Path,
    output_path: Path,
    start_text: str,
    end_text: str,
) -> int:
    settings = read_settings(settings_path)
    candidates = read_basket(basket_path)
    if not candidates:
        log("Репликация: корзина пуста.")
        return 2

    start_dt = parse_date_bound(start_text, is_end=False)
    end_dt = parse_date_bound(end_text, is_end=True)
    if start_dt is None or end_dt is None or start_dt >= end_dt:
        raise ValueError("Репликация требует корректный период --start/--end в формате YYYY-MM-DD.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    yearly_path = output_path.with_name(f"{output_path.stem}_yearly.csv")
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    lot_notional = max(1.0, float(settings.get("lot_notional_usd", 100000.0)))
    commission = float(settings.get("commission_per_lot_usd", 7.0)) * (notional / lot_notional)
    spread_bps = max(0.0, float(settings.get("backtest_spread_bps", 0.8)))
    slippage_bps = max(0.0, float(settings.get("backtest_slippage_bps", 0.2)))
    cost = commission + notional * (spread_bps + slippage_bps) * 0.0001
    bootstrap_samples = int(settings.get("backtest_bootstrap_samples", 2000))

    fields = [
        "replication_id", "symbol", "timeframe", "window", "direction", "exit_mode",
        "period_start", "period_end", "bars", "signals", "trades", "effective_trades",
        "sl_atr", "tp_atr", "trailing_atr", "ev_usd", "win_rate_pct", "avg_r",
        "profit_factor", "max_drawdown_r", "mean_ci_low", "mean_ci_high",
        "block_length", "block_ci_low", "block_ci_high", "folds", "positive_folds_pct",
        "worst_fold_r", "active_years", "positive_years_pct", "worst_year_r",
        "stress_avg_r", "ambiguous_trades", "replicated",
    ]
    yearly_fields = ["replication_id", "symbol", "year", "trades", "avg_r", "profit_factor"]
    rows: list[dict] = []
    yearly_rows: list[dict] = []

    for index, candidate in enumerate(candidates, start=1):
        symbol = str(candidate.get("symbol", "")).upper()
        timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
        progress(5 + 90 * (index - 1) / max(1, len(candidates)), f"Репликация {index}/{len(candidates)}: {symbol} {timeframe}")
        bars = filter_bars_by_period(read_mt5_cache(cache_root, symbol, timeframe), start_dt, end_dt)
        if not bars:
            rows.append({
                "replication_id": candidate.get("replication_id", candidate_identity(candidate)),
                "symbol": symbol,
                "timeframe": timeframe,
                "window": candidate.get("window", ""),
                "direction": candidate.get("direction", ""),
                "exit_mode": candidate.get("backtest_exit_mode", "fixed_tp"),
                "period_start": start_text,
                "period_end": end_text,
                "replicated": "no_data",
            })
            continue

        trades = candidate_trades(candidate, bars, settings)
        days = {bar_day_minute(bar)[0] for bar in bars}
        direction = str(candidate.get("direction", "LONG")).upper()
        exit_mode = str(candidate.get("backtest_exit_mode", "fixed_tp")).lower()
        sl_mult = float(candidate.get("backtest_sl_atr") or 0.0)
        if exit_mode == "atr_trailing":
            tp_mult = float(candidate.get("backtest_trailing_atr") or 0.0)
        else:
            tp_mult = float(candidate.get("backtest_tp_atr") or 0.0)
        if sl_mult <= 0.0 or tp_mult <= 0.0:
            raise ValueError(f"Репликация {symbol}: отсутствуют замороженные параметры выхода.")

        atr_values = compute_atr_price_values(bars, TF_MINUTES.get(timeframe, 60))
        pnls, r_values, ambiguous, outcomes = simulate_candidate_period_details(
            trades,
            bars,
            atr_values,
            days,
            direction,
            sl_mult,
            tp_mult,
            notional,
            cost,
            include_outcomes=True,
            exit_mode=exit_mode,
        )
        avg_r, profit_factor, max_drawdown_r = risk_statistics(r_values)
        mean_ci_low, mean_ci_high = mean_confidence_interval(r_values)
        effective_trades = effective_nonoverlapping_count(outcomes)
        block_length = max(1, int(math.ceil(len(r_values) / max(1, effective_trades))))
        seed_text = f"{candidate.get('replication_id', candidate_identity(candidate))}|{start_text}|{end_text}"
        bootstrap_seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16], 16)
        block_ci_low, block_ci_high = block_bootstrap_mean_ci(
            r_values, block_length, bootstrap_samples, bootstrap_seed
        )
        fold_count = max(1, min(10, len({day[:4] for day in days})))
        positive_folds_pct, worst_fold_r, actual_folds = period_fold_r_statistics(
            trades,
            bars,
            atr_values,
            days,
            direction,
            sl_mult,
            tp_mult,
            notional,
            cost,
            fold_count,
            exit_mode,
        )
        _, stress_r_values, _, _ = simulate_candidate_period_details(
            trades,
            bars,
            atr_values,
            days,
            direction,
            sl_mult,
            tp_mult,
            notional,
            cost * 2.0,
            exit_mode=exit_mode,
        )
        stress_avg_r, _, _ = risk_statistics(stress_r_values)

        yearly_values: dict[str, list[float]] = defaultdict(list)
        for outcome in outcomes:
            year = bar_day_minute(bars[int(outcome["entry_idx"])])[0][:4]
            yearly_values[year].append(float(outcome["r_multiple"]))
        for year in sorted(yearly_values):
            year_avg_r, year_pf, _ = risk_statistics(yearly_values[year])
            yearly_rows.append({
                "replication_id": candidate.get("replication_id", candidate_identity(candidate)),
                "symbol": symbol,
                "year": year,
                "trades": len(yearly_values[year]),
                "avg_r": round(year_avg_r, 6),
                "profit_factor": round(year_pf, 6) if math.isfinite(year_pf) else "inf",
            })
        year_averages = [sum(values) / len(values) for values in yearly_values.values() if values]
        positive_years_pct = (
            100.0 * sum(value > 0.0 for value in year_averages) / len(year_averages)
            if year_averages else 0.0
        )
        worst_year_r = min(year_averages) if year_averages else 0.0
        replicated = (
            effective_trades >= int(settings["backtest_min_effective_trades"])
            and avg_r > 0.0
            and block_ci_low > 0.0
            and profit_factor >= float(settings["backtest_min_test_profit_factor"])
            and positive_folds_pct >= float(settings["backtest_min_test_positive_folds_pct"])
            and positive_years_pct >= float(settings["backtest_min_test_positive_folds_pct"])
            and stress_avg_r > 0.0
        )
        rows.append({
            "replication_id": candidate.get("replication_id", candidate_identity(candidate)),
            "symbol": symbol,
            "timeframe": timeframe,
            "window": candidate.get("window", ""),
            "direction": direction,
            "exit_mode": exit_mode,
            "period_start": bar_day_minute(bars[0])[0],
            "period_end": bar_day_minute(bars[-1])[0],
            "bars": len(bars),
            "signals": len(trades),
            "trades": len(r_values),
            "effective_trades": effective_trades,
            "sl_atr": sl_mult,
            "tp_atr": tp_mult if exit_mode == "fixed_tp" else "",
            "trailing_atr": tp_mult if exit_mode == "atr_trailing" else "",
            "ev_usd": round(sum(pnls) / len(pnls), 4) if pnls else 0.0,
            "win_rate_pct": round(100.0 * sum(value > 0.0 for value in pnls) / len(pnls), 2) if pnls else 0.0,
            "avg_r": round(avg_r, 6),
            "profit_factor": round(profit_factor, 6) if math.isfinite(profit_factor) else "inf",
            "max_drawdown_r": round(max_drawdown_r, 6),
            "mean_ci_low": round(mean_ci_low, 6),
            "mean_ci_high": round(mean_ci_high, 6),
            "block_length": block_length,
            "block_ci_low": round(block_ci_low, 6),
            "block_ci_high": round(block_ci_high, 6),
            "folds": actual_folds,
            "positive_folds_pct": round(positive_folds_pct, 2),
            "worst_fold_r": round(worst_fold_r, 6),
            "active_years": len(year_averages),
            "positive_years_pct": round(positive_years_pct, 2),
            "worst_year_r": round(worst_year_r, 6),
            "stress_avg_r": round(stress_avg_r, 6),
            "ambiguous_trades": ambiguous,
            "replicated": "yes" if replicated else "no",
        })

    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with yearly_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=yearly_fields, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(yearly_rows)

    progress(100, "Внешняя репликация готова")
    replicated_count = sum(row.get("replicated") == "yes" for row in rows)
    log(f"Репликация готова. Проверено: {len(rows)}, подтверждено: {replicated_count}.")
    log(f"CSV: {output_path}")
    log(f"Годовые результаты: {yearly_path}")
    return 0 if replicated_count else 2


def round_volume_down_or_none(volume: float, info) -> float | None:
    volume_min = float(getattr(info, "volume_min", 0.01) or 0.01)
    volume_max = float(getattr(info, "volume_max", 100.0) or 100.0)
    volume_step = float(getattr(info, "volume_step", 0.01) or 0.01)
    if not math.isfinite(volume) or volume < volume_min:
        return None
    steps = math.floor(min(volume, volume_max) / volume_step + 1e-12)
    rounded = steps * volume_step
    return round(rounded, 8) if rounded >= volume_min else None


def demo_ic_markets_guard() -> tuple[bool, str]:
    account = mt5.account_info()
    terminal = mt5.terminal_info()
    if account is None or terminal is None:
        return False, f"нет account_info/terminal_info: {mt5.last_error()}"
    broker_text = normalize_base(f"{getattr(account, 'server', '')} {getattr(account, 'company', '')}")
    if "ICMARKET" not in broker_text:
        return False, f"счет не принадлежит IC Markets: server={getattr(account, 'server', '')}, company={getattr(account, 'company', '')}"
    demo_mode = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
    if int(getattr(account, "trade_mode", -1)) != int(demo_mode):
        return False, f"разрешен только DEMO-счет IC Markets; текущий trade_mode={getattr(account, 'trade_mode', None)}"
    if not bool(getattr(account, "trade_allowed", False)):
        return False, "торговля запрещена настройками demo-счета"
    if not bool(getattr(terminal, "trade_allowed", False)):
        return False, "AutoTrading запрещен в терминале IC Markets"
    return True, f"IC Markets DEMO подтвержден: {getattr(account, 'login', '')}, {getattr(account, 'server', '')}"


def symbol_filling_type(info):
    filling_mode = int(getattr(info, "filling_mode", 0) or 0)
    symbol_ioc = int(getattr(mt5, "SYMBOL_FILLING_IOC", 2))
    symbol_fok = int(getattr(mt5, "SYMBOL_FILLING_FOK", 1))
    if filling_mode & symbol_ioc:
        return mt5.ORDER_FILLING_IOC
    if filling_mode & symbol_fok:
        return mt5.ORDER_FILLING_FOK
    return mt5.ORDER_FILLING_RETURN


def normalize_trade_price(price: float, info) -> float:
    digits = int(getattr(info, "digits", 5) or 5)
    tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0)
    if tick_size > 0.0:
        price = round(price / tick_size) * tick_size
    return round(price, digits)


def spread_bps(tick) -> float:
    bid = float(getattr(tick, "bid", 0.0) or 0.0)
    ask = float(getattr(tick, "ask", 0.0) or 0.0)
    mid = (bid + ask) * 0.5
    return (ask - bid) * 10000.0 / mid if bid > 0.0 and ask >= bid and mid > 0.0 else math.inf


def candidate_holding_minutes(candidate: dict) -> int:
    timeframe = str(candidate.get("timeframe", "H1")).upper()
    tf_minutes = TF_MINUTES.get(timeframe, 60)
    mode = str(candidate.get("analysis_mode", "")).lower()
    if mode in ("time_windows", "weekday_time_windows"):
        return max(tf_minutes, int(float(candidate.get("duration_minutes") or tf_minutes)))
    if mode == "streak_reversal":
        return tf_minutes
    horizon = max(1, int(float(candidate.get("horizon_bars") or 1)))
    return max(tf_minutes, horizon * tf_minutes)


def candidate_priority_score(candidate: dict) -> float:
    """Validation-only capital-efficiency score used when signals conflict."""
    average_r = max(0.0, row_float(candidate, "backtest_validation_avg_r"))
    holding_hours = max(1.0 / 60.0, candidate_holding_minutes(candidate) / 60.0)
    validation_folds = row_float(candidate, "backtest_validation_positive_folds_pct")
    walk_forward_folds = row_float(candidate, "backtest_walk_forward_positive_pct")
    fold_factor = max(0.0, min(1.0, min(validation_folds, walk_forward_folds) / 100.0))
    plateau_factor = max(0.0, min(1.0, row_float(candidate, "backtest_parameter_plateau_positive_pct") / 100.0))
    return average_r * fold_factor * plateau_factor / holding_hours


def position_risk_usd(position, info, tick) -> float:
    sl = float(getattr(position, "sl", 0.0) or 0.0)
    if sl <= 0.0:
        return math.inf
    position_type = int(getattr(position, "type", 0))
    order_type = mt5.ORDER_TYPE_BUY if position_type == getattr(mt5, "POSITION_TYPE_BUY", 0) else mt5.ORDER_TYPE_SELL
    current = float(tick.bid if order_type == mt5.ORDER_TYPE_BUY else tick.ask)
    value = mt5.order_calc_profit(order_type, str(getattr(position, "symbol", "")), float(position.volume), current, sl)
    return abs(float(value)) if value is not None else math.inf


def close_position(position, info, tick) -> tuple[bool, str]:
    is_buy = int(getattr(position, "type", 0)) == int(getattr(mt5, "POSITION_TYPE_BUY", 0))
    order_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
    price = float(tick.bid if is_buy else tick.ask)
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "position": int(position.ticket),
        "symbol": str(position.symbol),
        "volume": float(position.volume),
        "type": order_type,
        "price": normalize_trade_price(price, info),
        "deviation": 20,
        "magic": 260707,
        "comment": str(getattr(position, "comment", ""))[:31],
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": symbol_filling_type(info),
    }
    checked = mt5.order_check(request)
    if checked is None or int(getattr(checked, "retcode", -1)) not in (0, int(getattr(mt5, "TRADE_RETCODE_DONE", 10009))):
        return False, f"order_check close: {getattr(checked, 'comment', mt5.last_error())}"
    result = mt5.order_send(request)
    if result is None or int(result.retcode) not in (
        int(mt5.TRADE_RETCODE_DONE),
        int(getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", mt5.TRADE_RETCODE_DONE)),
    ):
        return False, f"order_send close: {getattr(result, 'comment', mt5.last_error())}"
    return True, f"position {position.ticket} closed"


def mt5_money_value(item, name: str) -> float:
    try:
        return float(getattr(item, name, 0.0) or 0.0)
    except Exception:
        return 0.0


def trade_net_value(item) -> float:
    return mt5_money_value(item, "profit") + mt5_money_value(item, "swap") + mt5_money_value(item, "commission")


def write_autotrade_status(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["type", "type_label", "symbol", "timeframe", "candidate", "direction", "net_usd", "open_positions", "comment"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def autotrade_status_rows(settings: dict, candidates: list[dict], all_symbols) -> list[dict]:
    history_days = max(1, int(float(settings.get("autotrade_history_days", 365))))
    history_from = datetime.now() - timedelta(days=history_days)
    history_to = datetime.now() + timedelta(days=1)
    try:
        deals = mt5.history_deals_get(history_from, history_to) or []
    except Exception:
        deals = []

    rows: list[dict] = []
    for candidate in candidates:
        symbol = str(candidate.get("symbol", "")).upper()
        timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
        window = str(candidate.get("window", ""))
        direction = str(candidate.get("direction", "LONG")).upper()
        comment = candidate_comment(candidate)
        resolved = find_mt5_symbol(symbol, all_symbols)

        open_positions = []
        if resolved:
            try:
                open_positions = list(mt5.positions_get(symbol=resolved) or [])
            except Exception:
                open_positions = []
        open_positions = [pos for pos in open_positions if str(getattr(pos, "comment", "")) == comment]

        open_net = sum(trade_net_value(pos) for pos in open_positions)
        realized_net = 0.0
        for deal in deals:
            if str(getattr(deal, "comment", "")) != comment:
                continue
            deal_symbol = str(getattr(deal, "symbol", "")).upper()
            if resolved and deal_symbol and deal_symbol != str(resolved).upper():
                continue
            realized_net += trade_net_value(deal)

        rows.append(
            {
                "type": candidate_type(candidate),
                "type_label": candidate_type_label(candidate),
                "symbol": symbol,
                "timeframe": timeframe,
                "candidate": window,
                "direction": direction,
                "net_usd": round(realized_net + open_net, 2),
                "open_positions": len(open_positions),
                "comment": comment,
            }
        )
    return rows


def candidate_type(candidate: dict) -> str:
    mode = str(candidate.get("analysis_mode", "")).lower()
    if mode == "trend_following":
        return "trend_following"
    if mode == "mtf_reversal":
        return "mtf_reversal"
    if mode == "trend_reversal":
        return "trend_reversal"
    if mode == "ev_patterns":
        return "ev_patterns"
    if mode == "context_patterns":
        return "context_patterns"
    if mode == "level_acceptance":
        return "level_acceptance"
    if mode == "sharp_sweeps":
        return "sharp_sweeps"
    if mode == "flag_patterns":
        return "flag_patterns"
    if mode == "pattern_search":
        return "pattern_search"
    if mode == "cross_asset_lead_lag":
        return "cross"
    if mode in ("level_structure", "level_rebound"):
        return "level"
    return "bar" if mode in ("local_nbar", "streak_reversal") else "time"


def candidate_type_label(candidate: dict) -> str:
    kind = candidate_type(candidate)
    if kind == "trend_following":
        return "Следование по тренду"
    if kind == "mtf_reversal":
        return "Развороты H1/M15 со старшим контекстом"
    if kind == "trend_reversal":
        return "Развороты после тренда H1 без SL/TP"
    if kind == "ev_patterns":
        return "Паттерны по EV без SL/TP"
    if kind == "context_patterns":
        return "Касания и сжатие без SL/TP"
    if kind == "level_acceptance":
        return "Возврат/принятие уровня без SL/TP"
    if kind == "sharp_sweeps":
        return "Резкие выносы без SL/TP"
    if kind == "flag_patterns":
        return "Флаги без SL/TP"
    if kind == "pattern_search":
        return "Паттерны без SL/TP"
    if kind == "cross":
        return "Межрыночные"
    if kind == "level":
        return "Уровневые"
    return "Барные" if kind == "bar" else "Временные"


def write_autotrade_pnl(path: Path, candidates: list[dict], settings: dict, all_symbols) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    comments = {candidate_comment(candidate): candidate for candidate in candidates}
    history_days = max(1, int(float(settings.get("autotrade_history_days", 365))))
    history_from = datetime.now() - timedelta(days=history_days)
    history_to = datetime.now() + timedelta(days=1)
    try:
        deals = list(mt5.history_deals_get(history_from, history_to) or [])
    except Exception:
        deals = []

    rows = []
    for deal in deals:
        comment = str(getattr(deal, "comment", ""))
        candidate = comments.get(comment)
        if candidate is None:
            continue
        timestamp = datetime.fromtimestamp(int(getattr(deal, "time", 0)), tz=timezone.utc)
        rows.append(
            {
                "time": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "type": candidate_type(candidate),
                "type_label": candidate_type_label(candidate),
                "symbol": str(candidate.get("symbol", "")).upper(),
                "timeframe": str(candidate.get("timeframe", "")).upper(),
                "candidate": str(candidate.get("window", "")),
                "net_usd": trade_net_value(deal),
            }
        )

    all_symbols = all_symbols or []
    for candidate in candidates:
        comment = candidate_comment(candidate)
        resolved = find_mt5_symbol(str(candidate.get("symbol", "")).upper(), all_symbols)
        positions = []
        if resolved:
            try:
                positions = list(mt5.positions_get(symbol=resolved) or [])
            except Exception:
                positions = []
        floating_net = sum(trade_net_value(pos) for pos in positions if str(getattr(pos, "comment", "")) == comment)
        if abs(floating_net) > 1e-9:
            rows.append(
                {
                    "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "type": candidate_type(candidate),
                    "type_label": candidate_type_label(candidate),
                    "symbol": str(candidate.get("symbol", "")).upper(),
                    "timeframe": str(candidate.get("timeframe", "")).upper(),
                    "candidate": str(candidate.get("window", "")),
                    "net_usd": floating_net,
                }
            )

    rows.sort(key=lambda row: row["time"])
    cum_total = 0.0
    cum_time = 0.0
    cum_bar = 0.0
    output_rows = []
    for row in rows:
        net = float(row["net_usd"])
        cum_total += net
        if row["type"] in ("bar", "cross"):
            cum_bar += net
        else:
            cum_time += net
        out = dict(row)
        out["net_usd"] = round(net, 2)
        out["cum_total"] = round(cum_total, 2)
        out["cum_time"] = round(cum_time, 2)
        out["cum_bar"] = round(cum_bar, 2)
        output_rows.append(out)

    fieldnames = ["time", "type", "type_label", "symbol", "timeframe", "candidate", "net_usd", "cum_total", "cum_time", "cum_bar"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(output_rows)


def latest_local_signal(candidate: dict, bars: list[dict], settings: dict) -> tuple[bool, int | None]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    tf_minutes = TF_MINUTES.get(timeframe, 60)
    pattern_key = str(candidate.get("pattern_key", ""))
    feature_suffix = str(candidate.get("feature_suffix", "base"))
    horizon = int(float(candidate.get("horizon_bars") or settings.get("local_horizon_bars", 3)))
    try:
        n_bars = int(pattern_key.rsplit("_", 1)[1])
    except Exception:
        return False, None
    bars = normalize_bars(bars)
    end_idx = len(bars) - 2
    if end_idx < n_bars - 1:
        return False, None
    entry_idx = end_idx + 1
    _, entry_minute = bar_day_minute(bars[entry_idx])
    if tf_minutes < 1440 and not is_liquid_window(entry_minute, max(tf_minutes, horizon * tf_minutes)):
        return False, None
    frozen_thresholds = (
        optional_float(candidate, "pattern_impulse_threshold"),
        optional_float(candidate, "pattern_squeeze_threshold"),
        optional_float(candidate, "pattern_wide_threshold"),
    )
    thresholds = (
        (float(frozen_thresholds[0]), float(frozen_thresholds[1]), float(frozen_thresholds[2]))
        if all(value is not None for value in frozen_thresholds)
        else local_thresholds(bars[:-1], n_bars)
    )
    matches = local_pattern_matches(bars, end_idx, n_bars, thresholds)
    if not any(key == pattern_key for key, _ in matches):
        return False, None
    atr_low = optional_float(candidate, "feature_atr_low_bound")
    atr_high = optional_float(candidate, "feature_atr_high_bound")
    frozen_atr_bounds = (atr_low, atr_high) if atr_low is not None and atr_high is not None else None
    features, _ = build_local_features(bars, tf_minutes, frozen_atr_bounds=frozen_atr_bounds)
    variants = local_feature_variants(features[end_idx])
    return any(variant["suffix"] == feature_suffix for variant in variants), entry_idx


def latest_streak_reversal_signal(candidate: dict, bars: list[dict], settings: dict) -> tuple[bool, int | None]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    tf_minutes = TF_MINUTES.get(timeframe, 60)
    pattern_key = str(candidate.get("pattern_key", ""))
    feature_suffix = str(candidate.get("feature_suffix", "base"))
    parsed = parse_streak_reversal_key(pattern_key)
    if parsed is None:
        return False, None
    n_bars, streak_side, _ = parsed
    signal_key = f"{streak_side}_streak_{n_bars}"
    horizon = 1

    bars = normalize_bars(bars)
    end_idx = len(bars) - 2
    if end_idx < n_bars - 1:
        return False, None
    entry_idx = end_idx + 1
    _, entry_minute = bar_day_minute(bars[entry_idx])
    if tf_minutes < 1440 and not is_liquid_window(entry_minute, max(tf_minutes, horizon * tf_minutes)):
        return False, None

    match = streak_reversal_match(bars, end_idx, n_bars)
    if match is None or match[0] != signal_key:
        return False, None
    variants = streak_atr_variants(bars, end_idx, n_bars, fixed_atr_price_values(bars, 24))
    return any(suffix == feature_suffix for suffix, _ in variants), entry_idx


def latest_level_signal(candidate: dict, bars: list[dict], settings: dict) -> tuple[bool, int | None]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    pattern_key = str(candidate.get("pattern_key", ""))
    feature_suffix = str(candidate.get("feature_suffix", ""))
    parsed = parse_level_pattern_key(pattern_key)
    if parsed is None:
        return False, None
    try:
        horizon = int(float(candidate.get("horizon_bars") or settings.get("local_horizon_bars", 3)))
    except Exception:
        horizon = 1

    clean_bars = normalize_bars(bars)
    if len(clean_bars) < 3:
        return False, None
    events, _, _ = level_trade_events(
        clean_bars,
        timeframe,
        settings,
        horizon_values=[horizon],
        latest_signal_only=True,
    )
    entry_idx = len(clean_bars) - 1
    for event in events:
        if event["pattern_key"] != pattern_key:
            continue
        if feature_suffix and event["feature_suffix"] != feature_suffix:
            continue
        if int(event["entry_idx"]) == entry_idx:
            return True, entry_idx
    return False, None


def latest_time_window_signal(candidate: dict, bars: list[dict], settings: dict) -> tuple[bool, int | None]:
    timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
    tf_minutes = TF_MINUTES.get(timeframe, 60)
    try:
        start_minute = int(float(candidate.get("start_minute")))
    except Exception:
        return False, None
    bars = normalize_bars(bars)
    if len(bars) < 2:
        return False, None
    current_idx = len(bars) - 1
    _, minute = bar_day_minute(bars[current_idx])
    return start_minute <= minute < start_minute + max(1, tf_minutes), current_idx


def latest_weekday_time_signal(candidate: dict, bars: list[dict], settings: dict) -> tuple[bool, int | None]:
    try:
        expected_weekday = int(float(candidate.get("weekday")))
    except (TypeError, ValueError):
        return False, None
    if expected_weekday < 0 or expected_weekday > 6:
        return False, None
    has_signal, entry_idx = latest_time_window_signal(candidate, bars, settings)
    if not has_signal or entry_idx is None:
        return False, None
    signal_dt = datetime.fromtimestamp(int(bars[entry_idx]["time"]) / 1000.0, tz=timezone.utc)
    return signal_dt.weekday() == expected_weekday, entry_idx


def latest_cross_asset_signal(
    candidate: dict,
    target_bars: list[dict],
    leader_bars: list[dict],
    settings: dict,
) -> tuple[bool, int | None]:
    if not target_bars or not leader_bars:
        return False, None
    target_bars = normalize_bars(sorted(target_bars, key=lambda item: item["time"]))
    trades = cross_asset_candidate_trades(candidate, target_bars, leader_bars, settings)
    if not trades:
        return False, None
    entry_idx, _ = trades[-1]
    # Position may be opened only at the currently forming target bar.
    return (entry_idx == len(target_bars) - 1), (entry_idx if entry_idx == len(target_bars) - 1 else None)


def autotrade_basket(settings_path: Path, basket_path: Path, status_path: Path | None = None, pnl_path: Path | None = None) -> int:
    settings = read_settings(settings_path)
    candidates = read_basket(basket_path)
    candidates = [item for item in candidates if candidate_is_autotrade_eligible(item)]
    if not candidates:
        log("Автотрейд: нет статистически подтвержденных кандидатов. Нужны положительный block-bootstrap CI, устойчивое плато SL/TP, эффективная выборка и успешный stress-тест.")
        if status_path is not None:
            write_autotrade_status(status_path, [])
        if pnl_path is not None:
            pnl_path.parent.mkdir(parents=True, exist_ok=True)
            with pnl_path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["time", "type", "type_label", "symbol", "timeframe", "candidate", "net_usd", "cum_total", "cum_time", "cum_bar"], delimiter=";")
                writer.writeheader()
        return 2

    initialized, messages = initialize_ic_markets_mt5()
    for message in messages:
        log(message)
    if not initialized:
        return 1

    demo_ok, demo_message = demo_ic_markets_guard()
    log(f"Автотрейд: {demo_message}.")
    if not demo_ok:
        mt5.shutdown()
        return 1

    sent = 0
    closed = 0
    signal_journal_path = settings_path.parent / "autotrade_processed_signals.csv"
    processed_signals = read_processed_signals(signal_journal_path)
    signal_metadata = read_processed_signal_metadata(signal_journal_path)
    try:
        all_symbols = mt5.symbols_get() or []
        account = mt5.account_info()
        if account is None:
            log(f"Автотрейд: account_info недоступен: {mt5.last_error()}")
            return 1
        equity = max(0.0, float(getattr(account, "equity", 0.0) or 0.0))
        if equity <= 0.0:
            log("Автотрейд: equity demo-счета равен нулю.")
            return 1

        comments = {candidate_comment(candidate): candidate for candidate in candidates}
        candidates.sort(key=candidate_priority_score, reverse=True)
        now_utc = datetime.now(timezone.utc)
        strategy_positions = [
            position
            for position in list(mt5.positions_get() or [])
            if int(getattr(position, "magic", 0) or 0) == 260707
        ]

        # Historical backtest exits at the end of the candidate horizon; live trading must do the same.
        for position in strategy_positions:
            candidate = comments.get(str(getattr(position, "comment", "")))
            metadata = signal_metadata.get(str(getattr(position, "comment", "")), {})
            try:
                close_at = int(float(metadata.get("exit_time_ms", 0) or 0)) // 1000
            except (TypeError, ValueError):
                close_at = 0
            if candidate is not None:
                holding_minutes = candidate_holding_minutes(candidate)
            else:
                try:
                    holding_minutes = int(float(metadata.get("holding_minutes", 0) or 0))
                except (TypeError, ValueError):
                    holding_minutes = 0
            if holding_minutes <= 0:
                log(f"Автотрейд: позиция {position.ticket} имеет magic TimeLab, но для нее нет горизонта; действует защитный SL/TP.")
                continue
            if close_at <= 0:
                close_at = int(getattr(position, "time", 0) or 0) + holding_minutes * 60
            if int(now_utc.timestamp()) < close_at:
                continue
            info = mt5.symbol_info(str(position.symbol))
            tick = mt5.symbol_info_tick(str(position.symbol))
            if info is None or tick is None:
                log(f"Автотрейд: не удалось закрыть {position.symbol} по горизонту, нет info/tick.")
                continue
            ok, message = close_position(position, info, tick)
            log(f"Автотрейд: закрытие по горизонту: {message}.")
            closed += int(ok)

        strategy_positions = [
            position
            for position in list(mt5.positions_get() or [])
            if int(getattr(position, "magic", 0) or 0) == 260707
        ]
        max_open_positions = int(settings["max_open_positions"])
        max_positions_per_symbol = int(settings["max_positions_per_symbol"])
        risk_per_trade = equity * float(settings["risk_per_trade_pct"]) / 100.0
        max_total_risk = equity * float(settings["max_total_risk_pct"]) / 100.0

        total_open_risk = 0.0
        for position in strategy_positions:
            info = mt5.symbol_info(str(position.symbol))
            tick = mt5.symbol_info_tick(str(position.symbol))
            if info is None or tick is None:
                total_open_risk = math.inf
                break
            total_open_risk += position_risk_usd(position, info, tick)

        day_start = datetime(now_utc.year, now_utc.month, now_utc.day, tzinfo=timezone.utc)
        deals_today = list(mt5.history_deals_get(day_start, now_utc + timedelta(seconds=1)) or [])
        daily_net = sum(
            trade_net_value(deal)
            for deal in deals_today
            if int(getattr(deal, "magic", 0) or 0) == 260707
        )
        daily_loss_limit = equity * float(settings["max_daily_loss_pct"]) / 100.0
        if daily_net <= -daily_loss_limit:
            log(f"Автотрейд: дневной лимит убытка достигнут: ${daily_net:.2f} <= -${daily_loss_limit:.2f}. Новые сделки запрещены.")
            candidates = []

        live_bars_cache: dict[tuple[str, str], list[dict]] = {}
        for candidate in candidates:
            symbol = str(candidate.get("symbol", "")).upper()
            timeframe = str(candidate.get("timeframe") or settings.get("timeframe", "H1")).upper()
            tf_const = timeframe_to_mt5(timeframe)
            if tf_const is None:
                log(f"Автотрейд: таймфрейм {timeframe} не поддержан для live MT5.")
                continue
            resolved = find_mt5_symbol(symbol, all_symbols)
            if not resolved or not mt5.symbol_select(resolved, True):
                log(f"Автотрейд: символ {symbol} не найден/не выбран.")
                continue
            live_key = (str(resolved).upper(), timeframe)
            if live_key not in live_bars_cache:
                rates = mt5.copy_rates_from_pos(resolved, tf_const, 0, 2500)
                live_bars_cache[live_key] = rates_to_bars(rates)
            bars = live_bars_cache[live_key]
            if len(bars) < 100:
                log(f"Автотрейд: мало live-свечей для {symbol}.")
                continue
            mode = str(candidate.get("analysis_mode", "")).lower()
            if mode == "local_nbar":
                has_signal, entry_idx = latest_local_signal(candidate, bars, settings)
            elif mode == "streak_reversal":
                has_signal, entry_idx = latest_streak_reversal_signal(candidate, bars, settings)
            elif mode == "level_structure":
                has_signal, entry_idx = latest_level_signal(candidate, bars, settings)
            elif mode == "level_rebound":
                log(f"Автотрейд: устаревший уровневый кандидат пропущен: {candidate.get('window', '')}.")
                continue
            elif mode == "cross_asset_lead_lag":
                leader_symbol = str(candidate.get("leader_symbol", "")).upper()
                leader_resolved = find_mt5_symbol(leader_symbol, all_symbols)
                if not leader_resolved or not mt5.symbol_select(leader_resolved, True):
                    log(f"Автотрейд: ведущий символ {leader_symbol} не найден/не выбран.")
                    continue
                leader_key = (str(leader_resolved).upper(), timeframe)
                if leader_key not in live_bars_cache:
                    leader_rates = mt5.copy_rates_from_pos(leader_resolved, tf_const, 0, 2500)
                    live_bars_cache[leader_key] = rates_to_bars(leader_rates)
                has_signal, entry_idx = latest_cross_asset_signal(
                    candidate, bars, live_bars_cache[leader_key], settings
                )
            elif mode == "weekday_time_windows":
                has_signal, entry_idx = latest_weekday_time_signal(candidate, bars, settings)
            else:
                has_signal, entry_idx = latest_time_window_signal(candidate, bars, settings)
            if not has_signal or entry_idx is None:
                continue

            comment = candidate_comment(candidate)
            signal_time_ms = int(bars[entry_idx]["time"])
            signal_key = live_signal_key(candidate, signal_time_ms)
            if signal_key in processed_signals:
                log(f"Автотрейд: сигнал уже обработан {symbol} {candidate.get('window', '')}.")
                continue
            existing = mt5.positions_get(symbol=resolved)
            if existing and any(str(getattr(pos, "comment", "")) == comment for pos in existing):
                log(f"Автотрейд: позиция уже есть для {symbol} {candidate.get('window', '')}.")
                continue

            info = mt5.symbol_info(resolved)
            tick = mt5.symbol_info_tick(resolved)
            if info is None or tick is None:
                log(f"Автотрейд: нет info/tick для {symbol}.")
                continue

            strategy_positions = [
                position
                for position in list(mt5.positions_get() or [])
                if int(getattr(position, "magic", 0) or 0) == 260707
            ]
            if len(strategy_positions) >= max_open_positions:
                log(f"Автотрейд: достигнут лимит открытых позиций {max_open_positions}.")
                break
            symbol_positions = [position for position in strategy_positions if str(position.symbol).upper() == str(resolved).upper()]
            if len(symbol_positions) >= max_positions_per_symbol:
                log(f"Автотрейд: достигнут лимит позиций по {resolved}: {max_positions_per_symbol}.")
                continue
            current_spread_bps = spread_bps(tick)
            if current_spread_bps > float(settings["max_entry_spread_bps"]):
                log(f"Автотрейд: {resolved}, spread {current_spread_bps:.2f} bps выше лимита {settings['max_entry_spread_bps']:.2f}.")
                continue

            direction = str(candidate.get("direction", "LONG")).upper()
            price = float(tick.ask if direction == "LONG" else tick.bid)
            atr_values = compute_atr_price_values(bars, TF_MINUTES.get(timeframe, 60))
            atr_price = atr_before_entry(atr_values, entry_idx)
            if atr_price is None or atr_price <= 0.0:
                log(f"Автотрейд: ATR недоступен для {symbol}.")
                continue
            sl_mult = float(candidate.get("backtest_sl_atr"))
            tp_mult = float(candidate.get("backtest_tp_atr"))
            if direction == "LONG":
                order_type = mt5.ORDER_TYPE_BUY
                sl = price - atr_price * sl_mult
                tp = price + atr_price * tp_mult
            else:
                order_type = mt5.ORDER_TYPE_SELL
                sl = price + atr_price * sl_mult
                tp = price - atr_price * tp_mult

            price = normalize_trade_price(price, info)
            sl = normalize_trade_price(sl, info)
            tp = normalize_trade_price(tp, info)
            point = float(getattr(info, "point", 0.0) or 0.0)
            min_stop_distance = int(getattr(info, "trade_stops_level", 0) or 0) * point
            if min_stop_distance > 0.0 and (abs(price - sl) < min_stop_distance or abs(price - tp) < min_stop_distance):
                log(f"Автотрейд: {resolved}, SL/TP ближе минимального stops_level брокера.")
                continue

            loss_per_lot = mt5.order_calc_profit(order_type, resolved, 1.0, price, sl)
            if loss_per_lot is None or abs(float(loss_per_lot)) <= 1e-9:
                log(f"Автотрейд: не удалось рассчитать риск 1 лота {resolved}: {mt5.last_error()}")
                continue
            remaining_total_risk = max_total_risk - total_open_risk
            allowed_risk = min(risk_per_trade, remaining_total_risk)
            if not math.isfinite(allowed_risk) or allowed_risk <= 0.0:
                log(f"Автотрейд: лимит общего риска ${max_total_risk:.2f} исчерпан.")
                break
            volume = round_volume_down_or_none(allowed_risk / abs(float(loss_per_lot)), info)
            if volume is None:
                log(f"Автотрейд: минимальный лот {resolved} превышает допустимый риск ${allowed_risk:.2f}.")
                continue
            actual_risk = abs(float(loss_per_lot)) * volume
            margin_required = mt5.order_calc_margin(order_type, resolved, volume, price)
            free_margin = float(getattr(mt5.account_info(), "margin_free", 0.0) or 0.0)
            if margin_required is None or float(margin_required) > free_margin:
                log(f"Автотрейд: недостаточно свободной маржи для {resolved}, требуется {margin_required}.")
                continue

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": resolved,
                "volume": volume,
                "type": order_type,
                "price": price,
                "sl": sl,
                "tp": tp,
                "deviation": 20,
                "magic": 260707,
                "comment": comment,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": symbol_filling_type(info),
            }
            checked = mt5.order_check(request)
            if checked is None or int(getattr(checked, "retcode", -1)) != 0:
                log(f"Автотрейд: order_check отклонил {resolved}: {getattr(checked, 'comment', mt5.last_error())}")
                continue
            result = mt5.order_send(request)
            if result is None:
                log(f"Автотрейд: order_send вернул None для {symbol}: {mt5.last_error()}")
                continue
            if int(result.retcode) in (
                int(mt5.TRADE_RETCODE_DONE),
                int(getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", mt5.TRADE_RETCODE_DONE)),
            ):
                sent += 1
                total_open_risk += actual_risk
                append_processed_signal(signal_journal_path, signal_key, candidate, signal_time_ms, int(getattr(result, "order", 0) or 0))
                processed_signals.add(signal_key)
                log(f"Автотрейд: DEMO-сделка {symbol} {direction}, volume {volume}, риск ${actual_risk:.2f}, SL ATR {sl_mult}, TP ATR {tp_mult}.")
            else:
                log(f"Автотрейд: сделка не открыта {symbol}, retcode {result.retcode}, comment {getattr(result, 'comment', '')}.")

        if status_path is not None:
            write_autotrade_status(status_path, autotrade_status_rows(settings, candidates, all_symbols))
        if pnl_path is not None:
            write_autotrade_pnl(pnl_path, candidates, settings, all_symbols)
    finally:
        mt5.shutdown()

    log(f"Автотрейд IC Markets DEMO: открыто {sent}, закрыто по горизонту {closed}.")
    return 0 if sent or closed else 2


def run_analysis(settings_path: Path, results_path: Path, summary_path: Path) -> int:
    settings = read_settings(settings_path)
    symbols = [s.strip().upper() for s in settings["symbols"] if str(s).strip()]
    timeframes = [str(tf).upper() for tf in settings.get("timeframes", [settings.get("timeframe", "H1")])]
    analysis_mode = str(settings.get("analysis_mode", "time_windows")).lower()
    analysis_modes = selected_analysis_modes(settings)
    selected_timeframes = list(timeframes)
    for mode, required_tf in (("trend_reversal", "H1"), ("mtf_reversal", "M15")):
        if mode in analysis_modes and required_tf not in timeframes:
            timeframes.append(required_tf)
    timeframes = list(dict.fromkeys(tf for tf in timeframes if modes_for_timeframe(analysis_modes, tf, selected_timeframes)))
    start_dt = parse_date_bound(settings.get("history_from"), is_end=False)
    end_dt = parse_date_bound(settings.get("history_to"), is_end=True)
    lookback_days = int(settings.get("analysis_lookback_days", 0))
    if lookback_days > 0:
        end_dt = datetime.now(tz=timezone.utc)
        start_dt = end_dt - timedelta(days=lookback_days)

    invalid_timeframes = [tf for tf in timeframes if tf not in TF_MINUTES]
    if invalid_timeframes:
        raise ValueError(f"Неподдерживаемые таймфреймы: {', '.join(invalid_timeframes)}")

    if not timeframes:
        raise ValueError("Не выбран ни один таймфрейм.")

    settings["timeframes"] = timeframes
    settings["timeframe"] = ", ".join(timeframes)
    used_sources = sorted({source_for_timeframe(tf) for tf in timeframes})
    settings["source"] = "mt5_ticks" if len(used_sources) > 1 else used_sources[0]
    total_jobs = max(1, sum(len(modes_for_timeframe(analysis_modes, tf, selected_timeframes)) for tf in timeframes) * len(symbols))
    planned_workers = resolve_max_workers(settings, total_jobs)

    progress(1, "Старт анализа")
    log(f"Старт анализа: {len(symbols)} символов, таймфреймы {', '.join(timeframes)}, режимы {', '.join(analysis_modes)}, процессы анализа {planned_workers}.")
    log("Score v2 (0–100): net Train/Validation, размер выборки, блоки, просадка, 2× расходы и удаление лучших 5%. Test не участвует; балл не является вероятностью успеха.")
    if "trend_following" in analysis_modes:
        log("Следование по тренду: SMA20/50 и их наклон, первое согласование / пробой 20 баров / возврат после отката. LONG/SHORT/BOTH; вход со следующего open, горизонт в барах, без SL/TP.")
    if lookback_days > 0:
        log(
            f"Период исследования ограничен последними {lookback_days} днями: "
            f"{start_dt.strftime('%Y-%m-%d')}..{end_dt.strftime('%Y-%m-%d')}."
        )
    elif start_dt or end_dt:
        start_text = start_dt.strftime("%Y-%m-%d") if start_dt else "начало истории"
        end_text = (end_dt - timedelta(days=1)).strftime("%Y-%m-%d") if end_dt else "сегодня"
        log(f"Период истории: {start_text}..{end_text}.")
    elif "ticks" in used_sources:
        log("Для TICK используется вся доступная локальная tick history из tick_store_v2 и его read-only индекса.")
    else:
        log("История MT5 загружается чанками напрямую из терминала IC Markets и сохраняется в кэш программы.")
    if "mt5" in used_sources:
        log("MT5-загрузка выполняется последовательно через один терминал; расчет кандидатов распараллелен на CPU.")
    if analysis_mode == "mtf_reversal":
        log("H1/M15: шесть схем — M15, H1, направление старшего H1/H4, тренд H1 с подтверждением M15. Исходный TF M15; H1/H4 только из полных закрытых свечей. EV на горизонте в M15-барах; годовая модель со стопами в отдельном отчёте. Исследование, без автоторговли.")
    elif analysis_mode == "trend_reversal":
        log("Развороты после тренда H1: средний/сильный тренд 24/48ч, пять последовательностей, вход после закрытия. EV на выбранном горизонте без SL/TP; годовой расчёт счёта со стопами и переносом находится в отчёте. Режим исследовательский, автоторговля запрещена.")
    elif analysis_mode == "ev_patterns":
        log("Паттерны по EV: шесть фиксированных семейств, LONG/SHORT/BOTH. Win rate не является фильтром. EV после модельных расходов; без SL/TP и автоторговли. Строгий общий рейтинг с удвоением затрат сохранён в отдельном отчёте исследования.")
    elif analysis_mode == "pattern_search":
        log("Режим поиска паттернов: SL/TP не подбираются; направление определяется только по поведению события и Train.")
    elif analysis_mode == "flag_patterns":
        log("Флаги v1: импульс 1–5 баров ≥2 ATR20, канал 3–12 баров, откат 10–50%. Формирование и первый пробой считаются отдельно. Горизонт задаётся в барах; остальные правила фиксированы. SL/TP не подбираются; автоторговля запрещена.")
    elif analysis_mode == "sharp_sweeps":
        log("Резкие выносы v1: возврат за экстремум предыдущих 20 баров либо откат ≥50% после импульса ≥2 ATR. Подтверждение только закрытой свечой; вход со следующего open. Прогноз против выноса; объёмный фильтр отдельно. Это не доказательство манипуляции. Горизонт задаётся в барах, остальные правила фиксированы. SL/TP и автоторговля отключены.")
    elif analysis_mode == "level_acceptance":
        log("Возврат/принятие уровня v2: контроль полноты дня/недели; Азия 00–07 UTC доступна только до H1. Неудачное удержание закрывает эпизод. Вход со следующего open, без SL/TP и автоторговли.")
    elif analysis_mode == "context_patterns":
        log("Касания и сжатие v1: первое/повторное касание полного предыдущего UTC-дня; пробой сжатия из 6 свечей и возврат после неудачного пробоя. Горизонт задаётся в барах. Уровни дня недоступны на D1; сжатие доступно на всех ТФ. Исследовательские наблюдения без SL/TP и автоторговли.")

    all_messages: list[str] = []
    all_messages.append(f"Фильтр ликвидности: окна, пересекающие {EXCLUDED_LIQUIDITY_TEXT}, исключены из подбора паттернов.")
    cache_root = Path(settings.get("cache_data_dir", results_path.parent)) / "mt5_cache"

    rows: list[dict] = []
    symbol_summaries: list[str] = []

    if saves_all_profitable(settings):
        log("Сохранение без лимита: EV > 0 на Train, Validation и Test. Score задаёт только порядок. Кривые записываются по этапам и освобождаются из памяти.")

    total_timeframes = max(1, len(timeframes))
    for tf_index, timeframe in enumerate(timeframes, start=1):
        source = source_for_timeframe(timeframe)
        tf_settings = dict(settings)
        tf_settings["timeframe"] = timeframe
        tf_settings["source"] = source

        tf_start = 5.0 + 90.0 * (tf_index - 1) / total_timeframes
        tf_end = 5.0 + 90.0 * tf_index / total_timeframes
        load_end = tf_start + (tf_end - tf_start) * 0.35
        analyze_start = load_end
        analyze_end = tf_end

        log(f"Таймфрейм {tf_index}/{total_timeframes}: {timeframe}, источник {source_label(source)}.")
        if source == "mt5":
            bars_by_symbol, messages = fetch_mt5_bars(symbols, timeframe, start_dt, end_dt, cache_root, tf_start, load_end)
        else:
            bars_by_symbol, messages = fetch_tick_bars(symbols, timeframe, settings["tick_store_path"], start_dt, end_dt, tf_start, load_end)
        all_messages.extend(messages)

        active_modes = modes_for_timeframe(analysis_modes, timeframe, selected_timeframes)
        for mode_index, mode in enumerate(active_modes):
            mode_settings = {**tf_settings, "analysis_mode": mode, "analysis_modes": [mode]}
            mode_start = analyze_start + (analyze_end-analyze_start)*mode_index/len(active_modes)
            mode_end = analyze_start + (analyze_end-analyze_start)*(mode_index+1)/len(active_modes)
            log(f"Исследование: {mode}, {timeframe}.")
            if mode == "cross_asset_lead_lag":
                tf_rows, tf_summaries = analyze_cross_asset_symbols(
                    source, timeframe, bars_by_symbol, mode_settings, mode_start, mode_end)
            else:
                tasks = [(symbol, source, timeframe, bars_by_symbol.get(symbol, []), mode_settings, mode)
                         for symbol in symbols]
                tf_rows, tf_summaries = analyze_loaded_symbols(tasks, mode_settings, mode_start, mode_end)
            if saves_all_profitable(settings):
                tf_rows = select_result_rows(tf_rows, mode_settings)
                write_curve_files(results_path, tf_rows, start_index=len(rows) + 1)
                for row in tf_rows:
                    row.pop("_curve_points", None)
            rows.extend(tf_rows)
            symbol_summaries.extend(tf_summaries)
            if saves_all_profitable(settings):
                # Keep completed stages available if a later stage fails.
                write_results(results_path, rows)

    raw_row_count = len(rows)
    rows = filter_display_rows(rows, settings)
    filtered_row_count = raw_row_count - len(rows)
    if filtered_row_count:
        log(f"Фильтр результатов: исключено {filtered_row_count} строк по настройкам отбора.")

    rows = select_result_rows(rows, settings)

    progress(96, "Запись графиков и CSV")
    if not saves_all_profitable(settings):
        write_curve_files(results_path, rows)
    write_results(results_path, rows)
    write_summary(summary_path, settings, all_messages, rows, symbol_summaries)
    progress(100, "Готово")
    log(f"Готово. Строк результатов: {len(rows)}.")
    log(f"CSV: {results_path}")
    log(f"Сводка: {summary_path}")
    return 0 if rows else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="MT5/local tick bridge for Time Pattern Lab.")
    sub = parser.add_subparsers(dest="command", required=True)

    saved = sub.add_parser("saved-run")
    saved.add_argument("--kind", choices=["analysis", "backtest"], required=True)
    saved.add_argument("--run-dir", required=True)
    saved.add_argument("--data-dir", required=True)
    history_import = sub.add_parser("history-import")
    history_import.add_argument("--data-dir", required=True)

    analyze = sub.add_parser("analyze")
    analyze.add_argument("--settings", required=True)
    analyze.add_argument("--results", required=True)
    analyze.add_argument("--summary", required=True)

    backtest = sub.add_parser("backtest-basket")
    backtest.add_argument("--settings", required=True)
    backtest.add_argument("--basket", required=True)
    backtest.add_argument("--output", required=True)

    replicate = sub.add_parser("replicate-basket")
    replicate.add_argument("--settings", required=True)
    replicate.add_argument("--basket", required=True)
    replicate.add_argument("--cache-root", required=True)
    replicate.add_argument("--start", required=True)
    replicate.add_argument("--end", required=True)
    replicate.add_argument("--output", required=True)

    autotrade = sub.add_parser("autotrade")
    autotrade.add_argument("--settings", required=True)
    autotrade.add_argument("--basket", required=True)
    autotrade.add_argument("--status")
    autotrade.add_argument("--pnl")

    args = parser.parse_args()
    try:
        if args.command in ("saved-run", "history-import"):
            if __package__:
                from . import saved_runs
            else:
                import saved_runs
            engine = sys.modules[__name__]
            if args.command == "history-import":
                saved_runs.import_legacy(engine, Path(args.data_dir))
                return 0
            return saved_runs.run_saved(engine, args.kind, Path(args.run_dir), Path(args.data_dir))
        if args.command == "analyze":
            return run_analysis(Path(args.settings), Path(args.results), Path(args.summary))
        if args.command == "backtest-basket":
            return backtest_basket(Path(args.settings), Path(args.basket), Path(args.output))
        if args.command == "replicate-basket":
            return replicate_frozen_basket(
                Path(args.settings),
                Path(args.basket),
                Path(args.cache_root),
                Path(args.output),
                args.start,
                args.end,
            )
        if args.command == "autotrade":
            return autotrade_basket(
                Path(args.settings),
                Path(args.basket),
                Path(args.status) if args.status else None,
                Path(args.pnl) if args.pnl else None,
            )
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
