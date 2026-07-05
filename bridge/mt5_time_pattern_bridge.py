from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
import traceback
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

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
    "in_rate",
    "out_rate",
    "ev_in_usd",
    "ev_oos_usd",
    "all_rate",
    "in_obs",
    "out_obs",
    "avg_move_in_pct",
    "avg_move_out_pct",
    "avg_pnl_in_usd",
    "avg_pnl_out_usd",
    "total_pnl_out_usd",
    "score",
    "curve_file",
]


def log(message: str) -> None:
    print(message, flush=True)


def progress(percent: float, message: str) -> None:
    safe_percent = max(0, min(100, int(round(percent))))
    safe_message = str(message).replace("\r", " ").replace("\n", " ").replace("|", "/")
    print(f"PROGRESS|{safe_percent}|{safe_message}", flush=True)


def normalize_base(symbol: str) -> str:
    return "".join(ch for ch in symbol.upper().strip() if ch.isalnum())


def timeframe_to_mt5(timeframe: str):
    if mt5 is None:
        return None

    mapping = {
        "M1": mt5.TIMEFRAME_M1,
        "M2": mt5.TIMEFRAME_M2,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    return mapping[timeframe]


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


def read_settings(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        settings = json.load(f)

    settings.setdefault("symbols", ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD", "XAUUSD", "BTCUSD"])
    settings.setdefault("analysis_mode", "time_windows")
    settings.setdefault("timeframe", "H1")
    settings.setdefault("source", "mt5_ticks")
    settings.setdefault("tick_store_path", r"C:\Users\User\source\repos\PairsAnalysisApplication\MainApplication\bin\Release\net8.0-windows\tick_store_v2")
    settings.setdefault("margin_usd", 50.0)
    settings.setdefault("leverage", 100.0)
    settings.setdefault("commission_per_lot_usd", 7.0)
    settings.setdefault("lot_notional_usd", 100000.0)
    if "split_in_sample_pct" in settings or "split_out_sample_pct" in settings:
        in_pct = max(0.0, float(settings.get("split_in_sample_pct", 60.0)))
        out_pct = max(0.0, float(settings.get("split_out_sample_pct", 40.0)))
        total_pct = in_pct + out_pct
        settings["split_in_sample"] = in_pct / total_pct if total_pct > 0.0 else 0.60
    else:
        settings.setdefault("split_in_sample", 0.60)
    settings["split_in_sample"] = min(0.95, max(0.05, float(settings["split_in_sample"])))
    settings["split_out_sample"] = 1.0 - settings["split_in_sample"]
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
    settings["min_oos_trades"] = max(1, int(float(settings.get("min_oos_trades", 15))))
    settings.setdefault("row_limit", 600)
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
    clean = normalize_bars(bars)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["time", "open", "high", "low", "close", "volume"], delimiter=";")
        writer.writeheader()
        for bar in clean:
            writer.writerow(bar)
    return path


def fetch_mt5_bars_chunked(resolved_symbol: str, tf_const, chunk_size: int = 10_000, max_chunks: int = 1_000) -> tuple[list[dict], str | None]:
    bars: list[dict] = []
    start_pos = 0
    last_oldest_time: int | None = None

    for _ in range(max_chunks):
        rates = mt5.copy_rates_from_pos(resolved_symbol, tf_const, start_pos, chunk_size)
        if rates is None:
            if start_pos == 0:
                return [], str(mt5.last_error())
            break
        if len(rates) == 0:
            break

        chunk = rates_to_bars(rates)
        if not chunk:
            break

        oldest_time = int(chunk[0]["time"])
        if last_oldest_time is not None and oldest_time >= last_oldest_time:
            break

        bars.extend(chunk)
        last_oldest_time = oldest_time

        if len(rates) < chunk_size:
            break
        start_pos += len(rates)

    return normalize_bars(bars), None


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

            refresh_chunks = 1 if cached_bars else 1_000
            terminal_bars, fetch_error = fetch_mt5_bars_chunked(resolved, tf_const, max_chunks=refresh_chunks)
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


def build_local_features(bars: list[dict], tf_minutes: int) -> list[dict]:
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

    atr_low, atr_high = percentile_bounds(atr_pct)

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
    for i, bar in enumerate(bars):
        atr_key, atr_label = classify_atr24(atr_pct[i], atr_low, atr_high)
        adx_key, adx_label = classify_adx(adx_values[i])
        di_key, di_label = classify_di(plus_di_values[i], minus_di_values[i])
        body_key, body_label, wick_key, wick_label = classify_candle_shape(bar)
        features.append(
            {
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
        )
    return features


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
        "out_count",
        "in_sum",
        "out_sum",
        "in_long_votes",
        "in_short_votes",
        "in_long_wins",
        "out_long_wins",
        "in_short_wins",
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
        self.out_count = 0
        self.in_sum = 0.0
        self.out_sum = 0.0
        self.in_long_votes = 0
        self.in_short_votes = 0
        self.in_long_wins = 0
        self.out_long_wins = 0
        self.in_short_wins = 0
        self.out_short_wins = 0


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
    min_oos_trades = int(settings.get("min_oos_trades", max(5, min_observations // 4)))
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    lot_notional = max(1.0, float(settings.get("lot_notional_usd", 100000.0)))
    commission_per_lot = float(settings.get("commission_per_lot_usd", 7.0))
    commission_per_trade = commission_per_lot * (notional / lot_notional)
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

    days = sorted(day_bars)
    if len(days) < 2:
        return [], f"{symbol}: слишком мало дней для 60/40 split."

    split_idx = int(math.floor(len(days) * split))
    split_idx = max(1, min(split_idx, len(days) - 1))
    in_days = set(days[:split_idx])
    out_days = set(days[split_idx:])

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
                elif day in out_days:
                    out_returns.append(ret)
                    raw_points.append((day, "OOS", ret))

            total_obs = len(in_returns) + len(out_returns)
            if total_obs < min_observations or len(in_returns) < min_in_trades or len(out_returns) < min_oos_trades:
                continue

            long_in = sum(1 for r in in_returns if r > 0.0)
            short_in = sum(1 for r in in_returns if r < 0.0)
            direction = "LONG" if long_in >= short_in else "SHORT"

            in_rate, avg_move_in, avg_pnl_in, _ = calc_direction_stats(in_returns, direction, notional, commission_per_trade)
            out_rate, avg_move_out, avg_pnl_out, total_pnl_out = calc_direction_stats(out_returns, direction, notional, commission_per_trade)
            all_rate, _, _, _ = calc_direction_stats(in_returns + out_returns, direction, notional, commission_per_trade)
            ev_in = avg_pnl_in
            ev_oos = avg_pnl_out
            if ev_in <= 0.0 or ev_oos <= 0.0:
                continue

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

            stability = min(in_rate, out_rate) - 50.0
            score = stability * math.sqrt(max(1, len(out_returns))) + ev_oos
            rows.append(
                {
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
                    "avg_move_in_pct": round(avg_move_in, 5),
                    "avg_move_out_pct": round(avg_move_out, 5),
                    "ev_in_usd": round(ev_in, 2),
                    "ev_oos_usd": round(ev_oos, 2),
                    "avg_pnl_in_usd": round(avg_pnl_in, 2),
                    "avg_pnl_out_usd": round(avg_pnl_out, 2),
                    "total_pnl_out_usd": round(total_pnl_out, 2),
                    "score": round(score, 4),
                    "_curve_points": curve_points,
                }
            )

    progress(progress_end, f"Анализ окон готов: {symbol}")

    first_dt = datetime.fromtimestamp(bars[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    last_dt = datetime.fromtimestamp(bars[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    summary = f"{symbol}: свечей {len(bars)}, дней {len(days)}, split {days[0]}..{days[split_idx - 1]} / {days[split_idx]}..{days[-1]}, период свечей {first_dt}..{last_dt}."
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
    min_oos_trades = int(settings.get("min_oos_trades", max(5, min_observations // 4)))
    min_bars = int(settings["local_min_bars"])
    max_bars = int(settings["local_max_bars"])
    min_horizon = int(settings.get("local_horizon_min_bars", settings.get("local_horizon_bars", 3)))
    max_horizon = int(settings.get("local_horizon_max_bars", settings.get("local_horizon_bars", min_horizon)))
    notional = float(settings["margin_usd"]) * float(settings["leverage"])
    lot_notional = max(1.0, float(settings.get("lot_notional_usd", 100000.0)))
    commission_per_lot = float(settings.get("commission_per_lot_usd", 7.0))
    commission_per_trade = commission_per_lot * (notional / lot_notional)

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
    if len(days) < 2:
        return [], f"{symbol}: слишком мало дней для 60/40 split."

    split_idx = int(math.floor(len(days) * split))
    split_idx = max(1, min(split_idx, len(days) - 1))
    in_days = set(days[:split_idx])
    out_days = set(days[split_idx:])
    day_period = {day: 1 for day in in_days}
    day_period.update({day: 2 for day in out_days})
    period_by_index = [day_period.get(day, 0) for day in day_by_index]

    open_prices = [float(bar["open"]) for bar in bars]
    close_prices = [float(bar["close"]) for bar in bars]
    win_threshold = commission_per_trade / notional if notional > 0.0 else math.inf

    progress(progress_start, f"Локальный N-bar {symbol}: подготовка признаков")
    local_features = build_local_features(bars, tf_minutes)
    feature_variants_by_index = [local_feature_variants(feature) for feature in local_features]

    prep_end = progress_start + (progress_end - progress_start) * 0.20
    scan_start = prep_end
    max_pattern_end = len(bars) - min_horizon - 1
    pattern_entries_by_n: dict[int, list[tuple[int, list[tuple[str, str]]]]] = {}
    n_total = max(1, max_bars - min_bars + 1)
    for n_bars in range(min_bars, max_bars + 1):
        n_index = n_bars - min_bars
        progress(
            progress_start + (prep_end - progress_start) * n_index / n_total,
            f"Локальный N-bar {symbol}: кэш паттернов N={n_bars}",
        )
        thresholds = local_thresholds(bars, n_bars)
        entries: list[tuple[int, list[tuple[str, str]]]] = []
        if max_pattern_end >= n_bars - 1:
            for end_idx in range(n_bars - 1, max_pattern_end + 1):
                matches = local_pattern_matches(bars, end_idx, n_bars, thresholds)
                if matches:
                    entries.append((end_idx, matches))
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
                if period_code == 0:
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
        total_obs = candidate.in_count + candidate.out_count
        if total_obs < min_observations or candidate.in_count < min_in_trades or candidate.out_count < min_oos_trades:
            continue

        direction = "LONG" if candidate.in_long_votes >= candidate.in_short_votes else "SHORT"

        if direction == "LONG":
            in_wins = candidate.in_long_wins
            out_wins = candidate.out_long_wins
            avg_move_in = candidate.in_sum * 100.0 / candidate.in_count
            avg_move_out = candidate.out_sum * 100.0 / candidate.out_count
            avg_pnl_in = candidate.in_sum * notional / candidate.in_count - commission_per_trade
            avg_pnl_out = candidate.out_sum * notional / candidate.out_count - commission_per_trade
            total_pnl_out = candidate.out_sum * notional - candidate.out_count * commission_per_trade
        else:
            in_wins = candidate.in_short_wins
            out_wins = candidate.out_short_wins
            avg_move_in = -candidate.in_sum * 100.0 / candidate.in_count
            avg_move_out = -candidate.out_sum * 100.0 / candidate.out_count
            avg_pnl_in = -candidate.in_sum * notional / candidate.in_count - commission_per_trade
            avg_pnl_out = -candidate.out_sum * notional / candidate.out_count - commission_per_trade
            total_pnl_out = -candidate.out_sum * notional - candidate.out_count * commission_per_trade

        if avg_pnl_in <= 0.0 or avg_pnl_out <= 0.0:
            continue

        in_rate = in_wins * 100.0 / candidate.in_count
        out_rate = out_wins * 100.0 / candidate.out_count
        all_rate = (in_wins + out_wins) * 100.0 / total_obs
        stability = min(in_rate, out_rate) - 50.0
        score = stability * math.sqrt(max(1, candidate.out_count)) + avg_pnl_out
        rows.append(
            {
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
                "avg_move_in_pct": round(avg_move_in, 5),
                "avg_move_out_pct": round(avg_move_out, 5),
                "ev_in_usd": round(avg_pnl_in, 2),
                "ev_oos_usd": round(avg_pnl_out, 2),
                "avg_pnl_in_usd": round(avg_pnl_in, 2),
                "avg_pnl_out_usd": round(avg_pnl_out, 2),
                "total_pnl_out_usd": round(total_pnl_out, 2),
                "score": round(score, 4),
                "_candidate_key": candidate_key,
                "_curve_points": [],
            }
        )

    rows.sort(key=lambda r: (r["score"], r["out_rate"], r["out_obs"], r["ev_oos_usd"]), reverse=True)
    rows = rows[: int(settings["row_limit"])]

    selected_keys = {row["_candidate_key"] for row in rows}
    if selected_keys:
        direction_by_key = {row["_candidate_key"]: row["direction"] for row in rows}
        curves_by_key: dict[tuple[str, int, str], list[dict]] = {key: [] for key in selected_keys}
        cumulative_by_key = {key: 0.0 for key in selected_keys}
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
                    if period_code == 0:
                        continue

                    future_return = (close_prices[end_idx + horizon] - entry_open) / entry_open
                    point_period = "IN" if period_code == 1 else "OOS"
                    point_day = day_by_index[entry_idx]
                    for key, _ in matches:
                        for variant in feature_variants_by_index[end_idx]:
                            candidate_key = (key, horizon, variant["suffix"])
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
        f"{symbol}: локальный N-bar анализ, свечей {len(bars)}, дней {len(days)}, "
        f"N={min_bars}..{max_bars}, горизонт +{min_horizon}..+{max_horizon} бар., split {days[0]}..{days[split_idx - 1]} / {days[split_idx]}..{days[-1]}, "
        f"период свечей {first_dt}..{last_dt}."
    )
    return rows, summary

def write_results(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in RESULT_COLUMNS})


def safe_file_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))


def write_curve_files(results_path: Path, rows: list[dict]) -> None:
    curves_dir = results_path.parent / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, start=1):
        curve_points = row.get("_curve_points") or []
        file_name = "_".join(
            [
                f"{index:04d}",
                safe_file_part(row.get("symbol", "")),
                safe_file_part(row.get("timeframe", "")),
                safe_file_part(row.get("window", "")),
                safe_file_part(row.get("direction", "")),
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
        f.write(f"Источник: {settings['source']}, таймфрейм: {settings['timeframe']}, split: {settings['split_in_sample']:.0%}/{settings['split_out_sample']:.0%}\n")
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
            direction = "рост" if row["direction"] == "LONG" else "падение"
            f.write(
                f"- {symbol}: {row['window']} чаще дает {direction}; "
                f"in-sample {row['in_rate']}% ({row['in_obs']} сделок), "
                f"out-of-sample {row['out_rate']}% ({row['out_obs']} сделок), "
                f"EV OOS ${row['ev_oos_usd']}.\n"
            )

        f.write("\nВажно: EV и PnL здесь модельные: notional = margin * leverage, комиссия учтена, проскальзывание и swap не учтены.\n")


def run_analysis(settings_path: Path, results_path: Path, summary_path: Path) -> int:
    settings = read_settings(settings_path)
    symbols = [s.strip().upper() for s in settings["symbols"] if str(s).strip()]
    timeframe = str(settings["timeframe"]).upper()
    analysis_mode = str(settings.get("analysis_mode", "time_windows")).lower()
    source = "ticks" if timeframe == "TICK" else "mt5"
    settings["source"] = source
    start_dt = parse_date_bound(settings.get("history_from"), is_end=False)
    end_dt = parse_date_bound(settings.get("history_to"), is_end=True)

    if timeframe not in TF_MINUTES:
        raise ValueError(f"Неподдерживаемый таймфрейм: {timeframe}")

    progress(1, "Старт анализа")
    log(f"Старт анализа: {len(symbols)} символов, {timeframe}, режим {analysis_mode}, источник {source}.")
    if start_dt or end_dt:
        start_text = start_dt.strftime("%Y-%m-%d") if start_dt else "начало истории"
        end_text = (end_dt - timedelta(days=1)).strftime("%Y-%m-%d") if end_dt else "сегодня"
        log(f"Период истории: {start_text}..{end_text}.")
    elif source == "ticks":
        log("Используется вся доступная локальная tick history из tick_store_v2 и его read-only индекса.")
    else:
        log("История MT5 загружается чанками напрямую из терминала и сохраняется в кэш программы.")

    all_messages: list[str] = []
    all_messages.append(f"Фильтр ликвидности: окна, пересекающие {EXCLUDED_LIQUIDITY_TEXT}, исключены из подбора паттернов.")
    mt5_data: dict[str, list[dict]] = {}
    tick_data: dict[str, list[dict]] = {}
    cache_root = results_path.parent / "mt5_cache"

    if source == "mt5":
        mt5_data, messages = fetch_mt5_bars(symbols, timeframe, start_dt, end_dt, cache_root, 5.0, 35.0)
        all_messages.extend(messages)

    if source == "ticks":
        tick_data, messages = fetch_tick_bars(symbols, timeframe, settings["tick_store_path"], start_dt, end_dt, 5.0, 35.0)
        all_messages.extend(messages)

    rows: list[dict] = []
    symbol_summaries: list[str] = []
    source_label = {"mt5": "MT5", "ticks": "Ticks", "mt5_ticks": "MT5+Ticks"}.get(source, source)

    total_symbols = max(1, len(symbols))
    for symbol_index, symbol in enumerate(symbols, start=1):
        if source == "mt5":
            bars = mt5_data.get(symbol, [])
        else:
            bars = tick_data.get(symbol, [])

        symbol_start = 35.0 + 60.0 * (symbol_index - 1) / total_symbols
        symbol_end = 35.0 + 60.0 * symbol_index / total_symbols
        progress(symbol_start, f"Анализ {symbol_index}/{total_symbols}: {symbol}")
        if analysis_mode == "local_nbar":
            symbol_rows, summary = analyze_local_symbol(symbol, source_label, timeframe, bars, settings, symbol_start, symbol_end)
        else:
            symbol_rows, summary = analyze_symbol(symbol, source_label, timeframe, bars, settings, symbol_start, symbol_end)
        rows.extend(symbol_rows)
        symbol_summaries.append(summary)
        log(f"Анализ {summary} Найдено строк: {len(symbol_rows)}.")

    rows.sort(key=lambda r: (r["score"], r["out_rate"], r["out_obs"], r["ev_oos_usd"]), reverse=True)
    rows = rows[: int(settings["row_limit"])]

    progress(96, "Запись графиков и CSV")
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

    analyze = sub.add_parser("analyze")
    analyze.add_argument("--settings", required=True)
    analyze.add_argument("--results", required=True)
    analyze.add_argument("--summary", required=True)

    args = parser.parse_args()
    try:
        if args.command == "analyze":
            return run_analysis(Path(args.settings), Path(args.results), Path(args.summary))
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
