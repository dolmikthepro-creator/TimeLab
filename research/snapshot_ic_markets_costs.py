from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import mt5_time_pattern_bridge as bridge


def symbol_cost(symbol: str, notional: float, slippage_bps: float) -> dict:
    all_symbols = bridge.mt5.symbols_get() or []
    resolved = bridge.find_mt5_symbol(symbol, all_symbols)
    if not resolved:
        return {"symbol": symbol, "error": "symbol_not_found"}
    bridge.mt5.symbol_select(resolved, True)
    info = bridge.mt5.symbol_info(resolved)
    tick = bridge.mt5.symbol_info_tick(resolved)
    if info is None or tick is None:
        return {"symbol": symbol, "resolved_symbol": resolved, "error": "quote_unavailable"}

    bid = float(getattr(tick, "bid", 0.0) or 0.0)
    ask = float(getattr(tick, "ask", 0.0) or 0.0)
    midpoint = (bid + ask) * 0.5
    tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0)
    tick_value = float(getattr(info, "trade_tick_value", 0.0) or 0.0)
    if midpoint <= 0.0 or ask < bid or tick_size <= 0.0 or tick_value <= 0.0:
        return {"symbol": symbol, "resolved_symbol": resolved, "error": "invalid_contract_data"}

    account_notional_per_lot = midpoint * tick_value / tick_size
    commission_per_lot = 7.0
    commission_bps = commission_per_lot / account_notional_per_lot * 10_000.0
    spread_bps = (ask - bid) / midpoint * 10_000.0
    total_cost_bps = spread_bps + commission_bps + slippage_bps
    target_volume = notional / account_notional_per_lot
    volume_min = float(getattr(info, "volume_min", 0.0) or 0.0)
    volume_step = float(getattr(info, "volume_step", 0.0) or 0.0)
    executable_volume = 0.0
    if target_volume >= volume_min and volume_step > 0.0:
        executable_volume = math.floor((target_volume + 1e-12) / volume_step) * volume_step

    return {
        "symbol": symbol,
        "resolved_symbol": resolved,
        "bid": bid,
        "ask": ask,
        "midpoint": midpoint,
        "spread_bps": spread_bps,
        "commission_bps": commission_bps,
        "slippage_bps": slippage_bps,
        "total_round_trip_cost_bps": total_cost_bps,
        "round_trip_cost_usd_at_target_notional": notional * total_cost_bps * 0.0001,
        "account_notional_per_lot": account_notional_per_lot,
        "target_volume_lots": target_volume,
        "executable_volume_lots": executable_volume,
        "minimum_volume_lots": volume_min,
        "volume_step_lots": volume_step,
        "contract_size": float(getattr(info, "trade_contract_size", 0.0) or 0.0),
        "tick_size": tick_size,
        "tick_value_account_currency": tick_value,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--notional", type=float, default=5000.0)
    parser.add_argument("--slippage-bps", type=float, default=0.2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    initialized, messages = bridge.initialize_ic_markets_mt5()
    if not initialized:
        raise RuntimeError("; ".join(messages))
    try:
        account = bridge.mt5.account_info()
        terminal = bridge.mt5.terminal_info()
        terminal_path = str(getattr(terminal, "path", "")) if terminal is not None else ""
        expected = str(bridge.IC_MARKETS_TERMINAL_DIR)
        if Path(terminal_path).resolve() != Path(expected).resolve():
            raise RuntimeError(f"Refusing non-IC-Markets terminal: {terminal_path}")
        symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
        rows = {symbol: symbol_cost(symbol, args.notional, args.slippage_bps) for symbol in symbols}
        payload = {
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "terminal_path": terminal_path,
            "account_server": str(getattr(account, "server", "")) if account is not None else "",
            "account_currency": str(getattr(account, "currency", "")) if account is not None else "",
            "commission_per_lot_usd_round_trip": 7.0,
            "target_notional_usd": args.notional,
            "symbols": rows,
        }
    finally:
        bridge.mt5.shutdown()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    failures = [symbol for symbol, row in rows.items() if row.get("error")]
    print(f"SNAPSHOT {len(rows) - len(failures)}/{len(rows)} -> {output}")
    if failures:
        print("FAILED " + ",".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
