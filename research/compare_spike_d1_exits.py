from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import spike_retrace_strategy_test as study


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def number(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def run(args: argparse.Namespace) -> None:
    cache_root = Path(args.cache_root).resolve()
    costs = study.load_costs(Path(args.costs).resolve())
    final_rows = read_csv(Path(args.final_csv).resolve())
    grid_rows = read_csv(Path(args.exit_grid_csv).resolve())
    champion = next(row for row in final_rows if row.get("frozen_overall_champion") == "1")
    timeframe = str(champion["timeframe"])
    signal_key = str(champion["signal_key"])
    hold = int(float(champion["hold_bars"]))
    alternate_mode = "fixed" if champion["exit_mode"] != "fixed" else "smart_trailing"
    alternate_pool = [
        row for row in grid_rows
        if row["timeframe"] == timeframe
        and row["signal_key"] == signal_key
        and int(float(row["hold_bars"])) == hold
        and row["exit_mode"] == alternate_mode
    ]
    if not alternate_pool:
        raise RuntimeError("No alternate exit grid rows for the champion signal")
    alternate = max(alternate_pool, key=lambda row: number(row, "exit_quality", -1e9))
    alternate_config = {
        "exit_mode": alternate_mode,
        "sl_atr": number(alternate, "sl_atr"),
        "tp_atr": number(alternate, "tp_atr"),
        "activation_atr": number(alternate, "activation_atr"),
        "trail_atr": number(alternate, "trail_atr"),
    }

    specs = study.signal_specs()
    pairs = study.load_timeframe(cache_root, timeframe, costs, specs)
    outcomes = study.simulate_exit(pairs, signal_key, hold, 3, alternate_config)
    alternate_final = study.final_metrics(outcomes, seed=20_260_902 + 9_991)
    periods = {
        pair.pair_id: (
            int(pair.time[int(len(pair.time) * study.search.SPLIT_EDGES[2])]),
            int(pair.time[-1]) + study.bridge.TF_MINUTES[timeframe] * 60_000,
        )
        for pair in pairs
    }
    alternate_portfolio, _ = study.portfolio_simulation(outcomes, periods)
    smart_portfolio_rows = read_csv(Path(args.portfolio_csv).resolve())
    smart_portfolio = smart_portfolio_rows[0] if smart_portfolio_rows else {}

    rows = [
        {
            "exit_variant": "smart_trailing_frozen",
            "signal_key": signal_key,
            "hold_bars": hold,
            "sl_atr": number(champion, "sl_atr"),
            "tp_atr": "",
            "activation_atr": number(champion, "activation_atr"),
            "trail_atr": number(champion, "trail_atr"),
            "development_floor_r": number(champion, "exit_development_floor_r"),
            "plateau_median_floor_r": number(champion, "plateau_median_floor_r"),
            "plateau_positive_pct": number(champion, "plateau_positive_pct"),
            "final_events": int(float(champion["final_events"])),
            "final_hit_pct": number(champion, "final_hit_pct"),
            "final_mean_r": number(champion, "final_mean_r"),
            "final_profit_factor": number(champion, "final_profit_factor"),
            "final_block_ci_low_r": number(champion, "final_block_ci_low_r"),
            "final_block_ci_high_r": number(champion, "final_block_ci_high_r"),
            "portfolio_net_profit_usd": number(smart_portfolio, "net_profit_usd"),
            "portfolio_return_pct": number(smart_portfolio, "return_pct"),
            "portfolio_max_drawdown_pct": number(smart_portfolio, "max_drawdown_pct_of_start"),
            "development_exit_stable": int(float(champion["development_exit_stable"])),
        },
        {
            "exit_variant": "fixed_best_development",
            "signal_key": signal_key,
            "hold_bars": hold,
            "sl_atr": alternate_config["sl_atr"],
            "tp_atr": alternate_config["tp_atr"],
            "activation_atr": "",
            "trail_atr": "",
            "development_floor_r": number(alternate, "exit_development_floor_r"),
            "plateau_median_floor_r": number(alternate, "plateau_median_floor_r"),
            "plateau_positive_pct": number(alternate, "plateau_positive_pct"),
            "final_events": alternate_final["events"],
            "final_hit_pct": alternate_final["hit_pct"],
            "final_mean_r": alternate_final["mean_r"],
            "final_profit_factor": alternate_final["profit_factor"],
            "final_block_ci_low_r": alternate_final["block_ci_low_r"],
            "final_block_ci_high_r": alternate_final["block_ci_high_r"],
            "portfolio_net_profit_usd": alternate_portfolio.get("net_profit_usd", 0.0),
            "portfolio_return_pct": alternate_portfolio.get("return_pct", 0.0),
            "portfolio_max_drawdown_pct": alternate_portfolio.get("max_drawdown_pct_of_start", 0.0),
            "development_exit_stable": int(
                number(alternate, "exit_development_floor_r") > 0.0
                and number(alternate, "plateau_median_floor_r") > 0.0
                and number(alternate, "plateau_positive_pct") >= 60.0
            ),
        },
    ]
    study.write_csv(Path(args.output_csv).resolve(), rows)
    for row in rows:
        print(
            f"{row['exit_variant']}: Final N={row['final_events']} "
            f"meanR={float(row['final_mean_r']):.6f} PF={float(row['final_profit_factor']):.4f} "
            f"portfolio=${float(row['portfolio_net_profit_usd']):.2f} "
            f"DD={float(row['portfolio_max_drawdown_pct']):.2f}% stable={row['development_exit_stable']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fixed and smart exits on the same frozen D1 sweep signals")
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--costs", required=True)
    parser.add_argument("--final-csv", required=True)
    parser.add_argument("--exit-grid-csv", required=True)
    parser.add_argument("--portfolio-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
