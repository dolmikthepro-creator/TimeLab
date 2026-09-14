from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import frozen_sweep_forward_monitor as source
from research import institutional_sweep_v2_test as study


MONITOR_VERSION = 2


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_spec(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    spec = json.loads(raw.decode("utf-8-sig"))
    digest = hashlib.sha256(raw).hexdigest()
    if spec.get("strategy") not in {
        "sweep_improvement_v3_parallel_shadow",
        "sweep_improvement_v4_upper_shadow",
        "sweep_improvement_v5_close_quality_shadow",
    }:
        raise ValueError("unexpected shadow strategy specification")
    if spec.get("autotrade_enabled") is not False or spec.get("parameters_locked") is not True:
        raise ValueError("shadow specification must be locked and research-only")
    candidates = spec.get("candidates")
    if not isinstance(candidates, list) or not (1 <= len(candidates) <= 8):
        raise ValueError("one to eight frozen shadow candidates are required")
    names = [str(candidate.get("name", "")) for candidate in candidates]
    if len(set(names)) != len(names) or any(not name for name in names):
        raise ValueError("candidate names must be unique and non-empty")
    allowed_features = {"atr_ratio100", "trend_extension", "sweep", "h1_close_quality"}
    for candidate in candidates:
        conditions = candidate_conditions(candidate)
        if not conditions:
            raise ValueError("candidate must define at least one condition")
        for condition in conditions:
            feature = condition.get("feature")
            if feature not in allowed_features:
                raise ValueError(f"unsupported shadow feature: {feature}")
            if "equals" in condition:
                if feature != "sweep" or str(condition["equals"]) not in {"UPPER", "LOWER"}:
                    raise ValueError("only UPPER/LOWER equality is supported")
                continue
            lower = condition.get("min_inclusive")
            upper = condition.get("max_inclusive")
            if lower is not None and not math.isfinite(float(lower)):
                raise ValueError("candidate lower bound must be finite or null")
            if upper is not None and not math.isfinite(float(upper)):
                raise ValueError("candidate upper bound must be finite or null")
            if lower is not None and upper is not None and float(lower) > float(upper):
                raise ValueError("candidate lower bound exceeds upper bound")
    if list(spec.get("horizons_market_hours", [])) != [6, 12, 24, 48]:
        raise ValueError("shadow horizons must remain frozen at 6/12/24/48 hours")
    if spec.get("entry_mode") != "h1_reversal":
        raise ValueError("shadow candidates must use the frozen H1 reversal entry")
    return spec, digest


def validate_selection_artifact(spec_path: Path, spec: dict) -> None:
    artifacts = [{
        "path": spec["selection_artifact"],
        "sha256": spec["selection_artifact_sha256"],
    }, *list(spec.get("supporting_artifacts", []))]
    for item in artifacts:
        artifact = (spec_path.parent / str(item["path"])).resolve()
        if not artifact.is_file():
            raise FileNotFoundError(f"selection artifact is missing: {artifact}")
        if file_sha256(artifact) != str(item["sha256"]):
            raise ValueError("selection artifact changed after shadow freeze")


def number(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def candidate_conditions(candidate: dict) -> list[dict]:
    conditions = candidate.get("conditions")
    if isinstance(conditions, list):
        return [dict(condition) for condition in conditions]
    if candidate.get("feature"):
        return [{
            "feature": candidate["feature"],
            "min_inclusive": candidate.get("min_inclusive"),
            "max_inclusive": candidate.get("max_inclusive"),
        }]
    return []


def condition_text(condition: dict) -> str:
    feature = str(condition["feature"])
    if "equals" in condition:
        return f"{feature}={condition['equals']}"
    lower = condition.get("min_inclusive")
    upper = condition.get("max_inclusive")
    if lower is None:
        return f"{feature}≤{upper}"
    if upper is None:
        return f"{feature}≥{lower}"
    return f"{lower}≤{feature}≤{upper}"


def candidate_rule_text(candidate: dict) -> str:
    return " + ".join(condition_text(condition) for condition in candidate_conditions(candidate))


def evaluate_candidate(signal: dict, candidate: dict) -> tuple[bool, str, object]:
    conditions = candidate_conditions(candidate)
    values: list[str] = []
    single = len(conditions) == 1
    single_value: object = None
    for condition in conditions:
        feature = str(condition["feature"])
        if "equals" in condition:
            value = str(signal.get(feature, ""))
            single_value = value
            values.append(f"{feature}={value or 'missing'}")
            if not value:
                return False, f"missing_{feature}", single_value if single else ";".join(values)
            if value != str(condition["equals"]):
                reason = "not_equal" if single else f"{feature}_not_equal"
                return False, reason, single_value if single else ";".join(values)
            continue
        value = number(signal.get(feature))
        single_value = value
        values.append(f"{feature}={'missing' if value is None else value}")
        if value is None:
            return False, f"missing_{feature}", single_value if single else ";".join(values)
        lower = condition.get("min_inclusive")
        upper = condition.get("max_inclusive")
        if lower is not None and value < float(lower):
            reason = "below_minimum" if single else f"{feature}_below_minimum"
            return False, reason, single_value if single else ";".join(values)
        if upper is not None and value > float(upper):
            reason = "above_maximum" if single else f"{feature}_above_maximum"
            return False, reason, single_value if single else ";".join(values)
    return True, "passed", single_value if single else ";".join(values)


def signal_time_ms(signal: dict) -> int:
    parsed = number(signal.get("signal_time_ms"))
    if parsed is not None:
        return int(parsed)
    day = str(signal.get("signal_date", ""))
    if not day:
        raise ValueError("source signal has neither signal_time_ms nor signal_date")
    return study.parse_day(day)


def build_audit_rows(signals: list[dict], spec: dict) -> list[dict]:
    start_ms = study.parse_day(str(spec["monitor_start"]))
    rows: list[dict] = []
    for signal in signals:
        if signal_time_ms(signal) < start_ms:
            continue
        for candidate in spec["candidates"]:
            passed, reason, value = evaluate_candidate(signal, candidate)
            conditions = candidate_conditions(candidate)
            rows.append({
                "candidate": candidate["name"],
                "candidate_label": candidate["label"],
                "signal_id": signal.get("signal_id", ""),
                "symbol": signal.get("symbol", ""),
                "signal_date": signal.get("signal_date", ""),
                "predicted_direction": signal.get("predicted_direction", ""),
                "base_status": signal.get("status", ""),
                "qualifies": int(passed),
                "qualification_reason": reason,
                "feature": "+".join(str(condition["feature"]) for condition in conditions),
                "feature_value": "" if value is None else value,
                "min_inclusive": "" if len(conditions) != 1 or conditions[0].get("min_inclusive") is None else conditions[0]["min_inclusive"],
                "max_inclusive": "" if len(conditions) != 1 or conditions[0].get("max_inclusive") is None else conditions[0]["max_inclusive"],
                "confirmation_close_utc": signal.get("confirmation_close_utc", ""),
                "h1_entry_utc": signal.get("h1_entry_utc", ""),
                "news_context": signal.get("news_context", "no_calendar"),
                "source_first_seen_utc": signal.get("first_seen_utc", ""),
                "source_last_updated_utc": signal.get("last_updated_utc", ""),
            })
    rows.sort(key=lambda row: (row["signal_date"], row["symbol"], row["candidate"]))
    return rows


def build_excursion_rows(source_rows: list[dict], audit_rows: list[dict], spec: dict) -> list[dict]:
    qualified = {
        (str(row["candidate"]), str(row["signal_id"]))
        for row in audit_rows
        if int(row["qualifies"]) == 1
    }
    entry_mode = str(spec["entry_mode"])
    rows: list[dict] = []
    for source_row in source_rows:
        if str(source_row.get("entry_mode", "")) != entry_mode:
            continue
        signal_id = str(source_row.get("signal_id", ""))
        for candidate in spec["candidates"]:
            name = str(candidate["name"])
            if (name, signal_id) not in qualified:
                continue
            rows.append({"candidate": name, **source_row})
    rows.sort(key=lambda row: (
        str(row.get("signal_date", "")), str(row.get("symbol", "")),
        str(row["candidate"]), int(float(row.get("horizon_market_hours", 0) or 0)),
    ))
    return rows


def complete_rows(rows: list[dict], candidate: str, horizon: int) -> list[dict]:
    return [
        row for row in rows
        if str(row["candidate"]) == candidate
        and int(float(row.get("horizon_market_hours", 0) or 0)) == horizon
        and int(float(row.get("complete", 0) or 0)) == 1
    ]


def summarize(audit_rows: list[dict], excursion_rows: list[dict], spec: dict) -> list[dict]:
    summaries: list[dict] = []
    for candidate in spec["candidates"]:
        name = str(candidate["name"])
        eligible = [row for row in audit_rows if row["candidate"] == name and int(row["qualifies"]) == 1]
        confirmed = [row for row in eligible if str(row["base_status"]).startswith("confirmed")]
        for horizon in spec["horizons_market_hours"]:
            selected = complete_rows(excursion_rows, name, int(horizon))
            close = np.asarray([float(row["close_move_atr"]) for row in selected], dtype=np.float64)
            net = np.asarray([float(row["close_net_atr"]) for row in selected], dtype=np.float64)
            mfe = np.asarray([float(row["mfe_atr"]) for row in selected], dtype=np.float64)
            mae = np.asarray([float(row["mae_atr"]) for row in selected], dtype=np.float64)
            hits = int(np.count_nonzero(close > 0.0))
            ci_low, ci_high = source.wilson_interval(hits, len(selected))
            summaries.append({
                "candidate": name,
                "candidate_label": candidate["label"],
                "horizon_market_hours": int(horizon),
                "eligible_signals": len(eligible),
                "confirmed_signals": len(confirmed),
                "complete_events": len(selected),
                "direction_hit_pct": 100.0 * hits / len(selected) if selected else 0.0,
                "hit_ci_low_pct": ci_low,
                "hit_ci_high_pct": ci_high,
                "mean_close_atr": float(np.mean(close)) if len(close) else 0.0,
                "mean_net_atr": float(np.mean(net)) if len(net) else 0.0,
                "mean_mfe_atr": float(np.mean(mfe)) if len(mfe) else 0.0,
                "mean_mae_atr": float(np.mean(mae)) if len(mae) else 0.0,
            })
    return summaries


def pair_breakdowns(excursion_rows: list[dict], spec: dict, horizon: int = 24) -> list[dict]:
    result: list[dict] = []
    for candidate in spec["candidates"]:
        name = str(candidate["name"])
        selected = complete_rows(excursion_rows, name, horizon)
        for symbol in sorted({str(row.get("symbol", "")) for row in selected}):
            group = [row for row in selected if str(row.get("symbol", "")) == symbol]
            close = np.asarray([float(row["close_move_atr"]) for row in group], dtype=np.float64)
            net = np.asarray([float(row["close_net_atr"]) for row in group], dtype=np.float64)
            mfe = np.asarray([float(row["mfe_atr"]) for row in group], dtype=np.float64)
            mae = np.asarray([float(row["mae_atr"]) for row in group], dtype=np.float64)
            hits = int(np.count_nonzero(close > 0.0))
            ci_low, ci_high = source.wilson_interval(hits, len(group))
            result.append({
                "candidate": name,
                "symbol": symbol,
                "horizon_market_hours": horizon,
                "events": len(group),
                "direction_hit_pct": 100.0 * hits / len(group),
                "hit_ci_low_pct": ci_low,
                "hit_ci_high_pct": ci_high,
                "mean_close_atr": float(np.mean(close)),
                "mean_net_atr": float(np.mean(net)),
                "mean_mfe_atr": float(np.mean(mfe)),
                "mean_mae_atr": float(np.mean(mae)),
            })
    return result


def candidate_state(audit_rows: list[dict], excursion_rows: list[dict], name: str, target: int) -> dict:
    eligible = [row for row in audit_rows if row["candidate"] == name and int(row["qualifies"]) == 1]
    confirmed = [row for row in eligible if str(row["base_status"]).startswith("confirmed")]
    complete_48 = complete_rows(excursion_rows, name, 48)
    return {
        "eligible_signals": len(eligible),
        "confirmed_signals": len(confirmed),
        "complete_48h_signals": len(complete_48),
        "remaining_confirmed_to_target": max(0, target - len(confirmed)),
        "status": "READY_FOR_LOCKED_REVIEW" if len(confirmed) >= target else "COLLECTING_FORWARD",
    }


def build_state(
    old_state: dict | None,
    spec: dict,
    spec_hash: str,
    base_state: dict,
    as_of: str,
    audit_rows: list[dict],
    excursion_rows: list[dict],
    now_iso: str,
) -> dict:
    target = int(spec["target_confirmed_per_candidate"])
    states = {
        str(candidate["name"]): candidate_state(
            audit_rows, excursion_rows, str(candidate["name"]), target
        )
        for candidate in spec["candidates"]
    }
    ready = all(value["status"] == "READY_FOR_LOCKED_REVIEW" for value in states.values())
    return {
        "monitor_version": MONITOR_VERSION,
        "strategy": spec["strategy"],
        "status": "READY_FOR_LOCKED_REVIEW" if ready else "COLLECTING_FORWARD",
        "autotrade_enabled": False,
        "parameters_locked": True,
        "created_utc": (old_state or {}).get("created_utc", now_iso),
        "last_run_utc": now_iso,
        "monitor_start": spec["monitor_start"],
        "as_of_exclusive": as_of,
        "frozen_spec_sha256": spec_hash,
        "source_monitor_start": base_state["monitor_start"],
        "source_frozen_spec_sha256": base_state["frozen_spec_sha256"],
        "source_as_of_exclusive": base_state["as_of_exclusive"],
        "target_confirmed_per_candidate": target,
        "source_signals_after_start": len({row["signal_id"] for row in audit_rows}),
        "candidates": states,
        "decision_rule": spec["decision_rule"],
    }


def fmt(value: object, digits: int = 3) -> str:
    return source.format_float(value, digits)


def report_lines(
    state: dict,
    spec: dict,
    audit_rows: list[dict],
    summaries: list[dict],
    breakdowns: list[dict],
) -> list[str]:
    lines = [
        "# Frozen Sweep Parallel Shadow Monitor",
        "",
        "## Состояние",
        "",
        f"- Новая чистая граница: **{state['monitor_start']}**.",
        f"- Данные учтены строго до: **{state['as_of_exclusive']} UTC**.",
        f"- Исходных sweep-сигналов после новой границы: **{state['source_signals_after_start']}**.",
        "- Основной монитор не меняется; этот журнал только параллельно размечает его сигналы.",
        "- SL/TP, размер позиции и автоторговля отсутствуют; параметры заблокированы.",
        "",
        "## Замороженные кандидаты",
        "",
        "| Кандидат | Правило | Прошло | H1 подтверждено | Полных 48h | Осталось до 50 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for candidate in spec["candidates"]:
        name = str(candidate["name"])
        candidate_status = state["candidates"][name]
        rule = candidate_rule_text(candidate)
        lines.append(
            f"| `{name}` | {rule} | {candidate_status['eligible_signals']} | "
            f"{candidate_status['confirmed_signals']} | {candidate_status['complete_48h_signals']} | "
            f"{candidate_status['remaining_confirmed_to_target']} |"
        )
    lines.extend([
        "",
        "## Результаты без SL/TP",
        "",
        "| Кандидат | Горизонт | N | Направление | 95% CI | Mean close, ATR | Net, ATR | MFE | MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summaries:
        lines.append(
            f"| `{row['candidate']}` | {row['horizon_market_hours']}h | {row['complete_events']} | "
            f"{fmt(row['direction_hit_pct'], 1)}% | {fmt(row['hit_ci_low_pct'], 1)}…{fmt(row['hit_ci_high_pct'], 1)}% | "
            f"{fmt(row['mean_close_atr'])} | {fmt(row['mean_net_atr'])} | "
            f"{fmt(row['mean_mfe_atr'])} | {fmt(row['mean_mae_atr'])} |"
        )
    lines.extend([
        "",
        "## Разрез по парам, 24h",
        "",
        "| Кандидат | Пара | N | Направление | 95% CI | Net, ATR | MFE | MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in breakdowns:
        lines.append(
            f"| `{row['candidate']}` | {row['symbol']} | {row['events']} | "
            f"{fmt(row['direction_hit_pct'], 1)}% | {fmt(row['hit_ci_low_pct'], 1)}…{fmt(row['hit_ci_high_pct'], 1)}% | "
            f"{fmt(row['mean_net_atr'])} | {fmt(row['mean_mfe_atr'])} | {fmt(row['mean_mae_atr'])} |"
        )
    if not breakdowns:
        lines.append("| — | — | 0 | — | — | — | — | — |")
    lines.extend([
        "",
        "## Аудит всех новых исходных сигналов",
        "",
        "| Дата | Пара | Кандидат | Прошёл | Причина | Значение | Базовый статус |",
        "|---|---|---|---:|---|---:|---|",
    ])
    for row in audit_rows[-40:]:
        value = row["feature_value"]
        value_text = fmt(value) if isinstance(value, (int, float)) else str(value or "—")
        lines.append(
            f"| {row['signal_date']} | {row['symbol']} | `{row['candidate']}` | {row['qualifies']} | "
            f"{row['qualification_reason']} | {value_text} | {row['base_status']} |"
        )
    if not audit_rows:
        lines.append("| — | — | — | — | Новых сигналов после заморозки пока нет | — | — |")
    lines.extend([
        "",
        "## Правило решения",
        "",
        str(spec["decision_rule"]),
        "",
        "Сигналы до новой границы не подгружаются задним числом. Результаты оцениваются только после закрытых H1-баров. MFE/MAE не определяют порядок high/low внутри свечи и не являются симуляцией стопов.",
        "",
        "## Файлы",
        "",
        "- `signal_audit.csv` — каждый новый исходный сигнал и решение каждого фильтра.",
        "- `excursions.csv` — только прошедшие фильтр H1-наблюдения на 6/12/24/48 часах.",
        "- `summary.csv` — агрегаты кандидатов.",
        "- `breakdowns.csv` — 24-часовой разрез по валютным парам.",
        "- `state.json` — замороженная граница, хэши и прогресс до 50 сигналов.",
    ])
    return lines


def validate_source_state(base_state: dict, spec: dict, as_of: str) -> None:
    if base_state.get("strategy") != spec.get("source_strategy"):
        raise ValueError("source monitor strategy does not match frozen shadow spec")
    if base_state.get("monitor_start") != spec.get("source_monitor_start"):
        raise ValueError("source monitor start changed")
    if base_state.get("frozen_spec_sha256") != spec.get("source_frozen_spec_sha256"):
        raise ValueError("source strategy hash changed")
    if base_state.get("parameters_locked") is not True or base_state.get("autotrade_enabled") is not False:
        raise ValueError("source monitor is not locked research-only state")
    if str(base_state.get("as_of_exclusive")) != as_of:
        raise ValueError("source monitor must be refreshed to the same as-of date first")


def run(args: argparse.Namespace) -> dict:
    spec_path = Path(args.frozen_spec).resolve()
    base_dir = Path(args.base_output_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    spec, spec_hash = load_frozen_spec(spec_path)
    validate_selection_artifact(spec_path, spec)

    base_state_path = base_dir / "state.json"
    if not base_state_path.is_file():
        raise FileNotFoundError(f"source monitor state is missing: {base_state_path}")
    base_state = json.loads(base_state_path.read_text(encoding="utf-8-sig"))
    validate_source_state(base_state, spec, args.as_of)

    state_path = output_dir / "state.json"
    old_state = json.loads(state_path.read_text(encoding="utf-8-sig")) if state_path.is_file() else None
    if old_state:
        if old_state.get("frozen_spec_sha256") != spec_hash:
            raise ValueError("shadow specification changed after monitoring began")
        if old_state.get("monitor_start") != spec.get("monitor_start"):
            raise ValueError("shadow monitor start changed")
        if str(old_state.get("as_of_exclusive", "")) > args.as_of:
            raise ValueError("shadow as-of cannot move backwards")

    signals_path = base_dir / "signals.csv"
    excursions_path = base_dir / "excursions.csv"
    source_signals = source.read_delimited_rows(signals_path) if signals_path.is_file() else []
    source_excursions = source.read_delimited_rows(excursions_path) if excursions_path.is_file() else []
    audit_rows = build_audit_rows(source_signals, spec)
    excursion_rows = build_excursion_rows(source_excursions, audit_rows, spec)
    summaries = summarize(audit_rows, excursion_rows, spec)
    breakdowns = pair_breakdowns(excursion_rows, spec)
    now_iso = datetime.now(tz=timezone.utc).isoformat()
    state = build_state(
        old_state, spec, spec_hash, base_state, args.as_of,
        audit_rows, excursion_rows, now_iso,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    source.write_csv_atomic(output_dir / "signal_audit.csv", audit_rows, [
        "candidate", "candidate_label", "signal_id", "symbol", "signal_date",
        "predicted_direction", "base_status", "qualifies", "qualification_reason",
        "feature", "feature_value", "min_inclusive", "max_inclusive",
        "confirmation_close_utc", "h1_entry_utc", "news_context",
    ])
    source.write_csv_atomic(output_dir / "excursions.csv", excursion_rows, [
        "candidate", "signal_id", "symbol", "signal_date", "entry_mode", "entry_utc",
        "direction", "horizon_market_hours", "complete", "close_move_atr",
        "close_net_atr", "mfe_atr", "mae_atr",
    ])
    source.write_csv_atomic(output_dir / "summary.csv", summaries, [
        "candidate", "candidate_label", "horizon_market_hours", "eligible_signals",
        "confirmed_signals", "complete_events", "direction_hit_pct", "hit_ci_low_pct",
        "hit_ci_high_pct", "mean_close_atr", "mean_net_atr", "mean_mfe_atr", "mean_mae_atr",
    ])
    source.write_csv_atomic(output_dir / "breakdowns.csv", breakdowns, [
        "candidate", "symbol", "horizon_market_hours", "events", "direction_hit_pct",
        "hit_ci_low_pct", "hit_ci_high_pct", "mean_close_atr", "mean_net_atr",
        "mean_mfe_atr", "mean_mae_atr",
    ])
    source.write_text_atomic(state_path, json.dumps(state, ensure_ascii=False, indent=2))
    source.write_text_atomic(
        output_dir / "report.md",
        "\n".join(report_lines(state, spec, audit_rows, summaries, breakdowns)),
    )
    counts = ", ".join(
        f"{name}={values['confirmed_signals']}/{state['target_confirmed_per_candidate']}"
        for name, values in state["candidates"].items()
    )
    print(f"SHADOW_MONITOR {counts}", flush=True)
    print(f"REPORT {output_dir / 'report.md'}", flush=True)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Frozen parallel forward watcher for two preselected D1 sweep filters"
    )
    parser.add_argument("--base-output-dir", required=True)
    parser.add_argument("--frozen-spec", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--as-of", default=datetime.now(tz=timezone.utc).date().isoformat())
    run(parser.parse_args())


if __name__ == "__main__":
    main()
