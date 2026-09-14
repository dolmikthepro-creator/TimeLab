# Frozen pre-optimization search for exact regression/benchmark comparisons.
from bridge.mt5_time_pattern_bridge import *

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
    feature_variants_by_index = [local_feature_variants(feature) for feature in local_features]

    prep_end = progress_start + (progress_end - progress_start) * 0.20
    scan_start = prep_end
    max_pattern_end = len(bars) - min_horizon - 1
    pattern_entries_by_n: dict[int, list[tuple[int, list[tuple[str, str]]]]] = {}
    thresholds_by_n: dict[int, tuple[float, float, float]] = {}
    n_total = max(1, max_bars - min_bars + 1)
    for n_bars in range(min_bars, max_bars + 1):
        n_index = n_bars - min_bars
        progress(
            progress_start + (prep_end - progress_start) * n_index / n_total,
            f"Локальный N-bar {symbol}: кэш паттернов N={n_bars}",
        )
        thresholds = local_thresholds(bars[:train_bar_end], n_bars)
        thresholds_by_n[n_bars] = thresholds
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
    for row in rows:
        cumulative = 0.0
        for entry_idx in curve_indices_by_key[row["_candidate_key"]]:
            exit_idx = entry_idx + int(row["horizon_bars"]) - 1
            raw = (close_prices[exit_idx] - open_prices[entry_idx]) / open_prices[entry_idx]
            directional, pnl = trade_pnl_usd(raw, row["direction"], notional, commission_per_trade)
            cumulative += pnl
            period = "IN" if period_by_index[entry_idx] == 1 else "VALIDATION" if period_by_index[entry_idx] == 2 else "OOS"
            row["_curve_points"].append({"date": day_by_index[entry_idx], "period": period,
                "return_pct": round(directional*100, 6), "pnl_usd": round(pnl, 4), "cum_pnl_usd": round(cumulative, 4)})

    first_dt = datetime.fromtimestamp(bars[0]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    last_dt = datetime.fromtimestamp(bars[-1]["time"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    summary = (
        f"{symbol}: локальный N-bar анализ, свечей {len(bars)}, дней {len(days)}, "
        f"N={min_bars}..{max_bars}, горизонт +{min_horizon}..+{max_horizon} бар., Train {days[0]}..{days[split_idx - 1]}, Validation {days[split_idx]}..{days[validation_idx - 1]}, Test {days[validation_idx]}..{days[-1]}, "
        f"период свечей {first_dt}..{last_dt}."
    )
    attach_provenance(rows, days, (split_idx, validation_idx), bars)
    return rows, summary


def sample_metrics(raw_returns: list[float], direction: str, notional: float, commission: float) -> dict:
    if not raw_returns:
        return {"count": 0, "rate": 0.0, "ev": 0.0, "total": 0.0, "pf": 0.0, "drawdown": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    direction_multiplier = 1.0 if direction == "LONG" else -1.0
    wins = 0
    losses = gross_profit = total = 0.0
    cumulative = peak = drawdown = 0.0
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
    return features, (atr_low, atr_high)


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
