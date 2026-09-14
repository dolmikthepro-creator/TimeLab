"""Stream the saved catalogue into a basket using the user's explicit EV criteria."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import saved_runs


CRITERIA = {
    'positive_ev_samples': ['Train', 'Validation', 'Test'],
    'minimum_test_trades': 150,
    'maximum_test_to_train_ev_factor': 2,
    'maximum_test_to_validation_ev_factor': 2,
    'comparison': 'symmetric_inclusive',
    'other_selection_filters': None,
}


def number(row, key):
    try:
        value = float(row[key])
        return value if math.isfinite(value) else None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def selection_reason(row):
    """Empty reason means accepted; compare Test to EACH other sample, inclusively."""
    train, validation, test = (number(row, key) for key in ('ev_in_usd', 'ev_validation_usd', 'ev_oos_usd'))
    if any(value is None or value <= 0 for value in (train, validation, test)):
        return 'nonpositive_or_missing_ev'
    count = number(row, 'out_obs')
    if count is None or not count.is_integer() or count < 150:
        return 'test_trades_below_150_or_invalid'
    if max(test, train) > 2 * min(test, train):
        return 'test_train_ev_factor_above_2'
    if max(test, validation) > 2 * min(test, validation):
        return 'test_validation_ev_factor_above_2'
    return ''


def select_catalogue(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    # Every selection is a separate artifact; earlier reviews remain reproducible.
    output.mkdir(parents=True, exist_ok=False)
    saved_runs.enable_history_compression(output)
    counts = collections.Counter()
    symbols, timeframes, modes, statuses = (collections.Counter() for _ in range(4))
    top = []
    with source.open(encoding='utf-8-sig', newline='') as handle, \
            (output/'candidates.tmp').open('w', encoding='utf-8-sig', newline='') as csv_file, \
            (output/'basket.tmp').open('w', encoding='utf-8') as basket_file:
        reader = csv.DictReader(handle, delimiter=';')
        writer = csv.DictWriter(csv_file, fieldnames=reader.fieldnames, delimiter=';')
        writer.writeheader()
        basket_file.write('{"criteria":'+json.dumps(CRITERIA)+',"source_results":'+json.dumps(str(source))+',"candidates":[\n')
        for row in reader:
            counts['total'] += 1
            reason = selection_reason(row)
            if reason:
                counts[reason] += 1
                continue
            if counts['selected']:
                basket_file.write(',\n')
            json.dump(row, basket_file, ensure_ascii=False, separators=(',', ':'))
            writer.writerow(row)
            counts['selected'] += 1
            symbols[row['symbol']] += 1
            timeframes[row['timeframe']] += 1
            modes[row['analysis_mode']] += 1
            statuses[row.get('score_status', '')] += 1
            if len(top) < 10:
                top.append(row)
        basket_file.write('\n]}\n')
    (output/'candidates.tmp').replace(output/'candidates.csv')
    (output/'basket.tmp').replace(output/'basket.json')
    summary = dict(source_results=str(source), criteria=CRITERIA, counts=counts,
                   by_symbol=symbols, by_timeframe=timeframes, by_mode=modes,
                   score_statuses=statuses, first_rows=top,
                   note='All matches retained. Curves reference the immutable source history. No SL/TP retest or trading activation in this selection.')
    (output/'selection.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (output/'README.md').write_text(
        '# Отбор корзины по заданным условиям\n\n'
        'EV Train > 0, EV Validation > 0, EV Test > 0; N Test ≥ 150.\n\n'
        '0,5 ≤ EV Test / EV Train ≤ 2 и 0,5 ≤ EV Test / EV Validation ≤ 2. '
        'Границы включены. Train и Validation отдельно друг с другом не сравниваются.\n\n'
        f'Из {counts["total"]:,} строк выбрано {counts["selected"]:,}. '
        'Сохранены все совпадения, без ограничения числа строк, группировки по семействам '
        'и прежних дополнительных порогов 100/50 наблюдений или компонентов Score.\n\n'
        '`candidates.csv` — таблица, `basket.json` — корзина для последующей проверки, '
        '`selection.json` — правила и статистика. Графики ссылаются на исходную историю; '
        'их файлы не дублируются. Активная корзина программы не заменялась. '
        'Этот отбор сам по себе не присваивает допуск к автоторговле.\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = select_catalogue(args.results, args.output)
    print(json.dumps({key: value for key, value in result.items() if key != 'first_rows'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
