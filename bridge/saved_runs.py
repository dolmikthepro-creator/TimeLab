"""Immutable run directories for the desktop history; no market data is duplicated."""
from __future__ import annotations

import contextlib
import csv
from datetime import datetime
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import uuid


def enable_history_compression(folder):
    """NTFS inherits lossless compression for new files; CSV readers need no changes."""
    if sys.platform != 'win32':
        return False
    try:
        result = subprocess.run(['compact.exe', '/C', '/I', '/Q', str(folder)],
                                capture_output=True, timeout=15,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def write_metadata(folder, settings, kind, status, count=0):
    meta = dict(created=folder.name, kind=kind, status=status,
                symbols=', '.join(settings.get('symbols', [])),
                timeframes=', '.join(settings.get('timeframes', [settings.get('timeframe', '')])),
                modes=', '.join(settings.get('analysis_modes', [settings.get('analysis_mode', '')])), rows=count)
    temp = folder/'entry.tmp'
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        csv.writer(f, delimiter=';').writerow(meta.values())
    temp.replace(folder/'entry.csv')
    (folder/'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')


def snapshot_curves(candidates, folder):
    curves = folder/'curves'
    curves.mkdir(exist_ok=True)
    copied = {}
    for candidate in candidates:
        value = candidate.get('curve_file', '')
        if not value:
            continue
        source = Path(value)
        if not source.is_file():
            candidate['curve_file'] = ''
            continue
        source = source.resolve()
        if source not in copied:
            target = curves/f'{len(copied):05d}.csv'
            if source != target.resolve():
                shutil.copy2(source, target)
            copied[source] = str(target.resolve())
        candidate['curve_file'] = copied[source]


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=';'))


def write_report(folder, kind, status):
    def table(path):
        rows = read_csv(path)
        if not rows:
            return '<p>Нет строк.</p>'
        keys = list(rows[0])
        return '<div class="scroll"><table><thead><tr>' + ''.join('<th>'+html.escape(k)+'</th>' for k in keys) + '</tr></thead><tbody>' + ''.join(
            '<tr>'+''.join('<td>'+html.escape(str(row.get(k,'')))+'</td>' for k in keys)+'</tr>' for row in rows) + '</tbody></table></div>'
    summary = folder/'summary.txt'
    body = '<pre>'+html.escape(summary.read_text(encoding='utf-8-sig') if summary.exists() else '')+'</pre>'
    if kind == 'backtest':
        trades = read_csv(folder/'backtest_portfolio_trades.csv')
        if trades:
            equity = [float(trades[0]['equity_before_usd'])] + [float(t['equity_after_usd']) for t in trades]
            low, high = min(equity), max(equity)
            span = max(high-low, 1.)
            points = ' '.join(f'{30+i*940/max(1,len(equity)-1):.1f},{280-(v-low)*250/span:.1f}' for i,v in enumerate(equity))
            body += '<h2>Портфель OOS по закрытым сделкам</h2><svg viewBox="0 0 1000 320" style="max-width:1100px;background:white">'
            body += '<polyline fill="none" stroke="#2364ad" stroke-width="2" points="'+points+'"/>'
            body += f'<text x="30" y="310">${equity[0]:.2f} → ${equity[-1]:.2f}; {len(trades)} сделок</text></svg>'
        for filename, title in [('backtest_portfolio.csv', 'Портфель OOS'),
                                ('backtest_confirmed_portfolio.csv', 'Подтверждённый портфель'),
                                ('backtest.csv', 'Результаты SL/TP'),
                                ('backtest_portfolio_trades.csv', 'Сделки портфеля')]:
            body += '<h2>'+title+'</h2>'+table(folder/filename)
    (folder/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>История расчёта</title>'
        '<style>body{font:15px Segoe UI,sans-serif;margin:32px;color:#203047;background:#f5f7fb}'
        'pre{white-space:pre-wrap}table{border-collapse:collapse;background:white}th,td{padding:9px;border:1px solid #ddd;white-space:nowrap}'
        'th{background:#e9eff8}.scroll{overflow:auto;max-height:650px}a{color:#145db5}</style>'
        '<h1>'+('Бэктест SL/TP' if kind=='backtest' else 'Исследование')+'</h1><p>'+html.escape(folder.name)+' · '+html.escape(status)+
        '</p><p><a href="settings.json">Настройки</a> · <a href="results.csv">Кандидаты CSV</a> · <a href="run.log">Журнал</a></p>'+
        ('<p>В основной таблице кандидатов сохранены исходные показатели исследования. Итоги SL/TP приведены ниже.</p>' if kind=='backtest' else '')+body,
        encoding='utf-8')


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log
    def write(self, text):
        self.log.write(text); self.log.flush()
        return self.stream.write(text)
    def flush(self):
        self.log.flush(); self.stream.flush()


def run_saved(engine, kind, folder, data_dir):
    folder, data_dir = Path(folder).resolve(), Path(data_dir).resolve()
    # Inputs were written by the UI before launch. Never reuse a finished directory.
    with (folder/'run.lock').open('x'):
        pass
    compressed = enable_history_compression(folder)
    settings_path = folder/'settings.json'
    settings = json.loads(settings_path.read_text(encoding='utf-8-sig'))
    settings['cache_data_dir'] = str(data_dir)
    settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')
    write_metadata(folder, settings, kind, 'running')
    code = 1
    with (folder/'run.log').open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            print('История: сжатие NTFS включено.' if compressed else 'История: обычное хранение (сжатие NTFS недоступно).')
            try:
                if kind == 'analysis':
                    code = engine.run_analysis(settings_path, folder/'results.csv', folder/'summary.txt')
                else:
                    candidates = engine.read_basket(folder/'basket_input.json')
                    snapshot_curves(candidates, folder)
                    engine.write_basket(folder/'basket.json', candidates)
                    code = engine.backtest_basket(settings_path, folder/'basket.json', folder/'backtest.csv')
                    engine.write_results(folder/'results.csv', engine.read_basket(folder/'basket.json'))
            except Exception:
                traceback.print_exc()
    status = 'complete' if code == 0 else 'empty' if code == 2 else 'failed'
    if not (folder/'summary.txt').exists():
        shutil.copy2(folder/'run.log', folder/'summary.txt')
    write_metadata(folder, settings, kind, status, len(read_csv(folder/'results.csv')))
    write_report(folder, kind, status)
    return code


def import_legacy(engine, data_dir):
    """Preserve the last pre-history research result once; older overwritten runs cannot be recovered."""
    data_dir = Path(data_dir)
    root = data_dir/'history'
    root.mkdir(parents=True, exist_ok=True)
    enable_history_compression(root)
    backtest_marker = root/'legacy_backtest_imported.txt'
    if not backtest_marker.exists() and (data_dir/'basket_backtest.csv').is_file():
        folder = root/(datetime.now().strftime('%Y-%m-%d_%H-%M-%S')+'_import_backtest_'+uuid.uuid4().hex[:8])
        folder.mkdir()
        for source in data_dir.glob('basket_backtest*.csv'):
            shutil.copy2(source, folder/source.name.replace('basket_backtest', 'backtest', 1))
        # The old mutable basket/settings cannot be reliably attributed to this old report.
        (folder/'settings.json').write_text('{}', encoding='utf-8')
        note = 'Импорт последнего старого SL/TP-отчёта. Исходная корзина и настройки этого запуска не восстановлены. Результаты доступны в отчёте; кандидаты не реконструируются по неподтверждённым данным.'
        (folder/'summary.txt').write_text(note, encoding='utf-8')
        (folder/'run.log').write_text(note, encoding='utf-8')
        write_metadata(folder, {}, 'backtest', 'imported', len(read_csv(folder/'backtest.csv')))
        write_report(folder, 'backtest', 'imported')
        backtest_marker.write_text(folder.name, encoding='utf-8')
    marker = root/'legacy_imported.txt'
    if marker.exists() or not (data_dir/'latest_results.csv').is_file():
        return
    folder = root/(datetime.now().strftime('%Y-%m-%d_%H-%M-%S')+'_import_'+uuid.uuid4().hex[:8])
    folder.mkdir()
    try:
        rows = read_csv(data_dir/'latest_results.csv')
        snapshot_curves(rows, folder)
        engine.write_results(folder/'results.csv', rows)
        source = data_dir/'latest_settings.json'
        settings = json.loads(source.read_text(encoding='utf-8-sig')) if source.exists() else {}
        (folder/'settings.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')
        source = data_dir/'latest_summary.txt'
        summary = source.read_text(encoding='utf-8-sig') if source.exists() else ''
        summary = 'Импорт последнего сохранённого исследования. Соответствие старых настроек этому запуску не гарантировано.\n'+summary
        (folder/'summary.txt').write_text(summary, encoding='utf-8')
        (folder/'run.log').write_text('Импорт существовавших файлов; повторный расчёт не выполнялся.', encoding='utf-8')
        write_metadata(folder, settings, 'analysis', 'imported', len(rows))
        write_report(folder, 'analysis', 'imported')
        marker.write_text(folder.name, encoding='utf-8')
    except Exception:
        (folder/'import_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
