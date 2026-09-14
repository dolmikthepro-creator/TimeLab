"""Export the first M15/H1/H4 comparison without treating a late winner as confirmed."""
from pathlib import Path
import csv,json,html,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import mtf_reversal_study as s

ASSETS=Path('reports/mtf_reversal_2026-09-08'); REPORT=ASSETS.with_suffix('.md')
def read(name):return list(csv.DictReader((s.OUT/name).open(encoding='utf-8-sig')))
def obj(name):return json.loads((s.OUT/name).read_text(encoding='utf-8'))
def f(v,d=2):return '—' if v is None or v=='' else f'{float(v):,.{d}f}'.replace(',',' ').replace('.',',')
def cash(rows,name,stress=False):return next(r for r in rows if r['name']==name and r['risk_pct']==1 and r['stress']==stress)
def ci(r):return 'малая выборка' if int(r['n'])<30 else f"{f(r['ci_low'],3)}…{f(r['ci_high'],3)}"


def figures(money):
    ASSETS.mkdir(exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.parse_math':False,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f4f7fb','axes.titleweight':'bold'})
    fig,axes=plt.subplots(3,2,figsize=(14,12),sharex=True)
    for ax,arch in zip(axes.flat,s.p.ARCHITECTURES):
        for stress in (False,True):
            rows=read('reference_'+arch+('_stress' if stress else '')+'_equity.csv')
            x=[np.datetime64(int(r['time_raw']),'ms') for r in rows]
            ax.plot(x,[float(r['equity_usd']) for r in rows],color='#d17a19' if stress else '#2762be',lw=1.25,label='Повышенные расходы' if stress else 'Базовые расходы')
        m=cash(money,arch);st=cash(money,arch,True)
        ax.set_title(s.p.ARCH_LABELS[arch]+f"\n${m['ending_usd']:.2f} / ${st['ending_usd']:.2f} · {m['trades']} сделок",loc='left',fontsize=11)
        ax.axhline(1000,color='#607080',ls=':',lw=.8);ax.grid(alpha=.15);ax.set_ylabel('Счёт, $')
        ax.xaxis.set_major_locator(md.MonthLocator(interval=3));ax.xaxis.set_major_formatter(md.DateFormatter('%m.%Y'))
    axes[0,0].legend(fontsize=9);fig.suptitle('Один паттерн · шесть сочетаний таймфреймов',x=.075,y=.985,ha='left',fontsize=19)
    fig.text(.075,.921,'Средний тренд 24 свечи → слом структуры · 13.07.2025–13.07.2026 · FX6 · старт $1 000\nM15: тренд 6ч. H1: тренд 24ч. Сравнение H1 и H1 → M15 использует одинаковый H1-тренд и размер стопа.',color='#50647e',fontsize=10)
    fig.subplots_adjust(top=.855,bottom=.065,left=.075,right=.975,hspace=.38,wspace=.2)
    fig.text(.075,.015,'Дополнительная проверка прежнего правила, не новый подтверждённый лидер. Риск до 1%; просадка по M15.',fontsize=9,color='#50647e')
    for ext in ('png','svg'):fig.savefig(ASSETS/('timeframes.'+ext),dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,sym in zip(axes,('USDCHF','EURUSD')):
        for arch,stress,color,label in [('H1',False,'#7c8b9f','H1'),('H1_to_M15',False,'#3376c4','H1 → M15'),('H1_to_M15_H4',False,'#7654ab','H4 + H1 → M15'),('H1_to_M15_H4',True,'#c9822c','То же, расходы ↑')]:
            rows=read(f'reference_{arch}_{sym}'+('_stress' if stress else '')+'_equity.csv')
            ax.plot([np.datetime64(int(r['time_raw']),'ms') for r in rows],[float(r['equity_usd']) for r in rows],lw=1.3,color=color,label=label)
        ax.set_title(sym,loc='left');ax.axhline(1000,lw=.8,ls=':',color='#617387');ax.grid(alpha=.15)
        ax.xaxis.set_major_locator(md.MonthLocator(interval=4));ax.xaxis.set_major_formatter(md.DateFormatter('%m.%Y'));ax.set_ylabel('Счёт, $')
    axes[0].legend(fontsize=9);fig.suptitle('Что изменилось у прежних кандидатов',x=.075,y=.98,ha='left',fontsize=18)
    fig.text(.075,.89,'13.07.2025–13.07.2026 · средний H1-тренд 24ч → слом структуры · каждый счёт с $1 000',fontsize=10,color='#50647e')
    fig.subplots_adjust(top=.78,bottom=.12,left=.075,right=.98,wspace=.2)
    for ext in ('png','svg'):fig.savefig(ASSETS/('pair_focus.'+ext),dpi=150)
    plt.close(fig)


def main():
    selected=obj('development_selection.json')['selected'];winner=obj('final_selection.json');money=obj('money.json');ref=obj('reference_money.json')
    stages=read('all_stages.csv');pairs=read('pairs.csv');ticks=read('tick_metrics.csv');reference=read('reference_metrics.csv')
    figures(ref)
    chunks=['# H1, M15 и старший контекст — исследование 8–9 сентября 2026',
        '**Надёжность не подтверждена ни у одной из 120 комбинаций.** На проверенных разворотных правилах M15 отдельно оказался хуже H1. Добавление M15-входа и фильтра H4 улучшило последний год для одного прежнего правила, но не ранние периоды и не устойчивость к расходам. Поэтому это кандидат на дальнейшее исследование, не готовая прибыльная стратегия.',
        '## Сопоставимые данные и периоды',
        'Исходные данные — общий M15-кэш. H1/H4 собраны только из полностью заполненных корзин по часам брокера: 4/16 последовательных M15. Неполные корзины удалены, старшая свеча доступна только после закрытия. Во всех схемах входы и стопы исполняются на M15, поэтому H1 не получает преимущества за счёт более грубой последовательности экстремумов. Исторический кэш использует часы брокера, не UTC.',
        'Разработка FX6: 01.08.2022–13.07.2024; два этапа с границей 13.07.2023. Выбор одного правила для каждой из шести схем фиксируется до валидации 13.07.2024–13.07.2025. Одна общая схема выбирается до последнего года 13.07.2025–13.07.2026. USDCAD имеет данные с января 2025 и не участвует в выборе; проверяется перенос уже выбранного правила. Вся эта история ранее исследовалась — это не независимый нетронутый тест.',
        '## Шесть схем',
        '\n'.join(f'- **{s.p.ARCH_LABELS[a]}**.' for a in s.p.ARCHITECTURES),
        'Длина тренда 24/48 **свечей**: 6/12 часов на M15 и 24/48 часов на H1. Это разные экономические горизонты, поэтому нельзя приписывать всю разницу только размеру свечи. Отдельное сравнение H1 и H1 → M15 использует одинаковые H1-эпизоды, один ATR и один стоп; оно проверяет именно более раннее подтверждение. Для H1 → M15 в течение 12 часов после закрытия H1 ищется слом предыдущих шести M15 или другая объявленная последовательность. Старший фильтр разрешает сделку только по направлению последнего закрытого H1/H4: SMA20 против SMA50 и наклон SMA20 за пять свечей. Это разворот короткого движения по направлению старшего тренда.',
        '## Основной отбор по ранним данным',
        'После проверки ранних этапов наименее плохим среди правил с достаточной выборкой оказался контроль: немедленный вход против сильного тренда 48 H1. Он не прошёл критерии надёжности. В схемах H1 и H1 → M15 немедленный вход одинаков: никаких преимуществ младшего подтверждения в этом контрольном варианте нет.',
        '| Схема | Выбранное правило | Счёт из $1 000, FX6 | Расходы ↑ | Сделок |',
        '|---|---|---:|---:|---:|']
    for a in s.p.ARCHITECTURES:
        m=cash(money,a);st=cash(money,a,True)
        chunks.append(f"| {s.p.ARCH_LABELS[a]} | {selected[a]} | ${f(m['ending_usd'])} | ${f(st['ending_usd'])} | {m['trades']} |")
    chunks+=['Плюс схемы H1 + H4 опирается на **одну сделку за год**; это не надёжный лидер. У всех шести выбранных правил критерии разработки/валидации провалены. Выбранный до последнего года H1-контроль дал общий счёт FX6 $929,99, FX7 $901,12.',
        '## Неизменный прежний паттерн: средний тренд 24 свечи → слом структуры',
        'Этот дополнительный разбор объявлен после основного прогона. В нём один прежний паттерн USDCHF/EURUSD переносится во все шесть схем; параметры не выбираются по прибыли последнего года. Это отдельная описательная проверка причин изменения результата.',
        '| Схема | Счёт, FX6 | Расходы ↑ | Сделок счёта | Просадка M15 | EV событий, R | EV при расходах ↑, R |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a in s.p.ARCHITECTURES:
        m=cash(ref,a);st=cash(ref,a,True);r=next(x for x in reference if x['architecture']==a)
        chunks.append(f"| {s.p.ARCH_LABELS[a]} | ${f(m['ending_usd'])} | ${f(st['ending_usd'])} | {m['trades']} | {f(m['max_m15_dd_pct'])}% | {f(r['net_r'],3)} | {f(r['stress_r'],3)} |")
    chunks+=['![Сравнение таймфреймов](mtf_reversal_2026-09-08/timeframes.png)',
        'Связка H4 + H1 → M15 дала $1 067,18 и просадку 5,75% против $959,03 на H1. Но при повышенных расходах её счёт $978,22. Парное сравнение на одних эпизодах не подтверждает устойчивое улучшение: разница H1 → M15 против H1 при повышенных расходах −0,013 R на эпизод, CI −0,163…+0,139. Дополнительный H4-фильтр: +0,091 R, CI −0,005…+0,208. Эти интервалы условны для уже исследованной истории.',
        'Фильтр H1 для M15 убрал много убыточных входов, уменьшив общую потерю, но оставшиеся сделки имеют ещё худший EV: −0,412 R вместо −0,303 R. Сокращение числа сделок нельзя выдавать за найденное прибыльное преимущество.',
        '## Устойчивость интересной связки по этапам',
        '| Этап | Событий | EV, R | Расходы ↑, R | 95% CI |',
        '|---|---:|---:|---:|---|']
    focus='H1_to_M15_H4:24:medium:structure'
    for r in stages:
        if r['config']==focus:chunks.append(f"| {r['period']} | {r['n']} | {f(r['net_r'],3)} | {f(r['stress_r'],3)} | {ci(r)} |")
    chunks+=['Ранние периоды отрицательны. Поздний плюс не преодолевает это противоречие. Положительный тиковый отрезок апреля–июля содержит 13 событий на FX6: EV +0,428 R, при повышенных расходах +0,270 R; вход через пять минут +0,323 R. Это короткая диагностическая выборка, а не подтверждение годового преимущества.',
        '## Прежние USDCHF и EURUSD',
        '| Пара | H1 | H1 → M15 | H4 + H1 → M15 | То же, расходы ↑ | Сделок связки |',
        '|---|---:|---:|---:|---:|---:|']
    for sym in ('USDCHF','EURUSD'):
        triple=cash(ref,'H1_to_M15_H4_'+sym)
        chunks.append(f"| {sym} | ${f(cash(ref,'H1_'+sym)['ending_usd'])} | ${f(cash(ref,'H1_to_M15_'+sym)['ending_usd'])} | ${f(triple['ending_usd'])} | ${f(cash(ref,'H1_to_M15_H4_'+sym,True)['ending_usd'])} | {triple['trades']} |")
    chunks+=['Это всего по десять сделок. Период и модель стопа отличаются от прежнего отчёта: здесь общий год июль–июль и ATR, замороженный при распознавании тренда, вместо ATR перед подтверждением. Поэтому прежние $1 027 USDCHF нельзя напрямую сравнивать с новым H1-результатом, игнорируя эти изменения.',
        '![USDCHF и EURUSD](mtf_reversal_2026-09-08/pair_focus.png)',
        '## Все мажоры: заранее выбранный H1-контроль',
        '| Пара | Счёт | Расходы ↑ | Сделок | Просадка |',
        '|---|---:|---:|---:|---:|']
    for sym in s.SYMBOLS:
        m=cash(money,sym);st=cash(money,sym,True)
        chunks.append(f"| {sym} | ${f(m['ending_usd'])} | ${f(st['ending_usd'])} | {m['trades']} | {f(m['max_m15_dd_pct'])}% |")
    chunks+=['Плюс USDJPY является результатом отдельной пары после проверки общего правила. Он не использован для переключения портфеля на одну пару. Полная разбивка шести схем и всех трёх этапов по семи парам сохранена в pairs.csv; перенос прежнего правила по всем парам — reference_pairs.csv.',
        '## Исполнение и критерии надёжности',
        '120 комбинаций = 6 схем × 2 длины × 2 силы × 5 способов входа (контроль, слом, неудачное обновление, ретест, два закрытия за SMA12). ATR20 до начала тренда определяет силу; средняя категория 3–5 ATR, сильная ≥5 ATR. Эффективность пути ≥35%, закрытие у края диапазона, доля одного тела ≤65%. Первый эпизод имеет паузу 48 свечей своего TF. Для риска используется отдельный ATR20 перед последней свечой тренда: он известен при распознавании и одинаков для всех подтверждений этого эпизода.',
        'Стоп 2 ATR, цель 2 R, максимум 12 часов, принудительное закрытие 22:00 брокера; входы с 02:00 до 21:45. Все пути — M15, стоп выигрывает при неопределённом порядке SL/TP, короткие позиции проверяются по ask. Спред 1 bp, проскальзывание 0,5 bp за оборот и комиссия $7 на лот; стресс 3 bp, 1 bp и $14. Риск до 1%, дополнительный расчёт 0,5%. Счёт учитывает минимальный лот/шаг, открытый P&L, ограничение валовой экспозиции 10×, максимум три позиции, общий начальный риск 3× и направленный USD-риск 2×. Переносов через ночь нет. Исторический спред заменён сценариями; внутри M15 истинная просадка может быть больше.',
        'Разработка требует ≥200 событий, ≥70 в каждом этапе и положительного стресс-EV в обоих, положительного CI, результата без любой одной пары и без лучших 5% сделок, условной max-T проверки 120 вариантов. Валидация требует ≥60 событий, положительного стресс-EV и нижней границы CI. Ноль прошедших вариантов. Сырые bootstrap-интервалы при 1–5 событиях численно вырождены и не имеют практической доказательной силы.',
        '## Интеграция и проверки',
        'Новый режим **«H1/M15: старший и младший (база M15)»** сам выбирает входной M15 и отключает общий перебор исходных таймфреймов. H1/H4 строятся внутри из полной истории. В каталоге 120 семейств × LONG/SHORT/BOTH, EV ранжируется по разработке/валидации. Заданный горизонт таблицы измеряется в M15-барах; это событийный EV без SL/TP, денежные кривые отчёта рассчитаны отдельно. Кнопка открывает этот отчёт. Автоторговля из режима запрещена.',
        'Release x64 собран; 268 тестов прошли. Проверены полные корзины, отсутствие текущей старшей свечи, причинность на усечённой истории, одинаковый риск H1/H1→M15, зеркальность, вход после подтверждения, M15-стопы, запрет автоторговли. 92 денежных сценария сверены, 11 956 записей последнего года прошли проверку времени; 1 232 тиковых пути с двумя задержками, пропусков по данным нет.',
        '[Документация MetaQuotes о нумерации свечей](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesfrompos_py) определяет нулевую свечу как текущую; [iTime](https://www.mql5.com/en/docs/series/itime) возвращает время открытия. Поэтому наша доступность старшего бара определяется временем открытия плюс его длительность. Эти источники подтверждают работу со временем, а не прибыльность стратегии.',
        'Воспроизведение: `py -X utf8 research/mtf_reversal_study.py`, `py -X utf8 research/mtf_reversal_checks.py`, `py -X utf8 research/mtf_reversal_report.py`. Протокол уже объявлен. Хеши исходников и снимок — в research/mtf_reversal_2026-09-08. Предыдущие протоколы не переписаны; исходники перед обновлением сохранены в research/program_snapshot_before_mtf_2026-09-08. После изменения bridge старые проверки хешей требуют отдельной копии соответствующего снимка.',
        '## Все 120 комбинаций: три этапа',
        '| Период | Правило | N | EV, R | Расходы ↑, R | 95% CI |',
        '|---|---|---:|---:|---:|---|']
    for r in stages:chunks.append(f"| {r['period']} | {r['config']} | {r['n']} | {f(r['net_r'],3)} | {f(r['stress_r'],3)} | {ci(r)} |")
    blocks=[]
    for line in chunks:
        if blocks and line.startswith('|') and blocks[-1].startswith('|'):blocks[-1]+='\n'+line
        else:blocks.append(line)
    blocks.insert(1,'[Следующий круг: вход на откате и проверка дополнительных дат](mtf_pullback_2026-09-09.html).')
    REPORT.write_text('\n\n'.join(blocks)+'\n',encoding='utf-8')
    # A standalone view; no external resources, filter operates on frozen rows only.
    table=''.join(f'<tr data-arch="{r["architecture"]}" data-period="{r["period"]}"><th>{html.escape(r["config"])}</th><td>{r["period"]}</td><td>{r["n"]}</td><td>{f(r["net_r"],3)}</td><td>{f(r["stress_r"],3)}</td><td>{ci(r)}</td></tr>' for r in stages)
    result=''.join(f'<tr><th>{s.p.ARCH_LABELS[a]}</th><td>${f(cash(ref,a)["ending_usd"])}</td><td>${f(cash(ref,a,True)["ending_usd"])}</td><td>{cash(ref,a)["trades"]}</td></tr>' for a in s.p.ARCHITECTURES)
    svg=(ASSETS/'timeframes.svg').read_text(encoding='utf-8');svg=svg[svg.index('<svg'):]
    pairsvg=(ASSETS/'pair_focus.svg').read_text(encoding='utf-8');pairsvg=pairsvg[pairsvg.index('<svg'):]
    page='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>H1 / M15 · Time Pattern Lab</title><style>*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#20344d;font:16px/1.6 system-ui,Segoe UI,sans-serif}main{max-width:1200px;margin:auto;padding:35px 24px}header{background:#182f50;color:white;border-radius:20px;padding:35px}h1{font-size:38px;margin:10px 0;line-height:1.2}h2{font-size:25px;margin-top:0}section{padding:26px;border-radius:16px;background:white;margin-top:22px;border:1px solid #e1e7f0}.muted{color:#61728b}.badge{color:#86551b;background:#ffe8bc;padding:5px 13px;display:inline-block;border-radius:18px}.notice{padding:15px;border-left:4px solid #c87b1b;background:#fff7e9}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;border-bottom:1px solid #e1e8f2;padding:12px}thead{background:#eff4fb}select{padding:10px;border:1px solid #acbdd3;border-radius:9px;font-size:15px;margin:8px 15px 8px 0}svg{width:100%;height:auto}a{color:#285fb9}.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}.steps div{background:#eef4fd;padding:20px;border-radius:12px}.steps b{display:block}footer{font-size:13px;color:#61728b;padding:20px 0}@media(max-width:700px){main{padding:15px}header{padding:25px}h1{font-size:28px}.steps{grid-template-columns:1fr}section{padding:18px}}</style><main><header><small>TIME PATTERN LAB · ИССЛЕДОВАНИЕ 8–9 СЕНТЯБРЯ 2026</small><h1>Помогают ли младший и старший таймфреймы?</h1><p>120 сочетаний · общий источник M15 · закрытые H1/H4 · расходы и счёт с $1 000</p><span class="badge">Надёжное преимущество пока не подтверждено</span></header><section><h2>Что удалось выяснить</h2><p>M15 отдельно в проверенных разворотных правилах оказался хуже H1. Сочетание старшего направления H4, тренда H1 и подтверждения M15 улучшило последний год прежнего паттерна, но не подтвердилось на ранних периодах.</p><p class="notice">Связка H4 + H1 → M15: $1 067,18 за год из $1 000; при повышенных расходах — $978,22. EV разработки −0,215 R, валидации −0,130 R. Последний положительный год не делает её надёжной стратегией.</p></section><section><h2>Три роли таймфреймов</h2><div class="steps"><div><b>H4 · направление</b>Последний закрытый старший тренд допускает сделку только в свою сторону.</div><div><b>H1 · откат</b>Распознаётся средний тренд 24 часа против направления H4.</div><div><b>M15 · подтверждение</b>После закрытия H1 ждём слом шести M15-свечей. Вход на следующем открытии.</div></div><p class="muted">Размер стопа заморожен при H1-сигнале. Текущая H4-свеча не используется.</p></section><section><h2>Один прежний паттерн, разные сочетания</h2><p class="muted">Средний тренд 24 свечи → слом структуры; FX6, 13.07.2025–13.07.2026. Это дополнительный фиксированный разбор, не выбранный по поздней прибыли лидер. M15 означает тренд 6ч, H1 — 24ч.</p><div class="scroll"><table><thead><tr><th>Схема</th><th>Счёт из $1 000</th><th>Расходы ↑</th><th>Сделок</th></tr></thead><tbody>__RESULT__</tbody></table></div>__SVG__</section><section><h2>USDCHF и EURUSD</h2><p>Связка H4 + H1 → M15: USDCHF $1 026,65 / $1 013,88 с расходами ↑; EURUSD $1 036,36 / $1 018,23. Всего по 10 сделок: этого недостаточно для вывода о надёжности.</p>__PAIR__</section><section><h2>Основной выбор по ранним данным</h2><p>Ни один вариант не прошёл требования разработки. Среди достаточно частых правил раньше был выбран H1-контроль — вход сразу против сильного тренда 48 часов. Общий FX6-счёт за последний год: $929,99, при расходах ↑ $851,44. Плюс другого H4-варианта $1 005,08 опирается на одну сделку.</p><p>Вход M15 при немедленном контроле совпадает с H1. Для оценки младшего подтверждения нужна проверка одного и того же паттерна, показанная выше.</p></section><section><h2>Все сочетания без скрытия неудач</h2><label>Схема <select id="arch"><option value="">Все</option>__OPTIONS__</select></label><label>Период <select id="period"><option value="">Все</option><option>Dev</option><option>Validation</option><option>TestYear</option></select></label><p id="count" class="muted" aria-live="polite"></p><div class="scroll"><table id="variants"><thead><tr><th>Правило</th><th>Период</th><th>N</th><th>EV, R</th><th>Расходы ↑, R</th><th>95% CI</th></tr></thead><tbody>__TABLE__</tbody></table></div></section><section><h2>В программе</h2><p>Выберите «H1/M15: старший и младший (база M15)». Исходный M15 выбирается автоматически, H1/H4 строятся из полных свечей. Горизонт таблицы измеряется в M15-барах; денежные графики отчёта рассчитаны отдельно со стопами. Кнопка сравнения открывает эту страницу.</p><p>268 тестов прошли, Release x64 собран. Сверены 92 денежных сценария и 1 232 тиковых пути. Вся история уже исследовалась; независимого подтверждения нет. Автоторговля из режима запрещена.</p><p><a href="mtf_reversal_2026-09-08.md">Полный отчёт, правила и источники</a> · <a href="../research/mtf_reversal_2026-09-08/all_stages.csv">Все результаты CSV</a> · <a href="../research/mtf_reversal_2026-09-08/paired_ablation.csv">Парное сравнение эпизодов</a></p></section><footer>Часы брокера · модельные расходы · просадка M15 · торговые заявки не отправлялись</footer></main><script>const selects=[document.querySelector('#arch'),document.querySelector('#period')];function filter(){let n=0;for(const row of document.querySelectorAll('#variants tbody tr')){const show=(!selects[0].value||row.dataset.arch===selects[0].value)&&(!selects[1].value||row.dataset.period===selects[1].value);row.hidden=!show;if(show)n++}document.querySelector('#count').textContent='Показано: '+n;}selects.forEach(s=>s.addEventListener('change',filter));filter();</script></html>'''
    page=page.replace('__RESULT__',result).replace('__SVG__',svg).replace('__PAIR__',pairsvg).replace('__TABLE__',table).replace('__OPTIONS__',''.join(f'<option value="{a}">{s.p.ARCH_LABELS[a]}</option>' for a in s.p.ARCHITECTURES))
    page=page.replace('</header>','</header><section><h2>Следующий круг уже готов</h2><p>Проверены входы на откате, смягчённый H4 и следующие 39 дней без перенастройки. <a href="mtf_pullback_2026-09-09.html">Открыть итоговый отчёт с графиками</a>.</p></section>')
    page=page.replace('Кнопка сравнения открывает эту страницу.','Кнопка отчёта открывает итог следующего круга; здесь сохранено первое сравнение.')
    ASSETS.with_suffix('.html').write_text(page,encoding='utf-8');print(REPORT)


if __name__=='__main__':main()
