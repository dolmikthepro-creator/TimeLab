"""Readable report of frozen MTF selection, entry improvements and later failures."""
import csv,html,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import mtf_pullback_study as r

OUT=r.OUT; EXTRA=OUT/'additional_2026-07-13_to_08-21'
ASSETS=Path('reports/mtf_pullback_2026-09-09')
FOCUS=('relaxed_market','relaxed_limit25','relaxed_limit50')
LABELS={'relaxed_market':'Вход сразу','relaxed_limit25':'Откат 0,25 ATR','relaxed_limit50':'Откат 0,50 ATR'}
PERIODS={'Dev':'Разработка 2022–2024','Validation':'Проверка 2024–2025','TestYear':'Год 2025–2026'}


def read(name,root=OUT):
    with (root/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def obj(name,root=OUT):return json.loads((root/name).read_text(encoding='utf-8'))
def f(v,d=2):return '—' if v is None or v=='' else f'{float(v):,.{d}f}'.replace(',',' ').replace('.',',')
def money(rows,name,stress=False):return next(x for x in rows if x['name']==name and x['risk_pct']==1 and x['stress']==stress)
def extra_money(rows,group,stress=False):return next(x for x in rows if x['name']=='FX6' and x['config'].split(':')[0]==group and x['stress']==stress)
def label(group):
    context,entry=group.split('_')
    return {'none':'Без H4','strict':'По направлению H4','relaxed':'Без сильного встречного H4'}[context]+' · '+{'market':'сразу','limit25':'откат 0,25 ATR','limit50':'откат 0,50 ATR'}[entry]
def ci(row):return f(row['ci_low'],3)+'…'+f(row['ci_high'],3)
def table(headers,rows,markdown=False):
    if markdown:return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',*['| '+' | '.join(str(x) for x in row)+' |' for row in rows]])
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def figures(cash,extra,stages):
    ASSETS.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.parse_math':False,'axes.spines.top':False,
        'axes.spines.right':False,'figure.facecolor':'#f4f7fb','axes.titleweight':'bold'})
    for extension in (False,True):
        fig,axes=plt.subplots(3,1,figsize=(12,11),sharex=True)
        for ax,group in zip(axes,FOCUS):
            for stress in (False,True):
                stem=group+('_FX6' if extension else '_risk1')+('_stress' if stress else '')
                rows=read(stem+'_equity.csv',EXTRA if extension else OUT)
                ax.plot([np.datetime64(int(t['time_raw']),'ms') for t in rows], [float(t['equity_usd']) for t in rows],
                    color='#bb7227' if stress else '#236caf',lw=1.25,label='Расходы выше' if stress else 'Базовые расходы')
            a=extra_money(extra,group) if extension else money(cash,group)
            b=extra_money(extra,group,True) if extension else money(cash,group,True)
            choice=' · выбран до последнего года' if group=='relaxed_limit50' else (' · описательный лучший год' if group=='relaxed_limit25' else ' · контроль')
            ax.set_title(LABELS[group]+choice+f"\n${a['ending_usd']:.2f} / ${b['ending_usd']:.2f} · {a['orders']} заявок / {a['trades']} сделок",loc='left',fontsize=11)
            ax.axhline(1000,lw=.8,color='#6a798c',ls=':');ax.grid(alpha=.16);ax.set_ylabel('Счёт, $')
            ax.xaxis.set_major_locator(md.DayLocator(interval=7) if extension else md.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(md.DateFormatter('%d.%m.%Y' if extension else '%m.%Y'))
        axes[0].legend(loc='upper left',fontsize=9)
        title='Дополнительные 39 дней · правила без перенастройки' if extension else 'Помогает ли ожидание отката после подтверждения?'
        subtitle='13.07–21.08.2026 · отдельный счёт с $1 000 · 7 сигналов каждого правила' if extension else '13.07.2025–13.07.2026 · общий счёт FX6 с $1 000 · риск до 1%'
        fig.suptitle(title,x=.08,y=.985,ha='left',fontsize=19)
        fig.text(.08,.925,subtitle+'\nСредний H1-тренд 24ч → два M15-закрытия за SMA12 · H4 запрещает сильный встречный тренд.',color='#546983')
        fig.subplots_adjust(top=.85,bottom=.07,left=.08,right=.98,hspace=.4)
        fig.text(.08,.02,'Счёт моделируется по M15; реальные bid/ask проверены отдельно. Ранние периоды убыточны; надёжность не подтверждена.',fontsize=9,color='#546983')
        for suffix in ('png','svg'):fig.savefig(ASSETS/(('additional_period' if extension else 'profitability')+'.'+suffix),dpi=145)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for ax,group in zip(axes,('relaxed_limit50','relaxed_limit25')):
        rows=[next(t for t in stages if t['config']==group+':24:medium:two_closes' and t['period']==p) for p in PERIODS]
        values=np.array([float(t['net_r']) for t in rows]);lo=np.array([float(t['ci_low']) for t in rows]);hi=np.array([float(t['ci_high']) for t in rows]);x=np.arange(3)
        ax.bar(x-.17,values,width=.32,color='#236caf',label='EV, базовые расходы')
        ax.errorbar(x-.17,values,yerr=[values-lo,hi-values],color='#23374d',fmt='none',capsize=4,lw=1)
        ax.bar(x+.17,[float(t['stress_r']) for t in rows],width=.32,color='#bb7227',label='EV, расходы выше')
        ax.set_xticks(x,['2022–2024\n'+t['n']+' / '+t['filled'] if i==0 else ('2024–2025\n' if i==1 else '2025–2026\n')+t['n']+' / '+t['filled'] for i,t in enumerate(rows)])
        ax.set_title(LABELS[group]+('\nВыбор по ранним данным' if group.endswith('50') else '\nЛучший из трёх за последний год'),loc='left',fontsize=12)
        ax.axhline(0,color='#576a7f',lw=.9);ax.grid(axis='y',alpha=.14);ax.set_ylabel('EV одной заявки, R');ax.set_ylim(-.3,.32)
    axes[0].legend(fontsize=9,loc='upper left')
    fig.suptitle('Годовой плюс не повторяется в ранних периодах',x=.075,y=.985,ha='left',fontsize=19)
    fig.text(.075,.88,'R — запланированный денежный риск. Неисполненные заявки остаются с нулевым результатом.\nПод годами: заявки / исполнения. Интервалы 95% условны для уже исследованной истории.',color='#546983')
    fig.subplots_adjust(top=.73,bottom=.15,left=.075,right=.98,wspace=.23)
    for suffix in ('png','svg'):fig.savefig(ASSETS/('validation.'+suffix),dpi=145)
    plt.close(fig)


def main():
    cash=obj('money.json');extra=obj('money.json',EXTRA);stages=read('all_stages.csv');selected=obj('development_selection.json')
    winner=obj('final_selection.json');ticks=read('tick_metrics.csv');extra_ticks=read('tick_metrics.csv',EXTRA)
    assert winner['winner']=='relaxed_limit50:24:medium:two_closes' and not winner['gates_passed']
    figures(cash,extra,stages)
    annual=[]
    for group in r.GROUPS:
        a=money(cash,group);b=money(cash,group,True)
        annual.append([label(group),selected[group],f(a['ending_usd']),f(b['ending_usd']),str(a['orders'])+' / '+str(a['trades']),f(a['max_m15_dd_pct'])+'%'])
    phase=[]
    for group in ('relaxed_limit50','relaxed_limit25'):
        for period in PERIODS:
            row=next(t for t in stages if t['config']==group+':24:medium:two_closes' and t['period']==period)
            phase.append([LABELS[group],PERIODS[period],row['n']+' / '+row['filled'],f(row['net_r'],3),f(row['stress_r'],3),ci(row)])
    pairs=[]
    for sym in r.s.SYMBOLS:
        a=money(cash,sym);b=money(cash,sym,True)
        pairs.append([sym,f(a['ending_usd']),f(b['ending_usd']),str(a['orders'])+' / '+str(a['trades']),f(a['max_m15_dd_pct'])+'%'])
    later=[]
    for group in FOCUS:
        a=extra_money(extra,group);b=extra_money(extra,group,True);t=next(x for x in extra_ticks if x['symbol']=='FX6' and x['architecture']==group)
        later.append([LABELS[group],f(a['ending_usd']),f(b['ending_usd']),str(a['orders'])+' / '+str(a['trades']),t['filled'],f(t['net_r'],3),f(t['stress_r'],3)])
    tickrows=[]
    for group in FOCUS:
        for delay in ('1','300'):
            t=next(x for x in ticks if x['symbol']=='FX6' and x['architecture']==group and x['delay_seconds']==delay)
            tickrows.append([LABELS[group],delay,t['n']+' / '+t['filled'],f(t['net_r'],3),f(t['stress_r'],3),ci(t)])
    allrows=[[PERIODS[t['period']],t['config'],t['n']+' / '+t['filled'],f(t['net_r'],3),f(t['stress_r'],3),ci(t)] for t in stages]
    headers={
        'annual':['Группа','Правило, выбранное по разработке','Счёт, $','Расходы ↑, $','Заявки / сделки','Просадка M15'],
        'phase':['Вход','Период','Заявки / сделки','EV, R','Расходы ↑, R','95% CI базового EV'],
        'pairs':['Пара','Счёт, $','Расходы ↑, $','Заявки / сделки','Просадка M15'],
        'later':['Вход','Счёт M15, $','Расходы ↑, $','Заявки / сделки M15','Исполнения на тиках','Тиковый EV, R','Тиковый EV ↑, R'],
        'ticks':['Вход','Задержка, сек.','Заявки / сделки','EV, R','Расходы ↑, R','95% CI'],
        'all':['Период','Правило','Заявки / сделки','EV, R','Расходы ↑, R','95% CI']}
    description=[
        'Проведены три последовательные проверки: 120 сочетаний M15/H1/H4, затем 72 варианта входа и фильтра H4, затем три зафиксированных правила на следующих 39 календарных днях. Ни одно не прошло критерии надёжности. Цель $1 000 → $2 000 за год не достигнута.',
        'Вариант, выбранный до расчёта последнего года: средний H1-тренд 24 часа, два M15-закрытия за SMA12, отсутствие сильного встречного H4-тренда, лимит на откате 0,50 ATR. За 13.07.2025–13.07.2026: $1 000 → $1 085,76; при повышенных расходах $1 003,13. 117 принятых заявок, 54 исполнения; просадка по M15 5,44%, при повышенных расходах 6,10%.',
        'Откат 0,25 ATR дал лучший описательный результат года среди этих групп: $1 136,58, при повышенных расходах $1 040,36; просадка 4,05%. Это не общий победитель предварительного отбора: правило отмечено после сравнения годовых результатов. Разработка и валидация обоих вариантов отрицательны.',
        'Дополнительные 39 дней не подтвердили устойчивость: выбранный вариант 0,50 ATR дал $993,84 из $1 000, при повышенных расходах $992,16. Это отдельный счёт за 13.07–21.08.2026, всего 7 заявок / 3 исполнения в M15-модели. На фактических bid/ask — 4 исполнения и EV около нуля (+0,001 R), при повышенных расходах −0,031 R на заявку. Малой выборки недостаточно ни для подтверждения, ни для точной оценки будущего EV.'
    ]
    method=[
        'Данные: EURUSD, GBPUSD, USDJPY, USDCHF, AUDUSD, NZDUSD (FX6). USDCAD добавлен только для переноса выбранного правила: M15-кэш этой пары начинается в январе 2025 года. H1/H4 строятся из полных последовательностей 4/16 M15 по часам брокера. Внутри текущей незакрытой H1/H4 информации нет.',
        'Этапы: разработка 01.08.2022–13.07.2024 с разделением 13.07.2023; валидация 13.07.2024–13.07.2025; последний год 13.07.2025–13.07.2026. Группа и её правило фиксируются до расчёта последнего года внутри данного протокола. Эта история ранее использовалась в других исследованиях. Дополнительные даты тоже встречались в прежних исследованиях иных правил, поэтому ни один этап не объявляется независимым нетронутым тестом.',
        'Сетка второго круга: 3 режима H4 × 3 способа входа × 2 длины тренда × 2 силы тренда × 2 подтверждения = 72 комбинации. H4: без фильтра, строго по направлению либо запрет только сильного встречного тренда. Вход: сразу, лимит на 0,25 или 0,50 ATR. Тренд: 24/48 H1, средний/сильный. Подтверждение M15: слом структуры или два закрытия за SMA12. Выходы не подбирались.',
        'У выбранного правила H1-движение 3…<5 ATR, эффективность пути ≥0,35, качество положения закрытия ≥0,75; максимальное тело свечи ≤65% движения. На одном инструменте после эпизода действует календарный перерыв в 48 H1. После закрытия H1 в течение 12 часов ищутся два M15-закрытия за предшествующей SMA12 в сторону разворота и отход от экстремума не меньше 1 ATR. Детальные условия и отмена при новом экстремуме сохранены в неизменном detector snapshot.',
        'Направление H4 определяется SMA20 против SMA50 и изменением SMA20 за пять закрытых свечей. Смягчённый фильтр запрещает вход, когда H4 направлен против сделки и |SMA20 сейчас − SMA20 пять свечей назад| >0,25 ATR20 H4. При нейтральном или слабом встречном движении вход допустим. Используется последняя полностью закрытая H4, не старше одной следующей H4-свечи.',
        'Лимит рассчитывается в момент постановки: известная цена открытия M15 плюс базовый спред для покупки, затем отступ против направления входа на 0,25/0,50 замороженного H1 ATR. ATR20 для риска известен до последней свечи исходного H1-эпизода. Цена лимита одинакова в базовом и стрессовом расчёте. Срок заявки — 1 час. Риск и место в портфеле резервируются при постановке, до знания будущего исполнения.',
        'До исполнения нет открытого P&L. Неисполненная заявка заканчивается с нулём без комиссии и остаётся в статистике EV заявки. На свечах лимит исполняется по своей цене без улучшения; прибыль по тейку внутри свечи исполнения не начисляется, поскольку тейк мог случиться до входа. При одновременном касании стоп имеет приоритет. Поэтому исполнений и результатов на тиках может быть больше или меньше. Ликвидность, очередь и частичные исполнения не моделируются.',
        'Стоп 2 H1 ATR, тейк 2R; закрытие не позднее 12 часов после постановки заявки и 22:00 брокера. Вход 02:00–21:45; переноса через ночь нет. Известная оценка базовых полных расходов / начального риска должна быть ≤0,12; фильтр одинаков для обоих сценариев. Это модельный порог, а не наблюдённый исторический спред на всей годовой выборке.',
        'Свечные расходы: спред 1 базисный пункт цены, проскальзывание 0,5 б.п. за полный рыночный оборот, комиссия $7 за лот за оборот; стресс 3 б.п., 1 б.п. и $14. У лимитного входа нет проскальзывания на входе, но оно есть на выходе; комиссия та же. На тиках используются фактические bid/ask; стресс расширяет их спред в 3 раза вокруг середины и увеличивает комиссию/проскальзывание. Это разные модели расходов, поэтому их результаты нельзя считать одной и той же кривой.',
        'Счёт $1 000; риск до 1% на заявку, чувствительность 0,5% сохранена в money.json. Учитываются минимальный лот/шаг 0,01, контракт инструмента, максимум 3 одновременно открытых или ожидающих заявки, валовой номинал до 10× средств при постановке, общий стоп-риск до 3× риска одной заявки и чистый USD-прокси до 2×. Это ограничение концентрации, а не полная корреляционная модель. Просадка измерена по M15, не на каждом тике.',
        'R — результат / запланированный денежный риск одной заявки, а не процент депозита. EV по событиям включает неисполненные заявки с нулём и рассчитывается до ограничений счёта. EV в долларах учитывает только принятые портфелем заявки; у выбранного варианта за год $0,733, при повышенных расходах $0,027 на принятую заявку. Сумму прибылей семи отдельных счетов нельзя выдавать за прибыль общего счёта FX6.',
        'Критерии разработки требуют достаточного числа заявок и исполнений, положительного EV при повышенных расходах в обеих ранних половинах, положительной нижней границы интервала, устойчивости к удалению одной пары и лучших 5% событий и условной поправки maxT на 72 сравнения. Ноль правил прошли. Интервалы и поправка не учитывают все прошлые поиски проекта; надёжность на основе повторно просмотренной истории не установлена.'
    ]
    data_note='Поздний M15 восстановлен из bid-тиков: 2 784 свечи на каждую из семи пар, все 29 будних дней без пропущенных четвертей часа. Исходный кэш не изменён. На пересечении 6–10 июля OHLC EURUSD/GBPUSD/USDJPY совпадают полностью; у остальных четырёх пар отличаются по 3 свечи 6 июля, максимум 19–31 минимальный тик, остальные совпадают. 99-й процентиль расхождения равен нулю; заранее объявленный предел — 2 тика. Список расхождений сохранён. Полная сетка свечей не гарантирует полноту всех котировок.'
    integration='В программе добавлен режим «H1/M15: старший и младший (база M15)»: исходный M15 выбирается автоматически, старшие свечи строятся из закрытых M15. Кнопка отчёта открывает итог с графиками. Таблица программы оценивает горизонты в M15-барах без SL/TP; лимитная модель, смягчённый H4 и денежные графики этого второго круга остаются отдельным исследованием. Их нельзя смешивать с EV основной таблицы. Торговые заявки не отправлялись; автоторговля из исследовательского режима заблокирована.'
    checks='Проверки: 278 unit-тестов; Release x64 собран. Два круга и дополнительный отрезок: сверены 208 денежных сценариев (92 + 68 + 48), 1 583 тиковых пути (1 232 + 330 + 21, включая повторы с задержкой), отсутствие пропусков среди проверяемых тиковых дней и причинность входов. Эти числа не означают 1 583 независимые сделки. Проверка программы через кэш дала 6 597 строк по семи парам; хеши поставленного модуля совпали. Графики просмотрены, фильтры HTML проверяются в автономной Node VM; нативное окно визуально не проверялось.'
    next_step='Результат этого круга — измеримое улучшение цены входа и годового результата, но не подтверждённый заработок. Для следующего решения полезнее фиксировать 0,25/0,50 ATR в журнале новых сигналов с фактическими спредами и временем исполнения и сравнивать с входом сразу, сохраняя также нулевые заявки. Правила и критерии должны оставаться неизменными на заранее выбранном будущем периоде. Новый перебор тех же дат не создаст независимого доказательства. Автоматический мониторинг в этом запуске не создавался.'
    sections=[('# Вход на откате: H4 + H1 + M15 · 9 сентября 2026','\n\n'.join(description)),
        ('## Год: все девять групп',table(headers['annual'],annual,True)),
        ('', '![Графики счёта](mtf_pullback_2026-09-09/profitability.png)'),
        ('## Проверка ранних периодов',table(headers['phase'],phase,True)),
        ('','![EV по этапам](mtf_pullback_2026-09-09/validation.png)'),
        ('## По каждому мажору: выбранное правило 0,50 ATR',table(headers['pairs'],pairs,True)+'\n\nUSDCAD: ноль заявок после условий данного правила и фильтра расходов. $1 000 без сделок не свидетельствует об устойчивости. Общие FX6/FX7 результаты совпали, поскольку CAD не участвовал.'),
        ('## Следующие 39 дней без изменения правил',table(headers['later'],later,True)+'\n\n'+data_note),
        ('','![Следующие 39 дней](mtf_pullback_2026-09-09/additional_period.png)'),
        ('## Исполнение на фактических bid/ask: 01.04–10.07.2026',table(headers['ticks'],tickrows,True)+'\n\nТиковые пути проверяют последовательность исполнения и задержки; годовой счёт не пересчитан полностью на тиках. Небольшая положительная апрельская–июльская выборка не заменила отрицательные ранние этапы и последующую проверку.'),
        ('## Точные правила и ограничения','\n\n'.join(method)),
        ('## Программа и проверки',integration+'\n\n'+checks),
        ('## Что считать результатом',next_step),
        ('## Файлы и воспроизведение','[Первый круг: сравнение шести схем](mtf_reversal_2026-09-08.html). [Все 72 × 3 результата](../research/mtf_pullback_2026-09-09/all_stages.csv). [Протокол](../research/mtf_pullback_2026-09-09/protocol.json). [Денежные сценарии](../research/mtf_pullback_2026-09-09/money.json). [Дополнительные даты](../research/mtf_pullback_2026-09-09/additional_2026-07-13_to_08-21/money.json).\n\nКоманды: `py -X utf8 research/mtf_pullback_study.py`; `py -X utf8 research/mtf_pullback_checks.py`; `py -X utf8 research/mtf_pullback_extension.py`; `py -X utf8 research/mtf_pullback_extension_audit.py`; `py -X utf8 research/mtf_pullback_report.py`. Уже объявленные протоколы и исходные снимки сохраняются; изменение правил требует нового протокола.\n\nВремя свечей: [документация MQL5 iTime](https://www.mql5.com/en/docs/series/itime); доступность истории и текущая свеча: [copy_rates_from_pos](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesfrompos_py). Эти источники объясняют данные, а не подтверждают прибыльность.'),
        ('## Все 72 правила, три этапа',table(headers['all'],allrows,True))]
    ASSETS.with_suffix('.md').write_text('\n\n'.join((h+'\n\n' if h else '')+content for h,content in sections)+'\n',encoding='utf-8')
    def svg(name):
        content=(ASSETS/(name+'.svg')).read_text(encoding='utf-8');return content[content.index('<svg'):]
    variants=''.join('<tr data-arch="'+t['architecture']+'" data-period="'+t['period']+'">'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for t,row in zip(stages,allrows))
    options=''.join('<option value="'+g+'">'+label(g)+'</option>' for g in r.GROUPS)
    page='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Вход на откате · Time Pattern Lab</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f2f5f9;color:#233750;font:16px/1.65 system-ui,Segoe UI,sans-serif}main{max-width:1200px;margin:auto;padding:36px 24px}header{padding:36px;background:#173552;color:#fff;border-radius:22px}h1{font-size:40px;line-height:1.18;margin:14px 0}h2{font-size:26px;line-height:1.3;margin:0 0 15px}h3{font-size:18px}.eyebrow{letter-spacing:.12em;font-size:12px}.badge{display:inline-block;background:#ffdfa4;color:#634010;border-radius:18px;padding:5px 14px;font-size:14px}section{background:white;padding:28px;border:1px solid #dfe6f0;border-radius:18px;margin-top:24px}.muted{color:#64758a}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin-top:24px}.card{background:#fff;border:1px solid #dbe4ef;border-radius:16px;padding:22px}.card strong{display:block;font-size:29px;line-height:1.3;margin:10px 0}.card small{display:block;color:#64758a}.notice{padding:17px 20px;border-left:4px solid #b97423;background:#fff5e6;border-radius:0 10px 10px 0}.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}.steps>div{background:#eef4fb;border-radius:12px;padding:20px}.steps b{display:block}p{margin:12px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;vertical-align:top;padding:12px;border-bottom:1px solid #e1e8f2}thead{background:#eef4fa}select{font:inherit;font-size:14px;border:1px solid #a5b8cf;border-radius:8px;padding:9px;max-width:100%;margin:6px 12px 6px 0}svg{display:block;width:100%;height:auto}a{color:#236aac;text-underline-offset:3px}header a{color:#d3e9ff}nav{display:flex;flex-wrap:wrap;gap:8px 20px;margin-top:20px}details{margin:15px 0}summary{cursor:pointer;font-weight:650}footer{color:#63758b;padding:24px 4px;font-size:13px}:focus-visible{outline:3px solid #2382cb;outline-offset:4px}@media(max-width:750px){main{padding:14px}header{padding:24px}h1{font-size:29px}section{padding:20px}.cards,.steps{grid-template-columns:1fr}td,th{padding:9px}.card strong{font-size:27px}}
    </style><main><header><div class="eyebrow">TIME PATTERN LAB · 9 СЕНТЯБРЯ 2026</div><h1>Вход на откате стал лучше.<br>Надёжность пока не подтверждена.</h1><p>H4 задаёт ограничения · H1 находит движение · M15 уточняет вход</p><span class="badge">Исследование завершено: 0 подтверждённых стратегий</span><nav><a href="#annual">Годовой результат</a><a href="#reliability">Устойчивость</a><a href="#later">Следующие 39 дней</a><a href="#rules">Все комбинации</a></nav></header>
    <div class="cards"><div class="card"><small>ВЫБРАН ДО РАСЧЁТА ПОСЛЕДНЕГО ГОДА</small><strong>$1 085,76</strong><p>Из $1 000 · откат 0,50 ATR</p><small>Расходы ↑: $1 003,13<br>54 сделки · просадка 5,44%</small></div><div class="card"><small>ЛУЧШИЙ ОПИСАТЕЛЬНЫЙ РЕЗУЛЬТАТ ГОДА</small><strong>$1 136,58</strong><p>Из $1 000 · откат 0,25 ATR</p><small>Расходы ↑: $1 040,36<br>83 сделки · просадка 4,05%</small></div><div class="card"><small>0,50 ATR · СЛЕДУЮЩИЕ 39 ДНЕЙ</small><strong>$993,84</strong><p>Отдельный счёт из $1 000</p><small>Расходы ↑: $992,16<br>Всего 3 сделки по M15</small></div></div>
    <section><h2>Что получилось за три проверки</h2><p>120 сочетаний таймфреймов → 72 варианта фильтра и входа → три фиксированных правила на последующих датах. Ожидание более выгодной цены помогло за последний год. На ранних периодах результат отрицательный, а новые даты не подтвердили устойчивость.</p><p class="notice">Цель $1 000 → $2 000 за год не достигнута. Прибыльный отдельный год и высокий EV короткого отрезка не дают оснований ожидать такой же результат в будущем. Вся использованная история уже встречалась в исследованиях проекта.</p></section>
    <section><h2>Как устроен интересный кандидат</h2><div class="steps"><div><b>1 · H1 и H4</b>Среднее движение H1 за 24 часа. H4 разрешает разворот, если нет сильного встречного тренда.</div><div><b>2 · M15</b>Два закрытия за SMA12 в сторону разворота, после завершения H1-эпизода.</div><div><b>3 · Цена входа</b>Ждать откат 0,50 ATR не больше часа. Неисполненная заявка даёт ноль и учитывается в EV.</div></div><p class="muted">Стоп 2 ATR · тейк 2R · закрытие в тот же день · риск до 1% · максимум три позиции или ожидающие заявки.</p></section>
    <section id="annual"><h2>График прибыльности за год</h2><p>13.07.2025–13.07.2026 · общий счёт FX6 · одинаковый H1-сигнал и H4-фильтр для трёх способов входа. На графиках учтён открытый P&L по M15.</p>__PROFIT__<details><summary>Все девять групп и выбор по ранним данным</summary>__ANNUAL__</details><p class="muted">0,25 ATR отмечен как лучший после сравнения годовых результатов. Предварительный выбор — 0,50 ATR. Ни один не прошёл критерии надёжности.</p></section>
    <section id="reliability"><h2>Плюс не повторяется по этапам</h2>__VALIDATION____PHASE__<p class="notice">У выбранного правила EV разработки −0,083 R, валидации −0,047 R. Последний год +0,093 R, но условный интервал −0,028…+0,222 R включает ноль. Ноль из 72 правил прошли заранее заданные критерии.</p></section>
    <section><h2>Один выбранный паттерн на семи мажорах</h2><p>Отдельный счёт с $1 000 на каждой паре, 13.07.2025–13.07.2026, вход на откате 0,50 ATR.</p>__PAIRS__<p class="muted">USDCAD — ноль заявок после условий и фильтра расходов. Это отсутствие торговли. Прибыль отдельных счетов не складывается в доходность одного общего депозита.</p></section>
    <section id="later"><h2>Следующие 39 дней без перенастройки</h2><p>13.07–21.08.2026 · отдельный счёт с $1 000 · всего семь сигналов каждого правила. Даты добавлены из тиков после выбора правил. В других исследованиях эта рыночная история уже встречалась.</p>__ADDITIONAL____LATER__<p>Фактические тики дали у 0,50 ATR четыре исполнения и EV +0,001 R на заявку; при повышенных расходах −0,031 R. Свечная модель дала три исполнения и небольшой убыток. У 0,25 ATR плюс $4,41 исчез при повышенных расходах. Устойчивого результата нет.</p><details><summary>Качество дополнительных данных</summary><p>__DATA_NOTE__</p><p><a href="../research/mtf_pullback_2026-09-09/additional_2026-07-13_to_08-21/overlap_differences.csv">Расхождения OHLC</a> · <a href="../research/mtf_pullback_2026-09-09/additional_2026-07-13_to_08-21/data_audit.json">Проверка сетки и причинности</a></p></details></section>
    <section><h2>Проверка исполнения на bid/ask</h2><p>01.04–10.07.2026. Последовательность котировок, постановка через 1 секунду или 5 минут, неисполненные заявки остаются в расчёте.</p>__TICKS__<p class="muted">Малая положительная выборка апреля–июля не заменила проверки других периодов. Годовые кривые остаются M15-моделью; тиковые пути не являются полным тиковым расчётом капитала.</p></section>
    <section><h2>Условия расчёта</h2><p>Базовый свечной спред 1 б.п. цены, проскальзывание рыночного оборота 0,5 б.п., комиссия $7/лот за оборот. Повышенные расходы: 3 б.п., 1 б.п., $14/лот. На тиках используются фактические bid/ask, в стрессовом сценарии спред ×3. Очередь и частичные исполнения лимитных заявок не моделируются.</p><details><summary>Точные правила, отбор, капитал и ограничения</summary>__METHOD__</details></section>
    <section id="rules"><h2>Все 72 комбинации, включая неудачные</h2><p>EV — средний результат заявки в единицах её запланированного риска; нулевые неисполнения включены. 95% интервалы условны для уже просмотренной истории.</p><label>Группа <select id="arch"><option value="">Все</option>__OPTIONS__</select></label><label>Период <select id="period"><option value="">Все</option><option value="Dev">Разработка</option><option value="Validation">Валидация</option><option value="TestYear">Последний год</option></select></label><p id="count" class="muted" aria-live="polite"></p><div class="scroll"><table id="variants"><thead><tr><th>Период</th><th>Правило</th><th>Заявки / сделки</th><th>EV, R</th><th>Расходы ↑, R</th><th>95% CI</th></tr></thead><tbody>__VARIANTS__</tbody></table></div></section>
    <section><h2>В программе и в отчёте</h2><p>__INTEGRATION__</p><p>__CHECKS__</p><p><a href="mtf_reversal_2026-09-08.html">Первый круг: H1, M15 и шесть схем</a> · <a href="mtf_pullback_2026-09-09.md">Полный отчёт и воспроизведение</a> · <a href="../research/mtf_pullback_2026-09-09/all_stages.csv">Все результаты CSV</a> · <a href="../research/mtf_pullback_2026-09-09/money.json">Денежные сценарии</a></p></section><section><h2>Что дальше следует проверять</h2><p>__NEXT__</p></section><footer>Сохранены положительные и отрицательные результаты · часы брокера · торговые заявки не отправлялись</footer></main>
    <script>const selects=[document.querySelector('#arch'),document.querySelector('#period')];function filter(){let n=0;for(const row of document.querySelectorAll('#variants tbody tr')){const show=(!selects[0].value||row.dataset.arch===selects[0].value)&&(!selects[1].value||row.dataset.period===selects[1].value);row.hidden=!show;if(show)n++}document.querySelector('#count').textContent='Показано: '+n+' из 216';}selects.forEach(s=>s.addEventListener('change',filter));filter();</script></html>'''
    replacements={'PROFIT':svg('profitability'),'VALIDATION':svg('validation'),'ADDITIONAL':svg('additional_period'),
        'ANNUAL':table(headers['annual'],annual),'PHASE':table(headers['phase'],phase),'PAIRS':table(headers['pairs'],pairs),
        'LATER':table(headers['later'],later),'TICKS':table(headers['ticks'],tickrows),'METHOD':''.join('<p>'+html.escape(t)+'</p>' for t in method),
        'DATA_NOTE':html.escape(data_note),'INTEGRATION':html.escape(integration),'CHECKS':html.escape(checks),'NEXT':html.escape(next_step),
        'VARIANTS':variants,'OPTIONS':options}
    for key,value in replacements.items():page=page.replace('__'+key+'__',value)
    ASSETS.with_suffix('.html').write_text(page,encoding='utf-8');print(ASSETS.with_suffix('.html'))


if __name__=='__main__':main()
