"""Reproducible charts and Russian report from the two frozen Sep08 experiments."""
import csv,json
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DIRS=[ROOT/'research/institutional_flow_2026-09-08',ROOT/'research/equity_hedge_flow_2026-09-08']
OUT=ROOT/'reports/institutional_flows_2026-09-08'
LABELS={
'london_pre_usd':'Лондон: USD до фиксинга',
'london_post_usd':'Лондон: против USD после',
'london_fade':'Лондон: возврат цены',
'london_fade_10bp':'Возврат после движения ≥10 б.п.',
'london_fade_monthend':'Возврат в конце месяца',
'london_post_monthend':'Против USD в конце месяца',
'tokyo_pre':'Токио: USDJPY до фиксинга',
'tokyo_pre_gotobi':'Токио: до фиксинга, gotobi',
'tokyo_post':'Токио: USDJPY после фиксинга',
'tokyo_post_gotobi':'Токио: после фиксинга, gotobi',
'equity_hedge_pre':'Индексы → хедж до фиксинга',
'equity_hedge_post':'Индексы → возврат после',
'equity_hedge_post_confirmed':'Индексы + подтверждённый импульс',
}


def read(p):
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))


def f(r,k):return float(r[k])


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def style(ax):
    ax.set_facecolor('#ffffff')
    for spine in ax.spines.values():spine.set_visible(False)
    ax.grid(axis='y',color='#e5eaf0',linewidth=.7)
    ax.tick_params(length=0,pad=8,labelcolor='#475569')
    ax.set_axisbelow(True)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':'#334155','text.color':'#142536','savefig.facecolor':'#f4f7fb'})
    summary=[r for d in DIRS for r in read(d/'summary.csv')]
    money=[r for d in DIRS for r in read(d/'cash_year.csv')]
    ticks=[r for d in DIRS for r in read(d/'tick_summary.csv')]
    sm={(r['rule'],r['period']):r for r in summary}
    cash={(r['rule'],r['stress']):r for r in money}
    tk={(r['rule'],r['delay_ms']):r for r in ticks}
    keys=list(LABELS)
    fig=plt.figure(figsize=(14,10),facecolor='#f4f7fb')
    fig.text(.06,.955,'Новые механизмы — проверка прибыли',fontsize=24,fontweight='bold')
    fig.text(.06,.915,'13 гипотез • 5 контрольных правил • устойчивое преимущество пока не подтверждено',fontsize=12,color='#536779')
    grid=fig.add_gridspec(2,2,left=.075,right=.965,top=.85,bottom=.095,hspace=.48,wspace=.32)
    ax=fig.add_subplot(grid[0,:]);style(ax)
    selected=json.loads((DIRS[0]/'selection.json').read_text())['selected']
    colors=['#087f8c','#da6b4b','#5767b2']
    for key,color in zip(selected,colors):
        curve=read(DIRS[0]/(key+'_equity.csv'))
        dates=[datetime.fromisoformat(r['date']) for r in curve]
        values=[f(r,'equity_usd') for r in curve]
        ax.step(dates,values,where='post',color=color,lw=2.3,label=f'{LABELS[key]}: ${values[-1]:,.2f}')
    ax.axhline(1000,color='#718096',ls='--',lw=1)
    ax.set_ylabel('Стоимость счёта, $')
    ax.set_title('Год с $1 000: три правила, выбранные по истории до 2024 года',loc='left',pad=14,fontweight='bold')
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    ax.legend(loc='lower left',frameon=False,fontsize=10)
    ax=fig.add_subplot(grid[1,0]);style(ax)
    key='london_fade_monthend'
    vals=[f(sm[key,'Dev'],'net_bps'),f(sm[key,'Late'],'net_bps'),f(sm[key,'LastYear'],'net_bps'),f(tk[key,'1000'],'net_bps'),f(tk[key,'300000'],'net_bps')]
    ys=np.arange(len(vals))
    ax.barh(ys,vals,color=['#087f8c' if v>0 else '#da6b4b' for v in vals],height=.55)
    ax.set_yticks(ys,['2018–2023','2024–08.2026','07.2025–07.2026','Тики: 4 события','Тики: задержка 5 мин'])
    ax.invert_yaxis();ax.axvline(0,color='#718096',lw=1);ax.set_xlim(-3.2,4.1)
    for y,v in zip(ys,vals):ax.text(v+(.1 if v>=0 else -.1),y,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center',fontsize=10)
    ax.set_title('Месячный возврат: знак нестабилен',loc='left',pad=14,fontweight='bold',fontsize=12)
    ax.set_xlabel('Средний EV после расходов, б.п. на сделку')
    ax=fig.add_subplot(grid[1,1]);style(ax)
    show=['london_fade_monthend','tokyo_pre_gotobi','equity_hedge_post_confirmed']
    xs=np.arange(3);base=[f(cash[k,'False'],'profit_usd') for k in show];stress=[f(cash[k,'True'],'profit_usd') for k in show]
    ax.bar(xs-.17,base,.32,color='#087f8c',label='Базовые расходы')
    ax.bar(xs+.17,stress,.32,color='#b4c0d0',label='Повышенные расходы')
    ax.axhline(0,color='#718096',lw=1)
    ax.set_xticks(xs,['Конец\nмесяца','Токио\ngotobi','Индексы +\nимпульс'])
    ax.set_ylabel('Прибыль за год, $');ax.set_title('Расходы съедают слабое преимущество',loc='left',pad=14,fontweight='bold',fontsize=12)
    ax.legend(frameon=False,fontsize=9,loc='lower right')
    # Reserve real margins for long Russian category labels and the footer.
    fig.axes[1].set_position([.20,.17,.31,.285])
    fig.axes[2].set_position([.64,.17,.325,.285])
    fig.text(.06,.038,'Модель: 01.07.2025–01.07.2026, 0,01 лота на пару, без пополнений. Кривые по закрытым сделкам.\nЦель $2 000 не достигнута. Тиковая проверка охватывает только часть 2026 года.',fontsize=10,color='#536779')
    for ext in ('png','svg'):fig.savefig(OUT/('overview.'+ext),dpi=155)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(14,9),facecolor='#f4f7fb');style(ax)
    y=np.arange(len(keys));dev=[f(sm[k,'Dev'],'net_bps') for k in keys];late=[f(sm[k,'Late'],'net_bps') for k in keys]
    ax.barh(y-.17,dev,.32,color='#748ba6',label='Разработка: до 2024')
    ax.barh(y+.17,late,.32,color=['#087f8c' if v>0 else '#da6b4b' for v in late],label='Поздняя история: 2024+')
    ax.set_yticks(y,[LABELS[k] for k in keys]);ax.invert_yaxis();ax.axvline(0,color='#718096')
    ax.set_xlabel('Средний EV после расходов, базисных пунктов на сделку (1 б.п. = 0,01%)')
    ax.set_title('Все 13 гипотез: одинаковые расходы и заранее заданные правила',loc='left',pad=22,fontweight='bold',fontsize=17)
    ax.legend(frameon=False,loc='lower left');fig.subplots_adjust(left=.31,right=.96,top=.9,bottom=.12)
    fig.text(.31,.035,'Лондон / индексы: разработка с 2018. Токио: с июля 2022.\nЭто сравнение гипотез; поздняя история уже исследовалась ранее и не является новым holdout.',fontsize=10,color='#536779')
    for ext in ('png','svg'):fig.savefig(OUT/('all_ev.'+ext),dpi=155)
    plt.close(fig)

    metrics_table=table(['Правило','EV до 2024, б.п.','EV с 2024, б.п.','Дней событий с 2024','Счёт через год','Стресс: счёт'],[
        [LABELS[k],f"{f(sm[k,'Dev'],'net_bps'):+.2f}",f"{f(sm[k,'Late'],'net_bps'):+.2f}",sm[k,'Late']['days'],f"${f(cash[k,'False'],'ending_usd'):,.2f}",f"${f(cash[k,'True'],'ending_usd'):,.2f}"] for k in keys])
    tick_table=table(['Правило','Тиковых событий / сделок','EV: +1 сек, б.п.','EV: +5 мин, б.п.'],[
        [LABELS[k],f"{tk[k,'1000']['days']} / {tk[k,'1000']['n']}",f"{f(tk[k,'1000'],'net_bps'):+.2f}",f"{f(tk[k,'300000'],'net_bps'):+.2f}"] for k in ['london_fade_monthend','tokyo_pre_gotobi','equity_hedge_pre','equity_hedge_post_confirmed']])
    text=f'''# Новые механизмы из исследований фондов — 8 сентября 2026

Проверены **13 новых гипотез и 5 контрольных правил в двух последовательных экспериментах**. Добавлены календарь банковских дней Японии, реальные часы фиксингов и внешние данные фондовых индексов. Устойчиво прибыльных, независимо подтверждённых кандидатов не найдено. Это результат конкретных спецификаций, а не опровержение существования других преимуществ.

Самый интересный предварительный зацеп — возврат после лондонского фиксинга в конце месяца. Но его нужно считать **отклонённым для торговли по текущим доказательствам**: положительный последний год, отрицательный совокупный период с 2024 года и потеря плюса при сдвиге исполнения на пять минут. Простая адаптация сигнала валютного хеджа из индексов также не прошла проверку.

![Годовая прибыль и устойчивость](D:/Парный_трейдинг/TimePatern/reports/institutional_flows_2026-09-08/overview.png)

## Что действительно новое

Прежние тесты уже охватывали свечи, пробои, касания уровней, откаты, momentum и относительную силу валют. Здесь новыми входными признаками стали **институциональные часы, внешний календарь и относительные доходности акций**. Это не переименование ложного пробоя в «охоту на стопы».

Психологию участников полезно переводить в ограничения: импортёр обязан оплатить товар, управляющий поддерживает долю валютного хеджа, дилер ограничивает накопленный запас валюты, инвестор неохотно фиксирует убыток. У каждой версии должны быть наблюдаемый признак и условие, при котором она опровергается. Намерения людей по одной свече установить нельзя; число тиков MT5 не показывает, кто покупал или продавал.

1. **Токийский фиксинг.** Ito–Yamada связывают предфиксинговый спрос USDJPY с поведением импортёров и экспортёров. Наша спецификация: long 09:00–09:45 JST, отдельно short 10:00–10:30, все японские банковские дни либо gotobi. Gotobi — 5/10/15/20/25/30 и конец месяца, перенос на предыдущий банковский день; это наша фиксированная трактовка календаря. Точное исполнение у 09:55 и исходная банковская benchmark-цена не воспроизводились. [Первичная работа Ito–Yamada](https://business.columbia.edu/sites/default/files-efs/imce-uploads/Research/Research_Papers/WP_344.Ito_.Yamada.Was_Forex_Fixing_Fixed.Final_.8-26-15%20%281%29.pdf).

2. **Лондонский фиксинг и возврат дилерского запаса.** Проверены покупка USD 15:00–16:00 London, продажа USD 16:00–18:00 и сделка против завершённого движения 15:00–16:00. Возврат проверен без фильтра, после движения ≥10 б.п. и только в конце месяца. У исследования Krohn–Mueller–Whelan другие, в том числе более широкие окна и дилерские данные. Авторы отдельно показывают, что расходы поглощают значительную часть эффекта. Наши H1-правила — адаптации, не точная репликация опубликованного портфеля. [Bank of Canada, рабочая версия](https://www.bankofcanada.ca/wp-content/uploads/2021/10/swp2021-48.pdf).

3. **Ребалансировка валютного хеджа фондов.** В работе Melvin–Prins, авторов из BlackRock, рост национального рынка акций связан с продажей его валюты перед месячным фиксингом. Во втором эксперименте добавлены реальные дневные ряды Nikkei 225 и S&P 500. Если Япония опережает США с предыдущего конца месяца, прогноз потока — продажа JPY / покупка USDJPY; иначе наоборот. Проверены торговля до фиксинга, обратная позиция после и возврат только при согласии предфиксингового движения с прогнозом. Это упрощённая модель двух стран: без капитализаций, реальных hedge ratios, потоков фондов и полного G10. [Первичная работа на сайте ECB](https://www.ecb.europa.eu/events/pdf/conferences/131216/Third_FX_Workshop_MELVIN_PRINS_Equity%20hedging%20and%20exchange%20rates%20Nov%202013.pdf).

## Все результаты, включая отрицательные

EV — средняя чистая доходность сделки относительно её долларового номинала. 1 б.п. = 0,01%, то есть $0,10 на $1 000 номинала. Это не процент доходности всего счёта. Несколько FX-пар на одной дате зависимы; шесть сделок в последний день месяца не равны шести независимым событиям.

{metrics_table}

Год для денег одинаковый: **01.07.2025–01.07.2026**. Лот фиксирован: 0,01 на каждую пару; счёт начинается с $1 000, без пополнений и увеличения лота ради цели. Совокупный номинал ограничен десятикратной стоимостью счёта. Лондонский набор — EURUSD, GBPUSD, USDJPY, USDCHF, AUDUSD, NZDUSD; токийский и индексный — только USDJPY. Риски этих наборов различны, поэтому таблица денег не служит рейтингом по равному риску. Выход по времени, без стопа; графики и указанные просадки по закрытым сделкам, внутридневная просадка может быть выше.

![EV всех гипотез](D:/Парный_трейдинг/TimePatern/reports/institutional_flows_2026-09-08/all_ev.png)

**Месячный возврат:** $1 000 → $1 020,51 за последний полный год; стресс → $998,16. Всего 12 дат / 72 сделки. Однако EV отдельно в 2024 году −5,20 б.п., в 2025 году −1,12 б.п.; с января 2026 — +2,11 б.п. за семь дат. Весь поздний период даёт −1,97 б.п., месячный bootstrap 95%: [−5,90; +1,84]. Поправка на десять гипотез первого эксперимента даёт p≈0,797 на разработке. Оснований считать преимущество установленным нет.

**Индексы + подтверждённый импульс:** EV с 2024 года +1,97 б.п., но только 14 событий, интервал [−7,67; +11,57], стресс EV −1,23. На разработке EV −1,13. За общий год всего пять сделок и прибыль $0,78. Данных для заявления надёжности недостаточно.

## Проверка исполнения на bid/ask

Первый эксперимент использует общий доступный тиковый отрезок 01.04–20.08.2026; индексный USDJPY — доступные месячные события января–июля 2026. Вход и выход — первая котировка не раньше назначенного времени +1 секунда. Проверен также сдвиг обоих исполнений на пять минут при неизменном сигнале. Котировки старше минуты от нужного момента исключены. Это исполнение по рынку, не покупка по опубликованному fixing rate.

{tick_table}

Четыре месячных события не образуют надёжную статистику. У месячного возврата EV +2,04 б.п. превращается в −2,10 б.п. при задержке; у Tokyo gotobi +0,35 → −0,73. Это конкретное слабое место, а не повод выбрать более красивую минуту на тех же данных. У индексного подтверждённого возврата только два тиковых события; менять правило по ним нельзя.

## Расходы, время и проверка качества

- H1/M15-архив содержит bid. Базовая модель: спред 1 б.п. + проскальзывание 0,5 б.п. за полный оборот + $7 за стандартный лот за оборот. Стресс: спред 3 б.п. + 1 б.п. проскальзывания + $14/лот. На тиках использован фактический bid/ask; стресс удваивает спред и остальные расходы. Историческая тарифная сетка не восстановлена, поэтому расходы на барах — сценарии, а не фактический исторический счёт брокера.
- Все сделки закрываются внутри одного дня брокера; переноса через rollover нет. Нулевой swap здесь обусловлен расписанием сделок.
- Часы архива — broker wall-clock, записанный как epoch. Для новых исследований применена модель NY-close: UTC+2 зимой, UTC+3 при летнем времени США; London и Tokyo переводятся отдельно через IANA. Это учитывает недели несовпадения американского и британского DST. Полная история миграций серверов не подтверждена. Основания: код архива, совпадение H1 с bid-тиками, [официальные часы IC Markets](https://www.icmarkets.eu/en/trading-pricing/trading-hours) и [переход сервера по US DST](https://www.icmarkets.com.au/blog/us-daylight-savings-server-time-changing-to-gmt3-2026/).
- Японские праздники загружены из [Cabinet Office](https://www8.cao.go.jp/chosei/shukujitsu/gaiyou.html), добавлено закрытие 31 декабря–3 января по [Bank of Japan](https://www.boj.or.jp/en/about/outline/holi.htm). Британский календарь учитывает исключительные банковские выходные, такие как коронация и похороны монарха; источник правил — [GOV.UK](https://www.gov.uk/bank-holidays).
- Индексы — исторические локальные price-index closes из [FRED: S&P 500](https://fred.stlouisfed.org/series/SP500) и [FRED: Nikkei 225](https://fred.stlouisfed.org/series/NIKKEI225). Используется последнее общее закрытие строго ДО дня FX-сделки. Закрытие американского рынка того же дня запрещено. Это текущая выгрузка исторических цен, не архив публикаций point-in-time; дивиденды и реальные фонды в модель не входят.
- Протоколы и хэши кода сохранены до расчёта соответствующего эксперимента. Во втором эксперименте явно записано, что его реализация следует после просмотра первой серии. Поздняя история 2024+ уже использовалась ранее и не объявляется независимой контрольной выборкой. Месячные интервалы учитывают совместные движения валют, но не исправляют весь прежний исследовательский перебор.
- Контроли: возврат на два часа раньше/позже London, сделки в японские банковские праздники, индексный сигнал в предпоследний британский банковский день. Общего устойчивого преимущества после расходов они не выявили. У контроля с индексами до последнего дня EV разработки +0,49, поздний −1,47 б.п.; это не подтверждает специфичность month-end эффекта.
- Пройдено **230 unit-тестов**, из них 11 новых проверяют DST, банковский календарь, обе стороны издержек, долларовую конвертацию и отсутствие использования будущего закрытия индекса. Оба протокола воспроизводимы из сохранённых входных данных.

## Что из обзора ещё заслуживает отдельного исследования

**Carry + переполнение позиций + завершение разгрузки.** По AQR/Brunnermeier–Nagel–Pedersen риск валютного carry связан с позиционированием и хвостовыми распродажами. Новый тест должен объединять исторические форвардные пункты или реализуемый swap, COT и нормализацию волатильности. Одного большого COT или падения цены недостаточно. COT следует привязывать к времени публикации, а не вторнику, на который рассчитаны позиции. Этих согласованных данных пока нет в новом тесте. [AQR: Carry Trades and Currency Crashes](https://www.aqr.com/Insights/Research/Working-Paper/Carry-Trades-and-Currency-Crashes).

**Недореакция на новость × накопленная прибыль/убыток держателей.** Работа Frazzini конкретизирует disposition effect на акциях: реакция зависит от состояния позиций инвесторов. Для проверки нужны earnings/surprise с датой публикации и оценка стоимости приобретения держателей. Нельзя заменить их свечой и tick-volume. Эта идея сильнее связывает психологию с измерениями, но перенос на FX отдельно не доказан. [AQR: Disposition Effect](https://www.aqr.com/insights/research/journal-article/the-disposition-effect-and-the-underreaction-to-news).

**Асимметрия доходностей.** ReSolve рассматривает long отрицательная / short положительная skewness на фьючерсах; Man обсуждает большую ошибку оценки асимметрии. Это отдельный сигнал для длительной диверсифицированной истории, но плохая основа для обещания спокойного удвоения маленького депозита: редкие убытки существенны. В текущие 13 тестов эта идея не включена. [ReSolve](https://investresolve.com/skewness-premium-in-managed-futures-a-practitioners-guide/), [Man](https://www.man.com/insights/skewness).

Разумное следующее улучшение — добавить **идентифицируемые потоки и позиционирование** либо качественные новости с историческим временем доступности. Простое увеличение плеча или поиск лучшей минуты на этой истории не устраняет провал проверки. Открытые статьи фондов раскрывают исследовательские механизмы, но не доказывают, что мы воспроизвели их текущие работающие системы.

## Артефакты

- [Календарный протокол](D:/Парный_трейдинг/TimePatern/research/institutional_flow_2026-09-08/protocol.json), [полные метрики](D:/Парный_трейдинг/TimePatern/research/institutional_flow_2026-09-08/summary.csv), [тест bid/ask](D:/Парный_трейдинг/TimePatern/research/institutional_flow_2026-09-08/tick_summary.csv).
- [Протокол с индексами](D:/Парный_трейдинг/TimePatern/research/equity_hedge_flow_2026-09-08/protocol.json), [результаты](D:/Парный_трейдинг/TimePatern/research/equity_hedge_flow_2026-09-08/summary.csv).
- [Обзор исследований управляющих](D:/Парный_трейдинг/TimePatern/research/fund_sources_2026-09-07.md), [поведенческие и микроструктурные источники](D:/Парный_трейдинг/TimePatern/research/behavioral_sources_2026-09-07.md).
- [Ограничения прежнего движка](D:/Парный_трейдинг/TimePatern/research/novelty_and_engine_audit_2026-09-08.md). Новый эксперимент использует отдельную модель исполнения и не меняет замороженные старые результаты.

Цель $1 000 → $2 000 за год в этих экспериментах не достигнута. Торговые заявки не отправлялись.
'''
    (ROOT/'reports/institutional_flows_2026-09-08.md').write_text(text,encoding='utf-8')
    print('REPORT_AND_CHARTS_COMPLETE')


if __name__=='__main__':main()
