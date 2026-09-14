"""Render frozen portfolio outputs; never change candidate selection or execution."""
from __future__ import annotations
import csv,json,math,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import ev_execution_engine as eng,ev_execution_study as study

OUT=study.OUT
REPORT=Path('reports/ev_execution_2026-09-06.md')
ASSETS=Path('reports/ev_execution_2026-09-06')
NAMES={1:'Объём ≥ медианы',2:'Обычная волатильность',3:'Тело свечи ≤ 2,5 ATR',4:'Базовый вариант'}
COLORS={1:'#087d8a',2:'#7562c7',3:'#cd702a',4:'#788797'}


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def numbers(rows,field):return np.asarray([float(r[field]) for r in rows])
def dates(rows):return [datetime.fromtimestamp(float(r['time_ms'])/1000,timezone.utc) for r in rows]
def usd(x):return f'{x:+,.2f} $'.replace(',',' ')
def link(path,label):return f'[{label}]({path.resolve().as_posix()})'
def image_link(path):return f'![График модельного счёта]({path.resolve().as_posix()})'


def style(ax,ylabel):
    ax.set_facecolor('white')
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#d5dce2')
    ax.grid(axis='y',color='#e8edf1',linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',colors='#536778',length=0,pad=8)
    ax.set_ylabel(ylabel,color='#536778',labelpad=12)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))


def save(fig,name):
    path=ASSETS/(name+'.png')
    fig.savefig(path,dpi=150,facecolor=fig.get_facecolor())
    fig.savefig(ASSETS/(name+'.svg'),facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def premium_curve(curve,trades,bps=10.):
    # Postcheck sensitivity: same accepted trades/lots, extra fee at entry.
    # This is deliberately NOT a claimed historical spread reconstruction.
    times=numbers(curve,'time_ms');fees=np.zeros(len(times))
    for t in trades:
        idx=int(np.searchsorted(times,float(t['entry_ms'])))
        fee=float(t['units'])*eng.notional_per_unit(t['symbol'],float(t['entry_price']))*bps/10000
        fees[idx]+=fee
    return numbers(curve,'equity_usd')-np.cumsum(fees),float(fees.sum())


def main():
    ASSETS.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':14,'axes.titleweight':'bold','svg.fonttype':'none','text.parse_math':False})
    summaries=json.loads((OUT/'portfolios.json').read_text(encoding='utf-8'))
    summary={r['artifact']:r for r in summaries}
    curves={k:read_csv(OUT/(k+'_equity.csv')) for k in summary}
    trades={k:read_csv(OUT/(k+'_trades.csv')) for k in summary}
    diagnostics=[];annual=[];pair_rows=[]
    for key,s in summary.items():
        c=curves[key];t=trades[key];pnl=numbers(t,'pnl_usd')
        assert abs(float(c[-1]['equity_usd'])-s['ending_equity'])<1e-7
        assert abs(pnl.sum()-s['net_profit'])<1e-7
        assert len(t)==s['trades'] and all(int(float(x['positions']))==0 for x in c[-1:])
        assert abs(max(numbers(c,'drawdown_pct'))-s['max_marked_dd_pct'])<1e-9
        assert all(abs(float(x['lots'])*100000-float(x['units']))<1e-8 for x in t)
        eq10,fee=premium_curve(c,t)
        trim=max(1,math.ceil(len(t)*.05))
        diagnostics.append({'artifact':key,'variant':s['variant'],'extra_10bps_cost_usd':fee,
                            'profit_after_extra10bps':float(eq10[-1]-10000),
                            'break_even_extra_bps':s['net_profit']/fee*10 if fee else None,
                            'removed_winners':trim,'profit_without_top5pct_fixed_lots':float(np.sort(pnl)[:-trim].sum()),
                            'cagr_pct':((s['ending_equity']/10000)**(365.25/((float(c[-1]['time_ms'])-float(c[0]['time_ms']))/eng.DAY))-1)*100})
        years={}
        for row in c:years[datetime.fromtimestamp(float(row['time_ms'])/1000,timezone.utc).year]=float(row['equity_usd'])
        previous=10000.
        for year,value in years.items():
            annual.append({'artifact':key,'year':year,'pnl_usd':value-previous,'return_pct':(value/previous-1)*100})
            previous=value
        for symbol in eng.SYMBOLS:
            ts=[x for x in t if x['symbol']==symbol]
            pair_rows.append({'artifact':key,'symbol':symbol,'trades':len(ts),'pnl_usd':sum(float(x['pnl_usd']) for x in ts)})
    for filename,rows in [('money_diagnostics.csv',diagnostics),('yearly_money.csv',annual),('pair_money.csv',pair_rows)]:
        with (OUT/filename).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    checks={x['artifact']:x for x in diagnostics}

    fig,(ax,dd)=plt.subplots(2,1,figsize=(13.6,8.7),sharex=True,gridspec_kw={'height_ratios':[2.3,1]},facecolor='#f7f9fb')
    fig.subplots_adjust(left=.09,right=.96,top=.81,bottom=.16,hspace=.15)
    fig.text(.09,.943,'Что было бы со счётом $10 000',fontsize=23,weight='bold',color='#142a3c')
    fig.text(.09,.898,'01.01.2024–26.08.2026  ·  риск 0,5% на сделку  ·  шесть валютных пар',fontsize=12,color='#536778')
    for i in (4,2,3,1):
        s=summary[f'candidate_{i}'];c=curves[f'candidate_{i}'];x=dates(c)
        ax.plot(x,numbers(c,'equity_usd'),color=COLORS[i],lw=1.5 if i!=1 else 2.,label=f"{NAMES[i]}  |  {s['net_profit']:+.0f} $")
        dd.plot(x,-numbers(c,'drawdown_pct'),color=COLORS[i],lw=1.2)
    ax.axhline(10000,color='#b5c0ca',ls='--',lw=1)
    style(ax,'Стоимость счёта, $');style(dd,'Просадка, %')
    ax.set_xlim(dates(curves['candidate_1'])[0],dates(curves['candidate_1'])[-1])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:,.0f}'.replace(',',' ')))
    ax.legend(loc='upper left',bbox_to_anchor=(0,1.105),ncol=2,frameon=False,fontsize=10)
    dd.set_ylim(bottom=-5.1,top=.3)
    fig.text(.09,.078,'Включён открытый P&L; оценка по H1. Расходы: спред, комиссия, проскальзывание и резерв переноса.',fontsize=10,color='#536778')
    fig.text(.09,.042,'Исследованная история. Независимого подтверждения нет; это расчёт модели, а не фактическая торговля.',fontsize=10,color='#875a32')
    main_plot=save(fig,'profit_comparison')

    detail_plots={}
    for i in range(1,5):
        key=f'candidate_{i}';s=summary[key];ss=summary[key+'_stress'];c=curves[key];cs=curves[key+'_stress']
        x=dates(c);eq10,_=premium_curve(c,trades[key])
        fig,(ax,dd)=plt.subplots(2,1,figsize=(13.6,8.3),sharex=True,gridspec_kw={'height_ratios':[2.25,1]},facecolor='#f7f9fb')
        fig.subplots_adjust(left=.09,right=.96,top=.79,bottom=.19,hspace=.15)
        fig.text(.09,.944,NAMES[i],fontsize=23,weight='bold',color='#142a3c')
        fig.text(.09,.893,f"Прибыль {usd(s['net_profit'])}   ·   EV {usd(s['ev_usd'])} / сделку   ·   {s['trades']} сделок   ·   просадка {s['max_marked_dd_pct']:.2f}%",fontsize=12,color='#536778')
        ax.plot(x,numbers(c,'equity_usd'),color=COLORS[i],lw=1.8,label='Счёт с открытым P&L')
        ax.plot(x,numbers(c,'balance_usd'),color='#a7b5c0',lw=1.,label='Закрытые сделки')
        ax.plot(dates(cs),numbers(cs,'equity_usd'),color='#b14865',lw=1.5,label=f"Повышенные расходы: {ss['net_profit']:+.0f} $")
        ax.plot(x,eq10,color='#c8902e',lw=1.2,ls='--',label=f"Доп. 10 б.п. на вход: {eq10[-1]-10000:+.0f} $")
        ax.axhline(10000,color='#b5c0ca',ls=':',lw=1)
        dd.fill_between(x,-numbers(c,'drawdown_pct'),0,color=COLORS[i],alpha=.15)
        dd.plot(x,-numbers(c,'drawdown_pct'),color=COLORS[i],lw=1.2)
        dd.plot(dates(cs),-numbers(cs,'drawdown_pct'),color='#b14865',lw=1.1)
        style(ax,'Стоимость счёта, $');style(dd,'Просадка, %')
        ax.set_xlim(x[0],x[-1])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:,.0f}'.replace(',',' ')))
        ax.legend(loc='upper left',bbox_to_anchor=(0,1.135),ncol=2,frameon=False,fontsize=10)
        fig.text(.09,.113,'Повышенные расходы: трение ×2 и резерв переноса 10% годовых от номинала вместо 3%.',fontsize=10,color='#536778')
        fig.text(.09,.078,'Дополнительные 10 б.п. — отдельный сценарий широкого спреда, с теми же сделками и лотами.',fontsize=10,color='#536778')
        fig.text(.09,.043,'01.01.2024–26.08.2026 · Модель H1, исследованная история; будущая доходность не подтверждена.',fontsize=10,color='#875a32')
        detail_plots[i]=save(fig,f'candidate_{i}')

    metrics=read_csv(OUT/'selected_metrics.csv')
    ticks=json.loads((OUT/'tick_summary.json').read_text(encoding='utf-8'))['rows']
    waves=json.loads((OUT/'wave_progress.json').read_text(encoding='utf-8'))
    lines=['# Кандидаты по EV и модельная прибыльность — 06.09.2026','',
           'Улучшение на истории найдено после трёх раундов, 39 конфигураций. Лидер по заранее установленному критерию — продолжение большого дневного импульса с фильтром объёма, стопом 1 ATR и целью 3 ATR. На счёте $10 000 модель дала +$312,74 против +$42,17 у базового варианта. Это умеренный результат за 2,65 года: статистически подтверждённого преимущества пока нет.','',
           image_link(main_plot),'',
           '## Если бы торговать с 1 января 2024 года','',
           'Окончание расчёта — 27.08.2026 00:00, то есть данные до 26 августа включительно. Все столбцы ниже относятся к одному и тому же начальному капиталу $10 000. EV в долларах — средняя прибыль фактически допущенных моделью сделок, после расходов.','',
           '| Вариант | Прибыль | Доходность | EV / сделку | Сделок | Макс. просадка H1 | Повышенные расходы: прибыль |','|---|---:|---:|---:|---:|---:|---:|']
    for i in (1,3,2,4):
        s=summary[f'candidate_{i}'];ss=summary[f'candidate_{i}_stress']
        lines.append(f"| {NAMES[i]} | {usd(s['net_profit'])} | {s['return_pct']:.2f}% | {usd(s['ev_usd'])} | {s['trades']} | {s['max_marked_dd_pct']:.2f}% | {usd(ss['net_profit'])} |")
    lines+=['','Первый вариант — лидер отбора на 2011–2023 годах. Третий вариант по этому отбору (ограничение тела свечи) показал меньшую просадку на 2024–2026 годах; это наблюдение, а не основание переобъявлять его независимым победителем. Все три кандидата родственны и часто торгуют одни и те же движения; складывать их результаты как независимые стратегии нельзя.','',
            '## Что именно торгуется','',
            'EURUSD, GBPUSD, USDJPY, USDCHF, AUDUSD, NZDUSD. После закрытия дневной свечи открывается позиция в её направлении на первом следующем доступном H1 открытии по временной шкале архива.','',
            '- Тело дневной свечи ≥1,5 ATR; диапазон ≥0,75 ATR; тело ≥25% диапазона.',
            '- Тень по направлению сделки ≤20% диапазона. Закрытие в верхних 20% предыдущего 100-дневного диапазона для покупки, в нижних 20% для продажи, либо за его пределами.',
            '- ATR — средний true range предыдущих 20 дневных свечей. Стоп находится на расстоянии 1 ATR от опорной цены входа, цель — 3 ATR. Если они не достигнуты, выход после 48 наблюдаемых H1 свечей; выходные могут удлинить календарное удержание.',
            '- Вариант «Объём»: объём сигнальной свечи ≥медианы предыдущих 20 свечей. Это tick volume из архива, не централизованный биржевой объём.',
            '- Вариант «Тело ≤2,5 ATR»: добавляется верхняя граница тела 2,5 ATR, без фильтра объёма.',
            '- Вариант «Обычная волатильность»: ATR20 / ATR100 ≤1,2, без остальных дополнительных фильтров.',
            '- Базовый вариант: тот же исходный импульс и стоп 1 ATR, выход через 48 H1, без цели и без дополнительного фильтра. Это сопоставимая база новой модели исполнения; её нельзя напрямую сравнивать со старыми тестами без стопа и портфельных ограничений.','',
            'Размер позиции: риск 0,5% текущей стоимости счёта до первоначального стопа с учётом базовых транзакционных расходов, округление вниз до 0,01 лота. Не более четырёх позиций, одной на пару; суммарный начальный риск ≤2%, направленный риск USD ≤1%, номинал ≤10 капиталов. Направленный риск USD — ограничивающий показатель, не гарантия защиты от корреляции. При одновременных сигналах используется алфавитный порядок пар, который не оптимизировался. Гэп и рост расходов могут увеличить фактический убыток сверх планового риска.','',
            'Расходы базового расчёта: зафиксированный снимок спреда, 0,2 б.п. проскальзывания и $7 на полный оборот лота 100 000 единиц базовой валюты. Дополнительно списывается резерв переноса 3% годовых от входного номинала за календарное время удержания. Это допущение, а не восстановленные исторические свопы. Стресс удваивает транзакционные расходы и поднимает резерв до 10%. Реальные ставки свопа зависят от инструмента и направления; [описание брокера](https://www.icmarkets.com.au/en/trading-pricing/swap-rates).','',
            'Стоимость счёта включает открытый P&L по H1. Линия закрытых сделок отражает результат после их завершения. Внутричасовая просадка может быть глубже показанной; это не тиковой портфель. При одновременном касании стопа и цели на H1 принят стоп, гэп через стоп исполняется по худшему открытию.','',
            '## Как улучшился результат при повторных попытках','',
            'План трёх раундов и метод отбора сохранены до запуска. Ранжирование использует минимальный средний EV после стресс-расходов среди Train 2011–2017, Validation 2018–2020 и Calibration 2021–2023; пороги количества сделок 30 / 12 / 12. Дополнительная экономическая проверка требует положительного EV при исключении любой одной пары. Win rate не служил критерием выбора.','',
            '| Раунд | Что проверялось | Всего вариантов | Худший EV среди трёх периодов |','|---|---|---:|---:|',
            '| База | Исходный импульс, обычный вход | — | +0,0626 R |']
    descriptions={1:'Четыре семейства × четыре способа входа; лидер — подтверждение H1',2:'Стоп, время выхода, цель и трейлинг; лидер — цель 3 ATR',3:'Семь отдельных фильтров; лидер — объём не ниже медианы'}
    for w in waves:lines.append(f"| {w['wave']} | {descriptions[w['wave']]} | {w['tested_so_far']} | {w['floor_stress_r']:+.4f} R |")
    lines+=['','R — запланированный первоначальный риск в USD. Проверялись исходный импульс, его короткая сторона, покупка отката и покупка внутреннего бара. Новые семейства не вытеснили импульс по принятому критерию. Все неудачные варианты оставлены в журнале.','',
            'Кандидаты зафиксированы до расчёта периода 2024–2026 в этом запуске. Однако эта история уже использовалась в прошлых исследованиях проекта, поэтому она не является новым независимым тестом. Данные с 27.08.2026 в этот поиск не включались. Повторный поиск до появления красивого результата увеличивает риск подгонки; [исследование авторов о переобучении бэктестов](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf).','',
            '## Проверка на доступных bid/ask-тиках','',
            'Проверена только доступная часть архива за январь–август 2026 года. Вход покупок по ask, продаж по bid; выход по исполнимой стороне, стоп/цель на фиксированных опорных уровнях. Комиссия, проскальзывание и резерв переноса сохранены. Нужны тики у границ сделки и в каждом ожидаемом H1 интервале. Пропуски помечены как недоступные, а не как успешные сделки.','',
            '| Вариант | Проверено / всех сигналов позднего периода | EV тех же сделок: модель | EV по тикам | Средний спред входа |','|---|---:|---:|---:|---:|']
    for i,r in enumerate(ticks,1):lines.append(f"| {NAMES[i]} | {r['checked']} / {r['oldtest_n']} | {r['matched_model_mean_r']:+.3f} R | {r['tick_mean_r']:+.3f} R | {r['mean_entry_spread_bps']:.2f} б.п. |")
    lines+=['','Тик-проверка выполнялась по сигналам до портфельных ограничений; её количество сделок отличается от денежного портфеля. Сделки разных вариантов пересекаются. Маленькая доступная выборка не подтверждает всю кривую и не восстанавливает исторические расходы 2024–2025 годов. У лидера EV проверенных сделок снизился примерно на 0,088 R из-за отличий исполнения; вход на границе суток остаётся слабым местом.','',
            '## Сколько стоит ошибка в расходах','',
            'После тик-проверки добавлен отдельный диагностический сценарий: ещё 10 б.п. (0,10%) входного номинала на каждую допущенную сделку поверх базовых расходов. Сделки и лоты оставлены прежними; это чувствительность расчёта, а не повторная оптимизация и не реконструкция реального спреда. Столбец «порог» показывает, сколько дополнительных б.п. на каждую сделку обнулит суммарную прибыль при тех же лотах.','',
            '| Вариант | Прибыль с дополнительными 10 б.п. | Порог обнуления прибыли | Прибыль без лучших 5% сделок |','|---|---:|---:|---:|']
    for i in (1,3,2,4):
        d=checks[f'candidate_{i}']
        lines.append(f"| {NAMES[i]} | {usd(d['profit_after_extra10bps'])} | {d['break_even_extra_bps']:.2f} б.п. | {usd(d['profit_without_top5pct_fixed_lots'])} ({d['removed_winners']} удалены) |")
    lines+=['','Если совместить повышенные расходы и дополнительные 10 б.п., прибыль лидера становится −$25,88, а варианта с ограничением тела −$10,13. Это показывает, что запаса на ухудшение исполнения немного.','',
            'Удаление лучших сделок — диагностическое изменение списка при тех же лотах, без повторного подбора или пересчёта размера последующих позиций. Для трендовой системы зависимость от крупных выигрышей естественна, но при малом числе сделок затрудняет доказательство положительного EV.','',
            '## Что остаётся неопределённым','',
            '| Вариант | Сигналов 2024–2026 до лимитов | EV после стресс-расходов | 95% интервал EV |','|---|---:|---:|---:|']
    for i in range(1,5):
        row=next(r for r in metrics if r['variant']==summary[f'candidate_{i}']['variant'] and r['period']=='OldTest')
        lines.append(f"| {NAMES[i]} | {row['n']} | {float(row['stress_ev_r']):+.3f} R | [{float(row['stress_ci_low']):+.3f}; {float(row['stress_ci_high']):+.3f}] R |")
    lines+=['','Все интервалы включают ноль. Они рассчитаны 4 000 перевыборками календарных месяцев с сохранением общих месяцев у пар. Это описательные интервалы для изученной истории. У лидера условная поправка maxT по 39 конфигурациям на данных разработки даёт p≈0,122; она не моделирует полностью адаптивный путь поиска и предыдущие исследования, поэтому не служит подтверждением стратегии.','',
            'Лидер приносит около 1,17% годовых в этой модели, поэтому увеличение плеча не решает вопрос качества: оно увеличивает и просадку. Следующее содержательное улучшение — зафиксировать текущие правила и собирать новые сигналы вместе с фактическим bid/ask, чтобы проверить ограничение стоимости исполнения. Изменение времени входа или фильтра спреда требует отдельного теста; положительный эффект заранее не доказан. Запущенной торговли или фонового мониторинга в этой работе нет.','',
            '## По годам: изменение стоимости счёта','',
            '| Вариант | 2024 | 2025 | 2026 до 26 августа |','|---|---:|---:|---:|']
    for i in (1,3,2,4):
        vals={r['year']:r['pnl_usd'] for r in annual if r['artifact']==f'candidate_{i}'}
        lines.append('| '+NAMES[i]+' | '+' | '.join(usd(vals[y]) for y in (2024,2025,2026))+' |')
    lines+=['','## Отдельные графики','']
    for i in (1,3,2,4):lines += [f'### {NAMES[i]}','',image_link(detail_plots[i]),'']
    lines+=['## Файлы и воспроизводимость','',
            '- '+link(OUT/'protocol.json','Зафиксированный протокол')+'; '+link(OUT/'selection.json','зафиксированные кандидаты')+'.',
            '- '+link(OUT/'development.csv','Все 39 конфигураций')+'; '+link(OUT/'selected_metrics.csv','EV по периодам')+'.',
            '- '+link(OUT/'tick_check.csv','Проверка каждой сделки по тикам')+'; '+link(OUT/'money_diagnostics.csv','чувствительность прибыли к расходам')+'.',
            '- '+link(OUT/'pair_money.csv','Прибыль по парам')+'; '+link(OUT/'yearly_money.csv','прибыль по годам')+'.']
    for i in range(1,5):lines.append('- '+NAMES[i]+': '+link(OUT/f'candidate_{i}_trades.csv','сделки с лотами и P&L')+', '+link(OUT/f'candidate_{i}_equity.csv','часовая стоимость счёта')+', '+link(ASSETS/f'candidate_{i}.svg','векторный график')+'.')
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest={'status':'complete','selected_candidates_unchanged':True,'portfolio_reconciliation':'8/8 passed',
              'figures':[str(main_plot),*[str(p) for p in detail_plots.values()]],'report':str(REPORT),
              'note':'Extra10bps and winner removal are postcheck diagnostics only, fixed accepted trades/lots.'}
    (OUT/'report_checks.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'report':str(REPORT),'money_checks':diagnostics},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
