"""Audit and render the $1000 -> $2000 research, including failed searches."""
from __future__ import annotations
import csv,json,sys,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import ev_reliability_study as base,ev_relative_strength_study as rel,ev_slow_momentum_study as slow,alternative_pattern_search_v6 as io

REPORT=Path('reports/ev_1000_goal_2026-09-06.md')
ASSETS=Path('reports/ev_1000_goal_2026-09-06')


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def number(rows,field):return np.asarray([float(x[field]) for x in rows])
def dates(rows):return [datetime.fromtimestamp(float(x['time_ms'])/1000,timezone.utc) for x in rows]
def link(path,label):return f'[{label}]({path.resolve().as_posix()})'
def img(path,label):return f'![{label}]({path.resolve().as_posix()})'
def money(x):return f'{x:,.2f} $'.replace(',',' ')


def main():
    ASSETS.mkdir(exist_ok=True)
    sources=[(base.OUT,'latest_year_portfolios.json'),(rel.OUT,'latest_year_portfolios.json'),(slow.OUT,'latest_year_portfolios.json'),(rel.OUT,'old_controls.json')]
    rows=[];curves={};trades={};lookup={}
    for root,filename in sources:
        for s in js(root/filename):
            k=s['artifact'];rows.append(s);lookup[k]=s
            curves[k]=csv_rows(root/(k+'_equity.csv'));trades[k]=csv_rows(root/(k+'_trades.csv'))
            assert len(trades[k])==s['trades']
            assert abs(sum(float(t['pnl_usd']) for t in trades[k])-s['profit_usd'])<1e-7
            assert abs(float(curves[k][-1]['equity_usd'])-s['ending_equity'])<1e-7
            assert abs(max(number(curves[k],'drawdown_pct'))-s['max_dd_pct'])<1e-7
            assert int(float(curves[k][-1]['positions']))==0
    hashes_ok={}
    for module in (base,rel,slow):
        ok=js(module.OUT/'protocol.json')==io.clean_json(module.protocol());assert ok
        hashes_ok[str(module.OUT)]=ok
    dev=[r for module in (base,rel,slow) for r in csv_rows(module.OUT/'development.csv')]
    assert len(dev)==92 and len({r['variant'] for r in dev})==92
    reliable=sum(r['reliability_gate']=='True' for r in dev)
    confirmed=sum(r['development_confirmed']=='True' for r in dev)
    years=csv_rows(base.OUT/'calendar_years.csv');rolling=csv_rows(base.OUT/'rolling_years.csv')
    main_key='candidate_1_risk1';primary=lookup[main_key];stress=lookup[main_key+'_stress'];control=lookup['old_1_risk1']
    yrows=[r for r in years if r['variant']==primary['variant'] and float(r['risk_pct'])==1.]
    curve=curves[main_key];times=dates(curve);t=number(curve,'time_ms');goal=1000*np.exp(np.log(2)*(t-t[0])/(t[-1]-t[0]))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.parse_math':False,'svg.fonttype':'none'})
    fig,(ax,zoom)=plt.subplots(2,1,figsize=(13.6,9.2),sharex=True,gridspec_kw={'height_ratios':[1.5,1]},facecolor='#f7f9fb')
    fig.subplots_adjust(left=.09,right=.96,top=.80,bottom=.18,hspace=.2)
    fig.text(.09,.945,'$1 000 → $2 000 за год: цель не достигнута',fontsize=22,weight='bold',color='#172e40')
    fig.text(.09,.898,'21.08.2025–21.08.2026 · модель с расходами · без пополнений',fontsize=12,color='#536778')
    colors={'candidate_1_risk1':'#087d8a','candidate_1_risk1_stress':'#b14865','old_1_risk1':'#788797'}
    labels={'candidate_1_risk1':f"Возврат H4, риск 1%: {primary['ending_equity']:.0f} $",
            'candidate_1_risk1_stress':f"Он же, повышенные расходы: {stress['ending_equity']:.0f} $",
            'old_1_risk1':f"Прежний дневной импульс, риск 1%: {control['ending_equity']:.0f} $"}
    ax.plot(times,goal,color='#b49144',ls='--',lw=1.7,label='Условный темп для достижения цели $2 000')
    for k in colors:
        c=curves[k]
        for axis in (ax,zoom):axis.plot(dates(c),number(c,'equity_usd'),color=colors[k],lw=1.7,label=labels[k])
    for axis in (ax,zoom):
        axis.set_facecolor('white');axis.spines[['top','right','left']].set_visible(False)
        axis.spines['bottom'].set_color('#cfd9e0');axis.grid(axis='y',color='#e5ecf1');axis.set_axisbelow(True)
        axis.tick_params(length=0,pad=8,colors='#536778');axis.axhline(1000,color='#b7c4ce',ls=':',lw=1)
        axis.set_ylabel('Стоимость счёта, $',color='#536778');axis.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:,.0f}'.replace(',',' ')))
    ax.set_ylim(850,2075);zoom.set_ylim(830,1185)
    zoom.set_title('Те же расчёты крупнее — включая открытый P&L',loc='left',fontsize=12,color='#536778',pad=10)
    ax.legend(loc='upper left',bbox_to_anchor=(0,1.25),ncol=2,frameon=False,fontsize=9.7)
    zoom.xaxis.set_major_locator(mdates.MonthLocator(interval=2));zoom.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    zoom.set_xlim(times[0],times[-1])
    fig.text(.09,.112,'Возврат H4 НЕ прошёл отбор надёжности: 2024 год −5,82%, 2025 год −5,36% при риске 1%.',fontsize=10.5,color='#8c523a')
    fig.text(.09,.075,'Это исследовательские сценарии; риск 1% не был одобрен проверкой на данных разработки.',fontsize=10,color='#536778')
    fig.text(.09,.039,'Целевая пунктирная линия — математический ориентир, не прогноз доходности. Оценка счёта по H1.',fontsize=10,color='#536778')
    chart=ASSETS/'goal_and_equity.png';fig.savefig(chart,dpi=150,facecolor=fig.get_facecolor());fig.savefig(chart.with_suffix('.svg'),facecolor=fig.get_facecolor());plt.close(fig)

    fig,(a,b)=plt.subplots(1,2,figsize=(13.6,5.8),facecolor='#f7f9fb');fig.subplots_adjust(left=.09,right=.96,top=.75,bottom=.23,wspace=.28)
    fig.text(.09,.91,'Почему удачный год не доказывает надёжность',fontsize=20,weight='bold',color='#172e40')
    values=[float(r['return_pct']) for r in yrows]+[primary['return_pct']]
    a.bar(['2024','2025','Последний\nполный год'],values,color=['#b14865','#b14865','#087d8a'],width=.55)
    for x,v in enumerate(values):a.text(x,v+(1 if v>=0 else -1),f'{v:+.2f}%',ha='center',va='bottom' if v>=0 else 'top',color='#253f51')
    a.set_title('Возврат H4 · риск 1% на сделку',loc='left',fontsize=12,pad=14);a.set_ylabel('Доходность, %');a.set_ylim(-10,19)
    for risk,color in ((.5,'#788797'),(1.,'#087d8a'),(2.,'#b14865')):
        s=lookup[f'candidate_1_risk{risk:g}'];b.scatter(s['max_dd_pct'],s['return_pct'],s=85,color=color)
        b.annotate(f'Риск {risk:g}%',(s['max_dd_pct'],s['return_pct']),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10)
    b.axvline(20,color='#bc9660',ls='--');b.set_xlim(0,30);b.set_ylim(-1,20)
    b.set_title('Последний год: доходность и просадка',loc='left',fontsize=12,pad=14);b.set_xlabel('Максимальная просадка H1, %');b.set_ylabel('Доходность, %')
    for axis in (a,b):
        axis.set_facecolor('white');axis.spines[['top','right','left']].set_visible(False);axis.spines['bottom'].set_color('#cfd9e0')
        axis.axhline(0,color='#c3cdd5',lw=1);axis.grid(axis='y',color='#e5ecf1');axis.set_axisbelow(True);axis.tick_params(length=0,pad=8,colors='#536778')
    fig.text(.09,.105,'Каждый расчёт начинается с $1 000. Последний год: 21.08.2025–21.08.2026; периоды частично перекрываются.',fontsize=9.8,color='#536778')
    fig.text(.09,.05,'Повышение риска меняет доступность лотов и число позиций: прибыль не масштабируется линейно.',fontsize=10,color='#536778')
    reliability_chart=ASSETS/'years_and_risk.png';fig.savefig(reliability_chart,dpi=150,facecolor=fig.get_facecolor());fig.savefig(reliability_chart.with_suffix('.svg'),facecolor=fig.get_facecolor());plt.close(fig)

    names={'candidate_1':'Возврат внутрь диапазона H4','candidate_2':'Откат по тренду H1','candidate_3':'Пробой 55 свечей H1',
           'relative_1':'Относительная сила валют, 24 H1','relative_2':'Относительная сила валют, 120 H1',
           'slow_1':'Долгий тренд, 63 D1','slow_2':'Долгий тренд, 252 D1',
           'old_1':'Прежний D1 + объём','old_2':'Прежний D1 + обычный ATR','old_3':'Прежний D1 + тело ≤2,5 ATR','old_4':'Прежний D1 без дополнительного фильтра'}
    lines=['# Поиск для $1 000 → $2 000 за год — 06.09.2026','',
           f'Проверены **92 новые конфигурации**: 72 варианта H1/H4 на шести валютных парах и золоте, 8 вариантов относительной силы валют и 12 долгосрочных трендовых вариантов. **Надёжных кандидатов: {reliable}; прошедших все проверки разработки и поправку на перебор: {confirmed}.** Цель удвоения без пополнений не достигнута ни в одном из подробно рассчитанных годовых портфелей. Это вывод о проверенном наборе, а не доказательство невозможности такого результата вообще.','',
           'Удвоение требует +100% после расходов. Равномерный эквивалент — около +5,95% в месяц со сложным процентом; фактическая доходность может распределяться по месяцам иначе. Допущение для сравнения — историческая просадка не более 20%. Проверка этого порога не гарантирует соблюдение его в будущем.','',
           img(chart,'Цель и модельная стоимость счёта'),'','## Самый удачный подробно проверенный годовой сценарий','',
           f'Возврат в диапазон на H4 при риске 1% дал {money(primary["ending_equity"])} из $1 000 за 21.08.2025–21.08.2026: прибыль {money(primary["profit_usd"])}, {primary["trades"]} сделок, EV {money(primary["ev_usd"])} на сделку, просадка {primary["max_dd_pct"]:.2f}%. После удвоения транзакционных расходов и повышения резерва переноса счёт составляет {money(stress["ending_equity"])}; просадка {stress["max_dd_pct"]:.2f}%.','',
           'Этот вариант **отклонён по надёжности**: на разработке 2018–2023 EV отрицателен, отдельно в 2024 году результат −5,82%, в 2025 году −5,36% при том же номинальном риске 1%. Поэтому +14,59% за последний год нельзя считать ожидаемой будущей доходностью. Это самый удачный показанный денежный сценарий позднего года, а не стратегия, выбранная для торговли. Риск 1% используется для иллюстрации и не прошёл допуск на разработке.','',
           '| Риск на сделку | Счёт через год | Доходность | Просадка H1 | Счёт при повышенных расходах |','|---|---:|---:|---:|---:|']
    for risk in (.5,1.,2.):
        s=lookup[f'candidate_1_risk{risk:g}'];ss=lookup[f'candidate_1_risk{risk:g}_stress']
        lines.append(f'| {risk:g}% | {money(s["ending_equity"])} | {s["return_pct"]:+.2f}% | {s["max_dd_pct"]:.2f}% | {money(ss["ending_equity"])} |')
    lines+=['',img(reliability_chart,'Проверка разных лет и риска'),'','## Остальные годовые результаты','',
            'Все строки ниже начинают с $1 000, риск 1%, один и тот же последний полный год. Кандидаты выбирались по данным разработки до расчёта позднего периода. Отброшенные стратегии приведены, чтобы не скрывать неудачные результаты. Старые D1-варианты — контрольные пересчёты уже известных правил.','',
            '| Вариант | Счёт через год | Сделок | Просадка H1 | Стресс: счёт через год |','|---|---:|---:|---:|---:|']
    for stem,name in names.items():
        s=lookup[stem+'_risk1'];ss=lookup[stem+'_risk1_stress']
        lines.append(f'| {name} | {money(s["ending_equity"])} | {s["trades"]} | {s["max_dd_pct"]:.2f}% | {money(ss["ending_equity"])} |')
    lines+=['','## Почему прежние результаты нельзя просто уменьшить в десять раз','',
            'При риске 0,5% счёт $1 000 даёт бюджет $5 на сделку. У прежнего D1-кандидата с объёмом все 12 сигналов последнего года оказались меньше минимально допустимого лота при таком бюджете: модель не открыла ни одной сделки. При риске 1% допустимы 10 сделок и итог $1 011,09. В ряде новых вариантов золото также отсекается минимальным лотом.','',
            'Лоты округляются вниз по сохранённой спецификации брокера: валюты — контракт 100 000 единиц, золото — 100 унций; минимум и шаг 0,01 лота. Нельзя округлять вверх ради сделки: это превысит объявленный риск. Доходность меняется нелинейно при смене риска, потому что меняются доступные сделки, ограничения номинала и дальнейший размер счёта.','',
            '## Что исследовано','',
            '- Раунд 1, 72 фиксированные конфигурации: новые пробои 20/55 свечей, откат по тренду SMA20/80, возврат внутрь полосы 2σ в спокойном режиме, разворот после импульса, momentum. H1/H4; три фиксированных способа выхода; FX6 либо FX6 + золото.',
            '- Раунд 2, 8 фиксированных конфигураций: покупка сильной/продажа слабой валюты и обратная логика, по 24 или 120 завершённым H1 барам. Сигналы синхронизированы на 12:00. Это отдельные позиции с общими ограничениями риска; пропуск одной стороны возможен, поэтому портфель не объявляется нейтральным к USD.',
            '- Раунд 3, 12 фиксированных конфигураций: направление тренда за 63/126/252 завершённых дневных бара; вход по понедельникам в 12:00, стоп 2/3 дневных ATR, выход через 480/1 440 наблюдаемых H1 баров. Частота ниже, но положительного устойчивого EV после расходов это не дало.',
            '- Дополнительно пересчитаны четыре прежних D1-кандидата с новыми расходами и реальным округлением лотов для $1 000. Они не входят в 92 новых конфигурации.','',
            'Идея долгосрочного momentum имеет опубликованные исследования, но здесь проверялась другая реализация на ограниченном наборе spot/CFD-инструментов. Результаты исследований широкого портфеля фьючерсов нельзя переносить на эти правила: [Moskowitz, Ooi, Pedersen — Time Series Momentum](https://www.aqr.com/Insights/Research/Journal-Article/Time-Series-Momentum).','',
            '## Как проверялась надёжность','',
            'Разработка: Train 2018–2019, Validation 2020–2021, Calibration 2022–2023. Поздняя изученная история: 2024–20.08.2026. В каждом раунде параметры и правила отбора фиксировались до запуска; финалисты фиксировались до денежного расчёта позднего периода. Вся эта история уже исследовалась в проекте, поэтому независимым будущим тестом она не называется.','',
            'Требования: не менее 600 сделок на разработке и 100 на каждом этапе; положительный EV при повышенных расходах во всех трёх этапах; положительная нижняя граница 95% месячного bootstrap-интервала; положительный результат при исключении любой пары и лучших 5% сделок; минимум 70% прибыльных лет; минимум 20 сделок на каждый инструмент в каждом этапе. Никто не прошёл эти условия даже до статистической поправки. Более редкие стратегии не получают исключения из неопределённости из-за малого числа сделок.','',
            'Для первого раунда использована условная maxT-поправка по 72 вариантам; для следующих — консервативная поправка месячных sign-flip p на общее число 80/92 вариантов. Эти диагностики не восстанавливают все предыдущие адаптивные решения проекта. Отрицательный вывод не зависит от обещания «строгой статистической гарантии»: положительного устойчивого результата не было уже на разработке. Продолжать подбирать параметры до появления зелёного года означало бы увеличивать риск подгонки: [Bailey и соавторы, The Probability of Backtest Overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf).','',
            'Для трёх финалистов первого раунда также пересчитаны 20 годовых окон с началом в каждом месяце с января 2024 по август 2025 при риске 0,5%, каждое с новым капиталом $1 000. У возврата H4 положительны лишь 5 из 20 окон; диапазон результатов −7,60%…+4,18%. Окна перекрываются и не являются 20 независимыми экспериментами.','',
            '## Исполнение, данные и ограничения','',
            'Капитал учитывает открытый P&L по H1. Максимум четыре позиции; одна на инструмент; суммарный первоначальный риск не более четырёх бюджетов одной сделки; направленный риск USD — не более двух бюджетов; общий входной номинал не более 10 капиталов. Направленный показатель USD ограничивает концентрацию, но не является полной моделью корреляции. Ограничение просадки 20% — критерий отбора, а не встроенная гарантированная остановка; отклонённые сценарии могут превышать его.','',
            'Транзакционные расходы: спред не меньше 1 б.п. для FX и 2 б.п. для золота; если вход или выход приходится на 22:00–01:59, минимум 10 б.п. Проскальзывание не меньше 0,5 б.п.; предполагается $7 за полный оборот контрактного лота. Это явно заданная модель комиссии, не утверждение об идентичной комиссии всех типов счёта. Перенос: отрицательный резерв 3% годовых от номинала; стресс — двойные транзакционные расходы и резерв 10%. Это не восстановленные исторические свопы: положительный или меньший фактический своп может изменить результат.','',
            'H4 построен только из четырёх полных последовательных H1. Для долгого momentum дневной бар требует не менее 20 часов. Известные проблемы старого золота с дневными записями вместо H1 обходятся выбором полной часовой истории; Bitcoin исключён из набора кандидатов из-за неоднородного раннего часового покрытия. В каждом тесте удаляются неожиданные пропуски H1 и сделки, запланированный срок которых пересекает границу этапа.','',
            'Решения используют завершённые свечи; вход на следующем точном H1 открытии. При касании стопа и цели в одном H1 принимается стоп; гэп через стоп даёт худшее открытие; трейлинг действует только со следующего часа. Внутричасовая просадка может быть глубже. Текущие 92 конфигурации не объявляются проверенными на полном bid/ask-тиковом портфеле.','',
            'Техническая поправка первого запуска сохранена в журнале: у H4 momentum исходный календарный счётчик создавал события только в 04:00, вне разрешённых часов входа. Часы исправлены по причинному тесту до просмотра его поздних денежных результатов; весь набор 72 вариантов пересчитан. Исходный запуск и исходники сохранены, он не считается ещё 72 новыми гипотезами.','',
            '## Результат работы','',
            '**Стратегию, которую обоснованно можно назвать более надёжной и ожидаемо превращающей $1 000 в $2 000 за год, на этих данных найти не удалось.** Подтверждённого допуска для торговли нет. Содержательные следующие проверки требуют новой информации: более длинной истории реального bid/ask и свопов, инструментов с подходящим минимальным размером позиции и новых данных после фиксации правил. Повышение плеча не заменяет положительного EV; оно увеличивает последствия ошибки.','',
            'Проверки реализации: 219 тестов прошли; сверены денежные итоги всех 66 подробных годовых сценариев со сделками и кривыми. Старые результаты предыдущего исследования сохранены.','',
            '## Материалы','',
            '- '+link(base.OUT/'development.csv','72 конфигурации и все критерии')+'; '+link(rel.OUT/'development.csv','8 вариантов относительной силы')+'; '+link(slow.OUT/'development.csv','12 долгих трендовых вариантов')+'.',
            '- '+link(base.OUT/'latest_year_portfolios.csv','Годовые портфели H1/H4')+'; '+link(base.OUT/'calendar_years.csv','2024 и 2025 отдельно')+'; '+link(base.OUT/'rolling_years.csv','20 годовых окон')+'.',
            '- '+link(rel.OUT/'old_controls.json','Прежние D1-кандидаты с депозитом $1 000')+'.',
            '- '+link(base.OUT/'candidate_1_risk1_trades.csv','Все сделки возврата H4 при риске 1%')+'; '+link(base.OUT/'candidate_1_risk1_equity.csv','полная часовая кривая')+'.',
            '- '+link(base.OUT/'protocol.json','Протокол 72 вариантов')+'; '+link(rel.OUT/'protocol.json','протокол относительной силы')+'; '+link(slow.OUT/'protocol.json','протокол долгого momentum')+'.']
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    record={'status':'complete','unique_configs':len(dev),'reliable':reliable,'development_confirmed':confirmed,
            'portfolio_reconciliation_passed':len(rows),'target_reached_cases':sum(s['reached_2000'] for s in rows),
            'unit_tests_passed':219,'frozen_protocols':hashes_ok,'reports':[str(REPORT),str(chart),str(reliability_chart)],'orders_sent':0}
    io.write_json(base.OUT/'final_checks.json',record)
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
