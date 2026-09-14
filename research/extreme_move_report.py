"""Render extreme-move findings, including unprofitable results and entry examples."""
import csv,json,sys
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import extreme_move_study as e

OUT=Path('reports/extreme_move_2026-09-08')
LABELS={'continue_now':'Сразу по движению','fade_now':'Сразу против движения','fade_reclaim':'Против после возврата 50%',
        'fade_failed_retest':'Против после неудачного ретеста','continue_acceptance':'Продолжение после удержания','continue_pullback':'Продолжение после отката'}
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def val(r,k):return float(r[k]) if r.get(k) not in (None,'') else float('nan')
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def style(ax):
    ax.set_facecolor('white');ax.grid(color='#e5eaf0',linewidth=.65);ax.set_axisbelow(True);ax.tick_params(length=0,pad=8)
    for s in ax.spines.values():s.set_visible(False)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#182b3b','axes.labelcolor':'#42566a','xtick.color':'#42566a','ytick.color':'#42566a','savefig.facecolor':'#f3f6fa'})
    summary=read(e.OUT/'summary.csv');sm={(r['config'],r['period']):r for r in summary}
    dev=read(e.OUT/'development.csv');selection=json.loads((e.OUT/'selection.json').read_text())['selected']
    money=json.loads((e.OUT/'cash_year.json').read_text());diagmoney=json.loads((e.OUT/'diagnostic_money.json').read_text())
    diag=read(e.OUT/'diagnostic_summary.csv');ds={(r['symbol'],r['period']):r for r in diag}
    ticks=read(e.OUT/'tick_summary.csv');tk={r['config']:r for r in ticks};dt={r['symbol']:r for r in read(e.OUT/'diagnostic_ticks.csv')}
    fig=plt.figure(figsize=(14,10),facecolor='#f3f6fa')
    fig.text(.075,.945,'После экстремального роста и падения',fontsize=24,fontweight='bold')
    fig.text(.075,.905,'36 комбинаций • 7 инструментов • сравнение входов после завершённого движения',fontsize=12,color='#5b7083')
    grid=fig.add_gridspec(2,2,left=.09,right=.955,top=.83,bottom=.17,hspace=.57,wspace=.38)
    ax=fig.add_subplot(grid[0,:]);style(ax)
    scenarios=[('diagnostic_2_risk1','NZDUSD: продолжение 4 часов','#008b83'),
               ('candidate_1_risk1','7 рынков: возврат 50%','#6371bf'),
               ('candidate_2_risk1','7 рынков: сразу по движению','#dc724f'),
               ('candidate_3_risk1','7 рынков: сразу против движения','#9b9da8')]
    for artifact,label,color in scenarios:
        curve=read(e.OUT/(artifact+'_equity.csv'))
        times=[datetime.fromisoformat(e.iso(val(r,'time_raw'))) for r in curve]
        values=[val(r,'equity_usd') for r in curve]
        ax.plot(times,values,lw=2 if 'NZDUSD' in label else 1.5,color=color,label=f'{label}: ${values[-1]:,.2f}')
    ax.axhline(1000,color='#6c8294',ls='--',lw=1)
    ax.set_ylabel('Стоимость счёта, $');ax.set_title('Один год с $1 000 · риск до 1% · после расходов',loc='left',pad=14,fontweight='bold')
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    ax.legend(frameon=False,loc='lower left',fontsize=9)
    ax=fig.add_subplot(grid[1,0]);style(ax)
    names=['До 2024','2024–08.2026','Тики: 10 сделок']
    base=[val(ds['NZDUSD','Dev'],'net_r'),val(ds['NZDUSD','Late'],'net_r'),val(dt['NZDUSD'],'net_r')]
    stress=[val(ds['NZDUSD','Dev'],'stress_r'),val(ds['NZDUSD','Late'],'stress_r'),val(dt['NZDUSD'],'stress_r')]
    x=np.arange(3);ax.bar(x-.17,base,.32,color='#008b83',label='База');ax.bar(x+.17,stress,.32,color='#b0bdce',label='Стресс')
    ax.set_xticks(x,names);ax.axhline(0,color='#6c8294',lw=1);ax.set_ylabel('Средний EV, R на сделку')
    ax.set_title('NZDUSD: положительный EV пока неустойчив',loc='left',pad=14,fontweight='bold',fontsize=12)
    ax.legend(frameon=False,fontsize=9,loc='upper left')
    ax=fig.add_subplot(grid[1,1]);style(ax)
    labels=['Сразу по движению','Сразу против','Возврат 50%'];keys=['H1:continue_now:exit1','H1:fade_now:exit1','H1:fade_reclaim:exit1']
    y=np.arange(3);v=[val(sm[k,'Late'],'net_r') for k in keys]
    ax.barh(y,v,color=['#dc724f','#9b9da8','#6371bf'],height=.55);ax.set_yticks(y,labels);ax.invert_yaxis();ax.axvline(0,color='#6c8294')
    ax.set_xlabel('EV после расходов, R на сделку');ax.set_title('7 рынков: общий сигнал не подтвердился',loc='left',pad=14,fontweight='bold',fontsize=11)
    ax.set_xlim(-.18,.025)
    ax.set_xticks([-.15,-.1,-.05,0])
    for yy,vv in zip(y,v):ax.text(vv-.005,yy,f'{vv:+.3f}',va='center',ha='right',fontsize=10)
    fig.axes[2].set_position([.66,.17,.295,.25])
    fig.text(.075,.065,'21.08.2025–21.08.2026. Капитал не пополнялся. График учитывает открытые позиции по H1.\nNZDUSD выбран при дополнительном анализе отдельных пар; это исследовательский кандидат, не подтверждённая стратегия.',fontsize=10,color='#5b7083')
    for ext in ('png','svg'):fig.savefig(OUT/('profitability.'+ext),dpi=155)
    plt.close(fig)

    # First chronological accepted UP and DOWN examples; outcome never selects the example.
    ledger=read(e.OUT/'diagnostic_2_risk1_trades.csv')
    bars=e.bridge.read_mt5_cache(Path('x64/Release/data/mt5_cache'),'NZDUSD','H1')
    examples=[next(r for r in ledger if int(r['shock_side'])==side) for side in (1,-1)]
    fig,axes=plt.subplots(2,1,figsize=(14,10),facecolor='#f3f6fa');fig.subplots_adjust(left=.085,right=.955,top=.87,bottom=.13,hspace=.57)
    fig.text(.075,.95,'Вход после экстремума: примеры на истории NZDUSD',fontsize=21,fontweight='bold')
    fig.text(.075,.912,'Первые модельные сделки после роста и падения; примеры выбраны по дате, а не по прибыли',fontsize=10,color='#5b7083')
    for ax,r in zip(axes,examples):
        style(ax);shock=int(r['shock_raw']);entry=int(r['entry_raw']);leave=int(r['exit_raw'])
        bs=[b for b in bars if shock-7*e.HOUR<=b['time']<=leave+e.HOUR]
        x=np.arange(len(bs));ix={b['time']:j for j,b in enumerate(bs)}
        for j,b in enumerate(bs):
            color='#008b83' if b['close']>=b['open'] else '#dc724f'
            ax.vlines(j,b['low'],b['high'],color=color,lw=1)
            ax.add_patch(Rectangle((j-.29,min(b['open'],b['close'])),.58,max(abs(b['close']-b['open']),.000005),facecolor=color,edgecolor=color))
        shock_start=ix.get(shock-3*e.HOUR,0);shock_end=ix[shock]
        ax.axvspan(shock_start-.45,shock_end+.45,color='#dae3ef',alpha=.6,label='Экстремальное движение за 4 часа')
        ej=ix[entry];ax.scatter([ej],[val(r,'entry_fill')],marker='^' if int(r['side'])>0 else 'v',s=90,color='#293e80',zorder=5,label='Вход на следующем открытии')
        ax.hlines(val(r,'stop'),ej,x[-1],colors='#bf5c52',linestyles='--',label='Стоп: 2 ATR до импульса')
        ax.hlines(val(r,'target'),ej,x[-1],colors='#008b83',linestyles=':',label='Цель: 3R')
        # Keep exact known target visible even if it was never reached.
        ax.set_ylim(min(min(b['low'] for b in bs),val(r,'stop'),val(r,'target'))-.00015,max(max(b['high'] for b in bs),val(r,'stop'),val(r,'target'))+.00015)
        labels=[e.iso(b['time'])[11:16] for b in bs];ax.set_xticks(x[::2],[labels[j] for j in range(0,len(bs),2)])
        direction='Покупка после роста' if int(r['side'])>0 else 'Продажа после падения'
        ax.set_title(f"{direction} · {e.iso(entry)[:10]} · итог ${val(r,'pnl_usd'):+.2f}",loc='left',pad=12,fontweight='bold')
        ax.set_ylabel('NZDUSD');ax.legend(frameon=False,fontsize=8,loc='best',ncols=2)
    fig.text(.075,.055,'Время на оси — часы брокера. Вход только после закрытия всех четырёх H1.\nЭто примеры работы правил, не доказательство преимущества и не текущие торговые сигналы.',fontsize=10,color='#5b7083')
    for ext in ('png','svg'):fig.savefig(OUT/('entry_examples.'+ext),dpi=155)
    plt.close(fig)

    all_table=table(['Окно','Вход','Выход','N до 2024','EV до 2024, R','N с 2024','EV с 2024, R','Стресс с 2024, R'],[
        [f"{c.horizon} ч",LABELS[c.mode],c.exit_style,int(sm[c.key,'Dev']['n']),f"{val(sm[c.key,'Dev'],'net_r'):+.3f}",int(sm[c.key,'Late']['n']),f"{val(sm[c.key,'Late'],'net_r'):+.3f}",f"{val(sm[c.key,'Late'],'stress_r'):+.3f}"] for c in e.CONFIGS])
    money_table=table(['Вариант','Сделок','Счёт через год','Просадка H1','Стресс: счёт'],[
        [LABELS[key.split(':')[1]],r['trades'],f"${r['ending_usd']:,.2f}",f"{r['max_hourly_dd_pct']:.2f}%",f"${next(x for x in money if x['config']==key and x['risk_pct']==1 and x['stress'])['ending_usd']:,.2f}"]
        for key in selection for r in money if r['config']==key and r['risk_pct']==1 and not r['stress']])
    tick_table=table(['Вариант','Сделок / дат','EV на тех же H1, R','EV на тиках, R','Стресс на тиках, R'],[
        [LABELS[k.split(':')[1]],f"{tk[k]['n']} / {tk[k]['days']}",f"{val(tk[k],'matched_bar_r'):+.3f}",f"{val(tk[k],'net_r'):+.3f}",f"{val(tk[k],'stress_r'):+.3f}"] for k in selection])
    text=f'''# Экстремальный рост и падение: где проверять вход — 08.09.2026

Добавлен самостоятельный модуль сигналов и выполнен тест **36 комбинаций: три масштаба экстремума × шесть правил входа × два выхода**, на шести FX-парах и золоте. Рост и падение проверены отдельно. Стабильного преимущества на всём наборе не подтверждено.

**Слабый кандидат для дальнейшей проверки — продолжение экстремального движения за четыре часа на NZDUSD.** Он положителен до и после 2024 года при базовых расходах, но не выдерживает повышенных расходов на поздней истории и имеет широкую статистическую неопределённость. Он найден при дополнительном анализе отдельных пар после общего теста, среди 252 сочетаний конфигурация/инструмент. Это дополнительный отбор на старой истории, не независимое открытие.

![График прибыльности](D:/Парный_трейдинг/TimePatern/reports/extreme_move_2026-09-08/profitability.png)

## Точные правила наиболее интересного кандидата

1. Инструмент NZDUSD. На каждом закрытии H1 рассматриваются последние **четыре последовательных часовых бара**, независимо от стандартной разметки свечей H4.
2. Измеряется изменение от открытия первого бара до закрытия четвёртого. Его модуль делится на ATR20, вычисленный **до начала** четырёхчасового движения.
3. Экстремум: полученная величина не ниже 99-го процентиля **2520 предыдущих допустимых четырёхчасовых окон** и не менее 3 ATR. Текущее движение не входит в собственный порог. Интервалы пропусков отбрасываются; это не фиксированный процент изменения цены.
4. **После роста — покупка, после падения — продажа**, на следующем открытии H1. Это проверка продолжения потока, а не попытка угадать вершину или дно. После обнаруженного экстремума новые эпизоды этого масштаба на паре не открываются 12 часов; правило не зависит от прибыли сделки.
5. Стоп — 2 ATR до импульса от фактической модельной цены входа. Цель — три расстояния стопа, то есть 6 ATR. Максимум 16 часов, обязательное закрытие в 22:00 по часам брокера. Новые входы только 02:00–21:00.
6. Денежная иллюстрация: старт $1 000, риск **до 1%** на сделку, округление лота вниз по условиям инструмента, номинал не более 10 размеров счёта. Меньший доступный номинал уменьшает фактический риск. Стоп не гарантирует ограничение убытка при ценовом разрыве.

| Проверка NZDUSD | Сделок | EV после расходов | Стресс EV |
|---|---:|---:|---:|
| 2018–2023 | 154 | +0,148R | +0,023R |
| 2024–20.08.2026 | 72 | +0,051R | −0,093R |
| Последний полный год | 25 | +0,045R | −0,040R |
| Bid/ask, апрель–август 2026 | 10 | +0,599R | +0,481R |

Последний год **21.08.2025–21.08.2026**: $1 000 → **$1 011,29**, прибыль $11,29, EV счёта $0,45 на сделку, H1-просадка 5,67%. При повышенных расходах — **$988,30**. При риске до 0,5%: $1 002,77, стресс $993,62. Удвоения нет.

Интервал 95% для позднего среднего EV: **[−0,232R; +0,357R]**. Десять тиковых сделок не устанавливают надёжность; их интервал также включает ноль. Положительный последний год не превращает этот вариант в готовую стратегию.

Разделение сторон дополнительно показывает нестабильность: после роста поздний EV **−0,055R** на 37 сделках, после падения **+0,163R** на 35. На разработке обе стороны положительны и рост выглядел сильнее. Вариант «торговать только падения» по этому позднему разрезу **не отбирался**: это было бы дополнительной подгонкой.

![Реальные примеры входа](D:/Парный_трейдинг/TimePatern/reports/extreme_move_2026-09-08/entry_examples.png)

## Какие ещё точки входа проверены

- **Сразу по движению:** продолжение на следующем H1-open.
- **Сразу против движения:** контрольная попытка купить резкое падение или продать рост.
- **Возврат 50%:** после роста дождаться закрытия ниже середины импульса и ниже предыдущего закрытия, затем продать на следующем открытии; после падения зеркально. Срок ожидания — не более шести H1.
- **Неудачный ретест:** сначала закрытие с откатом хотя бы 25%; затем возврат к экстремуму в пределах 0,25 ATR и закрытие против первоначального движения. Простое касание экстремума недостаточно.
- **Удержание достигнутой цены:** два закрытия удерживают не менее 75% импульса, минимумы/максимумы не теряют половины движения, затем закрытие пробивает край предыдущего бара на 0,05 ATR.
- **Откат и возобновление:** закрытие возвращает 25–50% импульса, позже происходит закрытие за предыдущим максимумом/минимумом по направлению исходного движения. Потеря 75% импульса отменяет ожидание.

Два единых выхода: №0 — стоп 1,5 ATR, цель 2R, до 8 часов; №1 — стоп 2 ATR, цель 3R, до 16 часов. В обоих случаях обязательное закрытие в 22:00. ATR фиксирован до импульса. Порог экстремума для масштабов 1/4/12 часов — верхний 1% собственной предыдущей истории плюс минимум 2/3/4 ATR соответственно.

«Купить, потому что уже сильно упало» или «продать, потому что уже сильно выросло» не подтвердилось как общее правило. У каскадов стопов движение может продолжаться: [исследование Osler, Federal Reserve Bank of New York](https://www.newyorkfed.org/research/staff_reports/sr150.html). Быстрый возврат после провала ликвидности тоже возможен, однако условия исполнения становятся хуже: [BIS, sterling flash event](https://www.bis.org/publ/mktc09.pdf). Это объясняет необходимость проверять и продолжение, и разворот; сами публикации не доказывают доходность наших конкретных правил.

## Основной отбор до просмотра поздних результатов

Три разных режима входа выбраны по разработке 2018–2023: наименее плохой минимальный stress EV по подпериодам, при наличии не менее 150 сделок и 30 в каждом двухлетнем отрезке. Они **не прошли допуск по надёжности**. Их денежные кривые приведены для честного сравнения, а не как портфель рекомендаций.

{money_table}

На общей корзине возврат 50% после одночасового экстремума имел EV +0,040R на 708 сделках разработки, но **−0,116R на 301 поздней сделке**. Неудачный ретест имеет слишком мало событий: на четырёхчасовом масштабе только 11 до 2024 года и 2 позже; красивый EV на двух сделках не использован как доказательство.

При дополнительном отборе отдельных пар второй кандидат, AUDUSD + возврат 50%, имел +0,234R до 2024, но −0,092R позднее. Последний год: $964,31 из $1 000. Эта неудача сохранена рядом с NZDUSD.

## Реальные bid/ask вместо предполагаемого спреда

Проверены все три основных кандидата на общем доступном тиковом отрезке **01.04–20.08.2026**, плюс две отдельные пары. Сигнал остаётся по закрытым H1; исполнение — первая котировка не раньше запланированного входа +1 секунда. Выходы идут в реальном порядке тиков: если цель была раньше стопа, засчитывается цель; при проскоке стопа берётся первая худшая котировка. Нет предположения о покупке в минимуме свечи.

{tick_table}

По возврату 50% последние 49 тиковых сделок дали +0,130R, но стресс −0,002R; 95% интервал [−0,057R; +0,311R]. Средний реальный спред входа около 0,19 б.п., ниже базовой модели на H1. Это локальное улучшение исполнения, которое **не опровергает отрицательную полную позднюю историю**.

## Все 36 комбинаций

R — исходный расчётный риск сделки с учётом модельных расходов. Это не доллар и не процент счёта. Строки содержат исходные возможности входа; они могут пересекаться. Денежный движок допускает только фактически принятые непересекающиеся позиции по одной паре.

{all_table}

## Данные и ограничения

- История: EURUSD, GBPUSD, USDJPY, USDCHF, AUDUSD, NZDUSD и XAUUSD, H1. Разработка 2018–2023, поздняя проверка 2024–20.08.2026; прогрев с 2016 года. Это ранее изучавшаяся история, не новая независимая выборка. Данные золота до 2016 года исключены из-за дневных записей, ранее помеченных как H1.
- Порог 99% рассчитывается только по прошлым значениям; текущий импульс не увеличивает собственный ATR. Шкала импульса — ATR20 до первого его бара. Все подтверждения закрыты до входа, пропуски данных учитываются в журнале отказов.
- Расходы на H1 — сценарий: spread 1 б.п. FX / 2 б.п. золото, slippage 0,5 б.п. за оборот, комиссия $7 за контрактный лот за оборот. Стресс: спред втрое, slippage 1 б.п., комиссия $14. Эти параметры не называются реальными историческими тарифами. На тиках — фактический bid/ask; стресс увеличивает его ширину втрое.
- Все позиции закрываются до rollover; исторические swap не моделируются. Часы означают **часы брокера**, не UTC. Стоп/цель покупок срабатывают по bid, продаж — по ask. Если оба уровня затронуты одним H1 и порядок неизвестен, модель выбирает стоп. Внутрибара выходу присвоен конец часа; на тиках восстановлен фактический порядок.
- Портфель ограничивает число позиций тремя, сумму исходного риска тремя бюджетами сделки, знаковый USD-риск двумя бюджетами; это приближённый контроль общей валютной экспозиции, не полная ковариационная модель. Лоты округляются вниз. Пропущенная из-за минимального лота сделка **не блокирует будущие сигналы** виртуальной позицией.
- Кривые учитывают открытый P&L по доступным H1-open. Просадка внутри часа может быть больше. Окончания расчётных окон — полночь; обязательный внутридневной выход исключает ретроспективное удаление незакрытых сделок на границе года.
- 36 основных конфигураций и правила отбора зафиксированы до расчёта, затем отдельно записан дополнительный отбор среди 252 инструментальных сочетаний. Дополнительная коррекция значимости для 252 сочетаний не заявляется. Ни один основной вариант не прошёл требования надёжности и conditional maxT-проверку по 36 конфигурациям.
- Пройдено **244 теста**, из них 14 новых — исключение будущих данных, симметрия роста/падения, последовательность подтверждения, bid/ask, гэпы, порядок стопа/цели, оценка открытой позиции. Протоколы, журналы сделок и отрицательные результаты сохранены. Реальные заявки не отправлялись.

## Файлы

- [Модуль экстремумов и входов](D:/Парный_трейдинг/TimePatern/bridge/extreme_move_patterns.py).
- [Замороженный протокол](D:/Парный_трейдинг/TimePatern/research/extreme_move_2026-09-08/protocol.json), [все EV](D:/Парный_трейдинг/TimePatern/research/extreme_move_2026-09-08/summary.csv), [рост против падения](D:/Парный_трейдинг/TimePatern/research/extreme_move_2026-09-08/growth_fall.csv).
- [Отдельные инструменты](D:/Парный_трейдинг/TimePatern/research/extreme_move_2026-09-08/symbol_metrics.csv), [протокол дополнительного отбора](D:/Парный_трейдинг/TimePatern/research/extreme_move_2026-09-08/diagnostic_protocol.json).
- [Тиковая проверка](D:/Парный_трейдинг/TimePatern/research/extreme_move_2026-09-08/tick_summary.csv), [сделки NZDUSD за год](D:/Парный_трейдинг/TimePatern/research/extreme_move_2026-09-08/diagnostic_2_risk1_trades.csv).

Практический итог исследования: для следующей независимой проверки оставлен **кандидат**, а не автоматический торговый сигнал — продолжение экстремального четырёхчасового движения NZDUSD. Положительное ожидание после расходов пока недостаточно устойчиво, чтобы считать найденным способом заработка.
'''
    Path('reports/extreme_move_2026-09-08.md').write_text(text,encoding='utf-8')
    print('REPORT_COMPLETE')


if __name__=='__main__':main()
