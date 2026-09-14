"""Russian report and exportable charts for the frozen reversal study."""
from __future__ import annotations
import csv,json,html,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import trend_reversal_study as s
from bridge import trend_reversal_patterns as p

REPORT=Path('reports/trend_reversal_2026-09-08.md'); ASSETS=REPORT.with_suffix(''); HTML=REPORT.with_suffix('.html')
def read(name): return list(csv.DictReader((s.OUT/name).open(encoding='utf-8-sig')))
def obj(name): return json.loads((s.OUT/name).read_text(encoding='utf-8'))
def fmt(v,d=2): return '—' if v is None or v=='' else f'{float(v):,.{d}f}'.replace(',',' ').replace('.',',')
def label(config):
    w,strength,mode,exitstyle=config.split(':')
    return f"{w[1:]}ч / {'средний' if strength=='medium' else 'сильный'} / {p.LABELS[mode]} / {'внутри дня' if exitstyle=='exit0' else 'до 36ч'}"
def money_for(money,symbol,stress=False): return next(m for m in money if m['symbol']==symbol and m['risk_pct']==1 and m['stress']==stress)


def figures(money):
    ASSETS.mkdir(exist_ok=True)
    plt.rcParams.update({'text.parse_math':False,'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'#f5f7fb','axes.facecolor':'white'})
    fig,axes=plt.subplots(4,2,figsize=(14,15),sharex=True)
    for ax,symbol in zip(axes.flat,(*s.SYMBOLS,'PORTFOLIO')):
        for stress in (False,True):
            rows=read(f'sequence_{symbol}'+('_stress' if stress else '')+'_equity.csv')
            dates=[np.datetime64(int(float(r['time_raw'])),'ms') for r in rows]
            ax.plot(dates,[float(r['equity_usd']) for r in rows],color='#275dcc' if not stress else '#c77817',lw=1.5,label='Базовые расходы' if not stress else 'Повышенные расходы')
        m=money_for(money,symbol); st=money_for(money,symbol,True)
        ax.axhline(1000,color='#667085',lw=.8,ls=':'); ax.grid(alpha=.15)
        ax.set_title(('Все 7 в одном счёте' if symbol=='PORTFOLIO' else symbol)+f"  ·  ${m['ending_usd']:.2f} / ${st['ending_usd']:.2f}",loc='left',fontsize=11)
        ax.text(.02,.04,f"Сделок: {m['trades']}   ·   Просадка: {m['max_hourly_dd_pct']:.2f}%",transform=ax.transAxes,fontsize=9,color='#475467')
        ax.set_ylabel('Счёт, $'); ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    axes[0,0].legend(loc='upper left',fontsize=9)
    fig.suptitle('Развороты после тренда · счёт с $1 000 по каждой паре',x=.065,ha='left',fontsize=19,y=.985)
    fig.text(.065,.927,'21.08.2025–21.08.2026 · риск до 1% · лучшие последовательности по данным разработки\nКаждая панель — отдельный счёт. Последняя панель учитывает совместные позиции и ограничения риска.',fontsize=11,color='#475467')
    fig.text(.065,.015,'Историческая модель; надёжность не подтверждена. Просадка по часовым отметкам. По USDCAD нет периода разработки.',fontsize=10,color='#475467')
    fig.subplots_adjust(top=.895,bottom=.055,left=.07,right=.975,hspace=.3,wspace=.18)
    for suffix in ('png','svg'): fig.savefig(ASSETS/('profitability.'+suffix),dpi=155)
    plt.close(fig)
    # First chronological accepted USDCHF trade of each trend direction, including losses.
    trades=read('sequence_USDCHF_trades.csv'); data,_=s.load(); a=data['USDCHF']['a']
    fig,axes=plt.subplots(2,1,figsize=(13,9))
    for ax,side in zip(axes,(1,-1)):
        t=next(r for r in trades if int(r['trend_side'])==side)
        origin=int(t['trend_raw']); i=int(np.searchsorted(a['time'],origin)); j=int(t['entry_index']); end=int(t['exit_index'])
        left=i-27; right=min(len(a['time']),end+8); indices=np.arange(left,right)
        ax.plot(indices-left,a['close'][left:right],color='#475467',lw=1.5,label='Закрытие H1 (bid)')
        ax.fill_between(indices-left,a['low'][left:right],a['high'][left:right],color='#dbe4f4',alpha=.55)
        ax.axvspan(0,i-left,color='#b8cdf9',alpha=.25); ax.axvline(i-left,color='#6a7fba',ls='--',lw=1)
        ax.scatter([j-left],[float(t['entry_fill'])],marker='v' if int(t['side'])<0 else '^',s=90,color='#275dcc',zorder=5)
        ax.scatter([end-left],[float(t['exit_fill'])],marker='x',s=65,color='#a6571d',zorder=5)
        ax.axhline(float(t['stop']),color='#c77817',lw=.8,ls=':',label='Стоп')
        ax.set_title(f"USDCHF · после {'роста → SHORT' if side>0 else 'падения → LONG'} · {s.iso(int(t['entry_raw']))} · P&L ${float(t['pnl_usd']):+.2f}",loc='left',fontsize=11)
        ax.text(.02,.03,'Тренд распознан → откат → закрытие за диапазоном 6 свечей → вход на следующем открытии',transform=ax.transAxes,fontsize=9)
        ax.grid(alpha=.15); ax.set_xlabel('Последовательные часовые свечи, часы брокера'); ax.set_ylabel('USDCHF'); ax.legend(loc='upper right',fontsize=9)
    fig.suptitle('Как выглядит исполнимый вход',x=.08,ha='left',fontsize=18,y=.98)
    fig.text(.08,.932,'Первые сделки каждого направления за год; примеры выбраны по дате, без отбора по прибыли.',fontsize=10,color='#475467')
    fig.subplots_adjust(top=.875,hspace=.44,bottom=.07,left=.08,right=.975)
    for suffix in ('png','svg'): fig.savefig(ASSETS/('entry_examples.'+suffix),dpi=155)
    plt.close(fig)


def main():
    seq=obj('sequence_selection.json')['selected']; primary=obj('selection.json')['selected']
    money=obj('sequence_money.json'); first_money=obj('money.json'); dev=read('development.csv'); late=read('late_all.csv'); tick=read('tick_summary.csv')
    figures(money)
    text=['# Развороты после среднего и сильного тренда — 8 сентября 2026',
        'Проверены семь FX-мажоров и 40 сочетаний на каждую пару. **Надёжного преимущества не подтверждено.** Небольшой положительный год получился у USDCHF: $1 000 → $1 027,08, при повышенных расходах $1 009,68. Однако весь поздний период у этого правила около нуля, а 2024 и 2025 по отдельности отрицательны. Цель $2 000 за год не достигнута ни в одном из 48 денежных сценариев.',
        '## Что проверено',
        'Это новая проверка устойчивого тренда и последовательности свечей после него. Предыдущий эксперимент искал верхний 1% экстремальных движений за 1/4/12 часов. Здесь используются 24/48 последовательных H1, движение 3–5 ATR для среднего тренда или ≥5 ATR для сильного. ATR20 берётся до начала тренда. Эффективность пути ≥35%, закрытие в крайних 25% диапазона, ни одна свеча не создаёт больше 65% движения. После первого подходящего эпизода действует пауза 48 календарных часов, общая для двух категорий силы. Поэтому продолжающийся средний тренд не порождает сразу вторую ставку как сильный.',
        'Пять вариантов входа: сразу против тренда (контроль); откат и слом структуры шести свечей; откат → неудачное обновление → пробой впадины; слом структуры → ретест; два закрытия за SMA12. Каждый сигнал использует только закрытые свечи, вход — на следующем H1-открытии. Рост и падение зеркальны. Два выхода дают 2 × 2 × 5 × 2 = 40 вариантов. Итого 240 подборов разработки по FX6, плюс 40 переносов правил на USDCAD.',
        '## Как выбран результат',
        'Основной протокол заморожен до расчёта доходности. На 2018–2023 годах правило выбиралось отдельно по каждой паре: сначала достаточная выборка, затем худший EV при повышенных расходах среди 2018–19 / 2020–21 / 2022–23. Минимум для ранжирования — 100 событий и 25 на каждый этап. Затем проверены 2024–20.08.2026 без изменения параметров. Все эти данные уже участвовали в других исследованиях: это **не независимый, нетронутый тест**.',
        'Основной выбор часто отдавал предпочтение немедленному входу против тренда. Поскольку запрос касается именно последовательностей, дополнительно составлена описательная подборка с тем же ранжированием разработки, но без немедленного входа. Это вторичный анализ после основного результата, не новое подтверждение. Его семь правил зафиксированы в sequence_selection.json; результаты всех 280 поздних ячеек сохранены, отрицательные варианты не скрыты.',
        '## Последовательности по каждому мажору',
        'Ниже каждый счёт начинается с $1 000; период **21.08.2025–21.08.2026**, риск до 1% на сделку. «Расходы ×» означает отдельный сценарий спреда ×3, удвоенной комиссии/проскальзывания и повышенной платы переноса, а не ровно утроенный итоговый расход.',
        '| Пара | Последовательность после среднего тренда 24ч | Счёт, $ | Расходы ×, $ | Сделок | Просадка |',
        '|---|---|---:|---:|---:|---:|']
    for symbol in s.SYMBOLS:
        m=money_for(money,symbol); st=money_for(money,symbol,True)
        text.append(f"| {symbol} | {p.LABELS[seq[symbol].split(':')[2]]} | {fmt(m['ending_usd'])} | {fmt(st['ending_usd'])} | {m['trades']} | {fmt(m['max_hourly_dd_pct'])}% |")
    total=money_for(money,'PORTFOLIO'); total_st=money_for(money,'PORTFOLIO',True)
    text += [f"Общий счёт с этими семью последовательностями: **$1 000 → ${fmt(total['ending_usd'])}**, повышенные расходы → ${fmt(total_st['ending_usd'])}; {total['trades']} сделок, часовая просадка {fmt(total['max_hourly_dd_pct'])}%. Семь отдельных счетов нельзя складывать и называть одним счётом $1 000.",
        '![Кривые счёта по семи парам](trend_reversal_2026-09-08/profitability.png)',
        '## Насколько устойчив результат',
        'EV ниже — средний чистый результат события в единицах начального риска R, после расходов. Например, 0,10 R при риске $10 приблизительно соответствует $1 за событие до ограничений минимального лота. Это не EV в долларах годового счёта: при расчёте счёта лоты округляются, пересекающиеся заявки могут быть пропущены. CI — 95% интервал блочного bootstrap по месяцам, условный для уже проверявшейся истории.',
        '| Пара | N разработки | EV разработки, R | N позднего периода | EV поздний, R | Повышенные расходы, R | 95% CI позднего EV |',
        '|---|---:|---:|---:|---:|---:|---|']
    for sym in s.SYMBOLS:
        d=next((r for r in dev if r['symbol']==sym and r['config']==seq[sym]),{})
        l=next(r for r in late if r['symbol']==sym and r['config']==seq[sym])
        text.append(f"| {sym} | {d.get('n','—')} | {fmt(d.get('net_r'),3)} | {l['n']} | {fmt(l['net_r'],3)} | {fmt(l['stress_r'],3)} | {fmt(l['ci_low'],3)}…{fmt(l['ci_high'],3)} |")
    text += ['По EURUSD поздний EV положительный в базовой модели, но отрицательный при повышенных расходах. По USDCHF удачен именно последний год, весь поздний EV −0,007 R. У обеих пар интервалы включают ноль. USDJPY, AUDUSD и USDCAD в этих последовательностях дали убыток за год. По USDCAD история начинается 02.01.2025: использовано правило, выбранное на остальных шести парах, собственного периода разработки нет.',
        'Критерий подтверждения заранее требовал ≥150 событий, ≥40 в каждом этапе и положительный EV с повышенными расходами во всех этапах, положительную нижнюю границу CI, положительный результат после удаления лучших 5% и условную max-T проверку 240 вариантов. Ни один вариант не прошёл.',
        '## Тиковая проверка',
        'Проверены основные и дополнительные правила на доступных реальных bid/ask за 01.04–20.08.2026. Вход по первой котировке после закрытия сигнала +1 секунда; отдельная проверка +5 минут. 248 путей событий, включая задержку, пропусков по отсутствию файла/устаревшей границе нет. Это проверка исполнения каждого сигнала; полная годовая кривая остаётся моделью на H1.',
        '| Пара / последовательность | Тиковых событий | EV +1с, R | Расходы ×, R | EV +5 мин, R | 95% CI +1с |',
        '|---|---:|---:|---:|---:|---|']
    for sym in s.SYMBOLS:
        r=next(x for x in tick if x['symbol']==sym and x['config']==seq[sym] and x['delay_seconds']=='1')
        lag=next(x for x in tick if x['symbol']==sym and x['config']==seq[sym] and x['delay_seconds']=='300')
        text.append(f"| {sym} | {r['n']} | {fmt(r['net_r'],3)} | {fmt(r['stress_r'],3)} | {fmt(lag['net_r'],3)} | {fmt(r['ci_low'],3)}…{fmt(r['ci_high'],3)} |")
    text += ['USDCHF сохраняет небольшой положительный результат при задержке, но здесь всего шесть событий: этого недостаточно для вывода о надёжности. На EURUSD 13 событий; интервал также включает ноль.',
        '## Что общего у разворотов',
        'Ретроспективная метка исхода: за следующие 24 непрерывных часа закрытие сначала проходит 2 ATR против тренда, прежде чем 2 ATR по тренду. Отдельно сохранена метка сильного разворота с барьерами 3 ATR. Неразрешённые случаи и продолжения остаются в контрольной группе. Это не разметка всех рыночных вершин и впадин и не сигнал для входа. Ни один будущий исход не использован детектором.',
        'На момент окончания тренда сравнивались четыре доступных признака: замедление последних шести свечей, длинная тень, близость к экстремуму 120 предшествующих тренду свечей и сжатие диапазона. Универсального устойчивого сочетания не получилось. Примеры для 24ч, обе силы тренда вместе:',
        '| Пара и признак | Разворот с признаком / без, разработка | С признаком / без, поздний период | Вывод |',
        '|---|---|---|---|',
        '| USDCHF: замедление | 39,37% / 49,45% | 41,43% / 29,13% | Знак связи изменился |',
        '| GBPUSD: сжатие | 39,00% / 47,00% | 49,12% / 43,80% | Знак связи изменился |',
        '| USDJPY: сжатие | 37,23% / 38,59% | 20,00% / 37,90% | Не подтверждает идею «сжатие = разворот» |',
        '| EURUSD: длинная тень | 34,09% / 42,41% | 35,48% / 41,84% | Самостоятельно не улучшает частоту разворота |',
        'Таблица описательная, без поправки её процентов на множественный просмотр; сравнения не превращены в новые торговые фильтры. Полная разбивка по силе, паре и 24/48ч находится в common_features.csv. Конструкция «неудачное обновление» дала менее 30 поздних событий в каждой из 56 ячеек: редкость не позволяет признать красивые отдельные случаи закономерностью.',
        '## Точные последовательности и ограничения',
        'Для восходящего тренда цена переводится в обычную координату; для нисходящего все условия зеркальны. Базовый ATR эпизода — до начала тренда. В течение следующих 12 H1 фиксируется максимум до первого отката. Если после отката в 1 ATR максимум превышен более чем на 0,1 ATR, оставшийся поиск этого эпизода прекращается; уже выданные сигналы сохраняются.',
        '1. **Слом структуры:** закрытие ниже минимума шести предыдущих свечей −0,05 ATR, откат от известного максимума ≥0,75 ATR. Следующее открытие — SHORT. Для падения: закрытие выше максимума шести свечей и LONG.',
        '2. **Неудачное обновление:** закрытие отходит от максимума минимум на 1 ATR; формируется впадина; позднее закрытие отскакивает ≥0,5 ATR, не превышая старый максимум +0,1 ATR; на следующей или более поздней свече закрытие ниже зафиксированной впадины −0,05 ATR. До начала отскока впадина может обновляться. Это три разные стадии, не один широкий бар.',
        '3. **Ретест:** после первого слома структуры отдельная более поздняя свеча касается пробитого уровня с допуском 0,15 ATR, закрывается ниже него −0,05 ATR и имеет тело против прежнего тренда.',
        '4. **Два закрытия:** два последовательных закрытия ниже своих SMA12, каждая средняя включает только предшествующие ей 12 закрытий; откат ≥1 ATR.',
        '5. **Контроль:** вход сразу против направления распознанного тренда, без подтверждения.',
        '![Исполнимые примеры USDCHF](trend_reversal_2026-09-08/entry_examples.png)',
        'Стоп — 2 ATR20, рассчитанных перед подтверждающей свечой. Внутридневный выход: цель 2 R, максимум 12 часов, принудительное закрытие в 22:00 брокера. Длинный выход: цель 3 R, максимум 36 календарных часов, закрытие в пятницу 22:00. На заранее заданной границе исследования позиции закрываются в 22:00 предыдущего дня; будущий фактический выход не используется для отбрасывания сделки.',
        'Спред: 1 bp обычно, 10 bp в час 00:00 брокера; при повышенных расходах ×3. Проскальзывание за полный оборот 0,5/1 bp, комиссия $7/$14 на контрактный лот. Перенос: модельное списание 0,75/2 bp за ночь, тройное после среды. **Исторические свопы не восстановлены**; длинные варианты являются сценарной оценкой. Все правила, попавшие в основные и дополнительные списки, оказались внутридневными.',
        'Котировки H1 — bid. Для SHORT стоп и цель проверяются по модельному ask; внутри одного бара, содержащего и стоп и цель, выбирается стоп. Гэп-стоп исполняется по худшему открытию, цель не получает улучшения. Время внутрибарного выхода записывается концом часа; стоимость берётся из часа исполнения, а не случайно из следующего часа.',
        'Счёт учитывает минимальный лот/шаг/контракт из сохранённых свойств инструментов, округление вниз, открытый P&L, максимум три позиции, до 10× валовой экспозиции при входе, суммарный начальный риск 3× и направленный USD-риск 2× установленного риска сделки. Пропуск из-за минимального лота не блокирует следующий сигнал. Просадка оценивается по доступным часовым отметкам, внутри часа может быть больше. Перекрывающиеся сырые события не равны исполнившимся сделкам счёта.',
        '## Основной выбор, включая немедленный вход',
        '| Пара | Правило по разработке | Счёт за год, $ | Повышенные расходы, $ |',
        '|---|---|---:|---:|']
    for sym in s.SYMBOLS:
        text.append(f"| {sym} | {label(primary[sym])} | {fmt(money_for(first_money,sym)['ending_usd'])} | {fmt(money_for(first_money,sym,True)['ending_usd'])} |")
    text += ['Общий основной счёт: $850,86, при повышенных расходах $715,83. Это причина не выдавать победителя ранжирования за готовую прибыльную стратегию.',
        '## Интеграция в программу',
        'Добавлен режим **«Развороты после тренда (H1, без SL/TP)»**. В нём 20 семейств сигналов × LONG/SHORT/BOTH; диапазон горизонтов задаётся настройками. Каждая строка показывает направление, размер выборки и EV Train/Validation/Test. Рейтинг использует EV разработки/валидации, не винрейт и не результат Test. H4/M15 и прочие таймфреймы не подменяют H1: программа сообщает, что режим поддерживает H1.',
        'В выбранном режиме кнопка отчёта открывает интерактивную страницу этого исследования: графики, результаты по всем мажорам, фильтры всех 280 поздних ячеек. Таблица программы — событийный EV без автоматического SL/TP; денежные графики этого отчёта — отдельный расчёт с явно указанными стопами и расходами. Автоторговля из нового режима заблокирована и в Python, и на этапе корзины C++. Торговые заявки не отправлялись.',
        '## Источники и дальнейшее применение',
        '[New York Fed, Osler: Currency Orders and Exchange-Rate Dynamics](https://www.newyorkfed.org/research/staff_reports/sr125.html) связывает поведение уровней с распределением stop-loss и take-profit поручений у валютного банка. [Support for Resistance](https://www.newyorkfed.org/research/epr/00v06n2/0007osle.html) исследует прогнозную полезность уровней для внутридневных обменных курсов. Эти работы дают основание проверить уровни и слом структуры; они **не подтверждают наши конкретные параметры или их нынешнюю доходность**.',
        'Практический следующий шаг для USDCHF и EURUSD — сохранить именно эти правила и собирать новые события после 08.09.2026, с реальным спредом и временем сигнала. Переключение на только LONG USDCHF по удачному позднему срезу было бы новым подбором: такой фильтр здесь не включён. По одним OHLC и тиковому объёму нельзя установить намерения банков или наличие стопов конкретных участников.',
        '## Проверки и воспроизведение',
        'Сборка Release x64 успешна; 257 тестов прошли. Проверены причинность при усечении истории, зеркальность, разрывы данных, трёхстадийное подтверждение, вход после сигнала, границы периода, перенос среды, приоритет стопа, оценка открытой позиции без будущего закрытия, запрет автоторговли и EV-ранжирование. 48 денежных сценариев сверены по сделкам и конечному счёту; сохранены 7 398 сырых поздних записей и 248 тиковых путей.',
        'Запуск из корня проекта (Windows, Python с UTF-8): `py -X utf8 research/trend_reversal_study.py`, затем `py -X utf8 research/trend_reversal_checks.py` и `py -X utf8 research/trend_reversal_report.py`. Протокол уже объявлен, повторно `--declare` не запускать. При изменении исследовательского кода контроль хешей намеренно остановит повтор исследования.',
        'Перед интеграцией сохранён снимок всех прежних bridge-модулей и native-кода в `research/program_snapshot_before_trend_reversal_2026-09-08/`. Хеши старых протоколов не переписаны: их прямой запуск после обновления bridge может остановиться на проверке версии. Для воспроизведения старой среды нужно использовать сохранённые исходники в отдельной копии проекта. Новый протокол и его снимок исходников находятся в `research/trend_reversal_2026-09-08/`.',
        'Основные файлы данных: development.csv, pooled_development.csv, late_all.csv, sequence_summary.csv, selected_sides.csv, selected_years.csv, common_features.csv, episode_labels.csv, execution_audit.csv, money.json, sequence_money.json, tick_summary.csv, tick_trades.json, tick_provenance.csv, account_checks.json. Временные метки кэша кодируют **часы брокера, не UTC**.',
        '## Все варианты поздней проверки',
        '| Пара | Правило | N | EV, R | Расходы ×, R | 95% CI |',
        '|---|---|---:|---:|---:|---|']
    for r in late:
        text.append(f"| {r['symbol']} | {label(r['config'])} | {r['n']} | {fmt(r['net_r'],3)} | {fmt(r['stress_r'],3)} | {fmt(r['ci_low'],3)}…{fmt(r['ci_high'],3)} |")
    chunks=[]
    for line in text:
        if chunks and line.startswith('|') and chunks[-1].startswith('|'): chunks[-1]+='\n'+line
        else: chunks.append(line)
    REPORT.write_text('\n\n'.join(chunks)+'\n',encoding='utf-8')
    # Standalone report: embedded figures, no network dependencies.
    cards=''.join(f'<option value="{sym}">{sym}</option>' for sym in s.SYMBOLS)
    trs=[]
    for sym in s.SYMBOLS:
        m=money_for(money,sym); st=money_for(money,sym,True)
        trs.append(f"<tr><th>{sym}</th><td>{html.escape(p.LABELS[seq[sym].split(':')[2]])}</td><td>${fmt(m['ending_usd'])}</td><td>${fmt(st['ending_usd'])}</td><td>{m['trades']}</td><td>{fmt(m['max_hourly_dd_pct'])}%</td></tr>")
    table_rows=[]
    for r in late:
        table_rows.append(f'<tr data-symbol="{r["symbol"]}" data-mode="{r["config"].split(":")[2]}"><th>{r["symbol"]}</th><td>{html.escape(label(r["config"]))}</td><td>{r["n"]}</td><td>{fmt(r["net_r"],3)}</td><td>{fmt(r["stress_r"],3)}</td><td>{fmt(r["ci_low"],3)}…{fmt(r["ci_high"],3)}</td></tr>')
    svg=(ASSETS/'profitability.svg').read_text(encoding='utf-8'); svg=svg[svg.index('<svg'):]
    examples=(ASSETS/'entry_examples.svg').read_text(encoding='utf-8'); examples=examples[examples.index('<svg'):]
    page='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Развороты после тренда · Time Pattern Lab</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#182943;font:16px/1.6 system-ui,Segoe UI,sans-serif}main{max-width:1180px;margin:auto;padding:42px 24px}header{background:#152b48;color:white;padding:40px;border-radius:22px}h1{font-size:38px;line-height:1.15;margin:12px 0}h2{font-size:25px;margin:0 0 16px}p{max-width:950px}.eyebrow{color:#b8cdf2;font-size:13px;letter-spacing:.12em}.badge{display:inline-block;background:#fae4b7;color:#774e13;padding:5px 12px;border-radius:25px;font-size:13px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:22px 0}.card,section{background:white;border:1px solid #e0e6ef;border-radius:17px;padding:25px}.card b{font-size:31px;display:block}.muted,small{color:#607089}section{margin:20px 0}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:13px 10px;border-bottom:1px solid #e4e9f1}thead{background:#eef3fa;color:#465e7a}td:nth-last-child(-n+4){font-variant-numeric:tabular-nums}select{padding:10px 15px;border:1px solid #bac9dc;border-radius:9px;margin-right:12px;background:white;color:#18375c;font-size:15px}.scroll{overflow:auto}svg{width:100%;height:auto}.notice{border-left:4px solid #c88428;padding:9px 18px;background:#fff8ec}a{color:#285bb6}details{margin-top:15px}summary{cursor:pointer;font-weight:600}.rules{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.step{padding:20px;background:#eff4fc;border-radius:12px}.step b{display:block;margin-bottom:8px}footer{padding:15px;color:#607089;font-size:13px}@media(max-width:720px){h1{font-size:28px}header{padding:25px}.cards,.rules{grid-template-columns:1fr}main{padding:18px 12px}section{padding:17px}}</style>
<main><header><div class="eyebrow">TIME PATTERN LAB · 08 СЕНТЯБРЯ 2026</div><h1>Развороты после тренда</h1><p>Средний или сильный тренд → откат → подтверждение. Проверка отдельно по семи мажорам, с расходами и реальным минимальным лотом.</p><span class="badge">Прибыльное преимущество пока не подтверждено</span></header>
<div class="cards"><div class="card"><b>7 пар × 40</b><span class="muted">вариантов на каждую пару</span></div><div class="card"><b>$1 027,08</b><span class="muted">USDCHF за год из $1 000</span></div><div class="card"><b>0</b><span class="muted">независимых подтверждений</span></div></div>
<section><h2>Что заслуживает дальнейшей проверки</h2><p>USDCHF: после среднего тренда и слома структуры получился небольшой плюс за последний год, в том числе при повышенных расходах. Но весь период с 2024 года около нуля. EURUSD дал плюс за год, который исчезает при повышенных расходах.</p><p class="notice">Эти результаты не дают готовой доходной стратегии. Цель $2 000 за год не достигнута. Короткий тиковый плюс USDCHF основан всего на шести событиях.</p></section>
<section><h2>Исполнимая последовательность</h2><div class="rules"><div class="step"><b>1 · Тренд 24 часа</b>Движение 3–5 ATR; большая часть движения распределена между свечами.</div><div class="step"><b>2 · Откат и слом</b>После роста: откат ≥0,75 ATR и закрытие ниже минимума предыдущих шести свечей.</div><div class="step"><b>3 · Следующее открытие</b>SHORT после закрытия сигнала. После падения правила зеркальны: LONG.</div></div><p class="muted">Это правило последовательности USDCHF / EURUSD. Стоп 2 ATR, цель 2 R, до 12 часов, закрытие в 22:00 брокера. В исследовании также проверены неудачное обновление, ретест, два закрытия за SMA12 и удержание до 36 часов.</p></section>
<section><h2>Если начать с $1 000</h2><p class="muted">21.08.2025–21.08.2026 · риск до 1% · каждая пара — отдельный счёт. Дополнительный выбор последовательностей по разработке; немедленный вход исключён.</p><div class="scroll"><table><thead><tr><th>Пара</th><th>После среднего тренда 24ч</th><th>Счёт</th><th>Расходы ↑</th><th>Сделок</th><th>Просадка</th></tr></thead><tbody>__ROWS__</tbody></table></div><p>Совместный счёт семи последовательностей: <b>$982,64</b>, повышенные расходы: <b>$819,98</b>. Общая часовая просадка: 17,28%.</p></section>
<section><h2>Кривые счёта</h2>__SVG__</section><section><h2>Исторические примеры входа</h2>__EXAMPLES__</section>
<section><h2>Все варианты: поздний период</h2><p class="muted">2024–20.08.2026; USDCAD с 2025. EV в единицах риска R после расходов. Эти строки показывают все результаты, включая неудачные и малые выборки; их сортировка по поздней прибыли была бы новым подбором.</p><label>Пара <select id="symbol"><option value="">Все пары</option>__OPTIONS__</select></label><label>Вход <select id="mode"><option value="">Все входы</option><option value="fade">Сразу против тренда</option><option value="structure">Слом структуры</option><option value="failed_renewal">Неудачное обновление</option><option value="break_retest">Ретест</option><option value="two_closes">Два закрытия за SMA12</option></select></label><p id="count" class="muted" aria-live="polite"></p><div class="scroll"><table id="variants"><thead><tr><th>Пара</th><th>Правило</th><th>N</th><th>EV, R</th><th>Расходы ↑, R</th><th>95% CI</th></tr></thead><tbody>__ALL__</tbody></table></div></section>
<section><h2>Как это работает в программе</h2><p>Выберите <b>«Развороты после тренда (H1, без SL/TP)»</b>, затем H1 и нужные пары. В таблице будет EV на выбранном горизонте, размер выборки и Train / Validation / Test. Кнопка отчёта открывает эту страницу.</p><p>Годовые кривые здесь рассчитаны отдельно со стопами, лотами и расходами. Автоторговля из нового исследовательского режима заблокирована.</p><details><summary>Методика и границы вывода</summary><p>Разработка: 2018–2023, три двухлетних этапа. На USDCAD нет собственного периода разработки. Основной выбор часто предпочитал немедленный вход; его общий счёт дал $850,86. Показанная выше подборка последовательностей — дополнительный анализ с выбором по разработке, не независимое подтверждение.</p><p>1 bp спред обычно, 10 bp в час 00:00; повышенные расходы: спред ×3, комиссия $14 вместо $7 за лот, проскальзывание 1 вместо 0,5 bp. Плата переноса сценарная, исторические свопы не восстановлены. Просадка часовая. История уже использовалась в других исследованиях.</p><p>48 денежных сценариев сверены. 257 тестов прошли, Release x64 собран. Полный протокол и все данные сохранены в проекте.</p></details><p><a href="trend_reversal_2026-09-08.md">Полный отчёт с источниками и правилами</a> · <a href="../research/trend_reversal_2026-09-08/late_all.csv">Все результаты CSV</a> · <a href="../research/trend_reversal_2026-09-08/sequence_money.json">Денежные сценарии</a></p></section><footer>Time Pattern Lab · исследовательская оценка · часы брокера · торговые заявки не отправлялись</footer></main>
<script>const selects=[document.querySelector('#symbol'),document.querySelector('#mode')];function filter(){let n=0;for(const row of document.querySelectorAll('#variants tbody tr')){const show=(!selects[0].value||row.dataset.symbol===selects[0].value)&&(!selects[1].value||row.dataset.mode===selects[1].value);row.hidden=!show;if(show)n++}document.querySelector('#count').textContent='Показано вариантов: '+n;}selects.forEach(s=>s.addEventListener('change',filter));filter();</script></html>'''
    page=page.replace('__ROWS__',''.join(trs)).replace('__ALL__',''.join(table_rows)).replace('__OPTIONS__',cards).replace('__SVG__',svg).replace('__EXAMPLES__',examples)
    HTML.write_text(page,encoding='utf-8'); print('REPORT',REPORT,'HTML',HTML)


if __name__=='__main__': main()
