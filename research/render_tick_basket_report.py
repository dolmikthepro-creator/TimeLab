"""Render the completed tick replay, without touching its selection or results."""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'reports/tick_basket_2026-09-14'


def main():
    summary=json.loads((OUTPUT/'summary.json').read_text(encoding='utf-8'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,dd)=plt.subplots(2,1,figsize=(12,7.5),sharex=True,gridspec_kw={'height_ratios':[3,1]},layout='constrained')
    fig.patch.set_facecolor('#f8fafc')
    for mode,label,color,style in [('candle_sl_tp','Свечи, SL + TP','#94a3b8','--'),
                                   ('tick_time_lots','Тики, выход по времени','#9675b6','-'),
                                   ('tick_sl_tp_lots','Тики, SL + TP','#087f8c','-')]:
        with (OUTPUT/f'{mode}_equity.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f,delimiter=';'))
        dates=[datetime(2026,4,1,tzinfo=timezone.utc)]+[datetime.fromtimestamp(int(x['time_ms'])/1000,timezone.utc) for x in rows]
        equity=[5000.]+[float(x['equity']) for x in rows]
        drawdown=[0.]+[-float(x['drawdown_pct']) for x in rows]
        r=summary['scenarios'][mode]
        ax.plot(dates,equity,color=color,linestyle=style,linewidth=1.6,label=f'{label}: ${r["ending_equity"]:,.0f} ({r["return_pct"]:+.2f}%)')
        dd.plot(dates,drawdown,color=color,linestyle=style,linewidth=1.)
    ax.set_title('Проверка корзины на тиках: апрель–сентябрь 2026',loc='left',fontsize=17,fontweight='bold',pad=19)
    ax.text(0,1.015,'Старт $5 000 • маржа до 1% капитала • плечо 1:100 • тиковые варианты учитывают шаг лота',transform=ax.transAxes,color='#475569',fontsize=10)
    ax.axhline(5000,color='#cbd5e1',linewidth=.7);ax.set_ylabel('Капитал с открытыми позициями, $')
    dd.set_ylabel('Просадка, %');ax.legend(loc='upper left',frameon=False)
    dd.xaxis.set_major_locator(mdates.MonthLocator());dd.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    for a in (ax,dd):a.grid(alpha=.2);a.set_facecolor('white')
    fig.supxlabel('Исходная шкала времени терминала. Реальные Bid/Ask; комиссия $7/лот и проскальзывание — модельные.',fontsize=9,color='#475569')
    fig.savefig(OUTPUT/'equity_curve.png',dpi=170);fig.savefig(OUTPUT/'equity_curve.svg');plt.close(fig)


if __name__=='__main__':main()
