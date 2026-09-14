"""Publish local interactive research report; benchmark comparison is diagnostic."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import ev_pattern_study as study, alternative_pattern_search_v6 as stats
from bridge import ev_patterns as detector


def read(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        result=list(csv.DictReader(f))
    for row in result:
        for key,value in row.items():
            try:
                row[key]=float(value)
            except (ValueError,TypeError):
                if value in ("True","False"):
                    row[key]=value=="True"
    return result


def main():
    out=study.OUT
    development=read(out/"development.csv")
    periods=read(out/"all_periods.csv")
    metrics=read(out/"selected_metrics.csv")
    diagnostics=read(out/"diagnostics.csv")
    coverage=read(out/"coverage.csv")
    selection=json.loads((out/"selection.json").read_text(encoding="utf-8"))
    new=read(out/"selected_trades.csv")
    old=read("research/alternative_patterns_v6_2026-09-04/observations.csv")
    # Common D1 late interval determined by the existing new-study boundaries.
    first=next(r["boundaries"].split("/")[3] for r in coverage if r["tf"]=="D1")
    from datetime import datetime
    cutoff=int(datetime.fromisoformat(first).timestamp()*1000)
    identities=[("D1:base","Ранее: большая D1-свеча → продолжение, 2 дня"),
                ("D1:short","Ранее: та же конструкция, только SHORT, 2 дня"),
                ("D1:vol_med1","Ранее: та же конструкция + объём ≥ медианы, 2 дня")]
    identities += [(k,"Новое: "+detector.FAMILIES[k.split(":")[1][3:].rsplit("_",1)[0]]) for k in selection["top5"]]
    compared=[]
    for key,label in identities:
        source=old if not key.startswith("D1:ev_") else new
        events=[e for e in source if e["variant"]==key and e["entry_ms"]>=cutoff and e["exit_ms"]<=study.calendar.CUTOFF]
        for e in events:
            # CSV conversion would turn "2024" into 2024.0; month stays text.
            e["year"]=str(int(e["year"]))
        lo,hi=study.ci(events)
        ranked=sorted(events,key=lambda e:e["net_atr"],reverse=True)
        stressed=study.describe(ranked[max(1,math.ceil(.05*len(events))):])
        compared.append({"variant":key,"label":label,"start":first,"end":"2026-08-27",**study.describe(events),
                         "ci2_low":lo,"ci2_high":hi,"net2_without_top5pct":stressed["net2_atr"]})
    stats.write_csv(out/"benchmark_comparison.csv",compared)
    lines=["# EV: сравнение с прежними кандидатами", "", f"Общий поздний интервал D1: **{first[:10]}–26.08.2026**. Это описательная постпроверка уже известных правил, без изменения замороженного отбора. Прежние и новые правила не считаются независимыми подтверждениями друг друга.", "",
           "| Правило | N | Net win % | EV ATR | EV2 ATR | CI95 EV2 | EV2 без лучших 5% |", "|---|---:|---:|---:|---:|---|---:|"]
    for r in compared:
        lines.append(f"| {r['label']} (`{r['variant']}`) | {r['n']} | {r['net_hit_pct']:.2f} | {r['net_atr']:+.4f} | {r['net2_atr']:+.4f} | {r['ci2_low']:+.4f}…{r['ci2_high']:+.4f} | {r['net2_without_top5pct']:+.4f} |")
    lines += ["", "По этой исторической диагностике прежнее семейство продолжения большой D1-свечи имеет более высокий EV и лучше переносит удаление лучших сделок, чем новые кандидаты. Базовое правило и объёмный вариант почти полностью пересекаются; это одна исследовательская гипотеза. Объёмный фильтр ранее не показал доказанного улучшения базового правила после поправки на множественный выбор.", "",
              "Общий интервал устраняет разницу дат, но не неодинаковый процесс поиска и исполнения: прежняя v6 имеет собственные правила допуска окон. Спред, комиссия и проскальзывание взяты из одинакового снимка; swap и точное историческое исполнение не восстановлены. CI индивидуальные, условные на уже выбранных правилах. Это не доказательство прибыли в будущем и не новый допуск к торговле."]
    Path("reports/ev_benchmark_comparison_2026-09-05.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    payload=stats.clean_json({"development":development,"periods":periods,"metrics":metrics,"diagnostics":diagnostics,
                              "selection":selection,"compared":compared,"families":detector.FAMILIES})
    template=Path("research/ev_report_template.html").read_text(encoding="utf-8")
    html=template.replace("__REPORT_DATA__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    target=Path("reports/ev_patterns_2026-09-05.html")
    target.write_text(html,encoding="utf-8")
    print(target)


if __name__=="__main__":
    main()
