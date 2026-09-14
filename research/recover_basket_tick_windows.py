"""Fetch only mismatched half-hour windows from MT5 into research overlays."""
import collections
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from research import tick_check_frozen_basket as study


def main():
    signals,bars,lookup,settings=study.prepare_signals();root=Path(settings['tick_store_path'])
    excluded=json.loads((study.OUTPUT/'excluded_signals.json').read_text(encoding='utf-8'))
    targets={(x['symbol'],x['scheduled'][:10]) for x in excluded}
    snapshot=json.loads((study.OUTPUT/'contract_snapshot.json').read_text(encoding='utf-8'))
    output=study.OUTPUT/'recovered_windows';output.mkdir(exist_ok=True)
    ok,messages=study.old.e.initialize_ic_markets_mt5()
    if not ok:raise RuntimeError('; '.join(messages))
    audit=[]
    try:
        for symbol,date in sorted(targets):
            day=study.ms(date);file=study.indexed_files(root,symbol,date,date)[0][1]
            tape=study.load_tape(file);tick_size=snapshot['contracts'][symbol]['trade_tick_size']
            _,bad=study.audit_tape(tape,lookup[symbol],tick_size,day)
            related=[x for x in signals if x['symbol']==symbol and study.iso(x['scheduled'])[:10]==date]
            windows=sorted(t for t in bad if any(x['scheduled']<=t<x['deadline'] for x in related))
            for t in windows:
                start=datetime.fromtimestamp(t/1000,timezone.utc);end=datetime.fromtimestamp((t+study.STEP-1)/1000,timezone.utc)
                ticks=study.old.e.mt5.copy_ticks_range(symbol,start,end,study.old.e.mt5.COPY_TICKS_ALL)
                record=dict(symbol=symbol,start=study.iso(t),end_exclusive=study.iso(t+study.STEP),rows=0,accepted=False)
                if ticks is not None and len(ticks):
                    valid=(ticks['time_msc']>=t)&(ticks['time_msc']<t+study.STEP)&(ticks['bid']>0)&(ticks['ask']>=ticks['bid'])
                    ticks=ticks[valid];record['rows']=len(ticks)
                    if len(ticks):
                        bid=ticks['bid'];row=lookup[symbol][t]
                        error=max(abs(v-row[k]) for v,k in zip((bid[0],bid.max(),bid.min(),bid[-1]),('open','high','low','close')))
                        record['max_ohlc_error_ticks']=float(error/tick_size)
                        if error<=3.01*tick_size:
                            file=output/f'{symbol}_{t}.npz'
                            np.savez_compressed(file,time=ticks['time_msc'],bid=ticks['bid'],ask=ticks['ask'])
                            record.update(accepted=True,file=str(file))
                audit.append(record);print(symbol,record['start'],record['rows'],record['accepted'],flush=True)
    finally:study.old.e.mt5.shutdown()
    study.dump(study.OUTPUT/'recovery_audit.json',dict(source='ICMarketsSC-Demo via MT5 COPY_TICKS_ALL',windows=audit))


if __name__=='__main__':main()
