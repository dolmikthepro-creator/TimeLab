import unittest
import copy
import numpy as np
from research import ev_reliability_engine as e,ev_relative_strength_study as rel,ev_slow_momentum_study as slow


def relative_fixture(n=500):
    start=int(np.datetime64('2019-01-01','ms').astype(np.int64));data={}
    slopes=(-.0004,.00002,-.001,.00004,.00001,.00003)
    for s,slope in zip(e.FX,slopes):
        bars=[]
        for i in range(n):
            op=float(np.exp(slope*i));cl=float(np.exp(slope*(i+1)))
            bars.append({'time':start+i*e.HOUR,'open':op,'close':cl,'high':max(op,cl)+.0005,'low':min(op,cl)-.0005,'volume':100.})
        a=e.common.arrays_from_bars(bars)
        data[s]={'h1':a,'bad':np.zeros(n,dtype=int),'events':{1:{}}}
    return data


class RelativeSlowTests(unittest.TestCase):
    def test_usd_base_direction_is_inverted_for_foreign_currency_strength(self):
        data=relative_fixture();rel.install_events(data)
        momentum=data['USDJPY']['events'][1]['relative_momentum_24']
        reversal=data['USDJPY']['events'][1]['relative_reversal_24']
        self.assertGreater(len(momentum),0)
        self.assertTrue(all(x['side']==-1 for x in momentum))
        self.assertTrue(all(x['side']==1 for x in reversal))

    def test_relative_events_use_only_completed_prices(self):
        short=relative_fixture(350);long=relative_fixture(500)
        rel.install_events(short);rel.install_events(long)
        boundary=short[e.FX[0]]['h1']['time'][-1]
        for symbol in e.FX:
            for family,events in short[symbol]['events'][1].items():
                self.assertEqual(events,[x for x in long[symbol]['events'][1][family] if x['available_ms']<=boundary])

    def test_missing_synchronized_quote_prevents_event(self):
        data=relative_fixture();tm=data[e.FX[0]]['h1']['time'];missing=int(tm[np.flatnonzero((tm//e.HOUR%24==12)&(np.arange(len(tm))>130))[0]])
        s=e.FX[0];i=int(np.searchsorted(tm,missing))
        data[s]['h1']={k:np.delete(v,i) for k,v in data[s]['h1'].items()};data[s]['bad']=np.zeros(len(tm)-1,dtype=int)
        rel.install_events(data)
        self.assertFalse(any(x['available_ms']==missing for d in data.values() for events in d['events'][1].values() for x in events))

    def test_daily_aggregation_rejects_daily_placeholders(self):
        start=int(np.datetime64('2019-01-01','ms').astype(np.int64))
        bars=[{'time':start+i*e.DAY,'open':1.,'close':1.,'high':1.1,'low':.9,'volume':100.} for i in range(30)]
        self.assertEqual(slow.daily_bars(bars),[])

    def test_daily_aggregation_handles_gold_rollover_hour(self):
        start=int(np.datetime64('2019-01-01','ms').astype(np.int64))
        bars=[{'time':start+i*e.HOUR,'open':1.,'close':1.01,'high':1.02,'low':.99,'volume':100.} for i in range(24) if i!=23]
        rows=slow.daily_bars(bars)
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['volume'],2300.);self.assertEqual(rows[0]['time'],start)


if __name__=='__main__':unittest.main()
