import math
import unittest
from unittest.mock import patch
import numpy as np
from bridge import ev_patterns as detector, mt5_time_pattern_bridge as bridge
from research import ev_pattern_study as study


def fixture():
    rng = np.random.default_rng(331)
    c = 100 + np.cumsum(rng.normal(0, .5, 360))
    o = np.r_[100., c[:-1]]
    return [{"time": 1704067200000+i*3600000,"open":float(o[i]),"close":float(c[i]),
             "high":float(max(o[i],c[i])+.2),"low":float(min(o[i],c[i])-.2),"volume":100.} for i in range(len(c))]


class EVTests(unittest.TestCase):
    def test_prefix_causality(self):
        bars=fixture()
        all_events=detector.detect(bars,60)
        self.assertGreater(len(all_events),10)
        for end in (75,120,200,300):
            self.assertEqual(detector.detect(bars[:end],60),[e for e in all_events if e["signal_index"]<end])

    def test_mirror_symmetry(self):
        bars=fixture()
        mirror=[{**b,"open":200-b["open"],"close":200-b["close"],"high":200-b["low"],"low":200-b["high"]} for b in bars]
        left=[(e["signal_index"],e["family"],-e["prediction"]) for e in detector.detect(bars,60)]
        right=[(e["signal_index"],e["family"],e["prediction"]) for e in detector.detect(mirror,60)]
        self.assertEqual(left,right)

    def test_gap_blocks_local_signal(self):
        bars=fixture()
        index=detector.detect(bars,60)[10]["signal_index"]
        for b in bars[index:]:
            b["time"]+=3600000
        self.assertFalse(any(e["signal_index"]==index for e in detector.detect(bars,60)))

    def test_low_win_rate_positive_ev_is_not_rejected(self):
        events=[]
        for split in range(3):
            for symbol in study.calendar.SYMBOLS:
                for i in range(30):
                    net=3. if i%3==0 else -1.
                    events.append({"split":split,"symbol":symbol,"gross_atr":net+.1,"net_atr":net,
                                   "net2_atr":net-.1,"net_bps":net})
        # Rank must not inspect even extreme OldTest results.
        rows=study.rank_development({"H1:test:h1":events+[dict(events[0],split=3,net_atr=-1e9,net2_atr=-1e9)]})
        self.assertLess(rows[0]["net_hit_pct"],50)
        self.assertTrue(rows[0]["economic_gate"])
        self.assertAlmostEqual(rows[0]["net_atr"],1/3)

    def test_execution_and_phase_purge(self):
        bars=fixture()
        bounds=tuple(bars[i]["time"] for i in (0,100,200,300))+(bars[-1]["time"]+3600000,)
        result=study.observations_for(bars,detector.detect(bars,60),"H1","EURUSD",bounds,1.)
        self.assertTrue(any(result.values()))
        for values in result.values():
            last=-1
            for e in values:
                self.assertGreaterEqual(e["entry_ms"],last)
                self.assertLess(e["signal_ms"],e["entry_ms"])
                self.assertLessEqual(e["exit_ms"],bounds[e["split"]+1])
                self.assertAlmostEqual(e["net_atr"]-e["net2_atr"],e["cost_atr"])
                last=e["exit_ms"]

    def test_routing_and_autotrade_block_even_forged_status(self):
        self.assertIs(bridge.analysis_function_for("ev_patterns"),bridge.analyze_ev_symbol)
        candidate={"analysis_mode":"time_windows","backtest_status":"valid","backtest_strength":"confirmed",
                   "backtest_exit_mode":"fixed_tp","strategy_schema_version":bridge.STRATEGY_SCHEMA_VERSION,
                   "backtest_signature":"test-signature","backtest_sl_atr":1.,"backtest_tp_atr":2.}
        self.assertTrue(bridge.candidate_is_autotrade_eligible(candidate))
        candidate["analysis_mode"]="ev_patterns"
        self.assertFalse(bridge.candidate_is_autotrade_eligible(candidate))
        self.assertEqual(bridge.candidate_type(candidate),"ev_patterns")

    def test_ev_rank_never_uses_hit_rate_or_test(self):
        candidate={"analysis_mode":"ev_patterns","in_obs":60,"validation_obs":25,
                   "ev_in_usd":1.,"ev_validation_usd":2.,"validation_rate":30.,"ev_oos_usd":-1000.}
        other={**candidate,"validation_rate":90.,"ev_oos_usd":100000.}
        self.assertEqual(bridge.result_rank_key(candidate),bridge.result_rank_key(other))
        self.assertGreater(bridge.result_rank_key(candidate),bridge.result_rank_key({**other,"ev_in_usd":-.1}))

    def test_app_handler_and_both_directions(self):
        settings=bridge.read_settings(study.Path("tests/fixtures/smoke_settings.json"))
        settings.update(local_horizon_min_bars=1,local_horizon_max_bars=1,analysis_mode="ev_patterns")
        with patch.object(bridge,"SUPPRESS_PROGRESS",True):
            rows,_=bridge.analyze_ev_symbol("EURUSD","fixture","H1",fixture(),settings)
        self.assertTrue(rows)
        self.assertTrue(any(r["direction"]=="BOTH" for r in rows))
        self.assertTrue(all(r["analysis_mode"]=="ev_patterns" and r["backtest_sl_atr"]=="" for r in rows))


if __name__=="__main__":
    unittest.main()
