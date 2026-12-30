"""Device-independent negative controls and exact R9 decision boundaries."""
import unittest
from unittest.mock import patch

from rollout_bench import study8, study9, engine9, client9, matrix9, stats9, audit9, protect9, replay9


def example():
    return dict(job="test",case="fixed",strategy="A0",pos=0,clean=False,flags="proc_mib",
                mode="off",client="affinity",safe=True,refill=1600,first_p95=100,second_p95=100,
                steps=514,last=321,last_ms=4216,end_ms=7400,makespan_s=7.40,output_tokens_s=273,
                corrected=274,four_output_steps=328,four_decode_steps=326,peak_person=256,
                prefill=4900,direct=False,shadow_ok=True,net_saved=0,lost=75)


class Study9Test(unittest.TestCase):
    def test_success(self):
        a = example()
        b = dict(a,strategy="A1",pos=1,mode="original",refill=1280,steps=522,net_saved=16,direct=True)
        self.assertTrue(stats9.paired(a,b)["success"])
        for changes in (dict(safe=False),dict(shadow_ok=False),dict(steps=523),dict(direct=False),
                        dict(net_saved=0),dict(refill=1281),dict(mode="off")):
            self.assertFalse(stats9.paired(a,dict(b,**changes))["success"])
        self.assertFalse(stats9.paired(dict(a,mode="original"),b)["success"])
        both = stats9.paired(dict(a,refill=0),dict(b,refill=0))
        self.assertFalse(both["success"])
        self.assertIsNone(both["refill_ratio"])

    def test_batch(self):
        a = example()
        r = stats9.paired(a,dict(a,last=323,steps=516,first_p95=105))
        rows = [r]*3+[dict(r,last_delta=8)]
        self.assertTrue(stats9.guards(rows,True)["passed"])
        self.assertFalse(stats9.guards(rows+[dict(r,last_delta=9)],True)["passed"])
        self.assertFalse(stats9.guards([dict(r,second_p95_ratio=1.051)]*4,False)["passed"])
        self.assertFalse(stats9.guards([dict(r,refill_ratio=1.0001)]*4,True)["passed"])
        self.assertFalse(stats9.guards([dict(r,refill_ratio=None)]*4,True)["passed"])
        self.assertEqual(len(stats9.resampling(4)),256)
        lo,hi = stats9.exact(12,16)
        self.assertAlmostEqual(lo,.476,places=3)
        self.assertAlmostEqual(hi,.927,places=3)

    def test_observer(self):
        d = dict(used=98,preemptions=0,progress={"17":0,"19":18})
        with self.assertRaises(ValueError):
            client9.owners(d,[17],120)
        for v in [None,dict(d,used=121),dict(d,preemptions=1)]:
            with self.assertRaises((TypeError,ValueError)):
                client9.owners(v,[17,19],120)
        client9.owners(d,[17,19],120)
        row = dict(ns=10,until=20,pid=13,path=[[13,12,6],[12,11,5]],count=1,unit="MiB",mib=None)
        self.assertEqual(engine9.check_tree(row,12),[13,12,6])
        for bad in (dict(row,pid=11),dict(row,count=2),dict(row,until=9),dict(row,path=[])):
            with self.assertRaises(ValueError):
                engine9.check_tree(bad,12)

    def test_mapping_and_lottery(self):
        for arm,(client,mode) in client9.CELLS.items():
            v = protect9.config9("test",arm)
            self.assertEqual((v["client"],v["mode"]),("H" if client=="hard" else "A",mode))
        self.assertEqual(len(list(matrix9.templates())),22)
        for i in range(8):
            trials = matrix9.design(dict(seed=i,order_seed=i+4,coins=[i%2,1-i%2]*16))
            main = [u for u in trials.values() if u["series"]=="confirm"]
            self.assertEqual(sum(g["groups"][0][0][1].startswith("fixed") for g in main),8)
            for trial in main:
                for g in trial["groups"]:
                    self.assertEqual(g[0][2],"A1" if (g[0][1].startswith("fixed")==bool(i%2)) else "A0")

    def test_old_contract(self):
        # Exercise analysis code on historical bytes without pretending they have R9 clocks.
        p,plans = study8.verify()
        dest = study8.ROOT8/"dev-00/attempt-000"
        meta = study9.read(dest/"manifest.json")
        for arm,code in [("affinity","A0"),("hard","H1")]:
            label = "810-fixed0-"+arm
            raw = study9.load(dest/"raw"/(label+".json.gz"))
            plan = plans["fixed0"]
            w,calls,_,rows = client9.validate(raw,meta,p["cases"]["fixed0"],plan,True)
            raw["strategy"] = code
            with patch.object(audit9,"timeline",return_value=[]), \
                    patch.object(protect9,"assert_config9",return_value={"guard_ns":0}), \
                    patch.object(replay9,"audit_window",replay9.audit_legacy):
                ev = audit9.endpoints(w,raw,calls,rows,plan,True)
            self.assertEqual(w["floor"],1168)
            self.assertEqual(w["refill"],1536 if code=="A0" else 1408)
            self.assertEqual(ev["physical"]["measured_waiters"],False)
            self.assertEqual(w["different_client"],0)


if __name__=="__main__":
    unittest.main()
