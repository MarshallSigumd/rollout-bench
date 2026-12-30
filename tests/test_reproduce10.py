import json
import unittest
from xml.etree import ElementTree
from rollout_bench.verify10 import costs, check_ratio
from rollout_bench.reproduce10 import GATES
from rollout_bench.figures10 import savings, timeline
from rollout_bench.page10 import archive


class Derived(unittest.TestCase):
    def test_transfers(self):
        rows=[80,-112,112,16,0,0,-32,-64]
        self.assertEqual(costs(rows), dict(G=208,C=208,net=0,changed=6,harmed=3,worst=112))
        with self.assertRaises(ValueError):
            costs(rows[1:])

    def test_zero(self):
        v=costs([-16]+[0]*7)
        self.assertEqual(v["net"],-16)
        check_ratio(dict(ratio=""),v["G"],v["C"])
        with self.assertRaises(ValueError):
            check_ratio(dict(ratio="0"),0,16)

    def test_no_trials(self):
        r=json.loads(GATES.read_bytes())
        self.assertTrue(r["mechanism_only"]["retained"])
        self.assertFalse(r["device"]["qualified"])
        for row in r["stages"].values():
            self.assertIsNone(row["rate"])
            self.assertIsNone(row["effect"])
            self.assertFalse(any(row["actual"].values()))

    def test_charts(self):
        for data in (savings(),timeline()):
            doc=ElementTree.fromstring(data)
            self.assertEqual(doc.attrib["role"],"img")
            self.assertNotIn(b"<script",data)
            self.assertNotIn(b"href=",data)

    def test_exhibits(self):
        rows=archive()
        tie=rows["813-fixed3-hard"]["pairs"]["original|stable"]
        self.assertEqual([tie[k] for k in ("net","linked_G","linked_C","worst")],[0,96,208,112])
        null=rows["810-rotate0-affinity"]["pairs"]["original|depth"]
        self.assertTrue(null["first_victims"])
        self.assertFalse(null["first_effect"])
        self.assertEqual(null["changed"],0)
        shift=rows["810-fixed0-V"]["pairs"]["depth|coverage"]
        self.assertEqual((shift["G"],shift["C"]),(80,80))
