import unittest
import base64
from rollout_bench.idle10 import device, process, running, DIST


def row(s):
    return dict(stdout=s,rc=0,error=None,lines=len(s.splitlines()),stderr="",
                stdout_b64=base64.b64encode(s.encode("utf-16-le")).decode())


class Capability(unittest.TestCase):
    def test_running(self):
        self.assertTrue(running(row(DIST+"\r\n")))
        self.assertFalse(running(row(DIST+"X")))
        self.assertFalse(running(dict(row(DIST),rc=1)))

    def test_distinct(self):
        s = "GPU-"+"a"*36+", NVIDIA RTX, 100, 123.4, WDDM"
        self.assertEqual(device(row(s),"host")[1]["mib"],100)
        self.assertIsNone(device(row(s+"\n"+s),"host")[0])
        self.assertIsNone(device(row("unknown"),"host")[0])

    def test_redaction(self):
        _, summary = process(row("42, [N/A]"),True)
        self.assertNotIn("pids",summary)
        self.assertEqual(summary["memory_fields"],0)
        self.assertIsNotNone(process(row("42, ?"),True)[1]["parse_error"])
        self.assertEqual(process(row(""),False)[1]["count"],0)
