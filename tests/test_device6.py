"""Boundary checks for device telemetry and interrupted comparisons."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from rollout_bench.audit6 import excluded_capture
from rollout_bench.device6 import components,describe,host_windows,occupancy
from rollout_bench.host6 import FIELDS
from rollout_bench.study3 import save
from rollout_bench.study5 import sha


class TestDevice6(unittest.TestCase):
    def test_no_inflight_excludes_overlapping_and_future_arrivals(self):
        def call(ready,start,end,turn):
            return dict(ready_s=ready,start_s=start,end_s=end,turn=turn)
        rows=[call(0,1,3,1),call(1,2,4,1),call(5,6,7,2),call(6,7,8,1)]
        times=occupancy(rows,8)
        self.assertEqual(times["no_inflight_ms"],3000)
        self.assertEqual(times["waiting_no_inflight_ms"],2000)
        self.assertEqual(times["first_no_inflight_ms"],1000)
        self.assertAlmostEqual(times["mean_inflight"],.75)
        with self.assertRaisesRegex(ValueError,"incomplete client timeline"):
            occupancy(rows,9)

    def test_host_continuation(self):
        def stamp(t):
            return f"2026-12-28T12:35:{t:06.3f}+00:00"
        def sample(t):
            return stamp(t)+","+stamp(t)+",45,60,1200,5100,80\n"
        def span(a,b):
            return dict(phase="formal",job="j",launch="j-00",window="window",role="test",
                        scenario="abc",strategy="tide",flag=0,sample_timeout=1,max_gap_ms=1230,
                        start_utc=stamp(a),end_utc=stamp(b),observed_s=0,board_intervals_s=1)
        with TemporaryDirectory() as d:
            path=Path(d)/"host.csv"
            header=",".join(FIELDS)+"\n"
            path.write_text(header+sample(1)+sample(1.5))
            (Path(d)/"host1.csv").write_text(header+sample(2)+sample(2.5))
            a,b,c=host_windows(path,[span(0,.5),span(.9,2.9),span(1.9,2.6)])
            self.assertIsNone(a["host_fraction"])
            self.assertEqual(a["sources"],[])
            self.assertAlmostEqual(b["busy_s"],.8)
            self.assertAlmostEqual(b["host_fraction"],.5)
            self.assertEqual(c["sources"],["host1.csv"])
            self.assertEqual(c["n"],2)

    def test_elapsed_time_decomposition(self):
        def row(name,sec,steps):
            return dict(job="core",model="qwen",scenario="four",repeat=100,strategy=name,
                        launch="core-00",attempt=0,output_tokens=2048,plan_hash="same",
                        fixed=True,position=1,order6="same",step6="a",steps=steps,flag=0,
                        ref_speed=245,makespan_s=sec,output_tokens_s=2048/sec,
                        warnings=[],gpu_missing=0,util_missing=0,gaps_over_400ms=0,live_missing=0,
                        sample_timeout=0,observed_s=sec,board_busy_s=sec*.7,
                        power_w=44,sm_mhz=1500,gpu_peak=4000,temperature_c=58,memory_stall=0,
                        max_gap_ms=195,client_ms=90,decisions_ms=4,scheduled_tokens=4000,prefill=2000,
                        kv_active_blocks_peak=140,scheduler_preemptions=0,rescheduled_tokens=0)
        a,b=row("tide",8,500),row("baseline",10,700)
        values=list(components([a,b]))
        self.assertAlmostEqual(values[0]["step_factor"],1.4)
        self.assertAlmostEqual(values[0]["speed_ratio"],1.25)
        self.assertEqual(next(describe(values))["shape_n"],0)
        b.update(steps=500,sample_timeout=1,warnings=["GPU sample: TimeoutExpired"])
        pair=next(describe(list(components([a,b]))))
        self.assertEqual(pair["trace_n"],1)
        self.assertEqual(pair["clean_sensors_n"],0)
        b.update(output_tokens=1024)
        with self.assertRaises(ValueError):
            list(components([a,b]))

    def test_interrupted_inventory(self):
        with TemporaryDirectory() as d:
            folder=Path(d)
            (folder/"raw").mkdir()
            (folder/"manifest.json").write_text("{}")
            order=[[1,"case","kv","a","test"],[1,"case","tide","b","test"]]
            f=folder/"raw/a.json.gz"
            save(f,dict(requests=[dict(error=None)]))
            receipt=dict(manifest_sha=sha(folder/"manifest.json"),windows={f.name:sha(f)},missing=["b"])
            (folder/"interrupted.json").write_text(json.dumps(receipt))
            def check():
                return excluded_capture(folder,"formal",{}, {}, {},order,order[:1],set(),{},None,0)
            self.assertEqual(check(),[])
            f.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError,"interrupted files"):
                check()
            f.unlink()
            with self.assertRaisesRegex(ValueError,"interrupted files"):
                check()
