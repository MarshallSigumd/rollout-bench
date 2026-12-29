"""Optional independent board telemetry on the Windows host, without polling WSL."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import time

FIELDS=("utc","received_utc","power_w","temperature_c","sm_mhz","memory_mib","util_pct")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def parse(line):
    stamp,*parts=map(str.strip,line.split(","))
    if len(parts)!=5:
        raise ValueError("unexpected NVIDIA field count")
    t=datetime.strptime(stamp,"%Y/%m/%d %H:%M:%S.%f").astimezone(timezone.utc)
    values=[]
    for text in parts:
        try:
            values.append(float(text))
        except ValueError:
            values.append(None)
    return [t.isoformat(timespec="milliseconds"),utc(),*values]


def monitor(out,until,hours):
    cmd=["nvidia-smi","--id=0","--format=csv,noheader,nounits",
         "--query-gpu=timestamp,power.draw,temperature.gpu,clocks.sm,memory.used,utilization.gpu",
         "--loop-ms=500"]
    with out.open("x",encoding="ascii",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(FIELDS)
        f.flush()
        deadline=time.monotonic()+hours*3600
        process=subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        count=0
        try:
            for line in process.stdout:
                try:
                    writer.writerow(parse(line))
                except ValueError:
                    print("Unrecognized sample at",utc(),flush=True)
                else:
                    count+=1
                    f.flush()
                if count%10==1 and until and until.exists() and any(
                        row.startswith("exit ") for row in until.read_text().splitlines()):
                    break
                if time.monotonic()>=deadline:
                    break
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)
            print("Host samples",count,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--until",type=Path,help="stop the sampler at an exit receipt")
    parser.add_argument("--hours",type=float,default=24)
    args=parser.parse_args()
    monitor(args.out,args.until,args.hours)
