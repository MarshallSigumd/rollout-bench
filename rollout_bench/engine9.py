"""R9 single-device launcher. One read-back of a new configuration per drained salt."""
from contextlib import contextmanager
from pathlib import Path
import secrets
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from . import client9, engine6, server9, protect9
from .dispatch8 import dispatch8
from .study7 import require, read, write, load, save, references


def lineage(pid,root):
    chain = []
    while pid>1 and len(chain)<12:
        # Linux /proc/<pid>/stat fields 4 and 22, after the parenthesised comm.
        data = (Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()
        chain.append([pid,int(data[1]),int(data[19])])
        if pid==root:
            return chain
        pid = int(data[1])
    return []


def check_tree(row,root):
    path = row.get("path",[])
    require(row["count"]==1 and path and path[0][0]==row["pid"] and path[-1][0]==root
            and all(x[1]==y[0] and x[2]>=y[2] for x,y in zip(path,path[1:]))
            and row["ns"]<=row["until"] and row["unit"]=="MiB","CUDA owner unknown or shared")
    return path[0][:3]


def measure(root):
    row = dict(ns=time.perf_counter_ns(),utc=engine6.utc(),count=None,mib=None,unit="MiB")
    try:
        def query(fields):
            return subprocess.check_output(["nvidia-smi","--id=0","--query-compute-apps="+fields,
                     "--format=csv,noheader,nounits"],text=True,stderr=subprocess.DEVNULL,timeout=4).splitlines()
        try:
            items = [x.split(",") for x in query("pid,used_memory") if x.strip()]
        except subprocess.SubprocessError:
            items = [[x] for x in query("pid") if x.strip()]
        row["count"] = len(items)
        if len(items)==1:
            pid = int(items[0][0].strip())
            qty = items[0][1].strip() if len(items[0])>1 else ""
            row.update(pid=pid,path=lineage(pid,root),mib=int(qty) if qty.isdecimal() else None)
    except (OSError,ValueError,IndexError,subprocess.SubprocessError):
        row["error"] = True
    return dict(row,until=time.perf_counter_ns())


def launch(protocol,plans,job,dest):
    order = references("qwen",[x for g in job["groups"] for x in g])
    samples,warmups = [],[]
    stop = threading.Event()
    probe,root,identity = None,None,None
    acquire = engine6.acquire
    published = []
    active = None

    def check_process():
        row = measure(root)
        samples.append(row)
        return row

    def monitor():
        while not stop.wait(4):
            check_process()

    @contextmanager
    def server(args,out,apc):
        nonlocal probe,root,identity
        with server9.server(args,out,apc) as conn:
            probe,root = conn[2],args.server_pid
            identity = check_tree(check_process(),root)
            thread = threading.Thread(target=monitor,daemon=True)
            thread.start()
            try:
                yield conn
            finally:
                stop.set()
                thread.join()
                samples.sort(key=lambda r:r["ns"])
                write(dest/"owners.json",samples)
                write(dest.parent/("overlap-"+dest.name[-3:]+".json"),[
                    [r["utc"],r["count"],int(bool(r.get("pid") and not r.get("path"))),
                     int(r.get("count")!=1)] for r in samples])
                write(dest/"published.json",published)

    def publish(n):
        token = secrets.token_hex(n)
        arm = client9.cell(active) if active else "A0"
        config = protect9.publish9(probe,token,arm)
        published.append(dict(config=config,ns=time.perf_counter_ns()))
        return token

    class Client(engine6.Client):
        def complete(self,*args,**kw):
            if active:
                return super().complete(*args,**kw)
            path = probe.with_name("steps.jsonl")
            size = path.stat().st_size if path.exists() else 0
            reply = super().complete(*args,**kw)
            warm = dict(cache_salt=args[3],steps=engine6._tail(path,size).decode())
            warmups.append(warm)
            protect9.assert_config9(warm,"A0")
            if len(warmups)==4:
                save(dest/"warmups.json.gz",warmups)
            return reply

    def process_memory():
        row = check_process()
        require(check_tree(row,root)==identity,"engine PID changed")
        return row["mib"]

    def capture(job,c,plan,arm,repeat,label,*rest,**kw):
        nonlocal active
        active = arm
        require(len(warmups)==4,"warm-ups")
        result = acquire(job,c,plan,arm,repeat,label,*rest,**kw)
        raw = load(dest/"raw"/(label+".json.gz"))
        protect9.assert_config9(raw,client9.cell(arm))
        # Abort on a real interference or immediately identifiable safety failure.
        require(all(check_tree(s,root)==identity for s in samples),"compute interference")
        require(not raw["server"]["preemptions"] and
                not any(t["retries"] for t in raw["requests"]),"preemption or retry")
        from .replay9 import audit_window
        policy,mode = client9.CELLS[client9.cell(arm)]
        _,calls,_,_ = client9.validate(raw,read(dest/"manifest.json"),c,plan)
        if raw["role"]=="test" and c["fixed"]:
            client9.audit(raw,plan,calls,policy)
        audit_window(raw,plan,mode,shadow=False)
        return result

    with patch.multiple(engine6,server=server,Client=Client,process_memory=process_memory,
                        secrets=SimpleNamespace(token_hex=publish),acquire=capture,dispatch5=dispatch8):
        return engine6.launch(protocol,plans,job,dest,order,client9.factory)
