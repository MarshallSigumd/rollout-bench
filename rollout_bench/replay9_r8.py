"""Rebuild the premeasurement physical evidence from the frozen R8 archive.

Run with python -B -m rollout_bench.replay9_r8. No service or tokenizer is used.
"""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median

from .replay9 import audit_legacy
from .replay9_bounds import enumerate_small
from .replay9_inputs import check, digest
from .replay9_pool import VARIANTS

BASE = Path(__file__).resolve().parents[1] / "experiments"
OLD = BASE / "round8"
TARGET = BASE / "round9" / "offline" / "recovery"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def captures():
    archive = {p:h for h,p in (s.split("  ",1) for s in
               (OLD/"sha256.txt").read_text(encoding="utf-8").splitlines())}

    def checked(path):
        data = (OLD/path).read_bytes()
        check(sha(data) == archive[path], "R8 archive checksum "+path)
        return data

    lock = json.loads(checked("frozen/lock.json"))
    blob = checked("frozen/qwen.json.gz")
    protocol = json.loads(checked("frozen/protocol.json"))
    check(sha(blob) == lock["files"]["qwen.json.gz"] and
          digest(protocol) == lock["protocol"], "frozen plans or protocol")
    plans = json.loads(gzip.decompress(blob))
    salts = set()
    for group in ("dev", "aa"):
        for index in range(4):
            job = f"{group}-{index:02}"
            folder = job+"/attempt-000/"
            recorded = json.loads(checked(folder+"finished.json"))["rows"]
            order = json.loads(checked(folder+"manifest.json"))["order"]
            check(len(order) == len(recorded) and
                  [x for x in order if x[4] == "test"] ==
                  [x for batch in protocol["jobs"][job]["groups"] for x in batch],
                  "order diverged from frozen R8 matrix")
            for row, entry in zip(recorded, order):
                repeat, case, arm, label, role = entry
                check(label == row["window"], "result order")
                if role != "test":
                    continue
                path = folder+"raw/"+label+".json.gz"
                data = checked(path)
                check(sha(data) == row["sha"], "receipt "+label)
                d = json.loads(gzip.decompress(data))
                check([d["repeat"], d["case"], d["strategy"], d["window"], d["role"]] == entry
                      and d["job"] == job and d["cache_salt"] not in salts and
                      digest(plans[case]) == protocol["plans"]["qwen"][case],
                      "raw identity, salt or plan "+label)
                salts.add(d["cache_salt"])
                yield d, plans[case], path, row["sha"]


def _csv(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf-8")


def _json(x):
    return (json.dumps(x, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            + "\n").encode("utf-8")


def _line(x):
    return (json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                       allow_nan=False)+"\n").encode("utf-8")


def _zip(lines):
    target = io.BytesIO()
    with gzip.GzipFile(fileobj=target, mode="wb", compresslevel=6, mtime=0) as stream:
        for line in lines:
            stream.write(line)
    return target.getvalue()


def _flat(window):
    r = window
    obs, proof = r["observed"], r["proof"]["original_vs_off"]
    simple = r["proof"]["depth_vs_stable"]
    return dict(window=r["window"], observed_mode=r["mode"], actual=r["actual_refill"],
        floor=r["floor"], lost_versions=r["lost_versions"],
        repeated_publications=obs["duplicate_publications"], **{m:r["modes"][m]["refill"]
        for m in VARIANTS}, off_minus_original=proof["net_saved"], gained=proof["saved"],
        transferred=proof["transferred"], peak_cost=proof["worst_cost"],
        linked=proof["direct"], first_set_linked=proof["first_victims_linked"],
        on_vs_off_changed_step_widths=proof["changed_width_steps"],
        highest_scheduled=max(x["peak"] for x in r["modes"].values()),
        min_free=min(x["min_free"] for x in r["modes"].values()),
        same_step_contractions=obs["same_step_loss"], same_step_tokens=obs["same_step_tokens"],
        actual_waiter_list="unknown", posthoc_mark=r["proof"]["mark_vs_reprice"]["net_saved"],
        posthoc_hold_mark=r["proof"]["hold_mark_vs_hold"]["net_saved"],
        AS_AD_changed_order=simple["different_order"], AS_AD_changed_set=simple["different_set"],
        AS_minus_AD=simple["net_saved"])


def _fixed(rows, suffix):
    chosen = sorted((x for x in rows if "-fixed" in x["window"] and
                    x["window"].endswith("-"+suffix)), key=lambda x: x["window"])
    delta = [x["off_minus_original"] for x in chosen]
    return dict(windows=[x["window"] for x in chosen], floor=[x["floor"] for x in chosen],
                direct=sum(x["linked"] and x["off_minus_original"] > 0 for x in chosen),
                first_set_linked=sum(x["first_set_linked"] for x in chosen),
                off_minus_original=delta, median=median(delta),
                local_contractions=sum(x["same_step_contractions"] for x in chosen),
                local_tokens=sum(x["same_step_tokens"] for x in chosen))


def _twins(raw, plan, ledger):
    """Every publication that coexists with another version of the same key."""
    tokens = {q["id"]:q["prompt_ids"].copy() for q in plan}
    for t in raw["tokens"]:
        if t["turn"] == 1:
            tokens[t["trajectory"]].extend(t["output_ids"])
    identity = {r["seed"]:r["trajectory"] for r in raw["requests"]}
    death = {(s,g):a["at"] for a in ledger["allocations"] for s,g in a["victims"] if g}
    seen, pairs = {}, []
    for event in ledger["completions"]:
        for s,g,depth,key in event["full"]:
            for prior, owner in seen.get(key, []):
                if prior in death and death[prior][0] <= event["at"][0]:
                    continue
                u,v = tokens[identity[owner]], tokens[identity[event["seed"]]]
                common = next((j for j,(p,q) in enumerate(zip(u,v)) if p != q), min(len(u),len(v)))
                pairs.append(dict(window=raw["window"], key=key, depth=depth,
                    first_slot=prior[0], first_generation=prior[1], first_seed=owner, new_slot=s,
                    new_generation=g, new_seed=event["seed"], common_history=common))
            seen.setdefault(key, []).append(((s,g),event["seed"]))
    return pairs


def build():
    rows, report, details, copies, links, receipt = [], [], [], [], [], []
    for d, plan, path, h in captures():
        mode = "off" if d["strategy"] in ("affinity","blind_A","blind_B") else "original"
        ledger = {}
        try:
            r = audit_legacy(d, plan, mode, ledger=ledger)
        except Exception as exc:
            raise RuntimeError(f"{path}: first discrepancy: {exc}") from exc
        check(not r["shadow_errors"] and r["shadow_ok"], "infeasible shadow "+d["window"])
        check(d["case"] == "long_tool" if r["floor"] is None else
              d["case"] != "long_tool", "bound scope")
        check(r["proof"]["off_placebo"] == dict(direct=False,net_saved=0,identical=True),
              "placebo discrepancy")
        receipt.append(dict(path=path, sha256=h, calls=len(d["requests"]), steps=r["steps"],
                            replay_mode=mode, matched=True))
        rows.append(_flat(r))
        report.append(_line(r))
        details.append(_line(dict(window=d["window"], **ledger)))
        if d["case"] == "long_tool":
            dup = _twins(d, plan, ledger)
            check(len(dup) == r["observed"]["duplicate_publications"], "duplicate copy table")
            copies.extend(dup)
        proof = r["proof"]["original_vs_off"]
        for w in proof["links"]:
            links.append(dict(window=r["window"], observed=mode, identity=w["identity"],
                    fork_step=proof["first_queue"]["at"][0], first_take=proof["first_take_set"]["at"],
                    overwritten=w["overwritten_at"], overwriter=w["by"], slot=w["slot_version"][0],
                    generation=w["slot_version"][1], key=w["key"], writer=w["writer"],
                    return_at=w["at"], off_hits=w["baseline_hits"], original_hits=w["variant_hits"],
                    local_saved=w["local_saving"], whole_saved=proof["net_saved"]))
    stats = dict(windows=len(rows), partial=sum(x["floor"] is not None for x in rows),
                 long_tool=sum(x["floor"] is None for x in rows),
                 enumerated=enumerate_small(), A0=_fixed(rows,"affinity"), H1=_fixed(rows,"hard"),
                 placebo_success=0, observed_waiter_rosters=0,
                 posthoc_only=["reprice","hold","mark","hold_mark","release_mark"],
                 max_step=max(x["highest_scheduled"] for x in rows),
                 minimum_free=min(x["min_free"] for x in rows),
                 dev_same_step_contractions=sum(x["same_step_contractions"] for x in rows
                                                if "-blind_" not in x["window"]),
                 AS_AD=dict(Counter("same_order" if not x["AS_AD_changed_order"] else
                          "different_order_equal_total" if x["AS_minus_AD"] == 0 else
                          "different_total" for x in rows if x["floor"] is not None)),
                 long_publications={r["window"]:r["repeated_publications"] for r in rows
                                    if r["floor"] is None})
    check((stats["windows"],stats["partial"],stats["long_tool"],stats["enumerated"]) ==
          (80,72,8,3402), "incomplete R8 coverage")
    check(stats["A0"]["off_minus_original"] == [160,448,560,528] and
          stats["H1"]["off_minus_original"] == [544,544,384,224] and
          stats["H1"]["floor"] == [1168]*4 and stats["H1"]["local_contractions"] == 2 and
          stats["dev_same_step_contractions"] == 27, "R8 comparison mismatch")
    stats["ok"] = min(stats["A0"]["direct"],stats["H1"]["direct"]) >= 2
    export = {"summary.json":_json(stats), "windows.csv":_csv(rows), "copies.csv":_csv(copies),
              "links.csv":_csv(links), "receipts.csv":_csv(receipt),
              "proof.jsonl.gz":_zip(report), "ledger.jsonl.gz":_zip(details),
              "README.md":description(stats).encode("utf-8")}
    export["sha256.txt"] = "".join(sha(data)+"  "+file+"\n" for file,data in
                                  sorted(export.items())).encode("ascii")
    return export


def description(stats):
    return f"""# 第九轮离线回收核查

在项目根目录运行 `python -B -m rollout_bench.replay9_r8`。先核第八轮归档摘要、输入锁、矩阵、启动收据和每个原始窗，成功复现真实配置后才从相同初态独立推进各影子。重复运行核对已生成字节，不改写已有文件。

|原轨迹，固定 250 ms|逐窗 off 减 original|配对中位|有效同代次链接|首组异取槽已含链接|
|---|---|---:|---:|---:|
|Affinity，实测 off|{stats["A0"]["off_minus_original"]}|{stats["A0"]["median"]}|{stats["A0"]["direct"]}/4|{stats["A0"]["first_set_linked"]}/4|
|hard，实测 original|{stats["H1"]["off_minus_original"]}|{stats["H1"]["median"]}|{stats["H1"]["direct"]}/4|{stats["H1"]["first_set_linked"]}/4|

每行只比较同一轨迹的两套队列。固定请求首次分配、步内次序、逻辑终点和释放，真实生成内容不变。重新查询命中、引用、空闲需求及预填充，最高每步 {stats["max_step"]} 个位置，最少剩余 {stats["minimum_free"]} 个空闲槽。未模拟调度反馈、真实推理时间或训练。改变步宽时不能视作相同前向执行形状。实测 A0 并无真实保护回访，表中这一行的链接描述模拟打开后的命中。实测 H1 的链接使用真实受保护命中。

## 查证

- `receipts.csv` 记录 64 个开发窗和 16 个同实现窗的原始路径、摘要与自回放计数。 `windows.csv` 的 off、original、stable、depth、time 依次为无保护、已有保护、稳定分区、浅层优先、保留覆盖数后优先较早完成。AS 和 AD 在同一窗比较。取槽顺序、集合和总量分别列出。
- `proof.jsonl.gz` 每行一窗。original_vs_off 给出首次队列分歧、首次队首分歧、首次取槽顺序及集合变化、首组不同版本、逐身份救回和转移。 `links.csv` 只保留分歧前已存在且同代次、off 已取走且该深度没有副本、original 连续命中严格更长的证据。局部节省为该次命中长度差，不能把总节省全部归给一个版本。每窗另做 off 对 off 的独立伪处理。
- `ledger.jsonl.gz` 每行一窗。物理槽按本盐首次分配排序，aliases 关联原始匿名编号和排序号，旧盐的首次成功驱逐仅验证记录次序。旧探针没有给出换盐时的物理块号与内容，未使用的旧槽初始映射不可识别。每个新分配产生本槽新代次，代次 0 表示未动用的旧槽。记录所有分配、完整发布、可查副本、触碰、归零、释放后队列和影子差异。位置用 0 基相对步号和步内序号，分配按 blocks，完整发布按 tasks，释放序号从该步任务数开始。逻辑键按同一盐与同组内的完整词元前缀编号。分配账本即覆盖账本，fresh 和 victims 按下标配对。旧日志中的归零和完整发布由动作与逻辑终点复原，再核对下一次查询、释放计数和保护统计。
- `copies.csv` 为原长工具窗的同时驻留副本。8 窗每窗都有四组输入相同的第 32 块。801 的两个标签下 g0002 两身份首答前 16 个词元相同，第 33 块也有两份。8 窗单独复算，不套用部分共享的尾损和区间界。
- 其余 72 窗仅对每条历史的 35 个可用完整块求界。最后采样位置尚未前向，每条至少补 16 个位置。先核每次分配和释放后的逻辑活动集合大小与物理占用，再将空闲保留需求放宽为无父链限制的等值区间。 `bound` 中 intervals 为起点、右开终点、逻辑键、回访 seed。discarded 的补集是可保留集合，points 覆盖的不同区间数减去这些时点容量给出等大的必失数。两者另与 3,402 个小问题的全部子集交叉核对。固定 H1 四窗下界均为 1,168。
- 等待者只有事后试算。旧档未给出精确接收时刻和取槽前名单，步末无排队，按同一步内稍后首次执行者构造机会名单，禁止解读为当时已可见。64 个开发窗中 27 次回访出现同一步前序分配造成的局部收缩，固定 H1 为 2/32、共 32 个位置。reprice 在释放外也于触碰后取新槽前重算原优先级，hold 再将历史保留至成功触碰。mark 与 hold_mark 分别增加等待者标记，release_mark 只在原释放策略上增加标记。标记按各等待者当前可达连续前缀各取一份，零引用槽稳定移后，始终取足所需数量。逐身份转移及全窗净差见 proof 内相应对照。旧记录未观测到的引擎接收、精确触碰时刻和早于本步的竞争保持未知。
"""


def main():
    files = build()
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = TARGET / name
        if path.exists():
            check(path.read_bytes() == data, "rebuild differs "+name)
        else:
            path.write_bytes(data)
    print(files["summary.json"].decode("utf-8"))


if __name__ == "__main__":
    main()
