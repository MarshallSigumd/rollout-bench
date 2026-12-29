"""Separate qualitative evidence and consensus from immutable strict rewards."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .archive5 import table
from .audit7 import OUT
from .comparisons7 import read_csv
from .study7 import DEST, digest, require

SIDES = ("first","last")
LABELS = ("correct","wrong","ambiguous")


def passages(rows):
    items = {}
    for r in rows:
        for which in SIDES:
            text = r[which+"_text"]
            identity = digest([r["question"],r["reference"],text])
            items[identity] = dict(template=r["template"],question=r["question"],
                                   reference=r["reference"],text=text)
    return [dict(index=n,hash=k,**items[k]) for n,k in enumerate(sorted(items),1)]


def import_labels(pages,files):
    readings = []
    require(len(files)==2,"two independent readings needed")
    for path in files:
        data = read_csv(path)
        by_index = {int(x["index"]):x for x in data}
        require(len(data)==len(by_index)==len(pages) and
                all(by_index[p["index"]]["label"] in LABELS and
                    by_index[p["index"]]["note"].strip() for p in pages),"incomplete reading")
        readings.append(by_index)
    rows = []
    for p in pages:
        a,b = [q[p["index"]] for q in readings]
        rows.append(dict(index=p["index"],hash=p["hash"],a=a["label"],note_a=a["note"],
                         b=b["label"],note_b=b["note"]))
    table(OUT/"feedback"/"readings.csv",rows)


def summarize(pages,records):
    dest = OUT/"feedback"
    labels = read_csv(DEST/"analysis"/"feedback"/"readings.csv")
    require(len(labels)==len(pages),"missing labels")
    by_hash = {}
    for p,r in zip(pages,labels):
        require(int(r["index"])==p["index"] and r["hash"]==p["hash"]
                and r["a"] in LABELS and r["b"] in LABELS,"wrong question or answer")
        by_hash[r["hash"]] = (p["index"],r["a"] if r["a"]==r["b"] else "ambiguous",
                              int(r["a"]!=r["b"]))
    details = []
    for r in records:
        item = {k:r[k] for k in ("case","job","strategy","identity","template","group","sample",
                                   "trajectory","text_pair","first_strict","last_strict","gain",
                                   "first_reason","last_reason","first_tokens","last_tokens")}
        a,b = [by_hash[digest([r["question"],r["reference"],r[s+"_text"]])] for s in SIDES]
        item.update(first_index=a[0],last_index=b[0],first_reading=a[1],last_reading=b[1],
                    disagreement=a[2]+b[2],reading_pair=a[1]+"->"+b[1])
        delta = int(r["gain"])
        # Distinguish a numerical correction from a strict reward gain.
        item["value_correction"] = int(a[1]=="wrong" and b[1]=="correct")
        item["value_loss"] = int(a[1]=="correct" and b[1]=="wrong")
        item["transition"] = ("loss" if delta<0 else "unchanged" if delta==0
                              else "ambiguous" if b[1]!="correct" or a[1]=="ambiguous"
                              else "format" if a[1]=="correct" else "number")
        details.append(item)
    table(dest/"reviewed.csv",details)
    buckets = defaultdict(list)
    for row in details:
        buckets[row["case"],row["identity"]].append(row)
    aligned = []
    for (case,identity),items in sorted(buckets.items()):
        require(len({r["strategy"] for r in items})==len(items)==4,"incomplete feedback group")
        row = dict(case=case,identity=identity,job=items[0]["job"],template=items[0]["template"],
                   sample=items[0]["sample"],unique_pairs=len({v["text_pair"] for v in items}))
        for k in ("first_reading","last_reading","reading_pair","value_correction","value_loss",
                  "transition","gain"):
            levels = {x[k] for x in items}
            row[k] = next(iter(levels)) if len(levels)==1 else "disagree"
        aligned.append(row)
    table(dest/"reviewed_identity.csv",aligned)
    print("P4",len(details),"matched identities",len(aligned),"unique answers",len(pages),
          "text disagreements",sum(q["a"]!=q["b"] for q in labels),Counter(x["transition"] for x in aligned))


def main(only=False,files=()):
    dest = OUT/"feedback"
    rows = read_csv(dest/"feedback.csv")
    pages = passages(rows)
    table(dest/"passages.csv",pages)
    if only:
        print("P4",len(pages),"unique question and text pairs")
        return
    if files:
        import_labels(pages,files)
    summarize(pages,rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--passages",action="store_true")
    parser.add_argument("--labels",nargs=2,type=Path)
    args = parser.parse_args()
    main(args.passages,args.labels)
