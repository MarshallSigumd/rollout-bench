"""Re-decode every archived answer offline from pinned tokenizers on the model host."""
from collections import Counter
from .study7 import verify,DEST,engine6,read,require,write,sha,load,study6
from .feedback import judge


def decode():
    from tokenizers import Tokenizer
    p = verify()
    counts = Counter()
    tokenizers = {}
    windows = []
    for meta_path in sorted(DEST.glob("*/attempt-*/manifest.json")):
        folder = meta_path.parent
        if not (folder/"checked.json").exists():
            continue
        meta = read(meta_path)
        model = meta["model"]
        if model not in tokenizers:
            conf = p["models"][model]
            path = engine6.HOME/"models"/conf["name"]/"tokenizer.json"
            require(sha(path)==conf["files"]["tokenizer.json"],"tokenizer drift")
            tokenizers[model] = Tokenizer.from_file(str(path))
        done = study6.record(folder)
        require(done is not None,"incomplete")
        for desc in done["rows"]:
            raw = load(folder/"raw"/(desc["window"]+".json.gz"))
            checked = 0
            for item in raw["tokens"]:
                value = tokenizers[model].decode(item["output_ids"],skip_special_tokens=True)
                if "text" in item:
                    require(value==item["text"],"decoded answer drift")
                    checked += 1
            windows.append([raw["job"],raw["window"],len(raw["tokens"]),checked])
            counts[model] += len(raw["tokens"])
    write(DEST/"analysis"/"tokenizers.json",dict(calls=counts,windows=windows))
    print(dict(counts),len(windows),"windows checked")


if __name__=="__main__":
    decode()
