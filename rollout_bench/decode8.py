"""Optional CPU re-decoding with the original local tokenizer, no vLLM server."""
from .study8 import P4, ROOT8, verify, read, load, sha, write, require, engine6, follow
from .feedback8 import FORMAT, STEP
from .audit8 import GATES


def main():
    from tokenizers import Tokenizer
    p,plans = verify()
    require((P4/"eligibility.json").exists(),"do not inspect second answers before eligibility")
    if read(P4/"eligibility.json")["ok"]:
        follow(p,plans)
    model = p["models"]["qwen"]
    path = engine6.HOME/"models"/model["name"]/"tokenizer.json"
    require(sha(path)==model["files"]["tokenizer.json"],"tokenizer drift")
    tok = Tokenizer.from_file(str(path))
    verified = dict(prompts=0, calls=0, texts=0, messages=0, marker_first=0, marker_last=0,
                    first_messages={},tokenizer=sha(path))
    for job in p["jobs"].values():
        if not (GATES/(job["series"]+".json")).exists():
            continue
        folder, = [i.parent for i in (ROOT8/job["id"]).glob("attempt-*/finished.json")]
        for _,case,_,label,role in read(folder/"manifest.json")["order"]:
            raw = load(folder/"raw"/(label+".json.gz"))
            plan = {r["id"]:r for r in plans[case]}
            spec = p["cases"][case]
            for reply in raw["tokens"]:
                decoded = tok.decode(reply["output_ids"],skip_special_tokens=True)
                verified["calls"] += 1
                if "text" in reply:
                    require(decoded==reply["text"],"decoded text mismatch")
                    verified["texts"] += 1
                if spec["kind"]!="feedback" or role!="test":
                    continue
                if reply["turn"]==2:
                    verified["marker_last"] += int("####" in decoded)
                    continue
                verified["marker_first"] += int("####" in decoded)
                r = plan[reply["trajectory"]]
                prompt = tok.decode(r["prompt_ids"],skip_special_tokens=True)
                q = spec["questions7"][int(r["group_id"][1:])]
                require(q["question"] in prompt and (FORMAT in prompt)==spec["format8"] and
                        (STEP in prompt)==spec["step8"],"missing or changed instruction")
                verified["prompts"] += 1
                message = tok.decode(reply["observation"],skip_special_tokens=True)
                key, = [k for k,v in r["feedback_text8"].items() if v in message]
                verified["first_messages"][key] = verified["first_messages"].get(key,0)+1
                verified["messages"] += 1
    write(GATES/"decoded.json",verified)
    print(verified)


if __name__=="__main__":
    main()
