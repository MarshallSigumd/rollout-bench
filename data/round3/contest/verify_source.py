"""Optional network check. Print selected source questions for manual comparison."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "7ecc794703b2877f63226f2477a49b34f9b25163"
URL = (f"https://media.githubusercontent.com/media/openai/prm800k/{REVISION}"
       "/prm800k/math_splits/test.jsonl")
SOURCE_SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"


def main():
    with urlopen(URL, timeout=30) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("PRM800K Git LFS object mismatch")
    rows = raw.splitlines()
    questions = Path(__file__).with_name("problems.jsonl").read_bytes().splitlines()
    if len(rows) != 500 or len(questions) != 8:
        raise ValueError("Unexpected split size")
    for line in questions:
        item = json.loads(line)
        n = item["source_line"]
        source = json.loads(rows[n-1])
        for key in ("unique_id", "subject", "level", "answer"):
            if source[key] != item["reference" if key == "answer" else key]:
                raise ValueError(f"Changed source field {key} at line {n}")
        print(n, source["unique_id"], source["problem"], item["question"], sep="\n")
    print("Matched all 8 source records. Check the restated wording above.")


if __name__ == "__main__":
    main()
