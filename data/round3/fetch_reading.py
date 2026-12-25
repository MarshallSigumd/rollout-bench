"""Build the public-domain reading passages and our numeric comprehension items."""

import hashlib
import json
import re
import urllib.request
from pathlib import Path

REV = "1c75e1fc21039930c2a794e964ed41452b65ee45"
URL = f"https://raw.githubusercontent.com/GITenberg/Around-the-World-in-80-Days_103/{REV}/103.txt"
CHECKSUM = "b5bd33ca78ea5edb314d0f543180229819e4617851c00246adf7ef27b4c6ec4d"
QUESTIONS = [
    (151, "What was Fogg's house number in Saville Row?", "7", "No. 7, Saville Row"),
    (895, "On which day of October did the long article on the enterprise appear?", "7", "7th of October"),
    (1570, "On what day of the month was Mocha sighted?", "13", "Mocha,"),
    (2814, "On which day of October did he actually arrive at Calcutta?", "25", "his actual arrival."),
    (3226, "On which day of October was the Rangoon one day away from its due date at Singapore?",
     "30", "due at Singapore."),
    (3536, "On what day of the month did the sea become calmer?", "4", "sea became more calm"),
    (3856, "On which day of September was the Bank of England robbed?", "28", "Bank of England"),
    (4133, "What was the number of the pilot-boat ready to depart?", "43", "pilot-boat No. 43"),
    (4485, "On which day of November did the Carnatic sail from Hong Kong?", "7", "7th of November"),
    (4977, "On which day of November did they reach their destination?", "14", "14th of November"),
    (5458, "In what year was the route between the two parallels decided?", "1862", "parallels."),
    (5860, "On which day of December did the train stop at Green River station?", "7", "Green River station."),
    (6180, "In what year was the Union Pacific Railroad inaugurated?", "1867", "1867,"),
    (6741, "What day of the month does Fix mention for the Liverpool steamer?", "11", "for Liverpool?"),
    (7184, "On which day of the month did they pass the edge of the Banks of Newfoundland?",
     "13", "Banks of Newfoundland"),
    (7754, "On which day of December was James Strand arrested?", "17", "17th day of December"),
]


def rebuild():
    with urllib.request.urlopen(URL, timeout=40) as stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected source text")
    lines = raw.decode("ascii").splitlines()
    rows = []
    for line, question, reference, marker in QUESTIONS:
        text = "\n".join(lines[line - 1:line + 149])
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        passage = text[:5300].rsplit(" ", 1)[0]
        if "gutenberg" in passage.lower() or len(passage) < 5000:
            raise ValueError(f"Unexpected source boundaries at line {line}")
        evidence = passage[:passage.index(marker) + len(marker)]
        if not re.search(r"(?<!\d)" + reference + r"(?!\d)", evidence):
            raise ValueError(f"Missing numeric evidence at line {line}")
        row = dict(source_line=line, question=question, reference=reference,
                   evidence_chars=len(evidence), passage=passage)
        rows.append(json.dumps(row, ensure_ascii=True))
    data = ("\n".join(rows) + "\n").encode("utf-8")
    Path(__file__).with_name("reading.jsonl").write_bytes(data)
    print("reading.jsonl", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    rebuild()
