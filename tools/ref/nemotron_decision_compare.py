#!/usr/bin/env python3
"""A server's answers against nemotron_decision_answers.py's.

  python3 nemotron_decision_compare.py http://127.0.0.1:PORT ANSWERS.jsonl

Each request goes to /v1/systemone. Printed per question: the largest probability difference, and
TOP where the most likely option differs, with the reference's margin between its first two. Exit 1
when a top differs at a margin above the largest difference seen, or a question is missing.
"""

import json
import sys
import urllib.request


def probabilities(answer):
    if "probabilities" in answer:
        return answer["probabilities"]
    return {"true": answer["noul"], "false": 1 - answer["noul"]}


def main():
    url, rows = sys.argv[1], [json.loads(l) for l in open(sys.argv[2])]
    seen, tops, missing = [], [], []
    for at, row in enumerate(rows):
        body = json.dumps(row["request"], ensure_ascii=False).encode()
        reply = json.load(urllib.request.urlopen(urllib.request.Request(
            url + "/v1/systemone", body, {"Content-Type": "application/json"}), timeout=300))
        for name, want in row["answers"].items():
            got = reply["answers"].get(name)
            if got is None:
                missing.append(f"{at} {name}")
                continue
            want, got = probabilities(want), probabilities(got)
            if want.keys() != got.keys():
                missing.append(f"{at} {name}: options {sorted(got)} for {sorted(want)}")
                continue
            most = max(abs(want[k] - got[k]) for k in want)
            first, second = sorted(want.values(), reverse=True)[:2]
            seen.append(most)
            top = max(want, key=want.get) == max(got, key=got.get)
            if not top:
                tops.append((f"{at} {name}", first - second))
            print(f"{at:3} {name:24} dp {most:.4f} margin {first - second:.4f}{'' if top else ' TOP'}")
    most = max(seen, default=0.0)
    print(f"{len(seen)} questions, largest dp {most:.4f}, mean {sum(seen) / max(len(seen), 1):.4f}, "
          f"{len(tops)} other tops, {len(missing)} missing {missing}")
    sys.exit(bool(missing) or any(margin > most for _, margin in tops) or not seen)


if __name__ == "__main__":
    main()
