#!/usr/bin/env python3
"""E1: floors mined from register.cc against TensorFlow Lite's hand-kept table. -> results/tflite_table.json"""
import collections, json, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); d = json.load(open(f"{ROOT}/data/tflite_contract.json")); R = d["releases"]
key = lambda v: tuple(map(int, v.split(".")[:2])); names = [r["release"] for r in R]


def floor(op, v):
    ok = [v in r["accepts"].get(op, []) for r in R]
    if not any(ok):
        return None, "never"
    j = max(i for i, x in enumerate(ok) if x); i = j
    while i and ok[i - 1]:
        i -= 1
    return names[i], ("open" if j == len(R) - 1 else "dropped") + ("" if sum(ok) == j - i + 1 else ", gap")


if __name__ == "__main__":
    c = collections.Counter(); diff = []
    for op, v, listed in d["table"]["entries"]:
        f, s = floor(op, v)
        if not listed[:1].isdigit():
            k = "pending in the table"
        elif f is None:
            k = "never registered"
        else:
            a, b = key(f), key(listed); k = "equal" if a == b else "table too low" if b < a else "table higher"
        c[k] += 1
        if k != "equal":
            diff.append([op, v, listed, f, s, k])
    out = dict(releases=[names[0], names[-1], len(names)], entries=len(d["table"]["entries"]), outcome=c, different=diff)
    json.dump(out, open(f"{ROOT}/results/tflite_table.json", "w"), indent=0); print(names[0], names[-1], len(names), c); [print(*x) for x in diff]
