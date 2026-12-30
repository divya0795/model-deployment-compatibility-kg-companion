#!/usr/bin/env python3
"""E2: the minimum runtime version written into TensorFlow Lite files on the Hub against the floor inferred from their operators. -> results/tflite_files.json"""
import collections, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/analysis")
from tflite_table import R, floor, key, names
d = json.load(open(f"{ROOT}/data/tflite_contract.json")); CODES = json.load(open(f"{ROOT}/data/tflite_operator_codes.json"))
NAME = {int(k): v for k, v in CODES.items()}; TABLE = {(o, v): t for o, v, t in d["table"]["entries"]}; newest = names[-1]
rows, c, excl = [], collections.Counter(), collections.Counter()
for r in map(json.loads, open(f"{ROOT}/data/tflite_files.jsonl")):
    if "ops" not in r:
        excl["gated" if "401" in r["error"] or "403" in r["error"] else "not readable as a TensorFlow Lite file"] += 1; continue
    ops = [(NAME.get(c0, str(c0)), v) for c0, v, _ in r["ops"] if c0 != 32]; custom = sum(c0 == 32 for c0, _, _ in r["ops"])
    if not ops:
        excl["custom operators only" if custom else "no operator"] += 1; continue
    fl = {o: floor(*o) for o in ops}; bad = [o for o, (f, s) in fl.items() if not s.startswith("open")]
    f = None if bad else max((x for x, _ in fl.values()), key=key)
    set_by = [f"{o}/{v}" for (o, v), (x, _) in fl.items() if x == f]; dec = r["min_runtime_version"] or None
    tab = [TABLE.get(o) for o in ops]; t = max((x for x in tab if x and x[:1].isdigit()), key=key, default=None) if all(x and x[:1].isdigit() for x in tab) else None
    k = "no declared value" if not dec else "newest release cannot load it" if bad else "equal" if key(dec) == key(f) else "declared too low" if key(dec) < key(f) else "declared higher"
    c[k] += 1
    rows.append(dict(id=r["id"], file=r["file"], created=r["createdAt"][:10], declared=dec, floor=f, table=t, outcome=k, set_by=set_by if f else [f"{o}/{v}" for o, v in bad], custom=custom, field_empty="min_runtime_version" in r["metadata"] and not dec, description=r["description"]))
D = [r for r in rows if r["declared"] and r["floor"]]
out = dict(sampled=500, frame=2898, excluded=excl, analysed=len(rows), outcome=c, comparable=len(D), empty_field=sum(r["field_empty"] for r in rows),
           equal_share=round(sum(r["outcome"] == "equal" for r in D) / len(D), 3), table_equals_declared=sum(bool(r["table"]) and key(r["table"]) == key(r["declared"]) for r in D), table_equals_floor=sum(bool(r["table"]) and key(r["table"]) == key(r["floor"]) for r in D),
           too_low_set_by=collections.Counter(f"{r['declared']} < {r['floor']}: " + ", ".join(r["set_by"]) for r in D if r["outcome"] == "declared too low").most_common(),
           higher=collections.Counter(f"{r['declared']} > {r['floor']}" for r in D if r["outcome"] == "declared higher").most_common(), rows=rows)
json.dump(out, open(f"{ROOT}/results/tflite_files.json", "w"), indent=0); print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
