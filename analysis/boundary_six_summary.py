#!/usr/bin/env python3
"""Study F with six kinds: the boundaries of results/boundary_six.jsonl, decided by the rules of the design log. -> results/boundary_six_summary.json
exact: the release predicted to refuse stops at one of the checks, the other one creates all tensors or fails later. Added rules: a floor set by the container (b1086 has no message) counts any failure; a crash without a message on an unknown architecture counts if the same
program loaded the control file (results/boundary_build.jsonl); one part of a split file does not decide a boundary where the accepting release only misses tensors."""
import collections, csv, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg"); sys.path.insert(0, f"{ROOT}/analysis")
from census import wilson
from contract import History, file_needs, tensor_names
H = History(); L = [json.loads(l) for l in open(f"{ROOT}/results/boundary_six.jsonl")]; dead = lambda r: any(x["outcome"] == "program does not start" for x in r["runs"])
CONTROL = {x["release"]: x.get("control") for r in map(json.loads, open(f"{ROOT}/results/boundary_build.jsonl")) for x in r.get("runs", [])}; W, new = {}, []
for r in L:
    if r["side"] == "newest":
        new.append(r)
    elif not dead(r):
        W[r["side"], r["boundary"]] = r


def judge(r):
    no = [x for x in r["runs"] if x["predicted"]]; yes = [x for x in r["runs"] if not x["predicted"]]; missing = any(y["outcome"] == "contract" and y["kind"] == "tensors" for y in yes)
    if r["split"] and missing:
        return "one part of a split file"
    if r["exact"]:
        return "exact"
    if all(y["outcome"] in ("passed", "other failure") for y in yes) and all(x["outcome"] != "passed" and ("gguf_version" in x["predicted"] or x.get("silent_crash") and CONTROL.get(x["release"])) for x in no):
        return "exact"
    if missing:
        return "the accepting release misses a tensor"
    if any("unknown tokenizer" in (y["error"] or "") for y in yes):
        return "the accepting release replaces the tokenizer and crashes"
    if all(y["outcome"] == "other failure" for y in yes):
        return "both releases stop at another key"
    return "the refusing release reads an unknown type and aborts"


J = {k: judge(r) for k, r in W.items()}; o = dict(boundaries=len(W), starts=sum(k[0] == "start" for k in W), ends=sum(k[0] == "end" for k in W))
for part in ("published", "built", "all"):
    K = [k for k in W if part in ("all", W[k]["part"])]; c = collections.Counter(J[k] for k in K); n = len(K) - c["one part of a split file"]
    ex = [W[k] for k in K if J[k] == "exact"]; gap = [abs(H.idx[r["runs"][1]["release"]] - H.idx[r["runs"][0]["release"]]) for r in ex]
    o[part] = dict(outcomes=c, exact=wilson(c["exact"], n), consecutive=sum(g == 1 for g in gap), max_apart=max(gap), accepting_side=collections.Counter(y["outcome"] for r in ex for y in r["runs"] if not y["predicted"]),
                   cause=collections.Counter("+".join(x["predicted"]) for r in ex for x in r["runs"] if x["predicted"]), first=min((r["boundary"] for r in ex), key=lambda b: int(b[1:])), last=max((r["boundary"] for r in ex), key=lambda b: int(b[1:])))
o["not_exact"] = [[*k, W[k]["repository"], W[k]["part"], J[k]] for k in W if J[k] != "exact"]
P = [(r, x) for r in list(W.values()) + new for x in r["runs"] if x["predicted"]]; o["predicted_refusals"] = dict(n=len(P), failed=sum(x["outcome"] != "passed" for _, x in P))
o["newest"] = dict(files=len(new), refused=sum(x["outcome"] != "passed" for r in new for x in r["runs"]), release=new[0]["runs"][0]["release"])
good = {k[1] for k in W if k[0] == "start" and J[k] == "exact"}; census = [x for x in csv.DictReader(open(f"{ROOT}/data/census_floors.csv")) if x["status"] == "open"]
o["open_files_with_a_confirmed_floor"] = {g: wilson(sum(x["floor"] in good for x in census if x[g] == "1"), sum(x[g] == "1" for x in census)) for g in ("random", "top")}
json.dump(o, open(f"{ROOT}/results/boundary_six_summary.json", "w"), indent=1); print(json.dumps(o, indent=0))
