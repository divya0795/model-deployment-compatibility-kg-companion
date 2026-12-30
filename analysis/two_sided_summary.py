#!/usr/bin/env python3
"""Studies W, X, D and P: the contract with both sides against loads whose predictions were committed first. One rule for every load: accepted means that the program created all tensors, refused that it ended with an error before.
A part of a split file cannot hold all tensors; if the accepting release misses a tensor it does not decide. -> results/two_sided_summary.json"""
import collections, json, os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{ROOT}/kg", f"{ROOT}/analysis"]
from census import wilson
from contract import DEMANDS, History
H = History(tensors=False); rows = lambda n: [json.loads(l) for l in open(f"{ROOT}/results/{n}.jsonl")] if os.path.exists(f"{ROOT}/results/{n}.jsonl") else []; ran = lambda x: x["outcome"] not in ("program does not start", "timeout"); SIDE2 = set(DEMANDS.values())
MSG = {"arch": r"unknown (?:model )?architecture", "pre": r"unknown pre-tokenizer", "tokenizer": r"unknown tokenizer", "type": r"invalid ggml type|GGML_TYPE_COUNT|bad ggml type|invalid type|TYPE_\w+ REMOVED", "tensors": r"wrong number of tensors|missing tensor|tensor '[^']*' (?:not found|is missing)",
       "gguf_version": r"GGUFv1 is no longer|only supports up to version|unsupported file version", "missing key": r"key not found|not found in model", "key type": r"wrong type|wrong array length|has wrong", "missing tensor": r"missing tensor|tensor '[^']*' (?:not found|is missing)", "tensor shape": r"wrong shape", "check": r""}
MISSING = re.compile(MSG["missing tensor"] + "|wrong number of tensors"); squash = lambda t: re.sub(r"[^a-z0-9]+", "", (t or "").lower())


def as_predicted(x, why, detail=None):
    """Whether the program's message is that of the predicted check. For a check in the code the words of its own message must occur in it; for a key, a tensor or a shape the name must."""
    e = x["error"] or ""
    for w in why:
        if w == "check":
            t = re.sub(r"std :: runtime_error|std::runtime_error|assertion|format|arch_name", "", detail or ""); k = max((squash(q) for q in re.split(r"[()+\\%]|&&|\|\|", t)), key=len, default="")
            if k and k[:25] in squash(e):
                return True
        elif re.search(MSG[w], e, re.I) and (w not in SIDE2 or not detail or squash(re.split(r":| has ", detail)[0]) in squash(e)):
            return True
    return False




def judge(R, group=None):
    R = [r for r in R if group is None or r["group"] == group]; o = collections.Counter(); wrong = []
    both = acc = ref = n = na = nr = msg = 0; side = {False: [0, 0], True: [0, 0]}; apart = collections.Counter(); prog = collections.defaultdict(lambda: [0, 0])
    for r in R:
        x, y = (r.get("runs") or {}).get("refuses"), (r.get("runs") or {}).get("accepts")
        if "skipped" in r or x is None or y is None or not ran(x) or not ran(y):
            o["not testable: " + (r.get("skipped", "")[:60] or str([v and v["outcome"] for v in (x, y)]))] += 1; continue
        a, b = y["outcome"] == "passed", x["outcome"] != "passed"
        if r["split"] and not a and MISSING.search(y["error"] or ""):
            o["undecided: one part of a split file"] += 1; continue
        n += 1; acc += a; ref += b; both += a and b; msg += b and as_predicted(x, r["predicted"], r["detail"]); d = bool(SIDE2 & set(r["cause"])); side[d][0] += a and b; side[d][1] += 1; prog[r["program"]][0] += a and b; prog[r["program"]][1] += 1; apart[r["apart"] == 1] += 1
        if not (a and b):
            wrong.append(dict(boundary=r["boundary"], side=r["side"], repository=r["repository"], predicted=r["predicted"], detail=r["detail"], program=r["program"], files=r.get("files"), refusing=[r["refuses"], x["outcome"], (x["error"] or "")[-200:]], accepting=[r["accepts"], y["outcome"], (y["error"] or "")[-200:]]))
    return dict(drawn=len(R), left_out=o, both_sides_right=wilson(both, n), accepting_release_loads=wilson(acc, n), refusing_release_refuses=wilson(ref, n), refused_at_the_predicted_check=wilson(msg, ref), set_by_a_need=wilson(*side[False]), set_by_a_demand=wilson(*side[True]),
                by_program={k: wilson(*v) for k, v in prog.items()}, consecutive_releases=apart[True], causes=collections.Counter("+".join(r["cause"]) for r in R), wrong=wrong)


W, X, D, P = rows("two_sided_floors"), rows("two_sided_boundaries"), rows("two_sided_newest"), rows("later_releases"); o = {}
if W:
    o["W"] = {g: judge(W, g) for g in ("random", "top")}
if X:
    o["X"] = judge(X); o["X"]["starts"] = sum(r["side"] == "start" for r in X); o["X"]["ends"] = sum(r["side"] == "end" for r in X)
if D:
    L = [(r, r["runs"]["refuses"]) for r in D if "refuses" in (r.get("runs") or {})]; o["D"] = dict(files=len(D), loaded_and_decided=len(L), refused=sum(x["outcome"] != "passed" for _, x in L), at_the_predicted_check=sum(as_predicted(x, r["predicted"], r["detail"]) for r, x in L), other_message=[[r["repository"], r["detail"], (x["error"] or "")[-250:]] for r, x in L if not as_predicted(x, r["predicted"], r["detail"])], loads=[[r["repository"], r["detail"]] for r, x in L if x["outcome"] == "passed"], causes=collections.Counter("+".join(r["predicted"]) for r, _ in L))
if P:
    o["P"] = {}
    for g in sorted({r["group"] for r in P}):
        c = collections.Counter(); wrong = []
        for r in P:
            if r["group"] != g:
                continue
            x = r.get("run")
            if not x or not ran(x) or r["split"] and MISSING.search(x["error"] or "") and not r["predicted"]:
                c["not decided"] += 1; continue
            a, b = bool(r["predicted"]), x["outcome"] != "passed"; c[f"predicted {'refused' if a else 'accepted'}, {'refused' if b else 'loads'}"] += 1
            if a != b:
                wrong.append([r["repository"], r["release"], r["predicted"], r["detail"], (x["error"] or "")[-200:]])
        n = sum(v for k, v in c.items() if k != "not decided"); o["P"][g] = dict(counts=c, agreement=wilson(n - len(wrong), n), wrong=wrong, release=sorted({r["release"] for r in P if r["group"] == g}))
ref = [(x["outcome"] != "passed") for R in (W, X) for r in R for x in [(r.get("runs") or {}).get("refuses")] if x and ran(x)] + [r["runs"]["refuses"]["outcome"] != "passed" for r in D if "refuses" in (r.get("runs") or {}) and ran(r["runs"]["refuses"])] + [r["run"]["outcome"] != "passed" for r in P if r["predicted"] and r.get("run") and ran(r["run"])]
q = [(r["program"], as_predicted(r["runs"]["refuses"], r["predicted"], r["detail"])) for R in (W, X) for r in R if (r.get("runs") or {}).get("refuses") and ran(r["runs"]["refuses"])] + [("published", as_predicted(r["runs"]["refuses"], r["predicted"], r["detail"])) for r in D] + [("published", as_predicted(r["run"], r["predicted"], r["detail"])) for r in P if r["predicted"] and r.get("run") and ran(r["run"])]
o["all_predicted_refusals"] = dict(n=len(ref), refused=sum(ref), at_the_predicted_check={k: wilson(sum(b for a, b in q if k in (a, "all")), sum(k in (a, "all") for a, b in q)) for k in ("published", "built", "all")});
UNDONE = "b2139 b2167 b2327 b2680 b2687 b3456 b3564 b4262 b6602 b7434 b7438 b7464 b8517 b8580 b10741 b10749".split(); u = [r for r in X if r["boundary"] in UNDONE]
o["X"]["boundaries_of_losses_later_undone"] = [[r["boundary"], r["side"], r["repository"], "+".join(r["cause"]), r["runs"]["accepts"]["outcome"] == "passed" and r["runs"]["refuses"]["outcome"] != "passed"] for r in u]; json.dump(o, open(f"{ROOT}/results/two_sided_summary.json", "w"), indent=1)
print(json.dumps(o, indent=1)[:9000])
