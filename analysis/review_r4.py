#!/usr/bin/env python3
"""Numbers added after the fourth external review: the first side alone on test W, intervals that respect shared floors, how much of test X repeats the development data, demand floors with and without the vocabulary group, what the values of the Mistral-Nemo files share with
files an older release loads, releases that changed the loading code, and the cost of finding a floor by loading instead. -> results/review_r4.json"""
import collections, gzip, json, math, os, random, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{ROOT}/kg", f"{ROOT}/exec", f"{ROOT}/analysis"]
from census import wilson
from contract import DEMANDS, violations
import two_sided as T
H = T.H; N = T.N; SIDE2 = set(DEMANDS.values()); rows = lambda n: [json.loads(l) for l in open(f"{ROOT}/results/{n}.jsonl")]; O = {}; ran = lambda x: x and x["outcome"] not in ("program does not start", "timeout")
MISSING = re.compile(r"missing tensor|tensor '[^']*' (?:not found|is missing)|wrong number of tensors")


def decided(R):
    for r in R:
        x, y = (r.get("runs") or {}).get("refuses"), (r.get("runs") or {}).get("accepts")
        if ran(x) and ran(y) and not (r["split"] and y["outcome"] != "passed" and MISSING.search(y["error"] or "")): yield r, y["outcome"] == "passed" and x["outcome"] != "passed"


def cluster(L, B=10000):
    g = collections.defaultdict(list); [g[b].append(ok) for b, ok in L]; g = list(g.values()); rnd = random.Random(4102); v = sorted((lambda s: sum(map(sum, s)) / sum(map(len, s)))([g[rnd.randrange(len(g))] for _ in g]) for _ in range(B)); return dict(floors=len(g), ci=[round(v[int(.025 * B)], 3), round(v[int(.975 * B)], 3)])


for g in ("random", "top"):
    D = [(r, ok) for r, ok in decided(rows("two_sided_floors")) if r["group"] == g]; q = {}
    for p, Z in (("all", D), ("published", [z for z in D if z[0]["program"] == "published"])):
        need = [z for z in Z if not SIDE2 & set(z[0]["cause"])]; dem = [z for z in Z if SIDE2 & set(z[0]["cause"])]; k = lambda Y: sum(ok for _, ok in Y)
        # Where a demand sets the floor, the needs alone name an earlier release. That release is wrong whether or not ours is right.
        q[p] = dict(both_sides=wilson(k(Z), len(Z)), needs_alone=wilson(k(need), len(Z)), floor_set_by_need=wilson(k(need), len(need)), floor_set_by_demand=wilson(k(dem), len(dem)), both_sides_by_floor=cluster([(r["boundary"], ok) for r, ok in Z]))
    O["W " + g] = q
six = rows("boundary_six"); same_file = {(r["boundary"], r["repository"]) for r in six}; same = {(r["boundary"], r.get("side", "start")) for r in six}; c = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in rows("two_sided_boundaries"): c["same boundary and file" if (r["boundary"], r["repository"]) in same_file else "same boundary, other file" if (r["boundary"], r["side"]) in same else "new boundary"][2] += 1
for r, ok in decided(rows("two_sided_boundaries")): x = c["same boundary and file" if (r["boundary"], r["repository"]) in same_file else "same boundary, other file" if (r["boundary"], r["side"]) in same else "new boundary"]; x[0] += ok; x[1] += 1; x[3] += bool(SIDE2 & set(r["cause"]))
O["X against the earlier boundary test"] = {k: dict(tested=v[2], right=wilson(v[0], v[1]), set_by_a_demand=v[3]) for k, v in c.items()}
seen = {r["repository"] for r in six} | {(r["repository"] if "repository" in r else r["file"]["id"]) for n in ("boundary_llama", "boundary_regress", "census_check") for r in rows(n) if r.get("file")}
O["D files loaded before in development"] = sum(r["repository"] in seen for r in rows("two_sided_newest"))
P = [r for n in ("two_sided_floors", "two_sided_boundaries") for r in rows(n)]; pred = [(r["predicted"]) for r in P if ran((r.get("runs") or {}).get("refuses"))] + [r["predicted"] for r in rows("two_sided_newest")] + [r["predicted"] for r in rows("later_releases") if r["predicted"] and ran(r.get("run"))]
O["predicted refusals resting on a demand only"] = [sum(set(p) <= SIDE2 for p in pred), len(pred)]
L = [(r, f, iv) for r, f, iv in T.files() if iv and iv[-1][1] == N - 1]
for g in ("random", "top"):
    Z = [(r, f, iv, violations(H.state(iv[-1][0] - 1), f)) for r, f, iv in L if r[g] and iv[-1][0]]; n = sum(1 for r, f, iv in L if r[g]); d = [z for z in Z if set(z[3]) <= SIDE2 and z[3]]; voc = [z for z in d if H.names[z[2][-1][0]] == "b1285"]
    O["demand floors " + g] = dict(open=n, demand=wilson(len(d), n), vocabulary_scores=len(voc), without_them=wilson(len(d) - len(voc), n))
h = {}
for l in gzip.open(f"{ROOT}/data/headers.jsonl.gz", "rt"): r = json.loads(l); h[r["id"], r["file"]] = {k: json.dumps(v) for k, v in r["kv"].items() if k.startswith("llama.")}
i = H.names.index("b3434"); old, nemo = set(), []
for r, f, iv in L:
    if f["arch"] != "llama": continue
    if H.names[iv[-1][0]] == "b3436" and set(violations(H.state(i), f)) & SIDE2: nemo.append(h[r["id"], r["file"]])
for r, f, iv in T.files():
    if f["arch"] == "llama" and any(a <= i <= b for a, b in iv): old |= set(h[r["id"], r["file"]].items())
O["Mistral-Nemo shape floor"] = dict(files=len(nemo), every_llama_value_occurs_in_a_file_b3434_loads=sum(set(x.items()) <= old for x in nemo))
S = json.load(gzip.open(f"{ROOT}/data/loader_source.json.gz", "rt"))["release_state"]; O["releases that changed the loading code"] = [sum(a != b for a, b in zip(S, S[1:])), len(S)]
pub = [t for t in H.names if t in T.PUB]; O["floor by loading"] = dict(releases=N, with_a_published_program=len(pub), loads_per_file_by_bisection=math.ceil(math.log2(len(pub))), first_published=pub[0], open_random_files_with_floor_before_it=sum(1 for r, f, iv in L if r["random"] and iv[-1][0] < H.names.index(pub[0])))
json.dump(O, open(f"{ROOT}/results/review_r4.json", "w"), indent=1); print(json.dumps(O, indent=1))
