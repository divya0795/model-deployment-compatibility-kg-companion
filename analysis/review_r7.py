#!/usr/bin/env python3
"""Checks after the seventh external review (exploratory). 1 the whole contract frozen on the same days as the tables; 2 files that no release of the day loads; 3 the first files of a kind, matched with the loads of tests W, X and D;
4 the share of recent files that a release six months older cannot load, with owners or floors resampled instead of files; 5 the tables without the account that supplies most files.   -> results/review_r7.json"""
import bisect, collections, csv, datetime as D, json, random
import table_in_advance as A
L = A.L; ROOT = L.ROOT; O = {}
RUNS = collections.defaultdict(list)
for n in ("floors", "boundaries", "newest"):
    for r in map(json.loads, open(f"{ROOT}/results/two_sided_{n}.jsonl")): RUNS[r["repository"]].append((n, r))


def frozen(F, T, K, g, day):
    d = A.P(day + "T00:00:00+00:00"); m = bisect.bisect_right(T, d); n = collections.Counter()
    for u, s, row in F.values():
        full = A.floor(row, len(T), lambda c: True)
        if g not in s or u < d or full is None: continue
        see = lambda c: c[0] != "demand" or any(t < d for t, _ in K.get(c, ()))
        t, c = A.floor(row, m, see), A.floor(row, m, lambda c: True); known = not any(x[0] != "demand" for x in A.at(row, m - 1))
        n["files"] += 1; n["frozen table right"] += known and (m if t is None else t) == full; n["frozen contract right"] += known and (m if c is None else c) == full; n["same answer for the releases that existed"] += t == c
    return dict(day=day, **n)


def day_split(F, T, K, g):
    n = collections.Counter(); first = []
    for f, (u, s, row) in F.items():
        m = bisect.bisect_right(T, u)
        if g not in s or not m: continue
        full = A.floor(row, m, lambda c: True)
        if full is None: n["none"] += 1; continue
        see = lambda c: c[0] != "demand" or any(t < u and x != f for t, x in K.get(c, ()))
        n["with a floor"] += 1
        for k, b in (("names", lambda c: c[0] == "name"), ("names and tensors", lambda c: c[0] != "demand"), ("with demands seen before", see)): n[k] += A.floor(row, m, b) == full
        if A.floor(row, m, lambda c: c[0] != "demand") != full: n["a demand decides, floor"] += 1; n["of them b1285"] += g is not None and T is TL and L.H.names[full] == "b1285"
    return dict(n)


data = {"llama.cpp": A.llama(), "transformers": A.transformers()}; TL = data["llama.cpp"][1]
for name, (F, T) in data.items():
    K = A.shown(F, T); O[name] = {g: dict(day_of_upload=day_split(F, T, K, g), frozen=[frozen(F, T, K, g, d) for d in A.DAYS]) for g in ("random", "top")}
    if name != "llama.cpp": continue
    for g in ("random", "top"):
        n = collections.Counter()
        for f, u, full, a, row in A.t1(F, T, K, g)[1]:
            n["first files"] += 1
            if full is None:
                n["none"] += 1; X = [r for k, r in RUNS[f] if k == "newest"]; n["none, loaded with the newest program"] += bool(X); n["of these refused"] += bool(X) and all(r["runs"]["refuses"]["outcome"] != "passed" for r in X)
            else:
                n["floor"] += 1; X = [L.loaded(r) for k, r in RUNS[f] if k != "newest" and r["boundary"] == L.H.names[full] and r.get("side", "start") == "start"]; X = [x for x in X if x is not None]; n["floor, loaded on both sides"] += bool(X); n["of these right"] += bool(X) and all(X)
                n["floor b1285"] += L.H.names[full] == "b1285"
        O[name][g]["first of a kind"] = dict(n)
    own = collections.Counter(f.split("/")[0] for f, x in F.items() if "random" in x[1]); top, k = own.most_common(1)[0]
    O[name]["largest account in the random sample"] = dict(files=k, of=sum(own.values()), share=round(100 * k / sum(own.values()), 1), daily_table_without_it=A.t1({f: x for f, x in F.items() if not f.startswith(top + "/")}, T, K, "random")[0]["right"])
    R = {i: r for i, r in L.LL.items() if L.META[i][0]["random"] and not i.startswith(top + "/")}; O[name]["ladder without that account"] = {c: v["share"] for c, v in L.ladder(R, "llama.cpp", L.N, L.dist)[0].items()}

# 4: the share of recent files that a release six months older refuses
import census as C
from contract import file_needs, violations
H = C.H; HEAD = {r["id"]: r for r in map(json.loads, open(f"{ROOT}/data/census_headers.jsonl"))}; O["six months older"] = {}
for g in ("random", "top"):
    X = []
    for r in csv.DictReader(open(f"{ROOT}/data/census_floors.csv")):
        i = r["repository"]
        if r[g] != "1" or r["status"] != "open" or r["uploaded"] < "2025-12-28": continue
        need = file_needs(HEAD[i], C.TY.get(i), C.KNOWN, C.NM, C.DM)[0]; j = H.at_date(f"{C.sub(D.date.fromisoformat(r['uploaded']), 6)}T23:59:59+00:00"); X.append((i.split("/")[0], r["floor"], bool(violations(H.state(j), need))))
    q = dict(files=len(X), share=round(100 * sum(x[2] for x in X) / len(X), 1))
    for k, n in enumerate(("owners", "floors")):
        G = collections.defaultdict(list)
        for x in X: G[x[k]].append(x[2])
        v = list(G.values()); rnd = random.Random(4102); s = sorted(100 * sum(map(sum, z)) / sum(map(len, z)) for z in ([rnd.choice(v) for _ in v] for _ in range(4000))); q[f"interval resampling {n}"] = [round(s[100], 1), round(s[3899], 1)]
    O["six months older"][g] = q
json.dump(O, open(f"{ROOT}/results/review_r7.json", "w"), indent=1); print(json.dumps(O, indent=1))
