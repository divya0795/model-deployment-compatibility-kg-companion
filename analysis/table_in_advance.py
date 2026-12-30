#!/usr/bin/env python3
"""Would a table written before a file was uploaded have been right for it? (exploratory; rules in design/contract_study_design.md, "A table written in advance", committed before the first count.)
T1, the table of the day: for each census file only the releases published up to the creation of its repository count; answer = floor among them, or none. Tables: names; names + tensors; both + every demand that a census file of an earlier day had failed.
T2, a table that ages: written on a fixed day, asked about all files of later days; reference = the floor among all releases of the study.
The reference is the whole contract. No file is loaded.   -> results/table_in_advance.json"""
import bisect, collections, contextlib, datetime as D, io, json, os, random, re, statistics as st, sys
with contextlib.redirect_stdout(io.StringIO()):
    import table_ladder as L
ROOT = L.ROOT; P = lambda s: D.datetime.fromisoformat(s.replace("Z", "+00:00")); LEVELS = ("names", "names and tensors", "names, tensors and demands seen before"); DAYS = ("2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01")
aware = lambda x: x if x.tzinfo else x.replace(tzinfo=D.timezone.utc)
plain = lambda s: re.sub(r"\d+", "#", s.split(": [")[0])


def llama():
    """{file: (day, sample, floor asked for in T2, one set of (class, check) per release)}, dates of the releases"""
    born = {r["id"]: P(r["createdAt"]) for r in map(json.loads, open(f"{ROOT}/data/census_sample.jsonl"))}; H = L.H; F = {}
    for r, f, iv in L.FILES:
        by = {}
        for s in L.STATES:
            c = set()
            for x in L.violations(H.states[s], f):
                if x in L.SIDE2: k, d = f["refused_by"][H.states[s]["program"]]; c.add(("demand", (f["arch"], k, plain(d))))
                else: c.add((("tensor" if x == "tensors" else "name"), (x, f["arch"] if x in ("arch", "tensors") else str(f.get(x)))))
            by[s] = frozenset(c)
        F[r["id"]] = (born[r["id"]], [g for g in ("random", "top") if r[g]], runs([by[x[3]] for x in H.rel]))
    return F, [aware(D.datetime.fromisoformat(x)) for x in H._m]


def transformers():
    F = {}
    for f in L.S:
        row = []
        for x in L.V[f]:
            c = L.of_config(x); row.append(frozenset() if not c else frozenset({("name", (L.S[f]["model_type"], c[0]))}) if c[0] in ("type", "name") else frozenset({("demand", (L.S[f]["model_type"], x[1], x[4]))}))
        F[f] = (P(L.S[f]["createdAt"]), [g for g in ("random", "top") if L.S[f][g]], runs(row))
    T = []; m = None
    for x in map(aware, L.T0): m = x if m is None else max(m, x); T.append(m)
    return F, T


def runs(row):
    """The row as runs of equal releases: [(first release, refusals)]."""
    return [(i, x) for i, x in enumerate(row) if not i or x != row[i - 1]]


def at(row, i): return row[bisect.bisect_right(row, i, key=lambda r: r[0]) - 1][1]


def floor(row, n, bad):
    """First release from which all of the first n accept; None if the last of them refuses. bad(c): the table knows this refusal."""
    end = None
    for a, x in reversed(row):
        if a >= n: continue
        if any(bad(c) for c in x): return end
        end = a
    return 0


def shown(F, T, skip=frozenset()):
    """check -> [(moment from which it could be known, file)], the two earliest: the file exists and a release that refuses it for this check is out"""
    X = collections.defaultdict(list)
    for f, (u, _, row) in F.items():
        if f in skip: continue
        first = {}
        for i, cs in row:
            for c in cs:
                if c[0] == "demand": first.setdefault(c, i)
        for c, i in first.items(): X[c].append((max(u, T[i]), f))
    return {c: sorted(v)[:2] for c, v in X.items()}


def t1(F, T, known, group):
    n = [0] * 3; tot = none = 0; bad = []; kinds = collections.Counter(); dem = 0
    for f, (u, g, row) in F.items():
        m = bisect.bisect_right(T, u)
        if group not in g or not m: continue
        tot += 1; full = floor(row, m, lambda c: True); none += full is None
        see = lambda c: c[0] != "demand" or any(t < u and x != f for t, x in known.get(c, ()))
        a = [floor(row, m, lambda c: c[0] == "name"), floor(row, m, lambda c: c[0] != "demand"), floor(row, m, see)]
        for k in range(3): n[k] += a[k] == full
        dem += a[1] != full
        if a[2] != full: bad.append((f, u, full, a[2], row))
    return dict(files=tot, no_release_of_the_day_loads=none, right={l: [n[k], round(100 * n[k] / tot, 1)] for k, l in enumerate(LEVELS)}, need_a_demand=dem, need_a_demand_not_seen_before=len(bad)), bad


def t2(F, T, known, group, day):
    d = P(day + "T00:00:00+00:00"); m = bisect.bisect_right(T, d); n = [0] * 3; tot = new = 0; N = len(T)
    for f, (u, g, row) in F.items():
        if group not in g or u < d: continue
        full = floor(row, N, lambda c: True)
        if full is None: continue
        tot += 1
        if any(c[0] != "demand" for c in at(row, m - 1)): new += 1; continue                     # a name or tensor that no release up to the day of the table knows
        see = lambda c: c[0] != "demand" or any(t < d for t, _ in known.get(c, ()))
        for k, b in enumerate((lambda c: c[0] == "name", lambda c: c[0] != "demand", see)):
            # rows describe releases up to the day of the table only
            x = floor(row, m, b); n[k] += (m if x is None else x) == full
    return dict(day=day, releases_then=m, files=tot, name_or_tensor_unknown_then=new, right={l: [n[k], round(100 * n[k] / tot, 1)] for k, l in enumerate(LEVELS)})


def main():
    O = {}
    for name, (F, T) in (("llama.cpp", llama()), ("transformers", transformers())):
        K = shown(F, T); O[name] = {}
        for g in ("random", "top"):
            q, bad = t1(F, T, K, g); q["thinned"] = {}
            for s in (2, 4):
                v = []
                for k in range(20):
                    rnd = random.Random(4102 + k); keep = set(rnd.sample(sorted(F), len(F) // s)); v.append(t1(F, T, shown(F, T, set(F) - keep), g)[0]["need_a_demand_not_seen_before"])
                q["thinned"][f"1/{s}"] = dict(not_seen_before_mean=st.mean(v), lowest=min(v), highest=max(v))
            c = collections.Counter()
            for f, u, full, a, row in bad:
                m = bisect.bisect_right(T, u); i = m - 1 if full is None else full - 1; w = [x[1] for x in at(row, i) if x[0] == "demand"]; c[str(w[0] if w else None), "none" if full is None else "floor"] += 1
            q["cases"] = [[*k, v] for k, v in c.most_common()]; q["ageing"] = [t2(F, T, K, g, d) for d in DAYS]; O[name][g] = q
        gap = [(b[0] - a[0]).total_seconds() / 86400 for a, b in (v for v in K.values() if len(v) == 2)]
        O[name]["checks"] = dict(distinct=len(K), seen_in_one_file_only=sum(len(v) == 1 for v in K.values()), median_days_from_first_to_second_file=round(st.median(gap), 1) if gap else None)
    json.dump(O, open(f"{ROOT}/results/table_in_advance.json", "w"), indent=1, default=str)
    for a in O:
        for g in ("random", "top"): q = dict(O[a][g]); c = q.pop("cases"); print(a, g, json.dumps(q, indent=1)); print(*c[:25], sep="\n")
        print(a, O[a]["checks"])


if __name__ == "__main__": main()
