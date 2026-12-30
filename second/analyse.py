#!/usr/bin/env python3
"""Second reader, step 4: intervals, floors, what sets them, losses, replay, lag and the stamp. Input: data/transformers_history.json.gz (from pack.py) and data/transformers_sample.jsonl
-> results/transformers.json"""
import collections, datetime as D, gzip, json, os, re, statistics as st, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
wil = lambda k, n, z=1.959964: [round(100 * (k / n + z * z / 2 / n) / (1 + z * z / n) - s * 100 * z * ((k / n * (1 - k / n) + z * z / 4 / n) / n) ** .5 / (1 + z * z / n), 1) for s in (1, -1)] if n else None
t = lambda s: D.datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)


def kind(x):
    """loads | need (a model type is looked up and not found) | environment | demand"""
    if x[0] == "loads": return "loads"
    exc, msg, line = x[1], x[2], x[4]
    if exc in ("ImportError", "ModuleNotFoundError"): return "environment"
    if "does not recognize this architecture" in msg or "Unrecognized model" in msg or (exc == "KeyError" and (x[3].startswith("models/auto/configuration_auto.py") or "CONFIG_MAPPING" in line)): return "need"
    return "demand"


DAY = "--dependencies-of-the-day" in sys.argv


def load():
    d = json.load(gzip.open(f"{ROOT}/data/transformers_history{'_day' if DAY else ''}.json.gz", "rt")); S = {f"{r['n']:04d}": r for r in map(json.loads, open(f"{ROOT}/data/transformers_sample.jsonl")) if r["outcome"] == "eligible"}
    V = {f: [d["outcomes"][i] for i in row] for f, row in d["verdicts"].items()}; return d["releases"], S, V


def intervals(row):
    out = []
    for i, x in enumerate(row):
        if x[0] == "loads":
            if out and out[-1][1] == i - 1: out[-1][1] = i
            else: out.append([i, i])
    return out


def main():
    R, S, V = load(); n = len(R); date = [t(r["date"]) for r in R]; name = [r["version"] for r in R]; I = {f: intervals(V[f]) for f in V}; O = {}
    all_ = [r for r in map(json.loads, open(f"{ROOT}/data/transformers_sample.jsonl"))]
    O["outcomes"] = {g: dict(collections.Counter(r["outcome"] for r in all_ if r[g])) for g in ("random", "top")}
    O["environment_refusals"] = dict(collections.Counter(x[4] for f in V for x in V[f] if kind(x) == "environment"))
    for g in ("random", "top"):
        F = [f for f in S if S[f][g]]; m = len(F); op = [f for f in F if I[f] and I[f][-1][1] == n - 1]; dr = [f for f in F if I[f] and I[f][-1][1] < n - 1]; nv = [f for f in F if not I[f]]
        fl = {f: I[f][-1][0] for f in op}; late = [f for f in op if fl[f] > 0]; by = {f: kind(V[f][fl[f] - 1]) for f in late}
        # what the first side alone would give: the start of the last run of releases in which no need is violated
        need = {}
        for f in op:
            i = n - 1
            while i >= 0 and kind(V[f][i]) != "need": i -= 1
            need[f] = i + 1
        wrong = [f for f in op if need[f] != fl[f]]
        q = dict(files=m, open=len(op), dropped=len(dr), never=len(nv), floor_after_first=len(late), floor_set_by=dict(collections.Counter(by.values())), demand_share=round(100 * sum(v == "demand" for v in by.values()) / len(op), 1), demand_share_ci=wil(sum(v == "demand" for v in by.values()), len(op)),
                 needs_alone_wrong=len(wrong), needs_alone_days_early=round(st.median((date[fl[f]] - date[need[f]]).days for f in wrong)) if wrong else None, distinct_floors=len(set(fl.values())), gap=sum(len(I[f]) > 1 for f in op),
                 demand_lines=collections.Counter(re.sub(r"\d+", "#", V[f][fl[f] - 1][4]) + " | " + S[f]["model_type"] for f in late if by[f] == "demand").most_common(12), dropped_why=collections.Counter(V[f][-1][4] + " | " + V[f][-1][2][:90] for f in dr).most_common(15), never_why=collections.Counter(kind(V[f][-1]) + " " + S[f]["model_type"] for f in nv).most_common(15))
        for months, days in ((6, 182), (12, 365)):
            X = [f for f in F if t(S[f]["createdAt"]) >= date[0] + D.timedelta(days) and I[f]]; Y = [f for f in X if t(S[f]["createdAt"]) >= D.datetime(2025, 12, 28)]
            old = lambda f: max(i for i in range(n) if date[i] <= t(S[f]["createdAt"]) - D.timedelta(days)); bad = lambda Z: sum(V[f][old(f)][0] != "loads" for f in Z)
            q[f"release_{months}_months_older_refuses"] = dict(all=[bad(X), len(X), wil(bad(X), len(X))], last_year=[bad(Y), len(Y), wil(bad(Y), len(Y))])
        # the stamp: is it a minimum?
        num = lambda v: tuple(map(int, re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", v).groups(default=0))); idx = {num(v): i for i, v in enumerate(name)}; St = collections.Counter(); gap = []; names = []
        for f in op:
            s = S[f].get("stamp")
            if not isinstance(s, str) or not re.match(r"\d+\.\d+", s): St["no stamp"] += 1; continue
            b = num(s)
            if b < (4,): St["before 4.0"] += 1; continue
            lo = num(name[fl[f]]); St["equal" if b == lo else "later than the floor" if b > lo else "earlier than the floor"] += 1
            if b > lo: gap.append(sum(lo <= num(v) < b for v in name))
            if b in idx:
                bad = V[f][idx[b]][0] != "loads"; St["stamped release studied"] += 1; St["stamped release refuses"] += bad; St["stamped release refuses, not a development version"] += bad and "dev" not in s; bad and names.append([S[f]["id"], s, name[fl[f]]])
        q["stamp"] = dict(St, refused_by_stamped_release=names, releases_wrongly_excluded_median=st.median(gap) if gap else None); O[g] = q
    # losses and replay over all files
    E = collections.defaultdict(list)
    for f in S:
        for k, (a, b) in enumerate(I[f]):
            if b < n - 1: E[b + 1].append((f, I[f][k + 1][0] if k + 1 < len(I[f]) else None))
    L = []
    for i, X in sorted(E.items()):
        why = collections.defaultdict(list)
        for f, back in X: why[V[f][i][4], V[f][i][3].split(":")[0], V[f][i][1]].append((f, back))
        L.append(dict(release=name[i], date=R[i]["date"][:10], files=len(X), existing=sum(t(S[f]["createdAt"]) <= date[i] for f, _ in X), never_again=sum(b is None for _, b in X),
                      causes=[dict(line=k[0], file=k[1], error=k[2], kind=kind(V[Y[0][0]][i]), files=len(Y), existing=sum(t(S[f]["createdAt"]) <= date[i] for f, _ in Y), message=V[Y[0][0]][i][2][:160], again=dict(collections.Counter(name[b] if b else "never" for _, b in Y)), example=S[Y[0][0]]["id"], model_types=dict(collections.Counter(S[f]["model_type"] for f, _ in Y).most_common(6))) for k, Y in sorted(why.items(), key=lambda z: -len(z[1]))]))
    O["losses"] = dict(files=len(S), files_refused=len({f for X in E.values() for f, _ in X}), files_refused_that_existed=len({f for i, X in E.items() for f, _ in X if t(S[f]["createdAt"]) <= date[i]}), releases=len(L), alarms=sum(x["existing"] > 0 for x in L), refused_today_after_loading=len([f for f in S if I[f] and I[f][-1][1] < n - 1]), list=L)
    json.dump(O, open(f"{ROOT}/results/transformers{'_day' if DAY else ''}.json", "w"), indent=1)
    for g in ("random", "top"): print(g, json.dumps(O["outcomes"][g])); print(json.dumps(O[g], indent=1))
    print({k: v for k, v in O["losses"].items() if k != "list"}, O["environment_refusals"])
    for x in L:
        print(x["release"], x["date"], "files", x["files"], "existing", x["existing"], "never again", x["never_again"])
        for c in x["causes"][:6]: print("    ", c["files"], c["existing"], c["kind"], c["error"], c["file"], "|", c["message"][:110].replace("\n", " "), "|", c["model_types"], "|", dict(list(c["again"].items())[:4]))


if __name__ == "__main__": main()
