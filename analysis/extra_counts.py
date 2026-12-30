#!/usr/bin/env python3
"""Small counts quoted in the paper: age of the engine that reporters run (B2b, exploratory), stated minimums per sample,
contract-changing releases per year, and why compatible sets have gaps. -> results/extra_counts.json"""
import collections, csv, datetime as D, json, os, re, statistics as st, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import History, utc, violations
H = History(); out = {}; day = lambda a, b: (D.datetime.fromisoformat(utc(a)) - D.datetime.fromisoformat(utc(b))).total_seconds() / 86400
pins = {(r["app"], r["release"].lstrip("v")): r["date"] for r in map(json.loads, open(f"{ROOT}/data/app_pins.jsonl"))}
rows = [json.loads(l) for l in open(f"{ROOT}/data/field_logs_b_test.jsonl")]
age = collections.defaultdict(list)
for r in rows:
    if r["source"] == "ollama":
        d = pins.get(("ollama", str(r["version"]).lstrip("v")))
        if d:
            age[r["outcome"]].append(day(r["created"] + "T23:59:59+00:00", d))
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
out["ollama_release_age_at_report_days"] = {k: dict(n=len(v), median=round(st.median(v), 1), p75=round(q(v, .75), 1), p90=round(q(v, .9), 1), over_30=sum(x > 30 for x in v)) for k, v in age.items()}
C = json.load(open(f"{ROOT}/results/census.json"))
ch = collections.Counter(H.date[b][:4] for (a0, b0, k0), (b, _, k) in zip(H.runs, H.runs[1:])); out["contract_changing_releases"] = ch; out["releases_per_year"] = collections.Counter(d[:4] for d in H.date)
# What the constraint would have told the Ollama users whose load failed (exploratory): on the day of the report, was there a newer Ollama release
# (its llama.cpp or its own engine) or an upstream release that accepts the rejected value?
P = [dict(r, state=H.by_hash(r["commit"])) for r in map(json.loads, open(f"{ROOT}/data/app_pins.jsonl")) if r["app"] == "ollama" and r["commit"]]; P = [r for r in P if r["state"]]
num = lambda v: tuple(int(x) for x in re.findall(r"\d+", str(v).split("-")[0])[:3]); F50 = [r for r in rows if r["source"] == "ollama" and r["outcome"] == "contract"]


def accepts(x, r, own):
    s = x["state"]; f = {"arch": r["value"]} if r["kind"] == "arch" else dict(pre=r["value"], tok="gpt2")
    return own and r["kind"] == "arch" and r["value"] in x["own_engine"] or not violations(dict(s, arch=s["arch"] | set(x["patched_arch"]), pre_checked=s["pre_checked"] and not x["pre_unchecked"]), f)


# An architecture listed by Ollama's own engine did not help these users: the program passed their file to llama.cpp, which rejected it.
mine = {r["issue"]: next((x for x in P if num(x["release"]) == num(r["version"])), None) for r in F50}
out["ollama_failures_own_engine_lists_the_architecture"] = sum(bool(mine[r["issue"]]) and accepts(mine[r["issue"]], r, True) and not accepts(mine[r["issue"]], r, False) for r in F50)
for own in (False, True):
    adv = collections.Counter(); ids = collections.defaultdict(list)
    for r in F50:
        t = utc(r["created"] + "T23:59:59+00:00"); m = mine[r["issue"]]; before = [x for x in P if utc(x["date"]) <= t and num(x["release"]) > num(r["version"])]; later = [x for x in P if utc(x["date"]) > t]
        f = {"arch": r["value"]} if r["kind"] == "arch" else dict(pre=r["value"], tok="gpt2")
        if m and accepts(m, r, own):
            k = "left out: the reporter's release accepts the value"
        elif any(accepts(x, r, own) for x in before):
            k = "a newer Ollama release loads it"
        elif not violations(H.state(H.at_date(t)), f):
            k = "upstream loads it, no Ollama release does yet"
        else:
            k = "no upstream release yet" if r["ever"] else "upstream never accepts it"
        adv[k] += 1; ids[k].append(r["issue"].split("/")[-1])
        if k.startswith(("upstream loads", "no upstream")):
            adv["(of the two rows not loadable yet, loadable in a later Ollama release)"] += any(accepts(x, r, own) for x in later)
    out["ollama_failures_advice" + ("_own_engine_counted" if own else "")] = dict(counts=adv, issues=ids)
json.dump(out, open(f"{ROOT}/results/extra_counts.json", "w"), indent=1); print(json.dumps(out, indent=1))
