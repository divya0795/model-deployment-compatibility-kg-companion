#!/usr/bin/env python3
"""A: how the contract changes over 8,674 llama.cpp releases (contract_study_design.md). -> results/contract_evolution.json"""
import collections, datetime as D, json, os, statistics as st, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import History, utc
H = History(tensors=False); n = len(H.rel); day = lambda i: D.date.fromisoformat(utc(H.date[i])[:10])
KINDS = dict(architectures=lambda s: s["arch"], pre_tokenizers=lambda s: s["pre"], tokenizers=lambda s: s["tok"], tensor_types=lambda s: frozenset(s["type"]))
res = dict(releases=n, first=[H.names[0], str(day(0))], last=[H.names[-1], str(day(n - 1))], distinct_states=len({r[3] for r in H.rel}), state_runs=len(H.runs))
res["releases_that_change_it"] = len(H.runs) - 1
ev = []
for k, f in KINDS.items():
    prev = f(H.state(0)); add, rem = [], []
    for a, b, s in H.runs[1:]:
        cur = f(H.states[s])
        add += [(x, a) for x in sorted(cur - prev)]; rem += [(x, a) for x in sorted(prev - cur)]; prev = cur
    ev += [(a, k, "+", x) for x, a in add] + [(a, k, "-", x) for x, a in rem]
    late = [a for _, a in add if day(a) >= D.date(2026, 1, 1)]
    res[k] = dict(at_first=len(f(H.state(0))), at_last=len(f(H.state(n - 1))), added=len(add), removed=[[x, H.names[a], str(day(a))] for x, a in rem],
                  added_per_month_2024=round(sum(day(a).year == 2024 for _, a in add) / 12, 1), added_per_month_2025=round(sum(day(a).year == 2025 for _, a in add) / 12, 1),
                  added_per_month_2026=round(len(late) / 11.8, 1))
days = sorted({day(a) for a, k, s, x in ev if s == "+" and k in ("architectures", "pre_tokenizers")})
y = [d for d in days if d.year == 2026]
gaps = [(b - a).days for a, b in zip(y, y[1:])]
res["days_between_additions_2026"] = dict(median=st.median(gaps), max=max(gaps), n=len(gaps))
i = next(i for i in range(n) if H.state(i)["pre_checked"]); res["pre_check_introduced"] = [H.names[i], str(day(i)), len(H.state(i)["pre"])]
i = next(i for i in range(n) if H.state(i)["tok_checked"]); res["tokenizer_check_introduced"] = [H.names[i], str(day(i))]
i = next(i for i in range(n) if H.state(i)["v1_rejected"]); res["v1_rejected_from"] = [H.names[i], str(day(i))]
# sixth kind: tensors created for an architecture that was already supported
G = History(); six = dict(distinct_states=len({r[3] for r in G.rel}), releases_that_change_it=len(G.runs) - 1); g = lo = 0; arch_g = set(); prev = G.state(0)["tensors"]
for a, b, k in G.runs[1:]:
    cur = G.states[k]["tensors"]
    for x in set(cur) & set(prev):
        if cur[x] - prev[x]:
            g += 1; arch_g.add(x)
        lo += bool(prev[x] - cur[x])
    prev = cur
res["with_created_tensors"] = dict(six, times_an_architecture_gained_tensors=g, architectures_that_gained=len(arch_g), times_an_architecture_lost_tensors=lo, architectures_at_last=len(prev), median_names=st.median(len(v) for v in prev.values()))
json.dump(dict(res, events=[[H.names[a], str(day(a)), k, s, x] for a, k, s, x in sorted(ev)]), open(f"{ROOT}/results/contract_evolution.json", "w"), indent=0)
print(json.dumps(res, indent=1))
