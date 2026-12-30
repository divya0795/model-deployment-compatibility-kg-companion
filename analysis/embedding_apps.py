#!/usr/bin/env python3
"""D: how far applications that embed llama.cpp trail its contract (contract_study_design.md). -> results/embedding_apps.json"""
import collections, datetime as D, json, os, statistics as st, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import History, demands, utc, violations
H = History(programs=True); DM = {k[0]: v for k, v in demands().items()}; APPS = ["LocalAI", "Ollama", "llama-cpp-python", "LLamaSharp"]; END = utc("2026-12-28T00:00:00Z")
P = collections.defaultdict(list)
for l in open(f"{ROOT}/data/app_pins.jsonl"):
    r = json.loads(l)
    if r["commit"]:
        P[{"ollama": "Ollama"}.get(r["app"], r["app"])].append(r)
t = lambda s: D.datetime.fromisoformat(s); days = lambda a, b: (t(b) - t(a)).total_seconds() / 86400
first = {}                                   # architecture -> first upstream release
for i in range(len(H.rel)):
    if i and H.rel[i][3] == H.rel[i - 1][3]:
        continue
    for x in H.state(i)["arch"]:
        first.setdefault(x, i)
newest = H.state(len(H.rel) - 1)["arch"]


def km(obs, q=0.5):
    """Kaplan-Meier quantile of (time, event)."""
    s, n = 1.0, len(obs)
    for x in sorted({x for x, e in obs if e}):
        d = sum(e and y == x for y, e in obs); r = sum(y >= x for y, _ in obs); s *= 1 - d / r
        if s <= 1 - q:
            return round(x, 1)
    return None


def km_at(obs, t0):
    s = 1.0
    for x in sorted({x for x, e in obs if e and x <= t0}):
        s *= 1 - sum(e and y == x for y, e in obs) / sum(y >= x for y, _ in obs)
    return round(1 - s, 3)


res = {}
for app in APPS:
    rs = sorted(P[app], key=lambda r: utc(r["date"])); w = [r for r in rs if utc(r["date"]) >= "2024-07"]
    age = [days(utc(r["commit_date"]), utc(r["date"])) for r in w]
    st_of = {r["release"]: H.by_hash(r["commit"]) for r in rs}
    gap = [days(utc(a["date"]), utc(b["date"])) for a, b in zip(w, w[1:])]
    obs, obs_own = [], []
    for x, i in first.items():
        u = utc(H.date[i])
        if u < max("2024-07", utc(rs[0]["date"])) or x not in newest:
            continue
        for out, own in ((obs, False), (obs_own, True)):
            hit = next((r for r in rs if x in st_of[r["release"]]["arch"] or x in r["patched_arch"] or (own and x in r["own_engine"])), None)
            out.append((max(0.0, days(u, utc(hit["date"]))), True) if hit else (days(u, END), False))
    last = w[-1]; s = st_of[last["release"]]
    # share of days in the last year on which the newest release lacked at least one upstream architecture older than 14 days
    res[app] = dict(releases=len(w), first=w[0]["date"][:10], last_release=last["release"], last_date=last["date"][:10], last_pin_date=last["commit_date"][:10],
                    engine_age_at_release_median=round(st.median(age), 1), engine_age_at_release_p90=round(sorted(age)[int(.9 * len(age))], 1),
                    days_between_releases_median=round(st.median(gap), 1), engine_age_at_end=round(days(utc(last["commit_date"]), END), 1),
                    architectures=len(obs), adopted=sum(e for _, e in obs), lag_median=km(obs), lag_p75=km(obs, .75), lag_p90=km(obs, .9), within_30_days=km_at(obs, 30),
                    own_engine=dict(adopted=sum(e for _, e in obs_own), lag_median=km(obs_own), lag_p75=km(obs_own, .75), lag_p90=km(obs_own, .9), within_30_days=km_at(obs_own, 30)), missing_at_end=len(newest - s["arch"]), missing=sorted(newest - s["arch"])[:60])
    # reach: files of the census uploaded in the last 12 months that upstream accepts, tried on the application's newest release at a given day
    N = json.load(open(f"{ROOT}/data/census_recent_needs.json")); acc = {}
    for f in N:
        f["need"]["refused_by"] = DM.get(f["id"], {})

    def accepts(r, f, own):
        x = st_of[r["release"]]
        if own and f["arch"] in r["own_engine"]:
            return True
        return not violations(dict(x, arch=x["arch"] | set(r["patched_arch"]), pre_checked=x["pre_checked"] and not r["pre_unchecked"]), f)
    for s_ in ("random", "top"):
        Z = [f for f in N if f[s_]]; o = {}; day = lambda f, lag: (D.date.fromisoformat(f["up"]) + D.timedelta(days=lag)).isoformat() + "T23:59:59"
        for own in (False, True):
            for last_lag in (30, 90):                                   # the same files at every lag: those uploaded at least last_lag days before the end
                Y = [f for f in Z if day(f, last_lag) <= END]
                for lag in (0, 30, 90)[:2 if last_lag == 30 else 3]:
                    k = sum(accepts([r for r in rs if utc(r["date"]) <= day(f, lag)][-1], f["need"], own) for f in Y)
                    o[f"after_{lag}_days_of_files_{last_lag}_days_old" + ("_own" if own else "")] = [k, len(Y), round(k / len(Y), 3)]
            k = sum(accepts(last, f["need"], own) for f in Z); o["newest_release" + ("_own" if own else "")] = [k, len(Z), round(k / len(Z), 3)]
        res[app]["reach_" + s_] = o
    res[app]["km"] = [[x, km_at(obs, x)] for x in range(0, 181, 5)]; res[app]["km_own"] = [[x, km_at(obs_own, x)] for x in range(0, 181, 5)]
json.dump(res, open(f"{ROOT}/results/embedding_apps.json", "w"), indent=1)
for k, v in res.items():
    print(k, {a: b for a, b in v.items() if a not in ("missing", "km", "km_own")})
