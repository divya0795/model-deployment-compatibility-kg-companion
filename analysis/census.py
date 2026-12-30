#!/usr/bin/env python3
"""C: which llama.cpp release the Hub's GGUF files need (contract_study_design.md). -> results/census.json, data/census_floors.csv"""
import argparse, collections, csv, datetime as D, json, os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import DEMANDS, History, demands, file_needs, tensor_names, utc, violations
H = History(programs=True); NM = tensor_names(); DM = demands(); SIDE2 = set(DEMANDS.values()); KNOWN = frozenset().union(*(s["type"] for s in H.states)); TY = {t["id"]: t for t in map(json.loads, open(f"{ROOT}/data/census_types.jsonl"))}; N = len(H.rel); day = lambda s: D.date.fromisoformat(utc(s)[:10]); END = D.date(2026, 12, 28)


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n; d = 1 + z * z / n; m = p + z * z / 2 / n; h = z * ((p * (1 - p) + z * z / 4 / n) / n) ** .5
    return dict(k=k, n=n, share=round(p, 4), ci=[round((m - h) / d, 4), round((m + h) / d, 4)])


def sub(d, months):
    y, m = d.year, d.month - months
    while m < 1:
        m += 12; y -= 1
    return D.date(y, m, min(d.day, 28))


STATE = re.compile(r"(?:require|need|minimum|at least|or (?:later|newer|higher|above)|>=|support(?:ed)?|compatible|starting|from (?:release|version|build)|since|newer than|after|release|quantiz|using|use)[^\n]*?\bb(\d{4,5})\b|\bb(\d{4,5})\b[^\n]*?(?:or (?:later|newer|higher|above)|\+|require|need|minimum)", re.I)
MIN = re.compile(r"(?:requir|need|minimum|at least|>=|starting (?:from|with)|newer than|must (?:use|be)|you'll need|ensure|make sure|only works?|works? (?:only )?(?:with|from|on))[^\n]*?\bb(\d{4,5})\b|\bb(\d{4,5})\b\s*(?:or|and|\+|\()\s*(?:later|newer|higher|above|up|or)?", re.I)
QUANTBY = re.compile(r"(?:using|with|from)[^\n]{0,60}llama\.cpp[^\n]{0,80}release[^\n]{0,40}\bb(\d{4,5})\b", re.I)


def stale(files, k):
    """Share of files that the newest release k months before their upload cannot load. Files uploaded before k months of GGUF releases existed are left out."""
    js = [(H.at_date(f"{sub(f['up'], k)}T23:59:59+00:00"), f) for f in files]; js = [(j, f) for j, f in js if j >= 0]
    w = wilson(sum(bool(violations(H.state(j), f["need"])) for j, f in js), len(js))
    return dict(w, left_out=len(files) - len(js)) if w and len(js) < len(files) else w


def H_day(i):
    return day(H.date[i])


def st_days(x):
    x = sorted(x); return dict(n=len(x), median=x[len(x) // 2] if x else None, max=x[-1] if x else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--headers", default=f"{ROOT}/data/census_headers.jsonl"); a = ap.parse_args()
    tsrc = collections.Counter(); R = [json.loads(l) for l in open(a.headers)]; HD = {r["id"]: r for r in R}; F = []; excl = {"random": collections.Counter(), "top": collections.Counter()}
    fdate = json.load(open(f"{ROOT}/data/census_file_dates.json")) if os.path.exists(f"{ROOT}/data/census_file_dates.json") else {}
    for r in R:
        kv = r.get("kv") or {}; why = r.get("error"); why = why and (why if why.startswith(("HTTP", "no model", "not GGUF", "big")) else "read error")
        if not why and (kv.get("general.type") in ("adapter", "mmproj", "imatrix", "vocab") or kv.get("general.architecture") in ("clip", "imatrix")):
            why = "not a language model file"
        if not why and not kv.get("general.architecture"):
            why = "no architecture key"
        for s in ("random", "top"):
            if r[s]:
                excl[s][why or "analysed"] += 1
        if why:
            continue
        need, src = file_needs(r, TY.get(r["id"]), KNOWN, NM, DM); ft = kv.get("general.file_type"); tsrc[src] += 1
        i, st = H.floor(need); iv = H.intervals(need); reasons = violations(H.state(N - 1), need)
        up = day(fdate.get(r["id"]) or r["createdAt"])
        cause = violations(H.state(i - 1), need) if i else []
        F.append(dict(id=r["id"], random=r["random"], top=r["top"], downloads=r["downloads"], up=up, need=need, file_type=ft, i=i, status=st, n_iv=len(iv),
                      floor=None if i is None else H.names[i], floor_date=None if i is None else day(H.date[i]), reasons=reasons, cause=cause,
                      declares=[k for k in kv if re.search(r"minimum|requires|llama.*version|engine.*version", k)], card=r.get("card") or []))
    res = {"tensor_type_source": dict(tsrc)}
    five = [(f, H.floor({k: v for k, v in f["need"].items() if k not in ("tensors", "refused_by")})) for f in F]                         # without the sixth kind
    six = [(f, H.floor({k: v for k, v in f["need"].items() if k != "refused_by"})) for f in F]                       # without the demands
    res["tensors_known"] = dict(files=sum("tensors" in f["need"] for f in F)); res["demands_known"] = dict(files=sum((f["id"], HD[f["id"]]["file"]) in DM for f in F))
    res["needs_alone_differ"] = {s: wilson(sum((f["i"], f["status"]) != o for f, o in six if f[s]), sum(f[s] for f in F)) for s in ("random", "top")}
    res["needs_alone_too_early_days"] = {s: st_days([(H_day(f["i"]) - H_day(o[0])).days for f, o in six if f[s] and f["status"] == o[1] == "open" and f["i"] > o[0]]) for s in ("random", "top")}
    res["needs_alone_status_change"] = {s: dict(collections.Counter(f"{o[1]} -> {f['status']}" for f, o in six if f[s] and o[1] != f["status"])) for s in ("random", "top")}
    res["five_kinds_differ"] = {s: wilson(sum((f["i"], f["status"]) != o for f, o in five if f[s]), sum(f[s] for f in F)) for s in ("random", "top")}
    one = [(f, H.floor(file_needs(h, None, KNOWN, NM, DM)[0])) for f, h in ((f, HD[f["id"]]) for f in F)]                    # what the main type alone would have given
    res["main_type_only_differs"] = {s: wilson(sum((f["i"], f["status"]) != o for f, o in one if f[s]), sum(f[s] for f in F)) for s in ("random", "top")}
    for s in ("random", "top"):
        X = [f for f in F if f[s]]; n = len(X); o = {"excluded": dict(excl[s]), "analysed": n}
        o["status"] = {k: wilson(sum(f["status"] == k for f in X), n) for k in ("open", "dropped", "never")}
        o["unsupported_values"] = collections.Counter(f["need"]["arch"] if "arch" in f["reasons"] else "+".join(f["reasons"]) + ":" + str(f["need"]["pre"] if "pre" in f["reasons"] else f["need"]["types"]) for f in X if f["status"] != "open").most_common(40)
        op = [f for f in X if f["status"] == "open"]
        o["floor_by_year"] = dict(collections.Counter(str(f["floor_date"].year) for f in op))
        o["floor_set_by"] = dict(collections.Counter("+".join(f["cause"]) or "first release" for f in op))
        o["floor_set_by_a_demand"] = wilson(sum(bool(SIDE2 & set(f["cause"])) for f in op), len(op)); o["newest_release_refuses_for_a_demand"] = [[f["id"], f["status"], f["need"]["refused_by"][H.state(N - 1)["program"]]] for f in X if SIDE2 & set(f["reasons"])]
        arch1 = [H.floor(dict(arch=f["need"]["arch"])) for f in op]; o["architecture_alone_gives_another_floor"] = wilson(sum(f["i"] != a[0] for f, a in zip(op, arch1)), len(op)); nc = [(f, a) for f, a in zip(op, arch1) if f["cause"] != ["gguf_version"]]; o["architecture_alone_gives_another_floor_without_container"] = wilson(sum(f["i"] != a[0] for f, a in nc), len(op))
        o["distinct_floors"] = len({f["floor"] for f in op}); o["architectures"] = len({f["need"]["arch"] for f in X})
        early = [f for f in op if f["floor_date"] > f["up"]]; lag = sorted((f["floor_date"] - f["up"]).days for f in early)
        o["uploaded_before_support"] = dict(wilson(len(early), len(op)), lag_median=lag[len(lag) // 2] if lag else None, lag_max=lag[-1] if lag else None)
        first = [day(H.date[H.intervals(f["need"])[0][0]]) for f in op]; o["uploaded_before_any_release"] = wilson(sum(d > f["up"] for d, f in zip(first, op)), len(op))
        o["gap_period"] = wilson(sum(f["n_iv"] > 1 for f in X), n)
        Y = [f for f in X if f["up"] >= D.date(2025, 12, 28)]; o["uploaded_last_12_months"] = len(Y); o["stale"] = {}
        Yo = [f for f in Y if f["status"] == "open"]
        for k in range(0, 25):
            o["stale"][k] = stale(Yo, k)
        o["stale_counting_unloadable"] = {k: stale(Y, k) for k in (3, 6, 12)}       # base: also files the newest release cannot load
        o["stale_all_years"] = {}
        for yr in (2024, 2025, 2026):
            Z = [f for f in op if f["up"].year == yr]
            o["stale_all_years"][yr] = {k: stale(Z, k) for k in (3, 6, 12)}
        o["header_declares_minimum"] = wilson(sum(bool(f["declares"]) for f in X), n)
        st, cmp = [], collections.Counter()
        for f in X:
            for line in f["card"]:
                if QUANTBY.search(line):
                    f["quantized_with"] = "b" + QUANTBY.search(line).group(1)
                m = MIN.search(line)
                if m and not QUANTBY.search(line):
                    f["stated"] = "b" + next(g for g in m.groups() if g); f["stated_line"] = line; break
        o["card_build_number_pattern"] = wilson(sum("stated" in f for f in X), n); o["card_names_converter_release"] = wilson(sum("quantized_with" in f for f in X), n)
        o["stated"] = [[f["id"], f["stated"], f["floor"], f["stated_line"][:220]] for f in X if "stated" in f]
        res[s] = o
    json.dump(res, open(f"{ROOT}/results/census.json", "w"), indent=1, default=str)
    with open(f"{ROOT}/data/census_floors.csv", "w", newline="") as g:
        w = csv.writer(g); w.writerow("repository random top uploaded architecture tokenizer pre_tokenizer file_type status floor floor_date floor_set_by".split())
        for f in F:
            w.writerow([f["id"], int(f["random"]), int(f["top"]), f["up"], f["need"]["arch"], f["need"]["tok"], f["need"]["pre"], f["file_type"], f["status"], f["floor"], f["floor_date"], "+".join(f["cause"])])
    json.dump([dict(id=f["id"], random=f["random"], top=f["top"], up=str(f["up"]), need=dict({k: v for k, v in f["need"].items() if k != "refused_by"}, tensors=sorted(f["need"].get("tensors", ())))) for f in F if f["status"] == "open" and f["up"] >= D.date(2025, 12, 28)],
              open(f"{ROOT}/data/census_recent_needs.json", "w"))
    json.dump([f["id"] for f in F if f["status"] == "open" and f["floor_date"] > f["up"]], open(os.environ.get("EARLY", os.devnull), "w"))
    return res


if __name__ == "__main__":
    r = main()
    print(r.pop("tensor_type_source"))
    for s in r:
        print("=====", s); [print(k, json.dumps(v, default=str)[:900]) for k, v in r[s].items()]
