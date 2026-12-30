#!/usr/bin/env python3
"""B3: minimum releases that publishers state in model cards, against the inferred floors. census.py finds the statements that give a build number in the usual forms; the other statements
(commit, pull request, version, date, other forms) are in data/card_statements.csv with the release each reference first shipped in, read from the project's history. All lines were read and
coded by hand: M = a minimum release for the file; F = a minimum for a feature outside the contract (speculative decoding heads, quantization scales, image input); T = tested or measured with;
N = names the converter's release ("compatible as of", "made with"), no requirement stated. -> results/stated_minimums.json"""
import collections, csv, datetime as D, json, os, statistics as st, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{ROOT}/kg")
from contract import History, utc
H = History(); C = json.load(open(f"{ROOT}/results/census.json")); FL = {r["repository"]: r for r in csv.DictReader(open(f"{ROOT}/data/census_floors.csv"))}
CODE = {"F": "Abiray/Inkling-2-Mini-Uncensored-Ortho-GGUF Myric/GLM-4.7-Flash-APEX-GGUF OpenWhispr/openwhispr-text-edit-0.8b-GGUF Xylolabs/MiniCPM-V-4.7-35B-A3B-GGUF bowmanslayer/Qwen3.8-27B-GGUF isneezekittens/Carwin-28B-MTP-GGUF lkjiop8/cybersentinel-v5-phoenix-27b-MTP-Q8_0-GGUF-v5-3 maternion/Ornith-1.5-9B-NVFP4-GGUF mozophe/Qwen-Image-2.1-PE-MTP-GGUF byteshape/Qwen3.8-27B-GGUF".split(),
        "T": "Airavat-ai/erawan-2-GGUF WellDunDun/checkhound-4b-v3-GGUF startlux-models/StartLux-Decision-v1-27B-Q8_0-GGUF oracomputing/Qwen4-35B-A3B-Ora-GGUF synthetic0x/Qwen4-35B-A3B-Heretic-GGUF turintech/Nemotron-3.5-Bolt-E4B-Artemis-GGUF turintech/gemma-4-E2B-it-Artemis-GGUF turintech/gemma-4-E4B-it-Artemis-GGUF".split(),
        "N": "RusMiniLM/RusNanoLM-800M osprey6767/Tibot-Inkling-2-Mini-GGUF samcaballero/denue-scian-qwen3-0.6b-lora-gguf turintech/Qwen3.5-0.8B-Artemis-GGUF turintech/Qwen3.5-2B-Artemis-GGUF turintech/Qwen3.5-4B-Artemis-GGUF turintech/Qwen3.5-9B-Artemis-GGUF".split()}
code = {i: k for k, v in CODE.items() for i in v}; day = lambda b: D.datetime.fromisoformat(utc(H.date[min(range(len(H.num)), key=lambda k: abs(H.num[k] - int(b[1:])))]))
rows = {}
for s in ("random", "top"):
    for i, stated, floor, line in C[s]["stated"]:
        rows[i] = dict(repository=i, code=code.get(i, "M"), given_as="build", reference=stated, release=stated, line=line)
for r in csv.DictReader(open(f"{ROOT}/data/card_statements.csv")):
    if r["repository"] not in rows or r["code"] == "M" and rows[r["repository"]]["code"] != "M":
        rows[r["repository"]] = dict(r)
for r in rows.values():
    f = FL[r["repository"]]; r.update(floor=f["floor"], status=f["status"], random=f["random"] == "1", top=f["top"] == "1")
    if f["floor"] and r["release"].startswith("b"):
        r["builds_above"] = int(r["release"][1:]) - int(f["floor"][1:]); r["days_above"] = round((day(r["release"]) - day(f["floor"])).total_seconds() / 86400, 1)
    elif f["floor"] and r["given_as"] == "date":
        r["days_above"] = float((D.date.fromisoformat(r["reference"]) - D.date.fromisoformat(f["floor_date"])).days)
T = [r for r in rows.values() if r.get("reference") == "d0cee0d"]


def summary(z):
    d = [r["days_above"] for r in z if "days_above" in r]
    return dict(n=len(z), compared=len(d), same_release=sum(r.get("builds_above") == 0 for r in z), within_a_day=sum(abs(x) <= 1 for x in d), within_7_days=sum(-1 <= x <= 7 for x in d), later=sum(x > 7 for x in d), below=sum(x < -1 for x in d), above_floor_median_days=st.median(d) if d else None)


M = [r for r in rows.values() if r["code"] == "M"]; out = dict(cards=len(rows), codes=collections.Counter(r["code"] for r in rows.values()), given_as=collections.Counter(r["given_as"] for r in M))
out["all_minimums"] = summary(M); out["template_d0cee0d"] = summary(T); out["without_template"] = summary([r for r in M if r not in T]); out["by_build_number"] = summary([r for r in M if r["given_as"] == "build"]); out["features"] = summary([r for r in rows.values() if r["code"] == "F"])
for s in ("random", "top"):
    out[s] = dict(analysed=C[s]["analysed"], minimum_for_file=sum(r[s] for r in M), any_statement=sum(r[s] for r in rows.values()), codes=collections.Counter(r["code"] for r in rows.values() if r[s]))
out["not_equal"] = [[r["repository"], r["given_as"], r["reference"], r["release"], r["floor"], r.get("days_above")] for r in sorted(M, key=lambda r: r.get("days_above", -9e9)) if r.get("builds_above") != 0 and r not in T]
out["rows"] = list(rows.values()); json.dump(out, open(f"{ROOT}/results/stated_minimums.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "not_equal")}, indent=0)); [print(*x) for x in out["not_equal"]]
