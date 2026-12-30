#!/usr/bin/env python3
"""B2b: second field test (design/contract_study_design.md). Sources: Ollama and llama-cpp-python issues (application version -> pinned
llama.cpp commit), llama.cpp issues without a metadata dump and issues elsewhere on GitHub that quote a llama.cpp build with its hash.
Usage: field_test_b.py --dir ISSUE_DIR --split dev|test --out results/field_test_b.json"""
import argparse, collections, glob, gzip, json, os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{ROOT}/kg", f"{ROOT}/analysis"]
from contract import History, utc, violations
from field_logs import CONTRACT, DUMP, FAIL, LOADED, RUNTIME, STATED, parse
from field_test import boot, scores
VAL = {"arch": r"[A-Za-z0-9_.\-]+", "pre": r"[A-Za-z0-9_.\-]+", "tokenizer": r"[A-Za-z0-9_.\-]+"}
OLV = [re.compile(r"Listening on [^\n]*\(version v?(\d+\.\d+\.\d+)\)"), re.compile(r"ollama version is v?(\d+\.\d+\.\d+)", re.I),
       re.compile(r"ollama version\W{0,12}v?(\d+\.\d+\.\d+)", re.I)]
LPV = [re.compile(r"llama[-_]cpp[-_]python[^\n]{0,40}?(\d+\.\d+\.\d+)", re.I), re.compile(r"\bversion\W{0,6}(0\.[123]\.\d+)", re.I)]
ARCHLINE = re.compile(r"(?:llm_load_print_meta|print_info):\s*arch\s*=\s*([A-Za-z0-9_.\-]+)")
NAMES_FIX = re.compile(r"https?://|support|since|merged|added|first|require|or later|or newer|\bPR\b|\u8d77|\u5408\u5165", re.I)   # lines that name the fixing build
PLACE = {"", "unknown", "x", "xxx", "foo", "str", "none", "null", "s"}


def version(text, pats):
    for rx in pats:
        v = set(rx.findall(text))
        if len(v) == 1:
            return v.pop()
        if v:
            return "ambiguous"


def error(text):
    """First contract error that names its value."""
    best = None
    for k in ("arch", "pre", "tokenizer"):
        rx = {"arch": r"unknown model architecture:?\s*\\*['\"`]*", "pre": r"unknown pre-tokenizer type:?\s*\\*['\"`]*",
              "tokenizer": r"error[^\n]{0,80}unknown tokenizer:?\s*\\*['\"`]+"}[k]
        m = re.search(rx + "(" + VAL[k] + ")", text, re.I)
        if m and m.group(1).lower() not in PLACE and (best is None or m.start() < best[2]):
            best = (k, m.group(1), m.start())
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); H = History(); pins = {}
    for l in open(f"{ROOT}/data/app_pins.jsonl"):
        r = json.loads(l); pins[r["app"], r["release"].lstrip("v")] = r
    olddev = {r["number"] for r in map(json.loads, gzip.open(f"{ROOT}/data/issues.jsonl.gz", "rt")) if r["repo"].endswith("/llama.cpp")}
    c = collections.defaultdict(collections.Counter); rows = []; seen = set()
    for src, pat in (("ollama", "ol_*.jsonl"), ("llama-cpp-python", "lp.jsonl"), ("llama.cpp, no dump", "lc_*.jsonl"), ("other repositories", "global.jsonl")):
        for fn in sorted(glob.glob(f"{a.dir}/{pat}")):
            for l in open(fn):
                r = json.loads(l); t = (r["body"] or "").replace("\r", ""); k = c[src]
                if (r["number"] % 5 == 0) != (a.split == "dev") or r["url"] in seen:
                    continue
                if src == "llama.cpp, no dump" and (r["number"] in olddev or DUMP.search(t)):
                    continue
                if src == "other repositories" and r["repo"].lower() in ("ollama/ollama", "abetlen/llama-cpp-python", "ggml-org/llama.cpp"):
                    continue
                seen.add(r["url"]); k["issues"] += 1; e = error(t); p = parse(t); al = ARCHLINE.search(t)
                if not (e or p or al):
                    continue
                k["with a loader error or log"] += 1; extra, pre_off, st, ver = [], False, None, None
                if src in ("ollama", "llama-cpp-python"):
                    ver = version(t, OLV if src == "ollama" else LPV); pin = pins.get((src, ver))
                    if not pin or not pin["commit"]:
                        k["version " + ("missing or ambiguous" if ver in (None, "ambiguous") else "without a pin")] += 1; continue
                    st = H.by_hash(pin["commit"]); extra = pin["patched_arch"]; pre_off = pin["pre_unchecked"]   # the log comes from the embedded llama.cpp, not Ollama's own engine
                    if st is None:
                        k["pin outside the history"] += 1; continue
                else:
                    pos = e[2] if e else 0; ms = [m for m in RUNTIME.finditer(t)] or [m for m in STATED.finditer(t)]
                    if ms:
                        m = ([x for x in ms if x.start() < pos] or ms[:1])[-1]; g = [y for y in m.groups() if y]; ver = f"b{g[0]}-{g[1]}"; st = H.by_hash(g[1].lower())
                    if not ms:                 # "(build 1, commit cd959ba)", else one release name outside links, not newer than the issue
                        m = re.search(r"\bcommit\s+([0-9a-f]{7,40})\b", t); st = H.by_hash(m.group(1)) if m else None; ver = m.group(1) if st else None
                        n = set(re.findall(r"(?<![/\w.])(?:llama-)?b(\d{4,5})\b(?!-\d)", "\n".join(x for x in t.split("\n") if not NAMES_FIX.search(x))))
                        if st is None and len(n) == 1:
                            i = H.idx.get("b" + n.pop())
                            if i is not None and utc(H.date[i])[:10] <= r["createdAt"][:10]:
                                st, ver = H.state(i), H.names[i] + " (number only)"
                    if st is None:
                        k["no resolvable upstream build"] += 1; continue
                s = dict(st, arch=st["arch"] | set(extra), pre_checked=st["pre_checked"] and not pre_off)
                if e:
                    need = {"arch": e[1]} if e[0] == "arch" else dict(arch=None, tok="gpt2" if e[0] == "pre" else e[1], pre=e[1] if e[0] == "pre" else None)
                    out = "contract"
                else:
                    need = p["needs"] if p else dict(arch=al.group(1))
                    seg = t[al.start():] if al and not p else None
                    out = p["outcome"] if p else ("loaded" if LOADED.search(seg) and not FAIL.search(seg) else "other_failure" if FAIL.search(seg) else None)
                    if out not in ("loaded", "other_failure"):
                        k["outcome undetermined"] += 1; continue
                k["usable"] += 1; v = violations(s, need)
                full = dict(arch=need.get("arch"), tok=need.get("tok"), pre=need.get("pre"))
                rows.append(dict(source=src, issue=r["url"].replace("https://github.com/", ""), created=r["createdAt"][:10], version=ver, needs=dict(full, arch=need.get("arch") or "-"),
                                 kind=e[0] if e else None, value=e[1] if e else None, outcome=out, predicted=v, fail=out == "contract", contract=bool(v), always=False,
                                 ever=any(not violations(z, need) for z in H.states)))
    with open(f"{ROOT}/data/field_logs_b_{a.split}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    F = [r for r in rows if r["fail"]]
    res = dict(counts={k: dict(v) for k, v in c.items()}, outcomes={s: dict(collections.Counter(r["outcome"] for r in rows if r["source"] == s)) for s in c},
               kinds=dict(collections.Counter(r["kind"] for r in F)), architectures=len({r["needs"]["arch"] for r in rows}),
               pooled=dict(scores(rows, "contract"), ci=boot(rows, "contract")), always=scores(rows, "always"))
    dated = [r for r in rows if r["ever"]]
    res["dated"] = dict(scores(dated, "contract"), ci=boot(dated, "contract")); res["by_source"] = {s: scores([r for r in rows if r["source"] == s], "contract") for s in c if any(r["source"] == s for r in rows)}
    exact = [r for r in rows if "number only" not in (r["version"] or "")]; res["exact_version"] = dict(scores(exact, "contract"), ci=boot(exact, "contract"))
    res["disagreements"] = [{k: r[k] for k in ("source", "issue", "created", "version", "needs", "kind", "value", "outcome", "predicted")} for r in rows if r["fail"] != r["contract"]]
    json.dump(res, open(a.out, "w"), indent=1)
    for k in ("counts", "outcomes", "kinds", "architectures", "pooled", "exact_version", "dated", "by_source"):
        print(k, json.dumps(res[k]))
    for d in res["disagreements"]:
        print(json.dumps(d))


if __name__ == "__main__":
    main()
