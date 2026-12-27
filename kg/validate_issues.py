#!/usr/bin/env python3
"""Mechanical validation of LLM-extracted issue facts (study_design.md, Issue facts; KG rules and
calibration: issue affected range). No model is involved here; every rule is a check on data.

A fact is valid iff
  1. the issue was opened before T and closed by a merged pull request, or by a commit, dated
     before T (GitHub's closing reference or the 'closed' event's closer);
  2. the extractor marked it relevant, with symptom 'fails' or 'degraded';
  3. it names an architecture in the graph vocabulary of that engine (any sampled release) and/or a
     quantization in the type vocabulary, and at least one of the two;
  4. its backend is null (any), 'metal' (-> gpu) or 'cpu'; other backends are not in the graph.
Affected range: [first affected release the issue states (its release date), else issue opened
- 60 days; fix merge date). Writes issue_facts.jsonl (valid and invalid, with the reason) and, when
a second extractor's output is given, field-level model-model agreement.

Usage: validate_issues.py --issues issues.jsonl --extract EXTRACT_PRIMARY.jsonl [--second EXTRACT2.jsonl]
                          --data companion/data --llama-repo PATH --out companion/data/issue_facts.jsonl
"""
import argparse, datetime as dt, json, os, re, subprocess, sys, urllib.request

T = "2026-01-01"
ENGINE = {"ggml-org/llama.cpp": "llama.cpp", "ml-explore/mlx-lm": "mlx-lm", "ml-explore/mlx-examples": "mlx-lm"}
GGUF_Q = re.compile(r"^(I?Q\d[A-Z0-9_]*|TQ\d_\d|F16|BF16|F32|F64|MXFP4(_MOE)?|NVFP4)$")


def fix_date(r):
    ds = [p["mergedAt"] for p in r.get("closing_prs") or [] if p.get("merged") and p.get("mergedAt")]
    for ev in r.get("close_events") or []:
        c = ev.get("closer") or {}
        if c.get("__typename") == "Commit" and c.get("committedDate"):
            ds.append(c["committedDate"])
        if c.get("__typename") == "PullRequest" and c.get("merged") and c.get("mergedAt"):
            ds.append(c["mergedAt"])
    ds = [d for d in ds if d < T]
    return min(ds)[:10] if ds else None


def llama_tag_dates(repo):
    out = subprocess.run(["git", "-C", repo, "for-each-ref", "--format=%(refname:short) %(creatordate:short)",
                          "refs/tags"], capture_output=True, text=True).stdout.split("\n")
    return dict(x.split() for x in out if re.match(r"b\d+ ", x))


def pypi_dates(pkg):
    js = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=60))
    return {v: min(f["upload_time"] for f in fs)[:10] for v, fs in js["releases"].items() if fs}


def norm_fields(x, engine, vocab_arch, vocab_q):
    """Returns (fields, reason-or-None)."""
    if not x or not x.get("relevant"):
        return None, "not relevant"
    sym = (x.get("symptom") or "").lower()
    if sym not in ("fails", "degraded"):
        return None, "no symptom"
    arch = (x.get("arch") or "").strip().lower() or None
    q = (x.get("quant") or "").strip() or None
    if q:
        q = q.upper() if engine == "llama.cpp" else q.lower().replace("-", "").replace(" ", "")
        if engine == "mlx-lm" and re.fullmatch(r"(int)?(\d)(bit)?", q):
            q = re.sub(r"\D", "", q) + "bit"
    if arch and arch not in vocab_arch:
        arch = None
    if q and not (q in vocab_q or (engine == "llama.cpp" and GGUF_Q.match(q))
                  or (engine == "mlx-lm" and re.fullmatch(r"\dbit|mxfp4|mxfp8|nvfp4|affine", q))):
        q = None
    if not (arch or q):
        return None, "names no architecture or quantization in the graph vocabulary"
    be = (x.get("backend") or "").lower() or None
    be = {"metal": "gpu", "cpu": "cpu", None: None}.get(be, "OTHER")
    if be == "OTHER":
        return None, f"backend {x.get('backend')} not in the graph"
    return dict(arch=arch, quant=q, backend=be, symptom=sym,
                first=(x.get("first_affected_release") or None)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--issues", required=True)
    ap.add_argument("--extract", required=True)
    ap.add_argument("--second")
    ap.add_argument("--data", required=True)
    ap.add_argument("--llama-repo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eng = [json.loads(l) for l in open(f"{a.data}/engine_facts.jsonl")]
    va = {"llama.cpp": set(), "mlx-lm": set()}
    vq = {"llama.cpp": set(), "mlx-lm": set()}
    for e in eng:
        f = e["facts"]
        if e["engine"] == "llama.cpp":
            va["llama.cpp"] |= set(f["arch_named"])
            vq["llama.cpp"] |= set(f["type"])
        else:
            va["mlx-lm"] |= set(f["model_type"]) | set(f.get("remap", {}))
            vq["mlx-lm"] |= set(f["quant_mode"])
    tag_d, lm_d = llama_tag_dates(a.llama_repo), pypi_dates("mlx-lm")
    issues = {(r["repo"], r["number"]): r for r in map(json.loads, open(a.issues))}
    ext = {(r["repo"], r["number"]): r for r in map(json.loads, open(a.extract))}
    out, n = open(a.out, "w"), {}
    for k, x in sorted(ext.items()):
        r = issues[k]
        engine = ENGINE[r["repo"]]
        rec = dict(issue_id=f"{r['repo']}#{r['number']}", url=r["url"], engine=engine, opened=r["created"][:10],
                   extractor=x["model"], valid=False)
        fd = fix_date(r)
        fields, why = (None, "not closed by a fix merged before T") if (r["created"] >= T or not fd) else \
            norm_fields(x.get("parsed"), engine, va[engine], vq[engine])
        if fields:
            first = fields.pop("first")
            fdate = None
            if first:
                m = re.search(r"b(\d{3,5})", first)
                fdate = tag_d.get(f"b{m.group(1)}") if (m and engine == "llama.cpp") else lm_d.get(first.lstrip("v"))
            lo = fdate or (dt.date.fromisoformat(rec["opened"]) - dt.timedelta(days=60)).isoformat()
            rec.update(fields, valid=True, affected_from=lo, affected_from_source="stated" if fdate else "opened-60d",
                       fixed_at=fd)
        else:
            rec["reason"] = why
        n[rec["valid"] if fields else why] = n.get(rec["valid"] if fields else why, 0) + 1
        out.write(json.dumps(rec) + "\n")
    report = dict(counts={str(k): v for k, v in n.items()})
    if a.second:
        sec = {(r["repo"], r["number"]): r for r in map(json.loads, open(a.second))}
        agree = {f: [0, 0] for f in ("relevant", "arch", "quant", "backend", "symptom")}
        for k in ext.keys() & sec.keys():
            p1, p2 = ext[k].get("parsed") or {}, sec[k].get("parsed") or {}
            for f in agree:
                if f != "relevant" and not (p1.get("relevant") and p2.get("relevant")):
                    continue
                v1, v2 = (str(p1.get(f)).lower(), str(p2.get(f)).lower())
                agree[f][0] += v1 == v2
                agree[f][1] += 1
        report["agreement"] = {f: dict(agree=x, n=t, share=round(x / t, 3) if t else None) for f, (x, t) in agree.items()}
    json.dump(report, open(os.path.splitext(a.out)[0] + "_report.json", "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
