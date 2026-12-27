#!/usr/bin/env python3
"""Document set for the LLM + RAG baseline (study_design.md, Methods 5). I/O only; runs anywhere.

The same sources the KG draws on, as text a retriever can index:
  - model cards: README.md of every artifact repo at its pinned commit, and of every base repo;
  - engine documentation per sampled release: llama.cpp README.md at the tag; mlx-lm README.md
    from the PyPI sdist/wheel metadata of that version (cached wheels);
  - release notes: llama.cpp commit subjects between consecutive sampled tags (llama.cpp's GitHub
    release pages carry no notes for older tags); mlx-lm GitHub release bodies;
  - GitHub issues opened before T (title + first 1,500 characters of the body).
Each document carries a date; a query may retrieve only documents dated on or before its release
date (issues: before T). Long texts are split into ~300-word chunks.

Usage: collect_docs.py --data companion/data --llama-repo PATH --issues issues.jsonl --wheels DIR --out docs.jsonl
"""
import argparse, csv, glob, json, os, re, subprocess, zipfile

T = "2026-01-01"


def chunks(text, n=300):
    w = text.split()
    for i in range(0, len(w), n):
        yield " ".join(w[i:i + n])


def git(repo, *a):
    return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, errors="replace").stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--llama-repo", required=True)
    ap.add_argument("--issues", required=True)
    ap.add_argument("--wheels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    docs = []

    def add(kind, src, date, text):
        for i, c in enumerate(chunks(text)):
            docs.append(dict(id=f"{kind}:{src}#{i}", kind=kind, source=src, date=date, text=c))

    arts = [json.loads(l) for l in open(f"{a.data}/artifacts.jsonl")]
    seen = set()
    for art in arts:
        for repo, rev, date in ((art["repo"], art["sha"], art["date"]), (art["base"], None, art["base_first"])):
            if (repo, rev) in seen:
                continue
            seen.add((repo, rev))
            try:
                p = hf_hub_download(repo, "README.md", revision=rev)
                add("model_card", repo, date, open(p, errors="replace").read())
            except Exception as e:
                print("no card", repo, str(e)[:80])

    rels = list(csv.DictReader(open(f"{a.data}/releases.csv")))
    prev = None
    for r in [r for r in rels if r["engine"] == "llama.cpp"]:
        tag = r["release"]
        add("readme", f"llama.cpp@{tag}", r["release_date"], git(a.llama_repo, "show", f"refs/tags/{tag}:README.md"))
        rng = f"refs/tags/{prev}..refs/tags/{tag}" if prev else f"refs/tags/{tag}~300..refs/tags/{tag}"
        log = git(a.llama_repo, "log", "--format=%as %s", rng)
        add("release_notes", f"llama.cpp {prev or 'start'}..{tag}", r["release_date"], log)
        prev = tag
    for r in [r for r in rels if r["engine"] == "mlx-lm"]:
        whl = sorted(glob.glob(f"{a.wheels}/mlx_lm-{r['release']}-*.whl"))
        if whl:
            z = zipfile.ZipFile(whl[0])
            meta = next((n for n in z.namelist() if n.endswith(".dist-info/METADATA")), None)
            if meta:
                add("readme", f"mlx-lm@{r['release']}", r["release_date"], z.read(meta).decode("utf8", "replace"))
    rel = json.loads(subprocess.run(["gh", "api", "--paginate", "repos/ml-explore/mlx-lm/releases"],
                                    capture_output=True, text=True).stdout.replace("][", ","))
    for x in rel:
        if x.get("body") and x.get("published_at"):
            add("release_notes", f"mlx-lm {x['tag_name']}", x["published_at"][:10], x["body"])

    for r in map(json.loads, open(a.issues)):
        if r["created"] < T:
            add("issue", r["url"], r["created"][:10], r["title"] + "\n" + (r.get("body") or "")[:1500])

    with open(a.out, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    from collections import Counter
    print(len(docs), Counter(d["kind"] for d in docs))


if __name__ == "__main__":
    main()
