#!/usr/bin/env python3
"""Collect candidate compatibility issues opened before the cut-off (study_design.md, Issue facts).

Repos: ggml-org/llama.cpp, ml-explore/mlx-lm, ml-explore/mlx-examples (mlx-lm lived there until
early 2025). Window 2024-01-01 .. T. GitHub search (monthly windows, keyword OR-query) selects
candidates; GraphQL adds labels, state, the closing PRs (merged, with merge commit and date) and the
closing commit of the 'closed' event. Bodies are truncated to 6,000 characters.

Uses the authenticated `gh` CLI. Usage: collect_issues.py --out companion/data/issues.jsonl
Resumable by (repo, number).
"""
import argparse, json, os, subprocess, sys, time

REPOS = ["ggml-org/llama.cpp", "ml-explore/mlx-lm", "ml-explore/mlx-examples"]
START, CUTOFF = "2024-01-01", "2026-01-01"
KEYWORDS = ['"unknown model architecture"', "gibberish", "garbage", "nonsense", "incoherent",
            '"wrong output"', '"failed to load"', "unsupported", "pre-tokenizer", "nan",
            "quantized", "crash", "assert", "segfault", '"not supported"', "metal", "mxfp4",
            '"error loading"', "degraded", "broken", '"bad output"', "repeat"]


def gh(args, inp=None):
    for i in range(6):
        p = subprocess.run(["gh", *args], capture_output=True, text=True, input=inp)
        if p.returncode == 0:
            return json.loads(p.stdout)
        if "rate limit" in p.stderr.lower() or "secondary" in p.stderr.lower() or "502" in p.stderr:
            time.sleep(60 * (i + 1))
            continue
        raise RuntimeError(p.stderr[:500])
    raise RuntimeError("gh retries exhausted")


def months(a, b):
    y, m = map(int, a[:7].split("-"))
    while f"{y:04d}-{m:02d}-01" < b:
        s = f"{y:04d}-{m:02d}-01"
        y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
        yield s, f"{y2:04d}-{m2:02d}-01"
        y, m = y2, m2


Q = """query($ids:[ID!]!){ nodes(ids:$ids){ ... on Issue {
  number title body state createdAt closedAt url repository{nameWithOwner}
  labels(first:20){nodes{name}}
  closedByPullRequestsReferences(first:5, includeClosedPrs:true){nodes{number merged mergedAt title
    mergeCommit{oid committedDate}}}
  timelineItems(last:5, itemTypes:[CLOSED_EVENT]){nodes{... on ClosedEvent{createdAt
    closer{__typename ... on Commit{oid committedDate} ... on PullRequest{number merged mergedAt
    mergeCommit{oid committedDate}}}}}}
}}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seen = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            d = json.loads(l)
            seen.add((d["repo"], d["number"]))
    out = open(a.out, "a")
    groups = [KEYWORDS[i:i + 6] for i in range(0, len(KEYWORDS), 6)]  # search allows <= 5 ORs
    for repo in REPOS:
        for s, e in months(START, CUTOFF):
            byid = {}
            for g in groups:
                q = f"repo:{repo} is:issue created:{s}..{e} " + " OR ".join(g)
                page = 1
                while True:
                    r = gh(["api", "-X", "GET", "search/issues", "-f", f"q={q}", "-f", "per_page=100",
                            "-f", f"page={page}"])
                    for it in r["items"]:
                        byid[it["node_id"]] = it
                    if len(r["items"]) < 100 or page >= 10:
                        break
                    page += 1
                    time.sleep(2.2)
                time.sleep(2.2)
            items = list(byid.values())
            ids = [it["node_id"] for it in items if (repo, it["number"]) not in seen
                   and it["created_at"][:10] < CUTOFF]
            for i in range(0, len(ids), 50):
                r = gh(["api", "graphql", "-f", f"query={Q}", "-F", "ids[]=" + ids[i]] +
                       sum([["-F", f"ids[]={x}"] for x in ids[i + 1:i + 50]], []))
                for n in r["data"]["nodes"]:
                    if not n:
                        continue
                    rec = dict(repo=repo, number=n["number"], title=n["title"],
                               body=(n["body"] or "")[:6000], state=n["state"], created=n["createdAt"],
                               closed=n["closedAt"], url=n["url"],
                               labels=[x["name"] for x in n["labels"]["nodes"]],
                               closing_prs=n["closedByPullRequestsReferences"]["nodes"],
                               close_events=n["timelineItems"]["nodes"])
                    out.write(json.dumps(rec) + "\n")
                    seen.add((repo, n["number"]))
                out.flush()
            print(repo, s, len(items), "total", len(seen), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
