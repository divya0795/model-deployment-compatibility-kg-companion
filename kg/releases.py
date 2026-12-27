#!/usr/bin/env python3
"""Resolve the engine-release sample fixed in research_pack/study_design.md.

llama.cpp: the first build tag (bNNNN) created on or after each sample date.
mlx-lm:    the newest PyPI version released on or before each sample date, paired with the newest
           mlx core version released on or before the SAMPLE DATE and allowed by mlx-lm's
           requirement (what `pip install mlx-lm` resolved to on that day).

Usage: releases.py --llama-repo PATH --out companion/data/releases.csv
"""
import argparse, csv, json, re, subprocess, sys, urllib.request
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from packaging.requirements import Requirement

DATES = ["2024-07-01", "2024-10-01", "2025-01-01", "2025-03-15", "2025-06-01", "2025-08-15",
         "2025-11-01", "2026-01-15", "2026-04-01", "2026-06-15", "2026-09-01", "2026-12-01"]
CUTOFF = "2026-01-01"


def llama_tags(repo):
    out = subprocess.run(["git", "-C", repo, "for-each-ref", "--sort=creatordate",
                          "--format=%(refname:short) %(creatordate:iso-strict) %(objectname)",
                          "refs/tags"], capture_output=True, text=True, check=True).stdout
    tags = []
    for line in out.splitlines():
        name, date, sha = line.split()
        if re.fullmatch(r"b\d+", name):
            # commit sha of the tag (tags here are lightweight; peel just in case)
            c = subprocess.run(["git", "-C", repo, "rev-list", "-n1", f"refs/tags/{name}"], capture_output=True,
                               text=True, check=True).stdout.strip()
            tags.append((date[:10], int(name[1:]), name, c))
    tags.sort()
    return tags


def pypi(pkg):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=60) as r:
        d = json.load(r)
    rel = []
    for v, files in d["releases"].items():
        if not files:
            continue
        try:
            ver = Version(v)
        except Exception:
            continue
        if ver.is_prerelease:
            continue
        rel.append((min(f["upload_time"] for f in files)[:10], ver, v))
    rel.sort()
    return rel


def requires(pkg, version):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/{version}/json", timeout=60) as r:
        d = json.load(r)
    return d["info"].get("requires_dist") or []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-repo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = []
    tags = llama_tags(a.llama_repo)
    for d in DATES:
        t = next((t for t in tags if t[0] >= d), None)
        if t is None:
            sys.exit(f"no llama.cpp tag on/after {d}")
        rows.append(dict(engine="llama.cpp", sample_date=d, release=t[2], release_date=t[0],
                         commit=t[3], mlx_core="", mlx_spec="", split="dev" if t[0] < CUTOFF else "test"))

    lm, core = pypi("mlx-lm"), pypi("mlx")
    for d in DATES:
        cands = [r for r in lm if r[0] <= d]
        if not cands:
            sys.exit(f"no mlx-lm release on/before {d}")
        date, ver, vs = cands[-1]
        spec = SpecifierSet("")
        for req in requires("mlx-lm", vs):
            r = Requirement(req)
            env = dict(sys_platform="darwin", platform_system="Darwin", platform_machine="arm64",
                       python_version="3.12", python_full_version="3.12.0", extra="")
            if r.name == "mlx" and (r.marker is None or r.marker.evaluate(env)):
                spec = r.specifier
        ok = [c for c in core if c[0] <= d and c[1] in spec]
        if not ok:
            sys.exit(f"no mlx core for mlx-lm {vs} ({spec})")
        rows.append(dict(engine="mlx-lm", sample_date=d, release=vs, release_date=date,
                         commit="", mlx_core=ok[-1][2], mlx_spec=str(spec),
                         split="dev" if d < CUTOFF else "test"))

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["engine"], r["sample_date"], r["release"], r["release_date"], r["mlx_core"], r["split"])


if __name__ == "__main__":
    main()
