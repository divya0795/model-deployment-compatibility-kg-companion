#!/usr/bin/env python3
"""Freeze mechanism (study_design.md, Time split).

  freeze.py freeze   -> writes companion/kg/FROZEN with the current HEAD commit; run it right after
                        committing the calibrated params.json, then commit FROZEN itself.
  freeze.check()     -> raises unless FROZEN names a commit that is an ancestor of HEAD and the
                        frozen files are byte-identical between that commit and the working tree.
Test labels are neither written (make_labels.py) nor read (evaluate.py) unless check() passes.
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(HERE, "FROZEN")
FILES = ["kg/rules.dl", "kg/params.json", "kg/build_kg.py", "kg/datalog.py", "kg/calibrate.py",
         "baselines"]


def git(*a):
    return subprocess.run(["git", "-C", HERE, *a], capture_output=True, text=True)


def check():
    if not os.path.exists(FROZEN):
        raise SystemExit("not frozen: companion/kg/FROZEN missing (test labels are sealed)")
    c = open(FROZEN).read().split()[0]
    if git("merge-base", "--is-ancestor", c, "HEAD").returncode != 0:
        raise SystemExit(f"FROZEN commit {c} is not an ancestor of HEAD")
    comp = os.path.dirname(HERE)
    for f in FILES:
        d = git("diff", "--quiet", c, "--", os.path.join(comp, f))
        if d.returncode != 0:
            raise SystemExit(f"{f} changed since the freeze commit {c}")
    return c


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        if git("status", "--porcelain", "--", os.path.dirname(HERE)).stdout.strip():
            raise SystemExit("commit the companion first (working tree not clean)")
        c = git("rev-parse", "HEAD").stdout.strip()
        open(FROZEN, "w").write(c + "\n")
        print("frozen at", c)
    else:
        print("ok, frozen at", check())
