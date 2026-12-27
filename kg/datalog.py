#!/usr/bin/env python3
"""A small Datalog evaluator with stratified negation, comparison built-ins and provenance.

Rules are Horn clauses written as text, e.g.
    fails(Q, unknown_arch, X) :- q_artifact(Q, A), q_release(Q, E), arch(A, X), not built(E, X).
Terms starting with an upper-case letter or '_' are variables; others are constants (bare words,
numbers or "quoted strings"). Body literals: positive atoms, `not atom` (negation; every variable
must be bound by earlier positive literals: range-restricted, safe) and built-ins
`lt/le/gt/ge/eq/ne(X, Y)`. Rules are evaluated stratum by stratum in the order given by
`% stratum N` comments; within a stratum rules are not recursive in this rule base, so one pass
per stratum reaches the fixpoint (checked: a rule may not use a predicate it defines in its body).

Every derived tuple keeps its first derivation: (rule id, grounded body atoms). explain() expands
a derived tuple into its derivation tree down to base facts, each base fact carrying its source.
"""
import re
from collections import defaultdict

TOK = re.compile(r'\s*(:-|not\b|[A-Za-z_][A-Za-z0-9_]*|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|"[^"]*"|[(),.%])')


class Var(str):
    """A rule variable (parsed from an identifier starting with an upper-case letter or '_')."""


def is_var(t):
    return isinstance(t, Var)


def var_token(t):
    return t[0].isupper() or t[0] == "_"


def const(t):
    if t.startswith('"'):
        return t[1:-1]
    try:
        return int(t)
    except ValueError:
        try:
            return float(t)
        except ValueError:
            return t


BUILTIN = {"lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "gt": lambda a, b: a > b,
           "ge": lambda a, b: a >= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b}


class Rule:
    def __init__(self, rid, head, body, stratum, text):
        self.id, self.head, self.body, self.stratum, self.text = rid, head, body, stratum, text


def parse_atom(toks, i):
    name = toks[i]
    assert toks[i + 1] == "(", f"expected ( after {name}"
    i += 2
    args = []
    while toks[i] != ")":
        if toks[i] != ",":
            args.append(Var(toks[i]) if var_token(toks[i]) else const(toks[i]))
        i += 1
    return (name, tuple(args)), i + 1


def parse_rules(text):
    rules, stratum = [], 0
    for raw in text.split("\n"):
        m = re.match(r"\s*%\s*stratum\s+(\d+)", raw)
        if m:
            stratum = int(m.group(1))
    # re-scan with stratum tracking per clause
    rules, stratum, buf, rid_auto = [], 0, "", 0
    for raw in text.split("\n"):
        m = re.match(r"\s*%\s*stratum\s+(\d+)", raw)
        if m:
            stratum = int(m.group(1))
            continue
        line = raw.split("%")[0].strip()
        if not line:
            continue
        buf += " " + line
        if not buf.rstrip().endswith("."):
            continue
        clause = buf.strip()[:-1]
        buf = ""
        rid = None
        mm = re.match(r"\[([A-Za-z0-9_]+)\]\s*(.*)", clause)
        if mm:
            rid, clause = mm.group(1), mm.group(2)
        else:
            rid_auto += 1
            rid = f"r{rid_auto}"
        toks = [t for t in TOK.findall(clause)]
        head, i = parse_atom(toks, 0)
        body = []
        if i < len(toks):
            assert toks[i] == ":-", clause
            i += 1
            while i < len(toks):
                neg = False
                if toks[i] == "not":
                    neg, i = True, i + 1
                atom, i = parse_atom(toks, i)
                body.append((neg, atom))
                if i < len(toks) and toks[i] == ",":
                    i += 1
        rules.append(Rule(rid, head, body, stratum, clause))
    for r in rules:
        defined = r.head[0]
        assert all(a[0] != defined for _, a in r.body), f"recursive rule not supported: {r.id}"
        bound = set()
        for neg, (p, args) in r.body:
            vs = {x for x in args if is_var(x)}
            if neg or p in BUILTIN:
                assert vs <= bound, f"unsafe variable in {r.id}: {p}{args}"
            else:
                bound |= vs
        assert {x for x in r.head[1] if is_var(x)} <= bound, f"unsafe head in {r.id}"
    return rules


class DB:
    def __init__(self):
        self.facts = defaultdict(set)      # pred -> set(tuple)
        self.idx = defaultdict(lambda: defaultdict(set))  # pred -> first arg -> set(tuple)
        self.source = {}                   # (pred, tuple) -> provenance string (base facts)
        self.why = {}                      # (pred, tuple) -> (rule id, [grounded body atoms])

    def add(self, pred, args, source=None):
        args = tuple(args)
        if args in self.facts[pred]:
            return False
        self.facts[pred].add(args)
        if args:
            self.idx[pred][args[0]].add(args)
        if source is not None:
            self.source[(pred, args)] = source
        return True

    def match(self, pred, pattern, env):
        bound = [env.get(x, x) if is_var(x) else x for x in pattern]
        if bound and not is_var(bound[0]):
            cands = self.idx[pred].get(bound[0], ())
        else:
            cands = self.facts[pred]
        for t in cands:
            if len(t) != len(pattern):
                continue
            e = dict(env)
            ok = True
            for p, v in zip(bound, t):
                if is_var(p):
                    if p in e and e[p] != v:
                        ok = False
                        break
                    e[p] = v
                elif p != v:
                    ok = False
                    break
            if ok:
                yield e, t


def ground(args, env):
    return tuple(env[x] if is_var(x) else x for x in args)


def solve(db, body, env, i=0, used=()):
    if i == len(body):
        yield env, used
        return
    neg, (p, args) = body[i]
    if p in BUILTIN:
        a, b = ground(args, env)
        if BUILTIN[p](a, b):
            yield from solve(db, body, env, i + 1, used)
        return
    if neg:
        if not any(True for _ in db.match(p, args, env)):
            yield from solve(db, body, env, i + 1, used + (("not " + p, ground(args, env)),))
        return
    for e, t in db.match(p, args, env):
        yield from solve(db, body, e, i + 1, used + ((p, t),))


def evaluate(db, rules):
    for s in sorted({r.stratum for r in rules}):
        for r in [r for r in rules if r.stratum == s]:
            new = []
            for env, used in solve(db, r.body, {}):
                head = ground(r.head[1], env)
                new.append((head, used))
            for head, used in new:
                if db.add(r.head[0], head):
                    db.why[(r.head[0], head)] = (r.id, list(used))
    return db


def explain(db, pred, args, depth=0, maxdepth=6):
    key = (pred, tuple(args))
    pad = "  " * depth
    if key in db.why and depth < maxdepth:
        rid, used = db.why[key]
        lines = [f"{pad}{pred}{tuple(args)}  <- rule {rid}"]
        for p, t in used:
            if p.startswith("not "):
                lines.append(f"{pad}  {p}{t}  (absent from the closed fact set)")
            else:
                lines += explain(db, p, t, depth + 1, maxdepth)
        return lines
    src = db.source.get(key)
    return [f"{pad}{pred}{tuple(args)}" + (f"  [{src}]" if src else "")]


def premises(db, pred, args):
    """Base facts (with sources) and negated atoms supporting a derived tuple."""
    key = (pred, tuple(args))
    out = []
    if key not in db.why:
        return [(pred, tuple(args), db.source.get(key))]
    for p, t in db.why[key][1]:
        if p.startswith("not "):
            out.append((p, t, "closed-world absence"))
        else:
            out += premises(db, p, t)
    return out
