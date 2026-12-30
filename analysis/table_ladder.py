#!/usr/bin/env python3
"""How much of the constraint fits in a table? (exploratory, after the fifth external review.) Every refusal is put in one of five classes by what the reader's check looks at:
  type      the network's type name (general.architecture; model_type)
  container the version of the container (llama.cpp only)
  name      another name the file states and the release must know (tokenizer, pre-tokenizer, tensor types; type of position scaling)
  tensor    a tensor name the release's code must create (llama.cpp only)
  item      one thing about the file: a key or tensor it lacks, or one value in a form or size the release does not take
  relation  two or more values of the file that must fit together (a shape computed from sizes, equal counts), or a key or tensor that is demanded only of some files:
            "lacks x" is a relation where another census file of the architecture lacks x as well and the same release loads it
All but the last can be rows of a table with one entry per item, the fifth cannot. A ladder of tables adds one class after the other; for each the floor is recomputed and compared with that of the whole contract, and with the loads of tests W and Y.
-> results/table_ladder.json"""
import collections, gzip, json, os, random, re, statistics as st, subprocess, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{ROOT}/kg", f"{ROOT}/exec", f"{ROOT}/second", f"{ROOT}/analysis"]
sys.argv = sys.argv[:1] + ["--dependencies-of-the-day"]
CLASSES = ("type", "container", "name", "tensor", "item", "relation"); O = {}


# --- llama.cpp
import two_sided as W
from contract import DEMANDS, violations
H = W.H; N = W.N; SIDE2 = set(DEMANDS.values()); KNOWN = {"arch": "type", "gguf_version": "container", "tokenizer": "name", "pre": "name", "type": "name", "tensors": "tensor"}


def of_demand(k, d):
    if k in ("missing key", "missing tensor"): return "item"
    if k == "tensor shape" or "entries," in d or re.search(r"n_rot|n_layer_nextn|expert layers are used", d): return "relation"
    if re.search(r"scores|merges|n_expert <=|zero experts|n_moe_layer_step|is an array", d): return "item"
    raise SystemExit(f"unclassified: {k} {d}")


def classes(f):
    out = {}
    for s in {r[3] for r in H.rel}:
        v = violations(H.states[s], f); c = []
        for x in v:
            if x not in SIDE2: c.append(KNOWN[x]); continue
            k, d = f["refused_by"][H.states[s]["program"]]; y = of_demand(k, d); c.append("relation" if y == "item" and k.startswith("missing") and refuted(f["arch"], k, d, s) else y)
        out[s] = c
    return out


FILES = [(r, f, iv) for r, f, iv in W.files()]; HD, RAW = {}, {}
for l in gzip.open(f"{ROOT}/data/headers.jsonl.gz", "rt"):
    x = json.loads(l); HD[x["id"], x["file"]] = {k: v[1] if isinstance(v, list) and len(v) > 1 else v for k, v in x["kv"].items()}; RAW[x["id"], x["file"]] = {t[0] for t in x["tensors"]}
STATES = sorted({r[3] for r in H.rel}); LOADS = {(r["id"], r["file"]): {s for s in STATES if not violations(H.states[s], f)} for r, f, _ in FILES if not r["split"]}; ARCH = {(r["id"], r["file"]): f["arch"] for r, f, _ in FILES}; MEMO = {}


def refuted(arch, k, d, s):
    """Whether a file of the architecture that lacks the same key or tensor is loaded in state s, so that a table row "lacks x" would be wrong."""
    if (arch, k, d) not in MEMO:
        has = RAW if k == "missing tensor" else HD; MEMO[arch, k, d] = set().union(*[v for i, v in LOADS.items() if ARCH[i] == arch and d not in has[i]] or [set()])
    return s in MEMO[arch, k, d]


H.at_date("2025-01-01"); import datetime as D
U = [D.datetime.fromisoformat(x) for x in H._u]; dist = lambda a, b: (U[b] - U[a]).total_seconds() / 86400
LL = {}; META = {}
for r, f, iv in FILES:
    if not iv or iv[-1][1] != N - 1: continue
    c = classes(f); LL[r["id"]] = [c[x[3]] for x in H.rel]; META[r["id"]] = (r, f)
# a release can violate several needs: the row keeps the first class that is allowed at a level, so classes are held as sets
def ladder(F, group, n, days, tail=False):
    def floor(row, allowed):
        i = n - 1
        while i >= 0 and not (set(row[i]) & allowed): i -= 1
        return i + 1
    full = {f: floor(r, set(CLASSES)) for f, r in F.items()}; out = {}; lev = {}
    for k, c in enumerate(CLASSES, 1):
        if c in ("container", "tensor") and group == "transformers": continue
        fl = lev[c] = {f: floor(r, set(CLASSES[:k])) for f, r in F.items()}; early = [days(fl[f], full[f]) for f in F if fl[f] != full[f]]
        out[c] = dict(right=len(F) - len(early), files=len(F), share=round(100 * (1 - len(early) / len(F)), 1), median_days_early=round(st.median(early), 1) if early else None, more_than_30_days_early=sum(x > 30 for x in early), share_more_than_30=round(100 * sum(x > 30 for x in early) / len(F), 1))
    return out, full, lev


def decided_by(F, full, cls):
    G = collections.defaultdict(list)
    for f in F: G[full[f]].append(full[f] > 0 and bool(F[f][full[f] - 1]) and set(F[f][full[f] - 1]) <= cls)
    k = list(G.values()); rnd = random.Random(4102); s = sorted(100 * sum(map(sum, z)) / sum(map(len, z)) for z in ([rnd.choice(k) for _ in k] for _ in range(4000)))
    return dict(files=sum(map(sum, k)), share=round(100 * sum(map(sum, k)) / len(F), 1), interval_resampling_floors=[round(s[100], 1), round(s[3899], 1)], floors=sum(any(z) for z in k))


R4 = [json.loads(l) for l in open(f"{ROOT}/results/two_sided_floors.jsonl")]
def loaded(r):
    a, b = r["runs"]["accepts"], r["runs"]["refuses"]
    if r["split"] and a["outcome"] != "passed" and re.search(r"missing tensor|tensor '[^']*' (?:not found|is missing)|wrong number of tensors", a["error"] or ""): return None
    return a["outcome"] == "passed" and b["outcome"] != "passed"


O["llama.cpp"] = {}
for g in ("random", "top"):
    F = {i: r for i, r in LL.items() if META[i][0][g]}; lad, full, lev = ladder(F, "llama.cpp", N, dist)
    q = dict(ladder=lad, set_by={c: decided_by(F, full, {c}) for c in ("item", "relation")}, set_by_item_or_relation=decided_by(F, full, {"item", "relation"}))
    early = [i for i in F if full[i] and H.names[full[i]] == "b1285"]; q["set_by_item, floor b1285"] = len(early)
    T = [(r["repository"], loaded(r)) for r in R4 if r["group"] == ("random" if g == "random" else "top" if any(x["group"] == "top" for x in R4) else "popular")]; T = [(i, ok) for i, ok in T if ok is not None]
    q["right_in_test_W"] = {c: [sum(ok and lev[c][i] == full[i] for i, ok in T), len(T)] for c in lev}
    q["floor b1285 in test W"] = [sum(ok for i, ok in T if i in early), sum(i in early for i, _ in T)]
    # a row with a condition: architecture llama, and key length x heads differs from the embedding length -> b3436. Hits and misses among the files whose floor names, tensors and facts leave open or give
    if g == "random":
        def cond(i):
            h = HD[i, META[i][0]["file"]]; a = "llama."; v = [h.get(a + x) for x in ("attention.key_length", "attention.head_count", "embedding_length")]
            return META[i][1]["arch"] == "llama" and all(isinstance(x, int) for x in v) and v[0] * v[1] != v[2]
        hit = [i for i in F if cond(i)]; b = next(k for k in range(N) if H.names[k] == "b3436"); rel = [i for i in F if full[i] and set(F[i][full[i] - 1]) == {"relation"}]
        q["one row with a condition"] = dict(files_that_meet_it=len(hit), of_them_floor_as_the_row_says=sum(max(lev["item"][i], b) == full[i] for i in hit), relation_floors=len(rel), relation_floors_at_b3436=sum(full[i] == b for i in rel), of_them_covered=sum(full[i] == b and cond(i) for i in rel), share_right_with_it=round(100 * sum((max(lev["item"][i], b) if cond(i) else lev["item"][i]) == full[i] for i in F) / len(F), 1))
    # without the b1285 group: how early a table without items and relations is
    X = [i for i in F if H.names[full[i]] != "b1285" and lev["tensor"][i] != full[i]]; e = [dist(lev["tensor"][i], full[i]) for i in X]; q["names only, without b1285"] = dict(wrong=len(X), median_days_early=round(st.median(e), 1), under_3_days=sum(x < 3 for x in e), more_than_30=sum(x > 30 for x in e))
    det = collections.Counter()
    for i in F:
        if full[i] and set(F[i][full[i] - 1]) <= {"item", "relation"}: k, d = META[i][1]["refused_by"][H.state(full[i] - 1)["program"]]; det[F[i][full[i] - 1][0], H.names[full[i]], META[i][1]["arch"], k, re.sub(r"\.\d+\.", ".%d.", d.split(": [")[0])[:70]] += 1
    q["cases"] = [[*k, v] for k, v in sorted(det.items(), key=lambda t: -t[1])]; O["llama.cpp"][g] = q

# --- transformers
import analyse as A
R, S, V = A.load(); n = len(R); T0 = [A.t(r["date"]) for r in R]; cfg = {f"{r['n']:0>4}": r["config"] for r in map(json.loads, gzip.open(f"{ROOT}/data/transformers_configs.jsonl.gz", "rt"))}


def of_config(x):
    k = A.kind(x)
    if k == "loads": return []
    m = x[2]
    if k == "need": return ["type"]
    if "two fields" in m: return ["name" if "'llama3'" in m or '"llama3"' in m else "item"]                   # the validation knows the scaling types linear and dynamic; the file names llama3
    if re.search(r"must be less than max_position|must be equal to the number of|must match `text_config|requires `num_labels", m) or x[1] == "ZeroDivisionError" or "layer types" in m: return ["relation"] if x[1] != "ZeroDivisionError" else ["item"]
    if x[1] in ("KeyError", "AttributeError", "TypeError", "AmbiguousGlobalPerLayerAttributeError") or "must be a float" in m: return ["item"]
    raise SystemExit(f"unclassified: {x}")


YR = {(r["release"], r["file"]): r["observed"] for r in map(json.loads, open(f"{ROOT}/results/transformers_installs.jsonl"))}; plan = [r for r in map(json.loads, open(f"{ROOT}/data/transformers_plan.jsonl")) if r["part"] == "Y1"]; name = [r["version"] for r in R]
O["transformers"] = {}
for g in ("random", "top"):
    F = {}
    for f in S:
        I = A.intervals(V[f])
        if S[f][g] and I and I[-1][1] == n - 1: F[f] = [of_config(x) for x in V[f]]
    lad, full, lev = ladder(F, "transformers", n, lambda a, b: (T0[b] - T0[a]).total_seconds() / 86400)
    q = dict(ladder=lad, set_by={c: decided_by(F, full, {c}) for c in ("name", "item", "relation")}, set_by_item_or_relation=decided_by(F, full, {"item", "relation"}), all_but_type=decided_by(F, full, {"name", "item", "relation"}))
    q["floor inside the window"] = {c: [sum(lev[c][f] == full[f] for f in F if full[f]), sum(full[f] > 0 for f in F)] for c in lev}
    if g == "random":
        seen = {}; ok = lambda f, i, want: YR.get((name[i], f), [None])[0] == want
        for f in {p["file"] for p in plan}:
            if f in F and (name[full[f]], f) in YR and (full[f] == 0 or (name[full[f] - 1], f) in YR): seen[f] = ok(f, full[f], "loads") and (full[f] == 0 or ok(f, full[f] - 1, "refuses"))
        q["installations"] = {c: [sum(v and lev[c][f] == full[f] for f, v in seen.items()), len(seen)] for c in lev}
    det = collections.Counter()
    for f in F:
        if full[f] and F[f][full[f] - 1] != ["type"]: x = V[f][full[f] - 1]; det[F[f][full[f] - 1][0], name[full[f]], S[f]["model_type"], x[1], x[2][:70].replace("\n", " ")] += 1
    q["cases"] = [[*k, v] for k, v in sorted(det.items(), key=lambda t: -t[1])]; O["transformers"][g] = q

# --- can the relations be blamed on one value? For each file whose floor a tensor shape sets: do the sizes the header gives for embedding and attention, one by one, occur in files of the architecture that the release before the floor loads?
KEYS = ("embedding_length", "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length", "rope.dimension_count"); res = []
F = {i: r for i, r in LL.items() if META[i][0]["random"]}; _, full, _ = ladder(F, "llama.cpp", N, dist)
for i in F:
    if not full[i] or F[i][full[i] - 1] != ["relation"]: continue
    a = META[i][1]["arch"]; b = full[i] - 1; k, d = META[i][1]["refused_by"][H.state(b)["program"]]
    if k.startswith("missing"): continue
    hd = lambda j: HD[j, META[j][0]["file"]]; ok = [hd(j) for j in LL if META[j][1]["arch"] == a and not LL[j][b]]; v = {k: hd(i)[f"{a}.{k}"] for k in KEYS if f"{a}.{k}" in hd(i)}
    res.append(dict(id=i, floor=H.names[full[i]], architecture=a, sizes=v, seen_in_a_file_that_loads={k: any(x.get(f"{a}.{k}") == y for x in ok) for k, y in v.items()}))
O["relations"] = dict(files=len(res), every_size_occurs_in_a_file_that_loads=sum(all(x["seen_in_a_file_that_loads"].values()) for x in res), by_floor=dict(collections.Counter(x["floor"] + " " + str(all(x["seen_in_a_file_that_loads"].values())) for x in res)))
json.dump(O, open(f"{ROOT}/results/table_ladder.json", "w"), indent=1); print(json.dumps(O, indent=1))
