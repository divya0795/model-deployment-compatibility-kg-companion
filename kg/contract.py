"""The contract between a GGUF file and llama.cpp releases (contract_study_design.md). It has two sides:
needs(f) subset of accepts(e): what the file uses and the release must know, and demands(e) met by f: what the loading code of the release requires of the file.
A need is a dict: arch, tok (tokenizer model), pre, types (iterable of ggml type names), version (GGUF), tensors (frozenset of tensor names, tensor_names()), and refused_by ({loading program: (kind, detail)}, demands())."""
import bisect, gzip, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
FTYPE = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K", 12: "Q3_K", 13: "Q3_K",
         14: "Q4_K", 15: "Q4_K", 16: "Q5_K", 17: "Q5_K", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K", 22: "IQ3_XXS",
         23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_S", 28: "IQ2_S", 29: "IQ2_S", 30: "IQ4_XS", 31: "IQ1_M",
         32: "BF16", 33: "Q4_0_4_4", 34: "Q4_0_4_8", 35: "Q4_0_8_8", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4", 39: "NVFP4",
         40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3"}

NAME = re.compile(r"(?<![A-Za-z0-9])(IQ[1-4]_(?:XXS|XS|S|M|NL)|Q4_0_[48]_[48]|TQ[12]_0|NVFP4|MXFP4|BF16|F16|F32|FP16|Q[2-8]_K|Q[1-8]_[01])(?=_|[^A-Za-z0-9]|$)", re.I)
ALIAS = {"FP16": "F16", "IQ3_XS": "IQ3_XXS", "IQ3_M": "IQ3_S", "IQ2_M": "IQ2_S"}


def name_type(path):
    """Tensor type named by a file name (fallback when neither the tensor table nor general.file_type was reached), or None."""
    m = NAME.findall(path.split("/")[-1]); t = m[-1].upper() if m else None
    return ALIAS.get(t, t)


TYPE_ID = {i: n for i, n in enumerate("F32 F16 Q4_0 Q4_1 Q4_2 Q4_3 Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ2_S IQ4_XS I8 I16 I32 I64 F64 IQ1_M BF16 "
                                      "Q4_0_4_4 Q4_0_4_8 Q4_0_8_8 TQ1_0 TQ2_0 IQ4_NL_4_4 IQ4_NL_4_8 IQ4_NL_8_8 MXFP4 NVFP4 Q1_0 Q2_0 F8_E4M3".split())}
TYPE_ID[143] = "PTQ1_0"                                     # ggml.h; other numbers were never assigned by llama.cpp and come from forks


DEMANDS = {"key": "missing key", "key type": "key type", "tensor": "missing tensor", "shape": "tensor shape", "check": "check"}


def file_needs(h, t=None, known=None, names=None, demands=None):
    """Needs of a census file. h: a line of census_headers.jsonl, t: the line of census_types.jsonl for the same file (its complete tensor table), known: type names of any release.
    Without a tensor table the main type is taken from general.file_type or the file name. Returns (needs, source of the types)."""
    kv = h.get("kv") or {}; ft = kv.get("general.file_type")
    if t and "types" in t:
        ty = sorted(TYPE_ID.get(int(k), f"number {k}") for k in t["types"]); src = "tensor table"
    else:
        n = name_type(h["file"]); n = n if known is None or n in known else None; m = FTYPE.get(ft) or n
        ty = [m] if m else []; src = "file_type" if ft in FTYPE else "file name" if m else "unknown"
    return dict(arch=kv.get("general.architecture"), tok=kv.get("tokenizer.ggml.model"), pre=kv.get("tokenizer.ggml.pre"), types=ty, version=h["version"], **({"tensors": names[h["id"], h["file"]]} if names and (h.get("id"), h["file"]) in names else {}), **({"refused_by": demands[h["id"], h["file"]]} if demands and (h.get("id"), h["file"]) in demands else {})), src


def tensor_names():
    """(repository, file) -> names of the file's tensors that end in .weight or .bias, with %d for layer and expert numbers (data/tensor_names.jsonl)."""
    p = os.path.join(HERE, "..", "data"); S = [frozenset(n for n in x if n.endswith((".weight", ".bias"))) for x in json.load(open(f"{p}/tensor_name_sets.json"))]
    return {(r["id"], r["file"]): S[r["names"]] for r in map(json.loads, open(f"{p}/tensor_names.jsonl")) if "names" in r}


def demands():
    """(repository, file) -> {loading program: (kind, detail)}: the programs whose demands the file does not meet (data/demands.json.gz)."""
    p = os.path.join(HERE, "..", "data", "demands.json.gz")
    if not os.path.exists(p):
        return {}
    with gzip.open(p, "rt") as g:
        d = json.load(g)
    P = [{int(k): (DEMANDS[v[0]], v[1]) for k, v in x.items()} for x in d["pool"]]
    return {(i, f): P[k] for i, f, k in d["files"]}


def violations(s, f):
    """Reasons why release state s does not accept file f; empty when the contract holds. Demands are reported when every need is met, since the loader checks most needs first."""
    v = []
    if f.get("arch") is not None and f["arch"] not in s["arch"]:
        v.append("arch")
    elif f.get("tensors") and "tensors" in s and not frozenset(f["tensors"]) <= s["tensors"].get(f["arch"], frozenset()):          # no code that creates tensors for the architecture: none
        v.append("tensors")
    t = f.get("tok")
    if t is not None and s["tok_checked"] and t not in s["tok"]:
        v.append("tokenizer")
    p = f.get("pre")
    if p and s["pre_checked"] and t in s["tok_bpe"] and p != "default" and p not in s["pre"]:
        v.append("pre")
    if any(x not in s["type"] for x in f.get("types") or ()):
        v.append("type")
    g = f.get("version")
    # a reader of version 1 has 32-bit counts and cannot read later versions (b1046 to b1086); versions 2 and 3 share their layout
    if g and ((g == 1 and s["v1_rejected"]) or (g > s["gguf_version"] and (s["newer_rejected"] or s["gguf_version"] == 1))):
        v.append("gguf_version")
    if not v and f.get("refused_by") and s.get("program") in f["refused_by"]:
        v.append(f["refused_by"][s["program"]][0])
    return v


class History:
    def __init__(self, path=os.path.join(HERE, "..", "data", "contract_history.json"), tensors=True, programs=False):
        """tensors=True adds the sixth kind, the tensors each release creates for an architecture, so that a state is a pair of the five-kind state and the tensor state. programs=True adds the loading program of each release,
        which files with refused_by need."""
        d = json.load(open(path)); q = os.path.join(os.path.dirname(path), "tensor_history.json")
        if tensors and os.path.exists(q):
            t = json.load(open(q)); pool = [frozenset(x) for x in t["pool"]]; T = [{a: pool[i] for a, i in x.items()} for x in t["states"]]; ids = {}
            join = lambda a, b: ids.setdefault((a, b), len(ids))
            d["releases"] = [[*r[:3], join(r[3], x)] for r, x in zip(d["releases"], t["release_state"])]; d["commit_state"] = [join(a, b) for a, b in zip(d["commit_state"], t["commit_state"])]
            d["states"] = [dict(d["states"][a], tensors=T[b]) for a, b in ids]
        if programs:
            with gzip.open(os.path.join(os.path.dirname(path), "loader_source.json.gz"), "rt") as g:
                l = json.load(g)
            ids = {}; join = lambda a, b: ids.setdefault((a, b), len(ids))
            d["releases"] = [[*r[:3], join(r[3], x)] for r, x in zip(d["releases"], l["release_state"])]; d["commit_state"] = [join(a, b) for a, b in zip(d["commit_state"], l["commit_state"])]
            d["states"] = [dict(d["states"][a], program=b) for a, b in ids]
        self.rel = d["releases"]; self.states = d["states"]
        for s in self.states:
            for k in ("arch", "tok", "tok_bpe", "pre"):
                s[k] = frozenset(s[k])
        self.names = [r[0] for r in self.rel]; self.num = [int(n[1:]) for n in self.names]
        self.date = [r[1] for r in self.rel]; self.commit = [r[2] for r in self.rel]; self.idx = {n: i for i, n in enumerate(self.names)}
        self.c12 = sorted(zip(d["commit12"], d["commit_state"]))
        self.runs = []                                       # maximal runs of releases with one state: (first, last, state)
        for i, r in enumerate(self.rel):
            if self.runs and self.runs[-1][2] == r[3]:
                self.runs[-1][1] = i
            else:
                self.runs.append([i, i, r[3]])

    def state(self, i):
        return self.states[self.rel[i][3]]

    def by_hash(self, h):
        """State of the upstream commit whose hash starts with h (7+ digits), or None."""
        h = h[:12]; i = bisect.bisect_left(self.c12, (h, -1))
        hit = [k for c, k in self.c12[i:i + 2] if c.startswith(h)]
        return self.states[hit[0]] if len(hit) == 1 else None

    def at_date(self, iso):
        """Index of the last release dated on or before iso (-1 if none). Dates are compared in UTC."""
        if not hasattr(self, "_u"):
            self._u = [utc(d) for d in self.date]; self._m = []
            m = ""
            for u in self._u:
                m = max(m, u); self._m.append(m)
        return bisect.bisect_right(self._m, utc(iso)) - 1

    def intervals(self, f):
        """Compatible release intervals [(first, last)], as indices."""
        ok = {k: not violations(s, f) for k, s in enumerate(self.states)}
        out = []
        for a, b, k in self.runs:
            if ok[k]:
                if out and out[-1][1] == a - 1:
                    out[-1][1] = b
                else:
                    out.append([a, b])
        return out

    def floor(self, f):
        """(index, status): status is 'open' (loads on the newest release), 'dropped' or 'never'."""
        iv = self.intervals(f)
        if not iv:
            return None, "never"
        return iv[-1][0], ("open" if iv[-1][1] == len(self.rel) - 1 else "dropped")


def utc(iso):
    import datetime as D
    return D.datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(D.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
