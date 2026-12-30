"""Demands, step 2: interpret the loading code of a llama.cpp release (kg/loader_source.py) on the header of a GGUF file.
Values are concrete where the header determines them and UNKNOWN otherwise. A condition that is UNKNOWN is followed on both sides and the results are joined. The release *refuses* the file only if an error is reached on every path that
remains; whatever the parser or the interpreter does not understand is UNKNOWN, so the result errs towards acceptance.
refusal(program, header) -> None or (kind, detail); kind: key (missing), key type, tensor (missing), shape, check."""
import functools, gzip, hashlib, json, os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.setrecursionlimit(20000)


class Unknown:
    def __repr__(self): return "?"
    def __bool__(self): raise TypeError("unknown")


U = Unknown(); NULL = None
TOK = re.compile(r'\s*(?:(?P<num>0[xX][0-9a-fA-F]+|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)[uUlLfF]*|(?P<str>u?"(?:\\.|[^"\\])*")|(?P<chr>\'(?:\\.|[^\'\\])+\')|(?P<id>[A-Za-z_]\w*(?:::~?[A-Za-z_]\w*)*)|(?P<op><<=|>>=|\.\.\.|->|\+\+|--|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|<<|>>|::|[-+*/%<>=!&|^~?:;,.(){}\[\]]))')
TEMPL = re.compile(r"\b(static_cast|reinterpret_cast|const_cast|(?:std|ggml|llm)(?:::|_)\w+|get_\w+|make_unique|make_shared)\s*<(?:[^<>;{}()]|<[^<>;{}()]*>)*>")
TYPES = {"uint32_t": 4, "int32_t": 5, "int": 5, "float": 6, "bool": 7, "std::string": 8, "uint16_t": 2, "uint64_t": 10, "int64_t": 11, "double": 12, "uint8_t": 0, "int8_t": 1, "int16_t": 3}
GGUF_T = {"GGUF_TYPE_UINT32": 4, "GGUF_TYPE_INT32": 5, "GGUF_TYPE_FLOAT32": 6, "GGUF_TYPE_BOOL": 7, "GGUF_TYPE_STRING": 8, "GGUF_TYPE_ARRAY": 9, "GGUF_TYPE_UINT16": 2, "GGUF_TYPE_UINT64": 10, "GGUF_TYPE_INT64": 11}
CASTS = {"int", "float", "double", "uint32_t", "int32_t", "int64_t", "uint64_t", "size_t", "bool", "uint8_t", "ggml_type", "llama_token", "char", "unsigned", "long", "enum", "const", "void", "uint16_t"}


def tokens(s):
    for _ in range(4):
        t = TEMPL.sub(r"\1", s)
        if t == s:
            break
        s = t
    out, i, n = [], 0, len(s)
    while i < n:
        m = TOK.match(s, i)
        if not m:
            if not s[i:].strip():
                break
            i += 1; out.append(("op", "$")); continue
        k = m.lastgroup; v = m.group(k)
        if k == "num":
            v = int(v, 16) if v[:2].lower() == "0x" else float(v) if re.search(r"[.eE]", v) else int(v)
        elif k == "str":
            v = v[v.index('"') + 1:-1]
        out.append((k, v)); i = m.end()
    return out


class Bad(Exception):
    pass


BIN = [{"||"}, {"&&"}, {"|"}, {"^"}, {"&"}, {"==", "!="}, {"<", ">", "<=", ">="}, {"<<", ">>"}, {"+", "-"}, {"*", "/", "%"}]


class P:
    """Statement and expression parser for the subset of C++ that the loading functions use."""
    def __init__(s, t): s.t, s.i = t, 0
    def pk(s, k=0): return s.t[s.i + k] if s.i + k < len(s.t) else ("eof", None)
    def is_(s, v, k=0): return s.pk(k) == ("op", v)
    def eat(s, v):
        if s.pk() != ("op", v):
            raise Bad(f"expected {v}, got {s.pk()}")
        s.i += 1

    def match(s, i):
        """Index after the bracket that closes the one at i."""
        d = 0
        while i < len(s.t):
            k, v = s.t[i]
            if k == "op":
                d += v in ("(", "{", "["); d -= v in (")", "}", "]")
                if d == 0:
                    return i + 1
            i += 1
        return i

    def block(s):
        s.eat("{"); out = []
        while not s.is_("}"):
            if s.pk()[0] == "eof":
                break
            out.append(s.stmt())
        s.i += 1
        return ("block", [x for x in out if x])

    def stmt(s):
        k, v = s.pk()
        if (k, v) == ("op", "{"):
            return s.block()
        if (k, v) == ("op", ";"):
            s.i += 1; return None
        if k == "id":
            if v == "if":
                s.i += 1; s.i += s.pk() == ("id", "constexpr"); j = s.match(s.i); c = s.sub(s.i + 1, j - 1); s.i = j; a = s.stmt(); b = None
                if s.pk() == ("id", "else"):
                    s.i += 1; b = s.stmt()
                if isinstance(c, list):                                   # if (init; cond)
                    return ("block", c[:-1] + [("if", c[-1], a, b)])
                return ("if", c, a, b)
            if v == "for":
                s.i += 1; j = s.match(s.i); h = P(s.t[s.i + 1:j - 1]); s.i = j
                try:
                    r = h.for_head()
                except Bad:
                    r = None
                b = s.stmt(); return ("for", r, b) if r else ("some", b)
            if v == "while":
                s.i += 1; s.i = s.match(s.i); return ("some", s.stmt())
            if v == "do":
                s.i += 1; b = s.stmt(); s.skip(); return ("some", b)
            if v == "switch":
                s.i += 1; j = s.match(s.i); c = s.sub(s.i + 1, j - 1); s.i = j; e = s.match(s.i); b = s.switch(e); s.i = e; return ("switch", c, b)
            if v in ("break", "continue"):
                s.i += 1; s.skip(); return (v,)
            if v == "return":
                a = s.i + 1; s.skip(); return ("return", s.sub(a, s.i - 1) if s.i - 1 > a else None)
            if v == "throw":
                a = s.i + 1; s.skip(); return ("throw", " ".join(str(x[1]) for x in s.t[a:s.i - 1])[:160])
            if v == "try":
                s.i += 1; b = s.block()
                while s.pk() == ("id", "catch"):
                    s.i += 1; s.i = s.match(s.i); s.i = s.match(s.i)
                return ("havoc", b)
            if v in ("struct", "using", "typedef", "static_assert"):
                if v != "struct" or s.is_("{", 2):
                    s.skip(); return None
            if s.is_(":", 1) and not s.is_("::", 1):
                s.i += 2; return s.stmt()
        a = s.i; s.skip(); e = s.i - 1
        return s.simple(s.t[a:e])

    def skip(s):
        """Move behind the next ; at this depth."""
        while s.pk()[0] != "eof":
            if s.pk()[0] == "op" and s.pk()[1] in ("(", "{", "["):
                s.i = s.match(s.i); continue
            s.i += 1
            if s.t[s.i - 1] == ("op", ";"):
                return
            if s.is_("}") :
                s.i += 0; s.t.insert(s.i, ("op", ";")); s.i += 1; return

    def sub(s, a, b):
        """Expression in the token range; UNKNOWN where it cannot be parsed. A list for `init; cond`."""
        t = s.t[a:b]; d = 0; cut = []
        for i, (k, v) in enumerate(t):
            if k == "op":
                d += v in ("(", "{", "["); d -= v in (")", "}", "]")
                if v == ";" and d == 0:
                    cut.append(i)
        if cut:
            return [P([]).simple(t[:cut[0]]), P([]).expr_of(t[cut[0] + 1:])]
        x = P([]).simple(t, True)
        return x[1] if x and x[0] == "expr" else ("declcond", x) if x else ("unk",)

    def expr_of(s, t):
        p = P(t)
        try:
            e = p.expr()
            if p.pk()[0] != "eof":
                raise Bad("rest")
            return e
        except (Bad, IndexError, TypeError):
            return ("unk", tuple(sorted({v for k, v in t if k == "id"})))

    def simple(s, t, cond=False):
        """Declaration, lambda or expression statement."""
        if not t:
            return None
        # type part: identifiers and * & up to the declared name
        i, ids, ref, ptr = 0, [], False, False
        while i < len(t) and (t[i][0] == "id" or t[i][1] in ("*", "&", "&&") and i > 0):
            ids.append((i, t[i][1])); i += 1
        names = [x for x in ids if t[x[0]][0] == "id"]
        if len(names) >= 2 and ids and t[ids[-1][0]][0] == "id" and (i == len(t) or t[i][1] in ("=", "(", "{", "[", ",", ":")) and names[0][1] not in ("return", "new", "delete", "throw", "else") and (not cond or i < len(t) and t[i][1] == "="):          # a * b is a product in a condition or a return
            ty = [v for j, v in ids[:-1]]; name = ids[-1][1]; ref = "&" in ty; base = [x for x in ty if x not in ("const", "static", "struct", "enum", "&", "*", "constexpr", "auto", "unsigned", "inline")]
            base = base[0] if base else "auto"
            if i == len(t):
                return ("decl", name, base, ref, None)
            if t[i][1] == "=":
                if i + 1 < len(t) and t[i + 1] == ("op", "["):
                    return s.lam(name, t[i + 1:])
                e = P(t[i + 1:])
                try:
                    v = e.expr(); rest = e.pk()
                except (Bad, IndexError, TypeError):
                    v, rest = ("unk", tuple(sorted({v for k, v in t[i + 1:] if k == "id"}))), ("eof", None)
                d = ("decl", name, base, ref, v)
                if rest == ("op", ","):
                    more = P([]).simple([("id", base)] + t[i + 1 + e.i + 1:]); return ("block*", [d, more])
                return d
            if t[i][1] in ("(", "{"):
                j = P(t).match(i); a = P([]).expr_of([("op", "{")] + t[i + 1:j - 1] + [("op", "}")])
                return ("decl", name, base, ref, a[1][0] if a[0] == "l" and len(a[1]) == 1 else a if a[0] == "l" and a[1] else None if a[0] == "l" else ("unk",))
            if t[i][1] == ",":
                return ("block*", [("decl", name, base, ref, None), P([]).simple([("id", base)] + t[i + 1:])])
            return ("decl", name, base, ref, ("unk",) if t[i][1] != "[" else None)
        return ("expr", s.expr_of(t))

    def lam(s, name, t):
        p = P(t); i = p.match(0); pr = []
        if i < len(t) and t[i] == ("op", "("):
            j = p.match(i); pr = t[i + 1:j - 1]; i = j
        while i < len(t) and t[i] != ("op", "{"):
            i += 1
        if i >= len(t):
            return ("decl", name, "auto", False, ("unk",))
        q = P(t[i:p.match(i)])
        return ("func", name, params(pr), q.block())

    def for_head(s):
        d = [i for i in range(len(s.t)) if s.t[i] == ("op", ";")]
        if len(d) != 2:
            c = [i for i in range(len(s.t)) if s.t[i] == ("op", ":")]
            if len(c) == 1:
                return None
            raise Bad("for")
        a = P([]).simple(s.t[:d[0]]); b = P([]).expr_of(s.t[d[0] + 1:d[1]]); c = P([]).expr_of(s.t[d[1] + 1:])
        return a, b, c

    def switch(s, end):
        s.eat("{"); out = []
        while s.i < end - 1:
            if s.pk() == ("id", "case"):
                j = s.i + 1; d = 0
                while not (s.t[j] == ("op", ":") and d == 0):
                    j += 1
                out.append((("case", s.expr_of(s.t[s.i + 1:j])), None)); s.i = j + 1
            elif s.pk() == ("id", "default"):
                s.i += 2; out.append((("default",), None))
            else:
                out.append((None, s.stmt()))
        return out

    def expr(s):
        a = s.tern()
        if s.pk()[0] == "op" and s.pk()[1] in ("=", "+=", "-=", "*=", "/=", "%=", "|=", "&=", "<<=", ">>="):
            o = s.pk()[1]; s.i += 1; b = s.expr(); return ("=", a, b if o == "=" else ("b", o[:-1], a, b))
        return a

    def tern(s):
        c = s.bin(0)
        if s.is_("?"):
            s.i += 1; a = s.expr(); s.eat(":"); b = s.expr(); return ("t", c, a, b)
        return c

    def bin(s, k):
        if k == len(BIN):
            return s.un()
        a = s.bin(k + 1)
        while s.pk()[0] == "op" and s.pk()[1] in BIN[k]:
            o = s.pk()[1]; s.i += 1; a = ("b", o, a, s.bin(k + 1))
        return a

    def un(s):
        k, v = s.pk()
        if k == "op" and v in ("!", "-", "+", "~", "*", "&", "++", "--"):
            s.i += 1; e = s.un()
            return ("=", e, ("b", v[0], e, ("n", 1))) if v in ("++", "--") else e if v in ("*", "&", "+") else ("u", v, e)
        if (k, v) == ("op", "("):                                         # cast
            j = s.match(s.i); inner = s.t[s.i + 1:j - 1]
            if inner and all(a == "id" and (b in CASTS or b.startswith("llama_") or b.startswith("llm_") or b.startswith("ggml_")) or (a, b) == ("op", "*") for a, b in inner) and j < len(s.t) and (s.t[j][0] in ("id", "num", "str") or s.t[j][1] in ("(", "-")) and any(b in CASTS or b.endswith("_t") or b.endswith("type") for a, b in inner):
                s.i = j; e = s.un(); return ("c", "(float)", [e]) if any(b in ("float", "double") for a, b in inner) else ("c", "(int)", [e])
        return s.post()

    def args(s, a, b):
        """Expressions between brackets a and b (a has been read)."""
        out = []
        while not s.is_(b):
            if s.pk()[0] == "eof":
                raise Bad("args")
            if s.is_("["):                                                # lambda as an argument
                j = s.match(s.i)
                if j < len(s.t) and s.t[j][1] in ("(", "{"):
                    j = s.match(j)
                    while j < len(s.t) and s.t[j][1] not in ("{", ",", ")"):
                        j += 1
                    s.i = s.match(j) if j < len(s.t) and s.t[j][1] == "{" else j; out.append(("unk",)); s.i += s.is_(","); continue
            out.append(s.expr())
            if s.is_(","):
                s.i += 1
            elif not s.is_(b):
                raise Bad("args")
        s.i += 1
        return out

    def post(s):
        k, v = s.pk(); s.i += 1
        if k == "num":
            e = ("n", v)
        elif k == "str":
            while s.pk()[0] == "str":
                v += s.pk()[1]; s.i += 1
            e = ("s", v)
        elif k == "chr":
            e = ("s", v)
        elif k == "id":
            if v in ("true", "false"):
                e = ("n", v == "true")
            elif v in ("nullptr", "NULL", "std::nullopt"):
                e = ("null",)
            elif v == "new" or v == "sizeof":
                raise Bad(v)
            else:
                e = ("v", v)
        elif (k, v) == ("op", "("):
            e = s.expr(); s.eat(")")
        elif (k, v) == ("op", "{"):
            e = ("l", s.args("{", "}"))
        else:
            raise Bad(f"{k} {v}")
        while s.pk()[0] == "op":
            v = s.pk()[1]
            if v in (".", "->"):
                s.i += 1; n = s.pk(); s.i += 1
                if n[0] != "id":
                    raise Bad("member")
                e = ("v", e[1] + "." + n[1]) if e[0] == "v" else ("m", e, n[1])
            elif v == "(":
                s.i += 1; a = s.args("(", ")"); e = ("c", e[1], a) if e[0] == "v" else ("cm", e, a)
            elif v == "[":
                s.i += 1; x = s.expr(); s.eat("]"); e = ("i", e, x)
            elif v == "{" and e[0] == "v" and re.search(r"(^|::)[A-Za-z]\w*$", e[1]) and (e[1].startswith("std::") or e[1] in CASTS):
                s.i += 1; e = ("l", s.args("{", "}"))
            elif v in ("++", "--"):
                s.i += 1; e = ("=", e, ("b", v[0], e, ("n", 1)))
            else:
                break
        return e


def params(t):
    """[(name, by reference, default)] of a parameter list."""
    out, d, cur = [], 0, []
    for x in t + [("op", ",")]:
        if x[0] == "op":
            d += x[1] in ("(", "{", "["); d -= x[1] in (")", "}", "]")
        if x == ("op", ",") and d == 0:
            e = None
            if ("op", "=") in cur:
                i = cur.index(("op", "=")); e = P([]).expr_of(cur[i + 1:]); cur = cur[:i]
            n = [v for k, v in cur if k == "id"]
            if len(n) >= 2:
                out.append((n[-1], ("op", "&") in cur, e))
            elif n:
                out.append(("_", False, e))
            cur = []
        else:
            cur.append(x)
    return out


@functools.lru_cache(None)
def function(src):
    """(parameters, body) of a function definition."""
    t = tokens(src); i = next(k for k in range(len(t)) if t[k] == ("op", "(")); p = P(t); j = p.match(i); pr = params(t[i + 1:j - 1])
    while t[j] != ("op", "{"):
        j += 1
    p.i = j
    return pr, prune(p.block())


@functools.lru_cache(None)
def body(src):
    src = src.strip(); return prune(P(tokens("{" + src + "}")).block())


def calls(e):
    if isinstance(e, (tuple, list)):
        if e and e[0] in ("c", "cm", "=", "throw", "return", "break", "continue", "func", "decl", "unk"):
            return True
        return any(calls(x) for x in e)
    return False


NOISE = re.compile(r"^(LLAMA_LOG\w*|GGML_UNUSED|LLAMA_TRACE|ggml_backend_\w+|ggml_set_\w+|ggml_format_name|.*\.(emplace|insert|push_back|emplace_back|reserve|clear|assign|append|resize|reset|erase|merge))$")


def prune(s):
    """Without statements that cannot matter: pure expressions, log calls and container updates."""
    if s is None:
        return None
    k = s[0]
    if k in ("block", "block*"):
        x = [y for y in map(prune, s[1]) if y]
        return (k, x) if x else None
    if k == "expr":
        e = s[1]
        if e == ("v", "LLAMA_LOAD_LOCALS"):
            return s
        return None if e[0] in ("n", "s", "v", "null", "b", "u") and not calls(e) or e[0] == "c" and NOISE.match(e[1]) else s
    if k == "if":
        a, b = prune(s[2]), prune(s[3])
        return ("if", s[1], a, b) if a or b or calls(s[1]) else None
    if k == "for":
        b = prune(s[2])
        return ("for", s[1], b) if b else None
    if k in ("havoc", "some"):
        b = prune(s[1])
        return (k, b) if b else None
    if k == "switch":
        return ("switch", s[1], [(l, prune(x)) for l, x in s[2]])
    if k == "func":
        return ("func", s[1], s[2], prune(s[3]))
    return s


class Refuse(Exception):
    def __init__(s, kind, text): s.kind, s.text = kind, text


class Jump(Exception):
    """break, continue or return; as Skip, one that may have happened: what follows in the same loop, switch or function is then not certain and is left out."""
    def __init__(s, kind, value=U): s.kind, s.value, s.kinds = kind, value, {kind}

    def leave(s, *own):
        """At the end of the statement that the jumps `own` belong to: pass on the others."""
        if s.kinds - set(own):
            raise Skip(s.kinds - set(own)) if isinstance(s, Skip) else s


class Skip(Jump):
    def __init__(s, kinds): s.kind, s.value, s.kinds = "skip", U, set(kinds)


class T:
    """A tensor of the file, or a tensor object with unknown contents."""
    __slots__ = ("name", "dims")
    def __init__(s, name, dims): s.name, s.dims = name, dims
    def __repr__(s): return f"T({s.name})"


class Arr:
    """Array with a default: std::fill or a scalar metadata value. Never changed in place: an assignment to an element makes a copy."""
    __slots__ = ("d", "x")
    def __init__(s, d=U, x=None): s.d, s.x = d, x or {}
    def copy(s): return Arr(s.d, dict(s.x))
    def get(s, i): return s.x.get(i, s.d) if isinstance(i, int) else (s.d if not s.x else U)
    def __eq__(s, o): return isinstance(o, Arr) and s.d is o.d and s.x == o.x or isinstance(o, Arr) and not isinstance(s.d, Unknown) and not isinstance(o.d, Unknown) and s.d == o.d and s.x == o.x
    __hash__ = None


class Header:
    """What the interpreter sees of a file."""
    def __init__(s, r):
        s.kv = {k: v for k, v in r["kv"].items()}; s.t = {n: d for n, d, *_ in r["tensors"]}; s.arch = s.kv.get("general.architecture", [0, None])[1]; s.part = s.kv.get("split.count", [0, 0])[1] > 1 or bool(re.search(r"-of-\d{5}", r.get("file") or ""))       # one part of a split file does not show all tensors
        L = {}
        for n, d in s.t.items():
            m = re.match(r"(?:\w+\.)*?(?:blk|convnext|posnet)\.(\d+)\.(.*)", n)
            if m:
                L.setdefault(int(m.group(1)), []).append((m.group(2), tuple(d)))
        per = [v[3] for v in s.kv.values() if v[0] == 9 and v[3] and len(v[3]) >= max(L, default=0) + 1 and len(L) > 0]
        s.sig = {i: hash((tuple(sorted(x)), tuple(a[i] for a in per if i < len(a)))) for i, x in L.items()}

    def reps(s, a, b):
        """Layer numbers in [a, b) that stand for the others: first and last of every run of layers with the same tensors."""
        out, prev = [], object()
        for i in range(a, b):
            g = s.sig.get(i)
            if g != prev or i + 1 == b or s.sig.get(i + 1) != g:
                out.append(i)
            prev = g
        return out


def norm(p):
    for x in ("this.", "model.", "impl.", "pimpl."):
        if p.startswith(x):
            p = p[len(x):]
    return p


def same(a, b):
    if a is b:
        return True
    if isinstance(a, Unknown) or isinstance(b, Unknown) or type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return False
    return a == b


class Interp:
    def __init__(s, prog, h, trace=None):
        s.g, s.h, s.trace = prog, h, trace; s.v, s.ty, s.alias = Env(), dict(prog["types"]), {}; s.funcs = dict(prog["funcs"]); s.depth = 0; s.steps = 0
        s.v.update({k: (Arr() if v is Arr else v) for k, v in prog["defaults"].items()}); s.v["hparams.vocab_only"] = False; s.v["arch"] = "@LLM_ARCH_" + prog["enum"]

    # --- names
    def path(s, p):
        p = norm(p)
        for _ in range(4):
            a, _, b = p.partition(".")
            if a in s.alias:
                p = norm(s.alias[a] + ("." + b if b else "")); continue
            break
        return p

    def get(s, p):
        q = s.path(p)
        if q in s.v:
            return s.v[q]
        if "." not in q:
            if s.scope and s.scope + q in s.v:
                return s.v[s.scope + q]
            if q in s.g["const"]:
                return s.g["const"][q]
            if re.match(r"(LLM_|LLAMA_|GGML_|GGUF_|TENSOR_)[A-Z]", q) or "::" in q and q.split("::")[-1].isupper():
                return "@" + q.split("::")[-1]
            return U
        a = q.split(".")[0]
        if a in s.layerrefs:                                              # fields of a new layer are null
            return NULL
        if q.endswith((".TENSOR_NOT_REQUIRED", ".TENSOR_DUPLICATED")):
            return "@" + q.split(".")[-1]
        return U

    scope = ""; layerrefs = frozenset()

    def set(s, e, x):
        if e[0] == "v":
            q = s.path(e[1])
            if "." not in q and s.scope and q not in s.v and s.scope + q in s.v:
                q = s.scope + q
            s.v[q] = x
        elif e[0] == "i":
            b = s.base(e[1]); i = s.ev(e[2])
            if b is not None:
                a = s.v.get(b)
                a = a.copy() if isinstance(a, Arr) else Arr()
                if isinstance(i, int) and not isinstance(i, bool):
                    a.x[i] = x
                else:
                    a = Arr()
                s.v[b] = a
            else:
                s.ev(e[1])
        elif e[0] == "m":
            s.ev(e[1])

    def base(s, e):
        if e[0] != "v":
            return None
        q = s.path(e[1])
        return s.scope + q if s.scope and q not in s.v and s.scope + q in s.v else q

    # --- expressions
    def ev(s, e):
        k = e[0]
        if k == "n" or k == "s":
            return e[1]
        if k == "v":
            return s.get(e[1])
        if k == "null":
            return NULL
        if k == "b":
            return s.bin(e)
        if k == "u":
            a = s.ev(e[2]); a = s.truth(a) if e[1] == "!" else a
            return U if isinstance(a, Unknown) else (not a) if e[1] == "!" else -a if e[1] == "-" and isinstance(a, (int, float)) else U
        if k == "=":
            x = s.ev(e[2]); s.set(e[1], x); return x
        if k == "t":
            c = s.truth(s.ev(e[1]))
            if isinstance(c, Unknown):
                a, b = s.quiet(e[2]), s.quiet(e[3]); return a if same(a, b) else U
            return s.ev(e[2] if c else e[3])
        if k == "c":
            return s.call(e)
        if k == "i":
            a, i = s.ev(e[1]), s.ev(e[2])
            if isinstance(a, Arr):
                return a.get(i)
            if isinstance(a, (list, tuple)) and isinstance(i, int) and 0 <= i < len(a):
                return a[i]
            return U
        if k == "l":
            return [s.ev(x) for x in e[1]]
        if k == "m":
            a = s.ev(e[1])
            if isinstance(a, T) and e[2] == "ne":
                return (list(a.dims) + [1] * (4 - len(a.dims))) if a.dims is not None else U
            return U
        if k == "cm":
            if e[1][0] == "m":                                             # method of a value: x(...).f(...)
                a = s.ev(e[1][1]); [s.ev(x) for x in e[2]]
                return a if e[1][2] in ("c_str", "str", "get") else U
            return U
        if k == "unk":
            for n in e[1] if len(e) > 1 else ():
                s.havoc(n, True)
            return U
        if k == "declcond":
            s.st(e[1]); return s.v.get(e[1][1], U) if e[1][0] == "decl" else U
        return U

    def quiet(s, e):
        """Value of an expression on a path that may not be taken."""
        v = s.v; s.v = Env(v)
        try:
            r = s.ev(e)
        except Refuse:
            s.v = v; return U
        w, s.v = s.v, v
        for k in w.log:                                                   # assignments on that path are not certain
            if k not in w or k not in v or not same(v[k], w[k]):
                v[k] = Arr() if isinstance(v.get(k), Arr) else U
        return r

    def truth(s, a):
        if isinstance(a, (Unknown, str, Arr, list, dict)):
            return U
        return a is not None and (a is True or isinstance(a, T) or bool(a))

    def bin(s, e):
        o = e[1]
        if o in ("&&", "||"):
            a = s.truth(s.ev(e[2]))
            if a is (o == "||"):
                return a
            if isinstance(a, Unknown):
                b = s.truth(s.quiet(e[3])); return b if b is (o == "||") else U
            return s.truth(s.ev(e[3]))
        a, b = s.ev(e[2]), s.ev(e[3])
        if isinstance(a, Unknown) or isinstance(b, Unknown):
            return U
        if o in ("==", "!="):
            if a is None or b is None:
                if isinstance(a, (T, type(None))) and isinstance(b, (T, type(None))) or a == 0 or b == 0:
                    r = (a is None) == (b is None)
                else:
                    return U
            elif isinstance(a, str) and isinstance(b, str):
                if a[:1] == "@" and b[:1] == "@":
                    if a.split("_")[:2] != b.split("_")[:2]:
                        return U
                elif "@" in (a[:1], b[:1]):
                    return U
                r = a == b
            elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
                r = a == b
            else:
                return U
            return r if o == "==" else not r
        if o == "|" and isinstance(a, str) and isinstance(b, str):
            return a + b
        if o == "|" and (a == 0 or b == 0) and isinstance(a if b == 0 else b, str):
            return a if b == 0 else b
        if o == "+" and isinstance(a, str) and isinstance(b, str):
            return a + b
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return U
        try:
            if o == "/":
                return int(a / b) if isinstance(a, int) and isinstance(b, int) else a / b
            return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "%": lambda: a % b, "<": lambda: a < b, ">": lambda: a > b, "<=": lambda: a <= b, ">=": lambda: a >= b, "&": lambda: a & b, "|": lambda: a | b, "^": lambda: a ^ b,
                    "<<": lambda: a << b, ">>": lambda: a >> b}[o]()
        except (ZeroDivisionError, TypeError, ValueError, OverflowError):
            return U

    # --- metadata
    def key(s, e):
        """Key named by an LLM_KV enumerator, kv(...), llm_kv(...) or a string."""
        if e[0] == "v" and "LLM_KV_" in e[1]:
            n = s.g["kv"].get(e[1].split("LLM_KV_")[-1]); return n.replace("%s", s.h.arch or "", 1) if n and n.count("%") <= 1 else None
        if e[0] == "c" and e[1].split(".")[-1] in ("kv", "llm_kv", "LLM_KV") and e[2]:
            return s.key(e[2][0])
        if e[0] == "cm" and e[1][0] == "m":
            return s.key(e[1][1])
        x = s.ev(e)
        return x if isinstance(x, str) and x[:1] != "@" else None

    def need(s, req, k, what="missing"):
        if req is True or isinstance(req, int) and req:
            raise Refuse("key", k)

    def dtype(s, e):
        if e[0] == "i":
            e = e[1]
        if e[0] != "v":
            return None
        return s.ty.get(s.base(e))

    def scalar(s, v, t, k):
        """Value of a scalar entry read as type t; a mismatch is an error whether or not the key is required."""
        if v[0] == 9:
            raise Refuse("key type", f"{k} is an array")
        if t is not None and v[0] != t:
            raise Refuse("key type", f"{k} has type {v[0]}, read as {t}")
        return v[1]

    def array(s, v, n=None):
        return Arr(U, dict(enumerate(v[3]))) if v[3] is not None else Arr()

    def getkey(s, f, a):
        k = s.key(a[0]); dst = a[1] if len(a) > 1 else ("unk",); one = f == "get_key_or_arr" and len(a) < 4 and (len(a) < 3 or a[2][0] == "n" and isinstance(a[2][1], bool)); n = s.ev(a[2]) if f == "get_key_or_arr" and not one else None; r = a[3 if f == "get_key_or_arr" and not one else 2:]; req = s.ev(r[0]) if r else True
        if k is None:
            s.set(dst, U if f != "get_key_or_arr" else Arr()); return U
        v = s.h.kv.get(k)
        if v is None:
            s.need(req, k)
            if isinstance(req, Unknown) or isinstance(req, str):
                return U
            return False
        if f == "get_key":
            s.set(dst, s.scalar(v, s.dtype(dst), k)); return True
        if f == "get_arr_n":
            if v[0] != 9:
                s.set(dst, U); return U
            s.set(dst, v[2]); return True
        if f == "get_arr":
            s.set(dst, s.array(v) if v[0] == 9 else U); return True if v[0] == 9 else U
        if one:                                                          # overload for one value: an array is left to the caller
            s.set(dst, U if v[0] == 9 else s.scalar(v, s.dtype(dst), k)); return U if v[0] == 9 else True
        if v[0] == 9:                                                    # get_key_or_arr
            if isinstance(n, int) and n != v[2]:
                raise Refuse("key type", f"{k} has {v[2]} entries, {n} expected")
            s.set(dst, s.array(v)); return True
        t = s.dtype(dst); s.set(dst, Arr(s.scalar(v, t, k))); return True

    def tensor_name(s, e):
        if e[0] == "cm" and e[1][0] == "m":
            return s.tensor_name(e[1][1])
        if e[0] == "c" and e[1].split(".")[-1] == "tn":
            a = [s.ev(x) for x in e[2]]
            if not a or not isinstance(a[0], str) or not a[0].startswith("@LLM_TENSOR_"):
                return U
            if any(isinstance(x, Unknown) for x in a):
                return U
            n = s.g["names"].get(a[0][12:])
            if n is None:
                return "__missing__" if s.g["known"] else U
            i = [x for x in a[1:] if isinstance(x, int)]; c = n.count("%d")
            if len(i) < c:
                return U
            for x in i[:c]:
                n = n.replace("%d", str(x), 1)
            q = [x for x in a[1:] if isinstance(x, str)]
            return n + ("." + q[0] if q else "")
        x = s.ev(e)
        return x if isinstance(x, str) and x[:1] != "@" else U

    def create(s, f, a):
        d = next((i for i, x in enumerate(a) if x[0] == "l"), None)
        if d is None:
            return U
        ni = next((i for i in range(d - 1, -1, -1) if a[i][0] in ("c", "cm", "s")), d - 1)
        if ni < 0:
            return U
        name = s.tensor_name(a[ni]); dims = [s.ev(x) for x in a[d][1]]; rest = [s.ev(x) if x[0] != "v" or not re.search(r"backend|buft|BACKEND", x[1]) else 0 for x in a[d + 1:]]
        if f.endswith("_as_view"):
            rest = rest[1:]
        req = True; exact = True                                          # exact: the dimensions must be the expected ones
        for x in rest:
            if isinstance(x, bool) and "LAST_ARG_OPTIONAL" in s.g["const"]:
                x = not x
            if isinstance(x, str):
                g = {q.split("TENSOR_")[-1] for q in x.split("@") if q}; new = g - {"NOT_REQUIRED", "DUPLICATED", "SKIP_IF_VIRTUAL", "READ_LAZY"}
                if "NOT_REQUIRED" in g:
                    req = False
                elif new and req is True:
                    req = U
                exact = exact and not new                                 # a flag that is not known may relax the check
            elif x is False:
                req = False
            elif isinstance(x, Unknown):
                req, exact = U if req is True else req, False
        if isinstance(name, Unknown):
            return U
        have = s.h.t.get(name)
        if have is None:
            if req is True and not s.h.part:
                raise Refuse("tensor", name)
            return NULL if req is False and not s.h.part else U
        w = list(have) + [1] * 4
        if exact and (any(isinstance(x, (int, float)) and x != w[i] for i, x in enumerate(dims[:4])) or "CHECKS_ALL_DIMS" in s.g["const"] and any(x != 1 for x in have[len(dims):])):
            raise Refuse("shape", f"{name}: {dims} expected, {have} in the file")
        return T(name, have) if exact or req is not U else U

    # --- calls
    def call(s, e):
        f, a = e[1], e[2]; s.steps += 1; b = f.split(".")[-1].split("::")[-1]
        if len(a) == 1 and re.fullmatch(r"(?:std::)?(?:u?int(?:8|16|32|64)?_t|int|unsigned|long|size_t|float|double)", f):                          # int(x)
            f = "(float)" if f in ("float", "double") else "(int)"
        if f in ("(int)", "(float)"):
            x = s.ev(a[0]); return U if not isinstance(x, (int, float)) else int(x) if f == "(int)" and not isinstance(x, bool) else float(x) if f == "(float)" else x
        if b in ("static_cast",):
            return s.ev(a[0])
        if b in ("get_key", "get_key_or_arr", "get_arr", "get_arr_n") and a:
            return s.getkey(b, a)
        if b == "GGUF_GET_KEY":
            k = s.key(a[5]); req = s.ev(a[4]); v = s.h.kv.get(k) if k else None
            if k is None:
                s.set(a[1], U); return U
            if v is None:
                s.need(req, k); return U
            t = GGUF_T.get(a[3][1]) if a[3][0] == "v" else None
            if t is not None and v[0] != t:
                raise Refuse("key type", f"{k} has type {v[0]}, read as {t}")
            s.set(a[1], v[2] if v[0] == 9 else v[1]); return U
        if b == "gguf_find_key" and len(a) > 1:
            k = s.key(a[1]); return U if k is None else (list(s.h.kv).index(k) if k in s.h.kv else -1)
        if b == "gguf_get_arr_n" and len(a) > 1:
            i = s.ev(a[1]); v = list(s.h.kv.values())[i] if isinstance(i, int) and 0 <= i < len(s.h.kv) else None
            return v[2] if v and v[0] == 9 else U
        if b == "gguf_get_n_kv":
            return U
        if b in ("GGML_ASSERT", "assert"):
            if a:
                c = s.truth(s.ev(a[0]))
                if c is False:
                    raise Refuse("check", "assertion " + show(a[0]))
            return U
        if b in ("GGML_ABORT", "abort"):
            raise Refuse("check", b)
        if re.fullmatch(r"create_tensor|create_tensor_as_view|create_tensor_for", b) and b not in s.funcs or b == "create_tensor":
            return s.create(b, a)
        if b in ("require_tensor_meta", "require_weight", "get_tensor_meta", "get_weight", "check_tensor_dims", "require_tensor"):
            if b == "check_tensor_dims" or not a:
                return U
            n = s.tensor_name(a[0])
            if isinstance(n, Unknown):
                return U
            if n in s.h.t:
                return T(n, s.h.t[n])
            if s.h.part:
                return U
            if b.startswith("require"):
                raise Refuse("tensor", n)
            return NULL
        if b == "tn":
            n = s.tensor_name(e); return n
        if b == "__HOLE":
            try:
                s.st(s.g["hole"].get(a[0][1]))
            except Jump as j:
                j.leave("break")
            return U
        if b == "load_arch_hparams" or b == "load_arch_tensors":
            return s.invoke(([], s.g["cls"].get(f if "::" in f else b[10:])), [], closed=True)
        if b == "n_tokens" and "vocab" in f:
            v = s.h.kv.get("tokenizer.ggml.tokens"); return v[2] if v and v[0] == 9 else U
        if b == "n_token_types" and "vocab" in f:
            v = s.h.kv.get("tokenizer.ggml.token_type_count"); return v[1] if v else U
        if b == "get_arch" or b == "llm_arch_from_string":
            return s.v["arch"]
        if b in ("max", "min") and len(a) == 2:
            x, y = s.ev(a[0]), s.ev(a[1]); return (max if b == "max" else min)(x, y) if isinstance(x, (int, float)) and isinstance(y, (int, float)) else U
        if b == "fill" and len(a) == 3 and a[0][0] == "c" and a[0][1].endswith(".begin"):
            q = s.base(("v", a[0][1][:-6])); s.v[q] = Arr(s.ev(a[2])) if a[1][0] == "c" and a[1][1].endswith(".end") else Arr(); return U
        if b in ("c_str", "str", "size", "empty", "length") and not a and "." in f:
            x = s.get(f[:-len(b) - 1])
            if not isinstance(x, str) or x[:1] == "@":
                return U
            return x if b in ("c_str", "str") else len(x.encode()) if b != "empty" else not x
        p = s.path(f)
        m = p[8:] if p.startswith("hparams.") else p if s.scope else None
        if m in s.g["meth"]:
            pr, b = function(s.g["meth"][m]); dv = s.g["argdef"].get(m, [])          # default arguments stand in the declaration
            return s.invoke(([(n, r, d or (dv[i] if i < len(dv) else None)) for i, (n, r, d) in enumerate(pr)], b), a, "hparams.", True)
        if b in s.funcs and f == b or f in ("this." + b, "model." + b) and b in s.funcs:
            pr, y = s.funcs[b]; dv = s.g["argdef"].get(b, []); return s.invoke(([(n, r, d or (dv[i] if i < len(dv) else None)) for i, (n, r, d) in enumerate(pr)], y), a, closed=s.funcs[b] is s.g["funcs"].get(b))
        [s.ev(x) for x in a]
        for x in a:
            if x[0] == "v" and not re.match(r"[A-Z]", x[1]):               # may be changed through a reference
                s.havoc(x[1], False)
        return U

    KEEP = {"ml", "ctx", "tn", "model", "hparams", "layer", "vocab", "kv", "ctx_input", "ctx_output", "ctx_layer", "ctx_split", "ctx_output_split", "i", "il", "bid", "n_layer", "arch"}

    def havoc(s, n, loose):
        """n may have been changed by code that is not understood."""
        q = s.path(n)
        if q.split(".")[0] in s.KEEP and "." not in q:
            return
        if q in s.v and not loose:
            if q.startswith("n_") and "." not in q:                        # sizes passed by value
                return
            s.v[q] = U

    def invoke(s, fn, a, scope="", closed=False):
        """Run a function. closed: it stands on its own and does not see the caller's variables, except those passed by reference (a lambda does see them)."""
        pr, b = fn
        if b is None:
            return U
        if s.depth > 12:
            return U
        v = {}; al = {}
        for i, (n, ref, d) in enumerate(pr):
            if i < len(a):
                if ref and a[i][0] == "v":
                    q = s.path(a[i][1])
                    if q != n:
                        al[n] = q
                    continue
                if ref and a[i][0] == "i":
                    v[n] = U; al[n] = "__layer"; s.layerrefs = s.layerrefs | {"__layer"}; [s.v.pop(k) for k in [k for k in s.v if k.startswith("__layer.")]]
                    continue
                v[n] = s.ev(a[i])
            else:
                v[n] = s.ev(d) if d else U
        kept = {q.split(".")[0] for q in al.values()} | {"arch"}; hidden = {n: s.v[n] for n in s.v if "." not in n and n not in kept} if closed else {}; [s.v.pop(n) for n in hidden]
        old = {n: s.v[n] for n in v if n in s.v}; oa, os_, of = s.alias, s.scope, s.funcs; s.alias = {**s.alias, **al}; [s.alias.pop(n, None) for n in v]; s.scope = scope; s.v.update(v); s.depth += 1; s.funcs = dict(s.funcs); r = U
        names = {n for n in s.v if "." not in n}; base = {n: s.v[n] for n in names}
        try:
            s.st(b)
        except Jump as j:
            r = j.value if j.kind == "return" else U
        finally:
            s.depth -= 1; s.alias, s.scope, s.funcs = oa, os_, of
            if b is not None:
                for n in [n for n in s.v if "." not in n and n not in names]:
                    del s.v[n]
            for n in v:
                if n in old:
                    s.v[n] = old[n]
                else:
                    s.v.pop(n, None)
            s.v.update(hidden)
        return r

    # --- statements
    def st(s, x):
        if x is None:
            return
        k = x[0]; s.steps += 1
        if k == "block":
            f, own = s.funcs, [y for z in x[1] for y in (z[1] if z[0] == "block*" else [z]) if y and y[0] == "decl"]; names = [y[1] for y in own]; old = {n: s.v[n] for n in names if n in s.v}; al = s.alias
            try:
                for y in x[1]:
                    s.st(y)
            finally:                                                      # names declared in the block end with it
                for n in names:
                    if n in old:
                        s.v[n] = old[n]
                    else:
                        s.v.pop(n, None)
                s.alias, s.funcs = al, f
        elif k == "block*":
            for y in x[1]:
                s.st(y)
        elif k == "expr" and x[1] == ("v", "LLAMA_LOAD_LOCALS"):            # a macro that declares the sizes in the scope where it stands
            for y in (s.g["locals"] or ("block", []))[1]:
                s.st(y)
        elif k == "expr":
            s.ev(x[1])
        elif k == "decl":
            _, n, ty, ref, e = x
            if ref and e and e[0] == "v":
                q = s.path(e[1])
                if q != n:
                    s.alias = {**s.alias, n: q}; s.v.pop(n, None)
                return
            if ref and e and (e[0] == "i" or e[0] in ("c", "m", "cm")):
                s.alias = {k: v for k, v in s.alias.items() if k != n}; [s.v.pop(k) for k in [k for k in s.v if k.startswith(n + ".")]]; s.layerrefs = s.layerrefs | {n}; s.v[n] = U
                return
            s.alias = {k: v for k, v in s.alias.items() if k != n}; r = s.ev(e) if e else ("" if ty == "std::string" else U); s.ty[n] = TYPES.get(ty)
            if isinstance(r, dict):
                s.v.update({f"{n}.{a}": b for a, b in r.items()}); r = U
            s.v[n] = float(r) if ty in ("float", "double") and isinstance(r, int) else (Arr(U, dict(enumerate(r))) if isinstance(r, list) else r)
        elif k == "if":
            c = s.truth(s.ev(x[1]))
            if isinstance(c, Unknown):
                s.fork([x[2], x[3]])
            else:
                s.st(x[2] if c else x[3])
        elif k == "func":
            s.funcs = {**s.funcs, x[1]: (x[2], x[3])}
        elif k == "for":
            s.loop(x)
        elif k == "havoc":                                                # try
            s.fork([x[1], None])
        elif k == "some":                                                 # while, do, for over a container
            s.once(x[1], None)
        elif k == "switch":
            s.switch(x)
        elif k == "throw":
            raise Refuse("check", x[1])
        elif k == "return":
            e = x[1]
            if e and e[0] == "l" and e[1] and all(y[0] == "v" for y in e[1]):      # return { a, b }: a struct whose fields carry the names of the variables
                raise Jump("return", {y[1]: s.ev(y) for y in e[1]})
            raise Jump("return", s.ev(e) if e else U)
        elif k in ("break", "continue"):
            raise Jump(k)

    def fork(s, branches):
        """Follow every branch and join; a branch that ends in an error is dropped; if all do, so does the whole."""
        v0, a0, f0, l0, ends, err, jump = s.v, s.alias, s.funcs, s.layerrefs, [], None, set()
        for b in branches:
            s.v = Env(v0); s.alias, s.funcs, s.layerrefs = a0, f0, l0
            try:
                s.st(b); ends.append(s.v)
            except Refuse as r:
                err = err or r
            except Jump as j:
                jump |= j.kinds; ends.append(s.v)
        s.alias, s.funcs, s.layerrefs = a0, f0, l0
        if not ends:
            s.v = v0; raise err
        r = ends[0]; changed = set().union(*(e.log for e in ends))
        for o in ends[1:]:
            for k in changed:
                if k not in r and k not in o:
                    continue
                if k not in r or k not in o:                               # set on one path only
                    r[k] = U
                elif r[k] is not o[k] and not same(r[k], o[k]):
                    r[k] = Arr() if isinstance(r[k], Arr) else U
        s.v = v0; [dict.__setitem__(v0, k, r[k]) if k in r else dict.pop(v0, k, None) for k in changed]; v0.log |= changed
        if jump:                                                          # the rest of the scope may not be reached
            raise Skip(jump)

    def loop(s, x):
        (a, c, inc), b = x[1], x[2]
        if a and a[0] in ("decl", "expr"):
            s.st(a)
        n = a[1] if a and a[0] == "decl" else a[1][1][1] if a and a[0] == "expr" and a[1][0] == "=" and a[1][1][0] == "v" else None; i0 = s.v.get(n) if n else U; hi = U
        if c[0] == "b" and c[1] in ("<", "<=") and c[2] == ("v", n):
            hi = s.ev(c[3]); hi = hi + (c[1] == "<=") if isinstance(hi, int) else U
        step = inc[0] == "=" and inc[2] == ("b", "+", ("v", n), ("n", 1))
        if not (isinstance(i0, int) and isinstance(hi, int) and step):
            s.once(b, n); return
        R = range(i0, hi) if hi - i0 <= 1 or not touches(b) and hi - i0 <= 1100 else s.h.reps(i0, hi) if hi - i0 <= 1100 else []
        if hi - i0 > 1100:
            s.v[n] = U; s.once(b, n); return
        for i in R:
            s.v[n] = i
            try:
                s.st(b)
            except Jump as j:
                j.leave("break", "continue")
                if "break" in j.kinds:
                    break
        s.v[n] = hi

    def once(s, b, n):
        """A loop whose range is not known: the body may run any number of times."""
        for _ in range(2):
            try:
                s.fork([b, None])
            except Jump as j:
                j.leave("break", "continue")
            if n:
                s.v[n] = U

    def switch(s, x):
        c = s.ev(x[1]); L = x[2]
        if isinstance(c, Unknown):
            starts = [i for i, (l, _) in enumerate(L) if l and (i == 0 or not L[i - 1][0])]; hasd = any(l == ("default",) for l, _ in L)
        else:
            m, unk = [], False
            for i, (l, _) in enumerate(L):
                if l and l[0] == "case":
                    r = s.eq(c, s.ev(l[1]))
                    if r is True:
                        m = [i]; break
                    unk = unk or isinstance(r, Unknown)
            if m or not unk:
                m = m or [i for i, (l, _) in enumerate(L) if l == ("default",)]; starts, hasd = m[:1], True
            else:
                starts = [i for i, (l, _) in enumerate(L) if l and (i == 0 or not L[i - 1][0])]; hasd = any(l == ("default",) for l, _ in L)
        if len(starts) == 1 and hasd:
            s.arm(L, starts[0])
        elif starts:
            s.fork2([lambda i=i: s.arm(L, i) for i in starts] + ([] if hasd else [lambda: None]))

    def arm(s, L, i):
        try:
            for l, y in L[i:]:
                s.st(y)
        except Jump as j:
            j.leave("break")

    def eq(s, a, b):
        if isinstance(a, Unknown) or isinstance(b, Unknown):
            return U
        if isinstance(a, str) and isinstance(b, str):
            return a == b
        return a == b if isinstance(a, (int, float)) and isinstance(b, (int, float)) else U

    def fork2(s, fs):
        o = s.st; it = iter(fs); F = {}
        B = [("thunk", f) for f in fs]
        def st(x):
            return x[1]() if x is not None and x[0] == "thunk" else o(x)
        s.st = st
        try:
            s.fork(B)
        finally:
            del s.st


def touches(b, memo={}):
    """Whether a loop body creates tensors (then equal layers are visited once)."""
    k = id(b)
    if k not in memo:
        memo[k] = (b, _has(b))
    return memo[k][1]


def _has(e):
    if isinstance(e, (tuple, list)):
        if len(e) > 1 and e[0] == "c" and isinstance(e[1], str) and "create_tensor" in e[1]:
            return True
        return any(_has(x) for x in e)
    return False


def show(e):
    k = e[0]
    return str(e[1]) if k in ("n", "s", "v") else f"{show(e[2])} {e[1]} {show(e[3])}" if k == "b" else f"{e[1]}(...)" if k == "c" else f"{e[1]}{show(e[2])}" if k == "u" else k


# ---------------------------------------------------------------- programs
class Programs:
    """The loading code of every release (data/loader_source.json.gz)."""
    def __init__(s, path=f"{ROOT}/data/loader_source.json.gz"):
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        s.pool, s.archs, s.states, s.release_state, s.commit_state = d["pool"], d["archs"], d["states"], d["release_state"], d["commit_state"]; s.memo = {}; s.fields = {}

    def key(s, st, arch):
        S = s.states[st]; return (json.dumps(S["common"], sort_keys=True), S["arch"].get(arch))

    def struct(s, src):
        """Types and defaults of the hyperparameter fields."""
        if src not in s.fields:
            t, d = {}, {}; x = re.sub(r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", lambda m: m.group(0) if len(m.group(0)) < 40 and ";" not in m.group(0) else ";", src[1:-1])
            for m in re.finditer(r"(?:^|;|\})\s*(?:const\s+)?(?:enum\s+)?([\w:]+(?:<[^;=]*>)?)\s+([\w, ]+?)\s*(?:=\s*([^;]+?)|\{([^;{}]*)\})?\s*(?=;)", x):
                ty = m.group(1); a = ty.startswith("std::array"); b = re.search(r"<\s*([\w:]+)", ty).group(1) if a else ty
                for n in m.group(2).split(","):
                    n = "hparams." + n.strip(); t[n] = TYPES.get(b)
                    if a:
                        d[n] = Arr
                    elif m.group(3):
                        try:
                            v = m.group(3).strip(); e = P(tokens(v)).expr()
                            d[n] = e[1] if e[0] in ("n", "s") else "@" + e[1].split("::")[-1] if e[0] == "v" and re.match(r"(LLM_|LLAMA_)", e[1].split("::")[-1]) else -e[2][1] if e[0] == "u" and e[1] == "-" and e[2][0] == "n" else U
                        except (Bad, IndexError, TypeError):
                            pass
            s.fields[src] = t, {k: v for k, v in d.items() if v is not U}, {m.group(1): [q[2] for q in params(tokens(m.group(2)))] for m in re.finditer(r"\b(\w+)\s*\(([^()]*=[^()]*)\)", src)}
        return s.fields[src]

    def program(s, st, arch):
        k = s.key(st, arch)
        if k not in s.memo:
            C = s.states[st]["common"]; i = s.states[st]["arch"].get(arch)
            if i is None:
                s.memo[k] = None; return None
            A = s.archs[i]; T_ = lambda j: s.pool[j]; const = json.loads(T_(C["const"])); num = {n: int(v, 0) for n, v in const.items() if re.fullmatch(r"\d+|0x[0-9a-fA-F]+", v)}; ty, df, ad = s.struct(T_(C["field"])) if T_(C["field"]) else ({}, {}, {})
            fn = {n: function(T_(j)) for n, j in C["fn"].items()}
            meth = {**inline_methods(T_(C["field"]) or ""), **json.loads(T_(C["meth"]))}
            s.memo[k] = dict(enum=A["enum"], main=[fn[n] for n in ("hparams", "vocab", "tensors") if n in fn], order=[n for n in ("hparams", "vocab", "tensors") if n in fn], hole={h: body(T_(j)) for h, j in A["hole"].items()}, cls={n: body(T_(j)) for n, j in A["cls"].items()},
                             funcs={n: v for n, v in fn.items() if n not in ("hparams", "vocab", "tensors")}, meth=meth, const=num, kv=json.loads(T_(C["kv"])), names=json.loads(T_(A["names"])), known=A["known"], types=ty, defaults=df, argdef={**ad, **{n[5:]: [q[2] for q in params(tokens(v))] for n, v in const.items() if n.startswith("ARGS ")}},
                             locals=body(const["LLAMA_LOAD_LOCALS"]) if "LLAMA_LOAD_LOCALS" in const else None)
        return s.memo[k]


@functools.lru_cache(None)
def inline_methods(src):
    """Methods that older releases define inside the struct of the hyperparameters: {name: definition}."""
    out = {}
    for m in re.finditer(r"\b(?:u?int\d+_t|int|bool|float|size_t)\s+(\w+)\s*\([^(){}]*\)\s*const\s*\{", src):
        d, i = 1, m.end()
        while d and i < len(src):
            d += {"{": 1, "}": -1}.get(src[i], 0); i += 1
        out[m.group(1)] = src[m.start():i]
    return out


def leaves(e, out):
    """Every identifier and string in a piece of code, with the parts of member names."""
    if isinstance(e, (tuple, list)):
        for x in e:
            leaves(x, out)
    elif isinstance(e, str):
        out.add(e); out.update(re.split(r"\.|::", e))


def signature(p):
    """Programs with one signature behave the same: what a program never names (keys, constants, fields and helpers of other architectures) is left out."""
    n = set(); core = (p["order"], p["main"], sorted(p["hole"].items()), sorted(p["cls"].items()), p["locals"], p["enum"], p["known"], [k in p["const"] for k in ("CHECKS_ALL_DIMS", "LAST_ARG_OPTIONAL")]); leaves(core[:-1], n); used = set()
    while True:                                                           # helpers and methods, followed
        new = {k for k in list(p["funcs"]) + list(p["meth"]) if k in n and k not in used}
        if not new:
            break
        used |= new
        for k in new:
            if k in p["funcs"]:
                leaves(p["funcs"][k], n)
            if k in p["meth"]:
                leaves(function(p["meth"][k]), n)
    d = lambda x, f=lambda k: k: sorted((k, repr(v)) for k, v in x.items() if f(k) in n)
    return hashlib.sha256(repr((core, [(k, p["funcs"].get(k), p["meth"].get(k), p["argdef"].get(k)) for k in sorted(used)], d(p["const"]), d(p["kv"], lambda k: "LLM_KV_" + k), d(p["names"], lambda k: "LLM_TENSOR_" + k),
                                d(p["types"], lambda k: k[8:]), d(p["defaults"], lambda k: k[8:]))).encode()).hexdigest()


class Env(dict):
    """Variables; remembers the names written since the last fork."""
    __slots__ = ("log",)
    def __init__(s, x=()): dict.__init__(s, x); s.log = set()
    def __setitem__(s, k, v): s.log.add(k); dict.__setitem__(s, k, v)
    def __delitem__(s, k): s.log.add(k); dict.__delitem__(s, k)
    def pop(s, k, *d): s.log.add(k); return dict.pop(s, k, *d)
    def update(s, x): s.log.update(x); dict.update(s, x)


def refusal(prog, h, debug=False):
    """None if the release may load the file, else (kind, detail)."""
    if prog is None:
        return None
    I = Interp(prog, h)
    for name, (pr, b) in zip(prog["order"], prog["main"]):
        I.v = Env({k: v for k, v in I.v.items() if "." in k and not k.startswith(("layer.", "__layer.")) or k == "arch"}); I.alias = {}
        try:
            I.st(b)
        except Refuse as r:
            return r.kind, r.text
        except Jump:
            pass
    return I if debug else None
