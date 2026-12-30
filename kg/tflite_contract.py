#!/usr/bin/env python3
"""Study E: the contract of TensorFlow Lite. Accepted (operator, version) pairs of the built-in resolver in every final TensorFlow release that has
kernels/register.cc, read from that file alone, and the hand-kept table of the newest release (the answer to compare with).
-> data/tflite_contract.json"""
import concurrent.futures as cf, json, os, re, subprocess, urllib.request
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); RAW = "https://raw.githubusercontent.com/tensorflow/tensorflow"
PATHS = ["tensorflow/lite/core/kernels/register.cc", "tensorflow/lite/kernels/register.cc", "tensorflow/contrib/lite/kernels/register.cc"]
TABLE = "tensorflow/compiler/mlir/lite/tools/versioning/runtime_version.cc"


def get(tag, p):
    try:
        return urllib.request.urlopen(f"{RAW}/{tag}/{p}", timeout=60).read().decode()
    except urllib.error.HTTPError:
        return None


def pairs(src):
    s = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", src, flags=re.S)); out = {}
    for m in re.finditer(r"AddBuiltin\(\s*(?:tflite::)?BuiltinOperator_(\w+)\s*,\s*[\w:]+\([^()]*\)\s*(?:,\s*(\d+)\s*)?(?:,\s*(\d+)\s*)?\)", s):
        a = int(m[2] or 1); b = int(m[3] or a); out.setdefault(m[1], set()).update(range(a, b + 1))
    n = len(re.findall(r"\bAddBuiltin\(\s*(?:tflite::)?BuiltinOperator_", s))
    return out, n, len(re.findall(r"BuiltinOperator_", s))


def main():
    tags = {}
    for l in subprocess.run(["git", "ls-remote", "--tags", "https://github.com/tensorflow/tensorflow", "v*"], capture_output=True, text=True).stdout.splitlines():
        m = re.search(r"refs/tags/v(\d+)\.(\d+)\.(\d+)$", l)
        if m:
            k = (int(m[1]), int(m[2])); tags[k] = min(tags.get(k, 99), int(m[3]))
    ks = sorted(k for k in tags if k >= (1, 0)); name = lambda k: f"v{k[0]}.{k[1]}.{tags[k]}"

    def one(k):
        for p in PATHS:
            s = get(name(k), p)
            if s and "AddBuiltin(" in s:
                return k, p, s
        return k, None, None
    rel = []
    with cf.ThreadPoolExecutor(8) as ex:
        for k, p, s in ex.map(one, ks):
            if s:
                q, n, _ = pairs(s)
                rel.append(dict(release=f"{k[0]}.{k[1]}", tag=name(k), path=p, calls=n, operators=len(q), accepts={o: sorted(v) for o, v in sorted(q.items())}))
                print(name(k), n, "calls,", len(q), "operators,", sum(map(len, q.values())), "pairs", flush=True)
    t = get(rel[-1]["tag"], TABLE); t = re.sub(r"//[^\n]*", "", t)
    listed = [[a, int(b), c.strip('"')] for a, b, c in re.findall(r"\{\{\s*BuiltinOperator_(\w+)\s*,\s*(\d+)\s*\}\s*,\s*(\"[^\"]*\"|\w+)\s*\}", t)]
    json.dump(dict(releases=rel, table=dict(tag=rel[-1]["tag"], path=TABLE, entries=listed)), open(f"{ROOT}/data/tflite_contract.json", "w"), separators=(",", ":"))
    print(len(listed), "table entries")


if __name__ == "__main__":
    main()
