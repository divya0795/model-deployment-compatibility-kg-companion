#!/usr/bin/env python3
"""Second reader: run one release's own configuration code, taken from the source history and not installed, on configuration files. Network off.
Usage: shadow.py SRC_DIR < directories   -> JSON {directory: [verdict, exception type, message, file:line, source line]}"""
import sys, os, types, json, traceback, warnings, contextlib, io
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TRANSFORMERS_VERBOSITY="critical", HF_HOME="/tmp/no-hf-home", USE_TF="0", USE_FLAX="0"); warnings.filterwarnings("ignore")
if len(sys.argv) > 1:
    src = os.path.realpath(sys.argv[1]); sys.path.insert(0, src + "/src")
    sys.modules["transformers.dependency_versions_check"] = m = types.ModuleType("dependency_versions_check"); m.dep_version_check = lambda *a, **k: None
sys.stdin, names = io.StringIO(""), sys.stdin.read().split()
import transformers, huggingface_hub
from transformers import AutoConfig
home = os.path.dirname(os.path.realpath(transformers.__file__))


def run(d):
    try:
        with contextlib.redirect_stdout(io.StringIO()): c = AutoConfig.from_pretrained(d)
        return ["loads", type(c).__name__]
    except BaseException as e:
        while e.__cause__ is not None and type(e).__name__.startswith("Strict"): e = e.__cause__
        tb = traceback.extract_tb(e.__traceback__); own = [x for x in tb if os.path.realpath(x.filename).startswith(home)]; l = (own or list(tb))[-1]
        return ["refuses", type(e).__name__, str(e)[:300], os.path.realpath(l.filename).replace(home + "/", "") + ":" + str(l.lineno), (l.line or "")[:140]]


out = {d: run(d) for d in names}
print(json.dumps(dict(version=transformers.__version__, hub=huggingface_hub.__version__, home=home, results=out)))
