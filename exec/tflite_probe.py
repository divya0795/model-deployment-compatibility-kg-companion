#!/usr/bin/env python3
"""Study E3: does a released TensorFlow Lite interpreter accept one operator version? Loads a model file whose only content is one operator code.
Usage (one process per release): tflite_probe.py UNPACKED_WHEEL PAIRS.json OUT.json     PAIRS = [[name, builtin code, version], ...]
UNPACKED_WHEEL holds the interpreter wrapper and its shared libraries from the release's macOS arm64 wheel; needs numpy and flatbuffers."""
import glob, importlib.machinery, importlib.util, json, os, sys
import flatbuffers


def model(code, version):
    b = flatbuffers.Builder(256)
    b.StartVector(4, 0, 4); empty = b.EndVector()
    b.StartObject(1); buf = b.EndObject()
    b.StartVector(4, 1, 4); b.PrependUOffsetTRelative(buf); bufs = b.EndVector()
    b.StartObject(4); b.PrependInt8Slot(0, min(code, 127), 0); b.PrependInt32Slot(2, version, 1); b.PrependInt32Slot(3, code, 0); oc = b.EndObject()
    b.StartVector(4, 1, 4); b.PrependUOffsetTRelative(oc); ocs = b.EndVector()
    b.StartObject(5)
    for s in range(4):
        b.PrependUOffsetTRelativeSlot(s, empty, 0)
    sg = b.EndObject()
    b.StartVector(4, 1, 4); b.PrependUOffsetTRelative(sg); sgs = b.EndVector()
    b.StartObject(8); b.PrependUint32Slot(0, 3, 0); b.PrependUOffsetTRelativeSlot(1, ocs, 0); b.PrependUOffsetTRelativeSlot(2, sgs, 0); b.PrependUOffsetTRelativeSlot(4, bufs, 0)
    b.Finish(b.EndObject(), file_identifier=b"TFL3")
    return bytes(b.Output())


def load(root):
    so = [p for p in glob.glob(f"{root}/tensorflow/lite/python/**/_pywrap_tensorflow_interpreter_wrapper.so", recursive=True)]
    err = None
    for p in sorted(so, key=len, reverse=True):
        try:
            n = "_pywrap_tensorflow_interpreter_wrapper"; l = importlib.machinery.ExtensionFileLoader(n, p)
            m = importlib.util.module_from_spec(importlib.util.spec_from_file_location(n, p, loader=l)); l.exec_module(m); return m
        except ImportError as e:
            err = e
    raise err


if __name__ == "__main__":
    root, pairs, out = sys.argv[1:]; m = load(root); f = m.CreateWrapperFromBuffer

    def tryload(data):
        for args in ((data, 1, [], False, False, 0, False), (data, 1, [], False, False), (data, 1, [], False), (data, 1, [])):
            try:
                f(*args); return None
            except TypeError as e:
                last = e
            except (ValueError, RuntimeError) as e:
                return str(e)[:300]
        raise last
    res = [[n, v, tryload(model(c, v))] for n, c, v in json.load(open(pairs))]
    json.dump(res, open(out, "w")); print(root.split("/")[-1], len(res), sum(r[2] is None for r in res), "accepted;", {(r[2] or "")[:60] for r in res if r[2]})
