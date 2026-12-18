#!/usr/bin/env python3
"""Minimal GGUF header dump (gguf-py cannot parse ggml type 142 = PQ2_0)."""
import struct, sys

def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

def rstr(f):
    (n,) = rd(f, "Q")
    return f.read(n).decode("utf-8", "replace")

SCAL = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

def rval(f, t):
    if t in SCAL:
        return rd(f, SCAL[t])[0]
    if t == 8:
        return rstr(f)
    if t == 9:
        (et,) = rd(f, "I"); (n,) = rd(f, "Q")
        if et in SCAL:
            return list(rd(f, f"{n}{SCAL[et]}"))
        return [rval(f, et) for _ in range(n)]
    raise ValueError(t)

def load(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    (ver,) = rd(f, "I"); (nt,) = rd(f, "Q"); (nkv,) = rd(f, "Q")
    kv = {}
    for _ in range(nkv):
        k = rstr(f); (t,) = rd(f, "I"); kv[k] = rval(f, t)
    tensors = []
    for _ in range(nt):
        name = rstr(f); (nd,) = rd(f, "I"); dims = rd(f, f"{nd}Q"); (ty,) = rd(f, "I"); (off,) = rd(f, "Q")
        tensors.append((name, dims, ty, off))
    align = kv.get("general.alignment", 32)
    base = (f.tell() + align - 1) // align * align
    return kv, tensors, base

if __name__ == "__main__":
    kv, tensors, base = load(sys.argv[1])
    for k, v in kv.items():
        if isinstance(v, list) and len(v) > 16:
            v = f"[{len(v)} items] {v[:8]}..."
        print(f"{k} = {v}")
    print("data base", base)
    for name, dims, ty, off in tensors:
        if name.startswith("blk.") and not name.startswith(("blk.0.", "blk.3.")):
            continue
        print(f"{name:40s} {str(dims):20s} type={ty} off={off}")
