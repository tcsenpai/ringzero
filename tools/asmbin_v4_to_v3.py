#!/usr/bin/env python3
"""Rewrite a legacy ringzero .asmbin v4 (256-byte header, Q4_0 slot types 1 = Q8_0 / 2 = Q4_0) in place to the current
v3 + HDR_FLAG_Q4_LAYERS form (slot types 0 = Q8_0 / 1 = Q4_0). Header and layer-table bytes only: no tensor byte moves, no
requantization. Idempotent: a v3 file is left alone. `--selftest` builds a synthetic file and checks the round trip."""
import os, struct, sys, tempfile

FLAG_Q4_LAYERS, DESC_STRIDE = 8, 136
OFF_FLAGS, OFF_NLAYERS, OFF_LAYER_TABLE = 60, 16, 128


def convert(path: str) -> str:
    with open(path, "r+b") as f:
        h = bytearray(f.read(256))
        assert h[:4] == b"ASML", "not an .asmbin"
        ver, = struct.unpack_from("<I", h, 4)
        if ver == 3:
            return "already v3"
        assert ver == 4, f"unsupported version {ver}"
        n, = struct.unpack_from("<I", h, OFF_NLAYERS)
        tab, = struct.unpack_from("<Q", h, OFF_LAYER_TABLE)
        f.seek(tab)
        descs = bytearray(f.read(n * DESC_STRIDE))
        any_q4 = False
        for i in range(n):
            old, = struct.unpack_from("<I", descs, i * DESC_STRIDE + 4)
            new = 0
            for slot in range(16):
                t = old >> (2 * slot) & 3
                assert t in (0, 1, 2), f"layer {i} slot {slot}: bad type {t}"
                if t == 2:
                    new |= 1 << (2 * slot)
                    any_q4 = True
            struct.pack_into("<I", descs, i * DESC_STRIDE + 4, new)
        flags, = struct.unpack_from("<I", h, OFF_FLAGS)
        struct.pack_into("<I", h, OFF_FLAGS, flags | (FLAG_Q4_LAYERS if any_q4 else 0))
        struct.pack_into("<I", h, 4, 3)
        f.seek(tab); f.write(descs)  # table first, header last: an interrupted run still reads as v4 and can be rerun
        f.seek(0); f.write(h)
    return f"v4 -> v3 ({'Q4_0' if any_q4 else 'Q8_0 only'})"


def selftest():
    n, tab = 3, 256
    h = bytearray(256)
    h[:4] = b"ASML"
    struct.pack_into("<I", h, 4, 4); struct.pack_into("<I", h, OFF_NLAYERS, n)
    struct.pack_into("<I", h, OFF_FLAGS, 1 | 2 | 4); struct.pack_into("<Q", h, OFF_LAYER_TABLE, tab)
    struct.pack_into("<Q", h, 216, 12345)  # lm_head offset must survive
    old = [(1 << 4) | (1 << 6) | (2 << 8) | (2 << 10), (1 << 4) | (1 << 6) | (1 << 8) | (1 << 10), 0]
    d = b"".join(struct.pack("<II", 0, q) + b"\xAB" * (DESC_STRIDE - 8) for q in old)
    body = os.urandom(512)
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "x.asmbin")
        open(p, "wb").write(bytes(h) + d + body)
        assert convert(p).startswith("v4 -> v3 (Q4_0)")
        b = open(p, "rb").read()
        assert struct.unpack_from("<I", b, 4)[0] == 3 and struct.unpack_from("<I", b, OFF_FLAGS)[0] == 1 | 2 | 4 | FLAG_Q4_LAYERS
        assert struct.unpack_from("<Q", b, 216)[0] == 12345 and b[-512:] == body
        got = [struct.unpack_from("<I", b, tab + i * DESC_STRIDE + 4)[0] for i in range(n)]
        assert got == [(1 << 8) | (1 << 10), 0, 0], got
        assert b[tab + 8:tab + DESC_STRIDE] == b"\xAB" * (DESC_STRIDE - 8)
        assert convert(p) == "already v3"
        # Q8-only v4 file: no Q4 flag
        h2 = bytearray(h); d2 = b"".join(struct.pack("<II", 0, 1 << 4) + b"\0" * (DESC_STRIDE - 8) for _ in range(n))
        open(p, "wb").write(bytes(h2) + d2)
        assert convert(p) == "v4 -> v3 (Q8_0 only)"
        assert struct.unpack_from("<I", open(p, "rb").read(), OFF_FLAGS)[0] == 7
    print("asmbin_v4_to_v3 selftest: OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        assert len(sys.argv) > 1, "usage: asmbin_v4_to_v3.py FILE.asmbin... | --selftest"
        for a in sys.argv[1:]:
            print(a, convert(a))
