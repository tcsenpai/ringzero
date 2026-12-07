#!/usr/bin/env python3
"""Rewrite a legacy ringzero .asmbin v4 (256-byte header, Q4_0 slot types 1 = Q8_0 / 2 = Q4_0, llama.cpp nibble order)
in place to the current v3 + flags2 HDR3_F2_EXT_QUANT form (slot types 0 = Q8_0 / 1 = Q4_0, upstream llm.asm nibble
order). Header, layer table and the nibble bytes of Q4_0 tensors only: a byte permutation, no requantization, scales untouched.
A v3 file that still carries the earlier marker (flags bit value 8) gets the header bit moved to flags2, nothing else.
An untied lm_head offset at the old ringzero header u64 216 moves to 112, where upstream llm.asm (13d1eb2) reads it.
Idempotent: a current v3 file is left alone. Restartable: Q4 layers repacked so far are counted in header u32 224 (reserved,
cleared at the end). `--selftest` builds synthetic files and checks them against the exporter's own packing."""
import os, struct, sys, tempfile
import numpy as np

OLD_FLAG_Q4_LAYERS, DESC_STRIDE = 8, 136
OFF_FLAGS, OFF_NLAYERS, OFF_LAYER_TABLE, OFF_FLAGS2, OFF_PROGRESS = 60, 16, 128, 168, 224
OFF_LM_HEAD, OFF_OLD_LM_HEAD = 112, 216
FLAG2_ATTN_OUT_GATE, FLAG2_EXT_QUANT = 1, 4


def slot_shapes(h: bytes, ltype: int) -> dict:
    """(rows, K) of the matrix slots 2..5, as export_weights.export_model_v3 writes them."""
    dim, hidden, _, n_heads, n_kv, hd = struct.unpack_from("<6I", h, 8)
    n_lk, n_lv, lk, lv = struct.unpack_from("<4I", h, 144)
    gate = struct.unpack_from("<I", h, 168)[0] & FLAG2_ATTN_OUT_GATE
    if ltype == 0:
        s2, k3 = n_heads * hd * (2 if gate else 1) + 2 * n_kv * hd, n_heads * hd
    else:
        s2, k3 = 2 * n_lk * lk + 2 * n_lv * lv, n_lv * lv
    return {2: (s2, dim), 3: (dim, k3), 4: (2 * hidden, dim), 5: (dim, hidden)}


def repack(buf: bytes, M: int, K: int) -> bytes:
    """Old nibble order (16-byte block b: byte j = element 32b+j low, 32b+16+j high) to upstream's (32-byte group g:
    byte j = element 64g+j low, 64g+32+j high). The K/32 fp16 scales after the nibbles of each row stay as they are."""
    assert K % 64 == 0, K
    a = np.frombuffer(buf, np.uint8).reshape(M, K // 2 + K // 16).copy()
    old = a[:, :K // 2].reshape(M, K // 32, 16)
    c = np.concatenate([old & 15, old >> 4], axis=2).reshape(M, K // 64, 2, 32)
    a[:, :K // 2] = (c[:, :, 0] | (c[:, :, 1] << 4)).reshape(M, K // 2)
    return a.tobytes()


def move_lm_head(h: bytearray) -> bool:
    """Old ringzero untied lm_head offset (u64 216) to upstream's u64 112. True if the header changed."""
    old, = struct.unpack_from("<Q", h, OFF_OLD_LM_HEAD)
    if not old:
        return False
    cur, = struct.unpack_from("<Q", h, OFF_LM_HEAD)
    assert cur in (0, old), f"lm_head offset at both 112 ({cur}) and 216 ({old})"
    struct.pack_into("<Q", h, OFF_LM_HEAD, old)
    struct.pack_into("<Q", h, OFF_OLD_LM_HEAD, 0)
    return True


def convert(path: str, _stop_after=None) -> str:
    with open(path, "r+b") as f:
        h = bytearray(f.read(256))
        assert h[:4] == b"ASML", "not an .asmbin"
        ver, = struct.unpack_from("<I", h, 4)
        if ver == 3:
            done = []
            flags, = struct.unpack_from("<I", h, OFF_FLAGS)
            if flags & OLD_FLAG_Q4_LAYERS:
                flags2, = struct.unpack_from("<I", h, OFF_FLAGS2)
                struct.pack_into("<I", h, OFF_FLAGS, flags & ~OLD_FLAG_Q4_LAYERS)
                struct.pack_into("<I", h, OFF_FLAGS2, flags2 | FLAG2_EXT_QUANT)
                done.append("v3 Q4 marker moved to flags2")
            if move_lm_head(h):
                done.append("lm_head offset moved 216 -> 112")
            if not done:
                return "already v3"
            f.seek(0); f.write(h)  # header only, one write
            return ", ".join(done)
        assert ver == 4, f"unsupported version {ver}"
        n, = struct.unpack_from("<I", h, OFF_NLAYERS)
        tab, = struct.unpack_from("<Q", h, OFF_LAYER_TABLE)
        done, = struct.unpack_from("<I", h, OFF_PROGRESS)
        f.seek(tab)
        descs = bytearray(f.read(n * DESC_STRIDE))
        any_q4 = False
        for i in range(n):
            ltype, old = struct.unpack_from("<II", descs, i * DESC_STRIDE)
            new = 0
            for slot in range(16):
                t = old >> (2 * slot) & 3
                assert t in (0, 1, 2), f"layer {i} slot {slot}: bad type {t}"
                if t == 2:
                    new |= 1 << (2 * slot)
                    any_q4 = True
                    if i >= done:
                        M, K = slot_shapes(h, ltype)[slot]
                        off, = struct.unpack_from("<Q", descs, i * DESC_STRIDE + 8 + 8 * slot)
                        f.seek(off)
                        buf = f.read(M * (K // 2 + K // 16))
                        f.seek(off); f.write(repack(buf, M, K))
            struct.pack_into("<I", descs, i * DESC_STRIDE + 4, new)
            if i >= done:  # layer i repacked: a rerun starts after it (the table and version still say v4)
                f.flush(); os.fsync(f.fileno())
                f.seek(OFF_PROGRESS); f.write(struct.pack("<I", i + 1)); f.flush(); os.fsync(f.fileno())
            if _stop_after is not None and i + 1 == _stop_after:
                return "interrupted"
        flags2, = struct.unpack_from("<I", h, OFF_FLAGS2)
        struct.pack_into("<I", h, OFF_FLAGS2, flags2 | (FLAG2_EXT_QUANT if any_q4 else 0))
        struct.pack_into("<I", h, 4, 3)
        struct.pack_into("<I", h, OFF_PROGRESS, 0)
        move_lm_head(h)
        f.seek(tab); f.write(descs)  # table first, header last: an interrupted run still reads as v4 and can be rerun
        f.flush(); os.fsync(f.fileno())
        f.seek(0); f.write(h)
    return f"v4 -> v3 ({'Q4_0, nibbles repacked' if any_q4 else 'Q8_0 only'})"


def selftest():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from export_weights import quantize_q4_0_blocks, quantize_matrix_q4_0_row_split

    def old_pack(w):  # the exporter before the upstream nibble order: llama.cpp block_q4_0 order
        M, K = w.shape
        q, d16 = quantize_q4_0_blocks(w)
        u = (q + np.int8(8)).astype(np.uint8)
        nib = (u[:, :, :16] | (u[:, :, 16:] << 4)).reshape(M, K // 2)
        return np.concatenate([nib, d16.astype("<f2").view(np.uint8).reshape(M, K // 16)], axis=1).tobytes()

    rng = np.random.default_rng(134)
    n, tab = 3, 256
    h = bytearray(256)
    h[:4] = b"ASML"
    struct.pack_into("<I", h, 4, 4)
    struct.pack_into("<6I", h, 8, 64, 128, n, 2, 1, 32)  # dim, hidden, layers, heads, kv heads, head_dim
    struct.pack_into("<4I", h, 144, 1, 2, 32, 32)  # DeltaNet K heads, V heads, key / value head dim
    struct.pack_into("<I", h, 168, FLAG2_ATTN_OUT_GATE)
    struct.pack_into("<I", h, OFF_FLAGS, 1 | 2 | 4); struct.pack_into("<Q", h, OFF_LAYER_TABLE, tab)
    struct.pack_into("<Q", h, 216, 12345)  # lm_head offset must survive
    # layer 0 full attention all Q4; layer 1 DeltaNet, attention Q8 + MLP Q4; layer 2 Q8 only
    layers = [(0, (2, 2, 2, 2)), (1, (1, 1, 2, 2)), (0, (1, 1, 1, 1))]
    src, exp, d_old, d_new = bytearray(), bytearray(), [], []
    pos = tab + n * DESC_STRIDE
    for ltype, types in layers:
        sh, offs = slot_shapes(h, ltype), [0] * 16
        for slot, t in zip((2, 3, 4, 5), types):
            pos = (pos + 63) & -64
            M, K = sh[slot]
            if t == 2:
                w = rng.standard_normal((M, K)).astype(np.float32)
                a, b = old_pack(w), quantize_matrix_q4_0_row_split(w)
            else:
                a = b = rng.integers(0, 256, M * (K + K // 16), np.uint8).tobytes()
            src += b"\0" * (pos - len(src) - 256 - n * DESC_STRIDE) + a
            exp += b"\0" * (pos - len(exp) - 256 - n * DESC_STRIDE) + b
            offs[slot] = pos
            pos += len(a)
        qo = sum(t << (2 * s) for s, t in zip((2, 3, 4, 5), types))
        qn = sum((t == 2) << (2 * s) for s, t in zip((2, 3, 4, 5), types))
        d_old.append(struct.pack("<II16Q", ltype, qo, *offs)); d_new.append(struct.pack("<II16Q", ltype, qn, *offs))
    h3 = bytearray(h)
    struct.pack_into("<Q", h3, OFF_OLD_LM_HEAD, 0); struct.pack_into("<Q", h3, OFF_LM_HEAD, 12345)
    struct.pack_into("<I", h3, 4, 3); struct.pack_into("<I", h3, OFF_FLAGS2, FLAG2_ATTN_OUT_GATE | FLAG2_EXT_QUANT)
    v4 = bytes(h) + b"".join(d_old) + bytes(src)
    v3 = bytes(h3) + b"".join(d_new) + bytes(exp)
    assert v4 != v3
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "x.asmbin")
        open(p, "wb").write(v4)
        assert convert(p) == "v4 -> v3 (Q4_0, nibbles repacked)"
        assert open(p, "rb").read() == v3, "converted v4 != fresh export bytes"
        assert convert(p) == "already v3" and open(p, "rb").read() == v3
        # interrupted after layer 0, then rerun: layer 0 must not be repacked twice
        open(p, "wb").write(v4)
        assert convert(p, _stop_after=1) == "interrupted"
        assert struct.unpack_from("<I", open(p, "rb").read(), OFF_PROGRESS)[0] == 1
        assert convert(p).startswith("v4 -> v3 (Q4_0") and open(p, "rb").read() == v3, "restart broke the repack"
        # Q8-only v4 file: no Q4 flag, nothing repacked
        d2 = b"".join(struct.pack("<II", 0, 1 << 4) + b"\0" * (DESC_STRIDE - 8) for _ in range(n))
        open(p, "wb").write(bytes(h) + d2)
        assert convert(p) == "v4 -> v3 (Q8_0 only)"
        assert struct.unpack_from("<I", open(p, "rb").read(), OFF_FLAGS)[0] == 7
        assert struct.unpack_from("<I", open(p, "rb").read(), OFF_FLAGS2)[0] == FLAG2_ATTN_OUT_GATE
        # v3 with the earlier marker (flags 8, flags2 without EXT_QUANT): header bit moves, rest untouched; rerun is a no-op
        old3 = bytearray(v3)
        struct.pack_into("<I", old3, OFF_FLAGS, 1 | 2 | 4 | OLD_FLAG_Q4_LAYERS); struct.pack_into("<I", old3, OFF_FLAGS2, FLAG2_ATTN_OUT_GATE)
        open(p, "wb").write(old3)
        assert convert(p) == "v3 Q4 marker moved to flags2" and open(p, "rb").read() == v3
        assert convert(p) == "already v3" and open(p, "rb").read() == v3
        # v3 with the lm_head at the old offset 216 (untied 4B/9B before upstream 13d1eb2): header only, rerun is a no-op
        old3 = bytearray(v3)
        struct.pack_into("<Q", old3, OFF_LM_HEAD, 0); struct.pack_into("<Q", old3, OFF_OLD_LM_HEAD, 12345)
        open(p, "wb").write(old3)
        assert convert(p) == "lm_head offset moved 216 -> 112" and open(p, "rb").read() == v3
        assert convert(p) == "already v3" and open(p, "rb").read() == v3
        # both old markers at once
        struct.pack_into("<I", old3, OFF_FLAGS, 1 | 2 | 4 | OLD_FLAG_Q4_LAYERS); struct.pack_into("<I", old3, OFF_FLAGS2, FLAG2_ATTN_OUT_GATE)
        open(p, "wb").write(old3)
        assert convert(p) == "v3 Q4 marker moved to flags2, lm_head offset moved 216 -> 112" and open(p, "rb").read() == v3
        # tied v3 (2B): nothing at 112 or 216, file untouched
        tied = bytearray(v3); struct.pack_into("<Q", tied, OFF_LM_HEAD, 0)
        open(p, "wb").write(tied)
        assert convert(p) == "already v3" and open(p, "rb").read() == tied
        # offsets at both places that disagree: refused, file untouched
        bad = bytearray(v3); struct.pack_into("<Q", bad, OFF_OLD_LM_HEAD, 999)
        open(p, "wb").write(bad)
        try:
            convert(p); raise SystemExit("conflicting lm_head offsets accepted")
        except AssertionError:
            pass
        assert open(p, "rb").read() == bad
    print("asmbin_v4_to_v3 selftest: OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        assert len(sys.argv) > 1, "usage: asmbin_v4_to_v3.py FILE.asmbin... | --selftest"
        for a in sys.argv[1:]:
            print(a, convert(a))
