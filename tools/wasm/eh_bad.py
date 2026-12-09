#!/usr/bin/env python3
"""T185: malformed WASI modules with a tag section, for kernel/src/wasm_eh.rs (the lowering validates first).
eh_bad.py OUTDIR writes badcall.wasm (a call to function 99 inside a try), badrethrow.wasm (rethrow 5 in a catch)
and truncated.wasm (the code section cut short). Each must fail to load with an `exceptions:` error, no panic."""
import os, sys


def sec(i, b):
    return bytes([i, len(b)]) + b  # every section here is under 128 bytes


def module(body, cut=0):
    m = b"\0asm\1\0\0\0"
    m += sec(1, bytes([2, 0x60, 0, 0, 0x60, 1, 0x7F, 0]))  # types: () -> (), (i32) -> ()
    m += sec(3, bytes([1, 0]))  # one function of type 0
    m += sec(13, bytes([1, 0, 1]))  # one tag of type 1
    m += sec(7, bytes([1, 6]) + b"_start" + bytes([0, 0]))
    code = bytes([1, len(body) + 1, 0]) + body  # one body, no locals
    m += sec(10, code)
    return m[:len(m) - cut]


TRY, CATCH0, END, DROP = bytes([0x06, 0x40]), bytes([0x07, 0]), bytes([0x0B]), bytes([0x1A])
mods = {
    "badcall": module(TRY + bytes([0x10, 99]) + CATCH0 + DROP + END + END),
    "badrethrow": module(TRY + CATCH0 + DROP + bytes([0x09, 5]) + END + END),
    "truncated": module(TRY + bytes([0x10, 0]) + CATCH0 + DROP + END + END, cut=4),
}
out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
for n, b in mods.items():
    open(os.path.join(out, n + ".wasm"), "wb").write(b)
    print(n, len(b))
