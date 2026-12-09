#!/bin/sh
# T184: a C compiler for ringzero. XCC's wcc (github.com/tyfkda/xcc, MIT; a preprocessor, C compiler and linker in
# one program that writes wasm32-wasip1 modules, with its own small libc) built as a WASI program, cc.wasm, by wcc
# itself. Fetched at a pinned commit, nothing of it is kept in this repository but ringzero's libc changes
# (tools/xcc/libc.patch). Needs git, cc, make and llvm-ar.
#   tools/xcc.sh [OUT]   (default build/xcc): OUT/src the XCC checkout, OUT/root the disk content:
#     bin/cc.wasm                     the compiler: `!run cc -o /hello.wasm /hello.c`
#     usr/include/                    XCC's headers (cc.wasm looks in /usr/include)
#     usr/lib/wcrt0.a, usr/lib/wlibc.a  XCC's start code and libc, built by wcc (cc.wasm links them from /usr/lib)
#     usr/share/licenses/xcc/LICENSE  XCC's MIT license, shipped with the binaries
# `make xcc` copies OUT/root onto the data disk.
set -eu
XCC_REPO=https://github.com/tyfkda/xcc.git
XCC_COMMIT=761375d2841ec3648dd3d53dd6a3b9a2f9e2eb55 # 2026-11-28, wcc 0.1.13
PATCH=$(cd "$(dirname "$0")" && pwd)/xcc/libc.patch
OUT=${1:-build/xcc}
J=${J:-12}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
S=$OUT/src
[ -d "$S/.git" ] || git clone -q "$XCC_REPO" "$S"
[ "$(git -C "$S" rev-parse HEAD)" = "$XCC_COMMIT" ] || { git -C "$S" fetch -q origin && git -C "$S" checkout -q "$XCC_COMMIT"; }
# T189: the pinned tree, clean, plus ringzero's libc changes (tools/xcc/libc.patch: a size-class malloc, buffered
# reads and writes, F34's fixes); a clean build, so no object or archive member from another libc survives
git -C "$S" reset -q --hard "$XCC_COMMIT" && git -C "$S" clean -qfdx
git -C "$S" apply "$PATCH"
# wcc: the native compiler (cc), then wcc-libs (wlibc.a, wcrt0.a) and cc.wasm (wcc compiling wcc, "gen2")
make -C "$S" -j"$J" wcc >/dev/null
make -C "$S" -j"$J" wcc-gen2 >/dev/null
R=$OUT/root
rm -rf "$R" && mkdir -p "$R/bin" "$R/usr/lib" "$R/usr/share/licenses/xcc"
cp "$S/cc.wasm" "$R/bin/cc.wasm"
cp -r "$S/include" "$R/usr/include"
cp "$S/lib/wcrt0.a" "$S/lib/wlibc.a" "$R/usr/lib/"
cp "$S/LICENSE" "$R/usr/share/licenses/xcc/LICENSE"
ls -l "$R/bin/cc.wasm" "$R/usr/lib"
