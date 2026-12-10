#!/bin/sh
# T184: a C compiler for ringzero. XCC's wcc (github.com/tyfkda/xcc, MIT; a preprocessor, C compiler and linker in
# one program that writes wasm32-wasip1 modules, with its own small libc) built as a WASI program, cc.wasm, by wcc
# itself. Fetched at a pinned commit, nothing of it is kept in this repository but ringzero's changes:
#   tools/xcc/wcc.patch   the compiler: backward gotos, gotos to a label at a case or in a switch's body, a dispatch
#                         loop for state machines (bison parsers), setjmp with a longjmp after its `if' (T194)
#   tools/xcc/libc.patch  XCC's libc: a size-class malloc, buffered I/O, F34's fixes (T189); errno, stat times,
#                         printf flags and precision, strtol base 0, limits (T194)
#   tools/xcc/libc/       new libc files (T194): a POSIX layer on WASI (dirent, pwd, time, getopt, *at, ...) and
#                         headers; with musl 1.2.5's regex, fnmatch, tsearch and wide character classes (MIT),
#                         fetched at a pinned checksum, tools/xcc/musl.patch for one goto wcc cannot compile
# Needs git, cc, make, curl and llvm-ar.
#   tools/xcc.sh [OUT]   (default build/xcc): OUT/src the XCC checkout, OUT/root the disk content:
#     bin/cc.wasm                     the compiler: `!run cc -o /hello.wasm /hello.c`
#     usr/include/                    XCC's headers (cc.wasm looks in /usr/include)
#     usr/lib/wcrt0.a, usr/lib/wlibc.a  XCC's start code and libc, built by wcc (cc.wasm links them from /usr/lib)
#     usr/share/licenses/xcc/LICENSE  XCC's MIT license, shipped with the binaries
# `make xcc` copies OUT/root onto the data disk.
set -eu
XCC_REPO=https://github.com/tyfkda/xcc.git
XCC_COMMIT=761375d2841ec3648dd3d53dd6a3b9a2f9e2eb55 # 2026-11-28, wcc 0.1.13
P=$(cd "$(dirname "$0")" && pwd)/xcc
MUSL=1.2.5
MUSL_SHA=a9a118bbe84d8764da0ea0d28b3ab3fae8477fc7e4085d90102b8596fc7c75e4
OUT=${1:-build/xcc}
J=${J:-12}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
S=$OUT/src
[ -d "$S/.git" ] || git clone -q "$XCC_REPO" "$S"
[ "$(git -C "$S" rev-parse HEAD)" = "$XCC_COMMIT" ] || { git -C "$S" fetch -q origin && git -C "$S" checkout -q "$XCC_COMMIT"; }
# T189: the pinned tree, clean, plus ringzero's changes (above); a clean build, so no object or archive member
# from another libc survives
git -C "$S" reset -q --hard "$XCC_COMMIT" && git -C "$S" clean -qfdx
git -C "$S" apply "$P/wcc.patch" "$P/libc.patch"
cp -R "$P/libc/." "$S/"
D=$OUT/dl && mkdir -p "$D"
[ -e "$D/musl-$MUSL.tar.gz" ] || curl -fsSL -o "$D/musl-$MUSL.tar.gz" "https://musl.libc.org/releases/musl-$MUSL.tar.gz"
echo "$MUSL_SHA  $D/musl-$MUSL.tar.gz" | sha256sum -c --quiet -
rm -rf "$D/musl-$MUSL" && tar xzf "$D/musl-$MUSL.tar.gz" -C "$D"
M=$D/musl-$MUSL/src
for f in regex/regcomp.c regex/regexec.c regex/regerror.c regex/tre-mem.c regex/tre.h regex/fnmatch.c \
         search/tsearch.c search/tfind.c search/tdelete.c search/twalk.c search/tdestroy.c search/tsearch.h \
         ctype/iswalnum.c ctype/iswalpha.c ctype/iswblank.c ctype/iswcntrl.c ctype/iswctype.c ctype/iswdigit.c \
         ctype/iswgraph.c ctype/iswlower.c ctype/iswprint.c ctype/iswpunct.c ctype/iswspace.c ctype/iswupper.c \
         ctype/iswxdigit.c ctype/towctrans.c ctype/wcwidth.c ctype/wcswidth.c ctype/alpha.h ctype/punct.h \
         ctype/casemap.h ctype/nonspacing.h ctype/wide.h; do
    { echo '#include "musl_compat.h"'; grep -v '#include <features.h>' "$M/$f"; } >"$S/libsrc/_wasm/musl/$(basename "$f")"
done
git -C "$S" apply "$P/musl.patch"
# wcc: the native compiler (cc), then wcc-libs (wlibc.a, wcrt0.a) and cc.wasm (wcc compiling wcc, "gen2")
make -C "$S" -j"$J" wcc >/dev/null
make -C "$S" -j"$J" wcc-gen2 >/dev/null
R=$OUT/root
rm -rf "$R" && mkdir -p "$R/bin" "$R/usr/lib" "$R/usr/share/licenses/xcc"
cp "$S/cc.wasm" "$R/bin/cc.wasm"
cp -r "$S/include" "$R/usr/include"
cp "$S/lib/wcrt0.a" "$S/lib/wlibc.a" "$R/usr/lib/"
cp "$S/LICENSE" "$R/usr/share/licenses/xcc/LICENSE"
mkdir -p "$R/usr/share/licenses/musl" && cp "$D/musl-$MUSL/COPYRIGHT" "$R/usr/share/licenses/musl/COPYRIGHT"
ls -l "$R/bin/cc.wasm" "$R/usr/lib"
