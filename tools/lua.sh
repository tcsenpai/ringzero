#!/bin/sh
# T185: Lua 5.4 sources to build ON ringzero with cc.wasm (XCC's wcc, make xcc). Nothing of Lua is kept in this
# repository: the release and its test suite are fetched at a pinned version and checked, then patched for wcc:
#   tools/lua/lua-5.4.8-wcc.patch  wcc only compiles a goto that jumps forward out of the statements before its
#                                  label: Lua's other gotos become loops, calls and fall-throughs (ldo.c, lvm.c,
#                                  lstrlib.c), and luaconf.h uses Lua's own '%a' formatter (wcc's printf has none)
#   tools/lua/rz/                  what Lua needs and XCC's libc lacks: locale.h, signal.h, the rest of stdio.h and
#                                  time.h, system(), a working pow() and LLONG_MIN (rz.c, and headers with
#                                  #include_next); the O(1) malloc moved to XCC's libc (T189, tools/xcc/libc.patch)
#   tools/lua/check.lua, repl.txt  a self-checking script and REPL input for the result
#   tools/lua.sh [OUT]  (default build/lua): OUT/root/usr/src/lua (src, rz, tests, o for the objects), and
#   OUT/cmds.txt, the ringzero commands that build /usr/src/lua/lua.wasm: one `!run cc -c` per file, then the link.
# `make lua-src` copies OUT/root onto the data disk. docs/research/XCC.md, section Lua.
set -eu
LUA=5.4.8
LUA_SHA=4f18ddae154e793e46eeab727c59ef1c0c0c2b744e7b94219710d76f530629ae
TESTS_SHA=9581d5a7c39ffbf29b8ccde2709083c380f7bbddbd968dcb15712d2f2e33f4e5
OUT=${1:-build/lua}
P=$(pwd)/tools/lua
mkdir -p "$OUT/dl"
OUT=$(cd "$OUT" && pwd)
fetch() { # fetch URL SHA256 into $OUT/dl, checked
    f=$OUT/dl/$(basename "$1")
    [ -e "$f" ] || { curl -fsSL -o "$f.part" "$1" && mv "$f.part" "$f"; }
    echo "$2  $f" | sha256sum -c --quiet - || { rm -f "$f"; echo "checksum mismatch: $1"; exit 1; }
}
fetch https://www.lua.org/ftp/lua-$LUA.tar.gz $LUA_SHA
fetch https://www.lua.org/tests/lua-$LUA-tests.tar.gz $TESTS_SHA
W=$OUT/work && rm -rf "$W" && mkdir -p "$W"
tar xzf "$OUT/dl/lua-$LUA.tar.gz" -C "$W"
tar xzf "$OUT/dl/lua-$LUA-tests.tar.gz" -C "$W"
patch -s -d "$W" -p1 <"$P/lua-$LUA-wcc.patch"
R=$OUT/root/usr/src/lua
rm -rf "$OUT/root" && mkdir -p "$R/src" "$R/rz" "$R/tests" "$R/o"
cp "$W/lua-$LUA"/src/*.c "$W/lua-$LUA"/src/*.h "$R/src/"
cp "$P"/rz/* "$R/rz/"
cp "$W/lua-$LUA-tests"/*.lua "$R/tests/"
cp "$P/check.lua" "$P/repl.txt" "$R/"
echo "Lua $LUA (www.lua.org, MIT license: see src/lua.h), patched for XCC's wcc by tools/lua.sh" >"$R/README"
# the build on ringzero (relative paths: '.' is '/' there, and the link line stays short)
C=$OUT/cmds.txt
: >"$C"
objs=
for f in "$R"/src/*.c "$R"/rz/rz.c; do
    n=$(basename "$f" .c)
    [ "$n" = luac ] && continue
    d=$(basename "$(dirname "$f")")
    echo "!run cc -Iusr/src/lua/rz -O2 -c -o usr/src/lua/o/$n.o usr/src/lua/$d/$n.c" >>"$C"
    objs="$objs usr/src/lua/o/$n.o"
done
# 1 MiB of C stack: wcc's default is 8 KiB, too small for Lua's recursion (cstack.lua, errors.lua)
echo "!run cc --stack-size=1048576 -o usr/src/lua/lua.wasm$objs" >>"$C"
wc -l "$C"
