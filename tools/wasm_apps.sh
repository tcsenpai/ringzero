#!/bin/sh
# M5b + M8: build or fetch the wasm32-wasip1 programs for /bin into $1 (default build/wasm), and CPython's standard
# library into $1/lib. Needs rustup's wasm32-wasip1 target (rustup target add wasm32-wasip1), curl, unzip, tar and
# sha256sum. Each step is skipped when its output exists. Every download is pinned by version and SHA-256.
#   rztest.wasm     tools/wasm/rztest (our WASI checks)
#   gspanel.wasm    tools/wasm/gspanel (T76b: a GraphicServer client, draws a panel through /dev/gs)
#   gsclock.wasm    tools/wasm/gsclock (T76c: a GraphicServer app tab through /dev/gs/new, a clock)
#   coreutils.wasm  uutils coreutils, multicall (`coreutils ls /`), feature feat_wasm, from crates.io (--locked)
#   rg.wasm         ripgrep, from crates.io
#   qjs.wasm        QuickJS-ng, the official prebuilt qjs-wasi.wasm from its GitHub release
#   jq.wasm         jaq (a jq clone in Rust), from crates.io, without its mimalloc feature (C, not for WASI)
#   kibi.wasm       kibi (a kilo-like editor in Rust, opens /dev/tty), from crates.io
#   sqlite3.wasm    the SQLite shell from the amalgamation, built with wasi-sdk
#   lua.wasm        Lua, built with wasi-sdk; setjmp/longjmp via Binaryen's Asyncify (tools/wasm/c)
#   python3.wasm    CPython, the wasm32-wasip1 release build from brettcannon/cpython-wasi-build (a CPython
#                   core developer's builds, the ones the CPython docs point to), its stdlib in lib/python3.15
# T186: licenses/<app>/LICENSE next to them, for /usr/share/licenses/<app> (lua: the MIT notice at the end of lua.h);
# T197: the same for coreutils, ripgrep, kibi, jaq, quickjs, python, sqlite
set -eu
OUT=${1:-build/wasm}
J=${J:-12} # build threads
COREUTILS=0.13.0
RIPGREP=15.2.0
QJS=v0.18.0
QJS_SHA=2c218412cb8b17e46ee91bea7556ec38f5b9b6bd6312fddd3ceeed14aa71eaaa
JAQ=3.2.0
KIBI=0.3.2 # 0.3.3 needs rustc 1.93
WASI_SDK=34
WASI_SDK_SHA=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4
BINARYEN=133
BINARYEN_SHA=2dc9c7813f5375db93d96ead4b78222fcc3e2677bbb832297af4797782a37489
SQLITE=3540100 # 3.54.1
SQLITE_SHA=0a9c8e34352dad46006aa82836d5383bff9dc6bc9ce5a60553c05aa30e6ad1f9
LUA=5.4.8
LUA_SHA=4f18ddae154e793e46eeab727c59ef1c0c0c2b744e7b94219710d76f530629ae
PY=3.15.2
PY_SDK=33
PY_SHA=b8a63559c56760bbdc310dedb74fd69d10bcbafae26b705bea0ad353ad256888
mkdir -p "$OUT/dl"
OUT=$(cd "$OUT" && pwd)
DL=$OUT/dl
C=$(pwd)/tools/wasm/c
T=wasm32-wasip1
export CARGO_PROFILE_RELEASE_STRIP=true CARGO_PROFILE_RELEASE_DEBUG=false  # no debug info: smaller modules

# fetch URL SHA256: into $DL, checked (a mismatch deletes the file and stops)
fetch() {
    f=$DL/$(basename "$1")
    if [ ! -e "$f" ]; then curl -fsSL -o "$f.part" "$1" && mv "$f.part" "$f"; fi
    echo "$2  $f" | sha256sum -c --quiet - || { rm -f "$f"; echo "checksum mismatch: $1"; exit 1; }
}
crate() { # crate NAME VERSION [cargo flags...]: cargo install into $OUT/root
    n=$1 v=$2
    shift 2
    cargo install -q -j "$J" --locked --target $T --root "$OUT/root" "$@" "$n@$v"
}

# our own program: rebuilt when its source is newer (a kept rztest.wasm missed the T55 checks)
[ -e "$OUT/rztest.wasm" ] && [ -z "$(find tools/wasm/rztest -type f -newer "$OUT/rztest.wasm" -not -path '*/target/*')" ] || {
    cargo build -q --release --target $T --manifest-path tools/wasm/rztest/Cargo.toml --target-dir "$OUT/target"
    cp "$OUT/target/$T/release/rztest.wasm" "$OUT/"
}
[ -e "$OUT/gspanel.wasm" ] && [ -z "$(find tools/wasm/gspanel -type f -newer "$OUT/gspanel.wasm" -not -path '*/target/*')" ] || {
    cargo build -q --release --target $T --manifest-path tools/wasm/gspanel/Cargo.toml --target-dir "$OUT/target"
    cp "$OUT/target/$T/release/gspanel.wasm" "$OUT/"
}
[ -e "$OUT/gsclock.wasm" ] && [ -z "$(find tools/wasm/gsclock -type f -newer "$OUT/gsclock.wasm" -not -path '*/target/*')" ] || {
    cargo build -q --release --target $T --manifest-path tools/wasm/gsclock/Cargo.toml --target-dir "$OUT/target"
    cp "$OUT/target/$T/release/gsclock.wasm" "$OUT/"
}
[ -e "$OUT/coreutils.wasm" ] || { crate coreutils $COREUTILS --no-default-features --features feat_wasm; cp "$OUT/root/bin/coreutils.wasm" "$OUT/"; }
[ -e "$OUT/rg.wasm" ] || { crate ripgrep $RIPGREP; cp "$OUT/root/bin/rg.wasm" "$OUT/"; }
[ -e "$OUT/qjs.wasm" ] || { fetch https://github.com/quickjs-ng/quickjs/releases/download/$QJS/qjs-wasi.wasm $QJS_SHA; cp "$DL/qjs-wasi.wasm" "$OUT/qjs.wasm"; }
[ -e "$OUT/jq.wasm" ] || { crate jaq $JAQ --no-default-features; cp "$OUT/root/bin/jaq.wasm" "$OUT/jq.wasm"; }
[ -e "$OUT/kibi.wasm" ] || { crate kibi $KIBI; cp "$OUT/root/bin/kibi.wasm" "$OUT/"; }

# C programs: wasi-sdk (clang + wasi-libc)
SDK=$DL/wasi-sdk-$WASI_SDK.0-x86_64-linux
cc_init() {
    [ -d "$SDK" ] || { fetch https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-$WASI_SDK/wasi-sdk-$WASI_SDK.0-x86_64-linux.tar.gz $WASI_SDK_SHA
        tar xzf "$SDK.tar.gz" -C "$DL"; }
    CC="$SDK/bin/clang --target=$T --sysroot=$SDK/share/wasi-sysroot -O2 -Wno-deprecated-declarations"
}
[ -e "$OUT/sqlite3.wasm" ] || {
    cc_init
    fetch https://www.sqlite.org/2026/sqlite-amalgamation-$SQLITE.zip $SQLITE_SHA
    rm -rf "$DL/sqlite-amalgamation-$SQLITE" && unzip -q -o "$DL/sqlite-amalgamation-$SQLITE.zip" -d "$DL"
    s=$DL/sqlite-amalgamation-$SQLITE
    # no threads, no extensions (no dlopen); WAL needs shared memory: the shell falls back to the rollback journal
    $CC -DSQLITE_THREADSAFE=0 -DSQLITE_OMIT_LOAD_EXTENSION -D_WASI_EMULATED_MMAN -D_WASI_EMULATED_GETPID \
        -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS "$s/shell.c" "$s/sqlite3.c" "$C/nosys.c" \
        -lwasi-emulated-mman -lwasi-emulated-getpid -lwasi-emulated-signal -lwasi-emulated-process-clocks \
        -Wl,--strip-all -o "$OUT/sqlite3.wasm"
}
[ -e "$OUT/lua.wasm" ] || {
    cc_init
    fetch https://www.lua.org/ftp/lua-$LUA.tar.gz $LUA_SHA
    B=$DL/binaryen-version_$BINARYEN
    [ -d "$B" ] || { fetch https://github.com/WebAssembly/binaryen/releases/download/version_$BINARYEN/binaryen-version_$BINARYEN-x86_64-linux.tar.gz $BINARYEN_SHA
        tar xzf "$B-x86_64-linux.tar.gz" -C "$DL"; }
    rm -rf "$DL/lua-$LUA" && tar xzf "$DL/lua-$LUA.tar.gz" -C "$DL"
    o=$DL/lua-obj && rm -rf "$o" && mkdir -p "$o"
    # tools/wasm/c/setjmp.h shadows wasi-libc's; lua.c's main becomes rz_main, called by rzsjlj.c's main
    F="-I$C -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS -DL_tmpnam=32"
    for f in "$DL/lua-$LUA"/src/*.c; do
        n=$(basename "$f" .c)
        case $n in luac) ;; lua) $CC $F -Dmain=rz_main -c "$f" -o "$o/$n.o" ;; *) $CC $F -c "$f" -o "$o/$n.o" ;; esac
    done
    $CC -I"$C" -c "$C/rzsjlj.c" -o "$o/rzsjlj.o" && $CC -c "$C/nosys.c" -o "$o/nosys.o"
    $CC "$o"/*.o -lwasi-emulated-signal -lwasi-emulated-process-clocks -Wl,-z,stack-size=4194304 -o "$o/lua-plain.wasm"
    # every function that can reach setjmp/longjmp gets Asyncify's unwind/rewind code. --asyncify before -O2: an
    # -O2 first may inline rz_setjmp into its caller, and then a longjmp traps (unreachable)
    "$B/bin/wasm-opt" --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals \
        --asyncify -O2 --strip-debug "$o/lua-plain.wasm" -o "$OUT/lua.wasm"
}
[ -e "$OUT/licenses/lua/LICENSE" ] || {
    fetch https://www.lua.org/ftp/lua-$LUA.tar.gz $LUA_SHA
    mkdir -p "$OUT/licenses/lua"
    tar xzf "$DL/lua-$LUA.tar.gz" -O lua-$LUA/src/lua.h | sed -n '/^\* Copyright (C)/,/^\*\*\*\*/{/^\*\*\*\*/d;s/^\* \{0,1\}//;p}' >"$OUT/licenses/lua/LICENSE"
    grep -q 'Permission is hereby granted' "$OUT/licenses/lua/LICENSE" || { rm -f "$OUT/licenses/lua/LICENSE"; echo "no license in lua.h"; exit 1; }
}
# T197: the other third-party apps' licenses, each file pinned by SHA-256 (crates: the published .crate archive)
lic_crate() { # lic_crate DIR NAME VERSION SHA FILE...: FILEs from the crate archive into licenses/DIR
    d=$1 n=$2 v=$3 s=$4
    shift 4
    [ -e "$OUT/licenses/$d/$1" ] && return
    fetch https://static.crates.io/crates/$n/$n-$v.crate $s
    mkdir -p "$OUT/licenses/$d"
    for f; do tar xzf "$DL/$n-$v.crate" -O "$n-$v/$f" >"$OUT/licenses/$d/$f"; done
}
lic_file() { # lic_file DIR URL SHA: one license file into licenses/DIR, under the URL's file name, checked
    l=$OUT/licenses/$1/$(basename "$2")
    [ -e "$l" ] && return
    mkdir -p "$OUT/licenses/$1" && curl -fsSL -o "$l.part" "$2"
    echo "$3  $l.part" | sha256sum -c --quiet - || { rm -f "$l.part"; echo "checksum mismatch: $2"; exit 1; }
    mv "$l.part" "$l"
}
lic_crate coreutils coreutils $COREUTILS 0c36f1cd46a6a46d40ccfa4fdcabd0beb3097c5abc1c4357d4bbb5a92bb6224e LICENSE
lic_crate ripgrep ripgrep $RIPGREP a30750b6d0743bfdd2656ebbaf4555aa278c43144b84bc389bcbfa399485ec71 COPYING LICENSE-MIT UNLICENSE
lic_crate kibi kibi $KIBI 4b7f415385230d5e391d86d8107f147bee7ec15048ab899c523ccea75b95b3ba LICENSE-MIT LICENSE-APACHE
# the jaq crate ships no license file: the repository's, at the release tag
lic_file jaq https://raw.githubusercontent.com/01mf02/jaq/v$JAQ/LICENSE-MIT 23f18e03dc49df91622fe2a76176497404e46ced8a715d9d2b67a7446571cca3
lic_file quickjs https://raw.githubusercontent.com/quickjs-ng/quickjs/$QJS/LICENSE 96f73f9d2a16c21a36b418f06073be26e7d6d5e7c1bc99756b21a4f2c74ef171
lic_file python https://raw.githubusercontent.com/python/cpython/v$PY/LICENSE b0e25a78cffb43f4d92de8b61ccfa1f1f98ecbc22330b54b5251e7b6ba010231
# SQLite is public domain: the blessing from sqlite3.h stands in for a license
[ -e "$OUT/licenses/sqlite/LICENSE" ] || {
    fetch https://www.sqlite.org/2026/sqlite-amalgamation-$SQLITE.zip $SQLITE_SHA
    mkdir -p "$OUT/licenses/sqlite"
    unzip -p "$DL/sqlite-amalgamation-$SQLITE.zip" sqlite-amalgamation-$SQLITE/sqlite3.h \
        | sed -n '/The author disclaims copyright/,/May you share freely/{s/^\*\* \{0,4\}//;p;/May you share freely/q}' >"$OUT/licenses/sqlite/LICENSE"
    grep -q 'May you share freely' "$OUT/licenses/sqlite/LICENSE" || { rm -f "$OUT/licenses/sqlite/LICENSE"; echo "no blessing in sqlite3.h"; exit 1; }
}
[ -e "$OUT/python3.wasm" ] || {
    fetch https://github.com/brettcannon/cpython-wasi-build/releases/download/v$PY/python-$PY-wasi_sdk-$PY_SDK.zip $PY_SHA
    p=$DL/python-$PY && rm -rf "$p" && mkdir -p "$p" && unzip -q -o "$DL/python-$PY-wasi_sdk-$PY_SDK.zip" -d "$p"
    rm -rf "$OUT/lib" && mkdir -p "$OUT/lib" && cp -r "$p/lib/python3.15" "$OUT/lib/"
    cp "$p/python.wasm" "$OUT/python3.wasm"
}
ls -l "$OUT"/*.wasm
