#!/bin/sh
# T194: suckless sbase (git.suckless.org/sbase, MIT), the POSIX tools, built by XCC's wcc (make xcc first: it uses
# the native wcc and the wasm libc of XCC_DIR) for /bin. Nothing of sbase is kept in this repository: it is fetched
# at a pinned commit. Only the tools uutils coreutils (/bin/coreutils.wasm) does not have are installed, one wasm
# file each, so a bare name runs them as it runs any /bin program (docs/research/SBASE.md has the list and why).
#   tools/sbase.sh [OUT] [XCC_DIR]   (defaults build/sbase, build/xcc): OUT/root/bin/NAME.wasm and
#     OUT/root/usr/share/licenses/sbase/LICENSE. Needs git, bison, llvm-ar. `make sbase` copies OUT/root onto the disk.
set -eu
SBASE_REPO=https://git.suckless.org/sbase
SBASE_COMMIT=c546c3a5724c81cee9a11d816a38ccdf17472129 # 2026-05-25
P=$(cd "$(dirname "$0")" && pwd)/sbase-patches
OUT=${1:-build/sbase}
XCC=$(cd "${2:-build/xcc}" && pwd)
W=$XCC/src/wcc
# the tools coreutils lacks; the others (ls, sort, wc, ...) stay uutils' (GNU options and output). Left out: the
# ones WASI preview 1 cannot do (processes: xargs, nohup, setsid, time, kill, nice, renice, cron; owners and links
# on FAT: chown, chgrp, chroot, ln, link, mkfifo, mknod; sockets: tftp; syslog: logger; flock; bc runs dc as a
# child process), getconf, and which (it looks for PATH/NAME, and /bin holds NAME.wasm)
TOOLS=${TOOLS:-"cal cmp cols dc ed find grep hostname sed sponge strings tar uudecode uuencode"}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
S=$OUT/src
[ -d "$S/.git" ] || git clone -q "$SBASE_REPO" "$S"
[ "$(git -C "$S" rev-parse HEAD)" = "$SBASE_COMMIT" ] || { git -C "$S" fetch -q origin && git -C "$S" checkout -q "$SBASE_COMMIT"; }
git -C "$S" reset -q --hard "$SBASE_COMMIT" && git -C "$S" clean -qfdx
# tools/sbase-patches: what wcc still cannot compile (a goto from outside a switch into one of its cases: bc, ed)
for p in "$P"/*.patch; do git -C "$S" apply "$p"; done
cd "$S"
bison -y -o bc.c bc.y
CPP='-DPREFIX="/usr" -D_DEFAULT_SOURCE -D_XOPEN_SOURCE=700 -D_FILE_OFFSET_BITS=64'
O=$OUT/obj && rm -rf "$O" && mkdir -p "$O"
for f in libutf/*.c libutil/*.c; do
    "$W" $CPP -I. -c -o "$O/$(echo "$f" | tr / _ | sed 's/\.c$//').o" "$f"
done
llvm-ar rc "$O/libsbase.a" "$O"/*.o  # an archive: each tool links only the functions it uses
R=$OUT/root
rm -rf "$R" && mkdir -p "$R/bin" "$R/usr/share/licenses/sbase"
for t in $TOOLS; do
    "$W" $CPP -I. -o "$R/bin/$t.wasm" "$t.c" "$O/libsbase.a"
done
cp LICENSE "$R/usr/share/licenses/sbase/LICENSE"
ls -l "$R/bin"
