#!/bin/bash
# T190: precompile WASI programs for the kernel's Wasmtime (tools/wtc) and write the list the kernel pins:
# OUT/NAME.cwasm and OUT/manifest.txt, one line `NAME WASM_SHA256 CWASM_SHA256` per program. The kernel build reads
# the manifest (RINGZERO_CWASM), the disk gets the .cwasm files in /var/lib/ringzero/cwasm (make wasm-apps, make xcc).
# A .cwasm is rebuilt when its .wasm or wtc is newer. Usage: tools/cwasm.sh OUT WASM...
set -euo pipefail
OUT=$1; shift
mkdir -p "$OUT"
cargo build -q --release --manifest-path tools/wtc/Cargo.toml
WTC=tools/wtc/target/release/wtc
rm -f "$OUT"/*.cwasm.tmp
for w in "$@"; do
    n=$(basename "$w" .wasm)
    c="$OUT/$n.cwasm"
    if [ ! -e "$c" ] || [ "$w" -nt "$c" ] || [ "$WTC" -nt "$c" ]; then
        "$WTC" "$w" "$c.tmp" >&2 && mv "$c.tmp" "$c"
    fi
    echo "$n $(sha256sum < "$w" | cut -d' ' -f1) $(sha256sum < "$c" | cut -d' ' -f1)"
done | sort > "$OUT/manifest.txt.tmp"
mv "$OUT/manifest.txt.tmp" "$OUT/manifest.txt"
echo "cwasm: $(wc -l < "$OUT/manifest.txt") pinned modules in $OUT/manifest.txt"
