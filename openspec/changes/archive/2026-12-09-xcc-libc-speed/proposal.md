## Why
T189, stage 0 of docs/research/WASM_SPEED.md: a compile by cc.wasm spent 92% of its time in XCC's K&R malloc and
free (a node CPU profile of lvm.c), the cost the Lua build had already shown (T185). cc.wasm and every program
built with it link the same libc, so the fix belongs in the libc, not in each program. Follow-up F34 listed libc
bugs that fail Lua's official tests (strtod, printf %.99f, ungetc).

## What Changes
- `tools/xcc.sh` resets the pinned XCC tree, applies tools/xcc/libc.patch and builds from clean: a size-class
  malloc, free and realloc; calloc checks for overflow; brk reports a failed memory.grow; fgetc reads from the
  stream buffer; fopen's buffers are 4 KiB (were 256 and 128 bytes); regular files are fully buffered (not flushed at each newline); fread returns a character
  pushed back by ungetc; strtod needs a hex digit after `0x` and digits after a hex `p`; printf `%f` writes
  numbers of 1e18 and above in full.
- tools/lua/rz/rz.c drops its own allocator (now in the libc).

## Impact
- tools/xcc.sh, tools/xcc/libc.patch (new), tools/lua/rz/rz.c, tools/lua.sh (comment). No kernel change.
- Specs: build-options (C compiler on the disk), programs (C compiler). Docs: INFO.md, CHANGELOG.md,
  docs/research/XCC.md, docs/research/WASM_SPEED.md.
