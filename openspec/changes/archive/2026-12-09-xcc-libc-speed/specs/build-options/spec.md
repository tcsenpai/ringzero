## MODIFIED Requirements

### Requirement: C compiler on the disk
`make xcc` SHALL refuse while a guest has the disk open, and otherwise reset XCC to the commit pinned in tools/xcc.sh, apply tools/xcc/libc.patch to its libc, build it from clean (wcc natively, then cc.wasm and XCC's libc with wcc) and copy cc.wasm to /bin, the headers to /usr/include, wcrt0.a and wlibc.a to /usr/lib and XCC's license to /usr/share/licenses/xcc, replacing same-name files and keeping every other file.
Source: Makefile target xcc; tools/xcc.sh; tools/xcc/libc.patch

#### Scenario: Guest running
- **WHEN** a guest has build/disk.img open
- **THEN** `make xcc` prints `refusing: a guest has build/disk.img open`

#### Scenario: Patched libc
- **WHEN** `make xcc` has run
- **THEN** XCC's tree in XCC_DIR/src differs from the pinned commit only by tools/xcc/libc.patch, and wlibc.a's malloc is the size-class allocator
