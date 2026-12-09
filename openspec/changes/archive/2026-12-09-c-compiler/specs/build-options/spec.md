## ADDED Requirements

### Requirement: C compiler on the disk
`make xcc` SHALL refuse while a guest has the disk open, and otherwise build XCC at the commit pinned in tools/xcc.sh (wcc natively, then cc.wasm and XCC's libc with wcc) and copy cc.wasm to /bin, the headers to /usr/include, wcrt0.a and wlibc.a to /usr/lib and XCC's license to /usr/share/licenses/xcc, replacing same-name files and keeping every other file.
Source: Makefile target xcc; tools/xcc.sh

#### Scenario: Guest running
- **WHEN** a guest has build/disk.img open
- **THEN** `make xcc` prints `refusing: a guest has build/disk.img open`
