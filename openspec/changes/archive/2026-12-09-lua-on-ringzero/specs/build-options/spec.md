## ADDED Requirements

### Requirement: Lua sources on the disk
`make lua-src` SHALL refuse while a guest has the disk open, and otherwise fetch Lua and its test suite at the version and sha256 pinned in tools/lua.sh, apply tools/lua/lua-5.4.8-wcc.patch, and copy the sources, tools/lua/rz, the test files, check.lua and repl.txt to /usr/src/lua on the disk, and write the ringzero build commands to LUA_DIR/cmds.txt.
Source: Makefile target lua-src; tools/lua.sh

#### Scenario: Guest running
- **WHEN** a guest has build/disk.img open
- **THEN** `make lua-src` prints `refusing: a guest has build/disk.img open`
