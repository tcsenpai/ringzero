## MODIFIED Requirements

### Requirement: WASI file sandbox
The system SHALL give every WASI run the preopened directory `/` as fd 3 and the same directory as `.`, the working directory, as fd 4, SHALL resolve paths relative to a directory fd, SHALL refuse absolute paths and any `..` that climbs above `/` with ENOTCAPABLE (76), and SHALL log a `sandbox: ... climbs above the preopened /, refused` warning for the latter.
Source: kernel/src/wasm.rs PREOPENS, resolve, fd_prestat_get, fd_prestat_dir_name, run

#### Scenario: escape attempt
- **WHEN** a program opens `../../etc/passwd` from fd 3
- **THEN** path_open returns 76 and nothing is opened

#### Scenario: a relative path with XCC's libc
- **WHEN** the user types `!run cc -o t/hello.wasm t/hello.c`
- **THEN** cc.wasm finds `t/hello.c` through the `.` preopen and writes `/t/hello.wasm`

## ADDED Requirements

### Requirement: Unlink of an open file
When a program unlinks a file that one of its fds has open, the system SHALL remove the name at once for the program's lookups (open and stat return ENOENT, creating the name returns EEXIST) and SHALL keep the data readable and writable through the open fds until the last of them closes or the run ends, then delete the file.
Source: kernel/src/wasm.rs unlinked, is_open, gone, close, closed, path_op, run

#### Scenario: tmpfile
- **WHEN** a program calls tmpfile() (create /tmp/tmpXXXXXX, unlink it, write, seek to 0, read)
- **THEN** it reads back what it wrote, and after the run /tmp has no tmpXXXXXX file

### Requirement: C compiler
The data disk prepared by `make xcc` SHALL hold XCC's wcc as `/bin/cc.wasm`, its headers in `/usr/include`, its start code and libc in `/usr/lib` and its license in `/usr/share/licenses/xcc`, so that `!run cc -o OUT.wasm FILE.c` builds a WASI program that `!run OUT.wasm` runs.
Source: tools/xcc.sh; Makefile target xcc; kernel/src/wasm.rs program

#### Scenario: hello world
- **WHEN** the user types `!run cc -o /t/hello.wasm /t/hello.c` and then `!run /t/hello.wasm a b`
- **THEN** both runs end with `exit 0` and the program prints its greeting
