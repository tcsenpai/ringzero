# T194: sbase built by XCC, and what XCC needed for it

Goal: make the C compiler (XCC's wcc, `cc` on ringzero, T184) useful for real C programs, using suckless sbase
(git.suckless.org/sbase, MIT, commit `c546c3a5724c81cee9a11d816a38ccdf17472129`, 2026-05-25) as the test: every
gap sbase hit was fixed in XCC (compiler or libc), not worked around in sbase, with two exceptions below.

## What ships

`tools/sbase.sh` (`make sbase`, after `make xcc`; `make beta` runs it) builds, one `/bin/NAME.wasm` each, the sbase
tools uutils coreutils (`/bin/coreutils.wasm`) does not have:

`cal cmp cols dc ed find grep hostname sed sponge strings tar uudecode uuencode` (15)

A bare name runs `/bin/NAME.wasm` first and only then coreutils (kernel/src/wasm.rs `program`), so there is no
clash: every tool both have stays coreutils' (`ls`, `sort`, `wc`, ...: GNU options and output, what the models
expect). Size: 0.75 MB of wasm, 5.3 MB of `.cwasm` (Wasmtime, pinned like the other apps). License:
`/usr/share/licenses/sbase/LICENSE`; musl's in `/usr/share/licenses/musl/COPYRIGHT` (in XCC's libc, below).

Left out, with the reason:

| Tools | Why |
|---|---|
| xargs, env (with a command), nohup, setsid, time, kill, nice, renice, cron, bc | processes: WASI preview 1 has no fork or exec (bc runs dc as a child) |
| chown, chgrp, chroot, ln, link, mkfifo, mknod, flock | FAT has no owners, links or special files |
| tftp, logger | sockets, syslog |
| getconf | `confstr` and the `_CS_` names |
| which | looks for `PATH/NAME`; /bin holds `NAME.wasm` |
| the other 60 that build | coreutils has them |

All 77 tools that make sense build (`TOOLS=... tools/sbase.sh` builds any list); only the 15 are installed.

## XCC: the compiler (tools/xcc/wcc.patch)

wcc only compiled a goto that jumps forward out of the statements before its label. Real C (sbase, musl, bison,
Lua) uses more:

| Goto | Now |
|---|---|
| backward (`again: ... goto again;`) | the statements from the label to the last such goto are a wasm `loop` |
| to a label at a case (`case 2: two:`) or after a case in a switch's body, from before it in the switch | the label gets a block of the switch's dispatch, like a case |
| a function whose labels are all in its body, with backward gotos to two or more (a state machine: bison's `yyparse`) | a dispatch loop: the body split at its labels, a `br_table` on a hidden variable, a goto sets it and branches back |
| into a block from outside it (`goto` into a loop body or into a switch from before it) | still an error, now with that message ("goto into a block ... not supported") instead of an assertion crash |

setjmp: wcc wrapped only the `if` around `setjmp` in the try block, so a longjmp from a later statement of the same
function (ed and dc: `if (!setjmp(env)) init(); edit();`) was an uncaught exception. The statements after the `if`
now move into the try block too.

Two sbase files are patched (`tools/sbase-patches`) for the one goto still unsupported: a goto from outside a switch
into one of its cases (`bc.y`, `ed.c`, 4 lines each).

## XCC: the libc (tools/xcc/libc.patch, tools/xcc/libc/)

New, on WASI preview 1 (`libsrc/_wasm/posix`), with the headers:

| Area | What |
|---|---|
| directories | `opendir`, `fdopendir`, `readdir`, `rewinddir`, `closedir`, `dirfd` (`fd_readdir`) |
| `*at` | `fstatat`, `openat`, `unlinkat`, `mkdirat`, `faccessat`, `renameat`, `utimensat`, `futimens`, `fchownat` (a real directory fd is passed to WASI as is) |
| files | `access`, `readlink`, `ftruncate`, `truncate`, `fsync`, `utime(s)`, `umask`, `realpath`, `mkdtemp`, `creat`, `isatty` (`fd_fdstat_get`) |
| users | `getpwuid`/`getpwnam`/`getgrgid`/`getgrnam` from /etc/passwd and /etc/group (root, uid 0, as /etc/passwd says), `getuid` and friends, `getlogin`, `uname` and `gethostname` from /etc/os-release and /etc/hostname |
| time | `struct tm`, `gmtime(_r)`, `localtime(_r)`, `mktime`, `timegm`, `strftime` (with ISO weeks), `strptime`, `asctime`, `ctime`, `clock`, `nanosleep`, `sleep`, `usleep` (`poll_oneoff`), `gettimeofday`; UTC only (ringzero has no time zones) |
| text | `regcomp`/`regexec` (POSIX BRE and ERE, back references, classes, UTF-8), `fnmatch`, `tsearch`, `iswalpha` and the other wide classes, `towupper`, `wcwidth`: musl 1.2.5 (MIT), fetched at a pinned checksum; UTF-8 `mbtowc`, `mbrtowc`, `wcrtomb`, `mbstowcs`, ...; `setlocale` (C.UTF-8) |
| other | `getopt`, `setenv`/`unsetenv`/`putenv`, `sysconf`, `pathconf`, `strsep`, `strlcpy`, `memmem`, `strcasestr`, `strsignal`, `strtoimax`, `getdelim`, `dprintf`, `div`, `random`, `ferror`/`clearerr` (a real error flag), `freopen`, `setvbuf`, `tmpnam` |
| processes | `fork`, `exec*`, `pipe`, `dup2`, `popen`, `waitpid`, `system` exist and fail (ENOSYS, ECHILD, "no shell"); signal handlers are recorded, a WASI program gets no signals |

T185's Lua layer (`tools/lua/rz`: locale, signals, time, `pow`, `LLONG_MIN`) moved into the libc; Lua builds without
it (`check.lua`: 20 ok).

Fixed in what XCC had:

| Bug | Effect |
|---|---|
| every failed open/stat/mkdir/unlink/rmdir set ENOENT; rename set a negative errno | "mkdir: x: No such file or directory" for an existing x; now the WASI error, mapped |
| `stat` left the times at 0 and the mode without permission bits | `ls -l`, `find -newer`, `tar` dates; now the times, and 0644/0755 |
| `S_ISFIFO` used an undefined `S_IFFIFO` | |
| an absolute path outside a preopen was tried against it; the preopen's own path and `./` failed | `stat("/tmp")` with a `/tmp` preopen, `chdir(".")` (tar) |
| `INT_MIN`, `LONG_MIN`, `INT32_MIN`, `INT64_MIN`, `LLONG_MIN` were literals that do not fit their type | `(double)LLONG_MIN` was positive |
| `int8_t` was `char`; no `int_leastN_t`, `int_fastN_t`, `INTn_C` | bison's parsers |
| printf: no ' ' flag, no `h`, `hh`, `j`, `t`; a negative `*` width; `%.0s` printed the whole string; `%.2d` cut digits; the sign before space padding; no precision or `#` for `%x %o` | sbase printf printed `(null)` and shifted arguments |
| `strtol` and friends with base 0 divided by zero; base 16 did not skip `0x` | |
| `fputs("")` returned EOF | sed exited 1 ("fputs: Success") on an empty line |
| `pow` of a zero or negative base was nan | (T185's `rz_pow`) |

`tools/xcc/tests/posix_test.c`: 46 checks of the above (each failed or did not compile before), self-checking.

## Tests

| Test | Result |
|---|---|
| XCC's own suite (`make test-wcc`) with all changes | 64 groups OK, 0 NG (as before) |
| posix_test, by the native wcc and by `cc.wasm` (gen2, which is wcc built by itself with the new libc) | 46/46 both |
| sbase's own tests (tests/*.sh, all 77 tools built, run under Node.js with `tools/wasirun.js`) | 46 of the 51 that apply pass (3 are bc's); the 5 failures: 4 ed tests use `r !cmd`/`w !cmd` (a shell), touch -t is read as local time (ringzero is UTC) |
| `tools/sbase_check.py`: 43 commands of the 15 shipped tools (grep, sed, find, ed scripts, tar c/t, cal, cmp, dc, strings, sponge, uuencode, cols) | host: every output checked by hand; ringzero: 42 of 43 the same exit status and output (below) |

## ringzero

The shell's `!run` (and the agent's `run_wasm`) take `< FILE` as stdin, and nothing else: no `|` and no `>`
between programs. Tools that read stdin work with a file; pipelines do not exist.

On ringzero (4B ISO, `tools/sbase_check.py score`): 42 of the 43 commands give the host's exit status and output. The
one difference is a file system one: `find DIR -size -1` lists the directories, because FAT reports a directory's
size as 0 (ext4: 4096). In the same boot, the on-disk `cc` compiled posix_test.c and the result passed 46/46; `hostname`
printed `ringzero`.

## The shipped 4B and the new tools

One boot, two questions (model sha256 `00353d93...`):

| Question | What it did | Answer |
|---|---|---|
| How many unique words are in /t194/words.txt? | `ls /t194`, `cat` the file, counted itself | 6, wrong (7: it missed `and`) |
| Which lines of /t194/a.txt contain the word beta? | `cat` the file, picked the lines itself | right |

It did not run grep, sed or find: its tools are `cat`, `ls` and `run`, and nothing tells it the new tools exist. Without
pipes, the unique-word count also has no one-command answer (`tr | sort -u | wc -l`). Making the model use them is a
prompt or training question, out of T194's scope.

## Still open

- wcc: a goto from outside a loop or switch into its body (ed, bc and musl's regexec are patched for it).
- No pipes or redirects in the shell.
- `which` would need to know the `.wasm` names.
