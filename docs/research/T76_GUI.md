# T76: GraphicServer and a panel desktop (spike)

Status: spec, 2026-12-09. Split into T76a, T76b, T76c; all three done (results below).

## Goal

A first graphical session on the Limine framebuffer: a kernel GraphicServer that owns the screen and composites
panels, with the agent chat in the center. Panels are text-cell based but can draw real graphics (bars,
sparklines, lines, filled rectangles), so the step to free pixel windows later is a bigger surface, not a rewrite.
Look and layout take after eDEX-UI: system monitor always visible, tabbed console in the center, a file browser
that follows the current directory.

## Layout (1024x768 and up)

```
+-------------+-------------------------------------+----------------+
| clock       | [ agent ]  shell   log              | EVENTS (T21)   |
| uptime      +-------------------------------------+ last N events  |
| CPU per core|                                     | rate limits    |
| sparklines  |  agent chat (main panel, focus)     +----------------+
| MEM bar     |                                     | NET rx/tx      |
| tok/s spark |                                     | GPU state      |
+-------------+-------------------------------------+----------------+
| FILES  cwd   entries with size, follows the agent/shell cwd         |
+--------------------------------------------------------------------+
```

Below 1024x768 the side columns collapse and only the center panel and the file strip stay.

## Design

1. GraphicServer (kernel, `gs`): owns the framebuffer while the GUI is on. Holds one surface per panel, a cell
   grid (Noto Sans Mono 16 px, the console font) plus a primitive list. Composites only damaged rectangles.
   Redraw is driven by damage, gauges at most 10 Hz. It runs on the boot CPU between other work and never
   parks or takes decode workers.
2. Off by default. Switched by the kernel command line (`gui`) and `/sys/module/ringzero/parameters/gui`. With
   the GUI off the console behaves exactly as today (same output, same SELFTEST, same prefill hash).
3. The console becomes a surface: while the GUI is on, console text goes to the center panel's active tab
   instead of the raw framebuffer. ANSI colors keep working there.
4. Clients: WASI programs get a surface through the file system (`/dev/gs/...`), writing a small command stream
   (cells, rect, bar, sparkline, line, clear). No new WASI imports; the server validates every command and
   clips to the surface, a client can never draw outside its panel. Built-in panels may be native kernel code
   first (T76a) and move to WASI in T76b.
5. Input: keyboard as today; PS/2 aux (mouse) bytes, dropped today, become `/dev/input/mice` packets. The
   server routes keys to the focused panel; mouse click sets focus and selects tabs and file entries.
6. Theme: dark background, thin accent rules, the logo palette (red #C6140A as accent).

Out of scope for the spike: on-screen keyboard, GeoIP globe, themes, free-floating windows, pixel apps.

## Surfaces (/dev, /proc, /sys)

| Path | What |
|---|---|
| `/sys/module/ringzero/parameters/gui` | Y/N, GUI on or off |
| `/dev/fb0` | framebuffer info (size, pitch, bpp) as text; raw writes refused while the GUI is on |
| `/dev/gs/<panel>` | command stream for a panel surface |
| `/dev/input/mice` | 3-byte PS/2 mouse packets |
| `/proc/gs` | frames, damaged pixels, last and max frame time, server CPU time |

## Measures (done criteria for the spike)

- Frame time: full redraw and a typical damaged update, median and max over 100 frames.
- Server CPU share during a chat turn.
- Decode tok/s with the GUI on vs off, CPU engine and GPU engine: the difference stays within 2 %.
- GUI off: SELFTEST PASS and prefill hash unchanged.

## Split

- T76a: GraphicServer, surfaces, damage compositing, console as the center panel (tabs agent/shell/log),
  `gui` switch, `/proc/gs`, frame time and tok/s measures. Native panels only.
- T76b: client command stream on `/dev/gs/*`, system monitor (left), events and net (right) and file browser
  (bottom) panels, as WASI programs where the runtime cost allows, native otherwise (measured, documented).
- T76c: PS/2 mouse (aux enable, packet decode, `/dev/input/mice`), cursor, focus routing, click on tabs and
  file entries.

## Results (T76a)

Implementation: `kernel/src/gs.rs` (GraphicServer), the console's glyph drawing shared with it (`console::glyph`),
`gui` and `gui.bench` on the kernel command line (`make iso CMDLINE="gui"`), `/sys/module/ringzero/parameters/gui`,
`/proc/gs`, `/dev/fb0`. Panels at 1280x800: system (clock, uptime, decode tok/s with a sparkline, kernel heap bar),
console tabs agent / shell / log, events, network and files (placeholders for T76b). F1, F2, F3 show a tab; typing
shows the tab the prompt is in. Surface API for T76b: `Surface::{text, set, clear_row, prim(slot, Prim), clear}`
on the panels `LEFT`, `EVENTS`, `NET`, `FILES`, primitives `Rect`, `Bar`, `Spark`, `Line` in surface pixels; every
change damages only its cells, and drawing is clipped to the damaged cells of the surface.

Measured on the 2B q8 ISO, QEMU/KVM, 8 vCPUs, BIOS, 1280x800 (`gui.bench`, 100 frames each, three boots):

| Measure | Result |
|---|---|
| Full redraw (whole screen, every panel) | median 364 to 553 us, max 393 to 749 us |
| One-token update (6 cells in the agent tab) | median 1 to 2 us, max 31 to 47 us; a scroll of the console tab is a full panel redraw, max seen in a chat turn 1071 us |
| Server CPU share during a chat turn (146 tokens, 4.3 s) | 2606 us of 4720 ms between two reads of /proc/gs: 0.06 % |
| Decode tok/s, CPU engine, `/bench` x5, GUI off | 38.49, 39.00, 39.09, 39.32, 39.65: median 39.09 |
| Decode tok/s, CPU engine, `/bench` x5, GUI on | 38.26, 38.30, 38.77, 40.08, 40.16: median 38.77 (-0.8 %, within 2 %) |
| Decode tok/s, GPU engine, `/bench` x5, GUI off | 157.23, 157.28, 157.34, 157.36, 157.40: median 157.34 |
| Decode tok/s, GPU engine, `/bench` x5, GUI on | 166.95, 167.01, 167.16, 167.83, 168.06: median 167.16 (+6.2 %) |

GPU engine (measured after T76c, kernel of 483cbc2): RTX 3080 Laptop passed through to a q35 + OVMF guest, 12 vCPUs,
GOP framebuffer 1280x800, the GPU A1 build (`make kernel GPU=1 MANUAL_VECTORS=0`, base 2B, `.asmbin` with llama.cpp
rounding on the CPU, the same GGUF on the GPU). Two ISOs that differ only in `gui` on the kernel command line, one boot
each. The boot check's own bench runs before the GUI starts, so the shell was driven over the guest's PS/2 keyboard:
`!kbd us`, `!write /sys/module/nvidia/parameters/enable Y`, then `/bench` five times (64 tokens, CPU sampler, engine
gpu). Both boots: SELFTEST PASS, GPU CHECK PASS (worst prefill cos 0.999454, worst decode-step cos 0.997838), boot
bench through llm.rs 156.93 (GUI off) and 156.96 tok/s (GUI on, not started yet).

The GUI is faster, not slower: the bench's `output` time drops from 28 or 29 ms per 64 tokens (the full-screen
framebuffer console draws every token's glyphs and scrolls) to 2 to 4 ms (the server redraws only the damaged cells of
the agent tab), and that 25 ms is the whole difference in decode time (400 ms vs 375 to 377 ms). At 157 tok/s a token
takes 6.4 ms, so the console's text drawing is a visible share of it; on the CPU engine (25 ms per token) it is not.
The GUI-on runs creep from 2 to 4 ms of output over the five benches (the agent tab filling up).

GUI off (the default ISO): SELFTEST PASS, `/prefill` kv+deltanet fnv `0x59a85b34408e94fc` (unchanged; also with the
GUI on), the framebuffer console draws through the same code as before. Turning the GUI on and off at runtime with
`!write /sys/module/ringzero/parameters/gui Y|N` works; `maybe` gives `invalid argument`, `!write /dev/fb0` gives
`read-only file system`.

Known limits: the line typed at the prompt stays in the tab it was typed in when it moves to another tab (it is
copied over, so it shows twice across tabs; fixed in T76b); F1 to F3 need the PS/2 keyboard (the serial console has no
tab switch).

## Results (T76b)

Implementation: the client command stream in `kernel/src/gs.rs` (`parse`, `write_to`, `info`), `/dev/gs` in
`kernel/src/devfs.rs`, `fs.rs` (`!write`, the agent's write_file and cat) and `wasm.rs` (`Fd::Gs`: whole lines go
to the server, the rest of a line waits for its `\n` or the close), the native panels (`left`, `events`, `net`,
`files`), the WASI runner (`gs::idle`, `wasm::panel_run`) and its program `tools/wasm/gspanel` (`/bin/gspanel`,
built by `tools/wasm_apps.sh`).

Command stream, `/dev/gs/{left,events,net,files}` (reading the file gives the panel's size, owner and this format):

| Command | Draws |
|---|---|
| `text COL ROW RRGGBB TEXT`, `bold ...` | text from a cell, clipped at the panel's right edge (trailing spaces kept: a padded row overwrites the old one) |
| `rect SLOT X Y W H RRGGBB` | a filled rectangle |
| `bar SLOT X Y W H NUM DEN RRGGBB` | a gauge filled NUM/DEN of its width |
| `spark SLOT X Y W H RRGGBB TOP V,V,...` | a sparkline, one column per value, scaled to TOP (0: the largest value), at most 1024 values |
| `line SLOT X0 Y0 X1 Y1 RRGGBB` | a line |
| `del SLOT`, `clear [ROW]` | remove a primitive; blank the panel (or one row) |
| `release` | give the panel back to the kernel |

Numbers are 0 to 65535 (pixels inside the panel for primitives, cells for text), slots 0 to 31, a write at most
16 KiB and 512 commands; `#` starts a comment. The whole write is parsed first: a malformed line (unknown command,
wrong argument count, number out of range, bad color, not UTF-8) fails the write with `invalid argument: ...`
(EINVAL for programs) and changes nothing; `/proc/gs` keeps the count and the last refused line with its number.
The frame clips every primitive to the panel's damaged cells, so a client never draws outside its panel. The first
good write takes the panel from the kernel (its native updates stop) until `release`.

Panels: system (clock, uptime, per-CPU load: one sparkline per CPU, the share of each second it was a thread of a
running generation, `smp::GEN` and `smp::threads()` sampled at 10 Hz, computing or spinning between jobs; RAM used
of total as a bar; decode tok/s sparkline; kernel heap bar), events (switch, fired, rate-limited, filtered and
refused counts, the last lines of `/proc/agentd/events`, newest first), network (link state, address, gateway, rx
and tx bytes per second as sparklines from the virtio-net counters, totals) and files (the directory the shell or
the agent last worked in, directories first, with sizes). ringzero has no `cd`, so "the current directory" is the
directory of the last `ls`, or of the last file read, written, made or removed, by the shell or by the agent's
tools; `/proc/gs` shows it as `files:`.

WASI or native, per panel. A client run costs a fresh wasmi engine, the module read from the disk and the
instantiation every time (ringzero has no resident processes), so it is measured against the native code
(`/proc/gs` keeps both; QEMU/KVM, 8 vCPUs, 1280x800):

| Panel | Native update | `/bin/gspanel` run (82 KiB module) | Drawn by |
|---|---|---|---|
| system | 12 to 23 us | (no file holds the per-CPU load) | native |
| network | 5 to 9 us | not built | native |
| events | 11 to 13 us | 2.7 to 4.6 ms | WASI |
| files | 10 to 16 us | 2.8 to 6.1 ms (`/`, `/src`), 11.7 to 17.9 ms (`/proc`: sizes generate the files) | WASI |
| a client write (parse and apply, 60 to 90 commands) | | 5 to 17 us | |

A WASI update is about 250 times the native one. System and network change during a generation (load, tok/s,
traffic), where the runner cannot run: the boot CPU is the engine's thread 0, and the single wasm slot may be in use
by the agent's `run_wasm`. So they stay native, once a second from the frame tick, 5 to 23 us each. Events and files
change only with commands and turns, so `/bin/gspanel` draws them: the kernel runs it once a second at the idle
prompt (`shell::readline`, nothing typed; 200 ms budget, output dropped, no log line), about 6 to 8 ms a second for
both, 0.6 to 0.8 % of an idle boot CPU, nothing during a generation (they catch up at the next prompt). A missing
`/bin/gspanel.wasm` (logged once) or three failed runs in a row (non-zero exit, trap, budget; the reason in `/proc/gs`)
put the panel back on its native code. A client that misbehaves cannot stop the kernel: every write is validated
before it draws, a run has its fuel and time budget, a panel a client took stays its own until `release` (the other
panels go on), and the runner's own panels fall back to native code on failures.

Measured on the 2B q8 ISO, QEMU/KVM, 8 vCPUs, BIOS, 1280x800, a FAT32 data disk with `/bin/gspanel.wasm` and a
virtio-net NIC on both ISOs (`DISK=... NET=1 tools/boottest.py`):

| Measure | Result |
|---|---|
| Server CPU share during a chat turn, all panels live (146 tokens, 3.9 s) | 10.7 ms of 4571 ms between two reads of `/proc/gs`: 0.23 %, one runner pass at the prompt included (T76a: 0.06 %, before the WASI runner) |
| Server CPU share at the idle prompt and during `/bench` x5 | 0.54 % of 17.5 s, mostly the runner (2 gspanel runs a second at the prompt) |
| Decode tok/s, CPU engine, `/bench` x5, GUI off, three boots | medians 38.46, 39.03, 39.90; all 15 runs: median 39.07 |
| Decode tok/s, CPU engine, `/bench` x5, GUI on, three boots | medians 40.44, 39.28, 39.75; all 15 runs: median 39.58 (+1.3 %, within 2 %) |
| GPU engine | the GPU build (`cargo build --features gpu`, the T76a `cmdline_has` move) compiles; not run on the GPU |

The console's own output gets cheaper with the GUI on (the bench's `output` time 4 to 7 ms instead of 16 to 19 ms:
damaged cells instead of the raw console's scrolls); the rest of the spread between boots is the host.

GUI off (the default ISO): SELFTEST PASS, `/prefill` kv+deltanet fnv `0x59a85b34408e94fc` (unchanged; the same with
the GUI on). The boot self test covers the stream parser (the documented forms pass, ten malformed ones fail), a
write to an unknown panel, and the prompt mark across a scroll (`gs::selftest`).

Checked by hand in QEMU (logs of `tools/boottest.py`): `!cat /dev/gs/events` prints size, owner and format;
`!ls /dev/gs` lists the four panels; `!run gspanel events` takes the panel (`panel events: client` in `/proc/gs`) and
`!run gspanel release events` gives it back to the runner; `!write /dev/gs/net blit 0 0`,
`rect 0 0 0 99999 1 FF0000`, `rect 40 0 0 1 1 FF0000` (slot), a write whose second line is bad and a sparkline with
an empty value are all refused with the line number in `/proc/gs`, nothing drawn; `!write` to a panel with the GUI
off gives `no such device`; a boot without the disk logs `no /bin/gspanel.wasm` and the kernel draws events and
files; turning the GUI off and on again keeps working. The T76a double line is gone: the shell marks where its
prompt starts (`gs::mark`), and when the line moves to another tab the prompt and the line are erased from the old
tab before they are written into the new one (`Surface::erase_from`, scroll-safe); "what is 2+2?", `!uptime`, then a
question leaves no `!uptime` line in the agent tab.

Screenshot (all panels filled, events with two timer events, network after `!curl` and `!ping`, files following the
agent's `ls`): kept out of the repository, taken with the QEMU monitor's `screendump` by `tools/boottest.py`.

Notes for T76c (mouse, focus, clicks):

- Panel geometry is in `Gs::s[i]` (`x`, `y` in pixels, `cols`, `rows` in 7 x 16 cells at the console font); the tab
  bar is `s[TABS]`, its labels start at column 1, each `name.len() + 3` wide (`Gs::tabs`); `show(t)` switches the view.
- The file strip's entries are in `DIR` (gs.rs) in the order both drawers use (directories first, case-insensitive),
  laid out in columns of 26 cells from row 2, top to bottom; `worked_in(dir, true)` moves the strip (a click on a
  directory), and the WASI runner follows within a second.
- Ownership: `Own::{Kernel, Wasi, Client}` per side panel; a click target in a client-owned panel belongs to the
  client, so T76c either routes clicks to it (an input file next to `/dev/gs/<panel>`) or keeps clicks for the
  kernel's panels only.
- Input: F1 to F3 arrive as `kbd::F1..` private-use chars in `shell::poll_input`; PS/2 aux bytes are still dropped
  in `kbd.rs`. The runner only runs in `shell::readline` with nothing typed, so mouse polling must not wait on it.

## Results (T76c)

Implementation: `kernel/src/mouse.rs` (the i8042 aux port switched on with the GUI, polled, 3-byte packets, the last 64
kept for `/dev/input/mice`), `kbd.rs` (aux bytes go to mouse.rs, F1 to F9), `gs.rs` (cursor, focus, clicks, keys, app
tabs, `/proc/gs/status` and `/proc/gs/apps`), `wasm.rs` (`/dev/gs/new` as `Fd::App`, `/dev/input/mice`), the demo
`tools/wasm/gsclock` (`/bin/gsclock`), `tools/boottest.py` (scripted mouse and keys) and `tools/vnc_gui.sh`.

- Cursor: a 10 x 16 arrow drawn over the frame with a save-under. A frame takes the cursor off, draws the damaged cells,
  puts it back, so a move redraws no surface: restore plus draw is the whole cost.
- Focus and keys: the shown tab has the focus, or the file strip after a click on it (Up, Down, Enter, Esc gives the
  focus back). A console tab passes keys to the shell as before; a WASI app tab gets them as events (Ctrl-Q stops the
  program); a viewer tab takes Up, Down, Space and Ctrl-Q (close). F1 to F9 show the tab at that place.
- Clicks: a tab shows it; a file entry is selected (outlined); a second click on it within half a second, or Enter,
  opens it at the next idle prompt (a disk read never runs inside input handling): a directory moves the strip, a file
  opens in a viewer tab (text, up to 256 KiB). A click in a client-owned file strip is left to the client (no input
  file for panels yet); a click in a WASI app tab becomes `click COL ROW`.
- App tabs: a program opens `/dev/gs/new` read-write and gets a center tab named after it, shown and focused (at most
  6, F4 to F9). Writes are the panel command stream on the tab; reads are input events, `key NAME` and `click COL ROW`,
  waiting up to one second (0 bytes: none came, like a terminal with VMIN 0, VTIME 10). Closing the file, the end of
  the program or Ctrl-Q removes the tab and frees the surface. ringzero has no background processes, so `!run gsclock`
  holds the shell while it runs; F1 to F3 still show the console tabs.
- `/proc/gs` is now a directory: `status` (the T76a/b lines plus focus, selection, mouse, cursor, clicks, tab switches,
  apps) and `apps` (ID, KEY, NAME, SIZE, WHAT).
- The T76b screenshot showed kernel log lines in the agent tab: they were read_log's tool result. With the GUI on that
  result now goes to the log tab and the agent tab gets a note; the serial console is unchanged.

Proven in QEMU/KVM (2B q8, 8 vCPUs, BIOS, 1280x800, PS/2 mouse driven by the monitor's `mouse_move` and
`mouse_button`, keys by `sendkey`, all through `tools/boottest.py`; the lines are from `/proc/gs/status`, `/proc/gs/apps`
and program output):

| Behavior | Evidence |
|---|---|
| clicks on the `shell` and `log` tabs, then F2 | `clicks: 2, last: tab log`, `tab switches: 3, last: shell (F2)` |
| click on `notes/`, Down, Up, Enter | `focus: files`, `files: /notes`, `clicks: 3, last: files /notes` |
| double click on `readme.md`, Space, Down | `1   F4   readme.md   123x41   viewer /notes/readme.md`, status line `lines 42-81 of 215` |
| F4, Ctrl-Q on the viewer | `/proc/gs/apps` empty again |
| `!run gsclock`, `a`, a click in the tab, `q` | `gsclock: 3 events, last key a, last click 58 17` and its own line `2   F4   gsclock   123x41   wasi gsclock`; `[wasm] exit 0`, then no tab |
| `!run gsclock`, F1, F4, Ctrl-Q | `[wasm] interrupted`, no tab, `apps: 0 open, 3 opened since the GUI went on` |
| `!run od -An -tx1 -N6 /dev/input/mice` | `18 9c 64 18 9c 64` (two packets: bit 3 set, dx -100, dy +100 up) |
| read_log turn | the agent tab shows `[tool] -> read_log: the kernel log lines are in the log tab (F3)` |
| mouse packets | `mouse: PS/2 aux on, 72 packets, 0 out of sync` |

Measures (same ISOs and disk, `DISK=... NET=1`):

| Measure | Result |
|---|---|
| Cursor move (restore + draw, 160 pixels) | 33 to 66 us, typically 40 us; no surface damaged |
| Decode tok/s, CPU engine, `/bench` x5, GUI off, two boots | 31.06, 39.04, 38.61, 39.16, 38.70; 38.74, 37.88, 36.90, 36.73, 39.52: median 38.66 |
| Decode tok/s, CPU engine, `/bench` x5, GUI on, two boots | 38.46, 39.17, 39.05, 37.87, 38.99; 38.44, 37.94, 37.15, 38.48, 39.06: median 38.47 (-0.5 %, within 2 %) |
| Decode tok/s, `/bench` while the mouse moves (one run, 72 packets) | 36.75 (inside the spread of the runs above) |
| Server CPU share during the five benches, GUI on | 0.44 to 0.46 % |

GUI off (the default ISO): SELFTEST PASS, `/prefill` kv+deltanet fnv `0x59a85b34408e94fc` (unchanged; the same with
the GUI on); the mouse stays off. The GPU build (`cargo build --features gpu`) compiles; not run on the GPU.

Harness notes: QEMU holds what does not fit its PS/2 queue until the next mouse event, so `MOVE` ends with empty
moves; and QEMU stalls the guest's serial output while nobody reads it, so the immediate items keep reading it.

Known limits: a program run from the shell holds the shell while its tab is open; panels taken by a client get no
clicks; mouse packets are read where the keyboard is (the shell's input poll, between tokens, between wasm fuel
slices), so a long stretch without a poll delays the cursor (not seen in these runs).
