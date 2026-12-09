# T76: GraphicServer and a panel desktop (spike)

Status: spec, 2026-12-09. Split into T76a, T76b, T76c.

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
| GPU engine | not measured yet |

GUI off (the default ISO): SELFTEST PASS, `/prefill` kv+deltanet fnv `0x59a85b34408e94fc` (unchanged; also with the
GUI on), the framebuffer console draws through the same code as before. Turning the GUI on and off at runtime with
`!write /sys/module/ringzero/parameters/gui Y|N` works; `maybe` gives `invalid argument`, `!write /dev/fb0` gives
`read-only file system`.

Known limits: the line typed at the prompt stays in the tab it was typed in when it moves to another tab (it is
copied over, so it shows twice across tabs); F1 to F3 need the PS/2 keyboard (the serial console has no tab switch).
