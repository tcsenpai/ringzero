# console Specification

## Purpose

What the two consoles (COM1 serial and the Limine framebuffer) show: the boot banner, how the framebuffer draws ANSI SGR escapes, the palette, and the role colors of the shell with the color setting. kernel/src/console.rs writes every byte to both.

## Requirements

### Requirement: Boot banner
At boot the kernel SHALL print a banner of 14 lines and at most 70 columns on both consoles: the R0 die next to the name as ASCII art, a `version` line (kernel version from kernel/Cargo.toml, edition), a `models` line (agent and embedder names from the edition, module sizes in MiB), a `machine` line (cores, RAM, firmware, framebuffer size) and a line saying the boot log follows.
Source: kernel/src/main.rs banner, VERSION, EDITION, kmain; kernel/Cargo.toml

#### Scenario: 2B edition
- **WHEN** the default 2B ISO boots
- **THEN** the banner shows `version  0.1.3 beta   ringzero Qwen35@2b-Qwen3@0.6b (Think Twice)` and a models line `agent Qwen35@2b (... MiB), embedder Qwen3@0.6b (... MiB)`

### Requirement: Banner colors and log line
The banner SHALL color the pins and package gold, the die red, `R0` and the name bold red and the labels gray, only through the color setting, so it is plain text when color is off. The kernel log SHALL get one plain line with version, edition, cores, RAM and firmware.
Source: kernel/src/main.rs banner; kernel/src/console.rs sgr, COLOR

#### Scenario: Kernel log
- **WHEN** the user types `!log 300` after boot
- **THEN** a plain line `ringzero 0.1.3 beta ringzero Qwen35@2b-Qwen3@0.6b (Think Twice), 8 cores, ... MiB RAM, ...` is in it

### Requirement: Framebuffer reads ANSI SGR
The framebuffer console SHALL apply ANSI SGR sequences (`ESC [ ... m`): 0 reset, 1 bold (Noto Sans Mono Bold glyphs), 2 dim (5/8 of the color), 22 normal intensity, 30-37 and 90-97 foreground, 39 default foreground, 38;5;N (xterm 256 colors) and 38;2;R;G;B. Other SGR parameters and every other escape sequence SHALL be skipped without drawing. Serial output SHALL carry the same bytes unchanged.
Source: kernel/src/console.rs Console, sgr, fb_char, xterm

#### Scenario: A WASI program's colors
- **WHEN** the user runs `!run jq -C . /demo/data.json` (jq prints colored JSON)
- **THEN** the framebuffer shows the keys and strings in color with no escape characters, and the serial terminal gets jq's escape bytes as they are

#### Scenario: Unknown escape
- **WHEN** a program prints `ESC [ ? 25 l` (hide cursor)
- **THEN** nothing is drawn and the next text is drawn normally

### Requirement: Framebuffer palette
The framebuffer SHALL map the ANSI colors to the logo palette where it has one (31 = #C6140A, 33 = #C9A45C, 90 = #6B6B6B, 91 = #E8473C), draw 30 as dark gray #4A4A4A so it stays readable on black, and draw default text off-white #ECEAE6.
Source: kernel/src/console.rs PAL, FG

#### Scenario: Prompt color
- **WHEN** the prompt is printed with `ESC [ 1 ; 31 m`
- **THEN** the framebuffer draws it in #C6140A with bold glyphs

### Requirement: Role colors
With color on, the shell SHALL print the prompt bold red (`ESC[1;31m`), `[tool]` lines yellow (`ESC[33m`), `[memory]`, `[grammar]`, `[confidence]` and statistics gray (`ESC[90m`), y/N questions and errors bright red (`ESC[91m`), each closed by `ESC[0m`; user input and agent answers SHALL keep the default color.
Source: kernel/src/console.rs sgr; kernel/src/shell.rs show_prompt, confirm, err; kernel/src/agent.rs ask, conf_line; kernel/src/gram.rs finish; kernel/src/llm.rs print_speed

#### Scenario: A tool turn
- **WHEN** the agent calls a tool
- **THEN** the serial bytes of the call line start with `ESC[33m[tool] ` and the statistics line with `ESC[90m[prefill]`

#### Scenario: Refused setting
- **WHEN** the user types `!set think maybe`
- **THEN** the error line is printed in bright red

### Requirement: Color off is plain text
With color off, the shell's own lines (prompt, tool, memory, statistics, questions, errors, the banner) SHALL contain no escape sequences; the escapes that a WASI program prints itself SHALL still reach both consoles.
Source: kernel/src/console.rs sgr, COLOR; kernel/src/wasm.rs out

#### Scenario: jq with color off
- **WHEN** color is off and the user runs `!run jq -C . /demo/data.json`
- **THEN** the prompt has no escape codes and jq's own colors still show

### Requirement: GraphicServer desktop
With /sys/module/ringzero/parameters/gui set to Y (or the kernel command line word `gui`), the kernel SHALL own the framebuffer with panels around the console and draw the console into the center panel's tabs agent, shell and log (ANSI colors kept). With the GUI off (the default) the framebuffer console SHALL behave as before.
Source: kernel/src/gs.rs; kernel/src/console.rs fb_char, glyph; kernel/src/shell.rs poll_input, run; kernel/src/log.rs emit

#### Scenario: Turning it on
- **WHEN** the user types `!write /sys/module/ringzero/parameters/gui Y`
- **THEN** the screen shows the panels, the command's output is in the shell tab and `!cat /proc/gs/status` starts with `gui: on`

#### Scenario: Tabs
- **WHEN** the GUI is on and the user asks the agent a question, then types `!ls`
- **THEN** the turn is in the agent tab, the listing in the shell tab, kernel log lines in the log tab, and F1, F2, F3 show each tab

#### Scenario: A line moves to another tab
- **WHEN** the GUI is on, the prompt is in the agent tab and the user types `!uptime`
- **THEN** the prompt and `!uptime` show in the shell tab only, not in the agent tab too

#### Scenario: Bad value
- **WHEN** the user types `!write /sys/module/ringzero/parameters/gui maybe`
- **THEN** the write fails with `invalid argument: gui takes Y or N`

### Requirement: GraphicServer frames
The GraphicServer SHALL redraw only damaged cells and primitives, at most 60 frames per second, on the boot CPU, and /proc/gs/status SHALL report frames, damaged pixels, last and max frame time and the server's CPU time. At 1024x768 and up the panels are system, console, events, network and files; below, console and files.
Source: kernel/src/gs.rs tick, flush, layout, proc

#### Scenario: Stats
- **WHEN** the GUI is on and the user types `!cat /proc/gs/status`
- **THEN** the output has `frames:`, `damaged pixels:`, `frame time:` and `server cpu:` lines

### Requirement: GraphicServer side panels
With the GUI on, the side panels SHALL be refreshed once a second unless a client took them: system (clock, uptime, per-CPU load, RAM, tok/s, heap), events (switch, counts, last lines of /proc/agentd/events), network (link, address, rx and tx per second) and files (the directory the shell or the agent last worked in).
Source: kernel/src/gs.rs gauges, worked_in; kernel/src/event.rs recent; kernel/src/net.rs panel; kernel/src/shell.rs fs_cmd

#### Scenario: The file strip follows
- **WHEN** the GUI is on and the user types `!ls /notes`
- **THEN** the files panel shows /notes with its entries and `!cat /proc/gs/status` has `files: /notes`

### Requirement: GraphicServer panel programs
System and network SHALL be drawn by native kernel code. Events and files SHALL be drawn by the WASI program /bin/gspanel, which the kernel runs once a second at the idle prompt, and by native code when the program is missing or fails three runs in a row. /proc/gs/status SHALL report each panel's owner and its update times.
Source: kernel/src/gs.rs idle, proc; kernel/src/wasm.rs panel_run; kernel/src/shell.rs readline; tools/wasm/gspanel

#### Scenario: No program on the disk
- **WHEN** the GUI is on and the disk has no /bin/gspanel.wasm
- **THEN** `!log` has `no /bin/gspanel.wasm` and the events and files panels are drawn by the kernel

### Requirement: Mouse, focus and clicks
With the GUI on, the PS/2 mouse SHALL move a cursor drawn over the frame (a move redraws no surface). A left click on a tab SHALL show it; a click on a file entry SHALL select it, and a second click on it within half a second, or Enter while the file strip has the focus, SHALL open it: a directory moves the strip, a file opens in a viewer tab.
Source: kernel/src/mouse.rs; kernel/src/kbd.rs getc; kernel/src/gs.rs mouse, click, frame, open_pending

#### Scenario: Click a tab
- **WHEN** the GUI is on and the user clicks the `log` tab
- **THEN** the log tab shows and `!cat /proc/gs/status` has `clicks: 1, last: tab log`

#### Scenario: Open a directory from the file strip
- **WHEN** the file strip shows / and the user double-clicks `notes/`
- **THEN** the strip lists /notes and `!cat /proc/gs/status` has `files: /notes`

#### Scenario: View a file
- **WHEN** the file strip shows /notes and the user double-clicks `readme.md`
- **THEN** a viewer tab `readme.md` shows the file and `!cat /proc/gs/apps` lists it as `viewer /notes/readme.md`; Ctrl-Q on it closes it

### Requirement: Keys go to the focus
With the GUI on, keys SHALL go to the focused tab or panel only: the file strip takes Up, Down, Enter and Esc; a viewer tab Up, Down, Space and Ctrl-Q (close); a console tab passes them to the shell. F1 to F9 SHALL show the tab at that place in the bar.
Source: kernel/src/gs.rs key, fkey; kernel/src/shell.rs poll_input; kernel/src/kbd.rs getc

#### Scenario: Enter on the file strip
- **WHEN** the user clicks `notes/` in the file strip and presses Enter
- **THEN** the strip lists /notes and the Enter does not reach the shell

### Requirement: Kernel log lines in the log tab
With the GUI on, the kernel log lines the agent reads with read_log SHALL show in the log tab, and the agent tab SHALL get a one-line note instead; the serial console SHALL be unchanged.
Source: kernel/src/agent.rs; kernel/src/gs.rs note, route

#### Scenario: read_log
- **WHEN** the GUI is on and the user asks the agent for the last 5 lines of the kernel log
- **THEN** the agent tab shows `[tool] -> read_log: the kernel log lines are in the log tab (F3)` and the lines are in the log tab
