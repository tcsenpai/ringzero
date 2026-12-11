# ringzero manual

This is the manual the system agent reads. The kernel ships it inside the kernel image and indexes each `##`
section as one entry of the memory index (source `[manual: TITLE]`); `/man QUERY` searches it, the `recall`
tool and the memory slot return it to the model. Rules for editing: one topic per section, each section answers
a question alone (name the command in it, do not refer to other sections), at most about 900 bytes per section,
English. A line that starts with `Asked as:` helps retrieval (Italian and English wordings) and is not shown to
the model. Changing a section re-embeds only that section at the next boot.

## Talking to the system agent
Asked as: how do I use the shell, come si usa, how do I talk to the agent, cosa posso fare
Type a plain sentence at the `ringzero[main]>` prompt to talk to the system agent: it answers and can call kernel tools (files, memory, CPU, settings, Python, WASI programs). A line that starts with `!` is a machine command (`!ls /`, `!mem`), a line that starts with `/` is a session command (`/clear`, `/undo`). Ctrl-C stops the agent or a running program. `/help` lists every command.

## Command list and help
Asked as: what commands are there, quali comandi ci sono, list of commands, elenco comandi, help
`/help` (or `!help`) prints every command with a one-line description. A bare `/` or `!` followed by a pause or Enter lists the commands of that kind. Tab completes command names and their arguments, the up and down arrows recall earlier lines. `/man TOPIC` searches this manual, for example `/man undo`.

## Undo and redo a turn
Asked as: how do I go back one turn, come torno indietro di un turno, annulla l'ultima risposta, undo, take back the last answer
`/undo` goes back one turn of the conversation, `/undo N` goes back N turns; `/redo` (or `/redo N`) steps forward again. After an undo the prompt shows `ringzero[main~1]>`. `/retry` asks the last question again. Only the model's state goes back: files written and settings changed by tools stay as they are. Going back costs about 1 ms.

## Branches and saved points
Asked as: how do I save a conversation, salvare la conversazione, branches, rami, punti
Every finished turn is saved as a point (`#7`). `/tree` shows points, branches and saves (`/tree all` shows every point). `/save NAME` keeps the current point, `/load NAME` goes back to it. `/branch NAME` starts a new line here, `/switch NAME|#ID` goes to a branch, a save or a point, `/drop NAME|#ID` deletes one. Typing after an `/undo` starts a side line; the old one stays in `/tree`. `/snap` prints the snapshot pool and the state hash.

## New conversation
Asked as: how do I start over, ricominciare da capo, nuova conversazione, clear the chat, pulire lo schermo
`/clear` clears the screen and starts a new conversation from the boot prompt. Saved facts and the memory index stay; the first message of the new conversation gets the memory slot again.

## Context size and compaction
Asked as: how full is the context, quanto contesto resta, compact, riassumere la conversazione
The context holds 32768 tokens. `/ctx` shows how many are in use. Past 75% fill the agent summarizes the conversation and rebuilds the context (compaction); `/compact` does it now, `!set compact N` changes the percentage. `/history [N]` prints the raw transcript, kept across compactions. `/undo` after a compaction returns to the uncompacted context.

## Hibernation
Asked as: how do I hibernate, come faccio a ibernare, ibernazione, save the session before power off, resume after reboot
Type `/hibernate` (a session command: it starts with a slash, not with `!`) to save the current conversation and all its snapshot points to the disk (`/var/lib/ringzero/hib/image.bin`); every `!poweroff` does the same, and so does writing `disk` to `/sys/power/state` (`!write /sys/power/state disk`), which then powers off. At the next boot the conversation is resumed exactly where it was. `/hibernate status` says whether an image exists; `/hibernate discard` deletes it, so the next boot starts a fresh conversation.

## Power off and reboot
Asked as: how do I shut down, come spengo, spegnere, riavviare, reboot
`!poweroff` powers the machine off and `!reboot` restarts it; both flush the disk and save the conversation for hibernation first. You can also ask the agent ("spegni il computer"); it asks y/N before doing it. `!sync` flushes the disk without powering off.

## Listing and reading files
Asked as: how do I list files, come vedo i file, leggere un file, show a file, disk space, spazio libero
`!ls PATH` lists a directory on the disk (`!ls /` for the root), `!cat PATH` prints a file, `!df` shows the disk size and free space. Paths are absolute (start with `/`), without `.` or `..`. The agent can do the same with its `ls` and `cat` tools ("leggi /notes/todo.txt").

## Reading a long document
Asked as: how do I give the agent a long file, leggere un documento lungo, read a document into the chat, carica un file nella conversazione, document cache
`/read PATH` puts a text file (up to 64 KiB) into the conversation, then you ask about it. Reading a long file takes a while the first time (the model reads every token); the result is cached in `/var/lib/ringzero/cache/docs`, and the next `/read` of the same file at the start of a fresh conversation (after boot or `/clear`) loads it in about a second, with exactly the same result. A changed file is read again and its old cache entry is deleted. `/read` alone lists the cache, `/read clear` deletes it.

## System information in /proc
Asked as: which drivers are there, quali driver ci sono, what hardware is this, che hardware ho, cpu flags, free memory, memoria libera, devices, dispositivi, version, versione
ringzero's file tree is Unix-like. `/proc` and `/sys` hold live system files, read-only and generated when read: `/proc/cpuinfo` (one block per core: model, MHz, role; the flags such as avx2 fma f16c in processor 0), `/proc/meminfo` (MemTotal, MemFree, MemAvailable in kB), `/proc/uptime` (seconds since boot, then hours, minutes and seconds), `/proc/version`, `/proc/devices` (the active drivers: serial, PS/2 keyboard, framebuffer, virtio-blk disk, FAT32 filesystem), `/proc/bus/pci/devices`, `/proc/kmsg` (the kernel log), `/proc/mounts` and `/proc/judge` (the goal judge's verdicts). Read them with `!cat /proc/meminfo`, the agent's `cat` and `ls` tools, or programs (`!run cat /proc/cpuinfo`, python3 `open("/proc/uptime")`).

## System information in /sys and /etc
Asked as: pci, disk size, quanto e grande il disco, hostname, nome della macchina, which cores run inference
`/sys/class/block/vda/size` is the disk size in 512-byte sectors, `/sys/bus/pci/devices/` has one folder per PCI device (vendor, device, class, driver), `/sys/devices/system/cpu/online` and `inference` list the cores and the ones used for inference, and `cpuN/topology/` shows which cores share a physical core (`thread_siblings_list`). `/sys/module/ringzero/parameters/prefill_threads` and `decode_threads` set how many cores the prompt and the token-by-token generation use (`!write /sys/module/ringzero/parameters/decode_threads 4`; 0 = the `!cores` setting). `/etc/hostname` is the machine's name (writable), `/etc/os-release` the system name and version. Read them with `!cat /proc/meminfo`, `!ls /sys`, the agent's `cat` and `ls` tools, or programs (`!run cat /proc/cpuinfo`, python3 `open("/proc/uptime")`). Writing to /proc or /sys fails with "read-only file system", except `/sys/power/state` (`disk` hibernates and powers off) and the thread counts in `/sys/module/ringzero/parameters`.

## Devices, /tmp and ringzero's own data
Asked as: dev null, random bytes, numeri casuali, /dev, scratch files, file temporanei, where is my memory stored, dove sono i dati
`/dev/null`, `/dev/zero`, `/dev/random` and `/dev/urandom` work as on Linux for programs (`!run head -c 16 /dev/urandom`); `/dev/vda` is the raw disk, read-only; `!cat` refuses devices. `/tmp` is for scratch files: it is emptied at a fresh boot and kept when a hibernated conversation resumes. ringzero keeps its own data in `/var/lib/ringzero` (facts, episodes, the journal and the memory index in `mem/`, the hibernation image, the boot cache, the last crash dump in `crash/`): the agent cannot change it (it uses remember and forget), programs only read it. A disk from ringzero 0.1 is moved there at the first boot; what an older version wrote later is kept in `/var/lib/ringzero/legacy/` and `/agentd merge-legacy` merges it.

## Writing and deleting files
Asked as: how do I create a file, come creo un file, scrivere un file, delete a file, cancellare, make a folder, creare una cartella
`!write PATH TEXT` creates or replaces a file (`\n` in TEXT is a new line; missing parent folders are created). `!mkdir PATH` makes a folder, `!rm PATH` deletes a file and `!rm -r PATH` a folder with its content; `!rm` always asks y/N. Files are at most 64 KiB. Text files are added to the memory index in idle time, so the agent can find them later.

## When the agent asks before changing files
Asked as: why does the agent ask before overwriting, perche chiede prima di sovrascrivere, the agent read a file and wants to, it would replace the whole file
Text the agent reads can carry instructions that are not yours: a note, a program's output, a `recall` hit. Once such text entered a turn (a `cat` or `ls`, a recall hit, a file the memory brought in, any program run), overwriting an existing file and `remember` ask y/N first, with the reason: `[agent] the agent read /notes/broth.txt in this turn and now wants to overwrite /a.txt. Proceed?`. `rm` and `forget` ask as always. In any turn, overwriting a file the agent has not read in that turn asks too, since `write_file` replaces the whole file: answer n and ask it to read the file first. There is at most one such question per turn: a y allows the rest of the turn, programs included; an n stops the turn there. Creating a new file or a folder never asks.

## Running Python
Asked as: how do I run python, come eseguo python, usare python, run a python script, eseguire uno script
Two Pythons. MicroPython is built in: `!py CODE` runs one line (`!py 17*23`), `!py -f PATH` runs a script file; 10 s budget, Ctrl-C stops it. CPython 3.15 runs as a WASI program: `!run python3 /demo/stats.py` runs a script, `!run python3` alone opens the REPL (Ctrl-D ends it). You can also ask the agent "quanto fa 2**100? usa python": it uses its `run_code` tool (MicroPython).

## Running WASI programs
Asked as: how do I run a program, come lancio un programma, eseguire un wasm, run a command, coreutils
`!run NAME [ARGS]` (the same as `!wasm`) runs a WASI program from the disk: NAME is `/bin/NAME.wasm`, otherwise a coreutils tool (`!run ls -l /`, `!run wc -l < /notes/todo.txt`). The command line works as in sh: `"..."` and `'...'` keep spaces and operators in an argument, `< FILE` is the input, `> FILE` and `>> FILE` write the output (`2> FILE`, `2>&1` for errors), `|` feeds one program's output to the next (`!run sort /notes/todo.txt | uniq -c | sort -rn | head -3`), `;`, `&&` and `||` run the next command always, on success or on failure (`!run cc -o /tmp/a.wasm /tmp/a.c && /tmp/a.wasm`). The programs of a pipe run one after another, so `yes | head` runs until the budget; a pipe holds up to 16 MiB. No globs or variables. 60 s budget (`wasm_timeout` in /sys/module/ringzero/parameters), Ctrl-C stops it. The agent has the same programs and budget through its `run_wasm` tool. A program the agent runs asks y/N before it changes files (writes, creates, deletes, renames, makes a folder), once per run: answer n and it changes nothing. Read-only runs (wc, rg, jq, a sqlite3 SELECT) and `!run` from the shell never ask. The programs in /bin run on Wasmtime (precompiled, checked by hash), others on the wasmi interpreter; `/sys/module/ringzero/parameters/wasm_engine` set to `wasmi` runs every program on wasmi.

## Programs in /bin
Asked as: how do I list the programs in /bin, quali programmi ci sono, which programs are installed, programmi installati
`!ls /bin` lists the installed programs. They are WASI programs put there by `make wasm-apps`: coreutils (ls, cat, wc, sort, ...), rg (ripgrep), jq, sqlite3, lua, python3 (CPython 3.15), qjs (QuickJS JavaScript) and kibi (a text editor), plus rztest (runtime checks); `make xcc` adds cc (a C compiler). Run one with `!run NAME`, for example `!run rg -n latte /notes`.

## SQLite, Lua, JavaScript, jq and the editor
Asked as: how do I use sqlite, come uso lua, javascript, edit a file, modificare un file, editor
`!run sqlite3 FILE "SQL"` runs a query (`!run sqlite3 /demo/shop.db "select 1+1;"`), `!run sqlite3 FILE` alone opens its REPL. `!run lua FILE` or `!run lua` (REPL), `!run qjs FILE.js` for JavaScript, `!run jq .version /demo/data.json` for JSON. `!run kibi FILE` opens a text editor (serial console only). REPLs end with Ctrl-D.

## Compiling C
Asked as: how do I compile C, come compilo un programma in C, compilare un file C, C compiler, gcc, cc, compilatore C, build a C program
`cc` is a C compiler (XCC, C11) that makes WASI programs: `!run cc -o /tmp/hello.wasm /tmp/hello.c`, then `!run /tmp/hello.wasm ARGS`. Use absolute paths. Headers are in `/usr/include`, the small libc in `/usr/lib` (stdio, stdlib, string, math without -lm; no threads, sockets or signals); `-O2`, `-c`, `-I DIR`, `-D NAME=V` work as in gcc. An error prints `FILE(LINE): message`, the line and a caret, and exits 1: fix that line and compile again. The agent does the same: write_file the .c, run_wasm `cc` with `-o /PATH.wasm /PATH.c`, then run_wasm the .wasm path. For a long build, `!write /sys/module/ringzero/parameters/wasm_timeout 600` raises the 60 s budget of shell and agent runs. Lua 5.4 was built this way from /usr/src/lua.

## Network
Asked as: is there internet, c'e la rete, network, rete, ping, download a page, scaricare una pagina, ip address, indirizzo ip
With a network card (QEMU: `-netdev user,id=n0 -device virtio-net-pci,netdev=n0`) the system gets an address by DHCP at boot. `!ip` shows the address, `!ip route` the gateway and DNS, `!ping HOST` sends 4 pings (`-c N` for N), `!host NAME` looks a name up, `!curl URL` prints a page over HTTP or HTTPS (certificates checked), `!curl -o PATH URL` saves it, `-L` follows redirects, `-I` shows the headers. Programs open `/dev/tcp/HOST/PORT` or `/dev/tls/HOST/PORT` as a socket; a program the agent runs asks y/N first. `/proc/net/dev` and `/sys/class/net/eth0` show the link. The agent has no network tools.

## Graphical desktop
Asked as: is there a gui, interfaccia grafica, desktop, mouse, panels, pannelli, windows, finestre
`!write /sys/module/ringzero/parameters/gui Y` turns on the GraphicServer (`N` turns it off; off at boot unless the kernel command line has `gui`). The console moves into a center panel with the tabs agent, shell and log; side panels show the system (clock, CPU load, RAM, tok/s), events, the network and files. Click a tab to show it, F1 to F9 pick a tab, double-click a folder in the file strip to open it or a text file to view it (Ctrl-Q closes the viewer). A program that opens `/dev/gs/new` gets its own tab (`!run gsclock`). `!cat /proc/gs/status` shows its state.

## Kernel events
Asked as: events, eventi, disk full, disco pieno, timer, promemoria, remind me, the agent started by itself
`!write /sys/module/ringzero/parameters/events Y` lets the kernel start an agent turn at the prompt by itself: when the disk crosses `event_disk_pct` percent used (default 90; the turn may call ls, cat and rm) or when the timer set with `!write /sys/module/ringzero/parameters/event_timer SECONDS NOTE` expires (uptime, meminfo, cat, read_log). The turn starts with `[kernel event #N ...]`, other tools are refused, changes still ask y/N. `!cat /proc/agentd/events` logs every step. Off by default.

## Keyboard layout
Asked as: how do I change the keyboard layout, come cambio layout tastiera, tastiera italiana, US keyboard
`!kbd it` switches the PS/2 keyboard to the Italian layout, `!kbd us` to the US layout; `!kbd` alone shows the current one. `!set keyboard it` does the same, and the agent can do it ("set the keyboard layout to us"). The serial console is not affected: it sends characters, not key codes.

## Settings
Asked as: how do I change a setting, come cambio le impostazioni, settings list, configurazione
`!set KEY VALUE` changes a setting: temperature (0 = greedy), cores (cores used for inference), keyboard (us or it), think (on or off), compact (percent of context before compaction), snappool (MiB), consolidate (idle seconds, 0 = off), slot (memory slot tokens, 0 = off), constrain (on or off: tool-call grammar), spec (on, off or N from 1 to 15: speculative decoding), gramdraft (on or off), confidence (on or off), seed (sampler RNG), color (on or off: console colors), rounds (tool rounds per question, 1 to 20). On/off settings take on, off, 1, 0, true or false; anything else is refused with an error and the setting keeps its value. A hibernation image keeps temperature, think, constrain, compact, color and rounds; every change of one of these six also writes `/var/lib/ringzero/settings` (one key=value per line), which a boot without a hibernation image loads, so they survive a kernel upgrade. The others go back to their defaults at boot. The agent changes only temperature, cores and keyboard; asked for another setting, it answers with the `!set` command to type.

## Tool round limit
Asked as: the agent stopped calling tools, quanti tool puo usare, round limit, limite di chiamate, the agent gave up
The agent can call up to 10 tools for one question. When the limit is reached the shell prints `[agent] tool round limit (10) reached, answering without tools` and the model answers once more with tool calls blocked, using what it found so far, so every question ends with an answer. `!set rounds N` sets the limit from 1 to 20 (`!set rounds 4` for short turns); the value is kept by hibernation. The default is set when the system is built (`make iso ROUNDS=N`).

## Temperature and thinking
Asked as: how do I make answers deterministic, temperatura, more creative answers, thinking mode, ragionamento
`/temp 0.7` or `!set temperature 0.7` sets the sampling temperature; 0 is greedy (the same question gives the same answer). `/think on` lets the model think before it answers (slower), `/think off` turns it off.

## CPU, cores, memory and uptime
Asked as: how many cores, quanti core, how much RAM, quanta memoria, uptime, da quanto e acceso
`!cpu` shows the CPU model, clock and features; `!cores` the cores online and `!cores N` sets how many are used for inference; `!mem` total and free memory, the model and the engine arena; `!uptime` the time since boot; `!stats` threads, parking, arena and context. The agent answers the same questions with its `meminfo`, `cpuinfo`, `list_cores` and `uptime` tools, which read `/proc/meminfo`, `/proc/cpuinfo`, `/sys/devices/system/cpu` and `/proc/uptime`, or with `cat` on those files.

## Kernel log
Asked as: how do I see the log, vedere il log, errori nel log, kernel messages
`!log` prints the last 20 kernel log lines, `!log N` the last N. The agent reads it with its `read_log` tool ("mostra le ultime 5 righe del log").

## Reading a crash dump
Asked as: the system crashed, il sistema si e bloccato, crash dump, kernel panic, fault dump, where is the crash log, dove trovo il crash
If the kernel hits a fault (a CPU exception, a kernel panic or a stack overflow) it stops every core and prints one fault dump on the screen and the serial line: the fault and its registers or the panic message, a backtrace with function names, what was running (the agent turn, the memory job, a program) and the last 40 log lines. It ends with `end of fault dump ... -> halt`; the system no longer reacts to keys. Reset the machine without powering it off (a reset button or the VM's reset). The next boot logs `crash: the previous boot stopped on a fault` and saves the dump: read it with `!cat /var/lib/ringzero/crash/last.txt`. After a power-off only what the screen or serial log showed remains.

## Saved facts
Asked as: how do I make it remember something, come faccio a fargli ricordare, ricordati, forget a fact, dimenticare
The agent keeps facts about you across reboots: say "ricordati che il mio colore preferito e il verde" and it calls `remember`. `/facts` lists the saved facts (key = value, source, time), `/remember KEY VALUE` saves one yourself, `/forget KEY` deletes one (asks y/N). Saved facts are put in front of the first message of every conversation.

## What the memory system decided
Asked as: how do I see what the memory system decided, cosa ha deciso la memoria, agentd log, why did it remember, memory decisions
`/agentd` shows the memory subsystem (agentd): stores, index, idle queue, consolidation state and the last 10 decisions. `/agentd log N` prints the last N decisions: what went into the memory slot and why (each candidate with its score), facts accepted or rejected with the reason, index saves, file scans and boot cache hits.

## Memory slot and consolidation
Asked as: memory slot, consolidare, consolidation, riassunto della sessione, turn off memory
The first message of every conversation gets a memory slot (`[memory]` lines): saved facts and notes recalled for that message, at most 200 tokens; `!set slot 0` turns it off. After 60 s idle with new turns the agent summarizes the session into an episode and facts (consolidation); `/consolidate` does it now, `!set consolidate N` sets the idle seconds (0 = only by hand). The idle consolidation runs on a second stream, a copy of the conversation, so typing a new question does not stop it: it goes on next to the answer.

## Memory index and search
Asked as: how do I search my notes, cercare nei file, search memory, indice, find a file by meaning
`/search QUERY` returns the top 5 entries of the memory index (files, facts, past statements, episodes, this manual) by meaning, each with its date. `/index stats` shows its size and queue, `/index add TEXT` stores a note (`-d 2026-11-02` dates it), `/index clear` rebuilds it. The agent uses the same index through its `recall` tool ("cerca nei file qualcosa sul latte"). When two records say the same thing, the newer one wins and the older one is left out (it stays on disk). Generic entries and someone else's records rank lower. A CSV file is indexed one row per entry. `/var/lib/ringzero/mem/index.tsv` lists every entry with its date.

## The manual
Asked as: is there a manual, c'e un manuale, documentation, documentazione, man page
`/man TOPIC` searches this manual and prints the best sections, for example `/man ibernare` or `/man python`; `/man` alone lists the section titles. The agent finds the same sections with its `recall` tool.

## Confidence of tool calls
Asked as: what is the confidence line, cosa vuol dire confidence, why does it ask Run it, perche chiede conferma, turn off the confidence question
Every tool call prints a `[confidence]` line: the smallest margin (0 to 1) between the model's best and second choice at the call's decisions (tool name, parameters, values), where it was, and what the kernel does. Below 0.80 a tool that writes (write_file, mkdir, remember, set_setting) asks `Run it? [y/N]` first; only y runs it, any other answer tells the model the call was not run. Any other tool, run_code and run_wasm included, runs with a notice to check its result. `!set confidence off` turns the line and the question off, `!set confidence on` back on (on at every boot). The 0.80 line is set when the system is built (`make iso CONF_ASK=N`, a percent).

## Goal judge
Asked as: what is the judge, cosa fa il judge, turn on the judge, attivare il giudice, judge not done yet, verdetti del judge
The goal judge is a small third model that checks, after a turn with tool calls, whether your request was carried out. It is off by default: `!set judge on` turns it on, `!set judge off` off again (every boot starts off). When it judges a turn not done, the answer stays on screen, a `[judge] not done yet: ...` line follows and the agent gets at most 2 more tool rounds. It never runs after you answered no, after rm, write_file, forget, poweroff or reboot ran, or when the same call ran twice. Each verdict prints a `[judge] P(goal reached) ...` line. `!cat /proc/judge` shows the switch, the model, the threshold, how many turns were judged done, not done or skipped, and the last 64 verdicts. If the system was built without the judge file, `!set judge on` says no judge model is loaded and nothing is judged.

## Speed and benchmarks
Asked as: how fast is it, quanto e veloce, benchmark, tokens per second, speculative decoding
`/bench` runs a 64-token decode benchmark (the conversation is restored after). `/prefill` times the boot prompt prefill. Every answer ends with a `[decode]` line with its tokens per second. `!set spec off` turns speculative decoding off (it speeds up answers that copy text from the conversation), `!set spec N` sets the longest draft. `/multi` decodes up to 4 streams together and alone and prints both speeds (one pass reads the weights once for all of them).

## What ringzero is
Asked as: what is ringzero, cos'e ringzero, which model, quale modello, chi sei
ringzero is an experimental operating system: its own Rust kernel (not Linux), booted by Limine, with a Qwen3.5 language model running inside the kernel (ring 0) as the system agent, and Qwen3-Embedding-0.6B for the memory index. The banner at boot shows the edition (for example `ringzero Qwen35@4b.q4-Qwen3@0.6b`).
