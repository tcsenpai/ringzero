# unix-tree Specification

## Purpose

The file tree every reader sees (the shell, the agent's tools, WASI programs): one mount table for the virtual /proc, /sys, /dev and /etc files and the FAT volume, read-only rules, /etc and /tmp, ringzero's own data under /var/lib/ringzero and the migration of a disk written by ringzero 0.1.

## Requirements

### Requirement: One file tree for every reader
The system SHALL route every path through one mount table in fs.rs (/proc, /sys and /dev virtual, /etc/os-release and /etc/passwd virtual, everything else the FAT volume), so the shell (`!ls`, `!cat`), the agent's ls and cat tools and WASI programs see the same entries and content, and `ls /` SHALL list proc/, sys/ and dev/ next to the FAT entries.
Source: kernel/src/fs.rs mount_of, read, entry, list, ls, open, check_rw; kernel/src/wasm.rs path_open

#### Scenario: Same content
- **WHEN** the user types `!cat /sys/devices/system/cpu/online` and `!run cat /sys/devices/system/cpu/online`
- **THEN** both print the same line, e.g. `0-7`

### Requirement: /sys tree
The system SHALL serve a virtual read-only /sys with class/block/vda/{size (512-byte sectors), ro, device (PCI address)}, bus/pci/devices/<0000:BB:DD.F>/{vendor, device, class, driver} for every function on PCI bus 0, devices/system/cpu/{online, possible, inference, cpuN/role} and power/state (`disk`), one value per file.
Source: kernel/src/sysfs.rs nodes, entry, list, read; kernel/src/procfs.rs pci_scan; kernel/src/blk.rs location, size; kernel/src/smp.rs

#### Scenario: Disk size
- **WHEN** the disk is 2048 MiB and the user types `!cat /sys/class/block/vda/size`
- **THEN** the shell prints 4194304

#### Scenario: Inference cores
- **WHEN** the user types `!set cores 4` and then `!cat /sys/devices/system/cpu/inference`
- **THEN** the shell prints `0-3`

### Requirement: Virtual trees are read-only
Every write, append, truncate, create, mkdir, rm or rename under /proc, /sys (but /sys/power/state and, from the shell or agent, module/ringzero/parameters), /dev (but a write of the data devices and the console), /dev/vda, /etc/os-release or /etc/passwd SHALL fail with `read-only file system` in the shell and the agent tools and with EROFS (69) for a WASI program.
Source: kernel/src/fs.rs ROFS, mount_of, check_rw, write; kernel/src/wasm.rs data_ro, path_open

#### Scenario: Program writes sysfs
- **WHEN** python3 opens /sys/devices/system/cpu/online for writing
- **THEN** the open fails with EROFS and nothing changes

### Requirement: /sys/power/state
A write of `disk` to /sys/power/state SHALL hibernate and power off (the image of `/hibernate`, then `!poweroff`); `mem`, `freeze` and `standby` SHALL fail as not supported (no suspend to RAM) and any other value as an invalid argument (EINVAL 28 for a program).
Source: kernel/src/sysfs.rs POWER, power_write; kernel/src/hib.rs power_disk; kernel/src/fs.rs write; kernel/src/wasm.rs path_open, fd_write

#### Scenario: Hibernate from a program
- **WHEN** the user types `!run python3 -c "open('/sys/power/state','w').write('disk')"`
- **THEN** the log says "hib: disk written to /sys/power/state", the image is saved, the machine powers off and the next boot resumes the conversation

#### Scenario: Suspend to RAM
- **WHEN** the user types `!write /sys/power/state mem`
- **THEN** the shell prints the not-supported error and the machine stays on

### Requirement: Who may write /sys/power/state
The shell's `!write` and a program run from the shell SHALL act at once (the human typed them); the agent's write_file and a program the agent runs SHALL ask y/N first, as the poweroff tool does, and a no SHALL change nothing.
Source: kernel/src/agent.rs fs_tool; kernel/src/wasm.rs fd_write

#### Scenario: The agent asks
- **WHEN** the model calls write_file with path /sys/power/state and content disk
- **THEN** the user is asked y/N, and on no the tool result says the call was not run

### Requirement: /dev data devices
The system SHALL serve /dev/null (reads end at once), /dev/zero (zero bytes), /dev/random and /dev/urandom (RDRAND bytes, else the TSC-seeded generator), all four discarding writes (also the shell's `!write` and the agent's write_file), and a WASI fstat SHALL report them as character devices.
Source: kernel/src/devfs.rs NAMES, writable; kernel/src/fs.rs write; kernel/src/wasm.rs path_open, dev_read, fd_write, fd_filestat_get, Fd

#### Scenario: Random bytes
- **WHEN** the user types `!run head -c 16 /dev/urandom`
- **THEN** 16 bytes are written to the console and the run ends with exit code 0

#### Scenario: Discard
- **WHEN** a program writes 1 MiB to /dev/null
- **THEN** every write returns the full length and nothing is stored

### Requirement: /dev terminal and disk
/dev/tty and /dev/console SHALL be the console for a WASI run from the shell (raw input, writes printed) and not found for an agent run; /dev/vda SHALL be the raw disk, readable by programs as a block device and never writable.
Source: kernel/src/devfs.rs; kernel/src/wasm.rs path_open, tty_read, dev_read; kernel/src/blk.rs read_raw

#### Scenario: Boot sector
- **WHEN** python3 reads 512 bytes from /dev/vda
- **THEN** it gets the FAT boot sector of the disk

### Requirement: Framebuffer info
/dev/fb0 SHALL read as text (size, pitch, bpp and whether the console or the GraphicServer owns the framebuffer) for the shell's `!cat`, the agent's cat and programs; every write to it SHALL fail as on a read-only file system (programs: EROFS).
Source: kernel/src/devfs.rs NAMES, writable; kernel/src/fs.rs virt_read; kernel/src/wasm.rs path_open; kernel/src/gs.rs fb0

#### Scenario: Reading it
- **WHEN** the user types `!cat /dev/fb0`
- **THEN** the output has a `size: WxH` line and `owner: console` with the GUI off

### Requirement: GraphicServer panel files
/dev/gs SHALL list the panels left, events, net and files; reading one SHALL give its size, owner and command format. A write SHALL be a command stream checked whole first: a malformed line SHALL fail it with `invalid argument` (EINVAL) and change nothing. A good write SHALL take the panel until `release`, drawing clipped to it.
Source: kernel/src/devfs.rs; kernel/src/wasm.rs fd_write; kernel/src/gs.rs parse, write_to, info

#### Scenario: A client draws
- **WHEN** the GUI is on and the user types `!run gspanel events`
- **THEN** the events panel shows the program's text and `!cat /proc/gs/status` has `panel events: client`

#### Scenario: Malformed command
- **WHEN** the user types `!write /dev/gs/net rect 40 0 0 1 1 FF0000`
- **THEN** the write fails with `invalid argument: a /dev/gs number is out of range (0 to 65535, slots 0 to 31)` and the panel is unchanged

### Requirement: App tabs
/dev/gs/new SHALL give a program that opens it read-write a new center tab named after the program, shown and focused, at most six at once. Writes SHALL draw on the tab, reads SHALL return its input events. Closing the file or the program's end SHALL remove the tab. /proc/gs/apps SHALL list the open app tabs.
Source: kernel/src/wasm.rs path_open, fd_read, AppTab; kernel/src/gs.rs app_open, app_read, app_close, proc_apps; tools/wasm/gsclock

#### Scenario: A clock in a tab
- **WHEN** the GUI is on and the user types `!run gsclock`, presses `a` and then `q`
- **THEN** a tab `gsclock` shows the clock while it runs, the program prints `last key a` and its line `wasi gsclock` from /proc/gs/apps, and after it ends `!cat /proc/gs/apps` lists no tab

#### Scenario: Events
- **WHEN** a program reads its /dev/gs/new file while the user presses `a` and clicks in the tab
- **THEN** it reads `key a` and `click COL ROW` lines; with no input a read returns 0 bytes after one second

#### Scenario: Ctrl-Q
- **WHEN** a program's app tab is shown and the user presses Ctrl-Q
- **THEN** the program is stopped and its tab removed

### Requirement: Mouse device
/dev/input/mice SHALL give the PS/2 mouse's 3-byte packets (Linux mousedev format) to programs once the GUI switched the mouse on; a read SHALL wait for one packet.
Source: kernel/src/mouse.rs; kernel/src/devfs.rs; kernel/src/wasm.rs fd_read

#### Scenario: Reading packets
- **WHEN** the GUI is on and the user types `!run od -An -tx1 -N6 /dev/input/mice` and moves the mouse
- **THEN** od prints two packets, each starting with a byte that has bit 3 set

### Requirement: Devices are not read by cat
The shell's `!cat` and the agent's cat SHALL refuse a device file other than /dev/null, /dev/fb0, /dev/gs/<panel> and /dev/gs/new with `is a device: read it with a program, e.g. head -c 16 /dev/urandom`, and SHALL print nothing for /dev/null.
Source: kernel/src/fs.rs DEVICE, virt_read, read; kernel/src/agent.rs fs_tool; kernel/src/shell.rs fs_cmd

#### Scenario: Endless device
- **WHEN** the model calls cat with path /dev/zero
- **THEN** the tool result is the `is a device` error

### Requirement: /etc
The system SHALL keep /etc as a FAT directory the shell, the agent and programs may change, SHALL create /etc/hostname with `ringzero` at boot when it is missing and log its first line as `host: NAME (/etc/hostname)` right after the disk mounts.
Source: kernel/src/layout.rs init, hostname; kernel/src/fs.rs mount_of

#### Scenario: Hostname change
- **WHEN** the user types `!write /etc/hostname lab` and reboots
- **THEN** the boot log has the line `host: lab (/etc/hostname)`

### Requirement: Virtual /etc files
The system SHALL serve the read-only virtual files /etc/os-release (NAME, ID, ID_LIKE=unix, VERSION, VERSION_ID, PRETTY_NAME with the edition) and /etc/passwd (`root:x:0:0:root:/:/bin/sh`).
Source: kernel/src/layout.rs etc_virtual; kernel/src/fs.rs mount_of

#### Scenario: os-release
- **WHEN** the user types `!cat /etc/os-release`
- **THEN** the lines include `ID=ringzero` and `ID_LIKE=unix`

### Requirement: /tmp
The system SHALL keep /tmp as a FAT directory, create it at boot when missing, empty it at a boot that does not resume a hibernation image, keep it when an image resumes, and the file indexer SHALL not walk it.
Source: kernel/src/layout.rs init, tmp_clean; kernel/src/hib.rs boot; kernel/src/fs.rs indexed, walk

#### Scenario: Fresh boot
- **WHEN** /tmp/a.txt exists and the user types `/hibernate discard` then `!poweroff` and boots again
- **THEN** /tmp is empty

### Requirement: File indexer skips system trees
The file indexer SHALL walk only the user's files: it SHALL not walk /tmp, /lib, /usr (headers, libraries, sources, licenses), /var/lib/ringzero or the virtual /proc, /sys, /dev and /etc trees.
Source: kernel/src/fs.rs indexed

#### Scenario: License texts stay out of memory
- **WHEN** /usr/share/licenses/sqlite/LICENSE exists and the user asks the agent to search the files for "share freely"
- **THEN** no hit names a path under /usr

### Requirement: ringzero data under /var/lib/ringzero
The system SHALL keep its own files under /var/lib/ringzero (mem/journal.log, mem/facts.log, mem/episodes.log, mem/index.bin, mem/index.tsv, hib/image.bin, bootsnap.bin, layout), and the file indexer SHALL not walk that tree.
Source: kernel/src/layout.rs JOURNAL, FACTS, EPISODES, INDEX, HIB, BOOTSNAP; kernel/src/agentd.rs INDEX_LIST; kernel/src/fs.rs indexed, walk

#### Scenario: Paths in the status
- **WHEN** the user types `/agentd` with a disk mounted
- **THEN** the stores are reported in /var/lib/ringzero/mem

### Requirement: ringzero data is protected from the agent
The agent's write_file, mkdir and rm SHALL fail under /var/lib/ringzero with `permission denied: ringzero's own data (use remember and forget)`; reads stay allowed and the shell keeps full access (`!rm` still asks).
Source: kernel/src/agent.rs fs_tool

#### Scenario: Agent overwrites a store
- **WHEN** the model calls write_file with path /var/lib/ringzero/mem/facts.log
- **THEN** the call fails with `permission denied` and the file is unchanged

### Requirement: Migration of an old disk
At mount, when FAT /sys exists or /var/lib/ringzero/layout is missing, the system SHALL copy /sys/mem/{journal,facts,episodes}.log and index.bin to /var/lib/ringzero/mem/, and any other file under FAT /sys, /proc or /dev to /var/lib/ringzero/legacy/, and verify each copy by size and FNV-1a 64 read back from the disk, never using rename.
Source: kernel/src/layout.rs MOVES, migrate, same; kernel/src/fs.rs RAW, write_parts, read

#### Scenario: Old disk
- **WHEN** a disk with five facts in /sys/mem/facts.log boots the new kernel
- **THEN** `/facts` lists the five facts, FAT /sys is gone and a `layout: migrated` summary line is logged

### Requirement: Migration commit and cleanup
After every copy verifies, the system SHALL write /var/lib/ringzero/layout (`ringzero-layout 2`) and sync, and only then remove the sources, /sys/bootsnap.bin and /sys/hib/image.bin (neither is copied: an older image cannot match the new boot key) and the emptied directories, then sync again.
Source: kernel/src/layout.rs DROPS, migrate; kernel/src/fs.rs rm, sync

#### Scenario: Old hibernation image
- **WHEN** an old disk holds /sys/hib/image.bin
- **THEN** it is removed after the commit marker and the boot starts a fresh conversation

### Requirement: Migration is idempotent and crash-safe
A migration interrupted at any step SHALL end, at a later boot, in the same state as an uninterrupted one: before the commit marker every source stays and verified copies are skipped, after it the removal resumes.
Source: kernel/src/layout.rs migrate, same, halt_at

#### Scenario: Killed after the commit
- **WHEN** the machine stops after the commit marker and before the removals
- **THEN** the next boot removes the sources it finds verified and copies nothing again

### Requirement: Migration that cannot finish
When a migration step fails (disk full, I/O error) the system SHALL keep every source, run agentd without disk stores for this boot with `/agentd` showing `off (layout migration pending: REASON)`, write no boot cache and no hibernation image, and retry at the next boot.
Source: kernel/src/layout.rs init, migrate, pending; kernel/src/agentd.rs init, status; kernel/src/hib.rs save; kernel/src/agent.rs init

#### Scenario: Power cut during the copies
- **WHEN** the machine stops after index.bin was half written to /var/lib/ringzero/mem
- **THEN** the next boot copies it again, verifies it and completes the migration with no record lost

### Requirement: Data written by an older kernel
When the commit marker exists and FAT /sys holds files again (an older kernel booted the disk), the system SHALL copy them to /var/lib/ringzero/legacy/sys-<unix time>/ (the time of the FAT /sys directory, so a retry after a crash uses the same folder), verify and remove them, leave /var/lib/ringzero/mem unchanged and log a warning naming the folder; it SHALL not merge them into the stores on its own (`/agentd merge-legacy` does, on request).
Source: kernel/src/layout.rs migrate

#### Scenario: Back from an older kernel
- **WHEN** an older kernel wrote /sys/mem/journal.log after the migration and the new kernel boots
- **THEN** that journal is in /var/lib/ringzero/legacy/sys-<time>/mem/ and a warning says so

### Requirement: Fault dump and halt
On a CPU exception or a kernel panic the system SHALL stop every CPU, print one fault dump to the serial console and the screen (the exception and its registers or the panic message, a backtrace, the active agent turn, agentd job and program run, the last 40 log lines, then `*** end of fault dump ... -> halt`) and SHALL not resume.
Source: kernel/src/fault.rs; kernel/src/idt.rs; kernel/src/main.rs

#### Scenario: Stack overflow
- **WHEN** kernel code overflows the boot stack, the run stack of a wasm or Python program or an AP stack
- **THEN** it faults on the guard page under that stack at once, and the dump names the stack

### Requirement: Fault dump in /var/lib/ringzero/crash
The system SHALL not write the disk during a fault; it SHALL keep the dump in RAM, and the next boot after a warm reset SHALL write it to /var/lib/ringzero/crash/last.txt and log `crash: the previous boot stopped on a fault; its dump is in /var/lib/ringzero/crash/last.txt`. After a power-off only the console dump remains.
Source: kernel/src/fault.rs boot_save; kernel/src/mem.rs init

#### Scenario: Fault, then a warm reset
- **WHEN** the kernel faults and the machine is reset without a power-off
- **THEN** `!cat /var/lib/ringzero/crash/last.txt` prints the dump the console showed

### Requirement: CPU topology files
The system SHALL serve devices/system/cpu/cpuN/topology/{physical_package_id, core_id, thread_siblings_list, core_cpus_list} in /sys from the topology each CPU reads from CPUID (leaf 0x1F, else 0xB), sibling lists in the Linux cpulist format, and on a hybrid CPU (CPUID leaf 0x1A) devices/cpu_core/cpus (P-cores) and devices/cpu_atom/cpus (E-cores).
Source: kernel/src/sysfs.rs nodes, read, cpulist, hybrid; kernel/src/smp.rs read_topo, topo, core_of, ap_init

#### Scenario: Core siblings
- **WHEN** the CPU has no SMT (a QEMU guest with one thread per core) and the user types `!cat /sys/devices/system/cpu/cpu3/topology/thread_siblings_list`
- **THEN** the shell prints `3`

### Requirement: Per-phase engine thread counts
/sys/module/ringzero/parameters/{prefill,decode,gpu}_threads SHALL set the threads of each batched prefill, each one-token forward and (GPU=1 builds) a GPU turn; 0 means `cores` (defaults 0, 0 or 3/4 of the CPUs in a VM, 1). Excluded workers SHALL sleep in hlt unless `!park off`; results SHALL be bit-identical for every count.
Source: kernel/src/smp.rs phase, apply; kernel/src/engine.rs; kernel/src/llm.rs run, gpu_fwd; kernel/src/sysfs.rs phase_write; engine/smp.asm

#### Scenario: Fewer threads for decode
- **WHEN** the user types `!write /sys/module/ringzero/parameters/decode_threads 4` and `/bench`
- **THEN** the bench line says `cores 4`, `!cores` says `decode 4` and 3 more workers sleep, and the generated tokens are the same as with 8

#### Scenario: Out of range
- **WHEN** the user writes 99 to decode_threads on 8 CPUs
- **THEN** the shell prints `write: invalid argument: more threads than online CPUs (0 = the cores setting)` and the value stays

### Requirement: Function job on the worker pool
The worker pool SHALL run a function over chunks [lo, hi) of a range on every thread in use (job kind 3, `smp::run`), each call writing only its own range's outputs; the memory index's BM25 passes SHALL use it. At boot it SHALL check at every thread count that a 10007-index job writes each index once and log the self-test with PASS.
Source: engine/smp.asm tp_run; kernel/src/smp.rs run, run_selftest; kernel/src/memidx.rs bm25, bm25_tf, bm25_score; kernel/src/main.rs

#### Scenario: Boot log
- **WHEN** the system boots on 8 CPUs
- **THEN** the boot log has the function job self-test line with PASS

### Requirement: Network files
With a network device, /proc/net/dev and /proc/net/route SHALL give the interface counters and the routes in Linux's format, and /sys/class/net/eth0 SHALL hold address, operstate (`up` with a lease, else `dormant`), mtu, device and statistics/{rx,tx}_{bytes,packets}. Without one, /proc/net/dev SHALL hold its header lines only.
Source: kernel/src/procfs.rs read; kernel/src/sysfs.rs nodes, read; kernel/src/net.rs proc_dev, proc_route, sys_eth0

#### Scenario: Link state
- **WHEN** the guest has a DHCP lease and the user types `!cat /sys/class/net/eth0/operstate`
- **THEN** the shell prints `up`

### Requirement: Network sockets for programs
A WASI program SHALL open /dev/tcp/HOST/PORT as a TCP stream and /dev/tls/HOST/PORT as a TLS stream (certificate checked) with read and write on the same fd. A program the agent runs SHALL ask y/N before it opens one, as before a change to the files; `!run` from the shell SHALL not ask.
Source: kernel/src/wasi.rs sock_open, path_open, Fd::Sock; kernel/src/net.rs Tcp; kernel/src/tls.rs Tls

#### Scenario: HTTP from python3
- **WHEN** the user runs python3 with a script that writes a GET request to /dev/tcp/example.com/80 and reads the answer
- **THEN** the script reads `HTTP/1.1 200 OK` and the headers
