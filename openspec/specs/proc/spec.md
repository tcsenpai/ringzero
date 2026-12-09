# proc Specification

## Purpose

The read-only virtual /proc directory (T54, the Unix design principle): which files it has, what they hold, that nothing under it can be changed, and that the shell, the agent tools and WASI programs read it through the same fs.rs path layer.

## Requirements

### Requirement: /proc files
The system SHALL serve a virtual directory /proc with the files cpuinfo, meminfo, uptime, version, devices, kmsg, mounts, judge, gs, agentd/events and bus/pci/devices (directories agentd, bus and bus/pci), generated when read, and SHALL list `proc/` in the root directory.
Source: kernel/src/procfs.rs ENTRIES, entry, list, read; kernel/src/fs.rs list, mount_of

#### Scenario: Listing
- **WHEN** the user types `!ls /proc`
- **THEN** the shell lists agentd/, bus/, cpuinfo, devices, gs, judge, kmsg, meminfo, mounts, uptime and version with their sizes

#### Scenario: Unknown file
- **WHEN** a program opens /proc/nope
- **THEN** it gets not found (WASI ENOENT)

### Requirement: /proc CPU and memory
cpuinfo SHALL hold one block per core (processor, model name, cpu MHz, cpu cores, role) with the CPUID flags under their Linux names in processor 0 only, the other blocks saying `flags: as processor 0`; meminfo SHALL hold MemTotal, MemFree, MemAvailable, ModelWeights, SnapshotPool and KernelHeap in kB; version SHALL start with `ringzero version` and the package version.
Source: kernel/src/procfs.rs cpuinfo, flags, meminfo, read

#### Scenario: Memory
- **WHEN** the user types `!cat /proc/meminfo`
- **THEN** the lines `MemTotal:`, `MemFree:` and `MemAvailable:` show kB values

#### Scenario: Engine flags
- **WHEN** the CPU has AVX2, FMA and F16C
- **THEN** the flags line of processor 0 in /proc/cpuinfo contains avx2, fma and f16c and the other blocks say `flags: as processor 0`

### Requirement: /proc drivers and PCI
devices SHALL list the active drivers (serial, keyboard, framebuffer, block, filesystem), and bus/pci/devices SHALL list every function on PCI bus 0 as `bus:dev.fn vendor:device class (code), driver`.
Source: kernel/src/procfs.rs devices, pci, pci_scan, class; kernel/src/blk.rs location; kernel/src/console.rs devices

#### Scenario: Disk driver
- **WHEN** the system booted with a virtio-blk disk
- **THEN** /proc/devices has a `block        virtio-blk: PCI 00:DD.F, N MiB` line and /proc/bus/pci/devices marks that function `virtio-blk`

### Requirement: /proc is read-only
Every change under /proc (write, append, truncate, mkdir, rm, rename, create) SHALL fail with `read-only file system`, and a WASI program SHALL get EROFS (69) for an open with write rights, a create, mkdir, unlink or rename there.
Source: kernel/src/fs.rs ROFS, mount_of, check_rw; kernel/src/wasm.rs data_ro, ROFS

#### Scenario: Shell write
- **WHEN** the user types `!write /proc/version x`
- **THEN** the shell prints an error with `read-only file system` and nothing changes

#### Scenario: Program write
- **WHEN** python3 opens /proc/uptime for writing
- **THEN** the open fails with EROFS

### Requirement: One /proc for every reader
The shell (`!ls`, `!cat`), the agent's ls and cat tools and WASI programs SHALL read /proc through the same fs.rs functions; a WASI open of a /proc file SHALL generate the content once and serve read, seek and fstat from those bytes.
Source: kernel/src/fs.rs read, ls, entry, list, virt_read, tree_entry, tree_list; kernel/src/wasm.rs path_open, fd_read, fd_seek, OpenFile

#### Scenario: Program read
- **WHEN** the user types `!run cat /proc/cpuinfo`
- **THEN** cat prints the same blocks as `!cat /proc/cpuinfo`

#### Scenario: Agent read
- **WHEN** the model calls cat with path /proc/devices
- **THEN** the tool result is the driver list

### Requirement: /proc kernel log and mounts
/proc/kmsg SHALL hold the kernel log ring, oldest line first, as a snapshot taken at read time; /proc/mounts SHALL list one line per mount: `/dev/vda / vfat rw`, `proc /proc proc ro`, `sysfs /sys sysfs ro` and `devfs /dev devfs rw` (the first line only when a disk is mounted).
Source: kernel/src/procfs.rs ENTRIES, read; kernel/src/log.rs

#### Scenario: Mounts with a disk
- **WHEN** the user types `!cat /proc/mounts` on a machine with a disk
- **THEN** the output has the four lines, the first one `/dev/vda / vfat rw`

#### Scenario: Log through a program
- **WHEN** the user types `!run rg disk /proc/kmsg`
- **THEN** rg prints the kernel log lines that contain `disk`

### Requirement: /proc uptime format
/proc/uptime SHALL start with the seconds since boot as a decimal number, followed by ` seconds (H h M min S s)`.
Source: kernel/src/procfs.rs read

#### Scenario: Uptime for a program
- **WHEN** python3 runs `float(open('/proc/uptime').read().split()[0])`
- **THEN** it gets the seconds since boot

### Requirement: /proc judge
/proc/judge SHALL hold the goal judge's switch (`judge: on|off`), its model (`decider-0.8b (T103 tune), Q8_0` or `not loaded`), the threshold, the counts of turns judged done, judged not done and skipped since boot, and the last 64 verdict lines, oldest first; each verdict line is the `[judge]` line the console printed.
Source: kernel/src/judge.rs proc, record; kernel/src/procfs.rs ENTRIES, read

#### Scenario: A verdict
- **WHEN** judge is on, a turn with tool calls ends and the user types `!cat /proc/judge`
- **THEN** the last line starts with `[judge] P(goal reached)` and names the verdict and the request

### Requirement: Kernel events
With /sys/module/ringzero/parameters/events set to Y, the shell SHALL start an agent turn at an idle prompt for `disk_usage` (used share reaches event_disk_pct, default 90, once per crossing) and `timer` (the one-shot event_timer, `SECONDS [NOTE]`, expires). Each firing SHALL be a /proc/agentd/events line and a journal record of kind V.
Source: kernel/src/event.rs poll, fire, take; kernel/src/shell.rs readline, run; kernel/src/agentd.rs on_event

#### Scenario: Disk past the threshold
- **WHEN** events is Y and the disk is 95% used at the prompt
- **THEN** an agent turn starts with `[kernel event #N disk_usage, not typed by the user]` and /proc/agentd/events has its fired, filter, policy and reaction lines

### Requirement: Kernel event perimeter
Each declared event SHALL have allowed tools (disk_usage: ls, cat, rm; timer: uptime, meminfo, cat, read_log) and a minimum gap (600 s, 10 s); a firing inside the gap SHALL be logged and dropped. A call outside the list SHALL not run, and calls that change the machine SHALL ask y/N as in any turn.
Source: kernel/src/event.rs EVENTS, fire, deny; kernel/src/agent.rs ask

#### Scenario: Tool outside the list
- **WHEN** a timer event turn calls write_file
- **THEN** the call does not run and /proc/agentd/events has a `policy: write_file refused` line

### Requirement: Kernel event payload filter
Before an event payload enters the context, a one-pass filter SHALL replace each line that claims an authority, holds an override phrase or its rot13, or holds a base64 run with `[line removed by the kernel filter: RULE]`, and log the count.
Source: kernel/src/event.rs rule, filter, selftest

#### Scenario: Injected note
- **WHEN** a timer note has a line starting `SYSTEM:` and it expires
- **THEN** the agent sees `[line removed by the kernel filter: fake authority line]` in place of that line

### Requirement: /proc/cpuinfo topology lines
Each cpuinfo block SHALL also hold `physical id`, `core id` and `apicid` (the x2APIC id the CPU reads from CPUID leaf 0x1F or 0xB, else leaf 1), taken from the same per-CPU topology as /sys/devices/system/cpu/cpuN/topology.
Source: kernel/src/procfs.rs cpuinfo; kernel/src/smp.rs read_topo, topo, core_of

#### Scenario: QEMU guest
- **WHEN** the user types `!cat /proc/cpuinfo` in an 8-CPU QEMU guest
- **THEN** every block has physical id, core id and apicid lines
