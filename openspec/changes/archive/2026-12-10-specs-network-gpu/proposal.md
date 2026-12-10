## Why
T191 documentation pass: two merged features had no behaviour requirement in the specs. The client network stack
(E8) was only in the shell command table, and the experimental GPU build (T166, T169) only in INFO.md and its
research notes. The specs are the reference for every other surface, so both get requirements written from the code.

## What Changes
- Network commands: DHCP at boot, `!ip`, `!ping`, `!host`, `!curl` and the message without a network device.
- Network files and sockets: /proc/net/dev, /proc/net/route, /sys/class/net/eth0, and /dev/tcp/HOST/PORT and
  /dev/tls/HOST/PORT for WASI programs, with the y/N a program the agent runs gets before it opens one.
- Experimental GPU build: `make iso GPU=1`, the switch /sys/module/nvidia/parameters/enable, and the fallback to
  the CPU engine.
No code changes: the requirements describe what main does.

## Impact
- Specs: shell-commands, unix-tree, build-options.
- Code read: kernel/src/net.rs, kernel/src/http.rs, kernel/src/tls.rs, kernel/src/wasi.rs, kernel/src/procfs.rs,
  kernel/src/sysfs.rs, kernel/src/gpu.rs, kernel/src/llm.rs, Makefile.
