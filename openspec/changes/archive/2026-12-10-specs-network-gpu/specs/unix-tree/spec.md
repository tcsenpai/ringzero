## ADDED Requirements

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
