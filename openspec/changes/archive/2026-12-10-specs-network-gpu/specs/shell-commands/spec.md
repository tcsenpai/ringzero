## ADDED Requirements

### Requirement: Network commands
With a virtio-net device the kernel SHALL ask for a DHCP lease at boot, wait for it up to 3 s and keep asking in the background. `!ip [addr|route]` SHALL print the address, link and counters or the default route and DNS servers, `!ping HOST [-c N]` SHALL send N ICMP echoes (4 by default) and `!host NAME` SHALL print the DNS A record. Without a network device each of them SHALL say so and do nothing.
Source: kernel/src/net.rs init, shell_cmd, ip, ping, resolve

#### Scenario: No network device
- **WHEN** QEMU has no virtio-net device and the user types `!ip`
- **THEN** the shell prints `[net] no network device (start QEMU with -netdev user,id=n0 -device virtio-net-pci,netdev=n0)`

### Requirement: curl command
`!curl [-L] [-I] [-o PATH] URL` SHALL do an HTTP or HTTPS GET (HEAD with -I), print the body or save it to PATH, and follow redirects, at most 5, only with -L. HTTPS SHALL check the server's certificate against the built-in Mozilla roots and refuse the connection when the check fails.
Source: kernel/src/http.rs shell_cmd, get, request; kernel/src/tls.rs config

#### Scenario: Redirect without -L
- **WHEN** a URL answers 301 and the user types `!curl URL`
- **THEN** the shell prints `[curl] 301 ...: redirect to LOCATION (add -L to follow)` and no body
