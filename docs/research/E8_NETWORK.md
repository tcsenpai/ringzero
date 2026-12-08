# E8: a client network stack (phases 1 to 4)

Goal: ringzero on the network as a client: an address, names, HTTP and HTTPS from the shell, and sockets for
programs, without slowing inference. Risks deferred on purpose (see the end).

## Design

- **NIC:** virtio-net on PCI through virtio-drivers 0.13's raw device. RX buffers (16 x 2 KiB) and the TX buffer
  live in the identity-mapped arena, so the device DMAs to them directly (`NetHal::share` asserts it). A received
  frame is copied out and its buffer posted again at once.
- **Stack:** smoltcp 0.14: DHCP, DNS, ICMP, TCP. DHCP runs at boot for up to 3 s (QEMU answers in a few ms), then
  in the background.
- **Keeping it alive during inference.** A first version gave the network its own core (the last AP, sleeping on
  its TSC-deadline timer between polls). Rejected: it takes a core from inference. Upstream llm.asm's bare-metal
  HTTP server polls its NIC in the per-token callback (`net/http_openai.inc`, "keeps NIC alive"); ringzero does the
  same. `net::tick()` polls at most every 5 ms and is called after every decoded token, after every prefill block
  (main model, embedder, judge), in the shell's idle wait and in the WASI and MicroPython stop checks. It never
  blocks (`try_lock`). Code that waits on the network (`net::wait`) polls itself and checks Ctrl-C every 10 ms.
- **HTTP:** HTTP/1.1, one request per connection, Content-Length, chunked or read-to-close bodies up to 32 MiB,
  redirects with `-L` (at most 5). `curl -o` writes in 64 KiB blocks (fs::write stops at 64 KiB).
- **TLS:** rustls 0.23 without std, unbuffered API, rustls-rustcrypto provider, webpki-roots, RTC clock, RDRAND.
  The RustCrypto crates' SIMD paths do not build for a target without SSE in Rust code (LLVM "Do not know how to
  split the result of this operator"), so `kernel/.cargo/config.toml` forces their software backends
  (`poly1305_force_soft`, `polyval_force_soft`, `aes_force_soft`, `chacha20_force_soft`,
  `curve25519_dalek_backend="serial"`).
- **Programs:** `/dev/tcp/HOST/PORT` and `/dev/tls/HOST/PORT` open as read-write socket streams (WASI filetype 6).
  A program the agent runs asks y/N before it opens one. MicroPython has no file system and stays offline.

## Results (QEMU/KVM on the build box, `-netdev user`, 2B q8 ISO)

| Check | Result |
|---|---|
| DHCP | 10.0.2.15/24, router 10.0.2.2, DNS 10.0.2.3, within the 3 s boot wait |
| `!ping -c 2 10.0.2.2` / `1.1.1.1` | 0.3-0.6 ms / 18-69 ms, 2 of 2 each |
| `!host example.com` | an A record |
| `!curl -I http://example.com`, `!curl http://...`, `!curl https://example.com` | 200, body printed |
| `!curl https://api.github.com/zen` | the text |
| `!curl https://expired.badssl.com` | refused: "certificate expired" |
| `!curl -L -o /gh.html https://github.com` | 539,398 bytes saved |
| `python3` over `/dev/tcp/example.com/80` | `HTTP/1.1 200 OK` and headers |
| `python3` over `/dev/tls/api.github.com/443` | the body of `/zen` |
| boot without a NIC | one log line; `!ip`, `!curl` say "no network device"; `/proc/net/dev` has headers only |
| boot self-tests (2B SELFTEST, grammar, gates, new `http:` parser test) | PASS |

Decode speed, 64-token bench, 6 vCPUs, three interleaved runs each: release 0.1.3 ISO without NIC 32.0 / 31.6 /
26.8 tok/s; this ISO without NIC 28.3 / 30.0 / 29.1; this ISO with NIC 25.4 / 29.2 / 30.8. The spread on this host
(a desktop, other load) is larger than any difference, so no cost from `tick` is visible; a quiet-host bench is
still to do.

## Not done (deferred, as agreed)

1. Agent tools for the network, and training records for them (the systemist models have never seen one).
2. Text read from the network counts as read text for the turn gate (taint), like a file read.
3. A y/N before data leaves the machine (POST, upload, a socket write by an agent-run program after its open).
4. Drivers for real NICs (upstream has e1000, and open PRs for RTL8168 and I219).
5. Server side (listen), IPv6, a resolv.conf file.
