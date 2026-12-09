// E8: networking. virtio-net on PCI (virtio-drivers' raw device, buffers in the identity-mapped arena) under
// smoltcp: IPv4 by DHCP, ICMP, DNS, TCP. Polled, like the disk.
//
// Inference keeps the BSP busy for seconds, and a network nobody polls stops answering (ARP, DHCP renewals,
// TCP ACKs). As upstream llm.asm does (http_openai.inc polls the NIC in its per-token callback), `tick` polls at
// most every TICK_US and is called between decode tokens, between prefill blocks, in the shell's idle wait and
// in the WASI / MicroPython stop checks: no core is taken from inference. Code that waits on the network polls
// itself (`wait`).
use crate::blk::{KHal, PortCam};
use crate::{klog, print, println, smp};
use alloc::vec;
use alloc::vec::Vec;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::phy::{self, Checksum, ChecksumCapabilities, DeviceCapabilities, Medium};
use smoltcp::socket::{dhcpv4, dns, icmp};
use smoltcp::time::Instant;
use smoltcp::wire::{EthernetAddress, HardwareAddress, Icmpv4Packet, Icmpv4Repr, IpAddress, IpCidr, Ipv4Address, Ipv4Cidr};
use spin::Mutex;
use virtio_drivers::device::net::VirtIONetRaw;
use virtio_drivers::transport::pci::bus::{Command, PciRoot};
use virtio_drivers::transport::pci::{virtio_device_type, PciTransport};
use virtio_drivers::transport::DeviceType;
use virtio_drivers::{BufferDirection, Hal, PhysAddr, PAGE_SIZE};

const QS: usize = 16; // virtqueue size, one RX buffer per slot
const BUF: usize = 2048; // > 1514-byte frame + 12-byte virtio header
const MTU: usize = 1500;

// ---- HAL: like blk's, but every shared buffer already lives in the arena (phys == virt), no bounce ----

pub struct NetHal;

unsafe impl Hal for NetHal {
    fn dma_alloc(pages: usize, dir: BufferDirection) -> (PhysAddr, NonNull<u8>) {
        KHal::dma_alloc(pages, dir)
    }
    unsafe fn dma_dealloc(p: PhysAddr, v: NonNull<u8>, pages: usize) -> i32 {
        unsafe { KHal::dma_dealloc(p, v, pages) }
    }
    unsafe fn mmio_phys_to_virt(paddr: PhysAddr, size: usize) -> NonNull<u8> {
        unsafe { KHal::mmio_phys_to_virt(paddr, size) }
    }
    unsafe fn share(buf: NonNull<[u8]>, _dir: BufferDirection) -> PhysAddr {
        let a = buf.as_ptr() as *mut u8 as usize;
        assert!(crate::mem::in_arena(a as u64, buf.len() as u64), "net: DMA buffer outside the arena");
        a as PhysAddr
    }
    unsafe fn unshare(_p: PhysAddr, _buf: NonNull<[u8]>, _dir: BufferDirection) {}
}

type Raw = VirtIONetRaw<NetHal, PciTransport, QS>;

/// Packet and byte counters (/proc/net/dev, /sys/class/net/eth0/statistics).
#[derive(Clone, Copy, Default)]
pub struct Stats {
    pub rx_packets: u64,
    pub rx_bytes: u64,
    pub rx_dropped: u64,
    pub tx_packets: u64,
    pub tx_bytes: u64,
    pub tx_errors: u64,
}

struct Dev {
    raw: Raw,
    rx: usize,            // QS buffers of BUF bytes in the arena
    tx: usize,            // one BUF buffer in the arena
    slot_of: [u8; QS],    // virtqueue token -> RX buffer
    stats: Stats,
}

impl Dev {
    fn rxbuf(&self, i: usize) -> &'static mut [u8] {
        unsafe { core::slice::from_raw_parts_mut((self.rx + i * BUF) as *mut u8, BUF) }
    }
    fn post(&mut self, i: usize) {
        let b = self.rxbuf(i);
        match unsafe { self.raw.receive_begin(b) } {
            Ok(t) => self.slot_of[t as usize] = i as u8,
            Err(e) => klog!(b'E', "net: RX post failed: {:?}", e),
        }
    }
}

pub struct RxT(Vec<u8>);
pub struct TxT<'a>(&'a mut Dev);

impl phy::RxToken for RxT {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(&self.0)
    }
}

impl phy::TxToken for TxT<'_> {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let d = self.0;
        let buf = unsafe { core::slice::from_raw_parts_mut(d.tx as *mut u8, BUF) };
        let h = d.raw.fill_buffer_header(buf).unwrap_or(0);
        let r = f(&mut buf[h..h + len]);
        // header and frame in one arena buffer (send() would add its own header from the stack); wait for the
        // device to take it before the buffer is reused (QEMU completes at once)
        let frame = &buf[..h + len];
        let ok = match unsafe { d.raw.transmit_begin(frame) } {
            Ok(t) => {
                let end = smp::rdtsc() + smp::us_to_tsc(100_000);
                while d.raw.poll_transmit() != Some(t) && smp::rdtsc() < end {
                    core::hint::spin_loop();
                }
                unsafe { d.raw.transmit_complete(t, frame) }.is_ok()
            }
            Err(_) => false,
        };
        if ok {
            d.stats.tx_packets += 1;
            d.stats.tx_bytes += len as u64;
        } else {
            d.stats.tx_errors += 1;
        }
        r
    }
}

impl phy::Device for Dev {
    type RxToken<'a> = RxT;
    type TxToken<'a> = TxT<'a>;
    fn receive(&mut self, _t: Instant) -> Option<(RxT, TxT<'_>)> {
        let tok = self.raw.poll_receive()?;
        let i = self.slot_of[tok as usize] as usize;
        let b = self.rxbuf(i);
        let r = unsafe { self.raw.receive_complete(tok, b) };
        // copy out and give the buffer straight back: the device never runs out of RX slots
        let frame = r.ok().map(|(h, l)| b[h..h + l].to_vec());
        self.post(i);
        match frame {
            Some(f) => {
                self.stats.rx_packets += 1;
                self.stats.rx_bytes += f.len() as u64;
                Some((RxT(f), TxT(self)))
            }
            None => {
                self.stats.rx_dropped += 1;
                None
            }
        }
    }
    fn transmit(&mut self, _t: Instant) -> Option<TxT<'_>> {
        Some(TxT(self))
    }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut c = DeviceCapabilities::default();
        c.medium = Medium::Ethernet;
        c.max_transmission_unit = MTU + 14;
        c.max_burst_size = Some(1);
        c
    }
}

// ---- the interface ----

/// What DHCP gave us (None until the first lease).
#[derive(Clone, Copy)]
pub struct Lease {
    pub addr: Ipv4Cidr,
    pub router: Option<Ipv4Address>,
    pub dns: [Option<Ipv4Address>; 3],
    pub since_ms: u64,
}

pub struct Net {
    dev: Dev,
    pub iface: Interface,
    pub sockets: SocketSet<'static>,
    dhcp: SocketHandle,
    pub mac: [u8; 6],
    pub lease: Option<Lease>,
    pub pci: (u8, u8),
}

pub static NET: Mutex<Option<Net>> = Mutex::new(None);
static LAST: AtomicU64 = AtomicU64::new(0);
/// Fewest microseconds between two `tick` polls.
const TICK_US: u64 = 5_000;
static INTR: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// True once after a `wait` that Ctrl-C ended.
pub fn take_intr() -> bool {
    INTR.swap(false, Relaxed)
}

pub fn now() -> Instant {
    Instant::from_micros(smp::tsc_to_us(smp::rdtsc()) as i64)
}

fn seed() -> u64 {
    let mut v = 0u64;
    // RDRAND when the CPU has it, else the TSC
    if unsafe { core::arch::x86_64::__cpuid(1) }.ecx & (1 << 30) != 0 {
        for _ in 0..10 {
            let ok: u8;
            unsafe { core::arch::asm!("rdrand {0}; setc {1}", out(reg) v, out(reg_byte) ok, options(nomem, nostack)) };
            if ok == 1 {
                return v;
            }
        }
    }
    smp::rdtsc() ^ 0x9E37_79B9_7F4A_7C15
}

impl Net {
    pub fn poll(&mut self) {
        LAST.store(smp::rdtsc(), Relaxed);
        let t = now();
        self.iface.poll(t, &mut self.dev, &mut self.sockets);
        let ev = self.sockets.get_mut::<dhcpv4::Socket>(self.dhcp).poll();
        match ev {
            Some(dhcpv4::Event::Configured(c)) => {
                self.iface.update_ip_addrs(|a| {
                    a.clear();
                    let _ = a.push(IpCidr::Ipv4(c.address));
                });
                match c.router {
                    Some(r) => {
                        let _ = self.iface.routes_mut().add_default_ipv4_route(r);
                    }
                    None => self.iface.routes_mut().remove_default_ipv4_route().map(|_| ()).unwrap_or(()),
                }
                let mut dns = [None; 3];
                for (i, s) in c.dns_servers.iter().take(3).enumerate() {
                    dns[i] = Some(*s);
                }
                klog!(b'I', "net:  DHCP lease {} router {} dns {}", c.address,
                    c.router.map(|r| alloc::format!("{}", r)).unwrap_or_else(|| "none".into()),
                    dns.iter().flatten().map(|d| alloc::format!("{}", d)).collect::<Vec<_>>().join(","));
                self.lease = Some(Lease { addr: c.address, router: c.router, dns, since_ms: crate::log::ms_since_boot() });
            }
            Some(dhcpv4::Event::Deconfigured) => {
                klog!(b'W', "net:  DHCP lease lost");
                self.iface.update_ip_addrs(|a| a.clear());
                self.iface.routes_mut().remove_default_ipv4_route();
                self.lease = None;
            }
            None => {}
        }
    }
    pub fn stats(&self) -> Stats {
        self.dev.stats
    }
    pub fn dns_servers(&self) -> Vec<IpAddress> {
        self.lease.map(|l| l.dns.iter().flatten().map(|a| IpAddress::Ipv4(*a)).collect()).unwrap_or_default()
    }
}

/// Probe the NIC and start DHCP. BSP, after smp::start (map_mmio: only the BSP touches the BARs).
pub fn init() {
    let mut root = PciRoot::new(PortCam);
    let Some((df, _)) = root.enumerate_bus(0).find(|(_, i)| virtio_device_type(i) == Some(DeviceType::Network)) else {
        klog!(b'I', "net:  no virtio-net device (QEMU: -netdev user,id=n0 -device virtio-net-pci,netdev=n0)");
        return;
    };
    root.set_command(df, Command::IO_SPACE | Command::MEMORY_SPACE | Command::BUS_MASTER);
    let t = match PciTransport::new::<NetHal, _>(&mut root, df) {
        Ok(t) => t,
        Err(e) => return klog!(b'E', "net:  virtio-net transport error {:?}", e),
    };
    let raw = match Raw::new(t) {
        Ok(r) => r,
        Err(e) => return klog!(b'E', "net:  virtio-net init failed: {:?}", e),
    };
    let rx = crate::blk::arena_pages(QS * BUF / PAGE_SIZE);
    let tx = crate::blk::arena_pages(BUF.div_ceil(PAGE_SIZE));
    let mac = raw.mac_address();
    let mut dev = Dev { raw, rx, tx, slot_of: [0; QS], stats: Stats::default() };
    for i in 0..QS {
        dev.post(i);
    }
    let mut cfg = Config::new(HardwareAddress::Ethernet(EthernetAddress(mac)));
    cfg.random_seed = seed();
    let iface = Interface::new(cfg, &mut dev, now());
    let mut sockets = SocketSet::new(vec![]);
    let dhcp = sockets.add(dhcpv4::Socket::new());
    klog!(b'I', "net:  virtio-net at PCI 00:{:02x}.{}, MAC {}, DHCP started", df.device, df.function, mac_str(mac));
    *NET.lock() = Some(Net { dev, iface, sockets, dhcp, mac, lease: None, pci: (df.device, df.function) });
    // up to 3 s for the lease, so the shell starts with an address (QEMU's user network answers in a few ms)
    if wait(3000, |n| n.lease.map(|_| ())).is_none() {
        klog!(b'W', "net:  no DHCP lease yet, still asking in the background");
    }
}

/// Keep the network alive from busy code: poll if the last poll is older than TICK_US. Cheap when not due
/// (one TSC read), never blocks (try_lock: whoever holds NET is polling anyway).
#[inline]
pub fn tick() {
    let t = smp::rdtsc();
    if t.wrapping_sub(LAST.load(Relaxed)) < smp::us_to_tsc(TICK_US) {
        return;
    }
    if let Some(mut g) = NET.try_lock() {
        if let Some(n) = g.as_mut() {
            n.poll();
        }
    }
}

/// Run `f` on the interface (polling first when there is no net core). None = no NIC.
pub fn with<R>(f: impl FnOnce(&mut Net) -> R) -> Option<R> {
    let mut g = NET.lock();
    let n = g.as_mut()?;
    n.poll();
    Some(f(n))
}

/// Poll until `f` returns Some, `ms` passes or Ctrl-C.
pub fn wait<T>(ms: u64, mut f: impl FnMut(&mut Net) -> Option<T>) -> Option<T> {
    let end = smp::rdtsc() + smp::us_to_tsc(ms * 1000);
    let mut next_key = 0;
    loop {
        if let Some(r) = with(&mut f)? {
            return Some(r);
        }
        let t = smp::rdtsc();
        if t >= end {
            return None;
        }
        if t >= next_key {
            next_key = t + smp::us_to_tsc(10_000); // a port read is a VM exit: every 10 ms
            if crate::shell::poll_intr() {
                INTR.store(true, Relaxed);
                return None;
            }
        }
        let pause = t + smp::us_to_tsc(200);
        while smp::rdtsc() < pause {
            core::hint::spin_loop();
        }
    }
}

// ---- ping (ICMP echo) ----

/// One echo request to `to`; the round trip in microseconds, None on timeout or Ctrl-C.
pub fn ping_once(to: Ipv4Address, seq: u16, timeout_ms: u64) -> Option<u64> {
    let ident = 0x5230u16; // "R0"
    let h = with(|n| {
        let s = icmp::Socket::new(
            icmp::PacketBuffer::new(vec![icmp::PacketMetadata::EMPTY; 4], vec![0; 1024]),
            icmp::PacketBuffer::new(vec![icmp::PacketMetadata::EMPTY; 4], vec![0; 1024]),
        );
        let h = n.sockets.add(s);
        let s = n.sockets.get_mut::<icmp::Socket>(h);
        let _ = s.bind(icmp::Endpoint::Ident(ident));
        let data = [0x52u8; 32];
        let repr = Icmpv4Repr::EchoRequest { ident, seq_no: seq, data: &data };
        if let Ok(buf) = s.send(repr.buffer_len(), IpAddress::Ipv4(to)) {
            let mut p = Icmpv4Packet::new_unchecked(buf);
            repr.emit(&mut p, &ChecksumCapabilities::default());
        }
        h
    })?;
    let t0 = smp::rdtsc();
    let r = wait(timeout_ms, |n| {
        let s = n.sockets.get_mut::<icmp::Socket>(h);
        while let Ok((buf, _from)) = s.recv() {
            if let Ok(p) = Icmpv4Packet::new_checked(buf) {
                let mut cc = ChecksumCapabilities::default();
                cc.icmpv4 = Checksum::None;
                if let Ok(Icmpv4Repr::EchoReply { ident: i, seq_no, .. }) = Icmpv4Repr::parse(&p, &cc) {
                    if i == ident && seq_no == seq {
                        return Some(smp::tsc_to_us(smp::rdtsc() - t0));
                    }
                }
            }
        }
        None
    });
    with(|n| n.sockets.remove(h));
    r
}

// ---- DNS ----

/// A name or a dotted IPv4 literal to an IPv4 address (A record), None on failure or timeout.
pub fn resolve(name: &str, timeout_ms: u64) -> Result<Ipv4Address, &'static str> {
    if let Ok(a) = name.parse::<Ipv4Address>() {
        return Ok(a);
    }
    if name == "localhost" {
        return Ok(Ipv4Address::new(127, 0, 0, 1));
    }
    let (h, q) = with(|n| {
        let servers = n.dns_servers();
        if servers.is_empty() {
            return Err("no DNS server (no DHCP lease yet)");
        }
        let h = n.sockets.add(dns::Socket::new(&servers, vec![]));
        let cx = n.iface.context();
        let s = n.sockets.get_mut::<dns::Socket>(h);
        match s.start_query(cx, name, smoltcp::wire::DnsQueryType::A) {
            Ok(q) => Ok((h, q)),
            Err(_) => {
                n.sockets.remove(h);
                Err("bad host name")
            }
        }
    }).ok_or("no network device")??;
    let r = wait(timeout_ms, |n| {
        match n.sockets.get_mut::<dns::Socket>(h).get_query_result(q) {
            Ok(v) => Some(v.iter().find_map(|a| match a {
                IpAddress::Ipv4(a) => Some(*a),
                #[allow(unreachable_patterns)]
                _ => None,
            }).ok_or("no IPv4 address for that name")),
            Err(dns::GetQueryResultError::Pending) => None,
            Err(dns::GetQueryResultError::Failed) => Some(Err("name not found")),
        }
    });
    with(|n| n.sockets.remove(h));
    r.unwrap_or(Err("DNS timeout"))
}

/// aa:bb:cc:dd:ee:ff, as Linux prints it.
pub fn mac_str(m: [u8; 6]) -> alloc::string::String {
    alloc::format!("{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}", m[0], m[1], m[2], m[3], m[4], m[5])
}

// ---- files: /proc/net/*, /sys/class/net/eth0/* ----

/// /proc/net/dev: Linux's two header lines, then one line per interface (bytes, packets, errs, drop).
pub fn proc_dev(o: &mut alloc::string::String) {
    use core::fmt::Write;
    let _ = writeln!(o, "Inter-|   Receive                    |  Transmit\n face |bytes    packets errs drop  |bytes    packets errs drop");
    if let Some(s) = NET.lock().as_ref().map(|n| n.stats()) {
        let _ = writeln!(o, "  eth0: {} {} 0 {}  {} {} {} 0", s.rx_bytes, s.rx_packets, s.rx_dropped, s.tx_bytes, s.tx_packets, s.tx_errors);
    }
}

/// /proc/net/route: destination, gateway and mask in plain dotted form (Linux prints hex; the model reads this).
pub fn proc_route(o: &mut alloc::string::String) {
    use core::fmt::Write;
    let _ = writeln!(o, "Iface Destination Gateway Netmask");
    if let Some(l) = NET.lock().as_ref().and_then(|n| n.lease) {
        if let Some(r) = l.router {
            let _ = writeln!(o, "eth0 0.0.0.0 {} 0.0.0.0", r);
        }
        let _ = writeln!(o, "eth0 {} 0.0.0.0 {}", l.addr.network().address(), l.addr.netmask());
    }
}

/// /sys/class/net/eth0/<key>, None for an unknown key or no NIC.
pub fn sys_eth0(key: &str) -> Option<alloc::string::String> {
    let g = NET.lock();
    let n = g.as_ref()?;
    let s = n.stats();
    Some(match key {
        "address" => mac_str(n.mac),
        "operstate" => (if n.lease.is_some() { "up" } else { "dormant" }).into(),
        "mtu" => alloc::format!("{}", MTU),
        "statistics/rx_bytes" => alloc::format!("{}", s.rx_bytes),
        "statistics/rx_packets" => alloc::format!("{}", s.rx_packets),
        "statistics/tx_bytes" => alloc::format!("{}", s.tx_bytes),
        "statistics/tx_packets" => alloc::format!("{}", s.tx_packets),
        "device" => alloc::format!("0000:00:{:02x}.{}", n.pci.0, n.pci.1),
        _ => return None,
    })
}

/// T76b, the GUI's network panel: Some(None) without a NIC, else the lease and the byte counters (rx, tx). None while
/// the stack is in use: the GUI never waits on it (try_lock).
pub fn panel() -> Option<Option<(Option<Lease>, u64, u64)>> {
    let g = NET.try_lock()?;
    Some(g.as_ref().map(|n| (n.lease, n.stats().rx_bytes, n.stats().tx_bytes)))
}

/// The files under /sys/class/net/eth0 (empty without a NIC).
pub const SYS_KEYS: [&str; 8] = ["address", "operstate", "mtu", "device", "statistics/rx_bytes", "statistics/rx_packets",
    "statistics/tx_bytes", "statistics/tx_packets"];

pub fn present() -> bool {
    NET.lock().is_some()
}

/// PCI (device, function) of the NIC, for /proc/bus/pci/devices.
pub fn location() -> Option<(u8, u8)> {
    NET.lock().as_ref().map(|n| n.pci)
}

// ---- shell: !ip, !ping, !host ----

pub fn shell_cmd(name: &str, arg: &str) {
    if !present() {
        println!("[net] no network device (start QEMU with -netdev user,id=n0 -device virtio-net-pci,netdev=n0)");
        return;
    }
    match name {
        "ip" => ip(arg),
        "ping" => ping(arg),
        "host" => match arg.split_whitespace().next() {
            None => println!("usage: !host NAME"),
            Some(h) => match resolve(h, 5000) {
                Ok(a) => println!("{} has address {}", h, a),
                Err(e) => println!("[net] {}: {}", h, e),
            },
        },
        _ => {}
    }
}

fn ip(arg: &str) {
    let Some((mac, lease, st)) = with(|n| (n.mac, n.lease, n.stats())) else { return };
    match arg.trim() {
        "" | "a" | "addr" | "address" => {
            println!("1: lo: <LOOPBACK,UP> mtu 65536\n    inet 127.0.0.1/8");
            println!("2: eth0: <BROADCAST,{}> mtu {}\n    link/ether {}", if lease.is_some() { "UP" } else { "NO-CARRIER" },
                MTU, mac_str(mac));
            match lease {
                Some(l) => println!("    inet {} dynamic (DHCP, {} s ago)", l.addr, (crate::log::ms_since_boot() - l.since_ms) / 1000),
                None => println!("    no address yet (DHCP pending)"),
            }
            println!("    RX {} packets {} bytes, TX {} packets {} bytes", st.rx_packets, st.rx_bytes, st.tx_packets, st.tx_bytes);
        }
        "r" | "route" => {
            let mut o = alloc::string::String::new();
            proc_route(&mut o);
            for l in o.lines().skip(1) {
                let f: Vec<&str> = l.split_whitespace().collect();
                if f.get(1) == Some(&"0.0.0.0") {
                    println!("default via {} dev eth0", f[2]);
                } else if f.len() == 4 {
                    println!("{}/{} dev eth0", f[1], f[3]);
                }
            }
            for d in with(|n| n.dns_servers()).unwrap_or_default() {
                println!("nameserver {}", d);
            }
        }
        _ => println!("usage: !ip [addr|route]"),
    }
}

fn ping(arg: &str) {
    let mut host = None;
    let mut count = 4u16;
    let mut it = arg.split_whitespace();
    while let Some(a) = it.next() {
        if a == "-c" {
            count = it.next().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 100);
        } else {
            host = Some(a);
        }
    }
    let Some(host) = host else { return println!("usage: !ping HOST [-c N]") };
    let to = match resolve(host, 5000) {
        Ok(a) => a,
        Err(e) => return println!("[net] {}: {}", host, e),
    };
    println!("PING {} ({}): 32 data bytes", host, to);
    let (mut ok, mut sum, mut min, mut max) = (0u16, 0u64, u64::MAX, 0u64);
    for seq in 1..=count {
        match ping_once(to, seq, 2000) {
            Some(us) => {
                println!("40 bytes from {}: icmp_seq={} time={}.{:03} ms", to, seq, us / 1000, us % 1000);
                ok += 1;
                sum += us;
                min = min.min(us);
                max = max.max(us);
            }
            None if take_intr() => break,
            None => println!("no reply from {}: icmp_seq={}", to, seq),
        }
        if seq < count && wait(1000, |_| None::<()>).is_none() && take_intr() {
            break;
        }
    }
    print!("--- {} ping statistics: {} sent, {} received", host, count, ok);
    if ok > 0 {
        println!(", rtt min/avg/max {}.{:03}/{}.{:03}/{}.{:03} ms", min / 1000, min % 1000, sum / ok as u64 / 1000,
            sum / ok as u64 % 1000, max / 1000, max % 1000);
    } else {
        println!("");
    }
}

// ---- TCP ----

static NEXT_PORT: AtomicU64 = AtomicU64::new(0);

/// An open TCP connection (the socket is aborted and freed on drop).
pub struct Tcp {
    h: SocketHandle,
}

impl Tcp {
    /// Connect to addr:port within timeout_ms.
    pub fn connect(addr: Ipv4Address, port: u16, timeout_ms: u64) -> Result<Tcp, &'static str> {
        use smoltcp::socket::tcp;
        let h = with(|n| {
            let s = tcp::Socket::new(tcp::SocketBuffer::new(vec![0; 256 << 10]), tcp::SocketBuffer::new(vec![0; 64 << 10]));
            let h = n.sockets.add(s);
            // ephemeral ports 49152..65535, first one from the seed so two boots do not reuse a 4-tuple
            let p = NEXT_PORT.fetch_add(1, Relaxed);
            let lp = 49152 + ((p + (seed() & 0x3fff)) % 16384) as u16;
            let cx = n.iface.context();
            match n.sockets.get_mut::<tcp::Socket>(h).connect(cx, (IpAddress::Ipv4(addr), port), lp) {
                Ok(()) => Ok(h),
                Err(_) => {
                    n.sockets.remove(h);
                    Err("cannot connect (no address yet?)")
                }
            }
        }).ok_or("no network device")??;
        let t = Tcp { h };
        let r = wait(timeout_ms, |n| {
            let s = n.sockets.get::<tcp::Socket>(h);
            if s.may_send() {
                Some(Ok(()))
            } else if s.state() == tcp::State::Closed {
                Some(Err("connection refused"))
            } else {
                None
            }
        });
        match r {
            Some(Ok(())) => Ok(t),
            Some(Err(e)) => Err(e),
            None if take_intr() => Err("interrupted"),
            None => Err("connection timed out"),
        }
    }

    /// Send all of `data` (waits for buffer room; timeout_ms without progress fails).
    pub fn write_all(&mut self, mut data: &[u8], timeout_ms: u64) -> Result<(), &'static str> {
        use smoltcp::socket::tcp;
        while !data.is_empty() {
            let h = self.h;
            let n = wait(timeout_ms, |n| {
                let s = n.sockets.get_mut::<tcp::Socket>(h);
                if !s.may_send() {
                    return Some(Err("connection closed"));
                }
                match s.send_slice(data) {
                    Ok(0) => None,
                    Ok(k) => Some(Ok(k)),
                    Err(_) => Some(Err("send failed")),
                }
            }).ok_or(if take_intr() { "interrupted" } else { "send timed out" })??;
            data = &data[n..];
        }
        Ok(())
    }

    /// Read some bytes; Ok(0) = the peer closed. timeout_ms without data fails.
    pub fn read(&mut self, buf: &mut [u8], timeout_ms: u64) -> Result<usize, &'static str> {
        use smoltcp::socket::tcp;
        let h = self.h;
        wait(timeout_ms, |n| {
            let s = n.sockets.get_mut::<tcp::Socket>(h);
            if s.can_recv() {
                Some(s.recv_slice(buf).map_err(|_| "receive failed"))
            } else if !s.may_recv() {
                Some(Ok(0))
            } else {
                None
            }
        }).ok_or(if take_intr() { "interrupted" } else { "receive timed out" })?
    }
}

impl Drop for Tcp {
    fn drop(&mut self) {
        use smoltcp::socket::tcp;
        let h = self.h;
        with(|n| {
            n.sockets.get_mut::<tcp::Socket>(h).abort();
            n.poll(); // the RST goes out before the socket is freed
            n.sockets.remove(h);
        });
    }
}
