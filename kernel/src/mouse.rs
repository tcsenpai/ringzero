// T76c: the PS/2 mouse on the i8042 aux port, polled like the keyboard (kbd.rs hands over every byte the controller
// marks as aux). Switched on with the GUI (gs::enable): with the GUI off the aux port stays as the firmware left it,
// so nothing changes there. Packets are the standard 3 bytes (buttons and sign bits, dx, dy up-positive); the last
// ones wait for readers of /dev/input/mice (Linux's mousedev format, the same 3 bytes), each one also moves the
// GraphicServer's cursor.
use core::arch::asm;
use spin::Mutex;

/// Packets kept for /dev/input/mice (the oldest go first when nobody reads).
const Q: usize = 64;

struct Mouse {
    on: bool,
    pkt: [u8; 3],
    n: usize,
    q: [[u8; 3]; Q],
    head: usize,
    len: usize,
    packets: u64,
    resyncs: u64,
}

static M: Mutex<Mouse> = Mutex::new(Mouse { on: false, pkt: [0; 3], n: 0, q: [[0; 3]; Q], head: 0, len: 0, packets: 0, resyncs: 0 });

fn inb(port: u16) -> u8 {
    let v: u8;
    unsafe { asm!("in al, dx", out("al") v, in("dx") port, options(nomem, nostack)) };
    v
}

fn outb(port: u16, v: u8) {
    unsafe { asm!("out dx, al", in("dx") port, in("al") v, options(nomem, nostack)) };
}

/// Wait (at most ~50 ms) for the controller: input buffer empty (`out` true) or output buffer full.
fn wait(out: bool) -> bool {
    let end = crate::smp::rdtsc() + crate::smp::us_to_tsc(50_000);
    while crate::smp::rdtsc() < end {
        let st = inb(0x64);
        if if out { st & 2 == 0 } else { st & 1 != 0 } {
            return true;
        }
    }
    false
}

fn cmd(c: u8) -> bool {
    wait(true) && {
        outb(0x64, c);
        true
    }
}

/// A byte to the mouse (0xD4 prefix) and its 0xFA acknowledge.
fn to_mouse(b: u8) -> bool {
    if !(cmd(0xD4) && wait(true)) {
        return false;
    }
    outb(0x60, b);
    wait(false) && inb(0x60) == 0xFA
}

/// Enable the aux port and data reporting. Polled, IRQ12 stays off. false: no mouse answered (the GUI goes on
/// without one).
pub fn enable() -> bool {
    if M.lock().on {
        return true;
    }
    if !cmd(0xA8) || !cmd(0x20) || !wait(false) {
        return false;
    }
    let cfg = inb(0x60) & !0x20; // aux clock on (bit 5 is "disabled"), interrupts left as they are
    if !(cmd(0x60) && wait(true)) {
        return false;
    }
    outb(0x60, cfg);
    let ok = to_mouse(0xF6) && to_mouse(0xF4); // defaults, then reporting on
    M.lock().on = ok;
    ok
}

/// One aux byte from the controller (kbd::getc). A first byte without bit 3 is out of sync and dropped.
pub fn byte(b: u8) {
    let p = {
        let mut m = M.lock();
        if m.n == 0 && b & 0x08 == 0 {
            m.resyncs += 1;
            return;
        }
        let n = m.n;
        m.pkt[n] = b;
        m.n += 1;
        if m.n < 3 {
            return;
        }
        m.n = 0;
        m.packets += 1;
        let p = m.pkt;
        let i = (m.head + m.len) % Q;
        m.q[i] = p;
        if m.len == Q {
            m.head = (m.head + 1) % Q;
        } else {
            m.len += 1;
        }
        p
    };
    let (dx, dy) = delta(p);
    crate::gs::mouse(dx, -dy, p[0] & 7);
}

/// The movement of a packet: 9-bit two's complement (sign in byte 0), y up-positive; an overflow counts as none.
fn delta(p: [u8; 3]) -> (i32, i32) {
    if p[0] & 0xC0 != 0 {
        return (0, 0);
    }
    (p[1] as i32 - ((p[0] as i32 & 0x10) << 4), p[2] as i32 - ((p[0] as i32 & 0x20) << 3))
}

/// /dev/input/mice: the waiting packets, whole ones only, at most `max` bytes.
pub fn read(max: usize) -> alloc::vec::Vec<u8> {
    let mut m = M.lock();
    let k = m.len.min(max / 3);
    let mut v = alloc::vec::Vec::with_capacity(3 * k);
    for _ in 0..k {
        let h = m.head;
        v.extend_from_slice(&m.q[h]);
        m.head = (h + 1) % Q;
        m.len -= 1;
    }
    v
}

/// For /proc/gs/status: (on, packets, resyncs).
pub fn stats() -> (bool, u64, u64) {
    let m = M.lock();
    (m.on, m.packets, m.resyncs)
}

/// Boot self-test: packet decoding (signs, overflow).
pub fn selftest() -> bool {
    delta([0x08, 5, 3]) == (5, 3) && delta([0x18, 0xFB, 0]) == (-5, 0) && delta([0x28, 0, 0xFE]) == (0, -2) && delta([0x48, 9, 9]) == (0, 0)
}
