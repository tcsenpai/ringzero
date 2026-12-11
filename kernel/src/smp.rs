// SMP + time: TSC calibration against the PIT, x2APIC helpers, AP release through Limine MP into
// the asm worker loop (engine/smp.asm), worker parking policy and the BSP idle wait.
use crate::idt;
use core::arch::asm;
use core::ptr::{addr_of, addr_of_mut};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use limine::mp;
use limine::response::MpResponse;

unsafe extern "C" {
    fn ap_limine_entry(cpu: &mp::Cpu) -> !;
    static mut tp_n_threads: u64;
    static tp_n_online: AtomicU32;
    static tp_n_parked: AtomicU32;
    static tp_n_excl: AtomicU32;
    static mut tp_park_enable: u32;
    static mut tp_park_tsc: u64;
    static tp_wakeups: u64;
    static mut tp_excl_park: u32;
    static mut tp_done_arr: [u8; 64 * 64];
    fn tp_run(f: extern "C" fn(u64, u64, u64, u64), ctx: u64, n: u64);
}

pub static TSC_HZ: AtomicU64 = AtomicU64::new(0);
static X2APIC: AtomicBool = AtomicBool::new(false);
static DEADLINE: AtomicBool = AtomicBool::new(false);
/// Worker threads available (BSP + online APs).
pub static MAX_THREADS: AtomicU64 = AtomicU64::new(1);

pub fn rdtsc() -> u64 {
    let (lo, hi): (u32, u32);
    unsafe { asm!("lfence; rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack)) };
    (hi as u64) << 32 | lo as u64
}

unsafe fn rdmsr(m: u32) -> u64 {
    let (lo, hi): (u32, u32);
    unsafe { asm!("rdmsr", in("ecx") m, out("eax") lo, out("edx") hi, options(nomem, nostack)) };
    (hi as u64) << 32 | lo as u64
}

unsafe fn wrmsr(m: u32, v: u64) {
    unsafe { asm!("wrmsr", in("ecx") m, in("eax") v as u32, in("edx") (v >> 32) as u32, options(nomem, nostack)) };
}

unsafe fn outb(p: u16, v: u8) {
    unsafe { asm!("out dx, al", in("dx") p, in("al") v, options(nomem, nostack)) };
}

unsafe fn inb(p: u16) -> u8 {
    let v: u8;
    unsafe { asm!("in al, dx", in("dx") p, out("al") v, options(nomem, nostack)) };
    v
}

pub fn lapic_id() -> u32 {
    let r = unsafe { core::arch::x86_64::__cpuid(1) };
    r.ebx >> 24
}

/// Busy-wait `ticks` PIT ticks (1..65535) on channel 2, as drivers.asm pit_wait_ticks.
fn pit_wait_ticks(ticks: u16) {
    unsafe {
        let b = inb(0x61) & 0xFC;
        outb(0x61, b);
        outb(0x61, b | 1); // gate CH2 on, speaker off
        outb(0x43, 0xB0); // CH2, lobyte/hibyte, mode 0
        outb(0x42, ticks as u8);
        outb(0x42, (ticks >> 8) as u8);
        while inb(0x61) & 0x20 == 0 {}
    }
}

/// TSC rate as the median of three 20 ms PIT windows (CPUID gives no TSC rate on this host); one window
/// stretched by an SMI or a VM exit no longer skews every timeout (as upstream llm.asm PR #208).
/// Returns (median, min, max) so the boot log shows the spread.
pub fn calibrate_tsc() -> (u64, u64, u64) {
    pit_wait_ticks(1193); // warm-up, 1 ms
    let mut hz = [0u64; 3];
    for h in hz.iter_mut() {
        let t0 = rdtsc();
        pit_wait_ticks(23864); // 20.0003 ms
        *h = ((rdtsc() - t0) as u128 * 1_193_182 / 23864) as u64;
    }
    hz.sort_unstable();
    TSC_HZ.store(hz[1], Relaxed);
    (hz[1], hz[0], hz[2])
}

pub fn us_to_tsc(us: u64) -> u64 {
    (us as u128 * TSC_HZ.load(Relaxed) as u128 / 1_000_000) as u64
}

pub fn tsc_to_us(t: u64) -> u64 {
    (t as u128 * 1_000_000 / TSC_HZ.load(Relaxed).max(1) as u128) as u64
}

fn enable_lapic() {
    if X2APIC.load(Relaxed) {
        unsafe { wrmsr(0x80F, rdmsr(0x80F) | 0x1FF) }; // SVR: enable, spurious vector 0xFF
    }
}

/// T172: where a CPU sits, from CPUID on that CPU (leaf 0x1F, else 0xB; hybrid core type from leaf 0x1A).
#[derive(Clone, Copy)]
pub struct Topo {
    pub x2apic: u32,
    /// x2APIC id bits below the core level (SMT) and below the package level
    pub smt_shift: u32,
    pub pkg_shift: u32,
    /// leaf 0x1A core type: 0x20 = E-core (Atom), 0x40 = P-core (Core), 0 = not a hybrid CPU
    pub core_type: u8,
}

static mut TOPO: [Topo; 64] = [Topo { x2apic: 0, smt_shift: 0, pkg_shift: 0, core_type: 0 }; 64];

fn read_topo() -> Topo {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    let max = unsafe { __cpuid(0) }.eax;
    let leaf = [0x1F, 0xB].into_iter().find(|&l| max >= l && unsafe { __cpuid_count(l, 0) }.ebx & 0xFFFF != 0);
    let mut t = Topo { x2apic: unsafe { __cpuid(1) }.ebx >> 24, smt_shift: 0, pkg_shift: 32, core_type: 0 };
    if let Some(l) = leaf {
        t.x2apic = unsafe { __cpuid_count(l, 0) }.edx;
        for sub in 0..8 {
            let r = unsafe { __cpuid_count(l, sub) };
            let kind = (r.ecx >> 8) & 0xFF; // 1 SMT, 2 core, 3 module, 4 tile, 5 die
            if kind == 0 {
                break;
            }
            if kind == 1 {
                t.smt_shift = r.eax & 0x1F;
            }
            t.pkg_shift = r.eax & 0x1F; // the last level's shift: the bits below the package
        }
    }
    if max >= 0x1A && unsafe { __cpuid_count(7, 0) }.edx & (1 << 15) != 0 {
        t.core_type = (unsafe { __cpuid_count(0x1A, 0) }.eax >> 24) as u8;
    }
    t
}

/// The topology of worker thread i (0 = BSP).
pub fn topo(i: u64) -> Topo {
    unsafe { (*addr_of!(TOPO))[i as usize & 63] }
}

/// (package, core) of thread i: threads with the same pair are SMT siblings.
pub fn core_of(i: u64) -> (u32, u32) {
    let t = topo(i);
    let pkg = if t.pkg_shift >= 32 { 0 } else { t.x2apic >> t.pkg_shift };
    let core = (t.x2apic >> t.smt_shift) & ((1u64 << t.pkg_shift.saturating_sub(t.smt_shift).min(32)) - 1) as u32;
    (pkg, core)
}

/// AP stack size (AP_STACK_SIZE in engine/smp.asm).
const AP_STACK: u64 = 64 << 10;

/// Called by ap_limine_entry on each AP's own stack, before enable_avx_fpu and the worker loop.
#[unsafe(no_mangle)]
extern "C" fn ap_init(tid: u64) {
    unsafe { (*addr_of_mut!(TOPO))[tid as usize & 63] = read_topo() }; // T172: before tp_n_online counts this AP
    idt::load(tid as usize);
    enable_lapic();
    // T112: the lowest page of this AP's stack becomes its guard page
    let rsp: u64;
    unsafe { asm!("mov {}, rsp", out(reg) rsp, options(nomem, nostack)) };
    crate::fault::guard_stack(crate::fault::GUARD_AP + tid as usize, rsp, AP_STACK);
}

/// T112: an NMI to every other CPU (x2APIC ICR, shorthand all-excluding-self); fault.rs halts them in the
/// handler. false without x2APIC (no xAPIC MMIO mapping yet: the APs keep spinning in the worker loop).
pub fn nmi_others() -> bool {
    if !X2APIC.load(Relaxed) {
        return false;
    }
    unsafe { wrmsr(0x830, 0b11 << 18 | 1 << 14 | 0b100 << 8) };
    true
}

#[derive(Clone, Copy, PartialEq)]
pub enum Park {
    /// never park: workers spin forever
    Off,
    /// spin during a generation, park between requests (default)
    Idle,
    /// park after this many microseconds of idle spinning, also inside a generation
    Always(u64),
}

pub static mut PARK: Park = Park::Idle;

fn set_park(enable: bool, us: u64) {
    unsafe {
        // T170: workers left out by the phase thread count sleep unless parking is off (or there is no x2APIC)
        addr_of_mut!(tp_excl_park).write_volatile((PARK != Park::Off) as u32);
        addr_of_mut!(tp_park_tsc).write_volatile(us_to_tsc(us));
        addr_of_mut!(tp_park_enable).write_volatile(enable as u32);
    }
}

/// T76b: a generation is running (park_phase): its threads 0..threads() are busy, computing or spinning between
/// jobs. The GUI's per-core load samples this.
pub static GEN: AtomicBool = AtomicBool::new(false);

/// Policy at the start (busy = true) and end (busy = false) of a generation.
pub fn park_phase(busy: bool) {
    GEN.store(busy, Relaxed);
    match unsafe { PARK } {
        Park::Off => set_park(false, 1000),
        Park::Idle => set_park(!busy, 1000),
        Park::Always(us) => set_park(true, us),
    }
}

pub fn parked() -> u32 {
    unsafe { tp_n_parked.load(Relaxed) }
}

/// T173: workers excluded by the phase thread count that are asleep in hlt right now.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub fn excl_asleep() -> u32 {
    unsafe { tp_n_excl.load(Relaxed) }
}

pub fn wakeups() -> u64 {
    unsafe { addr_of!(tp_wakeups).read_volatile() }
}

pub fn threads() -> u64 {
    unsafe { addr_of!(tp_n_threads).read_volatile() }
}

/// T170: the `cores` setting (`!set cores`): the thread count of every phase whose own count is 0.
static BASE: AtomicU64 = AtomicU64::new(1);

pub fn base_threads() -> u64 {
    BASE.load(Relaxed)
}

/// `!set cores N`: the base count, applied now.
pub fn set_threads(n: u64) {
    let n = n.clamp(1, MAX_THREADS.load(Relaxed));
    BASE.store(n, Relaxed);
    apply(n);
}

/// T170: engine phases with their own thread count (/sys/module/ringzero/parameters/<name>_threads).
pub const PREFILL: usize = 0;
pub const DECODE: usize = 1;
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub const GPU: usize = 2;
pub const PHASES: [&str; 3] = ["prefill", "decode", "gpu"];
/// 0 = the `cores` setting. GPU defaults to 1: while the GPU engine runs a turn the BSP waits on the GPU and every
/// worker sleeps instead of spinning.
static PHASE_THREADS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(1)];

pub fn phase_threads(p: usize) -> u64 {
    PHASE_THREADS[p].load(Relaxed)
}

/// Set a phase's count (0 = follow `cores`); refused above the online CPUs.
pub fn set_phase_threads(p: usize, n: u64) -> Result<(), &'static str> {
    if n > MAX_THREADS.load(Relaxed) {
        return Err("invalid argument: more threads than online CPUs (0 = the cores setting)");
    }
    PHASE_THREADS[p].store(n, Relaxed);
    Ok(())
}

/// Called before each engine call of phase p (engine.rs, llm.rs): switch the worker count if it differs.
pub fn phase(p: usize) {
    let n = match PHASE_THREADS[p].load(Relaxed) {
        0 => BASE.load(Relaxed),
        n => n.min(MAX_THREADS.load(Relaxed)),
    };
    if n != threads() {
        apply(n);
    }
}

/// Resync word of worker t (dword +4 of its tp_done_arr line, engine/smp.asm).
fn resync_word(t: u64) -> *mut u32 {
    unsafe { (addr_of_mut!(tp_done_arr) as *mut u8).add(t as usize * 64 + 4) as *mut u32 }
}

/// Set tp_n_threads (BSP, between jobs). Raising it first asks each newly used worker to adopt the current
/// generation, wakes the sleeping ones and waits for every acknowledgement, so no worker joins a job with a stale
/// generation (engine/smp.asm T170). A worker that does not answer in 1 s leaves the count unchanged.
fn apply(n: u64) {
    let old = threads();
    if n <= old {
        unsafe { addr_of_mut!(tp_n_threads).write_volatile(n) };
        return;
    }
    (old..n).for_each(|t| unsafe { resync_word(t).write_volatile(0) });
    unsafe { addr_of_mut!(tp_n_threads).write_volatile(n) };
    core::sync::atomic::fence(SeqCst); // the stores before the IPI (an x2APIC ICR write does not serialize)
    if X2APIC.load(Relaxed) {
        unsafe { wrmsr(0x830, 0b11 << 18 | 0xF0) }; // all-excluding-self, fixed, WAKE_VECTOR
    }
    let t_end = rdtsc() + us_to_tsc(1_000_000);
    for t in old..n {
        while unsafe { resync_word(t).read_volatile() } == 0 {
            if rdtsc() > t_end {
                unsafe { addr_of_mut!(tp_n_threads).write_volatile(old) };
                crate::klog!(b'W', "smp:  worker {} did not answer the resync, threads stay {}", t, old);
                return;
            }
            core::hint::spin_loop();
        }
    }
}

/// T171: f(ctx, lo, hi, tid) over chunks [lo, hi) of [0, n) on every thread in use (engine/smp.asm job kind 3),
/// BSP only, between engine calls. f runs on the APs too: no heap, no locks, at most a few KiB of stack (64 KiB AP
/// stacks), no engine call, and it writes only the outputs of its own range, so the result does not depend on the
/// thread count or the split.
pub fn run(n: u64, ctx: u64, f: extern "C" fn(u64, u64, u64, u64)) {
    if n > 0 {
        unsafe { tp_run(f, ctx, n) };
    }
}

/// T171 self-test job: out[i] = i * 2654435761 + 1 for i in [lo, hi), and the threads that took a chunk.
extern "C" fn st_fill(c: u64, lo: u64, hi: u64, tid: u64) {
    let out = c as *mut u64;
    for i in lo..hi {
        unsafe { out.add(i as usize).write_volatile(i.wrapping_mul(2654435761) + 1) };
    }
    ST_TIDS.fetch_or(1 << tid, Relaxed);
}
static ST_TIDS: AtomicU64 = AtomicU64::new(0);

/// Boot self-test of the function job: every index written once with its own value, at every thread count
/// 1..=MAX_THREADS; returns (pass, bit mask of the threads that took a chunk at the full count).
pub fn run_selftest() -> (bool, u64) {
    const N: usize = 10_007; // prime: chunks of uneven length
    static mut OUT: [u64; N] = [0; N];
    let out = unsafe { &mut *addr_of_mut!(OUT) };
    let (base, mut ok, mut mask) = (base_threads(), true, 0);
    for k in 1..=MAX_THREADS.load(Relaxed) {
        apply(k);
        out.fill(0);
        ST_TIDS.store(0, Relaxed);
        run(N as u64, out.as_mut_ptr() as u64, st_fill);
        ok &= out.iter().enumerate().all(|(i, &v)| v == (i as u64).wrapping_mul(2654435761) + 1);
        mask = ST_TIDS.load(Relaxed);
    }
    apply(base);
    (ok, mask)
}

/// Release every AP into the asm worker loop. Returns the number of worker threads (BSP included).
pub fn start(mp: &MpResponse) -> u64 {
    unsafe { (*addr_of_mut!(TOPO))[0] = read_topo() }; // T172
    let x2 = mp.flags().contains(mp::ResponseFlags::X2APIC);
    X2APIC.store(x2, Relaxed);
    let deadline = unsafe { core::arch::x86_64::__cpuid(1) }.ecx & (1 << 24) != 0;
    DEADLINE.store(x2 && deadline, Relaxed);
    enable_lapic();
    if x2 && deadline {
        unsafe { wrmsr(0x832, 0b10 << 17 | idt::TIMER_VECTOR as u64) }; // LVT timer: TSC-deadline
    }
    if !x2 {
        // shortcut: no xAPIC MMIO mapping yet, so no wake IPI: workers never park. Map the LAPIC for HW without x2APIC.
        unsafe { PARK = Park::Off };
    }
    park_phase(false);

    // T170: every AP starts inside the thread count, so none sleeps as excluded before the count is final
    unsafe { addr_of_mut!(tp_n_threads).write_volatile(64) };
    let mut tid = 1u64;
    for cpu in mp.cpus() {
        if cpu.lapic_id == mp.bsp_lapic_id() {
            continue;
        }
        if tid >= 64 {
            break;
        }
        cpu.extra.store(tid, SeqCst);
        cpu.goto_address.write(ap_limine_entry);
        tid += 1;
    }
    let want = (tid - 1) as u32;
    let t_end = rdtsc() + us_to_tsc(2_000_000);
    while unsafe { tp_n_online.load(Acquire) } < want && rdtsc() < t_end {
        core::hint::spin_loop();
    }
    let online = unsafe { tp_n_online.load(Acquire) } as u64;
    MAX_THREADS.store(online + 1, Relaxed);
    BASE.store(online + 1, Relaxed);
    // T170: under a hypervisor (CPUID 1 ECX bit 31) decode runs on 3/4 of the CPUs and the rest sleep: measured on
    // 8 vCPUs, +2..5% when the host has spare cores and +120% when the vCPUs share fewer host cores
    // (docs/research/MT_CORES.md). Bare metal keeps every core (not measured there).
    let n = online + 1;
    if unsafe { core::arch::x86_64::__cpuid(1) }.ecx & (1 << 31) != 0 && n >= 4 {
        PHASE_THREADS[DECODE].store(n - n / 4, Relaxed);
    }
    unsafe { addr_of_mut!(tp_n_threads).write_volatile(online + 1) };
    crate::klog!(b'I',
        "smp:  {} of {} APs online in the worker loop, x2APIC={}, TSC-deadline idle timer={}",
        online, want, x2, x2 && deadline
    );
    online + 1
}

/// BSP idle: sleep until the next interrupt or ~1 ms (TSC deadline), else just pause. T190: interrupts stay as they
/// were (on while Wasmtime runs, for its timer tick).
pub fn idle_wait() {
    crate::net::tick();
    if DEADLINE.load(Relaxed) {
        unsafe {
            wrmsr(0x6E0, rdtsc() + us_to_tsc(1000));
            if irq_on() {
                asm!("hlt", options(nomem, nostack));
            } else {
                asm!("sti; hlt; cli", options(nomem, nostack));
            }
        }
    } else {
        core::hint::spin_loop();
    }
}

/// T190: RFLAGS.IF on this CPU.
pub fn irq_on() -> bool {
    let f: u64;
    unsafe { asm!("pushfq; pop {}", out(reg) f, options(nomem, preserves_flags)) };
    f & 0x200 != 0
}

/// T190: true if the BSP has the TSC-deadline timer (x2APIC): Wasmtime's epoch tick needs it.
#[cfg(feature = "wasmtime")]
pub fn has_deadline_timer() -> bool {
    DEADLINE.load(Relaxed)
}

/// T190: the BSP's TSC-deadline timer fires in `us` microseconds (vector idt::TIMER_VECTOR), and its EOI.
#[cfg(feature = "wasmtime")]
pub fn timer_in(us: u64) {
    unsafe { wrmsr(0x6E0, rdtsc() + us_to_tsc(us)) };
}

#[cfg(feature = "wasmtime")]
pub fn eoi() {
    unsafe { wrmsr(0x80B, 0) };
}
