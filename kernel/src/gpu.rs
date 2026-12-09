// T166 GPU A1 (build with GPU=1, Cargo feature "gpu"): NVIDIA Ampere GA10x in ring 0, after upstream llm.asm's
// bare-metal engine (MIT, gpu/upstream). Three steps, each one optional and each one falling back to the CPU engine:
//   probe   PCI scan of every bus (legacy config ports), BAR0 mapped uncached, NV_PMC_BOOT_0 and the VBIOS image
//           at BAR0 + 0x300000; /proc/driver/nvidia/information
//   driver  gpu/rz_gpu.bin (upstream driver + shim): FWSEC-FRTS, SEC2 booter, GSP-RM boot from the gsp.bin module,
//           GMMU, channels, upstream's M2 SASS smoke test
//   engine  gpu/qwen35_bm.bin (upstream Qwen3.5 GPU engine, linked at VA 0x400000) on the model.gguf module:
//           weights to VRAM, then prefill/decode through its llm_ops table
// Kernel command line (limine.conf `cmdline:`): gpu=off skips all, gpu=probe stops after the probe,
// gpu.poweroff powers off after the boot check (test windows). Every GPU wait in the upstream code is bounded
// (TSC or loop counts); a failure prints why and the CPU engine stays the only engine.
// T169: with the switch on, the agent context (turns, conversations, snapshot restores) runs here too, by re-prefill
// from the token history (ctx_forward); no state is copied out of VRAM.
use crate::{klog, llm, mem, smp};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

#[allow(dead_code)]
mod syms {
    include!(concat!(env!("RINGZERO_GPU_DIR"), "/bm_syms.rs"));
}
static BLOB: &[u8] = include_bytes!(concat!(env!("RINGZERO_GPU_DIR"), "/rz_gpu.bin"));
static ENGINE: &[u8] = include_bytes!(concat!(env!("RINGZERO_GPU_DIR"), "/qwen35_bm.bin"));

const NV_VENDOR: u16 = 0x10de;
const BAR0_LEN: u64 = 16 << 20;
const MB2: u64 = 2 << 20;
const ENGINE_VA: u64 = 0x40_0000;
const ENGINE_WIN: u64 = 32 << 20; // upstream Q35_ARENA_PAGES
const SYSPOOL: u64 = 64 << 20; // upstream Q35_SYSPOOL_PAGES
const GSP_FRAMES: u64 = 20563 + 1; // upstream ga10x_m1.inc: frames of the .fwimage copy, + 1 for alignment

/// gpu/rz_gpu.asm RZ_* offsets
#[repr(C)]
struct Env {
    bar0: u64,
    bar1: u64,
    bar3: u64,
    ecam: u64,
    bdf: u64,
    id: u64,
    gsp: u64,
    gsp_len: u64,
    pool: u64,
    pool_end: u64,
    putc: extern "C" fn(u8),
    sys: u64,
    sys_end: u64,
    gguf: u64,
    gguf_len: u64,
    saved_rsp: u64,
}

struct Info {
    bus: u8,
    dev: u8,
    func: u8,
    device: u16,
    bars: [u64; 6],
    boot0: u32,
    vbios: Option<u32>,
    state: String,
}

static INFO: spin::Mutex<Option<Info>> = spin::Mutex::new(None);
static LOG: spin::Mutex<String> = spin::Mutex::new(String::new());
/// config space of the GPU function, read once through the ports: upstream reads ids and capabilities from an
/// ECAM pointer, a copy is enough for that (it writes only the command register, which we set ourselves)
static mut CFG: [u8; 4096] = [0; 4096];
/// blob base (identity-mapped arena) once loaded; the engine is up when READY
static mut BASE: u64 = 0;
static mut ENV: Env = Env { bar0: 0, bar1: 0, bar3: 0, ecam: 0, bdf: 0, id: 0, gsp: 0, gsp_len: 0, pool: 0, pool_end: 0,
    putc, sys: 0, sys_end: 0, gguf: 0, gguf_len: 0, saved_rsp: 0 };
static mut READY: bool = false;

fn cfg_rd(bus: u8, dev: u8, func: u8, off: u8) -> u32 {
    let a = 0x8000_0000u32 | (bus as u32) << 16 | (dev as u32) << 11 | (func as u32) << 8 | (off as u32 & 0xfc);
    let v: u32;
    unsafe {
        core::arch::asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") a, options(nomem, nostack));
        core::arch::asm!("in eax, dx", in("dx") 0xcfcu16, out("eax") v, options(nomem, nostack));
    }
    v
}

fn cfg_wr(bus: u8, dev: u8, func: u8, off: u8, v: u32) {
    let a = 0x8000_0000u32 | (bus as u32) << 16 | (dev as u32) << 11 | (func as u32) << 8 | (off as u32 & 0xfc);
    unsafe {
        core::arch::asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") a, options(nomem, nostack));
        core::arch::asm!("out dx, eax", in("dx") 0xcfcu16, in("eax") v, options(nomem, nostack));
    }
}

/// First NVIDIA display controller on any bus (q35 puts a passed-through card behind a root port).
fn find() -> Option<(u8, u8, u8)> {
    for bus in 0..=255u8 {
        for dev in 0..32u8 {
            if cfg_rd(bus, dev, 0, 0) & 0xffff == 0xffff {
                continue;
            }
            let multi = cfg_rd(bus, dev, 0, 0x0c) >> 16 & 0x80 != 0;
            for func in 0..if multi { 8 } else { 1 } {
                let id = cfg_rd(bus, dev, func, 0);
                if id & 0xffff == NV_VENDOR as u32 && cfg_rd(bus, dev, func, 8) >> 24 == 0x03 {
                    return Some((bus, dev, func));
                }
            }
        }
    }
    None
}

fn bars(bus: u8, dev: u8, func: u8) -> [u64; 6] {
    let mut b = [0u64; 6];
    let mut i = 0;
    while i < 6 {
        let v = cfg_rd(bus, dev, func, 0x10 + 4 * i as u8);
        if v & 1 != 0 {
            i += 1; // I/O BAR
        } else if v >> 1 & 3 == 2 && i < 5 {
            b[i] = (v & !0xf) as u64 | (cfg_rd(bus, dev, func, 0x14 + 4 * i as u8) as u64) << 32;
            i += 2;
        } else {
            b[i] = (v & !0xf) as u64;
            i += 1;
        }
    }
    b
}

extern "C" fn putc(c: u8) {
    static mut LINE: [u8; 240] = [0; 240];
    static mut N: usize = 0;
    unsafe {
        let (line, n) = (&mut *core::ptr::addr_of_mut!(LINE), &mut *core::ptr::addr_of_mut!(N));
        if c == b'\n' || *n == line.len() {
            let s = core::str::from_utf8(&line[..*n]).unwrap_or("?");
            klog!(b'I', "gpu: {}", s);
            let mut l = LOG.lock();
            if l.len() < 256 << 10 {
                l.push_str(s);
                l.push('\n');
            }
            *n = 0;
        }
        if c >= 0x20 && c < 0x7f {
            line[*n] = c;
            *n += 1;
        }
    }
}

fn cmdline_has(w: &str) -> bool {
    crate::KERNEL_FILE.get_response().is_some_and(|k| {
        k.file().string().to_bytes().split(|&b| b == b' ').any(|t| t == w.as_bytes())
    })
}

fn set_state(s: &str) {
    if let Some(i) = INFO.lock().as_mut() {
        i.state.clear();
        i.state.push_str(s);
    }
}

/// 2 MiB-aligned, zeroed, identity-mapped arena bytes (None when the arena is full).
fn arena(len: u64) -> Option<u64> {
    let p = mem::sys_mmap_anon(len + MB2) as i64;
    (p > 0).then(|| (p as u64 + MB2 - 1) & !(MB2 - 1))
}

/// Boot step, after the CPU model is up and before the snapshot pool takes the rest of the arena.
/// `gsp` and `gguf` are the modules (physical address, length).
pub fn init(gsp: Option<(u64, u64)>, gguf: Option<(u64, u64)>) {
    if cmdline_has("gpu=off") {
        return klog!(b'I', "gpu: off (gpu=off on the kernel command line), CPU engine only");
    }
    let Some((bus, dev, func)) = find() else {
        return klog!(b'I', "gpu: no NVIDIA display controller on PCI, CPU engine only");
    };
    let id = cfg_rd(bus, dev, func, 0);
    let b = bars(bus, dev, func);
    let cmd = cfg_rd(bus, dev, func, 4);
    cfg_wr(bus, dev, func, 4, cmd & 0xffff | 6); // memory space + bus master
    for o in (0..256).step_by(4) {
        let v = cfg_rd(bus, dev, func, o as u8);
        unsafe { (&mut *core::ptr::addr_of_mut!(CFG))[o..o + 4].copy_from_slice(&v.to_le_bytes()) };
    }
    let bar0 = b[0];
    if bar0 == 0 || bar0 >= 1 << 47 {
        return klog!(b'W', "gpu: {:02x}:{:02x}.{} {:04x}:{:04x} has no usable BAR0 ({:#x}), CPU engine only",
            bus, dev, func, id & 0xffff, id >> 16, bar0);
    }
    mem::map_mmio(bar0, BAR0_LEN);
    let rd = |o: u64| unsafe { ((bar0 + o) as *const u32).read_volatile() };
    let boot0 = rd(0);
    // upstream ga10x_probe.inc: the VBIOS (PCI ROM images, 55 AA + PCIR) through the PROM window at BAR0 + 0x300000
    let vbios = (0..(1u64 << 20) - 512).step_by(512).find(|&o| {
        let p = (rd(0x30_0000 + o + 24) & 0xffff) as u64;
        rd(0x30_0000 + o) & 0xffff == 0xaa55 && p & 3 == 0 && o + p + 4 <= 1 << 20
            && rd(0x30_0000 + o + p) == u32::from_le_bytes(*b"PCIR")
    }).map(|o| o as u32);
    klog!(b'I', "gpu: {:02x}:{:02x}.{} NVIDIA {:04x}, BAR0 {:#x} BAR1 {:#x} BAR3 {:#x}, NV_PMC_BOOT_0 {:#010x} (arch {:#x} impl {:#x})",
        bus, dev, func, id >> 16, bar0, b[1], b[3], boot0, boot0 >> 24 & 0x1f, boot0 >> 20 & 0xf);
    match vbios {
        Some(o) => klog!(b'I', "gpu: VBIOS image (55 AA + PCIR) at PROM offset {:#x}", o),
        None => klog!(b'W', "gpu: no VBIOS image at BAR0 + 0x300000 (first dword {:#010x})", rd(0x30_0000)),
    }
    *INFO.lock() = Some(Info { bus, dev, func, device: (id >> 16) as u16, bars: b, boot0, vbios, state: String::from("probed") });
    if cmdline_has("gpu=probe") {
        return set_state("probed only (gpu=probe)");
    }
    if vbios.is_none() {
        set_state("no VBIOS at BAR0 + 0x300000, CPU engine only");
        return;
    }
    let Some((gsp, gsp_len)) = gsp else {
        set_state("no gsp.bin module (GSP-RM firmware 610.43.02), CPU engine only");
        return klog!(b'W', "gpu: no gsp.bin module (build with GPU=1 GSP_FIRMWARE=...), CPU engine only");
    };
    // ---- driver: GSP-RM boot + M2 smoke test ----
    let mem_end = u32::from_le_bytes(BLOB[36..40].try_into().unwrap()) as u64;
    let (Some(base), Some(pool), Some(sys)) = (arena(mem_end), arena(GSP_FRAMES * 4096), arena(SYSPOOL)) else {
        set_state("arena full, CPU engine only");
        return klog!(b'E', "gpu: arena full, CPU engine only");
    };
    unsafe {
        core::ptr::copy_nonoverlapping(BLOB.as_ptr(), base as *mut u8, BLOB.len());
        BASE = base;
        let e = &mut *core::ptr::addr_of_mut!(ENV);
        *e = Env { bar0, bar1: b[1], bar3: b[3], ecam: core::ptr::addr_of!(CFG) as u64,
            bdf: (bus as u64) << 8 | (dev as u64) << 3 | func as u64, id: id as u64, gsp, gsp_len,
            pool, pool_end: pool + GSP_FRAMES * 4096, putc, sys, sys_end: sys + SYSPOOL, gguf: 0, gguf_len: 0,
            saved_rsp: syms::BM_BMSAVEDRSP };
    }
    klog!(b'I', "gpu: driver blob at {:#x} ({} KiB image, {} MiB with state), GSP-RM firmware {} MiB", base,
        BLOB.len() >> 10, mem_end >> 20, gsp_len >> 20);
    let t0 = smp::rdtsc();
    let r = unsafe { entry::<extern "C" fn(*const Env) -> u32>(8)(core::ptr::addr_of!(ENV)) };
    let ms = smp::tsc_to_us(smp::rdtsc() - t0) / 1000;
    if r != 1 {
        set_state(if r == 0 { "device not in the driver's GA10x table, CPU engine only" } else { "bring-up failed (see /proc/driver/nvidia/log), CPU engine only" });
        return klog!(b'W', "gpu: bring-up {} after {} ms, CPU engine only", if r == 0 { "skipped: device not in the GA10x table" } else { "FAILED" }, ms);
    }
    let v = unsafe { core::slice::from_raw_parts((base + off(40)) as *const u64, 3) };
    klog!(b'I', "gpu: GSP-RM up, M2 smoke PASS in {} ms, VRAM {} MiB usable", ms, (v[1] - v[2]) >> 20);
    set_state("GSP-RM up, M2 smoke test passed");
    // ---- engine ----
    let Some((gguf, gguf_len)) = gguf else {
        return klog!(b'W', "gpu: no model.gguf module, GPU engine off");
    };
    if syms::BM_BSSEND > ENGINE_VA + ENGINE_WIN || mem::page_size(ENGINE_VA) != 0 || mem::page_size(ENGINE_VA + ENGINE_WIN - 1) != 0 {
        set_state("engine VA window 0x400000 not free, GPU engine off");
        return klog!(b'E', "gpu: engine VA window {:#x}+{} MiB not free (or image too big), GPU engine off", ENGINE_VA, ENGINE_WIN >> 20);
    }
    let Some(win) = arena(ENGINE_WIN) else {
        return klog!(b'E', "gpu: arena full, GPU engine off");
    };
    mem::map_at(ENGINE_VA, win, ENGINE_WIN);
    unsafe {
        core::ptr::copy_nonoverlapping(ENGINE.as_ptr(), ENGINE_VA as *mut u8, ENGINE.len());
        let e = &mut *core::ptr::addr_of_mut!(ENV);
        e.gguf = gguf;
        e.gguf_len = gguf_len;
    }
    klog!(b'I', "gpu: engine image {} KiB at {:#x} (phys {:#x}), model.gguf {} MiB, uploading weights", ENGINE.len() >> 10, ENGINE_VA, win, gguf_len >> 20);
    let t0 = smp::rdtsc();
    let r = unsafe { entry::<extern "C" fn(*const Env) -> u32>(12)(core::ptr::addr_of!(ENV)) };
    let ms = smp::tsc_to_us(smp::rdtsc() - t0) / 1000;
    if r != 1 {
        set_state("GSP-RM up, engine load failed, CPU engine only");
        return klog!(b'E', "gpu: engine load FAILED after {} ms, CPU engine only", ms);
    }
    unsafe { READY = true };
    klog!(b'I', "gpu: engine ready in {} ms: vocab {}, VRAM {} MiB used", ms, unsafe { *(syms::BM_VOCAB as *const u64) },
        { let v = unsafe { core::slice::from_raw_parts((base + off(40)) as *const u64, 3) }; (v[2] - v[0]) >> 20 });
    set_state("GSP-RM up, Qwen3.5 GPU engine ready");
}

fn off(h: usize) -> u64 {
    u32::from_le_bytes(BLOB[h..h + 4].try_into().unwrap()) as u64
}

unsafe fn entry<F: Copy>(h: usize) -> F {
    let p = unsafe { BASE } + off(h);
    unsafe { core::mem::transmute_copy(&p) }
}

/// llm_ops slot (hal/llm_ops.inc): 0 reset, 24 prefill(ids, n) at the engine's position, 32 greedy_head() -> id,
/// 40 decode_step(id) -> id
fn op(slot: u64, a0: u64, a1: u64) -> Option<u64> {
    unsafe {
        if slot == 0 {
            GPOS = 0; // the agent context copy (ctx_forward) is gone
        }
        let base = BASE;
        let f = *((base + off(28) + slot) as *const u64);
        let r = entry::<extern "C" fn(u64, u64, u64) -> u64>(16)(f, a0, a1);
        (*((base + off(32)) as *const u8) == 0).then_some(r)
    }
}

pub fn ready() -> bool {
    unsafe { READY }
}

// ---- the engine interface for llm.rs (prefill(tokens) -> logits, decode(token) -> logits) ----

/// /sys/module/nvidia/parameters/enable: Y routes llm.rs single-turn generation (/gen, the bench) and the agent
/// context (T169) to the GPU.
/// Off at boot: the golden self-test and the boot bench stay the CPU engine's.
static mut ENABLED: bool = false;
/// sysmem buffer (GPU-mapped, va == pa) the logits are copied into after each step
static mut RB: u64 = 0;

pub fn active() -> bool {
    unsafe { READY && ENABLED }
}

pub fn param_read() -> &'static str {
    if unsafe { ENABLED } { "Y" } else { "N" }
}

/// `echo Y > /sys/module/nvidia/parameters/enable` (Y/1/on or N/0/off)
pub fn param_write(data: &[u8]) -> Result<(), &'static str> {
    let on = match core::str::from_utf8(data).unwrap_or("").trim() {
        "Y" | "y" | "1" | "on" => true,
        "N" | "n" | "0" | "off" => false,
        _ => return Err("invalid argument: Y or N"),
    };
    if on && !ready() {
        return Err("no GPU engine (see /proc/driver/nvidia/information)");
    }
    if unsafe { ENABLED } && !on {
        crate::snap::invalidate(); // T169: the CPU state is behind the GPU's: the next turn restores it (snap.rs)
    }
    unsafe { ENABLED = on };
    Ok(())
}

/// Set the switch without checks or side effects (hibernation saves the CPU state with the GPU off). Returns the old value.
pub fn set_active(on: bool) -> bool {
    unsafe { core::mem::replace(&mut *core::ptr::addr_of_mut!(ENABLED), on && READY) }
}

fn vocab() -> usize {
    unsafe { *(syms::BM_VOCAB as *const u64) as usize }
}

/// Logits of the last step into `dst` (n entries): DMA VRAM -> sysmem, then a copy.
fn fetch_logits(dst: &mut [f32]) -> bool {
    let v = vocab();
    unsafe {
        if RB == 0 {
            RB = entry::<extern "C" fn(u64, u64) -> u64>(20)(v as u64 * 4, 2);
            if RB == 0 {
                return false;
            }
        }
        let lva = *(syms::BM_LOGITS as *const u64);
        let t0 = smp::rdtsc();
        if entry::<extern "C" fn(u64, u64, u64) -> u32>(24)(RB, lva, v as u64 * 4) != 1 {
            return false;
        }
        DMA_TSC = smp::rdtsc() - t0;
        let n = dst.len().min(v);
        core::ptr::copy_nonoverlapping(RB as *const f32, dst.as_mut_ptr(), n);
    }
    true
}

fn fail(what: &str) -> bool {
    unsafe { ENABLED = false };
    klog!(b'E', "gpu: {} failed, back to the CPU engine (enable reset to N)", what);
    false
}

/// New sequence from position 0: `t` prompt tokens, logits of the last one into `dst`.
pub fn prefill(t: &[u32], dst: &mut [f32]) -> bool {
    let ok = op(0, 0, 0).is_some() && op(24, t.as_ptr() as u64, t.len() as u64).is_some() && op(32, 0, 0).is_some()
        && fetch_logits(dst);
    ok || fail("prefill")
}

/// One more token at the next position, logits into `dst`.
pub fn decode(x: u32, dst: &mut [f32]) -> bool {
    let ok = op(40, x as u64, 0).is_some() && fetch_logits(dst);
    ok || fail("decode")
}

// ---- T169: the agent context on the GPU ----
// The GPU's KV and DeltaNet state hold the tokens GREC[..GPOS] at positions 0..GPOS. No state is copied out of
// VRAM: when the agent's token history (llm::rec) no longer starts with GREC[..GPOS] (a snapshot restore, /undo,
// a new conversation, /gen), the GPU state is rebuilt by prefilling the history again from position 0.

static mut GREC: [u32; llm::CTX_LEN as usize] = [0; llm::CTX_LEN as usize];
static mut GPOS: usize = 0;
/// agent_check's fault injection: the ctx_forward call that brings this to 0 fails as an engine failure would.
static mut FAIL_IN: u32 = 0;

// T173: where the time of a GPU decode step goes in the agent context (single-token ctx_forward with logits).
// TSC sums: the engine call (the BSP waits on the GPU), the logits DMA to sysmem, the copy into the CPU logits buffer,
// and the BSP work between the end of one step and the engine call of the next (pick_next, the tool-call grammar,
// output, net::tick, the history check). Also the excluded workers asleep in hlt, sampled at each step.
static mut DMA_TSC: u64 = 0;
static mut DS_LAST: u64 = 0; // TSC at the end of the last decode step; 0 = the last call was not one
#[derive(Clone, Copy, Default)]
struct DecodeStats { steps: u64, engine: u64, dma: u64, copy: u64, gaps: u64, cpu: u64, max_gap: u64, excl: u64, parked: u64 }
static mut DS: DecodeStats = DecodeStats { steps: 0, engine: 0, dma: 0, copy: 0, gaps: 0, cpu: 0, max_gap: 0, excl: 0, parked: 0 };

pub fn decode_stats_reset() {
    unsafe { DS = DecodeStats::default() };
}

/// /proc/driver/nvidia/decode_stats (T173): the GPU decode steps of the agent context since boot or the last reset.
pub fn decode_stats(o: &mut String) {
    let d = unsafe { DS };
    // ns per token (integer: no float formatting in the kernel's prints)
    let ns = |t: u64, n: u64| smp::tsc_to_us(t * 1000) / n.max(1);
    let (e, m, c, g) = (ns(d.engine, d.steps), ns(d.dma, d.steps), ns(d.copy, d.steps), ns(d.cpu, d.gaps));
    let tot = (e + m + c + g).max(1);
    let f = |x: u64| alloc::format!("{}.{} us/token ({}.{} %)", x / 1000, x / 100 % 10, x * 100 / tot, x * 1000 / tot % 10);
    let _ = writeln!(o, "decode steps:         {}", d.steps);
    let _ = writeln!(o, "engine wait:          {}", f(e));
    let _ = writeln!(o, "logits DMA wait:      {}", f(m));
    let _ = writeln!(o, "logits copy (CPU):    {}", f(c));
    let _ = writeln!(o, "between steps (CPU):  {}, {} gaps, max {} us", f(g), d.gaps, smp::tsc_to_us(d.max_gap));
    let _ = writeln!(o, "CPU share per token:  {}.{} %", (c + g) * 100 / tot, (c + g) * 1000 / tot % 10);
    let r = 10_000_000_000 / tot; // tok/s x 10
    let _ = writeln!(o, "decode rate:          {}.{} tok/s", r / 10, r % 10);
    let avg = |x: u64| { let a = x * 100 / d.steps.max(1); alloc::format!("{}.{:02}", a / 100, a % 100) };
    let _ = writeln!(o, "workers in hlt:       {} excluded + {} parked per step (of {} workers, gpu_threads {})", avg(d.excl),
        avg(d.parked), smp::MAX_THREADS.load(core::sync::atomic::Ordering::Relaxed) - 1, smp::phase_threads(smp::GPU));
}

/// Tokens `t` at position `hist.len()` of the agent context, `hist` being the tokens before them; logits of the
/// last one into `dst` when given. false = the engine failed: the switch is off, the caller goes on on the CPU.
pub fn ctx_forward(hist: &[u32], t: &[u32], dst: Option<&mut [f32]>) -> bool {
    let (g, pos) = unsafe { (&mut *core::ptr::addr_of_mut!(GREC), hist.len()) };
    let mut gp = unsafe { GPOS };
    let mut last = unsafe { core::mem::replace(&mut *core::ptr::addr_of_mut!(DS_LAST), 0) }; // T173
    let injected = unsafe { FAIL_IN > 0 && { FAIL_IN -= 1; FAIL_IN == 0 } };
    let ok = !injected && (|| {
        // F18: the engine position too: /gen, the bench and the boot check move it without going through here
        let epos = unsafe { (syms::BM_POSITION as *const u64).read_unaligned() } as usize; // the symbol is not 8-aligned
        if gp > pos || epos != gp || g[..gp] != hist[..gp] {
            op(0, 0, 0)?;
            gp = 0;
        }
        if gp < pos {
            last = 0; // T173: a catch-up prefill is not decode-loop work
            let t0 = smp::rdtsc();
            op(24, hist[gp..].as_ptr() as u64, (pos - gp) as u64)?;
            klog!(b'I', "gpu: agent context {} {} tokens ({}..{}) in {} ms", if gp == 0 { "re-prefill" } else { "catch-up" },
                pos - gp, gp, pos, smp::tsc_to_us(smp::rdtsc() - t0) / 1000);
            g[gp..pos].copy_from_slice(&hist[gp..]);
            unsafe { GPOS = pos };
        }
        unsafe { GPOS = 0 }; // until this step is complete
        match dst {
            Some(d) if t.len() == 1 => {
                let t0 = smp::rdtsc();
                op(40, t[0] as u64, 0)?;
                let t1 = smp::rdtsc();
                fetch_logits(d).then_some(())?;
                let t2 = smp::rdtsc();
                unsafe {
                    let s = &mut *core::ptr::addr_of_mut!(DS);
                    s.steps += 1;
                    s.engine += t1 - t0;
                    s.dma += DMA_TSC;
                    s.copy += t2 - t1 - DMA_TSC;
                    s.excl += smp::excl_asleep() as u64;
                    s.parked += smp::parked() as u64;
                    if last != 0 {
                        s.gaps += 1;
                        s.cpu += t0 - last;
                        s.max_gap = s.max_gap.max(t0 - last);
                    }
                    DS_LAST = t2;
                }
            }
            Some(d) => {
                op(24, t.as_ptr() as u64, t.len() as u64)?;
                op(32, 0, 0)?;
                fetch_logits(d).then_some(())?;
            }
            None => {
                op(24, t.as_ptr() as u64, t.len() as u64)?;
            }
        }
        g[pos..pos + t.len()].copy_from_slice(t);
        unsafe { GPOS = pos + t.len() };
        Some(())
    })().is_some();
    ok || fail(if injected { "agent context step (injected failure)" } else { "agent context step" })
}

/// The boot check of the done criteria: per prompt, the prefill logits of the CPU engine and the GPU engine
/// (cosine) and N greedy tokens on both; then the GPU decode speed.
pub fn check() {
    if !ready() {
        return;
    }
    const PROMPTS: [&[u8]; 5] = [b"Say hi in 5 words.\0", b"Explain how a CPU cache works in 3 concise sentences.\0",
        b"List three prime numbers and add them up.\0", b"What is the capital of France?\0",
        b"Write a haiku about the sea.\0"];
    const N: usize = 16;
    let vocab = unsafe { *(syms::BM_VOCAB as *const u64) } as usize;
    let rb = unsafe { entry::<extern "C" fn(u64, u64) -> u64>(20)(vocab as u64 * 4, 2) };
    if rb == 0 {
        return klog!(b'E', "gpu: check: no sysmem for the logits readback");
    }
    let (mut pass, mut worst, mut ties, mut worst_dec) = (true, 1.0f64, 0u32, 1.0f64);
    let mut toks = [0u32; 512];
    for p in PROMPTS {
        let n = unsafe { crate::engine::tok_build_chat_prompt(p.as_ptr(), toks.as_mut_ptr(), toks.len() as u64, 0, 0) } as usize;
        let t = &toks[..n];
        // CPU: prefill logits, then N greedy tokens
        smp::park_phase(true);
        llm::forward(t, 0, true);
        let cl = llm::logits();
        let cpu_l: Vec<f32> = cl.to_vec();
        let mut cpu = Vec::new();
        let mut margin = Vec::new(); // CPU top-1 minus top-2 logit at each greedy step
        let mut step_l: Vec<f32> = Vec::new();
        let mut pos = n as u64;
        for _ in 0..N {
            let x = llm::pick_greedy() as u32;
            cpu.push(x);
            margin.push(top2_gap(llm::logits()));
            if cpu.len() > 1 {
                step_l.extend_from_slice(llm::logits()); // logits after decode step cpu.len() - 1
            }
            llm::forward(&[x], pos, true);
            pos += 1;
        }
        smp::park_phase(false);
        // GPU
        let gpu_ok = (|| {
            op(0, 0, 0)?;
            op(24, t.as_ptr() as u64, n as u64)?;
            let mut x = op(32, 0, 0)? as u32;
            let lva = unsafe { *(syms::BM_LOGITS as *const u64) };
            let ok = unsafe { entry::<extern "C" fn(u64, u64, u64) -> u32>(24)(rb, lva, vocab as u64 * 4) };
            let mut g = Vec::new();
            for _ in 0..N {
                g.push(x);
                x = op(40, x as u64, 0)? as u32;
            }
            Some((ok, g))
        })();
        let Some((dma, gpu)) = gpu_ok else {
            pass = false;
            klog!(b'E', "gpu: check: the GPU engine stopped (engine fatal), prompt {:?}", p);
            break;
        };
        let gl = unsafe { core::slice::from_raw_parts(rb as *const f32, vocab) };
        let m = cpu_l.len().min(vocab);
        let cos = cosine(&cpu_l[..m], &gl[..m]);
        let same = cpu.iter().zip(&gpu).take_while(|(a, b)| a == b).count();
        worst = worst.min(cos);
        // greedy agreement up to the first step where the CPU engine itself has a near tie (top-2 gap below TIE):
        // past that point the two engines legitimately continue on different tokens. Reported, never hidden.
        let tie = same < N && margin[same] < TIE;
        ties += tie as u32;
        pass &= cos > 0.999 && (same == N || tie) && dma == 1;
        let mut s = String::new();
        let _ = write!(s, "gpu: check {:?}: {} prompt tokens, logits cos {}.{:06} over {} (cpu {} gpu {}), greedy {}/{} same",
            core::str::from_utf8(&p[..p.len() - 1]).unwrap_or("?"), n, cos as u64, ((cos - cos as u64 as f64) * 1e6) as u64, m,
            cl.len(), vocab, same, N);
        if same < N {
            let _ = write!(s, ", diverge at token {} where the CPU top-2 gap is {}.{:03}{}", same, margin[same] as u64,
                ((margin[same] - margin[same] as u64 as f32) * 1000.0) as u64, if tie { " (near tie)" } else { "" });
        }
        klog!(b'I', "{}", s);
        klog!(b'I', "gpu:   cpu {:?}", &cpu[..]);
        klog!(b'I', "gpu:   gpu {:?}", &gpu[..]);
        // first-token margin: when the two engines pick different first tokens, is it a near tie on both sides?
        let (c, g) = (cpu[0] as usize, gpu[0] as usize);
        let ml = |x: f32| (x * 1000.0) as i64;
        klog!(b'I', "gpu:   first token logits x1000: cpu[{}]={} cpu[{}]={} | gpu[{}]={} gpu[{}]={}",
            c, ml(cpu_l[c]), g, ml(cpu_l[g.min(m - 1)]), c, ml(gl[c]), g, ml(gl[g]));
        // decode steps on identical inputs: the CPU's greedy tokens fed to the GPU through the llm.rs interface
        let sn = cl.len();
        let mut buf = alloc::vec![0f32; sn];
        let (mut dmin, mut dk) = (1.0f64, 0);
        let mut steps_ok = prefill(t, &mut buf);
        for k in 0..N - 1 {
            if !steps_ok || !decode(cpu[k], &mut buf) {
                steps_ok = false;
                break;
            }
            let c = cosine(&step_l[k * sn..(k + 1) * sn], &buf);
            if c < dmin {
                (dmin, dk) = (c, k);
            }
        }
        unsafe { ENABLED = false };
        if steps_ok {
            klog!(b'I', "gpu:   {} decode steps on the CPU's tokens: worst logits cos {}.{:06} (after token {} = id {}, CPU top-2 gap {}.{:03})",
                N - 1, dmin as u64, ((dmin - dmin as u64 as f64) * 1e6) as u64, dk, cpu[dk], margin[dk + 1] as u64,
                ((margin[dk + 1] - margin[dk + 1] as u64 as f32) * 1000.0) as u64);
        }
        // T166's gate is the prefill cosine and the greedy tokens; the decode-step cosine is reported, not gated
        pass &= steps_ok;
        worst_dec = worst_dec.min(dmin);
        // measurement: the same prefill with the engine's INT8-activation paths (IMMA, DP4A) off
        unsafe { (syms::BM_USEIMMA as *mut u8).write_volatile(0) };
        let alt = op(0, 0, 0).is_some() && op(24, t.as_ptr() as u64, n as u64).is_some() && op(32, 0, 0).is_some()
            && unsafe { entry::<extern "C" fn(u64, u64, u64) -> u32>(24)(rb, *(syms::BM_LOGITS as *const u64), vocab as u64 * 4) } == 1;
        unsafe { (syms::BM_USEIMMA as *mut u8).write_volatile(1) };
        if alt {
            let c2 = cosine(&cpu_l[..m], &gl[..m]);
            klog!(b'I', "gpu:   same prefill with use_imma=0: cos {}.{:06}", c2 as u64, ((c2 - c2 as u64 as f64) * 1e6) as u64);
        }
    }
    // decode speed: 128 greedy steps after the last prompt
    let t0 = smp::rdtsc();
    let mut x = 0u32;
    let steps = 128u64;
    let mut ok = op(0, 0, 0).is_some() && op(24, toks.as_ptr() as u64, 16).is_some();
    if ok {
        x = op(32, 0, 0).unwrap_or(0) as u32;
    }
    let t1 = smp::rdtsc();
    for _ in 0..steps {
        match op(40, x as u64, 0) {
            Some(y) => x = y as u32,
            None => {
                ok = false;
                break;
            }
        }
    }
    let us = smp::tsc_to_us(smp::rdtsc() - t1).max(1);
    let pf = smp::tsc_to_us(t1 - t0).max(1);
    if ok {
        let h = steps * 100_000_000 / us;
        klog!(b'I', "gpu: [decode] {} tok in {} ms ({}.{:02} GPU tok/s), prefill 16 tok + head {} us", steps, us / 1000, h / 100, h % 100, pf);
    }
    // the llm.rs interface end to end: the boot bench prompt through gpu::prefill/decode (logits copied per token,
    // the CPU sampler picks), as with /sys/module/nvidia/parameters/enable = Y
    if ok {
        // through the file, as a user would: echo Y > /sys/module/nvidia/parameters/enable
        const P: &str = "/sys/module/nvidia/parameters/enable";
        let w = crate::fs::write(P, b"Y\n");
        let r = crate::fs::read(P, 0, 16).map(|(v, _)| v);
        klog!(b'I', "gpu: bench through the llm.rs engine interface: write Y to {} -> {:?}, read back {:?}", P, w,
            r.as_ref().map(|v| core::str::from_utf8(v).unwrap_or("?").trim()));
        let st = llm::bench();
        ok &= w.is_ok() && unsafe { ENABLED } && st.n_gen > 0;
        let _ = crate::fs::write(P, b"N\n");
    }
    klog!(b'I', "GPU CHECK {} (worst prefill cos {}.{:06}, worst decode-step cos {}.{:06}, {} of {} prompts diverge at a CPU near tie, gap < {}.{:02})",
        if pass && ok { "PASS" } else { "FAIL" }, worst as u64, ((worst - worst as u64 as f64) * 1e6) as u64,
        worst_dec as u64, ((worst_dec - worst_dec as u64 as f64) * 1e6) as u64, ties, PROMPTS.len(),
        TIE as u64, (TIE * 100.0) as u64 % 100);
    set_state(if pass && ok { "GSP-RM up, Qwen3.5 GPU engine ready, boot check PASS" } else { "GSP-RM up, GPU engine ready, boot check FAIL" });
}

/// T169 boot check of agent turns (kernel command line `gpu.agentcheck`, after agent::init): each conversation
/// runs from a fresh start three times: on the CPU engine, on the GPU engine, and on the GPU engine with an engine
/// failure injected in its last turn (the turn must finish on the CPU). Reported: the context token ids after the
/// boot prefix (tool calls, tool results, answers) CPU vs GPU, turn times, and for the failure run that the CPU
/// state equals a CPU replay of the same ids from the boot prefix (KV + DeltaNet hash).
pub fn agent_check() {
    if !ready() || !cmdline_has("gpu.agentcheck") {
        return;
    }
    const CONV: [&[&str]; 3] = [
        &["What is 17 times 23? Answer with the number only."],
        &["Which kernel version does this machine run?", "Say that again in one short sentence."],
        &["How many CPUs does this machine have?"],
    ];
    let slot = unsafe { core::mem::replace(&mut *core::ptr::addr_of_mut!(crate::agentd::SLOT_BUDGET), 0) }; // no recall: same prompts
    let root = crate::snap::root_pos() as usize;
    let (mut pass, mut same_tok, mut all_tok, mut same_conv) = (true, 0usize, 0usize, 0usize);
    let ms = |us: u64| us / 1000;
    for conv in CONV {
        let mut ids: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut times: [Vec<u64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut fell_back = false;
        for mode in 0..3 {
            set_active(mode > 0);
            crate::agent::reset();
            decode_stats_reset(); // T173
            for (k, q) in conv.iter().enumerate() {
                if mode == 2 && k == conv.len() - 1 {
                    unsafe { FAIL_IN = 8 }; // the 8th engine step of this turn fails
                }
                klog!(b'I', "gpu: agent check [{}] turn {}: {}", ["cpu", "gpu", "gpu+fail"][mode], k + 1, q);
                let t0 = smp::rdtsc();
                crate::agent::ask(q);
                times[mode].push(smp::tsc_to_us(smp::rdtsc() - t0));
            }
            if mode == 1 {
                let mut o = String::new();
                decode_stats(&mut o);
                for l in o.lines() {
                    klog!(b'I', "gpu: agent check decode stats: {}", l);
                }
            }
            if mode == 2 {
                fell_back = unsafe { FAIL_IN } == 0 && !active();
                unsafe { FAIL_IN = 0 };
            }
            let p = crate::snap::pos() as usize;
            ids[mode] = llm::rec()[root..p].to_vec();
        }
        set_active(false);
        // the failure run's CPU state against a CPU replay of its ids from the boot prefix
        let p = root + ids[2].len();
        let h_fb = llm::state_hash(p as u64).0;
        crate::snap::restore_root();
        smp::park_phase(true);
        llm::forward(&ids[2], root as u64, false);
        smp::park_phase(false);
        let h_ref = llm::state_hash(p as u64).0;
        crate::snap::invalidate(); // the live state is ahead of the root now
        let same = ids[0].iter().zip(&ids[1]).take_while(|(a, b)| a == b).count();
        // at the first difference: the CPU engine's top-2 logit gap and the rank of the GPU's token in its logits
        if same < ids[0].len().min(ids[1].len()) {
            crate::snap::restore_root();
            smp::park_phase(true);
            llm::forward(&ids[0][..same], root as u64, true);
            smp::park_phase(false);
            let l = llm::logits();
            let gap = top2_gap(l);
            let rank = l.iter().filter(|&&x| x > l[ids[1][same] as usize]).count() + 1;
            crate::snap::invalidate();
            klog!(b'I', "gpu: agent check first difference at context token {}: cpu {} gpu {}, CPU top-2 gap {}.{:03}, the GPU's token is the CPU's #{}",
                same, ids[0][same], ids[1][same], gap as u64, ((gap - gap as u64 as f32) * 1000.0) as u64, rank);
        }
        let n = ids[0].len().max(ids[1].len());
        (same_tok, all_tok) = (same_tok + same, all_tok + n);
        same_conv += (ids[0] == ids[1]) as usize;
        let fb_ok = fell_back && h_fb == h_ref;
        pass &= fb_ok;
        let t = |m: usize| times[m].iter().map(|&u| ms(u)).collect::<Vec<_>>();
        let fnv = |v: &[u32]| v.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
        klog!(b'I', "gpu: agent check {:?}: context ids cpu {} gpu {}, {} ({} same before the first difference); turn ms cpu {:?} gpu {:?}; ids fnv cpu {:#x} gpu {:#x}",
            conv[0], ids[0].len(), ids[1].len(), if ids[0] == ids[1] { "identical" } else { "DIFFER" }, same, t(0), t(1), fnv(&ids[0]), fnv(&ids[1]));
        klog!(b'I', "gpu: agent check fallback: injected failure {}, turn ms {:?}, CPU state {} a CPU replay of its {} ids (fnv {:#x} / {:#x})",
            if fell_back { "taken over by the CPU" } else { "NOT taken" }, t(2), if h_fb == h_ref { "equals" } else { "DIFFERS from" },
            ids[2].len(), h_fb, h_ref);
    }
    unsafe { crate::agentd::SLOT_BUDGET = slot };
    crate::agent::reset();
    klog!(b'I', "GPU AGENT CHECK {} ({} of {} conversations identical CPU vs GPU, {} of {} context tokens identical before the first difference; fallback {})",
        if pass { "PASS" } else { "FAIL" }, same_conv, CONV.len(), same_tok, all_tok, if pass { "ok" } else { "FAILED" });
}

/// F18 measurement (kernel command line `gpu.longcheck`, after agent::init): CPU vs GPU logits on identical ids at
/// growing positions. The ids: the boot prefix, the agent's "17 times 23" user turn (its answer token is chosen
/// after 1945 ids), then a long user text. Both engines run the ids incrementally and give the logits of the last
/// id at each checkpoint. At 1945 also: the GPU in one prefill call, and the GPU decode step (prefill 1944, then
/// decode_step on id 1944), against the incremental GPU and the CPU.
pub fn long_check() {
    if !ready() || !cmdline_has("gpu.longcheck") {
        return;
    }
    let (seq, dec) = long_seq();
    let sn = llm::logits().len();
    let v = vocab();
    let m = sn.min(v);
    let mut g = alloc::vec![0f32; sn];
    let mut cps: Vec<usize> = [1, 16, 64, 256, 511, 512, 513, 1024, 1536, 1915, dec, 2500, 3000, 4096].into_iter().filter(|&p| p <= seq.len()).collect();
    cps.sort_unstable();
    cps.dedup();
    klog!(b'I', "gpu: long check: {} ids, answer decision after {} ids, checkpoints {:?}", seq.len(), dec, &cps[..]);
    let top = |l: &[f32], k: usize| {
        let mut t: Vec<(usize, f32)> = Vec::new();
        for (i, &x) in l.iter().enumerate() {
            if t.len() < k || x > t[k - 1].1 {
                let j = t.iter().position(|&(_, y)| x > y).unwrap_or(t.len());
                t.insert(j, (i, x));
                t.truncate(k);
            }
        }
        t
    };
    let f3 = |x: f64| { let a = if x < 0.0 { -x } else { x }; (if x < 0.0 { "-" } else { "" }, a as u64, ((a - a as u64 as f64) * 1e6) as u64) };
    let cmp = |what: &str, p: usize, c: &[f32], gl: &[f32]| {
        let cos = cosine(&c[..m], &gl[..m]);
        let mad = c[..m].iter().zip(&gl[..m]).map(|(&a, &b)| if a > b { a - b } else { b - a }).fold(0f32, |a, b| if b > a { b } else { a });
        let (tc, tg) = (top(&c[..m], 5), top(&gl[..m], 5));
        let ov = tc.iter().filter(|x| tg.iter().any(|y| y.0 == x.0)).count();
        let (s, a, b) = f3(cos);
        let (_, ma, mb) = f3(mad as f64);
        klog!(b'I', "gpu: long {} pos {}: cos {}{}.{:06} max|d| {}.{:06} top1 {} (cpu {} gpu {}) top5 overlap {}/5, CPU top-2 gap {}",
            what, p, s, a, b, ma, mb, if tc[0].0 == tg[0].0 { "same" } else { "DIFF" }, tc[0].0, tg[0].0, ov,
            ((tc[0].1 - tc[1].1) * 1000.0) as i64);
        (tc, tg)
    };
    // CPU incremental, logits kept at each checkpoint
    let mut cpu: Vec<Vec<f32>> = Vec::new();
    smp::park_phase(true);
    let mut a = 0;
    for &p in &cps {
        llm::forward(&seq[a..p], a as u64, true);
        cpu.push(llm::logits().to_vec());
        a = p;
    }
    smp::park_phase(false);
    crate::snap::invalidate(); // the live state is this sequence now
    // GPU incremental
    let mut a = 0;
    let mut ok = op(0, 0, 0).is_some();
    for (i, &p) in cps.iter().enumerate() {
        ok = ok && op(24, seq[a..].as_ptr() as u64, (p - a) as u64).is_some() && op(32, 0, 0).is_some() && fetch_logits(&mut g);
        if !ok {
            return klog!(b'E', "gpu: long check: engine failed at pos {}", p);
        }
        let (tc, tg) = cmp("incr", p, &cpu[i], &g);
        if p == dec {
            klog!(b'I', "gpu: long top5 cpu {:?}", tc.iter().map(|&(i, x)| (i, (x * 1000.0) as i64)).collect::<Vec<_>>());
            klog!(b'I', "gpu: long top5 gpu {:?}", tg.iter().map(|&(i, x)| (i, (x * 1000.0) as i64)).collect::<Vec<_>>());
        }
        a = p;
    }
    let ci = cps.iter().position(|&p| p == dec).unwrap();
    // GPU at dec in one prefill call, and through the decode step
    let one = op(0, 0, 0).is_some() && op(24, seq.as_ptr() as u64, dec as u64).is_some() && op(32, 0, 0).is_some() && fetch_logits(&mut g);
    if one {
        cmp("oneshot", dec, &cpu[ci], &g);
    }
    let step = op(0, 0, 0).is_some() && op(24, seq.as_ptr() as u64, dec as u64 - 1).is_some() && op(40, seq[dec - 1] as u64, 0).is_some()
        && fetch_logits(&mut g);
    if step {
        cmp("decode", dec, &cpu[ci], &g);
    }
    // the agent's path to the decision (A2 agent check): prefix in one call, the two ids closing the system turn as
    // single-id forwards without logits, then the user turn; and variants of it at lower positions
    // plan: (end position, how): 0 one prefill call, 1 one forward per id (prefill of 1), 2 one decode_step per id
    let plans: [(&str, usize, &[(usize, u8)]); 8] = [
        ("agent", dec, &[(1915, 0), (1917, 1), (dec, 0)]),
        ("agent-again", dec, &[(1915, 0), (1917, 1), (dec, 0)]),
        ("no-singles", dec, &[(1917, 0), (dec, 0)]),
        ("singles-as-decode", dec, &[(1915, 0), (1917, 2), (dec, 0)]),
        ("singles-at-30", 64, &[(30, 0), (32, 1), (64, 0)]),
        ("singles-at-1100", 1536, &[(1100, 0), (1102, 1), (1536, 0)]),
        ("one-single-at-1915", dec, &[(1915, 0), (1916, 1), (dec, 0)]),
        ("singles-at-1915-then-1-by-1", dec, &[(1915, 0), (dec, 1)]),
    ];
    for (name, at, plan) in plans {
        let ci = cps.iter().position(|&p| p == at).unwrap();
        let mut a = 0;
        let mut ok = op(0, 0, 0).is_some();
        for &(e, how) in plan {
            match how {
                0 => ok = ok && op(24, seq[a..].as_ptr() as u64, (e - a) as u64).is_some(),
                _ => {
                    for i in a..e {
                        ok = ok && op(if how == 1 { 24 } else { 40 }, if how == 1 { seq[i..].as_ptr() as u64 } else { seq[i] as u64 }, 1).is_some();
                    }
                }
            }
            a = e;
        }
        if ok && op(32, 0, 0).is_some() && fetch_logits(&mut g) {
            let (_, tg) = cmp(name, at, &cpu[ci], &g);
            if at == dec {
                klog!(b'I', "gpu: long top5 {} {:?}", name, tg.iter().map(|&(i, x)| (i, (x * 1000.0) as i64)).collect::<Vec<_>>());
            }
        } else {
            klog!(b'E', "gpu: long plan {} failed", name);
        }
    }
    op(0, 0, 0);
    klog!(b'I', "gpu: long check done");
}

/// F20 measurement (kernel command line `gpu.detcheck`, after agent::init): the GPU engine on fixed ids, three
/// runs from a reset, FNV-1a of the whole logits buffer after every engine step (prefill chunks as the agent does
/// them, single-id prefills, 64 decode steps, a long prefill to 4096, decode steps above it). Run 3 comes after a
/// run on other ids, so VRAM left over from earlier sequences differs. Bit-exact runs print the same hashes, in
/// one boot and from boot to boot.
pub fn det_check() {
    if !ready() || !cmdline_has("gpu.detcheck") {
        return;
    }
    let (seq, dec) = long_seq();
    let mut g = alloc::vec![0f32; vocab()];
    let fnv = |l: &[f32]| l.iter().fold(0xcbf29ce484222325u64, |h, x| {
        x.to_bits().to_le_bytes().iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
    });
    let mut runs: Vec<Vec<u64>> = Vec::new();
    for r in 0..3 {
        if r == 2 {
            // other ids first: KV rows and scratch hold other values when run 3 starts
            let ok = op(0, 0, 0).is_some() && op(24, seq[100..].as_ptr() as u64, 3000).is_some() && op(32, 0, 0).is_some();
            if !ok {
                return klog!(b'E', "gpu: det check: engine failed in the dirtying run");
            }
        }
        let mut h: Vec<u64> = Vec::new();
        let step = |ok: bool, h: &mut Vec<u64>, g: &mut [f32]| ok && fetch_logits(g) && { h.push(fnv(g)); true };
        let mut ok = op(0, 0, 0).is_some();
        // the agent's way in: boot prefix, the two ids closing the system turn one by one, then the user turn
        ok = step(ok && op(24, seq.as_ptr() as u64, 1915).is_some() && op(32, 0, 0).is_some(), &mut h, &mut g);
        for i in 1915..1917 {
            ok = step(ok && op(24, seq[i..].as_ptr() as u64, 1).is_some() && op(32, 0, 0).is_some(), &mut h, &mut g);
        }
        ok = step(ok && op(24, seq[1917..].as_ptr() as u64, (dec - 1917) as u64).is_some() && op(32, 0, 0).is_some(), &mut h, &mut g);
        for i in dec..dec + 64 {
            ok = step(ok && op(40, seq[i] as u64, 0).is_some(), &mut h, &mut g);
        }
        ok = step(ok && op(24, seq[dec + 64..].as_ptr() as u64, (4096 - dec - 64) as u64).is_some() && op(32, 0, 0).is_some(), &mut h, &mut g);
        for i in 4096..4100 {
            ok = step(ok && op(40, seq[i] as u64, 0).is_some(), &mut h, &mut g);
        }
        if !ok {
            return klog!(b'E', "gpu: det check: engine failed in run {} after {} steps", r + 1, h.len());
        }
        let all = h.iter().fold(0xcbf29ce484222325u64, |a, &x| (a ^ x).wrapping_mul(0x100000001b3));
        let diff = runs.first().and_then(|r0| r0.iter().zip(&h).position(|(a, b)| a != b));
        klog!(b'I', "gpu: det run {}: {} steps, logits fnv first {:#018x} last {:#018x} all {:#018x}, {}", r + 1, h.len(), h[0],
            h[h.len() - 1], all, match (r, diff) { (0, _) => "reference".into(), (_, None) => "bit-identical to run 1".into(),
                (_, Some(k)) => alloc::format!("DIFFERS from run 1 at step {}", k + 1) });
        runs.push(h);
    }
    op(0, 0, 0);
    let same = runs.iter().all(|h| *h == runs[0]);
    klog!(b'I', "GPU DET CHECK {} (3 runs on {} fixed ids, logits bit-identical: {})", if same { "PASS" } else { "FAIL" },
        4100, if same { "yes" } else { "no" });
}

fn long_seq() -> (Vec<u32>, usize) {
    let mut seq: Vec<u32> = crate::agent::prefix_tokens().to_vec();
    let mut buf = alloc::vec![0u32; 8192];
    let n = llm::encode(b"<|im_end|>\n<|im_start|>user\nWhat is 17 times 23? Answer with the number only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", &mut buf);
    seq.extend_from_slice(&buf[..n]);
    let dec = seq.len(); // the answer's first token is picked from the logits after these ids
    let n = llm::encode(b"<|im_end|>\n<|im_start|>user\nRead this text, then continue it.\n\n", &mut buf);
    seq.extend_from_slice(&buf[..n]);
    let n = llm::encode_plain(llm::FILL_TEXT, &mut buf);
    let mut k = 0;
    while seq.len() < 4100 {
        seq.push(buf[k % n]);
        k += 1;
    }
    (seq, dec)
}

/// A CPU top-2 logit gap below this is a near tie: the GPU's numerics (FP16 activations, IMMA INT8) may pick the other.
const TIE: f32 = 0.05;

fn top2_gap(l: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::MIN, f32::MIN);
    for &x in l {
        if x > a {
            (b, a) = (a, x);
        } else if x > b {
            b = x;
        }
    }
    a - b
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        d += x * y;
        na += x * x;
        nb += y * y;
    }
    d / (sqrt(na) * sqrt(nb)).max(1e-30)
}

/// Newton square root (soft-float kernel, no libm here).
fn sqrt(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut r = if x > 1.0 { x / 2.0 } else { 1.0 };
    for _ in 0..64 {
        r = 0.5 * (r + x / r);
    }
    r
}

/// Power off after the boot check when the command line asks (GPU test windows end there).
pub fn maybe_poweroff() {
    if cmdline_has("gpu.poweroff") {
        klog!(b'I', "gpu: gpu.poweroff on the command line: powering off");
        crate::sys::poweroff();
    }
}

/// /proc/driver/nvidia/information
pub fn proc_info(o: &mut String) {
    match INFO.lock().as_ref() {
        None => o.push_str("No NVIDIA GPU found (or gpu=off).\n"),
        Some(i) => {
            let _ = writeln!(o, "Model:           NVIDIA {:04x} ({})", i.device, if i.device == 0x249c { "GeForce RTX 3080 Laptop GPU, GA104M" } else { "GA10x" });
            let _ = writeln!(o, "Bus Location:    0000:{:02x}:{:02x}.{}", i.bus, i.dev, i.func);
            let _ = writeln!(o, "BAR0:            {:#x} (registers, 16 MiB, uncached)\nBAR1:            {:#x} (VRAM aperture)\nBAR3:            {:#x}",
                i.bars[0], i.bars[1], i.bars[3]);
            let _ = writeln!(o, "NV_PMC_BOOT_0:   {:#010x}", i.boot0);
            match i.vbios {
                Some(v) => { let _ = writeln!(o, "VBIOS:           image at PROM offset {:#x}", v); }
                None => o.push_str("VBIOS:           not found at BAR0 + 0x300000\n"),
            }
            let _ = writeln!(o, "Firmware:        GSP-RM 610.43.02 (gsp.bin module)\nDriver:          ringzero gpu (upstream llm.asm nvidia_ga10x, MIT)");
            let _ = writeln!(o, "State:           {}", i.state);
        }
    }
}

/// /proc/driver/nvidia/log: what the driver printed during bring-up
pub fn proc_log(o: &mut String) {
    o.push_str(&LOG.lock());
}
