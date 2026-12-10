// T190: Wasmtime 44 (runtime only, no Cranelift in the kernel) runs the shipped /bin apps from .cwasm files that the
// build precompiled on the host (tools/wtc, `make cwasm`). Ring 0, no virtual memory, no fault handler (wt_config.rs):
// every bounds check, division and stack check is explicit in the compiled code.
// - Trust: the build writes the SHA-256 of every .cwasm, with the SHA-256 of the .wasm it was compiled from, into the
//   kernel (RINGZERO_CWASM, build.rs). A run of a program whose .wasm hash is in that list loads
//   /var/lib/ringzero/cwasm/NAME.cwasm (WASI programs cannot write there, wasi.rs data_ro) and runs it only if its
//   hash is the pinned one; anything else runs on wasmi (wasm.rs), as do all programs built on the OS.
// - Code: one region of the arena, split to 4 KiB pages at boot (mem::code_region_init). A .cwasm is read straight
//   into it and used in place (Module::deserialize_raw); its .text becomes read-only + executable, the rest of the
//   region stays read-write + NX (W^X, mem::protect). Loaded modules stay cached there; a new one goes in the first
//   gap that fits, the least recently used ones leave until one does.
// - Memory: the linear memory is the wasm slot (SlotMemory, the same 256 MiB region wasmi uses), never moved.
// - Ctrl-C, the budget, a low heap: the BSP's TSC-deadline timer ticks every 10 ms while Wasmtime runs (interrupts
//   are on for the run), the tick advances the engine's epoch, and the deadline callback at the next loop header or
//   function entry calls wasi::stop(), the check wasmi makes between fuel slices.
// The platform hooks Wasmtime needs without std: one TLS pointer, the page size, the code memory and the host memory.
use crate::wasi::{self, Cx, Host, R, CAP, WHY};
use crate::{fs, klog, smp};
use alloc::{boxed::Box, format, string::String, sync::Arc, vec, vec::Vec};
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering::Relaxed};
use wasmtime::{Caller, Config, CustomCodeMemory, Engine, Error, LinearMemory, Linker, MemoryCreator, MemoryType, Module, Store,
    StoreLimits, StoreLimitsBuilder, UpdateDeadline};

/// RINGZERO_CODE_MIB (build time, default 192): the code region. Every shipped .cwasm fits at once (about 180 MiB,
/// coreutils alone 57 MiB): with 96 MiB, a round of ls, rg, jq, lua, sqlite3 and cc reloaded coreutils every time.
const CODE_MIB: u64 = crate::agent::env_num(option_env!("RINGZERO_CODE_MIB"), 192, 1024) as u64;
/// The epoch tick while Wasmtime runs (the input poll of wasi::stop is every 10 ms too).
const TICK_US: u64 = 10_000;
const DIR: &str = "/var/lib/ringzero/cwasm";
/// `name wasm-sha256 cwasm-sha256` per line, from tools/cwasm.sh (empty: no pinned modules, everything on wasmi).
const MANIFEST: &str = include_str!(concat!(env!("OUT_DIR"), "/cwasm.txt"));
pub const PARAM: &str = "module/ringzero/parameters/wasm_engine";

static TLS: AtomicPtr<u8> = AtomicPtr::new(core::ptr::null_mut());
static ENGINE: spin::Once<Engine> = spin::Once::new();
static TICKING: AtomicBool = AtomicBool::new(false);
/// wasm_engine: Wasmtime for pinned programs (default) or wasmi for every run (A/B, a suspected Wasmtime problem).
static USE: AtomicBool = AtomicBool::new(true);

// one pointer of thread-local state: wasm runs on the BSP only, one run at a time
#[unsafe(no_mangle)]
extern "C" fn wasmtime_tls_get() -> *mut u8 {
    TLS.load(Relaxed)
}

#[unsafe(no_mangle)]
extern "C" fn wasmtime_tls_set(p: *mut u8) {
    TLS.store(p, Relaxed)
}

#[unsafe(no_mangle)]
extern "C" fn wasmtime_page_size() -> usize {
    4096
}

// ---- the epoch tick (vector idt::TIMER_VECTOR, also smp::idle_wait's wake-up) ----

core::arch::global_asm!(
    ".global wt_tick_isr",
    "wt_tick_isr:",
    "push rax", "push rcx", "push rdx", "push rsi", "push rdi", "push r8", "push r9", "push r10", "push r11",
    "cld",
    "call {tick}",
    "pop r11", "pop r10", "pop r9", "pop r8", "pop rdi", "pop rsi", "pop rdx", "pop rcx", "pop rax",
    "iretq",
    tick = sym tick,
);

unsafe extern "C" {
    fn wt_tick_isr();
}

/// The timer interrupt: while a Wasmtime run is on, advance the epoch and re-arm; always EOI. Soft-float Rust: no
/// XMM register is touched, so the compiled code's state survives (9 saved registers + the 40-byte frame keep the
/// call 16-byte aligned).
extern "C" fn tick() {
    if TICKING.load(Relaxed) {
        if let Some(e) = ENGINE.get() {
            e.increment_epoch();
        }
        smp::timer_in(TICK_US);
    }
    smp::eoi();
}

// ---- code memory: the pre-split region ----

struct Region {
    base: u64,
    len: u64,
    mods: Vec<Cached>, // sorted by offset
    clock: u64,
}

struct Cached {
    name: String,
    size: u64,
    mtime: u32,
    off: u64,
    len: u64, // size rounded up to 4 KiB
    used: u64,
    module: Module,
}

static REGION: spin::Mutex<Region> = spin::Mutex::new(Region { base: 0, len: 0, mods: Vec::new(), clock: 0 });

impl Region {
    /// The offset of the first gap of `len` bytes, evicting the least recently used modules until there is one.
    fn place(&mut self, len: u64) -> u64 {
        loop {
            let mut at = 0;
            for c in &self.mods {
                if c.off - at >= len {
                    return at;
                }
                at = c.off + c.len;
            }
            if self.len - at >= len {
                return at;
            }
            // dropping the Module unpublishes its code (pages writable + NX again)
            let lru = (0..self.mods.len()).min_by_key(|&i| self.mods[i].used).expect("a module larger than the region");
            self.mods.remove(lru);
        }
    }
}

/// (bytes of cached modules, region bytes, modules cached) for /proc/meminfo
pub fn code_usage() -> (u64, u64, u64) {
    let r = REGION.lock();
    (r.mods.iter().map(|c| c.len).sum(), r.len, r.mods.len() as u64)
}

struct Code;

impl CustomCodeMemory for Code {
    fn required_alignment(&self) -> usize {
        4096
    }
    fn publish_executable(&self, p: *const u8, len: usize) -> wasmtime::Result<()> {
        match crate::mem::protect(p as u64, len as u64, true) {
            true => Ok(()),
            false => Err(Error::msg("code outside the code region")),
        }
    }
    fn unpublish_executable(&self, p: *const u8, len: usize) -> wasmtime::Result<()> {
        crate::mem::protect(p as u64, len as u64, false);
        Ok(())
    }
}

// ---- linear memory: the wasm slot ----

struct SlotMemory {
    p: *mut u8,
    size: usize,
    cap: usize,
}

// the slot is one region of the arena, used by one run at a time on the BSP
unsafe impl Send for SlotMemory {}
unsafe impl Sync for SlotMemory {}

unsafe impl LinearMemory for SlotMemory {
    fn byte_size(&self) -> usize {
        self.size
    }
    fn byte_capacity(&self) -> usize {
        self.cap
    }
    fn grow_to(&mut self, new: usize) -> wasmtime::Result<()> {
        if new > self.cap {
            return Err(Error::msg("the wasm memory slot is full"));
        }
        if new > self.size {
            unsafe { core::ptr::write_bytes(self.p.add(self.size), 0, new - self.size) }; // the slot is reused
            self.size = new;
        }
        Ok(())
    }
    fn as_ptr(&self) -> *mut u8 {
        self.p
    }
}

impl Drop for SlotMemory {
    fn drop(&mut self) {
        crate::mem::slot_release();
    }
}

struct Slot;

unsafe impl MemoryCreator for Slot {
    fn new_memory(&self, _ty: MemoryType, min: usize, _max: Option<usize>, _res: Option<usize>, _guard: usize)
        -> Result<Box<dyn LinearMemory>, String> {
        let (p, cap) = crate::mem::slot_claim().ok_or_else(|| String::from("one linear memory per run (the wasm slot is taken)"))?;
        let mut m = SlotMemory { p, size: 0, cap: cap.min(unsafe { CAP }) };
        m.grow_to(min).map_err(|e| format!("{}", e))?;
        Ok(Box::new(m))
    }
}

// ---- engine ----

fn config() -> Config {
    let mut c = Config::new();
    crate::wt_config::tune(&mut c);
    c.with_custom_code_memory(Some(Arc::new(Code)));
    c.with_host_memory(Arc::new(Slot));
    // compiled code uses SSE4.2/FMA directly (no float libcalls); the kernel enables SSE/AVX at boot and its Rust
    // code is soft-float, so only the NASM engine and wasm touch XMM state (they do not interleave on the BSP)
    unsafe {
        c.x86_float_abi_ok(true);
        c.detect_host_feature(|f| {
            let i = raw_cpuid::CpuId::new().get_feature_info()?;
            match f {
                "sse3" => Some(i.has_sse3()),
                "ssse3" => Some(i.has_ssse3()),
                "sse4.1" => Some(i.has_sse41()),
                "sse4.2" => Some(i.has_sse42()),
                "fma" => Some(i.has_fma()),
                _ => None,
            }
        });
    }
    c
}

/// Boot, after wasm::init and before the snapshot pool takes the arena: the code region, the timer handler.
pub fn init() {
    let Some((base, len)) = crate::mem::code_region_init(CODE_MIB << 20) else {
        return klog!(b'W', "wt: arena full, no code region: every WASI program runs on wasmi");
    };
    *REGION.lock() = Region { base: base as u64, len, mods: Vec::new(), clock: 0 };
    crate::idt::set_timer(wt_tick_isr);
    let n = MANIFEST.lines().filter(|l| !l.trim().is_empty()).count();
    let (pt, max) = crate::mem::pt_usage();
    klog!(b'I', "wt: Wasmtime 44.0.3 AOT, {} pinned .cwasm, code region {} MiB (4 KiB pages, W^X), heap NX {}, page tables {}/{}, SHA-256 self-test {} ({}){}",
        n, len >> 20, if crate::mem::nx() { "on" } else { "off (no EFER.NXE)" }, pt, max,
        if crate::sha256::selftest() { "PASS" } else { "FAIL" }, if crate::sha256::has_ni() { "SHA-NI" } else { "portable" },
        if smp::has_deadline_timer() { "" } else { "; no TSC-deadline timer: Ctrl-C and the budget act only at WASI calls" });
}

fn engine() -> Result<&'static Engine, String> {
    if let Some(e) = ENGINE.get() {
        return Ok(e);
    }
    let e = Engine::new(&config()).map_err(|e| format!("wasmtime engine: {:?}", e))?;
    Ok(ENGINE.call_once(|| e))
}

pub fn param_read() -> String {
    String::from(if USE.load(Relaxed) { "wasmtime" } else { "wasmi" })
}

pub fn param_write(d: &[u8]) -> Result<(), &'static str> {
    match core::str::from_utf8(d).unwrap_or("").trim() {
        "wasmtime" => Ok(USE.store(true, Relaxed)),
        "wasmi" => Ok(USE.store(false, Relaxed)),
        _ => Err("invalid argument: wasm_engine is wasmtime (pinned .cwasm when there is one) or wasmi"),
    }
}

// ---- which programs, and the pinned hashes ----

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{:02x}", b)).collect()
}

/// (path, size, mtime) -> SHA-256 hex of a .wasm: hashing coreutils.wasm (10 MB) on every `ls` would cost more than
/// the run. A changed file has a new size or mtime and is hashed again.
static WASM_SHA: spin::Mutex<Vec<(String, u64, u32, String)>> = spin::Mutex::new(Vec::new());

fn sha_file(path: &str, size: u64) -> Result<String, &'static str> {
    let mut h = crate::sha256::Sha256::new();
    let mut buf = vec![0u8; (1 << 20).min(size as usize).max(1)];
    let mut off = 0;
    while off < size {
        let (n, _) = fs::read_into(path, off, &mut buf)?;
        if n == 0 {
            return Err("short read");
        }
        h.update(&buf[..n]);
        off += n as u64;
    }
    Ok(hex(&h.finish()))
}

fn wasm_sha(path: &str, size: u64, mtime: u32) -> Option<String> {
    if let Some(e) = WASM_SHA.lock().iter().find(|e| e.0 == path && e.1 == size && e.2 == mtime) {
        return Some(e.3.clone());
    }
    let s = sha_file(path, size).ok()?;
    let mut c = WASM_SHA.lock();
    c.retain(|e| e.0 != path);
    c.push((String::from(path), size, mtime, s.clone()));
    Some(s)
}

/// The pinned (name, cwasm sha256) for a .wasm hash.
fn pinned(wasm: &str) -> Option<(&'static str, &'static str)> {
    MANIFEST.lines().find_map(|l| {
        let mut w = l.split_whitespace();
        let (n, a, b) = (w.next()?, w.next()?, w.next()?);
        (a == wasm).then_some((n, b))
    })
}

/// T190: the Module for `path` when it has a pinned .cwasm and Wasmtime is on, loaded (verified) or from the cache;
/// None: run it on wasmi. A .cwasm whose hash is not the pinned one is refused (logged).
pub fn module_for(path: &str, size: u64) -> Option<Module> {
    if !USE.load(Relaxed) || REGION.lock().len == 0 || size < 8 {
        return None;
    }
    let (_, mtime) = fs::meta(path).ok()?;
    let (name, want) = pinned(&wasm_sha(path, size, mtime)?)?;
    let cpath = format!("{}/{}.cwasm", DIR, name);
    let Ok((csize, cmtime)) = fs::meta(&cpath) else {
        klog!(b'W', "wt: {} is pinned but {} is missing: wasmi", path, cpath);
        return None;
    };
    let mut r = REGION.lock();
    r.clock += 1;
    let now = r.clock;
    if let Some(c) = r.mods.iter_mut().find(|c| c.name == name && c.size == csize && c.mtime == cmtime) {
        c.used = now;
        return Some(c.module.clone());
    }
    let len = (csize + 4095) & !4095;
    if len > r.len {
        klog!(b'W', "wt: {} is {} MiB, larger than the code region ({} MiB): wasmi", cpath, csize >> 20, r.len >> 20);
        return None;
    }
    r.mods.retain(|c| c.name != name);
    let off = r.place(len);
    let at = r.base + off;
    let t0 = smp::rdtsc();
    // the region is read-write + NX here: nothing of it is published
    let buf = unsafe { core::slice::from_raw_parts_mut(at as *mut u8, csize as usize) };
    match fs::read_into(&cpath, 0, buf) {
        Ok((n, _)) if n as u64 == csize => {}
        _ => {
            klog!(b'W', "wt: {}: read failed: wasmi", cpath);
            return None;
        }
    }
    let t1 = smp::rdtsc();
    let got = hex(&crate::sha256::digest(buf));
    let t2 = smp::rdtsc();
    if got != want {
        klog!(b'W', "wt: {}: SHA-256 {} is not the pinned {}: refused, {} runs on wasmi", cpath, got, want, path);
        return None;
    }
    let e = engine().map_err(|e| klog!(b'W', "wt: {}", e)).ok()?;
    // the bytes stay where they are for the module's life: the cache entry owns that part of the region
    let m = match unsafe { Module::deserialize_raw(e, NonNull::from(&buf[..])) } {
        Ok(m) => m,
        Err(err) => {
            klog!(b'W', "wt: {}: {:?}: wasmi", cpath, err);
            return None;
        }
    };
    let t3 = smp::rdtsc();
    let i = r.mods.partition_point(|c| c.off < off);
    r.mods.insert(i, Cached { name: String::from(name), size: csize, mtime: cmtime, off, len, used: now, module: m.clone() });
    let used: u64 = r.mods.iter().map(|c| c.len).sum();
    klog!(b'I', "wt: {} loaded for {}: {} KiB, read {} ms, sha256 {} ms, deserialize {} ms; code region {}/{} MiB, {} cached",
        cpath, path, csize >> 10, ms(t1 - t0), ms(t2 - t1), ms(t3 - t2), used >> 20, r.len >> 20, r.mods.len());
    Some(m)
}

fn ms(t: u64) -> String {
    let us = smp::tsc_to_us(t);
    format!("{}.{:03}", us / 1000, us % 1000)
}

// ---- a run ----

#[derive(Debug)]
struct Exit(i32);

impl core::fmt::Display for Exit {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        write!(f, "exit {}", self.0)
    }
}

impl core::error::Error for Exit {}

pub fn exit_err(code: i32) -> Error {
    Error::new(Exit(code))
}

pub fn stop_err(s: wasi::Stop) -> Error {
    Error::msg(s.0)
}

/// Wasmtime's store data: the shared Host plus the instance's memory and the memory cap.
pub struct Ctx {
    h: Host,
    mem: Option<wasmtime::Memory>,
    limits: StoreLimits,
}

impl Cx for Caller<'_, Ctx> {
    fn mh(&mut self) -> R<(&mut [u8], &mut Host)> {
        let m = self.data().mem.ok_or(wasi::FAULT)?;
        let (b, c) = m.data_and_store_mut(self);
        Ok((b, &mut c.h))
    }
    fn h(&mut self) -> &mut Host {
        &mut self.data_mut().h
    }
}

/// Interrupts on and the tick armed for the guard's life (the run), off after.
struct Ticking;

impl Ticking {
    fn on() -> Ticking {
        TICKING.store(true, Relaxed);
        if smp::has_deadline_timer() {
            smp::timer_in(TICK_US);
        }
        unsafe { core::arch::asm!("sti", options(nomem, nostack)) };
        Ticking
    }
}

impl Drop for Ticking {
    fn drop(&mut self) {
        unsafe { core::arch::asm!("cli", options(nomem, nostack)) };
        TICKING.store(false, Relaxed);
    }
}

pub fn exec(m: Module, host: Host) -> Result<crate::wasm::Ended, String> {
    let e = engine()?;
    let limits = StoreLimitsBuilder::new().memory_size(unsafe { CAP }).memories(1).build();
    let mut store = Store::new(e, Ctx { h: host, mem: None, limits });
    store.limiter(|c| &mut c.limits);
    store.set_epoch_deadline(1);
    store.epoch_deadline_callback(|_| if wasi::stop() { Err(Error::msg("stopped")) } else { Ok(UpdateDeadline::Continue(1)) });
    let mut linker = Linker::new(e);
    wasi::link_wasmtime(&mut linker, &m).map_err(|e| format!("linker: {}", e))?;
    let (inst, r) = {
        let _t = Ticking::on();
        let inst = linker.instantiate(&mut store, &m).map_err(|e| format!("instantiate: {}", e))?;
        store.data_mut().mem = inst.get_memory(&mut store, "memory");
        let start = inst.get_typed_func::<(), ()>(&mut store, "_start").map_err(|_| String::from("no _start: not a WASI command"))?;
        (inst, start.call(&mut store, ()))
    };
    let (code, msg) = match r {
        Ok(()) => (Some(0), String::new()),
        Err(e) => match (e.downcast_ref::<Exit>(), e.downcast_ref::<wasmtime::Trap>()) {
            (Some(x), _) => (Some(x.0), String::new()),
            _ if unsafe { WHY } != wasi::Why::None => (None, String::new()),
            (_, Some(t)) => (None, format!("{}", t)),
            _ => (None, format!("{}", e)),
        },
    };
    store.data_mut().h.finish();
    let mem = inst.get_memory(&mut store, "memory").map_or(0, |m| m.data_size(&store) as u64);
    Ok((code, msg, None, mem))
}
