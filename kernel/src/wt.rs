// T190 spike (Cargo feature `wasmtime`, off by default): Wasmtime 44 without std, runtime only (no Cranelift in
// the kernel), runs a .cwasm that tools/wtc compiled on the build box for x86_64-unknown-none. Ring 0, no virtual
// memory, no fault handler: wt_config.rs. The platform hooks are a TLS pointer (wasmtime_tls_get/set) and the
// code memory: publish_executable makes the .text pages read-only + executable (mem::protect), unpublish makes
// them writable again. WASI is a minimal preview1 subset (args, environ, clock, random, fd_write to the console,
// proc_exit); every other import returns ENOSYS. wasmi (wasm.rs) still runs everything else.
// `!wt PATH.cwasm [ARGS...]` (hidden, this build only).
use crate::{console, fs, println, smp};
use alloc::{format, string::String, sync::Arc, vec::Vec};
use core::sync::atomic::{AtomicPtr, Ordering::Relaxed};
use wasmtime::{Caller, Config, CustomCodeMemory, Engine, Error, ExternType, Linker, Module, Result, Store, StoreLimits, StoreLimitsBuilder, Val};

const W: &str = "wasi_snapshot_preview1";
const BADF: i32 = 8;
const INVAL: i32 = 28;
const NOSYS: i32 = 52;

static TLS: AtomicPtr<u8> = AtomicPtr::new(core::ptr::null_mut());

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

struct Code;

impl CustomCodeMemory for Code {
    fn required_alignment(&self) -> usize {
        4096
    }
    fn publish_executable(&self, p: *const u8, len: usize) -> Result<()> {
        match crate::mem::protect(p as u64, len as u64, true) {
            true => Ok(()),
            false => Err(Error::msg("code pages not mapped")),
        }
    }
    fn unpublish_executable(&self, p: *const u8, len: usize) -> Result<()> {
        crate::mem::protect(p as u64, len as u64, false);
        Ok(())
    }
}

fn config() -> Config {
    let mut c = Config::new();
    crate::wt_config::tune(&mut c);
    c.with_custom_code_memory(Some(Arc::new(Code)));
    // compiled code uses SSE4.2/FMA directly (no float libcalls); the kernel enables SSE/AVX at boot and its Rust
    // code is soft-float, so only the NASM engine and wasm touch XMM state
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

#[derive(Debug)]
struct Exit(i32);

impl core::fmt::Display for Exit {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        write!(f, "exit {}", self.0)
    }
}

impl core::error::Error for Exit {}

struct Host {
    args: Vec<Vec<u8>>,
    limits: StoreLimits,
    rng: u64,
    calls: u64,
}

type C<'a> = Caller<'a, Host>;

fn mem<'a>(c: &'a mut C<'_>) -> &'a mut [u8] {
    match c.get_export("memory").and_then(|e| e.into_memory()) {
        Some(m) => m.data_mut(c),
        None => &mut [],
    }
}

fn r32(m: &[u8], p: i32) -> Option<u32> {
    let p = p as u32 as usize;
    Some(u32::from_le_bytes(m.get(p..p + 4)?.try_into().ok()?))
}

fn put(m: &mut [u8], p: i32, b: &[u8]) -> i32 {
    let p = p as u32 as usize;
    match m.get_mut(p..p + b.len()) {
        Some(d) => {
            d.copy_from_slice(b);
            0
        }
        None => 21, // EFAULT
    }
}

/// args_* only (environ is empty): (count, bytes) or the strings and their pointers
fn sizes(c: &mut C, cp: i32, bp: i32) -> i32 {
    c.data_mut().calls += 1;
    let (n, b) = (c.data().args.len() as u32, c.data().args.iter().map(|a| a.len() as u32).sum::<u32>());
    let m = mem(c);
    put(m, cp, &n.to_le_bytes()) | put(m, bp, &b.to_le_bytes())
}

fn strings(c: &mut C, ptrs: i32, buf: i32) -> i32 {
    c.data_mut().calls += 1;
    let args = core::mem::take(&mut c.data_mut().args);
    let (m, mut at, mut e) = (mem(c), buf, 0);
    for (i, a) in args.iter().enumerate() {
        e |= put(m, ptrs + 4 * i as i32, &(at as u32).to_le_bytes()) | put(m, at, a);
        at += a.len() as i32;
    }
    c.data_mut().args = args;
    e
}

const DONE: &[&str] = &["args_sizes_get", "args_get", "environ_sizes_get", "environ_get", "fd_write", "proc_exit",
    "clock_time_get", "random_get", "fd_fdstat_get", "fd_prestat_get"];

fn link(l: &mut Linker<Host>, module: &Module) -> Result<()> {
    l.func_wrap(W, "args_sizes_get", |mut c: C, cp: i32, bp: i32| sizes(&mut c, cp, bp))?;
    l.func_wrap(W, "args_get", |mut c: C, p: i32, b: i32| strings(&mut c, p, b))?;
    l.func_wrap(W, "environ_sizes_get", |mut c: C, cp: i32, bp: i32| {
        let m = mem(&mut c);
        put(m, cp, &[0; 4]) | put(m, bp, &[0; 4])
    })?;
    l.func_wrap(W, "environ_get", |_: C, _: i32, _: i32| 0)?;
    l.func_wrap(W, "fd_write", |mut c: C, fd: i32, iov: i32, n: i32, nw: i32| {
        c.data_mut().calls += 1;
        if fd != 1 && fd != 2 {
            return BADF;
        }
        let m = mem(&mut c);
        let mut total = 0u32;
        for i in 0..n {
            let (Some(p), Some(len)) = (r32(m, iov + 8 * i), r32(m, iov + 8 * i + 4)) else { return 21 };
            let Some(b) = m.get(p as usize..p as usize + len as usize) else { return 21 };
            console::write_bytes(b);
            total += len;
        }
        put(m, nw, &total.to_le_bytes())
    })?;
    l.func_wrap(W, "proc_exit", |_: C, code: i32| -> Result<()> { Err(Error::new(Exit(code))) })?;
    l.func_wrap(W, "clock_time_get", |mut c: C, id: i32, _prec: i64, p: i32| {
        c.data_mut().calls += 1;
        let ns = smp::tsc_to_us(smp::rdtsc()) * 1000;
        let t = match id {
            0 => crate::sys::unix_time() * 1_000_000_000 + ns % 1_000_000_000,
            1..=3 => ns,
            _ => return INVAL,
        };
        put(mem(&mut c), p, &t.to_le_bytes())
    })?;
    l.func_wrap(W, "random_get", |mut c: C, p: i32, n: i32| {
        let mut b = Vec::with_capacity(n as u32 as usize);
        for _ in 0..n as u32 {
            let h = c.data_mut();
            h.rng ^= h.rng << 13;
            h.rng ^= h.rng >> 7;
            h.rng ^= h.rng << 17;
            b.push(h.rng as u8);
        }
        put(mem(&mut c), p, &b)
    })?;
    l.func_wrap(W, "fd_fdstat_get", |mut c: C, fd: i32, p: i32| {
        if !(0..=2).contains(&fd) {
            return BADF;
        }
        let mut st = [0u8; 24];
        st[0] = 2; // character device
        st[8..16].copy_from_slice(&0x1fff_ffffu64.to_le_bytes());
        put(mem(&mut c), p, &st)
    })?;
    l.func_wrap(W, "fd_prestat_get", |_: C, _: i32, _: i32| BADF)?; // no preopened dirs in the spike
    // shortcut: the rest of preview1 is ENOSYS here; T190 ports wasm.rs's host layer
    for i in module.imports() {
        if let (W, ExternType::Func(ty)) = (i.module(), i.ty()) {
            if !DONE.contains(&i.name()) {
                l.func_new(W, i.name(), ty.clone(), |_, _, r: &mut [Val]| {
                    if let Some(v) = r.first_mut() {
                        *v = Val::I32(NOSYS);
                    }
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

fn host(words: &[String]) -> Host {
    Host {
        args: words.iter().map(|a| [a.as_bytes(), b"\0"].concat()).collect(),
        limits: StoreLimitsBuilder::new().memory_size(256 << 20).build(),
        rng: smp::rdtsc() | 1,
        calls: 0,
    }
}

fn ms(t: u64) -> String {
    let us = smp::tsc_to_us(t);
    format!("{}.{:03}", us / 1000, us % 1000)
}

fn run(words: &[String]) -> core::result::Result<String, String> {
    let path = fs::canon(&words[0]).map_err(String::from)?;
    let (_, size, _) = fs::entry(&path).map_err(|e| format!("{}: {}", path, e))?;
    let bytes = fs::read(&path, 0, size as usize).map_err(|e| format!("{}: {}", path, e))?.0;
    let t0 = smp::rdtsc();
    let engine = Engine::new(&config()).map_err(|e| format!("engine: {:?}", e))?;
    let module = unsafe { Module::deserialize(&engine, &bytes) }.map_err(|e| format!("deserialize: {:?}", e))?;
    drop(bytes);
    let t1 = smp::rdtsc();
    let mut linker = Linker::new(&engine);
    link(&mut linker, &module).map_err(|e| format!("linker: {:?}", e))?;
    let mut store = Store::new(&engine, host(words));
    store.limiter(|h| &mut h.limits);
    store.set_epoch_deadline(u64::MAX / 2);
    let inst = linker.instantiate(&mut store, &module).map_err(|e| format!("instantiate: {:?}", e))?;
    let start = inst.get_typed_func::<(), ()>(&mut store, "_start").map_err(|e| format!("_start: {:?}", e))?;
    let t2 = smp::rdtsc();
    let end = match start.call(&mut store, ()) {
        Ok(()) => String::from("exit 0"),
        Err(e) => match e.downcast_ref::<Exit>() {
            Some(x) => format!("{}", x),
            None => format!("trap: {:?}", e),
        },
    };
    let t3 = smp::rdtsc();
    let calls = store.data().calls;
    let mem = inst.get_memory(&mut store, "memory").map_or(0, |m| m.data_size(&store));
    drop(store);
    drop(module); // unpublish: the code pages go back to writable before the heap reuses them
    Ok(format!("{} in {} ms (load {} ms, link+instantiate {} ms, run {} ms), {} host calls, memory {} KiB",
        end, ms(t3 - t0), ms(t1 - t0), ms(t2 - t1), ms(t3 - t2), calls, mem >> 10))
}

/// `!wt PATH.cwasm [ARGS...]`
pub fn shell_cmd(arg: &str) {
    let words = match crate::wasm::split(arg) {
        Ok((w, _)) if !w.is_empty() => w,
        _ => return println!("usage: !wt PATH.cwasm [ARGS...]  (T190 spike: a module precompiled by tools/wtc)"),
    };
    let (wp, nxe) = unsafe {
        let (cr0, efer_lo): (u64, u32);
        core::arch::asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        core::arch::asm!("rdmsr", in("ecx") 0xC000_0080u32, out("eax") efer_lo, out("edx") _, options(nomem, nostack));
        (cr0 >> 16 & 1, efer_lo >> 11 & 1)
    };
    let mut r = Err(String::new());
    crate::upy::on_stack(&mut || r = run(&words));
    let line = match r {
        Ok(s) => s,
        Err(e) => e,
    };
    println!("\n[wt] {} (wasmtime 44.0.3, CR0.WP={} EFER.NXE={})", line, wp, nxe);
    crate::log::record(b'I', &format!("wt {}: {}", words[0], line));
}
