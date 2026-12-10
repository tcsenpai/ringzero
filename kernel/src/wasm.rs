// M5b: WASI preview1 programs in ring 0, from the FAT32 disk: `!wasm PATH [ARGS...] [< FILE]` (a bare NAME means
// /bin/NAME.wasm, or the coreutils tool NAME; `!run` is the same command), the agent's run_wasm tool and the GUI's
// panels. Every run gets a fresh Store; the linear memory lives in the wasm slot (mem.rs), capped at
// RINGZERO_WASM_MIB (build time, default 256). The host functions are wasi.rs, shared by two engines (T190):
// Wasmtime (wt.rs) runs a program when the build precompiled it to a .cwasm whose SHA-256 the kernel carries (the
// shipped /bin apps), wasmi 2.0 (an interpreter, no_std + alloc) runs everything else (programs built on the OS by
// cc) and is the fallback. On wasmi the program runs in fuel slices: between two slices the kernel checks the time
// budget and Ctrl-C and stops the call (no hard abort needed, the interpreter state is simply dropped); Wasmtime
// gets the same checks from a 10 ms timer tick (epoch interruption). The agent's output is cut to TOK_CAP tokens.
// A kernel heap running low stops the run instead of the kernel.
use crate::log::SBuf;
use crate::wasi::{self, Cx, Fd, Host, OpenFile, Why, CAP, CAPTURE, DEADLINE, DENIED, DROPPED, NEXT_POLL, OUT, OUT_CAP, R, WHY};
use crate::{fs, klog, println, smp};
use alloc::{format, string::String, vec::Vec};
use core::fmt::Write;
use wasmi::{Caller, Config, CustomFuelCosts, Engine, Error, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, TypedResumableCall};

/// T185: the time budget of a WASI run in seconds, /sys/module/ringzero/parameters/wasm_timeout (cc of a big C file
/// takes longer than the default on the interpreter); T187: the agent's run_wasm uses it too
static SHELL_S: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(60);
pub const PARAM: &str = "module/ringzero/parameters/wasm_timeout";

pub fn param_read() -> String {
    format!("{}", SHELL_S.load(core::sync::atomic::Ordering::Relaxed))
}

/// The budget of a run, shell or agent, in ms (wasm_timeout).
fn budget() -> u64 {
    SHELL_S.load(core::sync::atomic::Ordering::Relaxed) * 1000
}

pub fn param_write(data: &[u8]) -> Result<(), &'static str> {
    match core::str::from_utf8(data).unwrap_or("").trim().parse::<u64>() {
        Ok(n @ 1..=86400) => Ok(SHELL_S.store(n, core::sync::atomic::Ordering::Relaxed)),
        _ => Err("invalid argument: wasm_timeout takes seconds, 1 to 86400"),
    }
}
/// Fuel (about one wasm instruction each) between two checks of the budget and Ctrl-C.
const SLICE: u64 = 10_000_000;
/// M8: ... and at most this many tokens of it (6 KiB of digits is 6000 tokens: 36 s of prefill on the 2B).
const TOK_CAP: usize = 1500;
/// Largest .wasm file (CPython is 31 MB): the bytes and wasmi's module live in the kernel heap (mem.rs).
const MOD_MAX: u64 = 48 << 20;

/// Boot: the wasm slot (the memory cap) from the arena, before the snapshot pool takes the rest.
pub fn init() {
    let mib = option_env!("RINGZERO_WASM_MIB").and_then(|s| s.parse::<usize>().ok()).unwrap_or(256).clamp(16, 2048);
    let p = crate::mem::sys_mmap_anon((mib << 20) as u64);
    if (p as i64) <= 0 {
        klog!(b'W', "wasm: arena full, the WASI runtime is off");
        return;
    }
    crate::mem::set_wasm_slot(p, mib << 20);
    unsafe {
        wasi::CAP = mib << 20;
        wasi::RDRAND = raw_cpuid::CpuId::new().get_feature_info().is_some_and(|f| f.has_rdrand());
    }
    klog!(b'I', "wasm: wasmi 2.0.3 (WASI preview1), memory cap {} MiB per instance, random_get from {}", mib,
        if unsafe { wasi::RDRAND } { "RDRAND" } else { "a TSC-seeded xorshift (no RDRAND)" });
}

// ---- a run ----

pub struct Run {
    pub code: Option<i32>, // exit status (None: trap, error or stopped)
    pub msg: String,       // trap or error
    pub us: u64,
    pub fuel: Option<u64>, // wasmi's fuel; None: the run was on Wasmtime (T190)
    pub mem: u64,
    heap: u64, // M8: peak kernel heap use during the run
    why: Why,
}

/// What an engine returns: (exit status or None, trap message, fuel, linear memory bytes)
pub type Ended = (Option<i32>, String, Option<u64>, u64);

impl Run {
    pub fn status<const N: usize>(&self, o: &mut SBuf<N>, budget_ms: u64) {
        let _ = match (self.why, self.code) {
            (Why::Intr, _) => write!(o, "interrupted (Ctrl-C)"),
            (Why::Budget, _) => write!(o, "stopped: time budget exceeded"),
            (Why::Mem, _) => write!(o, "stopped: the kernel heap ran low ({} MiB in all)", crate::mem::HEAP_BYTES >> 20),
            (_, Some(c)) => write!(o, "exit {}", c),
            _ => write!(o, "trap: {}", self.msg),
        };
        let _ = write!(o, " in {} ms (budget {} ms), ", self.us / 1000, budget_ms);
        let _ = match self.fuel {
            Some(f) => write!(o, "{} M fuel", f / 1_000_000),
            None => write!(o, "wasmtime"),
        };
        let _ = write!(o, ", memory {} KiB (cap {} MiB), kernel heap peak {} MiB", self.mem >> 10, unsafe { CAP } >> 20, self.heap >> 20);
    }
}

/// (path, argv[0]) of a program: a path, or NAME = /bin/NAME, /bin/NAME.wasm, else /bin/coreutils.wasm with
/// argv[0] NAME (uutils is a multicall binary: `ls` runs coreutils' ls), like the links a Unix /bin would have.
fn program(name: &str) -> (String, String) {
    let base = name.rsplit('/').next().unwrap_or(name).trim_end_matches(".wasm");
    let p = if name.contains('/') { String::from(name) } else { format!("/bin/{}", name) };
    let in_bin = p.rsplit_once('/').is_some_and(|(d, _)| d.eq_ignore_ascii_case("/bin"));
    for c in [p.clone(), p.clone() + ".wasm"] {
        if fs::entry(&c).is_ok() || !in_bin {
            return (c, String::from(base));
        }
    }
    (String::from("/bin/coreutils.wasm"), String::from(base))
}

/// Words of a command line: spaces split, "..." keeps spaces, `< FILE` (or `<FILE`) is stdin.
/// M8: '...' too (the model writes `jq '.a' /x.json`), each kind keeps the other quote as it is; \" and \\ escape.
pub fn split(s: &str) -> Result<(Vec<String>, Option<String>), &'static str> {
    let (mut words, mut stdin, mut cur, mut redir) = (Vec::new(), None, String::new(), false);
    let mut quote: Option<char> = None;
    let mut word_done = |w: String, redir: &mut bool| {
        if core::mem::take(redir) { stdin = Some(w) } else { words.push(w) }
    };
    let mut any = false;
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        let quoted = quote.is_some();
        match ch {
            // \" and \\ outside single quotes, as in a shell (`\d` stays as it is, for regexes)
            '\\' if quote != Some('\'') && matches!(chars.peek(), Some('"' | '\\')) => {
                cur.extend(chars.next());
                any = true;
            }
            '"' | '\'' if quote.is_none() || quote == Some(ch) => {
                quote = if quoted { None } else { Some(ch) };
                any = true;
            }
            ' ' | '\t' if !quoted => {
                if any {
                    word_done(core::mem::take(&mut cur), &mut redir);
                    any = false;
                }
            }
            '<' if !quoted && !any => redir = true,
            ch => {
                cur.push(ch);
                any = true;
            }
        }
    }
    if quote.is_some() {
        return Err("unterminated quote");
    }
    if any {
        word_done(cur, &mut redir);
    }
    if redir {
        return Err("'<' needs a file name");
    }
    Ok((words, stdin))
}

fn run(words: &[String], stdin: Option<&str>, budget_ms: u64, capture: bool) -> Result<Run, String> {
    if unsafe { CAP } == 0 {
        return Err("the WASI runtime is off (no arena memory at boot)".into());
    }
    let (path, argv0) = program(&words[0]);
    let path = fs::canon(&path).map_err(String::from)?;
    let (dir, size, _) = fs::entry(&path).map_err(|e| format!("{}: {}", path, e))?;
    if dir {
        return Err(format!("{}: is a directory", path));
    }
    let stdin_fd = match stdin {
        None if capture => Fd::Null,
        None => Fd::Tty(false),
        Some(p) => {
            let p = fs::canon(p).map_err(String::from)?;
            match fs::entry(&p) {
                Ok((false, ..)) => OpenFile::new(p, false, false),
                Ok(_) => return Err(format!("{}: is a directory", p)),
                Err(e) => return Err(format!("{}: {}", p, e)),
            }
        }
    };
    let t0 = smp::rdtsc();
    unsafe {
        CAPTURE = capture;
        (*core::ptr::addr_of_mut!(OUT)).clear();
        DROPPED = 0;
        WHY = Why::None;
        DENIED = false;
        DEADLINE = t0 + smp::us_to_tsc(budget_ms * 1000);
        NEXT_POLL = 0;
    }
    let z = |s: &str| [s.as_bytes(), b"\0"].concat();
    let args = core::iter::once(z(&argv0)).chain(words[1..].iter().map(|a| z(a))).collect();
    // PYTHON_BASIC_REPL: CPython's new REPL needs termios; trying it first costs 9 s of imports
    // T131: an agent run does not write bytecode caches, which would ask y/N for a read-only python3 script
    let env = ["HOME=/", "PWD=/", "PATH=/bin", "TERM=dumb", "PYTHON_BASIC_REPL=1", "PYTHONDONTWRITEBYTECODE=1"][..5 + capture as usize]
        .iter().map(|e| z(e)).collect();
    let host = Host::new(args, env, stdin_fd, capture, argv0, t0);
    crate::mem::heap_watch();
    // T190: file writes skip the disk's cache flush until fd_close / fd_sync / the end of the run
    crate::blk::defer_flush(true);
    let r = engine(&path, size, host);
    crate::blk::defer_flush(false);
    let flushed = crate::blk::flush_deferred();
    let (code, msg, fuel, mem) = r?;
    if flushed.is_err() {
        klog!(b'W', "wasm: {}: the disk flush at the end of the run failed", path);
    }
    let heap = (crate::mem::HEAP_BYTES as u64).saturating_sub(crate::mem::heap_low().1);
    Ok(Run { code, msg, us: smp::tsc_to_us(smp::rdtsc() - t0), fuel, mem, heap, why: unsafe { WHY } })
}

/// T190: Wasmtime when the program has a pinned .cwasm (wt.rs) and /sys/module/ringzero/parameters/wasm_engine
/// allows it, else wasmi.
fn engine(path: &str, size: u64, host: Host) -> Result<Ended, String> {
    #[cfg(feature = "wasmtime")]
    if let Some(m) = crate::wt::module_for(path, size) {
        return crate::wt::exec(m, host);
    }
    wasmi_run(path, size, host)
}

// ---- wasmi ----

/// wasmi's store data: the shared Host plus the instance's memory (set after instantiation) and the memory cap.
pub struct Ctx {
    h: Host,
    mem: Option<Memory>,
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

fn wasmi_run(path: &str, size: u64, host: Host) -> Result<Ended, String> {
    if size > MOD_MAX {
        return Err(format!("{}: {} KiB, larger than the {} KiB limit for a module", path, size >> 10, MOD_MAX >> 10));
    }
    // M8: loading takes the file bytes, wasmi's copy and Vec growth steps (both buffers at once) in single big
    // allocations, which the low-heap flag cannot stop: they must fit. CPython (31 MB) panicked the kernel in a
    // 100 MiB heap with 96 MiB free, so 4x the file plus the low mark is asked for.
    let (need, free) = (4 * size + crate::mem::HEAP_LOW as u64, crate::mem::heap_free() as u64);
    if need > free {
        return Err(format!("{}: loading it needs about {} MiB of kernel heap, {} MiB is free ({} MiB in all, RINGZERO_HEAP_MIB)",
            path, need >> 20, free >> 20, crate::mem::HEAP_BYTES >> 20));
    }
    let bytes = fs::read(path, 0, size as usize).map_err(|e| format!("{}: {}", path, e))?.0;
    if !bytes.starts_with(b"\0asm") {
        // M8: wasmi's own message dumps both magic numbers, long and useless for the agent
        return Err(format!("{}: not a wasm program (the programs are in /bin: coreutils tools, rg, jq, sqlite3, lua, python3, qjs)", path));
    }
    let mut cfg = Config::default();
    cfg.consume_fuel(true);
    // T185: wasmi's default of 1000 frames trapped Lua's deep calls (its C stack limit is 200 levels of several
    // frames each); a frame costs a few dozen bytes of kernel heap, the value stack keeps its 1 MB cap
    cfg.set_max_recursion_depth(16384);
    // lazy translation charges fuel too, and running out there is not resumable (a trap, wasmi 2.0.3): only the
    // executed code pays; bytes_copied_per_fuel keeps wasmi's default
    cfg.fuel_cost(CustomFuelCosts { bytes_copied_per_fuel: 64, fuel_per_bytes_translated: 0, fuel_per_bytes_validated: 0 });
    let engine = Engine::new(&cfg);
    // T185: wasmi has no exception handling; a module that uses legacy exceptions (XCC's setjmp/longjmp) is lowered
    let bytes = match crate::wasm_eh::lower(&bytes) {
        Ok(Some(b)) => b,
        Ok(None) => bytes,
        Err(e) => return Err(format!("{}: {}", path, e)),
    };
    let module = Module::new(&engine, &bytes[..]).map_err(|e| format!("{}: not a valid wasm module: {}", path, e))?;
    drop(bytes);
    if crate::mem::heap_low().0 {
        return Err(format!("{}: loading it left the kernel heap almost full ({} MiB in all), not run", path, crate::mem::HEAP_BYTES >> 20));
    }
    let ctx = Ctx { h: host, mem: None, limits: StoreLimitsBuilder::new().memory_size(unsafe { CAP }).build() };
    let mut store = Store::new(&engine, ctx);
    store.limiter(|c| &mut c.limits);
    let mut linker = wasmi::Linker::new(&engine);
    wasi::link_wasmi(&mut linker, &module).map_err(|e| format!("linker: {}", e))?;
    crate::mem::arm_wasm_slot(true);
    let inst = linker.instantiate_and_start(&mut store, &module);
    crate::mem::arm_wasm_slot(false);
    let inst = inst.map_err(|e| format!("instantiate: {}", e))?;
    store.data_mut().mem = inst.get_memory(&store, "memory");
    let start = inst.get_typed_func::<(), ()>(&store, "_start").map_err(|_| String::from("no _start: not a WASI command"))?;
    store.set_fuel(SLICE).map_err(|e| format!("{}", e))?;
    let mut given = SLICE;
    let mut call = start.call_resumable(&mut store, ());
    let end = |e: &Error| match e.i32_exit_status() {
        Some(c) => (Some(c), String::new()),
        None => (None, format!("{}", e)),
    };
    let (code, msg) = loop {
        match call {
            Ok(TypedResumableCall::Finished(())) => break (Some(0), String::new()),
            Ok(TypedResumableCall::OutOfFuel(r)) => {
                if wasi::stop() {
                    break (None, String::new());
                }
                let more = SLICE.max(r.required_fuel());
                given += more - store.get_fuel().unwrap_or(0);
                let _ = store.set_fuel(more);
                call = r.resume(&mut store);
            }
            Ok(TypedResumableCall::HostTrap(t)) => break end(t.host_error()),
            Err(e) => break end(&e),
        }
    };
    store.data_mut().h.finish();
    let mem = inst.get_memory(&store, "memory").map_or(0, |m| m.data_size(&store) as u64);
    let fuel = given - store.get_fuel().unwrap_or(0);
    Ok((code, msg, Some(fuel), mem))
}

/// run() on the private stack (upy::on_stack), with the log line; capture is reset after.
fn go(words: &[String], stdin: Option<&str>, budget_ms: u64, capture: bool) -> Result<Run, String> {
    let mut r = Err(String::new());
    let mut ctx = SBuf::<160>::new();
    words.iter().for_each(|x| {
        let _ = write!(ctx, " {}", x);
    });
    let _ctx = crate::fault::Ctx::set(crate::fault::Slot::Run, format_args!("wasm{}", ctx.as_str()));
    crate::upy::on_stack(&mut || r = run(words, stdin, budget_ms, capture));
    unsafe { CAPTURE = false };
    let mut l = SBuf::<300>::new();
    let _ = write!(l, "wasm {}: ", words[0]);
    match &r {
        Ok(x) => x.status(&mut l, budget_ms),
        Err(e) => {
            let _ = write!(l, "{}", e);
        }
    }
    crate::log::record(b'I', l.as_str());
    r
}

/// T76b: the GraphicServer's runner (gs::idle, at the idle prompt): `/bin/gspanel PANEL`, output captured and dropped,
/// 200 ms budget, no log line (it runs every second); Err with the reason unless it exits 0.
pub fn panel_run(panel: &str) -> Result<(), String> {
    let words = [String::from("/bin/gspanel.wasm"), String::from(panel)];
    let mut r = Err(String::new());
    crate::upy::on_stack(&mut || r = run(&words, None, 200, true));
    unsafe { CAPTURE = false };
    match r? {
        Run { code: Some(0), .. } => Ok(()),
        x => {
            let mut o = SBuf::<200>::new();
            x.status(&mut o, 200);
            Err(String::from(o.as_str()))
        }
    }
}

/// `!wasm PATH|NAME [ARGS...] [< FILE]` (and `!run`): output straight to the console.
pub fn shell_cmd(arg: &str) {
    let (words, stdin) = match split(arg) {
        Ok((w, _)) if w.is_empty() => return println!("usage: !wasm PATH|NAME [ARGS...] [< FILE]  (NAME = /bin/NAME.wasm, else the coreutils tool NAME)"),
        Ok(x) => x,
        Err(e) => return println!("[wasm] {}", e),
    };
    let shell_ms = budget();
    match go(&words, stdin.as_deref(), shell_ms, false) {
        Ok(r) => {
            let mut o = SBuf::<320>::new();
            r.status(&mut o, shell_ms);
            println!("\n[wasm] {}", o.as_str());
        }
        Err(e) => println!("[wasm] {}", e),
    }
}

/// The agent's run_wasm tool: captured stdout + stderr and one status line. true = the human said no to the run's
/// first change (T131): it and every later change failed, the program changed nothing.
pub fn tool<const N: usize>(path: &str, args: &str, o: &mut SBuf<N>) -> bool {
    // M8: the 2B often puts the whole command in path (path=seq 1 3000): the words after the first are arguments
    let (path, args) = match path.trim().split_once(' ') {
        Some((p, rest)) => (p, format!("{} {}", rest, args)),
        None => (path.trim(), String::from(args)),
    };
    let r = split(&args).map_err(String::from).and_then(|(mut w, stdin)| {
        // ... or repeats the program in args (path=sqlite3, args=sqlite3 /a.db ...): that word is dropped.
        // shortcut: `echo echo` loses its argument too, revisit if a program needs its own name as argv[1]
        let stem = |s: &str| String::from(s.rsplit('/').next().unwrap_or(s).trim_end_matches(".wasm"));
        if w.first().is_some_and(|a| stem(a).eq_ignore_ascii_case(&stem(path))) {
            w.remove(0);
        }
        w.insert(0, String::from(path));
        go(&w, stdin.as_deref(), budget(), true)
    });
    match r {
        Ok(r) => {
            // T131: the human's no first, so the model (and a reader of "[tool] -> ...") sees it before the output
            if unsafe { DENIED } {
                let _ = write!(o, "NOT ALLOWED: the user answered no, so the program was not allowed to change files. Nothing was \
                    changed. Do not run it again; tell the user it was not done. The program's output:\n");
            }
            let out = unsafe { &*core::ptr::addr_of!(OUT) };
            let all = out.as_str().trim_end().as_bytes();
            let keep = tok_cut(all);
            o.push(&all[..keep]);
            let dropped = unsafe { DROPPED } + all.len() - keep;
            if dropped > 0 {
                let _ = write!(o, "\n[... {} more bytes of output dropped (the tool keeps about {} tokens): narrow the command, e.g. head, wc -l, rg -c]",
                    dropped, TOK_CAP);
            }
            // the full status (time, fuel, memory) is in the log: the model gets the outcome only
            let _ = write!(o, "{}[", if keep > 0 { "\n" } else { "" });
            let _ = match (r.why, r.code) {
                (Why::None, Some(c)) => write!(o, "exit {}", c),
                (Why::None, None) => write!(o, "trap: {}", r.msg),
                // T187: say which limit and where it is set, so a long compile is reported as such
                (Why::Budget, _) => write!(o, "stopped: time budget exceeded ({} s, set in /sys/{})", budget() / 1000, PARAM),
                _ => {
                    let mut s = SBuf::<320>::new();
                    r.status(&mut s, budget());
                    write!(o, "{}", s.as_str().split(" in ").next().unwrap_or(""))
                }
            };
            o.push(b"]");
            return unsafe { DENIED };
        }
        Err(e) => {
            let _ = write!(o, "error: {}", e);
        }
    }
    false
}

/// M8: how many bytes of `b` fit in TOK_CAP tokens of the loaded model's tokenizer (all of it when they fit),
/// cut at a line end when one is in the second half, never inside a UTF-8 character.
fn tok_cut(b: &[u8]) -> usize {
    static mut TOKS: [u32; OUT_CAP] = [0; OUT_CAP]; // a BPE token is at least one byte: OUT_CAP bytes fit
    let toks = |n: usize| crate::llm::encode_plain(&b[..n], unsafe { &mut *core::ptr::addr_of_mut!(TOKS) });
    if b.len() > OUT_CAP || toks(b.len()) <= TOK_CAP {
        return b.len().min(OUT_CAP);
    }
    let (mut lo, mut hi) = (0, b.len()); // toks(lo) <= TOK_CAP < toks(hi)
    while hi - lo > 16 {
        let mid = (lo + hi) / 2;
        if toks(mid) <= TOK_CAP { lo = mid } else { hi = mid }
    }
    while lo > 0 && b[lo] & 0xC0 == 0x80 {
        lo -= 1;
    }
    match b[..lo].iter().rposition(|&c| c == b'\n') {
        Some(i) if i > lo / 2 => i,
        _ => lo,
    }
}

/// Boot self-test of the command-line splitter (quotes, `<`).
pub fn selftest() -> bool {
    let ok = |s: &str, w: &[&str], i: Option<&str>| split(s).is_ok_and(|(a, b)| a.iter().map(|x| x.as_str()).eq(w.iter().copied()) && b.as_deref() == i);
    ok("rg -n \"fn main\" /src", &["rg", "-n", "fn main", "/src"], None)
        && ok("wc -l < /a.txt", &["wc", "-l"], Some("/a.txt"))
        && ok("cat <in x", &["cat", "x"], Some("in"))
        && ok("echo \"\"", &["echo", ""], None)
        && ok("jq '.a b' \"it's\" '\"x\"'", &["jq", ".a b", "it's", "\"x\""], None)
        && ok("python3 -c \"print(\\\"hi\\\")\" '\\\"' rg \"\\d+\"", &["python3", "-c", "print(\"hi\")", "\\\"", "rg", "\\d+"], None)
        && split("a 'b").is_err()
        && split("a \"b").is_err()
        && split("a <").is_err()
}
