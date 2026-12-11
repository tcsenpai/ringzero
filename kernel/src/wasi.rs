// T190: the WASI preview1 host layer, shared by both engines: wasmi (wasm.rs, the interpreter) and Wasmtime (wt.rs,
// host-precompiled .cwasm). Moved out of wasm.rs (M5b); what it does is unchanged. The host functions map WASI onto
// fs.rs: the preopened dir "/" as fd 3 (and T184 ".", the same dir, as fd 4), paths resolved under it ('..' above /
// is refused), /var/lib/ringzero (ringzero's data, T55) read-only (EACCES), the virtual /proc, /sys and /etc files
// EROFS; /dev is Fd::Dev and Fd::Tty. stdout/stderr go to the console, or into a buffer for the agent. WASI calls we
// do not implement return ENOSYS, logged once. M8: a shell run has the console as its terminal: stdin is typed lines
// (REPLs), /dev/tty is raw input (editors), isatty() is true. Open files keep their fatfs handle.
// Each engine gives the functions the guest memory and the Host through the Cx trait, and registers them with
// link_wasi!, so the list of imports exists once. T190 (user decision): a write to a file no longer flushes the disk
// (the virtio cache flush, a host fsync); fd_close, fd_sync, fd_datasync and the end of the run do (blk::defer_flush).
use crate::log::SBuf;
use crate::{console, fs, klog, shell, smp};
use alloc::{format, string::String, vec, vec::Vec};

pub const W: &str = "wasi_snapshot_preview1";
/// Captured output for the agent (the tool result cap is 8 KiB, the status line needs some room).
pub const OUT_CAP: usize = 6144;

const READ_MAX: usize = 1 << 20; // per fd_read call

// errno (WASI preview1)
const ACCES: i32 = 2;
const BADF: i32 = 8;
const EXIST: i32 = 20;
pub const FAULT: i32 = 21;
const INVAL: i32 = 28;
const IO: i32 = 29;
const ISDIR: i32 = 31;
const NOENT: i32 = 44;
const NOSPC: i32 = 51;
const NOSYS: i32 = 52;
const EPIPE: i32 = 64;
const NOTDIR: i32 = 54;
const NOTEMPTY: i32 = 55;
const ROFS: i32 = 69;
const SPIPE: i32 = 70;
const NOTCAPABLE: i32 = 76;
const RIGHTS: u64 = 0x1fff_ffff; // all 29 rights
const FD_WRITE: u64 = 1 << 6;
const SEEK: u64 = 1 << 2;
const TELL: u64 = 1 << 5;

pub static mut CAP: usize = 0;
pub static mut RDRAND: bool = false;
pub static mut OUT: SBuf<OUT_CAP> = SBuf::new();
pub static mut CAPTURE: bool = false;
pub static mut DROPPED: usize = 0;
/// T195: the stdout of a pipeline stage that is not the last one (Fd::Pipe); the next stage reads it (Fd::Mem).
pub static mut PIPE: Vec<u8> = Vec::new();
/// T195: stages run one after another, so a pipe holds a stage's whole output: past this a write fails with EPIPE.
pub const PIPE_CAP: usize = 16 << 20;
pub static mut DEADLINE: u64 = 0;
pub static mut NEXT_POLL: u64 = 0;
pub static mut WHY: Why = Why::None;
/// T131: the human said no to this agent run's first change (read by tool for the Declined outcome).
pub static mut DENIED: bool = false;
/// T132: the human said yes to a change in this agent turn (the turn gate in agent.rs, or a run's y/N): later
/// agent runs of the turn change files without asking again. agent::ask clears it at the start of a turn.
pub static mut TURN_YES: bool = false;

#[derive(Clone, Copy, PartialEq)]
pub enum Why {
    None,
    Intr,
    Budget,
    Mem, // M8: the kernel heap ran low (mem.rs), the run is stopped instead of the kernel
}

pub fn out(b: &[u8]) {
    unsafe {
        if CAPTURE {
            DROPPED += (*core::ptr::addr_of_mut!(OUT)).push_cut(b);
        } else {
            console::write_bytes(b);
        }
    }
}

/// True once the run must stop (Ctrl-C or past the deadline). Input is polled every 10 ms (a port read is a VM exit).
pub fn stop() -> bool {
    crate::net::tick();
    let now = smp::rdtsc();
    unsafe {
        if WHY == Why::None && now >= NEXT_POLL {
            NEXT_POLL = now + smp::us_to_tsc(10_000);
            if shell::poll_intr() {
                WHY = Why::Intr;
            }
        }
        if WHY == Why::None && now >= DEADLINE {
            WHY = Why::Budget;
        }
        if WHY == Why::None && crate::mem::heap_low().0 {
            WHY = Why::Mem;
        }
        WHY != Why::None
    }
}

// ---- host state ----

pub struct OpenFile {
    path: String,
    pos: u64,
    append: bool,
    write: bool,
    h: Option<fs::File>, // M8: the open fatfs file, opened on first use (see drop_handles)
    virt: Option<Vec<u8>>, // T54: a /proc file, generated when it is opened
}

impl OpenFile {
    pub fn new(path: String, append: bool, write: bool) -> Fd {
        Fd::File(OpenFile { path, pos: 0, append, write, h: None, virt: None })
    }
    fn len(&mut self) -> R<u64> {
        match &self.virt {
            Some(v) => Ok(v.len() as u64),
            None => fs::len(self.handle()?).map_err(errno),
        }
    }
    fn handle(&mut self) -> R<&mut fs::File> {
        if self.h.is_none() {
            self.h = Some(fs::open(&self.path).map_err(errno)?);
        }
        Ok(self.h.as_mut().unwrap())
    }
}

pub enum Fd {
    Null,           // stdin of the agent's runs (no `<`): always at EOF
    Con,            // stdout, stderr
    Tty(bool),      // M8: console input, from the shell only: fd 0 (line mode) or /dev/tty (raw = true)
    Dir(String, bool), // path, preopened
    File(OpenFile),
    Dev(u8, u64),   // T55: /dev/null (b'n'), zero, urandom and random (b'r'), vda (b'v'): kind, read position
    Power,          // T55: /sys/power/state opened for writing
    Sock(alloc::boxed::Box<dyn crate::http::Conn>), // E8: /dev/tcp/HOST/PORT, /dev/tls/HOST/PORT (bash's convention)
    Gs(usize, Vec<u8>), // T76b: /dev/gs/<panel> opened for writing: the panel, a command line not ended yet
    App(AppTab, Vec<u8>), // T76c: /dev/gs/new opened read-write: an app tab (closed with the fd), a line not ended yet
    Pipe,           // T195: stdout (or 2>&1 stderr) of a pipeline stage that is not the last: into PIPE
    Mem(Vec<u8>, usize), // T195: stdin of a later pipeline stage: the previous stage's output, read position
}

/// T76c: an app tab of the GraphicServer; dropping the fd (close, renumber, the end of the run) removes the tab.
pub struct AppTab(u32);

impl Drop for AppTab {
    fn drop(&mut self) {
        crate::gs::app_close(self.0);
    }
}

/// T76c: wait for input from `f` (mouse packets, an app tab's events), at most `ms` (None: until some comes); Ctrl-C
/// stops the run. Like a console read, the wait does not count against the run's time budget.
fn wait_for<T>(ms: Option<u64>, mut f: impl FnMut() -> Option<T>) -> Result<Option<T>, Stop> {
    let t0 = smp::rdtsc();
    let end = ms.map(|ms| t0 + smp::us_to_tsc(ms * 1000));
    let r = loop {
        if let Some(v) = f() {
            break Ok(Some(v));
        }
        if shell::poll_intr() {
            unsafe { WHY = Why::Intr };
            break Err(Stop("interrupted while waiting for input"));
        }
        if end.is_some_and(|e| smp::rdtsc() >= e) {
            break Ok(None);
        }
        smp::idle_wait();
    };
    unsafe { DEADLINE += smp::rdtsc() - t0 };
    r
}

pub struct Host {
    args: Vec<Vec<u8>>, // NUL-terminated
    env: Vec<Vec<u8>>,
    fds: Vec<Option<Fd>>,
    t0: u64,
    epoch_ns: u64,
    rng: u64,
    nosys: Vec<String>,
    tty: bool,       // M8: a shell run: the console is a terminal (isatty), stdin is typed lines
    line: Vec<u8>,   // typed input not read yet
    last_cr: bool,   // the last typed byte was \r (a following \n is the same Enter)
    prog: String,    // argv[0], named in the y/N
    gate: Gate,      // T131: may this run change files
    unlinked: Vec<String>, // T184: files unlinked while open (tmpfile()): deleted when their last fd closes
}

impl Host {
    /// A run's host state: argv and the environment (NUL-terminated), stdin, a shell run (capture false: the console
    /// is its terminal, no y/N) or an agent run.
    pub fn new(args: Vec<Vec<u8>>, env: Vec<Vec<u8>>, stdin: Fd, capture: bool, prog: String, t0: u64) -> Host {
        let root = || Some(Fd::Dir(String::from("/"), true));
        Host {
            args,
            env,
            fds: vec![Some(stdin), Some(Fd::Con), Some(Fd::Con), root(), root()],
            t0,
            epoch_ns: crate::sys::unix_time() * 1_000_000_000,
            rng: t0 | 1,
            nosys: Vec::new(),
            tty: !capture,
            line: Vec::new(),
            last_cr: false,
            prog,
            gate: gate_for(capture),
            unlinked: Vec::new(),
        }
    }

    /// T195: a shell redirect replaces fd 0, 1 or 2 before the run.
    pub fn set_fd(&mut self, fd: usize, f: Fd) {
        self.fds[fd] = Some(f);
    }
    /// T195: `> FILE` (truncate or create) and `>> FILE` (append, create): the same checks and y/N as a program's own
    /// open (path_open), asked before the program starts. /dev/null discards.
    pub fn open_out(&mut self, path: &str, append: bool) -> Result<Fd, String> {
        let say = |e: i32| format!("{}: {}", path, match e { ACCES => "permission denied", ROFS => "read-only file system (only files on the disk and /dev/null)", ISDIR => "is a directory", _ => "cannot open" });
        if path.eq_ignore_ascii_case("/dev/null") {
            return Ok(Fd::Dev(b'n', 0));
        }
        data_ro(path).map_err(say)?;
        match fs::entry(path) {
            Ok((true, ..)) => return Err(say(ISDIR)),
            Ok(_) if !append => {
                self.may_change(|| format!("empty {}", path)).map_err(say)?;
                fs::truncate(path, 0).map_err(|e| format!("{}: {}", path, e))?;
            }
            Ok(_) => {}
            Err("not found") => {
                self.may_change(|| format!("create {}", path)).map_err(say)?;
                fs::touch(path, false).map_err(|e| format!("{}: {}", path, e))?;
            }
            Err(e) => return Err(format!("{}: {}", path, e)),
        }
        Ok(OpenFile::new(String::from(path), append, true))
    }

    /// The end of a run: every fd closes (T184: the files it unlinked while open go now).
    pub fn finish(&mut self) {
        (0..self.fds.len()).for_each(|i| self.close(i));
    }
}

/// T131 (issue #4): a program the agent runs asks y/N before its first change to the filesystem, once per run.
#[derive(Clone, Copy, PartialEq)]
pub enum Gate {
    Shell, // `!run` from the shell: the human typed the command, no question
    Ask,   // an agent run, nothing changed yet
    Yes,
    No,
}

/// T131: does opening a file change it? Only a truncate or a create does. Opening for writing alone does not:
/// sqlite3 opens its db read-write for a SELECT too, so the question waits for the first fd_write or set_size.
pub fn open_changes(trunc: bool, create: bool) -> bool {
    trunc || create
}

/// T131: sqlite3's lock is a directory DB.lock that it makes and removes around every read too: not a change, so a
/// SELECT asks nothing (an injected mkdir of a NAME.lock dir, or rmdir of an empty one, harms no data).
pub fn lock_dir(path: &str) -> bool {
    let b = path.as_bytes(); // bytes: a cut inside a UTF-8 character must not panic
    b.len() > 5 && b[b.len() - 5..].eq_ignore_ascii_case(b".lock")
}

/// T131: the gate of a run: `!run` from the shell never asks, a run for the agent (captured output) asks.
pub fn gate_for(capture: bool) -> Gate {
    if capture { Gate::Ask } else { Gate::Shell }
}

pub type R<T = ()> = Result<T, i32>;

pub fn ret(r: R) -> i32 {
    r.err().unwrap_or(0)
}

/// A host call that ends the run (Ctrl-C while waiting, the budget while sleeping): each engine turns it into its
/// own trap error.
#[derive(Debug)]
pub struct Stop(pub &'static str);

/// What a host function needs from an engine's Caller: the guest's linear memory and the Host (wasm.rs, wt.rs).
pub trait Cx {
    /// (memory, host); EFAULT before the instance has a memory
    fn mh(&mut self) -> R<(&mut [u8], &mut Host)>;
    fn h(&mut self) -> &mut Host;
}

fn at(m: &[u8], p: u32, n: usize) -> R<core::ops::Range<usize>> {
    let p = p as usize;
    match p.checked_add(n) {
        Some(e) if e <= m.len() => Ok(p..e),
        _ => Err(FAULT),
    }
}
fn r32(m: &[u8], p: u32) -> R<u32> {
    Ok(u32::from_le_bytes(m[at(m, p, 4)?].try_into().unwrap()))
}
fn r64(m: &[u8], p: u32) -> R<u64> {
    Ok(u64::from_le_bytes(m[at(m, p, 8)?].try_into().unwrap()))
}
fn put(m: &mut [u8], p: u32, b: &[u8]) -> R {
    let r = at(m, p, b.len())?;
    m[r].copy_from_slice(b);
    Ok(())
}
fn w32(m: &mut [u8], p: u32, v: u32) -> R {
    put(m, p, &v.to_le_bytes())
}
fn w64(m: &mut [u8], p: u32, v: u64) -> R {
    put(m, p, &v.to_le_bytes())
}
fn iovs(m: &[u8], p: u32, n: u32) -> R<Vec<(u32, usize)>> {
    (0..n).map(|i| Ok((r32(m, p + 8 * i)?, r32(m, p + 8 * i + 4)? as usize))).collect()
}
fn gather(m: &[u8], p: u32, n: u32) -> R<Vec<u8>> {
    let mut v = Vec::new();
    for (b, l) in iovs(m, p, n)? {
        v.extend_from_slice(&m[at(m, b, l)?]);
    }
    Ok(v)
}
fn scatter(m: &mut [u8], p: u32, n: u32, mut data: &[u8]) -> R {
    for (b, l) in iovs(m, p, n)? {
        let k = l.min(data.len());
        put(m, b, &data[..k])?;
        data = &data[k..];
    }
    Ok(())
}
fn guest_str(m: &[u8], p: u32, n: u32) -> R<&str> {
    core::str::from_utf8(&m[at(m, p, n as usize)?]).map_err(|_| INVAL)
}

/// fs.rs error -> errno.
fn errno(e: &str) -> i32 {
    match e {
        "not found" => NOENT,
        "already exists" => EXIST,
        "directory is not empty" => NOTEMPTY,
        "disk full" => NOSPC,
        "not a directory, or a directory where a file was expected" => NOTDIR,
        "disk I/O error" | "corrupted file system" | "no disk mounted" => IO,
        fs::ROFS => ROFS,
        _ => INVAL,
    }
}

impl Host {
    fn fd(&mut self, fd: i32) -> R<&mut Fd> {
        self.fds.get_mut(fd as usize).and_then(|f| f.as_mut()).ok_or(BADF)
    }
    fn file(&mut self, fd: i32) -> R<&mut OpenFile> {
        match self.fd(fd)? {
            Fd::File(f) => Ok(f),
            Fd::Dir(..) => Err(ISDIR),
            _ => Err(SPIPE),
        }
    }
    /// `path` relative to the directory `fd`, as an absolute fs.rs path. '..' may not climb above /.
    fn resolve(&mut self, fd: i32, path: &str) -> R<String> {
        let Fd::Dir(base, _) = self.fd(fd)? else { return Err(NOTDIR) };
        if path.starts_with('/') {
            return Err(NOTCAPABLE);
        }
        let mut parts: Vec<&str> = base.split('/').filter(|c| !c.is_empty()).collect();
        for c in path.split('/') {
            match c {
                "" | "." => {}
                ".." => {
                    if parts.pop().is_none() {
                        klog!(b'W', "wasm: sandbox: '{}' climbs above the preopened /, refused", path);
                        return Err(NOTCAPABLE);
                    }
                }
                c => parts.push(c),
            }
        }
        let p = format!("/{}", parts.join("/"));
        fs::check(&p).map_err(|_| INVAL)?;
        Ok(p)
    }
    /// T131: before a change in an agent run, the y/N (once per run; a no fails this and every later change with
    /// EACCES). `what` names the change: "change /shop.db". The time at the prompt is added to the deadline.
    pub fn may_change(&mut self, what: impl FnOnce() -> String) -> R {
        if self.gate == Gate::Ask && unsafe { TURN_YES } {
            self.gate = Gate::Yes; // T132: the human already said yes to a change in this turn
        }
        if self.gate == Gate::Ask {
            let t0 = smp::rdtsc();
            let yes = shell::confirm(&format!("\n[agent] {} wants to change files (first: {}). Allow?", self.prog, what()));
            unsafe { DEADLINE += smp::rdtsc() - t0 };
            self.gate = if yes { Gate::Yes } else { Gate::No };
            unsafe { (DENIED, TURN_YES) = (!yes, TURN_YES || yes) };
        }
        if self.gate == Gate::No { Err(ACCES) } else { Ok(()) }
    }
    /// T184: is `path` open in some fd (but `skip`)?
    fn is_open(&self, path: &str, skip: Option<usize>) -> bool {
        self.fds.iter().enumerate().any(|(i, f)| skip != Some(i) && matches!(f, Some(Fd::File(o)) if o.path.eq_ignore_ascii_case(path)))
    }
    /// T184: a name unlinked while open is gone for lookups (POSIX: the open fds keep the data, the name is free).
    fn gone(&self, path: &str) -> bool {
        self.unlinked.iter().any(|p| p.eq_ignore_ascii_case(path))
    }
    /// T184: fd `fd` closes (close, renumber over it): an unlinked file whose last fd this was is deleted now.
    pub fn close(&mut self, fd: usize) {
        let f = self.fds.get_mut(fd).and_then(|f| f.take());
        self.closed(f);
    }
    /// T184: ... the same for an fd already taken out of the table.
    fn closed(&mut self, f: Option<Fd>) {
        let Some(Fd::File(f)) = f else { return };
        if self.gone(&f.path) && !self.is_open(&f.path, None) {
            drop(f.h);
            let _ = fs::rm(&f.path, false);
            self.unlinked.retain(|p| !p.eq_ignore_ascii_case(&f.path));
        }
    }
    fn new_fd(&mut self, f: Fd) -> u32 {
        match self.fds.iter().skip(3).position(|f| f.is_none()) {
            Some(i) => {
                self.fds[i + 3] = Some(f);
                (i + 3) as u32
            }
            None => {
                self.fds.push(Some(f));
                (self.fds.len() - 1) as u32
            }
        }
    }
    fn rand(&mut self) -> u64 {
        if unsafe { RDRAND } {
            for _ in 0..10 {
                let (v, ok): (u64, u8);
                unsafe { core::arch::asm!("rdrand {}", "setc {}", out(reg) v, out(reg_byte) ok, options(nomem, nostack)) };
                if ok == 1 {
                    return v;
                }
            }
        }
        // xorshift64*, seeded from the TSC at the start of the run
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        self.rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn now(&self, id: u32) -> R<u64> {
        let el = smp::tsc_to_us(smp::rdtsc() - self.t0) * 1000;
        match id {
            0 => Ok(self.epoch_ns + el),                       // realtime: RTC at the start + TSC
            1 => Ok(smp::tsc_to_us(smp::rdtsc()) * 1000), // monotonic: since boot
            2 | 3 => Ok(el),                                   // process / thread CPU time: since the start
            _ => Err(INVAL),
        }
    }
    /// Close the fatfs handles on `path` (all fds but `keep`): before the file changes by path or through another
    /// fd, so no handle keeps a stale size or cluster chain. They reopen on the next use.
    fn drop_handles(&mut self, path: &str, keep: Option<i32>) {
        for (i, f) in self.fds.iter_mut().enumerate() {
            if let Some(Fd::File(f)) = f {
                if keep != Some(i as i32) && f.path.eq_ignore_ascii_case(path) {
                    f.h = None;
                }
            }
        }
    }
}

/// M8: typed input for a program run from the shell. Line mode (fd 0): echo, backspace, Enter ends the line,
/// Ctrl-D ends the input (a read of 0 bytes; an unfinished line is returned without its newline first). Raw mode
/// (/dev/tty, editors): one byte as typed, no echo. Ctrl-C stops the run (shell.rs takes it out of
/// the input). The time spent waiting is added to the deadline: a REPL may wait for the user as long as it likes.
fn tty_read(h: &mut Host, raw: bool, want: usize) -> Result<Vec<u8>, Stop> {
    let t0 = smp::rdtsc();
    let r = tty_wait(h, raw, want);
    unsafe { DEADLINE += smp::rdtsc() - t0 };
    r.ok_or_else(|| {
        unsafe { WHY = Why::Intr };
        Stop("interrupted while reading the console")
    })
}

fn tty_wait(h: &mut Host, raw: bool, want: usize) -> Option<Vec<u8>> {
    let next = || loop {
        if let Some(b) = shell::getb() {
            return Some(b);
        }
        if shell::poll_intr() {
            return None;
        }
        smp::idle_wait();
    };
    if raw {
        // one byte per read: kibi wraps /dev/tty in a new BufReader for each read, so more would be lost
        if want == 0 {
            return Some(Vec::new());
        }
        return next().map(|b| vec![b]);
    }
    if h.line.is_empty() {
        let mut cur: Vec<u8> = Vec::new();
        let mut esc = 0u8; // 1: after ESC, 2: inside ESC [ ... (ended by a byte in 0x40..=0x7e)
        loop {
            let b = next()?;
            let cr = core::mem::replace(&mut h.last_cr, b == b'\r');
            match (esc, b) {
                (0, 0x1b) => esc = 1,
                (1, b'[' | b'O') => esc = 2,
                (1, _) => esc = 0,
                (2, 0x40..=0x7e) => esc = 0, // arrows and other keys: ignored
                (2, _) => {}
                (_, b'\n') if cr => {}
                (_, b'\r' | b'\n') => {
                    console::write_bytes(b"\n");
                    cur.push(b'\n');
                    break;
                }
                (_, 4) => break, // Ctrl-D: what was typed so far, or 0 bytes = end of input
                (_, 8 | 127) => {
                    if !cur.is_empty() {
                        while cur.pop().is_some_and(|c| c & 0xC0 == 0x80) {} // a whole UTF-8 character
                        console::write_bytes(b"\x08 \x08");
                    }
                }
                (_, b) if b >= 0x20 || b == b'\t' => {
                    cur.push(b);
                    console::write_bytes(&[b]);
                }
                _ => {}
            }
        }
        h.line = cur;
    }
    let k = want.min(h.line.len());
    Some(h.line.drain(..k).collect())
}

/// T55: /var/lib/ringzero holds agentd's stores, the hibernation image and the boot cache: a wasm program may read
/// it, never change it (EACCES). The virtual mounts (/proc, /sys, /dev, /etc/os-release, /etc/passwd) are EROFS.
fn data_ro(p: &str) -> R {
    let rel = fs::check(p).map_err(|_| INVAL)?;
    let lib = "var/lib/ringzero";
    if fs::mount_of(rel).0 != fs::Mount::Fat {
        Err(ROFS)
    } else if rel.len() >= lib.len() && rel[..lib.len()].eq_ignore_ascii_case(lib) && matches!(rel.as_bytes().get(lib.len()), None | Some(b'/')) {
        Err(ACCES)
    } else {
        Ok(())
    }
}

/// FAT mtime (fs.rs packing, local time from the RTC) -> ns since the epoch.
fn ns(mt: u32) -> u64 {
    fs::unix_of(mt) * 1_000_000_000
}

fn filestat(m: &mut [u8], p: u32, ft: u8, size: u64, mt: u32) -> R {
    let mut b = [0u8; 64];
    b[16] = ft;
    b[24..32].copy_from_slice(&1u64.to_le_bytes());
    b[32..40].copy_from_slice(&size.to_le_bytes());
    for o in [40, 48, 56] {
        b[o..o + 8].copy_from_slice(&ns(mt).to_le_bytes());
    }
    put(m, p, &b)
}

fn stat_path(m: &mut [u8], p: u32, path: &str) -> R {
    let (dir, size, mt) = fs::entry(path).map_err(errno)?;
    let dev = fs::check(path).map(fs::mount_of).is_ok_and(|(m, r)| m == fs::Mount::Dev && !r.is_empty());
    filestat(m, p, if dir { 3 } else if dev { dev_type(path) } else { 4 }, size, mt)?;
    // M8: dev 1, inode = FNV-1a of the lowercased path (FAT has no inodes, its names are case-insensitive). With
    // 0 for every file, `cp /a /b` said "'/a' and '/b' are the same file"
    let ino = path.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, c| (h ^ c.to_ascii_lowercase() as u64).wrapping_mul(0x100_0000_01b3));
    put(m, p, &1u64.to_le_bytes())?;
    put(m, p + 8, &ino.to_le_bytes())
}

/// T55: WASI filetype of a /dev file: block device for the disk, else character device.
fn dev_type(path: &str) -> u8 {
    if path.ends_with("/vda") { 1 } else { 2 }
}

// ---- WASI preview1 ----

fn fd_write(c: &mut impl Cx, fd: i32, iov: u32, n: u32, nw: u32, off: Option<u64>) -> R {
    let (m, h) = c.mh()?;
    let data = gather(m, iov, n)?;
    let tty = h.tty;
    if let Fd::File(f) = h.fd(fd)? {
        if f.write {
            let p = f.path.clone();
            h.may_change(|| format!("change {}", p))?;
        }
    }
    let path = match h.fd(fd)? {
        Fd::Con | Fd::Tty(_) => {
            out(&data);
            None
        }
        Fd::Pipe => {
            let p = unsafe { &mut *core::ptr::addr_of_mut!(PIPE) };
            let k = data.len().min(PIPE_CAP - p.len());
            if k == 0 && !data.is_empty() {
                return Err(EPIPE);
            }
            p.extend_from_slice(&data[..k]);
            return w32(m, nw, k as u32);
        }
        Fd::File(f) if f.write => {
            let (append, pos) = (f.append, f.pos);
            let fh = f.handle()?;
            let o = match (off, append) {
                (Some(o), _) => o,
                (None, true) => fs::len(fh).map_err(errno)?,
                (None, false) => pos,
            };
            fs::write_file_at(fh, o, &data).map_err(errno)?;
            if off.is_none() {
                f.pos = o + data.len() as u64;
            }
            Some(f.path.clone())
        }
        Fd::Dev(k, _) if *k != b'v' => None, // null, zero, random: accepted and discarded
        Fd::Sock(c) => {
            c.write_all(&data).map_err(|_| IO)?;
            None
        }
        Fd::Gs(_, buf) | Fd::App(_, buf) => {
            // whole lines go to the server (a program may write a line in pieces); the rest waits for a '\n' or close
            buf.extend_from_slice(&data);
            if let Some(k) = buf.iter().rposition(|&b| b == b'\n') {
                let lines: Vec<u8> = buf.drain(..=k).collect();
                match h.fd(fd)? {
                    Fd::Gs(p, _) => crate::gs::write_to(*p, &lines),
                    Fd::App(t, _) => crate::gs::app_write(t.0, &lines),
                    _ => Ok(()),
                }
                .map_err(errno)?;
            } else if buf.len() > 16 << 10 {
                buf.clear();
                return Err(INVAL);
            }
            None
        }
        Fd::Power => {
            // T55: a program the agent runs asks first, like the poweroff tool; a shell run is the human
            if !tty && !shell::confirm("\n[agent] a program wants to HIBERNATE and power off the machine (disk to /sys/power/state). Proceed?") {
                return Err(ACCES);
            }
            crate::sysfs::power_write(&data).map_err(errno)?;
            None
        }
        _ => return Err(BADF),
    };
    if let Some(p) = path {
        h.drop_handles(&p, Some(fd));
    }
    w32(m, nw, data.len() as u32)
}

fn fd_read(c: &mut impl Cx, fd: i32, iov: u32, n: u32, nr: u32, off: Option<u64>) -> Result<R, Stop> {
    let (m, h) = match c.mh() {
        Ok(x) => x,
        Err(e) => return Ok(Err(e)),
    };
    let want = match iovs(m, iov, n) {
        Ok(v) => v.iter().map(|x| x.1).sum::<usize>().min(READ_MAX),
        Err(e) => return Ok(Err(e)),
    };
    let r: R<usize> = match h.fd(fd) {
        Err(e) => Err(e),
        Ok(Fd::Null) => Ok(0),
        Ok(Fd::Mem(v, pos)) => {
            let k = want.min(v.len() - *pos);
            let r = scatter(m, iov, n, &v[*pos..*pos + k]);
            *pos += k;
            r.map(|_| k)
        }
        Ok(Fd::Tty(raw)) => {
            let raw = *raw;
            let data = tty_read(h, raw, want)?; // Ctrl-C: a trap that ends the run
            scatter(m, iov, n, &data).map(|_| data.len())
        }
        Ok(Fd::File(f)) => (|| {
            let mut buf = vec![0u8; want];
            let at = off.unwrap_or(f.pos);
            let k = match &f.virt {
                Some(v) => {
                    let a = (at as usize).min(v.len());
                    let k = buf.len().min(v.len() - a);
                    buf[..k].copy_from_slice(&v[a..a + k]);
                    k
                }
                None => fs::read_at(f.handle()?, at, &mut buf).map_err(errno)?,
            };
            scatter(m, iov, n, &buf[..k])?;
            if off.is_none() {
                f.pos += k as u64;
            }
            Ok(k)
        })(),
        Ok(Fd::Dev(b'm', _)) if want < 3 => Err(INVAL),
        Ok(Fd::Dev(b'm', _)) => {
            // T76c: /dev/input/mice, whole 3-byte packets; waits for the first one
            let v = wait_for(None, || Some(crate::mouse::read(want)).filter(|v| !v.is_empty()))?.unwrap_or_default();
            scatter(m, iov, n, &v).map(|_| v.len())
        }
        Ok(Fd::App(t, _)) => {
            // T76c: the tab's input events, whole lines; waits up to a second (0 bytes: none came, or the tab is gone)
            let id = t.0;
            let ev = wait_for(Some(1000), || match crate::gs::app_read(id, want) {
                Ok(s) if s.is_empty() => None,
                r => Some(r.unwrap_or_default()),
            })?
            .unwrap_or_default();
            scatter(m, iov, n, ev.as_bytes()).map(|_| ev.len())
        }
        Ok(Fd::Dev(k, pos)) => {
            let (k, at) = (*k, off.unwrap_or(*pos));
            dev_read(h, k, at, want).and_then(|b| {
                if off.is_none() {
                    if let Ok(Fd::Dev(_, pos)) = h.fd(fd) {
                        *pos += b.len() as u64;
                    }
                }
                scatter(m, iov, n, &b).map(|_| b.len())
            })
        }
        Ok(Fd::Dir(..)) => Err(ISDIR),
        Ok(Fd::Con | Fd::Power | Fd::Gs(..) | Fd::Pipe) => Err(BADF),
        Ok(Fd::Sock(c)) => {
            let mut buf = vec![0u8; want.min(64 << 10)];
            match c.read(&mut buf) {
                Ok(k) => scatter(m, iov, n, &buf[..k]).map(|_| k),
                Err(_) if crate::net::take_intr() => {
                    unsafe { WHY = Why::Intr };
                    return Err(Stop("interrupted while reading a network connection"));
                }
                Err(_) => Err(IO),
            }
        }
    };
    Ok(r.and_then(|k| w32(m, nr, k as u32)))
}

/// T55: a read of a /dev data device (at most 64 KiB per call: the fuel slices and Ctrl-C bound an endless one).
fn dev_read(h: &mut Host, k: u8, at: u64, want: usize) -> R<Vec<u8>> {
    let mut buf = vec![0u8; want.min(64 << 10)];
    match k {
        b'n' => buf.clear(),
        b'z' => {}
        b'r' => {
            for c in buf.chunks_mut(8) {
                let v = h.rand().to_le_bytes();
                c.copy_from_slice(&v[..c.len()]);
            }
        }
        _ => {
            let n = crate::blk::read_raw(at, &mut buf).map_err(|_| IO)?;
            buf.truncate(n);
        }
    }
    Ok(buf)
}

fn fd_seek(c: &mut impl Cx, fd: i32, off: i64, whence: i32, p: u32) -> R {
    let (m, h) = c.mh()?;
    if let Fd::Dev(k, pos) = h.fd(fd)? {
        // T55: devices keep a position (the disk is read at it; the others ignore it)
        let size = if *k == b'v' { crate::blk::size().unwrap_or(0) } else { 0 };
        let base = match whence {
            0 => 0,
            1 => *pos as i64,
            2 => size as i64,
            _ => return Err(INVAL),
        };
        *pos = base.checked_add(off).filter(|&x| x >= 0).ok_or(INVAL)? as u64;
        return w64(m, p, *pos);
    }
    let f = h.file(fd)?;
    let base = match whence {
        0 => 0,
        1 => f.pos as i64,
        2 => f.len()? as i64,
        _ => return Err(INVAL),
    };
    let to = base.checked_add(off).filter(|&x| x >= 0).ok_or(INVAL)?;
    f.pos = to as u64;
    w64(m, p, to as u64)
}

fn fd_fdstat_get(c: &mut impl Cx, fd: i32, p: u32) -> R {
    let (m, h) = c.mh()?;
    let tty = h.tty;
    let (ft, fl, rights) = match h.fd(fd)? {
        // character device; wasi-libc's isatty() is "no seek/tell right": a terminal only for shell runs
        Fd::Null | Fd::Con | Fd::Tty(_) if tty => (2u8, 0u8, RIGHTS & !(SEEK | TELL)),
        Fd::Null | Fd::Con | Fd::Tty(_) | Fd::Pipe | Fd::Mem(..) => (2, 0, RIGHTS), // T195: a pipe is not a terminal
        Fd::Dir(..) => (3, 0, RIGHTS),
        Fd::File(f) => (4, f.append as u8, RIGHTS),
        Fd::Dev(k, _) => (if *k == b'v' { 1 } else { 2 }, 0, RIGHTS),
        Fd::Power => (4, 0, RIGHTS),
        Fd::Gs(..) | Fd::App(..) => (2, 0, RIGHTS & !(SEEK | TELL)),
        Fd::Sock(_) => (6, 0, RIGHTS & !(SEEK | TELL)), // socket stream
    };
    let mut b = [0u8; 24];
    b[0] = ft;
    b[2] = fl;
    b[8..16].copy_from_slice(&rights.to_le_bytes());
    b[16..24].copy_from_slice(&RIGHTS.to_le_bytes());
    put(m, p, &b)
}

fn fd_filestat_get(c: &mut impl Cx, fd: i32, p: u32) -> R {
    let (m, h) = c.mh()?;
    match h.fd(fd)? {
        Fd::Null | Fd::Con | Fd::Tty(_) | Fd::Pipe | Fd::Mem(..) => filestat(m, p, 2, 0, 0),
        Fd::Dev(k, _) => filestat(m, p, if *k == b'v' { 1 } else { 2 }, if *k == b'v' { crate::blk::size().unwrap_or(0) } else { 0 }, 0),
        Fd::Power => filestat(m, p, 4, 5, 0),
        Fd::Gs(..) | Fd::App(..) => filestat(m, p, 2, 0, 0),
        Fd::Sock(_) => filestat(m, p, 6, 0, 0),
        Fd::Dir(path, _) | Fd::File(OpenFile { path, .. }) => {
            let path = path.clone();
            stat_path(m, p, &path)
        }
    }
}

fn fd_filestat_set_size(c: &mut impl Cx, fd: i32, size: u64) -> R {
    let h = c.h();
    let f = h.file(fd)?;
    if !f.write {
        return Err(BADF);
    }
    let p = f.path.clone();
    h.may_change(|| format!("change {}", p))?;
    let f = h.file(fd)?;
    fs::set_len(f.handle()?, size).map_err(errno)?;
    let p = f.path.clone();
    h.drop_handles(&p, Some(fd));
    Ok(())
}

fn fd_prestat_get(c: &mut impl Cx, fd: i32, p: u32) -> R {
    let (m, h) = c.mh()?;
    match h.fd(fd)? {
        Fd::Dir(_, true) => put(m, p, &[0, 0, 0, 0, 1, 0, 0, 0]), // tag dir, name "/" or "." (1 byte)
        _ => Err(BADF),
    }
}

fn fd_prestat_dir_name(c: &mut impl Cx, fd: i32, p: u32, n: u32) -> R {
    let (m, h) = c.mh()?;
    match h.fd(fd)? {
        Fd::Dir(_, true) => put(m, p, &PREOPENS.get(fd as usize - 3).unwrap_or(&"/").as_bytes()[..n.min(1) as usize]),
        _ => Err(BADF),
    }
}

fn fd_readdir(c: &mut impl Cx, fd: i32, buf: u32, len: u32, cookie: u64, used: u32) -> R {
    let (m, h) = c.mh()?;
    let Fd::Dir(path, _) = h.fd(fd)? else { return Err(NOTDIR) };
    let ents = fs::list(path).map_err(errno)?;
    let mut out = Vec::new();
    for (i, (name, dir, _)) in ents.iter().enumerate().skip(cookie as usize) {
        if out.len() >= len as usize {
            break;
        }
        let mut d = [0u8; 24];
        d[0..8].copy_from_slice(&(i as u64 + 1).to_le_bytes()); // d_next: the cookie of the next entry
        d[8..16].copy_from_slice(&(i as u64 + 1).to_le_bytes());
        d[16..20].copy_from_slice(&(name.len() as u32).to_le_bytes());
        d[20] = if *dir { 3 } else { 4 };
        out.extend_from_slice(&d);
        out.extend_from_slice(name.as_bytes());
    }
    out.truncate(len as usize); // a cut last entry (bufused == len) makes libc call again with a bigger buffer
    put(m, buf, &out)?;
    w32(m, used, out.len() as u32)
}

#[allow(clippy::too_many_arguments)]
/// E8: open /dev/tcp/HOST/PORT or /dev/tls/HOST/PORT (r is the path inside /dev). A program the agent runs asks
/// y/N first, as before its first change.
fn sock_open(h: &mut Host, r: &str) -> R<Fd> {
    let mut it = r.split('/');
    let (kind, host, port) = (it.next().unwrap_or(""), it.next().unwrap_or(""), it.next().and_then(|p| p.parse::<u16>().ok()));
    let (Some(port), None) = (port, it.next()) else { return Err(NOENT) };
    if host.is_empty() {
        return Err(NOENT);
    }
    h.may_change(|| format!("open a network connection to {}:{}{}", host, port, if kind == "tls" { " (TLS)" } else { "" }))?;
    let ip = crate::net::resolve(host, 5000).map_err(|_| NOENT)?;
    let tcp = crate::net::Tcp::connect(ip, port, 10_000).map_err(|_| IO)?;
    Ok(Fd::Sock(if kind == "tls" {
        alloc::boxed::Box::new(crate::tls::Tls::new(tcp, host).map_err(|_| IO)?)
    } else {
        alloc::boxed::Box::new(tcp)
    }))
}

fn path_open(c: &mut impl Cx, dirfd: i32, pp: u32, pl: u32, oflags: i32, rights: u64, fdflags: i32, fdp: u32) -> R {
    let (m, h) = c.mh()?;
    let path = h.resolve(dirfd, guest_str(m, pp, pl)?)?;
    let (creat, dir_only, excl, trunc) = (oflags & 1 != 0, oflags & 2 != 0, oflags & 4 != 0, oflags & 8 != 0);
    if h.gone(&path) {
        // shortcut: FAT keeps the unlinked file under its name until its last close, so the name cannot be made
        // again before then (EEXIST); upgrade (rename it aside at unlink) if a program reuses such a name
        return Err(if creat { EXIST } else { NOENT });
    }
    let append = fdflags & 1 != 0;
    let write = rights & FD_WRITE != 0 || trunc || append;
    let rel = fs::check(&path).map_err(|_| INVAL)?;
    let dev = match fs::mount_of(rel) {
        (fs::Mount::Dev, r) if !r.is_empty() && !(r == "gs" || r == "input" || (!write && (r == "fb0" || (r.starts_with("gs/"))))) => Some(match r {
            "fb0" => return Err(ROFS), // T76a: info as text (read like a file), no raw pixels
            // T76c: an app tab for this program, named after it
            "gs/new" => {
                let name = String::from(h.prog.rsplit('/').next().unwrap_or(&h.prog).trim_end_matches(".wasm"));
                Fd::App(AppTab(crate::gs::app_open(&name, &h.prog).map_err(errno)?), Vec::new())
            }
            "input/mice" if write => return Err(ROFS),
            "input/mice" => Fd::Dev(b'm', 0), // T76c: PS/2 mouse packets
            _ if r.starts_with("gs/") => Fd::Gs(crate::gs::panel(&r[3..]).ok_or(NOENT)?, Vec::new()), // T76b
            // M8: the terminal, raw (editors open it: kibi); only a shell run has one. T55: /dev/console is the same
            "tty" | "console" if h.tty => Fd::Tty(true),
            "tty" | "console" => return Err(NOENT),
            "null" => Fd::Dev(b'n', 0),
            "zero" => Fd::Dev(b'z', 0),
            "random" | "urandom" => Fd::Dev(b'r', 0),
            "vda" if write => return Err(ROFS),
            "vda" if crate::blk::size().is_some() => Fd::Dev(b'v', 0),
            _ if r.starts_with("tcp/") || r.starts_with("tls/") => sock_open(h, r)?, // E8
            _ if creat => return Err(ROFS),
            _ => return Err(NOENT),
        }),
        (fs::Mount::Sys, crate::sysfs::POWER) if write => Some(Fd::Power), // T55: echo disk > /sys/power/state
        _ => None,
    };
    if let Some(f) = dev {
        let n = h.new_fd(f);
        return w32(m, fdp, n);
    }
    if trunc {
        h.drop_handles(&path, None);
    }
    let f = match fs::entry(&path) {
        Ok(_) if creat && excl => return Err(EXIST),
        Ok((true, ..)) if write => return Err(ISDIR),
        Ok((true, ..)) => Fd::Dir(path, false),
        Ok(_) if dir_only => return Err(NOTDIR),
        Ok(_) => {
            if write {
                data_ro(&path)?;
            }
            if open_changes(trunc, false) {
                h.may_change(|| format!("empty {}", path))?;
            }
            if trunc {
                fs::truncate(&path, 0).map_err(errno)?;
            }
            let virtual_file = fs::mount_of(fs::check(&path).map_err(|_| INVAL)?).0 != fs::Mount::Fat;
            let virt = if virtual_file { Some(fs::virt_read(&path).map_err(errno)?) } else { None };
            let mut f = OpenFile::new(path, append, write);
            if let Fd::File(o) = &mut f {
                o.virt = virt;
            }
            f
        }
        Err("not found") if creat && !dir_only => {
            data_ro(&path)?;
            if open_changes(false, true) {
                h.may_change(|| format!("create {}", path))?;
            }
            fs::touch(&path, false).map_err(errno)?;
            OpenFile::new(path, append, true)
        }
        Err(e) => return Err(errno(e)),
    };
    let n = h.new_fd(f);
    w32(m, fdp, n)
}

fn path_op(c: &mut impl Cx, fd: i32, pp: u32, pl: u32, what: u8) -> R {
    let (m, h) = c.mh()?;
    let path = h.resolve(fd, guest_str(m, pp, pl)?)?;
    data_ro(&path)?;
    if h.gone(&path) {
        return Err(NOENT);
    }
    if what == b'u' && h.is_open(&path, None) && matches!(fs::entry(&path), Ok((false, ..))) {
        // T184: unlink of an open file (tmpfile(): create, unlink, use): the name goes now, the data at the last close
        h.may_change(|| format!("delete {}", path))?;
        h.unlinked.push(path);
        return Ok(());
    }
    h.drop_handles(&path, None);
    match (what, fs::entry(&path)) {
        (b'm', Ok(_)) => Err(EXIST),
        (b'm', Err("not found")) => {
            let parent = path.rsplit_once('/').map(|x| x.0).filter(|p| !p.is_empty()).unwrap_or("/");
            match fs::entry(parent).map_err(errno)? {
                (true, ..) => {
                    if !lock_dir(&path) {
                        h.may_change(|| format!("create the directory {}", path))?;
                    }
                    fs::mkdir(&path).map(|_| ()).map_err(errno)
                }
                _ => Err(NOTDIR),
            }
        }
        (b'd', Ok((false, ..))) => Err(NOTDIR),
        (b'u', Ok((true, ..))) => Err(ISDIR),
        (b'd' | b'u', Ok(_)) if path == "/" => Err(ACCES),
        (b'd' | b'u', Ok(_)) => {
            if !(what == b'd' && lock_dir(&path)) {
                h.may_change(|| format!("delete {}", path))?;
            }
            fs::rm(&path, false).map_err(errno)
        }
        (_, Err(e)) => Err(errno(e)),
        _ => Err(INVAL),
    }
}

fn path_rename(c: &mut impl Cx, fd: i32, op: u32, ol: u32, fd2: i32, np: u32, nl: u32) -> R {
    let (m, h) = c.mh()?;
    let from = h.resolve(fd, guest_str(m, op, ol)?)?;
    let to = h.resolve(fd2, guest_str(m, np, nl)?)?;
    data_ro(&from)?;
    data_ro(&to)?;
    h.drop_handles(&from, None);
    h.drop_handles(&to, None);
    let src_dir = fs::entry(&from).map_err(errno)?.0;
    if !from.eq_ignore_ascii_case(&to) {
        h.may_change(|| format!("rename {} to {}", from, to))?;
    }
    match fs::entry(&to) {
        Ok(_) if from.eq_ignore_ascii_case(&to) => return Ok(()),
        Ok((true, ..)) if !src_dir => return Err(ISDIR),
        Ok((false, ..)) if src_dir => return Err(NOTDIR),
        Ok(_) => fs::rm(&to, false).map_err(errno)?, // POSIX rename replaces the target (an empty dir for a dir)
        Err(_) => {}
    }
    fs::rename(&from, &to).map_err(errno)
}

fn poll_oneoff(c: &mut impl Cx, inp: u32, outp: u32, nsub: u32, nev: u32) -> Result<R, Stop> {
    let (m, h) = match c.mh() {
        Ok(x) => x,
        Err(e) => return Ok(Err(e)),
    };
    let res: R<u32> = (|| {
        let mut evs: Vec<(u64, u8)> = Vec::new();
        let mut clocks: Vec<(u64, u64)> = Vec::new();
        for i in 0..nsub {
            let s = inp + 48 * i;
            let ud = r64(m, s)?;
            match m[at(m, s + 8, 1)?.start] {
                0 => {
                    let (id, t, abs) = (r32(m, s + 16)?, r64(m, s + 24)?, m[at(m, s + 40, 1)?.start] & 1 != 0);
                    clocks.push((ud, if abs { t.saturating_sub(h.now(id)?) } else { t }));
                }
                t @ (1 | 2) => evs.push((ud, t)), // fd_read / fd_write: always ready (files, console, EOF stdin)
                _ => return Err(INVAL),
            }
        }
        if evs.is_empty() {
            if let Some(&min) = clocks.iter().map(|(_, t)| t).min() {
                let end = smp::rdtsc() + smp::us_to_tsc(min / 1000);
                while smp::rdtsc() < end {
                    if stop() {
                        return Err(-1);
                    }
                    core::hint::spin_loop();
                }
                evs.extend(clocks.iter().filter(|(_, t)| *t <= min).map(|(ud, _)| (*ud, 0u8)));
            }
        }
        for (i, (ud, ty)) in evs.iter().enumerate() {
            let mut e = [0u8; 32];
            e[0..8].copy_from_slice(&ud.to_le_bytes());
            e[10] = *ty;
            put(m, outp + 32 * i as u32, &e)?;
        }
        Ok(evs.len() as u32)
    })();
    match res {
        Err(-1) => Err(Stop("stopped while sleeping in poll_oneoff")),
        Err(e) => Ok(Err(e)),
        Ok(n) => Ok(w32(m, nev, n)),
    }
}

fn sizes(c: &mut impl Cx, env: bool, cp: u32, bp: u32) -> R {
    let (m, h) = c.mh()?;
    let v = if env { &h.env } else { &h.args };
    w32(m, cp, v.len() as u32)?;
    w32(m, bp, v.iter().map(|a| a.len() as u32).sum())
}

fn strings(c: &mut impl Cx, env: bool, ptrs: u32, buf: u32) -> R {
    let (m, h) = c.mh()?;
    let mut b = buf;
    for (i, a) in (if env { &h.env } else { &h.args }).iter().enumerate() {
        w32(m, ptrs + 4 * i as u32, b)?;
        put(m, b, a)?;
        b += a.len() as u32;
    }
    Ok(())
}

/// The preopened directories, fd 3 on: "/" and (T184) ".", the working directory, which is / (PWD=/). wasi-libc
/// resolves relative paths against its own cwd and finds "/"; libcs without a cwd of their own (XCC's) need ".".
pub const PREOPENS: [&str; 2] = ["/", "."];

/// Names defined below; every other wasi_snapshot_preview1 import gets an ENOSYS stub.
pub const NAMES: &[&str] = &["args_get", "args_sizes_get", "environ_get", "environ_sizes_get", "clock_res_get", "clock_time_get",
    "fd_advise", "fd_close", "fd_datasync", "fd_fdstat_get", "fd_fdstat_set_flags", "fd_filestat_get", "fd_filestat_set_size",
    "fd_filestat_set_times", "fd_pread", "fd_prestat_get", "fd_prestat_dir_name", "fd_pwrite", "fd_read", "fd_readdir",
    "fd_renumber", "fd_seek", "fd_sync", "fd_tell", "fd_write", "path_create_directory", "path_filestat_get",
    "path_filestat_set_times", "path_open", "path_readlink", "path_remove_directory", "path_rename", "path_unlink_file",
    "poll_oneoff", "proc_exit", "random_get", "sched_yield"];

// ---- registration (one list for both engines) ----

/// Registers every WASI function above with an engine's Linker: `$l` the linker, `$module` the module (its other
/// wasi imports get ENOSYS stubs), `$C` the engine's Caller over a store whose Caller implements Cx, `$e` the engine
/// crate (Val, ExternType), `$err` its error type, `$stop` Stop -> $err, `$exit` exit code -> $err (proc_exit).
macro_rules! link_wasi {
    ($l:expr, $module:expr, $C:ty, $e:ident, $err:ty, $stop:expr, $exit:expr) => {{
        $l.func_wrap(W, "args_sizes_get", |mut c: $C, a: u32, b: u32| ret(sizes(&mut c, false, a, b)))?;
        $l.func_wrap(W, "args_get", |mut c: $C, a: u32, b: u32| ret(strings(&mut c, false, a, b)))?;
        $l.func_wrap(W, "environ_sizes_get", |mut c: $C, a: u32, b: u32| ret(sizes(&mut c, true, a, b)))?;
        $l.func_wrap(W, "environ_get", |mut c: $C, a: u32, b: u32| ret(strings(&mut c, true, a, b)))?;
        $l.func_wrap(W, "clock_res_get", |mut c: $C, id: u32, p: u32| {
            ret(c.mh().and_then(|(m, h)| h.now(id).and_then(|_| w64(m, p, 1000))))
        })?;
        $l.func_wrap(W, "clock_time_get", |mut c: $C, id: u32, _prec: u64, p: u32| {
            ret(c.mh().and_then(|(m, h)| h.now(id).and_then(|t| w64(m, p, t))))
        })?;
        $l.func_wrap(W, "fd_write", |mut c: $C, fd: i32, iov: u32, n: u32, nw: u32| ret(fd_write(&mut c, fd, iov, n, nw, None)))?;
        $l.func_wrap(W, "fd_pwrite", |mut c: $C, fd: i32, iov: u32, n: u32, off: u64, nw: u32| ret(fd_write(&mut c, fd, iov, n, nw, Some(off))))?;
        $l.func_wrap(W, "fd_read", |mut c: $C, fd: i32, iov: u32, n: u32, nr: u32| fd_read(&mut c, fd, iov, n, nr, None).map(ret).map_err($stop))?;
        $l.func_wrap(W, "fd_pread", |mut c: $C, fd: i32, iov: u32, n: u32, off: u64, nr: u32| fd_read(&mut c, fd, iov, n, nr, Some(off)).map(ret).map_err($stop))?;
        $l.func_wrap(W, "fd_seek", |mut c: $C, fd: i32, off: i64, wh: i32, p: u32| ret(fd_seek(&mut c, fd, off, wh, p)))?;
        $l.func_wrap(W, "fd_tell", |mut c: $C, fd: i32, p: u32| ret(fd_seek(&mut c, fd, 0, 1, p)))?;
        $l.func_wrap(W, "fd_close", |mut c: $C, fd: i32| {
            if let Ok(Fd::File(_)) = c.h().fd(fd) {
                c.h().close(fd as usize);
                return ret(crate::blk::flush_deferred().map_err(|_| IO)); // T190: the disk flush of this file's writes
            }
            ret(c.h().fd(fd).map(|_| ()).and_then(|_| match c.h().fds[fd as usize].take() {
                Some(Fd::Gs(p, rest)) if !rest.is_empty() => crate::gs::write_to(p, &rest).map_err(errno), // T76b: the last line
                Some(Fd::App(t, rest)) if !rest.is_empty() => crate::gs::app_write(t.0, &rest).map_err(errno), // T76c, then the tab goes
                _ => Ok(()),
            }))
        })?;
        $l.func_wrap(W, "fd_renumber", |mut c: $C, from: i32, to: i32| {
            let h = c.h();
            let ok = h.fd(from).is_ok() && h.fd(to).is_ok();
            if ok {
                let f = h.fds[from as usize].take();
                let old = core::mem::replace(&mut h.fds[to as usize], f);
                h.closed(old);
            }
            if ok { 0 } else { BADF }
        })?;
        $l.func_wrap(W, "fd_fdstat_get", |mut c: $C, fd: i32, p: u32| ret(fd_fdstat_get(&mut c, fd, p)))?;
        $l.func_wrap(W, "fd_fdstat_set_flags", |mut c: $C, fd: i32, fl: i32| {
            ret(c.h().fd(fd).map(|f| if let Fd::File(f) = f { f.append = fl & 1 != 0 }))
        })?;
        $l.func_wrap(W, "fd_filestat_get", |mut c: $C, fd: i32, p: u32| ret(fd_filestat_get(&mut c, fd, p)))?;
        $l.func_wrap(W, "fd_filestat_set_size", |mut c: $C, fd: i32, n: u64| ret(fd_filestat_set_size(&mut c, fd, n)))?;
        // FAT keeps one mtime that the kernel sets on every write: setting times is accepted and ignored
        $l.func_wrap(W, "fd_filestat_set_times", |mut c: $C, fd: i32, _a: u64, _m: u64, _f: i32| ret(c.h().fd(fd).map(|_| ())))?;
        $l.func_wrap(W, "path_filestat_set_times", |_: $C, _fd: i32, _fl: i32, _p: u32, _l: u32, _a: u64, _m: u64, _f: i32| 0i32)?;
        for name in ["fd_sync", "fd_datasync"] {
            // T190: writes reach the device at once (write-through) but its cache is flushed only here and at close
            $l.func_wrap(W, name, |mut c: $C, fd: i32| ret(c.h().fd(fd).map(|_| ()).and_then(|_| crate::blk::flush_deferred().map_err(|_| IO))))?;
        }
        $l.func_wrap(W, "fd_advise", |mut c: $C, fd: i32, _o: u64, _l: u64, _a: i32| ret(c.h().fd(fd).map(|_| ())))?;
        $l.func_wrap(W, "fd_prestat_get", |mut c: $C, fd: i32, p: u32| ret(fd_prestat_get(&mut c, fd, p)))?;
        $l.func_wrap(W, "fd_prestat_dir_name", |mut c: $C, fd: i32, p: u32, n: u32| ret(fd_prestat_dir_name(&mut c, fd, p, n)))?;
        $l.func_wrap(W, "fd_readdir", |mut c: $C, fd: i32, b: u32, n: u32, ck: u64, u: u32| ret(fd_readdir(&mut c, fd, b, n, ck, u)))?;
        $l.func_wrap(W, "path_open", |mut c: $C, fd: i32, _df: i32, p: u32, n: u32, of: i32, rb: u64, _ri: u64, ff: i32, out: u32| {
            ret(path_open(&mut c, fd, p, n, of, rb, ff, out))
        })?;
        $l.func_wrap(W, "path_filestat_get", |mut c: $C, fd: i32, _fl: i32, p: u32, n: u32, out: u32| {
            ret(c.mh().and_then(|(m, h)| {
                let path = h.resolve(fd, guest_str(m, p, n)?)?;
                if h.gone(&path) {
                    return Err(NOENT);
                }
                stat_path(m, out, &path)
            }))
        })?;
        $l.func_wrap(W, "path_create_directory", |mut c: $C, fd: i32, p: u32, n: u32| ret(path_op(&mut c, fd, p, n, b'm')))?;
        $l.func_wrap(W, "path_remove_directory", |mut c: $C, fd: i32, p: u32, n: u32| ret(path_op(&mut c, fd, p, n, b'd')))?;
        $l.func_wrap(W, "path_unlink_file", |mut c: $C, fd: i32, p: u32, n: u32| ret(path_op(&mut c, fd, p, n, b'u')))?;
        $l.func_wrap(W, "path_rename", |mut c: $C, fd: i32, op: u32, ol: u32, fd2: i32, np: u32, nl: u32| {
            ret(path_rename(&mut c, fd, op, ol, fd2, np, nl))
        })?;
        // FAT has no symlinks: nothing is a link
        $l.func_wrap(W, "path_readlink", |_: $C, _fd: i32, _p: u32, _n: u32, _b: u32, _bl: u32, _u: u32| INVAL)?;
        $l.func_wrap(W, "poll_oneoff", |mut c: $C, i: u32, o: u32, n: u32, ne: u32| poll_oneoff(&mut c, i, o, n, ne).map(ret).map_err($stop))?;
        $l.func_wrap(W, "proc_exit", |_: $C, code: i32| -> Result<(), $err> { Err($exit(code)) })?;
        $l.func_wrap(W, "sched_yield", |_: $C| 0i32)?;
        $l.func_wrap(W, "random_get", |mut c: $C, p: u32, n: u32| {
            ret(c.mh().and_then(|(m, h)| {
                let r = at(m, p, n as usize)?;
                for ch in m[r].chunks_mut(8) {
                    let v = h.rand().to_le_bytes();
                    ch.copy_from_slice(&v[..ch.len()]);
                }
                Ok(())
            }))
        })?;
        for imp in $module.imports() {
            if let (W, $e::ExternType::Func(ty)) = (imp.module(), imp.ty()) {
                if NAMES.contains(&imp.name()) {
                    continue;
                }
                let name = String::from(imp.name());
                $l.func_new(W, imp.name(), ty.clone(), move |mut c, _, res| {
                    let h = c.h();
                    if !h.nosys.contains(&name) {
                        klog!(b'W', "wasm: {} is not implemented (ENOSYS)", name);
                        h.nosys.push(name.clone());
                    }
                    res.iter_mut().for_each(|r| *r = $e::Val::I32(NOSYS));
                    Ok(())
                })?;
            }
        }
    }};
}

/// wasmi's imports (wasm.rs).
pub fn link_wasmi(l: &mut wasmi::Linker<crate::wasm::Ctx>, module: &wasmi::Module) -> Result<(), wasmi::Error> {
    link_wasi!(l, module, wasmi::Caller<'_, crate::wasm::Ctx>, wasmi, wasmi::Error, |s: Stop| wasmi::Error::new(s.0), wasmi::Error::i32_exit);
    Ok(())
}

/// Wasmtime's imports (wt.rs).
#[cfg(feature = "wasmtime")]
pub fn link_wasmtime(l: &mut wasmtime::Linker<crate::wt::Ctx>, module: &wasmtime::Module) -> wasmtime::Result<()> {
    link_wasi!(l, module, wasmtime::Caller<'_, crate::wt::Ctx>, wasmtime, wasmtime::Error, crate::wt::stop_err, crate::wt::exit_err);
    Ok(())
}

/// T131 boot self-test, no disk or console I/O: which runs ask, which opens change a file, sqlite3's lock dir, and that a run past a
/// yes may change files and a run past a no may not (EACCES).
pub fn gate_selftest() -> bool {
    let host = |gate| {
        let mut h = Host::new(Vec::new(), Vec::new(), Fd::Null, gate != Gate::Shell, String::from("sqlite3"), 0);
        h.gate = gate;
        h
    };
    let may = |g| host(g).may_change(|| String::from("change /shop.db"));
    gate_for(true) == Gate::Ask && gate_for(false) == Gate::Shell
        && !open_changes(false, false) && open_changes(true, false) && open_changes(false, true)
        && lock_dir("/shop.db.lock") && lock_dir("/a.LOCK") && !lock_dir("/shop.db") && !lock_dir(".lock") && !lock_dir("/caffè")
        && may(Gate::Shell).is_ok() && may(Gate::Yes).is_ok() && may(Gate::No) == Err(ACCES)
}
