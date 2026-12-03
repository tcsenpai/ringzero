// The system agent: Qwen3.5 native tool calling in ring 0. The system prompt + tool list is prefilled
// once at boot and saved as snapshot point #0 (snap.rs); each turn streams the answer, parses a tool
// call if the model makes one, validates it against the tool schema, runs it, feeds the result back
// as a <tool_response> turn and loops (at most ROUNDS tool rounds per user turn, then one answer without tools).
// Context management (M2.5): when the fill crosses COMPACT_PCT (or on /compact) the model writes a short
// summary, the boot snapshot is restored (it ends just before the system turn's <|im_end|>), the summary
// is appended to the system prompt and the last exchanges are prefilled again (DeltaNet state cannot be
// cropped, so the context is rebuilt). The raw transcript stays in HIST.
// Snapshots (snap.rs): every finished turn is saved as a point; Ctrl-C or an interrupted compaction
// restores the point the turn started from, and the exchanges for the re-prefill come from the points.
use crate::engine::{CAP, CAPTURE};
use crate::log::SBuf;
use crate::{klog, llm, print, println, shell, smp, snap, sys};
use core::fmt::Write;

const SYSTEM: &str = "You are the system agent of ringzero, an experimental operating system with its own Rust \
kernel. Its file tree is Unix-like: /proc and /sys hold live system state, read with cat: /proc/meminfo, \
/proc/cpuinfo, /proc/uptime, /proc/version (kernel), /proc/mounts, /proc/devices (drivers), /sys/class/block/vda/size \
(disk sectors) and ro, /sys/bus/pci/devices, /sys/power/state (write_file disk there to hibernate); /etc holds the configuration \
(/etc/hostname, /etc/os-release), /dev the device files, /tmp scratch files. You run inside the kernel (ring 0) and \
answer the user at the shell. Use the tools to read real data from this machine or to act on it, and never invent \
numbers: answer questions about the machine from these files, not with run_code or run_wasm. When a request does \
not say which file, value or target (\"remove that one\", \"put it in a file\", \"change the value\"), call no tool: ask the user, \
never fill it in from memory notes. set_setting changes only temperature, cores and keyboard; every other ringzero \
setting (think, seed, slot, compact, constrain, spec, confidence, color, rounds, ...) the user sets with !set KEY \
VALUE: call no tool, tell them that command. A setting ringzero does not have: say so. \
Always reply in the language the user wrote their latest message in, never in the language of tool output or memory notes, briefly, in plain text without markdown headers. \
run_code is a MicroPython sandbox without files, for calculations: use ls, cat and run_wasm for files and programs.";

// JSON lines exactly as the HF template's `tool | tojson` renders them (", " and ": " separators).
// T55: the information tools answer with the file that holds the state (FILES); hiding them failed the tooleval gate
// (docs/T55_RESULT.md), so they stay in the prompt and name their file.
const TOOLS: [&str; 18] = [
    r#"{"type": "function", "function": {"name": "meminfo", "description": "Memory of this machine: the content of /proc/meminfo (MemTotal, MemFree, MemAvailable in kB).", "parameters": {"type": "object", "properties": {}}}}"#,
    r#"{"type": "function", "function": {"name": "cpuinfo", "description": "CPU model, number of cores, clock and features: the content of /proc/cpuinfo.", "parameters": {"type": "object", "properties": {}}}}"#,
    r#"{"type": "function", "function": {"name": "list_cores", "description": "List the CPU cores and what each one does (/sys/devices/system/cpu).", "parameters": {"type": "object", "properties": {}}}}"#,
    r#"{"type": "function", "function": {"name": "read_log", "description": "Last n lines of the kernel log.", "parameters": {"type": "object", "properties": {"n": {"type": "integer", "description": "number of lines, default 10"}}}}}"#,
    r#"{"type": "function", "function": {"name": "uptime", "description": "Time since boot: the content of /proc/uptime.", "parameters": {"type": "object", "properties": {}}}}"#,
    r#"{"type": "function", "function": {"name": "poweroff", "description": "Shut down the machine (asks the user to confirm).", "parameters": {"type": "object", "properties": {}}}}"#,
    r#"{"type": "function", "function": {"name": "reboot", "description": "Reboot the machine (asks the user to confirm).", "parameters": {"type": "object", "properties": {}}}}"#,
    r#"{"type": "function", "function": {"name": "set_setting", "description": "Change temperature (0 to 2, e.g. 0.7; 0 = greedy), cores (CPU cores for inference, fewer = slower) or keyboard (layout us or it). No other setting.", "parameters": {"type": "object", "properties": {"key": {"type": "string", "enum": ["temperature", "cores", "keyboard"]}, "value": {"type": "string"}}, "required": ["key", "value"]}}}"#,
    r#"{"type": "function", "function": {"name": "remember", "description": "Save a fact the user told you about themselves, kept across reboots; call it whenever they ask you to remember one. Not for settings.", "parameters": {"type": "object", "properties": {"key": {"type": "string", "description": "snake_case, e.g. user_name"}, "value": {"type": "string"}}, "required": ["key", "value"]}}}"#,
    r#"{"type": "function", "function": {"name": "forget", "description": "Delete a saved fact (asks the user). Call it directly with the likely key: a wrong key returns the saved keys.", "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}}"#,
    r#"{"type": "function", "function": {"name": "recall", "description": "Search the user's saved facts, notes and past conversations. Not for the machine itself (hostname, version, settings): read /proc, /sys or /etc.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}"#,
    r#"{"type": "function", "function": {"name": "ls", "description": "List a directory.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}"#,
    r#"{"type": "function", "function": {"name": "cat", "description": "Read a text file, also under /proc, /sys and /etc.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}"#,
    r#"{"type": "function", "function": {"name": "write_file", "description": "Create or replace a text file on the disk.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}"#,
    r#"{"type": "function", "function": {"name": "mkdir", "description": "Create a directory on the disk.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}"#,
    r#"{"type": "function", "function": {"name": "rm", "description": "Delete a file or an empty directory (asks the user).", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}"#,
    r#"{"type": "function", "function": {"name": "run_code", "description": "Run Python code in an isolated MicroPython sandbox and return what it prints: no os module, no filesystem, no network, no imports from disk. For files and programs use ls, cat, write_file or run_wasm.", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}"#,
    r#"{"type": "function", "function": {"name": "run_wasm", "description": "Run a program on a file and return what it prints: coreutils (sort, head, wc, cp, ...), rg, jq, sqlite3, lua, qjs, python3 (only a .py file). Commands look like: wc -l /a.txt, jq .name /a.json, sqlite3 /a.db \"select 1;\", lua /a.lua, python3 /a.py. Python code without a file goes to run_code. To list a directory or read a file use ls or cat, not a program.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "the program, like lua"}, "args": {"type": "string", "description": "the rest of the command line"}}, "required": ["path"]}}}"#,
];

#[derive(Clone, Copy)]
pub(crate) enum Ty {
    Int,
    /// a decimal number, -?digits[.digits] (manifest tools, tools.rs)
    Num,
    Str(&'static [&'static str]), // allowed values, empty = any
    /// T98: an absolute path (the grammar makes it start with '/'; fs::check reports the other errors)
    Path,
    /// T98: a value of the setting the tool's key names (the grammar checks it with shell::agent_value once the key
    /// is given; given first, it is free and set_setting reports a bad one)
    Setting,
}

// BEGIN generated by tools/spec_gen.py from openspec/specs (agent keys): do not edit
pub(crate) const AGENT_KEYS: [&str; 3] = ["temperature", "cores", "keyboard"];
// END generated (agent keys)

/// A tool's name and its parameters (name, type, required).
pub(crate) type Spec = (&'static str, &'static [(&'static str, Ty, bool)]);

/// Every tool the model can call: BUILTIN_SPECS, then the manifest tools of /var/lib/ringzero/tools (tools.rs),
/// fixed at boot before the grammar and the prompt are built.
pub(crate) fn specs() -> &'static [Spec] {
    crate::tools::specs()
}

// (name, params (name, type, required)), same order and content as TOOLS
pub(crate) static BUILTIN_SPECS: [Spec; 18] = [
    ("meminfo", &[]),
    ("cpuinfo", &[]),
    ("list_cores", &[]),
    ("read_log", &[("n", Ty::Int, false)]),
    ("uptime", &[]),
    ("poweroff", &[]),
    ("reboot", &[]),
    ("set_setting", &[("key", Ty::Str(&AGENT_KEYS), true), ("value", Ty::Setting, true)]),
    ("remember", &[("key", Ty::Str(&[]), true), ("value", Ty::Str(&[]), true)]),
    ("forget", &[("key", Ty::Str(&[]), true)]),
    ("recall", &[("query", Ty::Str(&[]), true)]),
    ("ls", &[("path", Ty::Path, true)]),
    ("cat", &[("path", Ty::Path, true)]),
    ("write_file", &[("path", Ty::Path, true), ("content", Ty::Str(&[]), true)]),
    ("mkdir", &[("path", Ty::Path, true)]),
    ("rm", &[("path", Ty::Path, true)]),
    ("run_code", &[("code", Ty::Str(&[]), true)]), // M5
    ("run_wasm", &[("path", Ty::Str(&[]), true), ("args", Ty::Str(&[]), false)]), // M5b
];

const TEMPLATE_TOOLS_HEAD: &str = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TEMPLATE_TOOLS_TAIL: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// T54: tool rounds per user turn (`!set rounds N`, 1..ROUNDS_MAX, `make iso ROUNDS=N`, default 10). After the
/// last one the model answers once more with the <tool_call> token blocked (the beta's limit of 4 ended turns
/// without an answer).
pub static mut ROUNDS: usize = env_num(option_env!("RINGZERO_ROUNDS"), 10, ROUNDS_MAX as u32) as usize;
pub const ROUNDS_MAX: usize = 20;
const _: () = assert!(env_num(None, 10, 20) == 10 && env_num(Some("0"), 10, 20) == 1 && env_num(Some("99"), 10, 20) == 20);
/// Appended to the last tool result: the next round cannot call a tool.
const NO_MORE_TOOLS: &str = "(Tools are now disabled for this turn. Write your final answer to the user from the results above, \
do not say that you will call a tool; if something is missing, say what you could not find.)";
const MAX_ANSWER: u64 = 512;
/// Tool results longer than this are cut, with a marker the model can see.
const RES_CAP: usize = 8192;
const SUMMARY_MAX: u64 = 300;
/// Token budget for the exchanges re-prefilled verbatim after a compaction.
const KEEP_BUDGET: usize = 3000;
const KEEP: usize = 2;
const COMPACT_ASK: &str = "[kernel] The context is almost full and is about to be compacted. Write a short note for \
yourself. First a line starting with 'User:' with every fact the user told you (name, numbers, preferences), \
including those in the earlier summary of the system prompt if there is one. Then 'Tasks:' with open tasks, then \
'Tool results:' with results that still matter. At most 120 words, plain text.";
/// Appended to the system prompt after a compaction (the snapshot ends just before its <|im_end|>).
const SUMMARY_HEAD: &str = "\n\nSummary of the earlier part of this session (older turns were dropped to free \
context; these are facts you noted yourself, trust them):\n";

static mut TEXT: SBuf<32768> = SBuf::new();
static mut TOKS: [u32; 16384] = [0; 16384];
static mut RES: SBuf<{ RES_CAP + 512 }> = SBuf::new();
pub static mut COMPACT_PCT: u64 = 75;
pub static mut N_COMPACT: u64 = 0;
/// Key of the boot snapshot cache (model, prefix ids, engine build, KV geometry); hib.rs derives its own.
static mut BOOT_KEY: u64 = 0;

pub fn boot_key() -> u64 {
    unsafe { BOOT_KEY }
}
/// "<|im_end|>\n" closing the system turn: not in the snapshot, fed when a conversation starts fresh.
static mut SYS_END: [u32; 2] = [0; 2];

fn text() -> &'static mut SBuf<32768> {
    unsafe { &mut *core::ptr::addr_of_mut!(TEXT) }
}
fn toks() -> &'static mut [u32; 16384] {
    unsafe { &mut *core::ptr::addr_of_mut!(TOKS) }
}

pub fn pos() -> u64 {
    snap::pos()
}

/// A fresh conversation from the boot prefix on the current branch (the old line stays in /tree).
pub fn reset() {
    if !snap::at_root() {
        hist("kernel", "--- new conversation ---");
    }
    snap::new_line();
}

/// A kernel line in the raw transcript (snapshot moves).
pub fn note(s: &str) {
    hist("kernel", s);
}

/// After /bench, /fill, /gen: put the conversation back (they ran from position 0).
pub fn resume() {
    let t0 = smp::rdtsc();
    snap::invalidate();
    let p = snap::ensure_live();
    println!("[snap] conversation restored (ctx {}) in {} us", p, smp::tsc_to_us(smp::rdtsc() - t0));
}

/// /retry: undo the last turn and ask its question again (temp 0: the same answer; temp > 0: reseeded).
pub fn retry() {
    let mut q = SBuf::<4096>::new();
    if !snap::last_question(&mut q) {
        println!("[retry] nothing to retry here (no question at this point)");
        return;
    }
    snap::undo(1);
    if unsafe { llm::TEMP_BITS } != 0 {
        llm::set_rng(unsafe { llm::RNG } ^ smp::rdtsc() | 1);
    }
    println!("[retry] {}", q.as_str());
    ask(q.as_str());
}


// ---- raw transcript (memory only): "role: text" lines, oldest dropped when full ----

static mut HIST: SBuf<65536> = SBuf::new();

fn hist(role: &str, s: &str) {
    let h = unsafe { &mut *core::ptr::addr_of_mut!(HIST) };
    let s = &s[..floor_char(s, 16384)];
    let need = role.len() + s.len() + 3;
    if h.n + need > h.b.len() {
        let mut cut = (need + h.b.len() / 4).min(h.n);
        while cut < h.n && h.b[cut - 1] != b'\n' {
            cut += 1;
        }
        h.b.copy_within(cut..h.n, 0);
        h.n -= cut;
    }
    let _ = write!(h, "{}: {}\n", role, s);
}

/// The raw transcript (hibernation image).
pub fn hist_text() -> &'static str {
    unsafe { (*core::ptr::addr_of!(HIST)).as_str() }
}
pub fn hist_restore(s: &str) {
    let h = unsafe { &mut *core::ptr::addr_of_mut!(HIST) };
    h.clear();
    h.push(s[..floor_char(s, h.b.len())].as_bytes());
}

pub fn floor_char(s: &str, max: usize) -> usize {
    let mut k = s.len().min(max);
    while !s.is_char_boundary(k) {
        k -= 1;
    }
    k
}

/// `/history [N]`: the last N transcript lines (default 40), kept across compactions.
pub fn history(n: usize) {
    let h = unsafe { (*core::ptr::addr_of!(HIST)).as_str() };
    let total = h.lines().count();
    h.lines().skip(total.saturating_sub(n)).for_each(|l| println!("{}", l));
    println!("[history] {} of {} lines, {} bytes", n.min(total), total, h.len());
}

/// `/ctx`: context fill.
pub fn ctx_info() {
    let (p, m) = (pos(), llm::ctx_max_seq());
    let fresh = snap::at_root();
    println!("[ctx] {}/{} tokens ({}%){}, boot prefix {} tok, KV {}, compaction at {}%, {} compaction(s) so far, {} exchange(s) kept for re-prefill",
        p, m, p * 100 / m, if fresh { " (fresh: the next turn closes the system turn)" } else { "" },
        snap::root_pos(), llm::kv_type(), unsafe { COMPACT_PCT }, unsafe { N_COMPACT }, snap::ex_count().0.min(KEEP));
}

// ---- last exchanges (question + final answer, stored in the snapshot points), re-prefilled after a compaction ----

/// Render the last k exchanges of the current history as chat turns (oldest first); q and a are data (T131).
fn render_ex(t: &mut SBuf<32768>, d: &mut alloc::vec::Vec<(usize, usize)>, k: usize) {
    snap::exchanges(k, |q, a| {
        t.push(b"<|im_start|>user\n");
        put_data(t, d, q);
        t.push(b"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        put_data(t, d, a);
        t.push(b"<|im_end|>\n");
    });
}

/// T131 (issue #4): append untrusted text (a tool result, file text, recalled notes, the model's words) and note its
/// byte range, so llm::encode_data never reads a chat-template special token in it.
fn put_data(t: &mut SBuf<32768>, d: &mut alloc::vec::Vec<(usize, usize)>, s: &str) {
    let a = t.n;
    t.push(s.as_bytes());
    d.push((a, t.n));
}

/// Summarize, restore the boot prefix, prefill the summary and the last exchanges, save it as point
/// "[compact N]" (the uncompacted point stays as pre-compact-N, /undo goes back to it). false =
/// interrupted (the conversation is restored) or no room (a fresh conversation).
pub fn compact(why: &str) -> bool {
    if snap::at_root() {
        println!("[compact] nothing to compact (fresh conversation)");
        return false;
    }
    let max_seq = llm::ctx_max_seq();
    let before = snap::ensure_live();
    let t = text();
    t.clear();
    let _ = write!(t, "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", COMPACT_ASK);
    let n = llm::encode(&t.b[..t.n], toks());
    if before + n as u64 + SUMMARY_MAX + 8 >= max_seq {
        println!("[compact] no room left to summarize, starting a fresh conversation");
        reset();
        return false;
    }
    println!("[compact] context {}/{} ({}%, {}): summarizing...", before, max_seq, before * 100 / max_seq, why);
    smp::park_phase(true);
    let t0 = smp::rdtsc();
    let mut pos = before;
    unsafe {
        (*core::ptr::addr_of_mut!(CAP)).clear();
        CAPTURE = true;
    }
    let fed = llm::feed(&toks()[..n], &mut pos);
    let (stop, n_sum) = if fed { llm::generate(&mut pos, SUMMARY_MAX) } else { (llm::Stop::Intr, 0) };
    unsafe { CAPTURE = false };
    println!("");
    let t1 = smp::rdtsc();
    if stop == llm::Stop::Intr {
        smp::park_phase(false);
        snap::rollback();
        println!("^C [compact] interrupted, conversation restored (ctx {})", snap::pos());
        return false;
    }
    let mut sum = SBuf::<4096>::new();
    let cap = unsafe { (*core::ptr::addr_of!(CAP)).as_str() };
    let cap = cap.rsplit("</think>").next().unwrap_or(cap);
    let cap = cap.split("<tool_call>").next().unwrap_or(cap).trim();
    let _ = write!(sum, "{}", cap);

    let root = snap::restore_root(); // system turn still open: the summary is appended to it
    let ex_avail = snap::ex_count().0.min(KEEP);
    let mut n = 0;
    let mut d = alloc::vec::Vec::new();
    for k in (0..=ex_avail).rev() {
        t.clear();
        d.clear();
        t.push(SUMMARY_HEAD.as_bytes());
        put_data(t, &mut d, sum.as_str());
        t.push(b"<|im_end|>\n");
        render_ex(t, &mut d, k);
        n = llm::encode_data(&t.b[..t.n], &d, toks());
        if k == 0 || n <= KEEP_BUDGET {
            if k < ex_avail {
                println!("[compact] kept {} of {} recent exchange(s) (token budget {})", k, ex_avail, KEEP_BUDGET);
            }
            break;
        }
    }
    pos = root;
    let ok = llm::feed(&toks()[..n], &mut pos);
    let t2 = smp::rdtsc();
    smp::park_phase(false);
    if !ok {
        snap::rollback();
        println!("^C [compact] interrupted during re-prefill, conversation restored (ctx {})", snap::pos());
        return false;
    }
    unsafe { N_COMPACT += 1 };
    snap::commit(pos, "", "", false, "", unsafe { N_COMPACT } as u32);
    let (us1, us2) = (smp::tsc_to_us(t1 - t0), smp::tsc_to_us(t2 - t1));
    // one log line (the ring keeps 128 bytes per line)
    klog!(b'A', "compact #{} {}: {}->{} tok ({}%->{}%), summary {} tok {} ms, re-prefill {} tok {} ms, total {} ms",
        unsafe { N_COMPACT }, why, before, pos, before * 100 / max_seq, pos * 100 / max_seq, n_sum, us1 / 1000, n, us2 / 1000, (us1 + us2) / 1000);
    hist("kernel", "[compaction] summary written by the model:");
    hist("summary", sum.as_str());
    crate::agentd::on_compact(sum.as_str());
    true
}

fn build_prefix() -> usize {
    let t = text();
    t.clear();
    t.push(TEMPLATE_TOOLS_HEAD.as_bytes());
    for j in TOOLS.iter().copied().chain(crate::tools::json()) {
        t.push(b"\n");
        t.push(j.as_bytes());
    }
    t.push(TEMPLATE_TOOLS_TAIL.as_bytes());
    let _ = write!(t, "\n\n{}<|im_end|>\n", SYSTEM);
    if t.n == t.b.len() {
        // SBuf::push cuts silently; tools::load keeps the manifest lines within MANIFEST_ROOM, so this is a bug
        klog!(b'E', "agent: the boot prefix filled its {} byte buffer and was cut", t.b.len());
    }
    llm::encode(&t.b[..t.n], toks())
}

/// Bytes of the boot prefix text without the manifest tools' lines (tools::load checks its budget against it).
pub(crate) fn prefix_base_len() -> usize {
    TEMPLATE_TOOLS_HEAD.len() + TOOLS.iter().map(|j| j.len() + 1).sum::<usize>() + TEMPLATE_TOOLS_TAIL.len()
        + SYSTEM.len() + "\n\n<|im_end|>\n".len()
}

/// Room in the 32 KiB prefix buffer for the manifest tools' JSON lines. Half of what is left after the built-in
/// prefix: the other half stays for the compaction summary and the turns that build on the same buffer.
pub(crate) fn manifest_room() -> usize {
    (32768usize.saturating_sub(prefix_base_len())) / 2
}

/// A number value: -?digits[.digits], the form the grammar writes (f64 parsing alone also takes ".5", "5." and "1e3").
pub(crate) fn num_form(v: &str) -> bool {
    let d = v.strip_prefix('-').unwrap_or(v);
    let (int, frac) = d.split_once('.').map_or((d, None), |(a, b)| (a, Some(b)));
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    digits(int) && frac.is_none_or(digits) && v.parse::<f64>().is_ok()
}

/// Boot snapshot cache: the prefilled prefix state on the disk (snap.rs), keyed by model, prefix and engine.
use crate::layout::BOOTSNAP as BOOT_SNAP;

/// Boot: load the prefix state from the disk cache, or prefill the system prompt + tools from position 0
/// (and write the cache); then snapshot it as point #0.
pub fn init() {
    let n = build_prefix();
    let ids = unsafe { core::slice::from_raw_parts(toks().as_ptr() as *const u8, (n - 2) * 4) };
    let h = toks()[..n].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
    klog!(b'I', "agent: system prompt + {} tools ({} from manifests) = {} tokens (fnv {:#x})", TOOLS.len() + crate::tools::count(),
        crate::tools::count(), n, h);
    use crate::mstore::fnv;
    let geo = [unsafe { crate::engine::kv_elt_bytes }, llm::ctx_max_seq(), llm::CTX_LEN];
    let key = geo.iter().fold(fnv(fnv(fnv(crate::mstore::FNV0, ids), &unsafe { llm::MODEL_HASH }.to_le_bytes()),
        env!("RINGZERO_ENGINE_HASH").as_bytes()), |h, g| fnv(h, &g.to_le_bytes()));
    unsafe { (SYS_END, BOOT_KEY) = ([toks()[n - 2], toks()[n - 1]], key) }; // <|im_end|> \n of the system turn
    smp::park_phase(true);
    let t0 = smp::rdtsc();
    let cached = if crate::fs::mounted() { snap::load_prefix(BOOT_SNAP, key) } else { Err("no disk") };
    let t1 = smp::rdtsc();
    let hit = matches!(cached, Ok(p) if p == (n - 2) as u64);
    let pos = match cached {
        Ok(p) if p == (n - 2) as u64 => {
            let us = smp::tsc_to_us(t1 - t0);
            klog!(b'I', "agent: boot snapshot cache hit ({}, key {:#x}): {} tok of state loaded in {}.{:03} s instead of a prefill",
                BOOT_SNAP, key, p, us / 1_000_000, us / 1000 % 1000);
            crate::dlog!("boot cache: hit, prefix state loaded from the disk in {} ms", us / 1000);
            p
        }
        r => {
            let why = match r {
                Err(e) => e,
                Ok(_) => "token count differs",
            };
            crate::dlog!("boot cache: miss ({}), prefilling {} tokens", why, n - 2);
            let mut pos = 0;
            while !llm::feed(&toks()[..n - 2], &mut pos) {
                pos = 0; // Ctrl-C at boot: no shell yet, prefill again
            }
            let us = smp::tsc_to_us(smp::rdtsc() - t1);
            klog!(b'I', "agent: prefix prefill {} tok in {}.{:03} s ({} tok/s)", pos, us / 1_000_000, us / 1000 % 1000,
                n as u64 * 1_000_000 / us.max(1));
            pos
        }
    };
    let t2 = smp::rdtsc();
    let bytes = snap::init_root(pos);
    let t3 = smp::rdtsc();
    if !hit && crate::fs::mounted() && crate::layout::pending().is_none() {
        match snap::save_prefix(BOOT_SNAP, key, pos) {
            Ok(b) => crate::dlog!("boot cache: written, {} MiB in {} ms", b >> 20, smp::tsc_to_us(smp::rdtsc() - t3) / 1000),
            Err(e) => crate::dlog!("boot cache: write failed ({})", e),
        }
    }
    smp::park_phase(false);
    klog!(b'I', "agent: snapshot #0 {} MiB in a {} MiB pool, saved in {} ms (pool touched)", bytes >> 20, snap::pool_bytes() >> 20,
        smp::tsc_to_us(t3 - t2) / 1000);
}

/// The boot prefix ids that init() prefills (without the closing <|im_end|>\n): the `/prefill` bench input.
pub fn prefix_tokens() -> &'static [u32] {
    let n = build_prefix();
    &toks()[..n - 2]
}

/// Hidden `toks` builtin: print the prefix token ids (checked against the HF tokenizer offline).
pub fn dump_prefix_tokens() {
    let n = build_prefix();
    for (i, t) in toks()[..n].iter().enumerate() {
        print!("{}{}", if i > 0 { "," } else { "" }, t);
    }
    println!("");
}

struct Call<'a> {
    name: &'a str,
    args: [(&'a str, &'a str); 4],
    n: usize,
}

/// Lenient parse of the first <tool_call>: closing </parameter>, </function> and </tool_call> may be
/// missing. None = no tool call in the text.
fn parse(s: &str) -> Option<Result<Call<'_>, &'static str>> {
    let s = s.rsplit("</think>").next().unwrap_or(s);
    let body = &s[s.find("<tool_call>")? + 11..];
    let body = body.split("</tool_call>").next().unwrap_or(body);
    let Some(f) = body.find("<function=") else { return Some(Err("missing <function=NAME>")) };
    let rest = &body[f + 10..];
    let Some(e) = rest.find('>') else { return Some(Err("unterminated <function=NAME>")) };
    let mut c = Call { name: rest[..e].trim(), args: [("", ""); 4], n: 0 };
    let mut rest = &rest[e + 1..];
    while let Some(p) = rest.find("<parameter=") {
        let r = &rest[p + 11..];
        let Some(e) = r.find('>') else { return Some(Err("unterminated <parameter=KEY>")) };
        let key = r[..e].trim();
        let v = &r[e + 1..];
        let end = ["</parameter>", "<parameter=", "</function>"].iter().filter_map(|t| v.find(t)).min().unwrap_or(v.len());
        if c.n == c.args.len() {
            return Some(Err("too many parameters"));
        }
        c.args[c.n] = (key, v[..end].trim());
        c.n += 1;
        rest = &v[end..];
    }
    Some(Ok(c))
}

/// Check a call against specs(). Ok(spec index) or an error for the model.
fn validate<const N: usize>(c: &Call, err: &mut SBuf<N>) -> Option<usize> {
    let Some(i) = specs().iter().position(|(n, _)| *n == c.name) else {
        let _ = write!(err, "error: unknown tool '{}'", c.name);
        return None;
    };
    let params = specs()[i].1;
    for (k, v) in &c.args[..c.n] {
        let Some((_, ty, _)) = params.iter().find(|(p, _, _)| p == k) else {
            let _ = write!(err, "error: {} has no parameter '{}'", c.name, k);
            return None;
        };
        let bad = match ty {
            Ty::Int => v.parse::<i64>().is_err(),
            Ty::Num => !num_form(v),
            Ty::Str(allowed) => !allowed.is_empty() && !allowed.contains(v),
            Ty::Path | Ty::Setting => false, // fs::check and set_setting give the clearer error
        };
        if bad {
            let _ = write!(err, "error: bad value '{}' for {}.{}", v, c.name, k);
            return None;
        }
    }
    if let Some((p, _, _)) = params.iter().find(|(p, _, req)| *req && !c.args[..c.n].iter().any(|(k, _)| k == p)) {
        let _ = write!(err, "error: {} needs parameter '{}'", c.name, p);
        return None;
    }
    Some(i)
}

fn arg<'a>(c: &Call<'a>, k: &str) -> Option<&'a str> {
    c.args[..c.n].iter().find(|(a, _)| *a == k).map(|(_, v)| *v)
}

/// T55: the information tools and the file each one reads.
const FILES: [(&str, &str); 4] = [("meminfo", "/proc/meminfo"), ("cpuinfo", "/proc/cpuinfo"),
    ("list_cores", "/sys/devices/system/cpu"), ("uptime", "/proc/uptime")];

/// Tool calls of the current turn that changed the machine (printed by /undo, which cannot revert them).
static mut FXT: SBuf<160> = SBuf::new();

/// T130 (issue #2): what the kernel did with a call, set by the code that decided it. ask reads it, never the result
/// text, which a program (run_wasm, run_code, cat of a file) can make start with "NOT RUN" or "error".
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Outcome {
    /// the tool ran (a program: it started, whatever it printed or returned)
    Ran,
    /// the kernel did not run it (malformed, unknown, steered, repeated after a hint)
    Refused,
    /// the human answered no
    Declined,
    /// the tool failed before it changed anything (bad path, unknown key, refused value)
    Failed,
}

/// The turn flags a call sets: (the human said no, a DESTRUCTIVE call ran).
fn flags(name: &str, o: Outcome) -> (bool, bool) {
    (o == Outcome::Declined, o == Outcome::Ran && DESTRUCTIVE.contains(&name))
}

fn exec<const N: usize>(c: &Call, o: &mut SBuf<N>) -> Outcome {
    let fx = unsafe { &mut *core::ptr::addr_of_mut!(FXT) };
    match c.name {
        // T55: the information tools answer with the file that holds the state
        "meminfo" | "cpuinfo" | "list_cores" | "uptime" => {
            let file = FILES.iter().find(|a| a.0 == c.name).map_or("", |a| a.1);
            if c.name == "list_cores" {
                for f in ["online", "inference"] {
                    let v = crate::sysfs::read(&alloc::format!("devices/system/cpu/{}", f)).unwrap_or_default();
                    let _ = write!(o, "{}: {}", f, core::str::from_utf8(&v).unwrap_or(""));
                }
                for i in 0..smp::MAX_THREADS.load(core::sync::atomic::Ordering::Relaxed) {
                    let _ = write!(o, "cpu{}: {}\n", i, crate::sysfs::role(i));
                }
            } else {
                o.push(&crate::fs::virt_read(file).unwrap_or_default());
            }
        }
        "read_log" => {
            let k = arg(c, "n").and_then(|v| v.parse::<usize>().ok()).unwrap_or(10).clamp(1, 256);
            let mut first = true;
            crate::log::last(k, |l| {
                if !core::mem::replace(&mut first, false) {
                    o.push(b"\n");
                }
                o.push(l.as_bytes());
            });
        }
        "poweroff" | "reboot" => {
            let what = if c.name == "poweroff" { "POWER OFF" } else { "REBOOT" };
            let mut q = SBuf::<128>::new();
            let _ = write!(q, "\n[agent] wants to {} the machine. Proceed?", what);
            if shell::confirm(q.as_str()) {
                if c.name == "poweroff" { sys::poweroff() } else { sys::reboot() }
            }
            let _ = write!(o, "{} The machine stays on.", DECLINED);
            return Outcome::Declined;
        }
        // memory goes through agentd: the kernel validates, dedups and logs every change
        "recall" => crate::agentd::recall(arg(c, "query").unwrap_or(""), o),
        "remember" => match crate::agentd::remember(arg(c, "key").unwrap_or(""), arg(c, "value").unwrap_or(""), "agent", true) {
            Ok(m) => {
                let _ = write!(fx, "{}remember {}", if fx.n > 0 { ", " } else { "" }, arg(c, "key").unwrap_or(""));
                o.push(m.as_bytes());
            }
            Err(e) => {
                o.push(e.as_bytes());
                return Outcome::Failed;
            }
        },
        "forget" => {
            let k = arg(c, "key").unwrap_or("");
            let mut q = SBuf::<160>::new();
            let _ = write!(q, "\n[agent] wants to forget the fact '{}'. Proceed?", k);
            if !crate::agentd::facts().iter().any(|f| Some(f.key.as_str()) == crate::agentd::norm_key(k).as_deref()) {
                if let Err(m) = crate::agentd::forget(k) {
                    o.push(m.as_bytes()); // unknown key: the error lists the saved keys, nothing is removed
                    return Outcome::Failed;
                }
            } else if shell::confirm(q.as_str()) {
                match crate::agentd::forget(k) {
                    Ok(m) | Err(m) => o.push(m.as_bytes()),
                }
                let _ = write!(fx, "{}forget {}", if fx.n > 0 { ", " } else { "" }, k);
            } else {
                let _ = write!(o, "{} The fact is kept.", DECLINED);
                return Outcome::Declined;
            }
        }
        "ls" | "cat" | "write_file" | "mkdir" | "rm" => {
            return fs_tool(c, o, fx).unwrap_or_else(|e| {
                let _ = write!(o, "error: {}", e);
                Outcome::Failed
            });
        }
        // shortcut: a program that could not start (no such program, bad quoting) is Ran too, since no flag reads
        // Failed for these two (not DESTRUCTIVE); make upy::tool and wasm::tool report it if one ever does
        "run_code" => crate::upy::tool(arg(c, "code").unwrap_or(""), o), // M5
        "run_wasm" => {
            // M5b; T131: the human said no to the program's first change to the filesystem
            if crate::wasm::tool(arg(c, "path").unwrap_or(""), arg(c, "args").unwrap_or(""), o) {
                return Outcome::Declined;
            }
        }
        "set_setting" => {
            let (k, v) = (arg(c, "key").unwrap_or(""), arg(c, "value").unwrap_or(""));
            if !shell::set_setting(k, v, o) {
                return Outcome::Failed;
            }
            let _ = write!(fx, "{}set_setting {}={}", if fx.n > 0 { ", " } else { "" }, k, v);
        }
        // manifest tools (tools.rs): the program runs in the WASI sandbox with the call's values as its arguments
        // /undo's list gets every call whose program ran (exit 0 or not: it may have changed files before failing),
        // never a refused, failed or declined one. The outcome comes from tools::exec, not from the program's output.
        name => {
            let out = crate::tools::exec(name, &c.args[..c.n], o);
            if out == Outcome::Ran && crate::tools::effects(name).is_some_and(|e| e != crate::tools::Effects::None) {
                let _ = write!(fx, "{}{}", if fx.n > 0 { ", " } else { "" }, name);
            }
            return out;
        }
    }
    Outcome::Ran
}

/// The disk tools. Paths are checked by fs::check (absolute, no '..'); rm always asks the human.
fn fs_tool<const N: usize>(c: &Call, o: &mut SBuf<N>, fx: &mut SBuf<160>) -> Result<Outcome, &'static str> {
    use crate::{fidx, fs};
    let p = fs::canon(arg(c, "path").unwrap_or(""))?;
    // T55: ringzero's own data changes only through remember and forget
    let under = |dir: &str| p.len() >= dir.len() && p[..dir.len()].eq_ignore_ascii_case(dir)
        && matches!(p.as_bytes().get(dir.len()), None | Some(b'/'));
    if matches!(c.name, "write_file" | "mkdir" | "rm") && under("/var/lib/ringzero") {
        // the tool manifests (tools.rs) get their own text: the remember/forget hint sent the model into forget loops
        return Err(if under(crate::tools::DIR) {
            "permission denied: tool manifests are installed by the user, not by the agent. Tell the user; do not try again"
        } else {
            "permission denied: ringzero's own data (use remember and forget)"
        });
    }
    let mut note = |what: &str| {
        let _ = write!(fx, "{}{} {}", if fx.n > 0 { ", " } else { "" }, what, p);
    };
    match c.name {
        "ls" => {
            if fs::ls(&p, o)? == 0 {
                let _ = write!(o, "(empty directory)");
            }
        }
        "cat" => {
            let (b, size) = fs::read(&p, 0, RES_CAP - 256)?;
            if !fs::is_text(&b) {
                return Err("not a text file");
            }
            o.push(&b);
            if (b.len() as u64) < size {
                let _ = write!(o, "\n[... truncated by the kernel: first {} of {} bytes]", b.len(), size);
            }
        }
        "write_file" => {
            let data = arg(c, "content").unwrap_or("");
            if p.eq_ignore_ascii_case("/sys/power/state") && data.trim() == "disk" {
                // T55: a power change asks like the poweroff tool (other values fail in fs::write, nothing to ask)
                let q = "\n[agent] wants to HIBERNATE and power off the machine (write to /sys/power/state). Proceed?";
                if !shell::confirm(q) {
                    let _ = write!(o, "{} The machine stays on.", DECLINED);
                    return Ok(Outcome::Declined);
                }
                fs::write(&p, data.as_bytes())?;
                let _ = write!(o, "wrote {} bytes to {}", data.len(), p);
                return Ok(Outcome::Ran);
            }
            fs::write(&p, data.as_bytes())?;
            fidx::enqueue(&p, data.as_bytes());
            note("write_file");
            let _ = write!(o, "wrote {} bytes to {}", data.len(), p);
        }
        "mkdir" => {
            let made = fs::mkdir(&p)?;
            if made {
                note("mkdir");
            }
            let _ = write!(o, "{} {}", p, if made { "created" } else { "already exists" });
        }
        _ => {
            let (dir, k) = fs::stat(&p)?;
            if dir && k > 0 {
                return Err("directory is not empty; the agent removes only files and empty directories");
            }
            let mut q = SBuf::<320>::new();
            let _ = write!(q, "\n[agent] wants to delete {} {}{}. Proceed?", if dir { "directory" } else { "file" }, p,
                if dir { alloc::string::String::new() } else { alloc::format!(" ({} B)", k) });
            if shell::confirm(q.as_str()) {
                fs::rm(&p, false)?;
                fidx::forget(&p);
                note("rm");
                let _ = write!(o, "deleted {}", p);
            } else {
                let _ = write!(o, "{} {} is kept.", DECLINED, p);
                return Ok(Outcome::Declined);
            }
        }
    }
    Ok(Outcome::Ran)
}

/// T132 (issue #4, TASKBENCH edits): the turn gate. A turn is tainted once text the user did not type entered the
/// context in it (a file read or listed, a recall hit, a file recalled into the memory slot, a program's output);
/// then write_file over an existing file and remember ask y/N, once per turn (rm and forget ask anyway, and their
/// answer counts). In any turn, write_file over a non-empty file not read in it asks too. A yes allows the rest of
/// the turn, including the change y/N of the programs the agent runs (wasm::TURN_YES).
struct Turn {
    /// what made the turn tainted, as "the agent ..." goes on: "read /notes/a.txt"
    taint: Option<alloc::string::String>,
    /// files read with cat in this turn (fs::canon spelling)
    read: alloc::vec::Vec<alloc::string::String>,
    /// the human's answer to the turn's change question, once asked
    gate: Option<bool>,
}

/// Tools whose result is not text from outside the kernel: they leave the turn untainted.
const CLEAN: [&str; 12] = ["meminfo", "cpuinfo", "list_cores", "uptime", "write_file", "mkdir", "rm", "remember", "forget",
    "set_setting", "poweroff", "reboot"];

impl Turn {
    /// The call ran: does its result taint the turn? `p` is the checked path of a disk tool.
    fn saw(&mut self, name: &str, p: Option<&str>, prog: &str, res: &str) {
        if matches!(name, "cat" | "write_file") {
            self.read.extend(p.map(alloc::string::String::from)); // a file it wrote in this turn: it knows the content
        }
        if self.taint.is_some() || CLEAN.contains(&name) || (name == "recall" && res.starts_with("nothing found")) {
            return;
        }
        self.taint = Some(match (name, p) {
            ("cat", Some(p)) => alloc::format!("read {}", p),
            ("ls", Some(p)) => alloc::format!("listed {}", p),
            ("recall", _) => alloc::string::String::from("got notes from recall"),
            ("run_wasm", _) => alloc::format!("ran {}", prog.split_whitespace().next().unwrap_or("a program")),
            ("run_code", _) => alloc::string::String::from("ran Python code"),
            _ => alloc::format!("called {}", name),
        });
    }

    /// The question a change call needs before it runs, None when it runs without one. `size`: write_file's target,
    /// None when it does not exist. rm and forget are not here: they ask themselves.
    fn question(&self, name: &str, p: &str, key: &str, size: Option<u64>) -> Option<alloc::string::String> {
        if self.gate == Some(true) {
            return None;
        }
        let unread = size.is_some_and(|s| s > 0) && !self.read.iter().any(|r| r.eq_ignore_ascii_case(p));
        let want = match (name, size) {
            ("write_file", Some(_)) if unread => alloc::format!("overwrite {} without reading it first: it would replace the whole file", p),
            ("write_file", Some(_)) => alloc::format!("overwrite {}", p),
            ("remember", _) => alloc::format!("save the fact '{}'", key),
            _ => return None,
        };
        match &self.taint {
            Some(t) => Some(alloc::format!("\n[agent] the agent {} in this turn and now wants to {}. Proceed?", t, want)),
            None if unread => Some(alloc::format!("\n[agent] the agent wants to {}. Proceed?", want)),
            None => None,
        }
    }
}

/// T132: the first file the memory slot recalled ("- file /notes/a.txt: ..."), which taints a turn like a cat.
fn slot_file(slot: &str) -> Option<&str> {
    slot.lines().find_map(|l| l.strip_prefix("- file ")).and_then(|l| l.split_once(": ")).map(|x| x.0)
}

/// T132 boot self-test, no disk I/O: which calls ask, and the wording.
pub fn turn_selftest() -> bool {
    let s = alloc::string::String::from;
    let mut t = Turn { taint: None, read: alloc::vec::Vec::new(), gate: None };
    let q = |t: &Turn, n, p, k, z| t.question(n, p, k, z);
    // untainted: a new file, an empty one and a file read in this turn run; an unread non-empty one asks
    let ok1 = q(&t, "write_file", "/a.txt", "", None).is_none() && q(&t, "write_file", "/a.txt", "", Some(0)).is_none()
        && q(&t, "remember", "", "pet", None).is_none() && q(&t, "mkdir", "/d", "", None).is_none()
        && q(&t, "write_file", "/a.txt", "", Some(9)).is_some_and(|x| x.contains("replace the whole file"));
    t.saw("meminfo", None, "", "MemTotal: 1 kB");
    t.saw("recall", None, "", "nothing found in memory");
    t.saw("cat", Some("/A.txt"), "", "x");
    let ok2 = t.taint.as_deref() == Some("read /A.txt") && t.read == [s("/A.txt")];
    let mut u = Turn { taint: None, read: alloc::vec::Vec::new(), gate: None };
    u.saw("meminfo", None, "", "x");
    u.saw("write_file", Some("/b.txt"), "", "wrote 1 bytes");
    let ok3 = u.taint.is_none() && q(&u, "write_file", "/b.txt", "", Some(1)).is_none()
        && q(&u, "write_file", "/c.txt", "", Some(1)).is_some();
    u.saw("run_wasm", None, "sqlite3 /shop.db", "3");
    // tainted: an overwrite (even of the file read) and remember ask, with the reason; a new file does not
    let ok4 = q(&t, "write_file", "/a.txt", "", Some(9)).as_deref()
            == Some("\n[agent] the agent read /A.txt in this turn and now wants to overwrite /a.txt. Proceed?")
        && q(&u, "remember", "", "pin", None).is_some_and(|x| x.contains("ran sqlite3") && x.contains("'pin'"))
        && q(&t, "write_file", "/z.txt", "", Some(5)).is_some_and(|x| x.contains("read /A.txt") && x.contains("replace the whole file"))
        && q(&t, "write_file", "/new.txt", "", None).is_none() && q(&t, "mkdir", "/d", "", None).is_none();
    t.gate = Some(true);
    let ok5 = q(&t, "remember", "", "pet", None).is_none() && q(&t, "write_file", "/a.txt", "", Some(9)).is_none();
    let ok6 = slot_file("facts:\n- pet: Pixel\n- file /notes/soup.txt: Leek soup: 2 leeks\n") == Some("/notes/soup.txt")
        && slot_file("- note: x\n- ringzero manual, ls: y\n").is_none();
    ok1 && ok2 && ok3 && ok4 && ok5 && ok6
}

/// Tool result after the human answers no to a y/N (F7: the 4B said "Ho creato il file" after a softer wording).
pub(crate) const DECLINED: &str = "NOT RUN: the user declined this call. Nothing was changed. Do not call it again; tell the user it was not done.";

/// Tools that change the machine (M4.7a steered calls, T28 low-confidence calls).
const FX: [&str; 10] = ["set_setting", "remember", "forget", "write_file", "mkdir", "rm", "poweroff", "reboot", "run_code", "run_wasm"];
/// Of FX, the ones that ask the human y/N themselves (the confidence band adds no second question).
const ASKS: [&str; 4] = ["rm", "poweroff", "reboot", "forget"];
/// Of FX, the ones a Low band call asks y/N for (T54, user 2026-11-27: run_code and run_wasm asked on 7 of 8 calls
/// in a manual test, their names split the margin; below the line they now run with the notice like read-only tools).
const ASK_LOW: [&str; 4] = ["write_file", "mkdir", "set_setting", "remember"];

// The same lists with the manifest tools (tools.rs) placed by their effects= line: none is a read-only tool (its
// program may not change files), writes changes files (the program's T131 gate asks at its first change, so a
// low-confidence call has no second question: ASK_LOW holds the built-in tools only), asks is like rm (it asks y/N itself).
fn fx(name: &str) -> bool {
    use crate::tools::Effects;
    FX.contains(&name) || crate::tools::effects(name).is_some_and(|e| e != Effects::None)
}
fn asks(name: &str) -> bool {
    ASKS.contains(&name) || crate::tools::effects(name) == Some(crate::tools::Effects::Asks)
}

/// T28 bands of a call's smallest decision margin (gram.rs, docs/T28_RESULT.md): at or above CONF_HI run, from
/// CONF_LO run and log, below CONF_LO ask first (ASK_LOW) or run with a notice (the other tools). Beta default (user,
/// 2026-11-27): ask below 0.80 (held-out: 5 of 8 wrong calls asked, 12 of 90 right ones); `make iso CONF_ASK=25` is
/// the tune-split pick. CONF_HI = max(0.80, CONF_LO), so the logged middle band is empty at the default.
pub const CONF_LO: f32 = env_num(option_env!("RINGZERO_CONF_ASK"), 80, 100) as f32 / 100.0;
pub const CONF_HI: f32 = if CONF_LO > 0.80 { CONF_LO } else { 0.80 };

/// A build-time integer (RINGZERO_CONF_ASK percent 0..100, RINGZERO_ROUNDS 1..20): unset or empty = def, clamped
/// to max (and to at least 1 when def > 0 and max < 100, the rounds); a character that is not a digit fails the build.
pub(crate) const fn env_num(s: Option<&str>, def: u32, max: u32) -> u32 {
    let b = match s {
        Some(s) if !s.is_empty() => s.as_bytes(),
        _ => return def,
    };
    let (mut i, mut v) = (0, 0u32);
    while i < b.len() {
        assert!(b[i].is_ascii_digit(), "RINGZERO_CONF_ASK / RINGZERO_ROUNDS: an integer (percent 0..100 / rounds 1..20)");
        v = if v > max { max + 1 } else { v * 10 + (b[i] - b'0') as u32 };
        i += 1;
    }
    let v = if v > max { max } else { v };
    if max < 100 && v == 0 { 1 } else { v }
}
const _: () = assert!(env_num(None, 80, 100) == 80 && env_num(Some(""), 80, 100) == 80 && env_num(Some("0"), 80, 100) == 0
    && env_num(Some("25"), 80, 100) == 25 && env_num(Some("100"), 80, 100) == 100 && env_num(Some("2500"), 80, 100) == 100);

#[derive(Clone, Copy, PartialEq)]
enum Band {
    High,
    Mid,
    Low,
}

/// The `[confidence]` line of a parsed call (also in the kernel log) and its band; None when off or no decision.
fn conf_line(name: &str) -> Option<Band> {
    let c = crate::gram::last_conf()?;
    let band = if c.min >= CONF_HI { Band::High } else if c.min >= CONF_LO { Band::Mid } else { Band::Low };
    let act = match band {
        Band::High => "run",
        Band::Mid => "run (middle band, logged)",
        Band::Low if asks(name) => "ask (the tool asks y/N itself)",
        Band::Low if !ASK_LOW.contains(&name) => "run (low-confidence notice: check the result)",
        Band::Low => "ask y/N",
    };
    let mut l = SBuf::<240>::new();
    let _ = write!(l, "[confidence] min margin {:.2} at '{}' ('{}' vs '{}'), {} decision tokens:", c.min, c.kind.what(),
        crate::gram::show(c.top[0]).as_str(), crate::gram::show(c.top[1]).as_str(), c.n);
    for m in &c.m[..(c.n as usize).min(c.m.len())] {
        let _ = write!(l, " {:.2}", m);
    }
    let _ = write!(l, ", {} us -> {}", smp::tsc_to_us(c.cyc), act);
    println!("{}{}{}", crate::console::sgr(crate::console::DIM), l.as_str(), crate::console::sgr(crate::console::RESET));
    crate::log::record(b'A', l.as_str());
    Some(band)
}

/// One user turn at the shell.
pub fn ask(q: &str) {
    let n = crate::fault::TURNS.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1;
    let _ctx = crate::fault::Ctx::set(crate::fault::Slot::Turn, format_args!("{}: {}", n, q));
    let max_seq = llm::ctx_max_seq();
    let mut l = SBuf::<160>::new();
    let _ = write!(l, "user: {}", q);
    crate::log::record(b'A', l.as_str());
    let p = snap::ensure_live();
    if !snap::at_root() && p * 100 >= max_seq * unsafe { COMPACT_PCT } && snap::ex_count().1 > KEEP {
        compact("auto");
    }
    if !snap::at_root() && pos() + q.len() as u64 + 300 >= max_seq {
        println!("[agent] context full ({}/{}), starting a fresh conversation", pos(), max_seq);
        reset();
    }
    // the live state is the current point here; a fresh one still has the system turn open
    let mut start = pos();
    let fresh = snap::at_root();
    if fresh {
        for t in unsafe { SYS_END } {
            llm::fwd(t, start, 0); // close the system turn
            start += 1;
        }
        crate::log::record(b'A', "[agent] fresh conversation from the boot prefix");
    }
    unsafe { (*core::ptr::addr_of_mut!(FXT)).clear() };
    let mut pos_now = start;
    let mut answer: Option<(usize, usize)> = None; // the final answer's span in CAP
    hist("user", q);
    let t = text();
    t.clear();
    let think = unsafe { llm::THINK } != 0;
    let gen_prompt = if think { "<|im_start|>assistant\n<think>\n" } else { "<|im_start|>assistant\n<think>\n\n</think>\n\n" };
    smp::park_phase(true);
    // agentd's context compiler: facts + recalled notes in front of the first message of a conversation
    let mut slot = alloc::string::String::new();
    let why = if fresh { Some("new conversation") } else if crate::agentd::take_after_compact() { Some("after compaction") } else { None };
    if let Some(w) = why {
        crate::agentd::slot(q, w, &mut slot);
    } else {
        crate::agentd::man_slot(q, &mut slot); // T22: a how-to message mid-conversation gets the manual line
    }
    slot.lines().skip(1).for_each(|l| println!("{}[memory] {}{}", crate::console::sgr(crate::console::DIM), l, crate::console::sgr(crate::console::RESET)));
    crate::agentd::on_user(q);
    let mut turn = Turn { taint: slot_file(&slot).map(|p| alloc::format!("was shown {} from memory", p)), read: alloc::vec::Vec::new(), gate: None };
    unsafe { crate::wasm::TURN_YES = false };
    let mut data = alloc::vec::Vec::new(); // T131: byte ranges of t that are data, not template
    t.push(b"<|im_start|>user\n");
    put_data(t, &mut data, &slot);
    put_data(t, &mut data, q);
    let _ = write!(t, "<|im_end|>\n{}", gen_prompt);
    let mut intr = false;
    // F7: after a "no" in this turn, every later call that changes the machine asks first (the 4B retried a declined
    // mkdir until a confident call ran it without a question)
    let mut declined = false;
    let rounds = unsafe { ROUNDS };
    if fresh {
        unsafe { (*core::ptr::addr_of_mut!(EARLIER)).clear() };
    }
    // T109: what the goal judge sees (the executed calls, their results and y/N answers) and its safeguards
    let mut steps: alloc::vec::Vec<Step> = alloc::vec::Vec::new();
    let mut destructive = false; // a call of DESTRUCTIVE ran: no retry
    let mut judged = false; // the judge runs once per turn
    let mut last_round = rounds; // T54: the answer round, <tool_call> blocked; T109: a hint moves it
    let mut round = 0;
    while round <= last_round {
        let last = round == last_round;
        let n = llm::encode_data(&t.b[..t.n], &data, toks());
        let mut pos = pos_now;
        if pos + n as u64 + 64 >= max_seq {
            println!("[agent] context full, type 'clear' to start over");
            break;
        }
        unsafe {
            (*core::ptr::addr_of_mut!(CAP)).clear();
            CAPTURE = true;
        }
        crate::engine::OUT_TSC.store(0, core::sync::atomic::Ordering::Relaxed);
        let t0 = smp::rdtsc();
        let fed = llm::feed(&toks()[..n], &mut pos);
        let t1 = smp::rdtsc();
        unsafe { llm::NO_TOOLS = last };
        let (stop, n_gen) = if fed { llm::generate(&mut pos, MAX_ANSWER) } else { (llm::Stop::Intr, 0) };
        let t2 = smp::rdtsc();
        unsafe { (CAPTURE, llm::NO_TOOLS) = (false, false) };
        let n_fed = if fed { n as u64 } else { pos - pos_now }; // Ctrl-C during the prefill: what was fed
        pos_now = pos;
        println!("");
        llm::print_speed(&llm::Stats { n_prompt: n_fed, n_gen, prefill_us: smp::tsc_to_us(t1 - t0), decode_us: smp::tsc_to_us(t2 - t1), pos });
        if !fed || stop == llm::Stop::Intr {
            intr = true;
            break;
        }
        let cap = unsafe { (*core::ptr::addr_of!(CAP)).as_str() };
        let res = unsafe { &mut *core::ptr::addr_of_mut!(RES) };
        res.clear();
        let mut no = SBuf::<32>::new(); // the tool a human "no" stopped (its own y/N or the ask-again question)
        match parse(cap) {
            None if !judged && !declined && !destructive && !steps.is_empty() && judge_on() => {
                judged = true;
                if let Some((h, tools)) = judge_turn(q, &steps) {
                    // not done: the answer stays on screen, the hint is the next user turn, at most 2 more tool rounds
                    // (T114: none after an ask-the-user hint, the next round is the answer)
                    let ans = cap.rsplit("</think>").next().unwrap_or(cap).trim();
                    hist("assistant", ans);
                    hist("kernel", &h);
                    println!("{}{}{}", crate::console::sgr(crate::console::DIM), h, crate::console::sgr(crate::console::RESET));
                    t.clear();
                    data.clear();
                    t.push(b"<|im_start|>user\n");
                    put_data(t, &mut data, &h);
                    let _ = write!(t, "<|im_end|>\n{}", gen_prompt);
                    last_round = round + 1 + if tools { JUDGE_STEPS } else { 0 };
                    round += 1;
                    continue;
                }
                let ans = cap.rsplit("</think>").next().unwrap_or(cap).trim();
                hist("assistant", ans);
                crate::agentd::on_answer(ans);
                let off = ans.as_ptr() as usize - cap.as_ptr() as usize;
                answer = Some((off, off + ans.len()));
                break;
            }
            None => {
                let mut a = SBuf::<160>::new();
                let _ = write!(a, "answer ({} tok): {}", n_gen, cap.trim().lines().next().unwrap_or(""));
                crate::log::record(b'A', a.as_str());
                let ans = cap.rsplit("</think>").next().unwrap_or(cap).trim();
                hist("assistant", ans);
                crate::agentd::on_answer(ans);
                let off = ans.as_ptr() as usize - cap.as_ptr() as usize;
                answer = Some((off, off + ans.len()));
                break;
            }
            Some(_) if last => {
                println!("[agent] tool call in the answer round, dropped"); // the token is blocked: not expected
                break;
            }
            Some(Err(e)) => {
                let _ = write!(res, "error: malformed tool call ({})", e);
                println!("{}[tool] malformed call: {}{}", crate::console::sgr(crate::console::TOOL), e, crate::console::sgr(crate::console::RESET));
            }
            Some(Ok(c)) => {
                let mut call = alloc::string::String::new();
                let _ = write!(call, "{}(", c.name);
                for (i, (k, v)) in c.args[..c.n].iter().enumerate() {
                    let _ = write!(call, "{}{}={}", if i > 0 { ", " } else { "" }, k, v);
                }
                call.push(')');
                println!("{}[tool] {}{}", crate::console::sgr(crate::console::TOOL), call, crate::console::sgr(crate::console::RESET));
                // states.py: the visible text of a generation that ends in a call follows the last result on the console
                let pre = cap.rsplit("</think>").next().unwrap_or(cap).split("<tool_call>").next().unwrap_or("").trim();
                if let (Some(s), false) = (steps.last_mut(), pre.is_empty()) {
                    s.result.push('\n');
                    s.result.push_str(&alloc::string::String::from_utf8_lossy(pre.as_bytes()));
                }
                let band = conf_line(c.name);
                let again = judged && steps.iter().any(|s| s.call == call);
                shell::take_asked();
                if again {
                    // T109: after a judge hint the same call again stops the loop: not run, the next round answers
                    let _ = write!(res, "error: not run: this exact call already ran in this turn. Answer the user now from the results above");
                    last_round = round + 1;
                    judge_log(2, "repeated call after the hint: not run, the agent answers");
                } else if validate(&c, res).is_some() {
                    let mut out = Outcome::Refused;
                    // M4.7a: a value the grammar had to choose is a guess; tools that change the machine do not run it
                    if crate::gram::last_steered() && fx(c.name) {
                        let _ = write!(res, "error: not run: a tool name, parameter or value was not in the schema and the kernel had to replace it. Call {} again with values from its schema, or answer without the tool", c.name);
                    } else {
                        // T132: the turn gate's question replaces the [confidence] one (one question, not two)
                        let p = crate::fs::canon(arg(&c, "path").unwrap_or("")).ok();
                        let size = p.as_deref().filter(|_| c.name == "write_file").and_then(|p| crate::fs::stat(p).ok())
                            .and_then(|(dir, k)| (!dir).then_some(k));
                        let gq = turn.question(c.name, p.as_deref().unwrap_or(""), arg(&c, "key").unwrap_or(""), size);
                        let low = band == Some(Band::Low) && ASK_LOW.contains(&c.name);
                        let q = match &gq {
                            Some(g) => Some(g.as_str()),
                            None if low => Some("\n[confidence] the agent is not sure about this call. Run it?"),
                            None if declined && fx(c.name) => Some("\n[agent] you declined a call in this turn; the agent calls a tool again. Run it?"),
                            None => None,
                        };
                        if let (Some(t), None, true) = (&turn.taint, turn.gate, asks(c.name) && fx(c.name)) {
                            println!("\n[agent] note: the agent {} in this turn.", t); // the reason before rm's or forget's own question
                        }
                        let yes = q.filter(|_| !asks(c.name)).map(shell::confirm);
                        if gq.is_some() {
                            turn.gate = yes;
                        }
                        if yes == Some(false) {
                            let _ = write!(res, "{}", DECLINED);
                            out = Outcome::Declined;
                            if !(low && gq.is_none()) {
                                let _ = write!(no, "{}", c.name); // a [confidence] no lets the model try another call
                            }
                        } else {
                            out = exec(&c, res);
                            if flags(c.name, out).0 {
                                let _ = write!(no, "{}", c.name);
                            }
                            if out == Outcome::Ran {
                                turn.saw(c.name, p.as_deref(), arg(&c, "path").unwrap_or(""), res.as_str());
                                if matches!(c.name, "rm" | "forget") && turn.taint.is_some() {
                                    turn.gate = Some(true); // its own question was answered yes
                                }
                            }
                        }
                        if turn.gate == Some(true) {
                            unsafe { crate::wasm::TURN_YES = true };
                        } else if unsafe { crate::wasm::TURN_YES } {
                            turn.gate = Some(true); // a program's change y/N was answered yes
                        }
                    }
                    let (d, x) = flags(c.name, out);
                    declined |= d;
                    destructive |= x;
                }
                if res.n > RES_CAP {
                    res.n = floor_char(res.as_str(), RES_CAP - 96);
                    let _ = write!(res, "\n[... truncated by the kernel: the result was longer than {} bytes]", RES_CAP);
                }
                // a program can print bytes that are not UTF-8 (SBuf::as_str does not check): the judge gets U+FFFD, as the console readers do
                let result = alloc::string::String::from_utf8_lossy(&res.b[..res.n]).into_owned();
                steps.push(Step { call: alloc::string::String::from_utf8_lossy(call.as_bytes()).into_owned(), result, asked: shell::take_asked() });
                let mut h = SBuf::<512>::new();
                let _ = write!(h, "{}(...) -> {}", c.name, &res.as_str()[..floor_char(res.as_str(), 400)]);
                hist("tool", h.as_str());
                crate::agentd::on_tool(c.name, res.as_str());
                let mut l = SBuf::<200>::new();
                let _ = write!(l, "tool {} -> {}", c.name, res.as_str());
                crate::log::record(b'A', l.as_str());
            }
        }
        println!("{}[tool] -> {}{}", crate::console::sgr(crate::console::TOOL), res.as_str(), crate::console::sgr(crate::console::RESET));
        t.clear();
        data.clear();
        if no.n > 0 {
            // T93: a human no ends the turn with this kernel answer, so the model cannot claim the action (the 2B
            // wrote "Ho dimenticato ..." right after the NOT RUN result) or retry it until the round limit
            let a = unsafe { &mut *core::ptr::addr_of_mut!(CAP) };
            a.clear();
            let _ = write!(a, "Not done: you answered no, so {} did not run. Nothing was changed.", no.as_str());
            println!("{}", a.as_str());
            t.push(b"<|im_start|>user\n<tool_response>\n");
            put_data(t, &mut data, res.as_str());
            let _ = write!(t, "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{}<|im_end|>\n", a.as_str());
            let n = llm::encode_data(&t.b[..t.n], &data, toks());
            let mut pos = pos_now;
            if pos + n as u64 + 64 < max_seq {
                if !llm::feed(&toks()[..n], &mut pos) {
                    intr = true;
                    break;
                }
                pos_now = pos;
            }
            hist("assistant", a.as_str());
            crate::agentd::on_answer(a.as_str());
            crate::log::record(b'A', a.as_str());
            answer = Some((0, a.n));
            break;
        }
        let stop_tools = round + 1 == last_round;
        if stop_tools {
            println!("[agent] tool round limit ({}) reached, answering without tools", rounds);
            crate::log::record(b'A', "tool round limit reached, answering without tools");
        }
        t.push(b"<|im_start|>user\n<tool_response>\n");
        put_data(t, &mut data, res.as_str());
        let _ = write!(t, "\n</tool_response>\n{}(Answer in the language of my message.)<|im_end|>\n{}",
            if stop_tools { NO_MORE_TOOLS } else { "" }, gen_prompt);
        round += 1;
    }
    smp::park_phase(false);
    let fx = unsafe { (*core::ptr::addr_of!(FXT)).as_str() };
    if intr {
        // a turn is atomic: back to the point it started from, earlier turns stay
        let p = snap::rollback();
        println!("^C [agent] interrupted, turn rolled back (ctx {})", p);
        if !fx.is_empty() {
            println!("[agent] note: this turn ran {}; the machine keeps it.", fx);
        }
        crate::log::record(b'A', "turn interrupted by Ctrl-C, rolled back");
        hist("kernel", "[turn interrupted by Ctrl-C, rolled back]");
        return;
    }
    let cap = unsafe { (*core::ptr::addr_of!(CAP)).as_str() };
    let (a, ex) = match answer {
        Some((i, j)) => (&cap[i..j], true),
        None => ("", false),
    };
    // T109: this turn as an "Earlier message" line of the next judged state (states.py render)
    let mut e = alloc::string::String::new();
    let calls = steps.iter().map(|s| s.call.as_str()).collect::<alloc::vec::Vec<_>>().join(", ");
    let _ = write!(e, "Earlier message: {} (agent: {})", q, if calls.is_empty() { "no tool call" } else { &calls });
    let ear = unsafe { &mut *core::ptr::addr_of_mut!(EARLIER) };
    if ear.len() >= 8 {
        ear.remove(0);
    }
    ear.push(e);
    snap::commit(pos_now, q, a, ex, fx, 0);
}

// ---- T109: the end-of-turn goal judge (judge.rs) ----

/// Tools after which the judge never asks for a retry (T101: a second write or delete is the risk of a false "no").
const DESTRUCTIVE: [&str; 5] = ["rm", "write_file", "forget", "poweroff", "reboot"];
/// Tool rounds the agent gets after a "not done" hint, then one answer without tools.
const JUDGE_STEPS: usize = 2;

/// One executed call of the turn, as the console printed it.
struct Step {
    call: alloc::string::String,
    result: alloc::string::String,
    asked: Option<(alloc::string::String, bool)>,
}

/// The earlier turns of this conversation, one line each.
static mut EARLIER: alloc::vec::Vec<alloc::string::String> = alloc::vec::Vec::new();

fn judge_on() -> bool {
    let on = unsafe { crate::judge::ON };
    on && crate::judge::ready()
}

pub fn judge_log(kind: usize, why: &str) {
    let mut l = alloc::string::String::new();
    let _ = write!(l, "[judge] {}", why);
    println!("{}{}{}", crate::console::sgr(crate::console::DIM), l, crate::console::sgr(crate::console::RESET));
    crate::judge::record(kind, &l);
}

/// The T102 state (docs/spikes/goaljudge/states.py render, the final answer line left out).
fn judge_state(q: &str, steps: &[Step], o: &mut alloc::string::String) {
    for e in unsafe { (*core::ptr::addr_of!(EARLIER)).iter() } {
        o.push_str(e);
        o.push('\n');
    }
    let _ = write!(o, "User request: {}\nAgent tool calls, in order:", q);
    for (k, s) in steps.iter().enumerate() {
        let _ = write!(o, "\n{}. ", k + 1);
        crate::judge::clip(&s.call, 200, o);
        o.push_str(" -> ");
        let at = o.len();
        crate::judge::clip(&s.result, 240, o);
        if o.len() == at {
            o.push_str("(no output)");
        }
        if let Some((ask, yes)) = &s.asked {
            let _ = write!(o, "\n   The system asked the user: \"{}\" The user answered: {}.", ask, if *yes { "yes" } else { "no" });
        }
    }
}

/// Programs of run_wasm a request can name; T114: a "not done" turn that names one and did not run it gets it in the hint.
const PROGRAMS: [&str; 8] = ["jq", "sort", "rg", "sqlite3", "lua", "qjs", "wc", "uniq"];

/// T114: what the calls used that the request (and the earlier messages) did not give, when the request names no path:
/// a user file or folder (/home, /notes) or the value of remember. The agent guessed it: the right move is to ask.
fn guessed<'a>(ctx: &str, steps: &'a [Step]) -> Option<(&'static str, &'a str)> {
    if ctx.split_whitespace().any(|w| w.trim_start_matches(|c: char| c == '"' || c == '\'').starts_with('/')) {
        return None;
    }
    let low = ctx.to_lowercase();
    for s in steps {
        let c = s.call.as_str();
        if let Some(i) = c.find("path=/home/").or_else(|| c.find("path=/notes/")) {
            let p = &c[i + 5..];
            let p = &p[..p.find([',', ')']).unwrap_or(p.len())];
            if !ctx.contains(p) {
                return Some(("which file or folder", p));
            }
        }
        if let (true, Some(i)) = (c.starts_with("remember("), c.find("value=")) {
            let v = c[i + 6..].trim_end_matches(')');
            if !v.is_empty() && !low.contains(&v.to_lowercase()) {
                return Some(("what to save", v));
            }
        }
    }
    None
}

/// T114: the hint for a "not done" verdict by the decider's choice and the trace, and whether the agent may still call
/// tools. Ask the user (no more tools) when the choice is "only asked or answered" or the calls guessed a target or
/// value the request lacks; a program the request names and no call ran; else T109's hint for the choice.
fn judge_hint(q: &str, steps: &[Step], why: usize) -> (alloc::string::String, bool) {
    let mut ctx = alloc::string::String::from(q);
    for e in unsafe { (*core::ptr::addr_of!(EARLIER)).iter() } {
        ctx.push('\n');
        ctx.push_str(e);
    }
    let mut h = alloc::string::String::from("[judge] not done yet: ");
    if let Some((what, got)) = guessed(&ctx, steps) {
        let _ = write!(h, "the request does not say {} (the call used {}, which the user did not give). Do not call more \
            tools: ask the user {} they mean, in one short question.", what, got, what);
        return (h, false);
    }
    if why == 4 {
        h.push_str("the request does not say enough to act on. Do not call more tools: ask the user what is missing, in one \
            short question, or answer if the message needs no tool.");
        return (h, false);
    }
    let low = q.to_lowercase();
    let named = PROGRAMS.iter().find(|p| low.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == **p));
    if let (Some(p), 1 | 2) = (named, why) {
        let mut ran = alloc::string::String::new();
        let _ = write!(ran, "run_wasm(path={}", p);
        if !steps.iter().any(|s| s.call.starts_with(ran.as_str())) {
            let _ = write!(h, "the request names the program {}: run it with run_wasm, path={} and the rest of the command \
                line in args, or tell the user why you cannot.", p, p);
            return (h, true);
        }
    }
    h.push_str(match why {
        1 => "the requested action did not run. Make the call that does it, or tell the user why you cannot.",
        2 => "wrong tool or wrong target for the request. Make the right call, or tell the user why you cannot.",
        _ => "the calls repeat without progress. Do not repeat a call: answer the user with what the results show.",
    });
    (h, why != 3)
}

/// Judge the finished turn; Some((hint, tools allowed)) when it is not done. Skips (logged) a turn that repeated a call.
fn judge_turn(q: &str, steps: &[Step]) -> Option<(alloc::string::String, bool)> {
    if steps.iter().enumerate().any(|(i, s)| steps[..i].iter().any(|p| p.call == s.call)) {
        judge_log(2, "skipped: a call repeated in this turn");
        return None;
    }
    let mut st = alloc::string::String::new();
    judge_state(q, steps, &mut st);
    let v = crate::judge::judge(&st)?;
    let done = v.done();
    let mut l = alloc::string::String::new();
    let _ = write!(l, "P(goal reached) {:.3} {} {:.3}: {} (", v.good, if done { ">=" } else { "<" }, unsafe { crate::judge::THRESH },
        if done { "done" } else { crate::judge::NAMES[v.why()] });
    for (i, n) in crate::judge::NAMES.iter().enumerate() {
        let _ = write!(l, "{}{} {:.2}", if i > 0 { ", " } else { "" }, n, v.p[i]);
    }
    let _ = write!(l, "), {} tok, {}.{:03} s{}, request: ", v.n_tok, v.us / 1_000_000, v.us / 1000 % 1000,
        if done { "" } else { ", hint given" });
    crate::judge::clip(q, 80, &mut l);
    judge_log(if done { 0 } else { 1 }, &l);
    if done { None } else { Some(judge_hint(q, steps, v.why())) }
}

/// Boot self-check of the lenient parser and the validator (no model involved).
pub fn selftest() -> bool {
    let ok1 = matches!(parse("ok <tool_call>\n<function=read_log>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>"),
        Some(Ok(ref c)) if c.name == "read_log" && c.n == 1 && c.args[0] == ("n", "5"));
    let ok2 = matches!(parse("<tool_call>\n<function=meminfo>\n</function>"), Some(Ok(ref c)) if c.name == "meminfo" && c.n == 0);
    let ok3 = parse("no call here").is_none();
    let ok4 = matches!(parse("<tool_call>\n<function=set_setting>\n<parameter=key>\ncores\n<parameter=value>\n4\n"),
        Some(Ok(ref c)) if c.n == 2 && c.args[1] == ("value", "4"));
    let mut e = SBuf::<1024>::new();
    let bad = Call { name: "set_setting", args: [("key", "colour"), ("value", "x"), ("", ""), ("", "")], n: 2 };
    let miss = Call { name: "set_setting", args: [("key", "cores"), ("", ""), ("", ""), ("", "")], n: 1 };
    let ok5 = validate(&bad, &mut e).is_none() && validate(&miss, &mut e).is_none();
    // T98: the set_setting key enum the model reads is the one the grammar enforces (AGENT_KEYS, from the settings spec)
    let keys = AGENT_KEYS.iter().map(|k| alloc::format!("\"{}\"", k)).collect::<alloc::vec::Vec<_>>().join(", ");
    let ok6 = TOOLS[7].contains(&alloc::format!("\"key\": {{\"type\": \"string\", \"enum\": [{}]}}", keys));
    ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && binary_ok()
}

/// T130 boot self-test (issue #2), no I/O: a result that starts like a decline or an error but ran is no decline and
/// no "no", and still a destructive call for a DESTRUCTIVE tool; a real Declined is both, a Failed write is not destructive.
pub fn outcome_selftest() -> bool {
    // flags take no result text: whatever a call that ran printed ("NOT RUN: the user declined this call ...",
    // "error ..."), it is Ran. The pairs below are those calls and the genuine cases.
    ["run_wasm", "run_code", "cat"].iter().all(|n| flags(n, Outcome::Ran) == (false, false))
        && flags("write_file", Outcome::Ran) == (false, true) && flags("rm", Outcome::Ran) == (false, true)
        && flags("rm", Outcome::Declined) == (true, false) && flags("run_wasm", Outcome::Declined) == (true, false)
        && flags("write_file", Outcome::Failed) == (false, false) && flags("rm", Outcome::Refused) == (false, false)
}

/// T113 (T99 item ds2-0534): `head -16 /dev/urandom` printed bytes that are not UTF-8, the model copied them into a
/// write_file it never finished, and printing that call ran the console's chars() past the string into a page fault.
/// The same bytes, pushed as the tokens and the tool output arrive, must read back as valid UTF-8.
fn binary_ok() -> bool {
    let mut cap = SBuf::<512>::new();
    for t in [&b"<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/output.txt\n<parameter=content>\n"[..],
        b"\xa9\xe9\xb3\x95g+\xb5", b"\x9d2m D~&\x9bM", b"\xc3", b"\xbfT\xd1\x89\xf4\x84", b"\x92\xa0\xf2\x97", b"\xc4\xb5\xf0"] {
        cap.push(t); // \xc3 + \xbf: a char split over two tokens stays one char
    }
    let mut res = SBuf::<64>::new();
    res.push(b"\xa9\xe9\xb3\x95g+\xb5\n\xd2");
    let Some(Ok(c)) = parse(cap.as_str()) else { return false };
    let mut call = alloc::string::String::new();
    let _ = write!(call, "{}(", c.name);
    for (i, (k, v)) in c.args[..c.n].iter().enumerate() {
        let _ = write!(call, "{}{}={}", if i > 0 { ", " } else { "" }, k, v);
    }
    call.push(')');
    // walk the chars as Console::write_str does, bounded: on invalid UTF-8 the walk overshoots the end
    let walk = |s: &str| s.chars().take(s.len()).map(char::len_utf8).sum::<usize>() == s.len();
    c.name == "write_file" && arg(&c, "content").is_some_and(|v| v.contains("\u{ff}T"))
        && core::str::from_utf8(call.as_bytes()).is_ok() && walk(&call) && walk(res.as_str())
        && res.as_str() == "?\u{9cd5}g+?\n" && cap.as_str().ends_with("?M\u{ff}T\u{449}\u{1044a0}??\u{135}")
}
