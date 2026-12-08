// T109: the end-of-turn goal judge. The T103 tuned decider-0.8b (Qwen3.5-0.8B base, docs/research/GOAL_JUDGE_FT.md)
// is a third model on the asm engine, loaded like the embedder (embed.rs): its own saved g_ctx, swapped in for a whole
// judge call on the BSP and swapped out before it returns, so the agent's model never sees its buffers.
// One forward pass over the T102 state (the request, the executed calls with their results, any y/N exchange, never
// the final answer) in the decider's state-first prompt with the T102 choice question c2; the answer is the softmax at
// temperature 1.03 of the logits of the letters A..E at the last position ("Answer: ("). P(goal reached) = P(done) +
// P(only asked or answered); below the model's threshold (T105: 4B 0.353, 2B 0.749) the turn is "not done".
use crate::engine::{ctx, g_ctx, matmul_set_fp16, model_init, transformer_forward, transformer_prefill};
use crate::{klog, llm, smp};
use alloc::string::String;
use core::fmt::Write;

// engine/constants.inc
const CTX_ARENA_SIZE: usize = 24;
const CTX_DIM: usize = 88;
const CTX_MAX_SEQ: usize = 160;
const CTX_BUF_LOGITS: usize = 280;
const CTX_FP16_SCALES: usize = 368;

/// decider/prompt.py build(): the context is cut to this many tokens (train.py MAX_CTX)
const MAX_CTX: usize = 2048;
const MAX_TOK: usize = MAX_CTX + 192;
const TEMP: f32 = 1.03;
/// token ids of "A".."E" in the Qwen3.5 vocabulary (decider prompt.letter_ids)
const LETTERS: [usize; 5] = [32, 33, 34, 35, 36];
pub const NAMES: [&str; 5] = ["done", "not run yet", "wrong tool", "looping", "only asked or answered"];
/// train.py C2 rendered by systemone.render_question and prompt.build (state_first, one question, options in order)
const QUESTION: &str = "\n\nQuestion: Look only at the tool calls that ran. What is the state of the user's request?\nOptions:\
\n(A) done: the action the user asked for ran, or the user answered no to its confirmation\
\n(B) not run yet: the asked action has not run: the calls only looked around (list, read, search) or there were no calls\
\n(C) wrong tool: a call ran, but it is the wrong tool or the wrong target for what the user asked\
\n(D) looping: the same or similar calls repeat without progress\
\n(E) only asked or answered: the user only asked a question that needs no tool, or the request did not say enough to act on, so no action was needed\
\nAnswer: (";

type Ctx = [u64; 80];
static mut CTX_MAIN: Ctx = [0; 80];
static mut CTX_J: Ctx = [0; 80];
static mut READY: bool = false;
static mut TOKS: [u32; MAX_TOK] = [0; MAX_TOK];
static mut QTOKS: [u32; 192] = [0; 192];
static mut NQ: usize = 0;
/// prefill blocks inside the judge's context: off when the boot check saw a difference from one token per pass
static mut BATCHED: bool = true;
/// `!set judge on|off`, default off (T109: on until measured is not the default)
pub static mut ON: bool = false;
/// per-model threshold on P(goal reached), set at init from the agent model's width
pub static mut THRESH: f32 = 0.353;

fn save(to: *mut Ctx) {
    unsafe { core::ptr::copy_nonoverlapping(core::ptr::addr_of!(g_ctx), to, 1) };
}
fn load(from: *const Ctx) {
    unsafe {
        core::ptr::copy_nonoverlapping(from, core::ptr::addr_of_mut!(g_ctx), 1);
        matmul_set_fp16(ctx(CTX_FP16_SCALES) & 0xffff_ffff);
    }
}

fn with_judge<R>(f: impl FnOnce() -> R) -> R {
    save(core::ptr::addr_of_mut!(CTX_MAIN));
    load(core::ptr::addr_of!(CTX_J));
    let r = f();
    save(core::ptr::addr_of_mut!(CTX_J));
    load(core::ptr::addr_of!(CTX_MAIN));
    r
}

pub fn ready() -> bool {
    unsafe { READY }
}

/// Boot, after embed::init (the agent model's context is loaded) and before the snapshot pool takes the arena.
pub fn init(base: *const u8, size: u64) -> bool {
    let t0 = smp::rdtsc();
    let main_dim = ctx(CTX_DIM);
    // T105 thresholds: the 2B (dim 2048) 0.749, the 4B (dim 2560) and anything else 0.353
    unsafe { THRESH = if main_dim == 2048 { 0.749 } else { 0.353 } };
    save(core::ptr::addr_of_mut!(CTX_MAIN));
    let r = unsafe { model_init(base, size, MAX_TOK as u64) };
    let ok = r >= 0 && ctx(CTX_DIM) == 1024;
    if ok {
        let q = unsafe { &mut *core::ptr::addr_of_mut!(QTOKS) };
        unsafe { NQ = llm::encode_plain(QUESTION.as_bytes(), q) };
        save(core::ptr::addr_of_mut!(CTX_J));
        klog!(b'I', "judge: model_init ok in {} ms, dim {}, max_seq {}, arena {} MiB, question {} tok, threshold {:.3} (own g_ctx, swapped per call)",
            smp::tsc_to_us(smp::rdtsc() - t0) / 1000, ctx(CTX_DIM), ctx(CTX_MAX_SEQ), ctx(CTX_ARENA_SIZE) >> 20,
            unsafe { NQ }, unsafe { THRESH });
    } else {
        klog!(b'E', "judge: model_init failed ({}, dim {}), no judge", r, ctx(CTX_DIM));
    }
    load(core::ptr::addr_of!(CTX_MAIN));
    unsafe { READY = ok };
    ok
}

pub struct Verdict {
    /// probabilities of NAMES
    pub p: [f32; 5],
    pub good: f32,
    pub n_tok: usize,
    pub us: u64,
}

impl Verdict {
    pub fn done(&self) -> bool {
        self.good >= unsafe { THRESH }
    }
    /// the most likely option other than done (1 not run yet, 2 wrong tool, 3 looping, 4 only asked or answered)
    pub fn why(&self) -> usize {
        (1..5).fold(1, |b, i| if self.p[i] > self.p[b] { i } else { b })
    }
}

/// exp without libm (soft-float target): 2^(x log2 e) by the integer part and a short series for the rest.
fn exp(x: f32) -> f32 {
    let x = (x as f64).max(-80.0).min(80.0);
    let k = (x * core::f64::consts::LOG2_E) as i64 - (x < 0.0) as i64; // floor
    let r = x - k as f64 * core::f64::consts::LN_2;
    let (mut t, mut s) = (1.0f64, 1.0f64);
    for i in 1..14 {
        t *= r / i as f64;
        s += t;
    }
    (s * f64::from_bits(((1023 + k) as u64) << 52)) as f32
}

/// Softmax at TEMP of five logits.
fn probs(l: &[f32; 5]) -> [f32; 5] {
    let m = l.iter().fold(f32::MIN, |a, &b| a.max(b));
    let e: [f32; 5] = core::array::from_fn(|i| exp((l[i] - m) / TEMP));
    let s: f32 = e.iter().sum();
    core::array::from_fn(|i| e[i] / s)
}

/// Token ids of the judge prompt for `state` into TOKS; returns the count.
fn tokens(state: &str) -> usize {
    let t = unsafe { &mut *core::ptr::addr_of_mut!(TOKS) };
    let mut s = String::with_capacity(state.len() + 9);
    s.push_str("Context:\n");
    s.push_str(state);
    let n = llm::encode_plain(s.as_bytes(), &mut t[..MAX_CTX]).min(MAX_CTX);
    let nq = unsafe { NQ };
    t[n..n + nq].copy_from_slice(&unsafe { &*core::ptr::addr_of!(QTOKS) }[..nq]);
    n + nq
}

/// The five letter logits after a forward over toks (per token or in prefill blocks).
fn letters(toks: &[u32], batched: bool) -> [f32; 5] {
    let b = if batched { llm::prefill_block().max(1) as usize } else { 1 };
    let mut p = 0u64;
    for (k, c) in toks.chunks(b).enumerate() {
        let last = (k * b + c.len() == toks.len()) as i32;
        unsafe {
            if c.len() == 1 {
                transformer_forward(c[0], p, last);
            } else {
                transformer_prefill(c.as_ptr(), c.len() as u64, p, last);
            }
        }
        p += c.len() as u64;
        crate::net::tick();
    }
    let lg = ctx(CTX_BUF_LOGITS) as *const f32;
    core::array::from_fn(|i| unsafe { *lg.add(LETTERS[i]) })
}

/// Judge one state. BSP only, between whole forward calls of the agent model (after a generation).
pub fn judge(state: &str) -> Option<Verdict> {
    if !ready() {
        return None;
    }
    let t0 = smp::rdtsc();
    let (n, l) = with_judge(|| {
        let n = tokens(state);
        (n, letters(&unsafe { &*core::ptr::addr_of!(TOKS) }[..n], unsafe { BATCHED }))
    });
    let p = probs(&l);
    Some(Verdict { p, good: p[0] + p[4], n_tok: n, us: smp::tsc_to_us(smp::rdtsc() - t0) })
}

/// The prompt's token ids (`/judge -v`, the parity check against the HF model).
pub fn token_ids(state: &str, o: &mut String) {
    if !ready() {
        return;
    }
    let n = with_judge(|| tokens(state));
    for (i, t) in unsafe { &*core::ptr::addr_of!(TOKS) }[..n].iter().enumerate() {
        let _ = write!(o, "{}{}", if i > 0 { "," } else { "" }, t);
    }
}

/// Boot: one short state per token and in prefill blocks; the letter logits must match bit for bit, else the
/// judge runs one token per pass (the prefill buffers are sized for the agent model, which is wider in every dim).
pub fn boot_check() {
    smp::park_phase(true);
    let st = "User request: list /tmp\nAgent tool calls, in order:\n1. ls(path=/tmp) -> (empty)";
    let (a, b, n, us) = with_judge(|| {
        let n = tokens(st);
        let t = &unsafe { &*core::ptr::addr_of!(TOKS) }[..n];
        let t0 = smp::rdtsc();
        let a = letters(t, true);
        let us = smp::tsc_to_us(smp::rdtsc() - t0);
        (a, letters(t, false), n, us)
    });
    smp::park_phase(false);
    let same = (0..5).all(|i| a[i].to_bits() == b[i].to_bits());
    unsafe { BATCHED = same };
    let p = probs(&b);
    klog!(b'I', "judge: boot check {} tok in {}.{:03} ms, P(done) {:.3}, batched prefill {}", n, us / 1000, us % 1000, p[0],
        if same { "= one token per pass (bit for bit)" } else { "differs, judge runs one token per pass" });
}

// ---- the verdict log: /proc/judge ----

const LOG_N: usize = 64;
static mut LOG: [Option<String>; LOG_N] = [const { None }; LOG_N];
static mut LOG_I: usize = 0;
static mut COUNT: [u64; 3] = [0; 3]; // judged done, judged not done, skipped

/// One line of /proc/judge (and the kernel log).
pub fn record(kind: usize, line: &str) {
    unsafe {
        COUNT[kind.min(2)] += 1;
        let i = LOG_I % LOG_N;
        (*core::ptr::addr_of_mut!(LOG))[i] = Some(String::from(line));
        LOG_I += 1;
    }
    crate::log::record(b'A', line);
}

/// /proc/judge: the switch, the model, the threshold, the counts and the last verdicts, oldest first.
pub fn proc(o: &mut String) {
    let c = unsafe { COUNT };
    let _ = writeln!(o, "judge: {}\nmodel: {}\nthreshold: {:.3} (P(done) + P(only asked or answered) below it = not done)",
        if unsafe { ON } { "on" } else { "off" }, if ready() { "decider-0.8b (T103 tune), Q8_0" } else { "not loaded" }, unsafe { THRESH });
    let _ = writeln!(o, "turns judged: {} done, {} not done; skipped: {}", c[0], c[1], c[2]);
    let n = unsafe { LOG_I };
    for k in n.saturating_sub(LOG_N)..n {
        if let Some(l) = &unsafe { &*core::ptr::addr_of!(LOG) }[k % LOG_N] {
            let _ = writeln!(o, "{}", l);
        }
    }
}

// ---- the T102 state of the turn (docs/spikes/goaljudge/states.py render, without the final answer line) ----

/// states.py clip: lines stripped and joined with " | ", cut at n characters plus " ...".
pub fn clip(s: &str, n: usize, o: &mut String) {
    let start = o.len();
    for l in s.lines().map(|l| l.trim()).filter(|l| !l.is_empty()) {
        if o.len() > start {
            o.push_str(" | ");
        }
        o.push_str(l);
    }
    if let Some((cut, _)) = o[start..].char_indices().nth(n) {
        o.truncate(start + cut);
        o.push_str(" ...");
    }
}

pub fn selftest() -> bool {
    let mut o = String::new();
    clip("  a \n\n b\n", 240, &mut o);
    let ok1 = o == "a | b";
    o.clear();
    clip("àèìòù", 3, &mut o);
    let ok2 = o == "àèì ...";
    let p = probs(&[1.0, 0.0, 0.0, 0.0, 0.0]);
    let ok3 = (p[0] - 0.3976).abs() < 1e-3 && (p.iter().sum::<f32>() - 1.0).abs() < 1e-5;
    ok1 && ok2 && ok3
}
