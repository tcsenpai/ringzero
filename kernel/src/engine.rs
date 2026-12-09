// FFI to the NASM engine: its entry points, the symbols it imports, and the M0 ABI self-test.
//
// ABI note: this target is soft-float, so Rust never passes f32/f64 in xmm registers. Engine
// entry points that take float args in xmm (rmsnorm_avx2 eps, sample_top_p temp/topp) need an
// asm shim before Rust can call them: sample_top_p_bits in engine/cpu.asm.

use crate::println;

unsafe extern "C" {
    pub fn enable_avx_fpu();
    fn silu_mul_avx2(gate_inout: *mut f32, up: *const f32, n: u64);
    pub fn argmax_f32(x: *const f32, n: u64) -> u64;
    pub fn model_init(base: *const u8, size: u64, max_seq_override: u64) -> i64;
    #[link_name = "transformer_forward"]
    fn transformer_forward_asm(token: u32, pos: u64, compute_logits: i32);
    /// M4.8 batched prefill (engine/prefill.asm): block buffers for up to max_b tokens (0 ok, <0 error)
    pub fn prefill_init(max_b: u64) -> i64;
    #[link_name = "transformer_prefill"]
    fn transformer_prefill_asm(toks: *const u32, n: u64, pos0: u64, compute_logits: i32);
    /// TSC spent in transformer_prefill / in its batched matmuls (the /prefill profile)
    pub static mut pf_tsc_all: u64;
    pub static mut pf_tsc_mm: u64;
    /// batched matmul kernel: 2 = AVX-512 VNNI, 1 = AVX-VNNI, 0 = AVX2 (all bit-identical to the per-token matmul)
    pub static mut bmm_vnni: u32;
    /// what prefill_init found: bit 0 AVX-VNNI, bit 1 AVX-512 VNNI (with the zmm state on in XCR0)
    pub static mut bmm_caps: u32;
    /// M4.8b: transformer_prefill(.., compute_logits = 2) writes the logits of rows pf_lg0..n-1 here
    pub static mut pf_lg_ptr: u64;
    pub static mut pf_lg_stride: u64;
    pub static mut pf_lg0: u64;
    /// M4.8a: 0, or a per-row stream table for transformer_prefill (multi.rs Row)
    pub static mut pf_ms: u64;
    pub fn tok_encode_bpe(text: *const u8, len: u64, out: *mut u32, max: u64) -> u64;
    pub fn tok_build_chat_prompt(prompt: *const u8, out: *mut u32, max: u64, raw: u64, think: u64) -> u64;
    pub fn tok_write_stdout(token: u64);
    /// cpu.asm shim: floats as raw bits (soft-float Rust cannot pass xmm args).
    pub fn sample_top_p_bits(logits: *const f32, probs: *mut f32, n: u64, rng: *mut u64, temp: u32, topp: u32) -> u64;
    /// the engine's whole model state (640 B, engine/constants.inc CTX_*); embed.rs swaps it between models
    pub static mut g_ctx: [u64; 80];
    /// global Q8_0 scale mode of matmul.asm (not in g_ctx): set again after every context swap
    pub fn matmul_set_fp16(is_fp16: u64);
    /// `w` bit 0 set = Q4_0 weights (matmul.asm M7): a Q8_0 buffer must be at least 2-byte aligned
    pub fn tp_matmul_q8_0(w: *const u8, x: *const f32, out: *mut f32, m: u64, k: u64);
    /// bytes per KV cache element: 2 (FP16, default build) or 4 (RINGZERO_KV=f32)
    pub static kv_elt_bytes: u64;
}

/// One token through the model. T170: runs with the decode thread count (smp::phase).
pub unsafe fn transformer_forward(token: u32, pos: u64, compute_logits: i32) {
    crate::smp::phase(crate::smp::DECODE);
    unsafe { transformer_forward_asm(token, pos, compute_logits) }
}

/// n prompt tokens (1..max_b) at pos0.. in one pass, state bit-identical to n transformer_forward calls.
/// T170: runs with the prefill thread count (smp::phase).
pub unsafe fn transformer_prefill(toks: *const u32, n: u64, pos0: u64, compute_logits: i32) {
    crate::smp::phase(crate::smp::PREFILL);
    unsafe { transformer_prefill_asm(toks, n, pos0, compute_logits) }
}

/// g_ctx field at byte offset `off` (engine/constants.inc CTX_*).
pub fn ctx(off: usize) -> u64 {
    unsafe { (core::ptr::addr_of!(g_ctx) as *const u64).add(off / 8).read_volatile() }
}

// ---- imports of transformer.asm / tokenizer.asm (sys_mmap_anon/sys_munmap live in mem.rs,
// tp_* in engine/smp.asm) ----

#[unsafe(no_mangle)]
extern "C" fn sys_write_all(_fd: u64, buf: *const u8, len: u64) -> i64 {
    let t0 = crate::smp::rdtsc();
    let b = unsafe { core::slice::from_raw_parts(buf, len as usize) };
    // BSP only (the engine prints from transformer_forward's caller), so plain statics are fine
    unsafe {
        if CAPTURE {
            (*core::ptr::addr_of_mut!(CAP)).push(b);
        }
        if !ECHO {
            return 0;
        }
    }
    crate::console::write_bytes(b);
    OUT_TSC.fetch_add(crate::smp::rdtsc() - t0, core::sync::atomic::Ordering::Relaxed);
    0
}

/// Model output capture (agent turns) and echo switch (off hides tool-call markup).
pub static mut CAPTURE: bool = false;
pub static mut ECHO: bool = true;
pub static mut CAP: crate::log::SBuf<16384> = crate::log::SBuf::new();

/// TSC cycles spent printing model output (serial + framebuffer).
pub static OUT_TSC: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

#[unsafe(no_mangle)]
extern "C" fn str_len(s: *const u8) -> u64 {
    let mut n = 0;
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n as u64
}

// ---- self-test ----

/// exp(x) in f64 without libm: Taylor series on x/1024, then square 10 times.
fn exp_ref(x: f64) -> f64 {
    let r = x / 1024.0;
    let (mut term, mut sum) = (1.0f64, 1.0f64);
    for k in 1..12 {
        term *= r / k as f64;
        sum += term;
    }
    for _ in 0..10 {
        sum *= sum;
    }
    sum
}

#[repr(C, align(32))]
struct Buf([f32; 64]);

/// Calls silu_mul_avx2 and argmax_f32 and checks them against Rust. Returns true on PASS.
pub fn selftest() -> bool {
    let mut gate = Buf([0.0; 64]);
    let mut up = Buf([0.0; 64]);
    for i in 0..64 {
        gate.0[i] = (i as f32 - 31.5) * 0.37; // -11.7 .. +11.7, both signs, past the exp knee
        up.0[i] = 1.0 + (i % 7) as f32 * 0.25;
    }
    let want: [f64; 64] = core::array::from_fn(|i| {
        let x = gate.0[i] as f64;
        x / (1.0 + exp_ref(-x)) * up.0[i] as f64
    });
    unsafe { silu_mul_avx2(gate.0.as_mut_ptr(), up.0.as_ptr(), 64) };

    let mut max_err = 0.0f64;
    for i in 0..64 {
        let err = (gate.0[i] as f64 - want[i]).abs() / (want[i].abs() + 1e-6);
        if err > max_err {
            max_err = err;
        }
    }
    let am = unsafe { argmax_f32(gate.0.as_ptr(), 64) } as usize;
    let am_ref = (0..64).fold(0, |b, i| if gate.0[i] > gate.0[b] { i } else { b });

    // fast_expf is ~2e-7 relative; 1e-5 leaves room for the divide and multiply.
    let silu_ok = max_err < 1e-5;
    println!(
        "engine: silu_mul_avx2 n=64 max_rel_err={}e-9 -> {}",
        (max_err * 1e9) as u64,
        if silu_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "engine: argmax_f32 = {} (rust {}) -> {}",
        am,
        am_ref,
        if am == am_ref { "PASS" } else { "FAIL" }
    );
    silu_ok && am == am_ref
}
