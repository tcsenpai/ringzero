// T190: SHA-256 for the .cwasm pins (wt.rs), with the CPU's SHA extensions. The sha2 crate picks its SHA-NI backend
// through cpufeatures, which answers false for every SIMD feature on target_os = "none", and LLVM cannot lower SSE
// intrinsics on this soft-float target at all, so in the kernel sha2 always ran its portable code (about 390 MB/s:
// 150 ms for coreutils' 57 MB .cwasm). sha256_ni_blocks below is the same loop as sha2 0.10.9's x86 backend
// (src/sha256/x86.rs, MIT OR Apache-2.0, RustCrypto), written in assembly; it uses xmm0-xmm11, which no Rust code of
// the kernel holds (soft-float) and the timer interrupt does not touch. Without SHA extensions: sha2's compress256.
// selftest() checks both paths against sha2's Sha256 at boot.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];
const H0: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

#[repr(C, align(16))]
struct Consts {
    k: [u32; 64],
    mask: [u8; 16], // pshufb: each 32-bit word big-endian
}

#[unsafe(no_mangle)]
static SHA256_NI_CONSTS: Consts = Consts { k: K, mask: [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12] };

// xmm1 abef, xmm2 cdgh, xmm3-xmm7 the message schedule (rotating), xmm8 scratch, xmm9 the mask, xmm10/11 the saved
// state; xmm0 the implicit operand of sha256rnds2
core::arch::global_asm!(
    ".macro RND4 w, koff",
    "movdqa xmm0, \\w",
    "paddd xmm0, [rip + SHA256_NI_CONSTS + \\koff]",
    "sha256rnds2 xmm2, xmm1, xmm0",
    "pshufd xmm0, xmm0, 0x0E",
    "sha256rnds2 xmm1, xmm2, xmm0",
    ".endm",
    ".macro SCHED a, b, c, d, e",
    "movdqa \\e, \\a",
    "sha256msg1 \\e, \\b",
    "movdqa xmm8, \\d",
    "palignr xmm8, \\c, 4",
    "paddd \\e, xmm8",
    "sha256msg2 \\e, \\d",
    ".endm",
    ".global sha256_ni_blocks",
    "sha256_ni_blocks:",
    "test rdx, rdx",
    "jz 9f",
    "movdqu xmm1, [rdi]",
    "movdqu xmm2, [rdi + 16]",
    "pshufd xmm1, xmm1, 0xB1",
    "pshufd xmm2, xmm2, 0x1B",
    "movdqa xmm8, xmm1",
    "palignr xmm1, xmm2, 8",
    "pblendw xmm2, xmm8, 0xF0",
    "movdqa xmm9, [rip + SHA256_NI_CONSTS + 256]",
    "2:",
    "movdqa xmm10, xmm1",
    "movdqa xmm11, xmm2",
    "movdqu xmm3, [rsi]",
    "pshufb xmm3, xmm9",
    "movdqu xmm4, [rsi + 16]",
    "pshufb xmm4, xmm9",
    "movdqu xmm5, [rsi + 32]",
    "pshufb xmm5, xmm9",
    "movdqu xmm6, [rsi + 48]",
    "pshufb xmm6, xmm9",
    "RND4 xmm3, 0",
    "RND4 xmm4, 16",
    "RND4 xmm5, 32",
    "RND4 xmm6, 48",
    "SCHED xmm3, xmm4, xmm5, xmm6, xmm7",
    "RND4 xmm7, 64",
    "SCHED xmm4, xmm5, xmm6, xmm7, xmm3",
    "RND4 xmm3, 80",
    "SCHED xmm5, xmm6, xmm7, xmm3, xmm4",
    "RND4 xmm4, 96",
    "SCHED xmm6, xmm7, xmm3, xmm4, xmm5",
    "RND4 xmm5, 112",
    "SCHED xmm7, xmm3, xmm4, xmm5, xmm6",
    "RND4 xmm6, 128",
    "SCHED xmm3, xmm4, xmm5, xmm6, xmm7",
    "RND4 xmm7, 144",
    "SCHED xmm4, xmm5, xmm6, xmm7, xmm3",
    "RND4 xmm3, 160",
    "SCHED xmm5, xmm6, xmm7, xmm3, xmm4",
    "RND4 xmm4, 176",
    "SCHED xmm6, xmm7, xmm3, xmm4, xmm5",
    "RND4 xmm5, 192",
    "SCHED xmm7, xmm3, xmm4, xmm5, xmm6",
    "RND4 xmm6, 208",
    "SCHED xmm3, xmm4, xmm5, xmm6, xmm7",
    "RND4 xmm7, 224",
    "SCHED xmm4, xmm5, xmm6, xmm7, xmm3",
    "RND4 xmm3, 240",
    "paddd xmm1, xmm10",
    "paddd xmm2, xmm11",
    "add rsi, 64",
    "dec rdx",
    "jnz 2b",
    "pshufd xmm1, xmm1, 0x1B",
    "pshufd xmm2, xmm2, 0xB1",
    "movdqa xmm8, xmm1",
    "pblendw xmm8, xmm2, 0xF0",
    "palignr xmm2, xmm1, 8",
    "movdqu [rdi], xmm8",
    "movdqu [rdi + 16], xmm2",
    "9:",
    "ret",
    ".purgem RND4",
    ".purgem SCHED",
);

unsafe extern "C" {
    fn sha256_ni_blocks(state: *mut u32, blocks: *const u8, n: usize);
}

/// SHA extensions (CPUID 7.EBX bit 29) and SSE4.1/SSSE3.
pub fn has_ni() -> bool {
    static NI: spin::Once<bool> = spin::Once::new();
    *NI.call_once(|| {
        let c = raw_cpuid::CpuId::new();
        c.get_extended_feature_info().is_some_and(|f| f.has_sha()) && c.get_feature_info().is_some_and(|f| f.has_sse41() && f.has_ssse3())
    })
}

fn compress(st: &mut [u32; 8], blocks: &[[u8; 64]], ni: bool) {
    if ni {
        unsafe { sha256_ni_blocks(st.as_mut_ptr(), blocks.as_ptr() as *const u8, blocks.len()) }
    } else {
        sha2::compress256(st, unsafe { &*(blocks as *const [[u8; 64]] as *const [sha2::digest::generic_array::GenericArray<u8, sha2::digest::consts::U64>]) });
    }
}

/// Incremental SHA-256.
pub struct Sha256 {
    st: [u32; 8],
    tail: [u8; 64],
    n: usize,
    total: u64,
    ni: bool,
}

impl Sha256 {
    pub fn new() -> Sha256 {
        Sha256 { st: H0, tail: [0; 64], n: 0, total: 0, ni: has_ni() }
    }

    fn with(ni: bool) -> Sha256 {
        Sha256 { ni, ..Sha256::new() }
    }

    pub fn update(&mut self, mut d: &[u8]) {
        self.total += d.len() as u64;
        if self.n > 0 {
            let k = (64 - self.n).min(d.len());
            self.tail[self.n..self.n + k].copy_from_slice(&d[..k]);
            self.n += k;
            d = &d[k..];
            if self.n < 64 {
                return;
            }
            let t = self.tail;
            compress(&mut self.st, &[t], self.ni);
            self.n = 0;
        }
        let full = d.len() / 64;
        let blocks = unsafe { core::slice::from_raw_parts(d.as_ptr() as *const [u8; 64], full) };
        compress(&mut self.st, blocks, self.ni);
        let rest = &d[full * 64..];
        self.tail[..rest.len()].copy_from_slice(rest);
        self.n = rest.len();
    }

    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.total * 8;
        let mut pad = [0u8; 128];
        pad[0] = 0x80;
        let k = if self.n < 56 { 56 - self.n } else { 120 - self.n };
        pad[k..k + 8].copy_from_slice(&bits.to_be_bytes());
        let total = self.total;
        self.update(&pad[..k + 8]);
        self.total = total;
        let mut out = [0u8; 32];
        for (o, w) in out.chunks_mut(4).zip(self.st) {
            o.copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}

pub fn digest(d: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(d);
    h.finish()
}

/// Boot check: the SHA-NI path (when the CPU has it) and the portable one agree with sha2's Sha256 on lengths
/// around the block and padding edges, fed whole and in odd pieces.
pub fn selftest() -> bool {
    use sha2::Digest;
    let data: alloc::vec::Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
    [0usize, 3, 55, 56, 63, 64, 65, 119, 120, 128, 1000].iter().all(|&n| {
        let want: [u8; 32] = sha2::Sha256::digest(&data[..n]).into();
        [false, has_ni()].iter().all(|&ni| {
            let mut h = Sha256::with(ni);
            data[..n].chunks(37).for_each(|c| h.update(c));
            h.finish() == want
        })
    })
}
