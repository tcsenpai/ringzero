; enable_avx_fpu: copied from llm.asm by Alexey Fateev (alesha-pro), https://github.com/alesha-pro/llm.asm (MIT); taken via our fork github.com/tcsenpai/llm.asm, branch qwen35-kernel, commit 1c73255 (adds Qwen3.5)
; (02-baremetal-os/boot.asm). Must run on EVERY core before it executes engine code.
; Clears CR0.EM, sets CR0.MP, sets CR4.OSFXSR|OSXMMEXCPT|OSXSAVE, sets XCR0 |= 7 (x87|SSE|AVX),
; ringzero: and |= 0xE0 (opmask|ZMM_Hi256|Hi16_ZMM, AVX-512 state) when CPUID.(0Dh,0):EAX supports all three,
; so XCR0 is 0x7 or 0xE7 on every core (the AVX-512 VNNI batch kernel checks it). Nothing in ringzero saves or
; restores vector state (no xsave/fxsave: exceptions halt, the IPI/timer ISRs only EOI), so the bigger state
; costs nothing. Then fninit and MXCSR = 0x1F80 (round-to-nearest-even, all exceptions masked).

bits 64
default rel

section .text
global enable_avx_fpu

enable_avx_fpu:
    mov     rax, cr0
    and     ax, 0xFFFB                  ; clear CR0.EM (bit 2)
    or      ax, 0x0002                  ; set CR0.MP (bit 1)
    mov     cr0, rax

    mov     rax, cr4
    or      eax, (1 << 9) | (1 << 10) | (1 << 18) ; OSFXSR | OSXMMEXCPT | OSXSAVE
    mov     cr4, rax

    push    rbx                         ; cpuid clobbers it (callee-saved)
    mov     eax, 0x0D                   ; XSAVE leaf, sub-leaf 0: EAX = the XCR0 bits this CPU supports
    xor     ecx, ecx
    cpuid
    and     eax, 0xE0                   ; opmask (5) | ZMM_Hi256 (6) | Hi16_ZMM (7): AVX-512 state
    cmp     eax, 0xE0
    je      .zmm
    xor     eax, eax                    ; not all three: leave AVX-512 off
.zmm:
    mov     r8d, eax
    xor     ecx, ecx                    ; XCR0
    xgetbv
    or      eax, 7                      ; x87 (bit 0) | SSE (bit 1) | AVX (bit 2)
    or      eax, r8d                    ; ringzero: | 0xE0 when supported (upstream llm.asm #137's AVX-512 VNNI kernel)
    xsetbv
    pop     rbx

    fninit
    ldmxcsr [rel default_mxcsr]
    ret

; ----------------------------------------------------------------------------
; Float-argument shims for the soft-float Rust kernel: floats travel as raw u32 bits in GPRs.
; u64 sample_top_p_bits(float *logits, float *probs, u64 n, u64 *rng, u32 temp_bits, u32 topp_bits)
;   -> sample_top_p(logits, probs, n, xmm0 = temp, xmm1 = topp, rcx = rng)
; ----------------------------------------------------------------------------
global sample_top_p_bits
extern sample_top_p
sample_top_p_bits:
    vmovd   xmm0, r8d
    vmovd   xmm1, r9d
    jmp     sample_top_p

section .rodata
align 4
default_mxcsr: dd 0x1F80
