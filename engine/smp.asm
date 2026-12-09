; smp.asm: SMP thread-pool dispatch for the engine (tp_matmul_q8_0, tp_gqa_attn, tp_deltanet) and the
; AP worker loop. Adapted from llm.asm by Alexey Fateev (alesha-pro), https://github.com/alesha-pro/llm.asm (MIT); taken via our fork github.com/tcsenpai/llm.asm, branch qwen35-kernel, commit 1c73255 (adds Qwen3.5)
; (02-baremetal-os/smp.asm, MIT). Changes from upstream:
;   - AP bring-up (MADT, trampoline, INIT-SIPI-SIPI) is gone: Limine MP starts the APs and jumps to
;     ap_limine_entry with the limine_mp_info pointer in rdi (tid in its extra_argument, +24).
;   - parking: an idle worker spins for tp_park_tsc TSC cycles, then (if tp_park_enable) sleeps in
;     hlt. The dispatcher sends one broadcast IPI (x2APIC, vector WAKE_VECTOR) when tp_n_parked != 0.
;   - tp_shutdown removed (nothing calls it in the Rust kernel).
;   - M4.8: tp_matmul_q8_0_batch (job kind tp_K = 2): one weight pass for a block of prompt tokens.
;   - M7: the batch job gets the worker tid (its Q4_0 row buffer); Q4_0 weights need nothing else here
;     (matmul_q8_0_range dispatches on the weight pointer's tag bit).
;   - T170: a worker with tid >= tp_n_threads (excluded by the per-phase thread count) sleeps in hlt when
;     tp_excl_park is set, without counting in tp_n_parked, so jobs never send it a wake IPI. Before the BSP
;     raises tp_n_threads it clears the worker's resync word (dword +4 of its tp_done_arr line); the worker
;     adopts the current tp_gen and sets the word to 1, and the BSP waits for that before the next job, so a
;     worker that slept through jobs never latches a stale generation (smp.rs set_threads).
;   - T171: job kind tp_K = 3 (tp_run): calls the function in tp_W as f(ctx = tp_x, lo, hi, tid) on each chunk
;     [lo, hi) of [0, tp_M). The function runs on the APs: no heap, no locks, 64 KiB stack, and it writes only
;     the outputs of its own range, so the result does not depend on the split (smp.rs run).
; The partitioning and the job protocol (tp_gen / tp_done_arr) are unchanged, so results stay
; bit-identical across core counts.

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%define OS_MAX_CPUS     64
%define AP_STACK_SIZE   65536
%define WAKE_VECTOR     0xF0
%define X2APIC_ICR      0x830
%define X2APIC_EOI      0x80B

extern enable_avx_fpu
extern ap_init                          ; Rust: void ap_init(u64 tid) (lidt + LAPIC enable)
extern matmul_q8_0_range
%if FAST_Q8
extern quantize_x_q8_0
extern matmul_q8_0_batch_range
extern quantize_batch_q8_0
extern bmm_w
extern bmm_out
extern bmm_k
extern bmm_b
extern gqa_attn_range
%ifdef QWEN35
extern deltanet_heads_range
%endif
%endif

; E9 (upstream llm.asm #153): rows / heads are claimed in chunks from a shared counter (lock xadd on tp_next)
; instead of one static slice per thread, so a core slowed by the host takes fewer chunks instead of holding up
; the barrier. Rows and heads are independent: results do not depend on the split.
%define TP_CHUNK_BYTES 262144           ; max weight bytes of one chunk (stays in L2 while the batched kernel walks its tokens)
; TP_CHUNKS (rbx = n_threads, tp_M and tp_K set): tp_chunk = ceil(M / (4 n)), capped at TP_CHUNK_BYTES of weight rows
; for matmul jobs (tp_K = K > 2, or 2 = batched with its K in bmm_k), at least 1; tp_next = 0. Clobbers rax, rcx, rdx.
%macro TP_CHUNKS 0
    mov     rax, [rel tp_M]
    lea     rcx, [rbx*4]
    add     rax, rcx
    dec     rax
    xor     edx, edx
    div     rcx
    mov     rcx, [rel tp_K]
    cmp     rcx, 2
    jb      %%nocap                     ; 0 attention, 1 DeltaNet heads: no weight rows
    cmp     rcx, 3
    je      %%nocap                     ; 3 function job (T171): no weight rows
%if FAST_Q8
    jne     %%k
    mov     rcx, [rel bmm_k]
%%k:
%endif
    push    rax
    mov     eax, TP_CHUNK_BYTES
    xor     edx, edx
    div     rcx                         ; rows of K bytes in TP_CHUNK_BYTES
    mov     rcx, rax
    pop     rax
    cmp     rax, rcx
    cmova   rax, rcx
%%nocap:
%if FAST_Q8 == 0
    add     rax, 3
    and     rax, -4
%endif
    mov     ecx, 1
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     [rel tp_chunk], rax
    mov     qword [rel tp_next], 0
%endmacro

section .text

global ap_limine_entry
global tp_matmul_q8_0
global tp_run
%if FAST_Q8
global tp_gqa_attn
global tp_matmul_q8_0_batch
%ifdef QWEN35
global tp_deltanet
%endif
%endif
global lapic_eoi_isr
global tp_n_threads
global tp_n_online
global tp_n_parked
global tp_park_enable
global tp_park_tsc
global tp_wakeups
global tp_excl_park
global tp_n_excl
global tp_done_arr

; ----------------------------------------------------------------------------
; AP entry from Limine MP: rdi = struct limine_mp_info * (extra_argument = tid at +24).
; ----------------------------------------------------------------------------
ap_limine_entry:
    cli
    mov     r12, [rdi + 24]             ; r12 = my worker tid (1..)
    cmp     r12, OS_MAX_CPUS
    jae     ap_halt

    ; private 64 KiB stack: slot tid-1, top = ap_stacks + tid * AP_STACK_SIZE (16B aligned)
    mov     rax, r12
    shl     rax, 16
    lea     rsp, [rel ap_stacks]
    add     rsp, rax

    mov     rdi, r12
    call    ap_init
    call    enable_avx_fpu
    lea     rax, [rel tp_done_arr]      ; T170: resync word 1 = in sync (only the BSP clears it)
    mov     rcx, r12
    shl     rcx, 6
    mov     dword [rax + rcx + 4], 1
    lock inc dword [rel tp_n_online]

    mov     r13d, [rel tp_gen]          ; my_gen
.worker_wait:
    call    .resync_check
    ; T170: excluded worker: sleep until an IPI (the BSP raising tp_n_threads, or any other wake)
    cmp     r12, [rel tp_n_threads]
    jb      .active
    cmp     dword [rel tp_excl_park], 0
    je      .active
    lock inc dword [rel tp_n_excl]      ; T173: excluded workers asleep now (read by the GPU decode stats)
    sti
    hlt
    cli
    lock dec dword [rel tp_n_excl]
    jmp     .worker_wait
.active:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rax, [rel tp_park_tsc]
    mov     rbx, rax                    ; rbx = park deadline (TSC)
.spin:
    call    .resync_check
    ; F23: excluded while spinning (the BSP lowered tp_n_threads, e.g. for a GPU turn, which runs no job that
    ; would send this worker through .job_done): go sleep now instead of spinning until the next job
    cmp     r12, [rel tp_n_threads]
    jae     .worker_wait
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, rbx
    jb      .spin
    cmp     dword [rel tp_park_enable], 0
    je      .spin
    ; park: announce, re-check (pairs with the dispatcher's lock xadd tp_gen + load tp_n_parked)
    lock inc dword [rel tp_n_parked]
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .unpark
    sti                                 ; sti;hlt has no interrupt window in between
    hlt
    cli
.unpark:
    lock dec dword [rel tp_n_parked]
    jmp     .worker_wait

.got_job:
    mov     r13d, eax                   ; latch new generation

    ; Only participate if tid < tp_n_threads
    mov     r8, [rel tp_n_threads]
    cmp     r12, r8
    jae     .job_done

    ; dynamic chunks [r0, r1) from the shared tp_next counter
.grab:
    mov     r14, [rel tp_chunk]
    lock xadd [rel tp_next], r14        ; r0
    mov     rcx, [rel tp_M]
    cmp     r14, rcx
    jae     .job_done
    mov     r15, r14
    add     r15, [rel tp_chunk]
    cmp     r15, rcx
    jbe     .run_slice
    mov     r15, rcx                    ; r1 = min(r0 + chunk, M)

.run_slice:
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
%if FAST_Q8
    test    rcx, rcx
    jz      .run_attn
%ifdef QWEN35
    cmp     rcx, 1
    je      .run_dn
%endif
    cmp     rcx, 2
    je      .run_bmm
%endif
    cmp     rcx, 3
    je      .run_fn
    mov     r8,  r14                    ; r0
    mov     r9,  r15                    ; r1
    call    matmul_q8_0_range
    jmp     .grab
%if FAST_Q8
.run_attn:
    mov     rcx, r14                    ; h0
    mov     r8,  r15                    ; h1
    call    gqa_attn_range
    jmp     .grab
%ifdef QWEN35
.run_dn:                                ; K == 1: Gated-DeltaNet head job
    mov     rdi, r14                    ; h0
    mov     rsi, r15                    ; h1
    call    deltanet_heads_range
    jmp     .grab
%endif
.run_bmm:                               ; K == 2: batched prefill matmul (params in bmm_*)
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, r12                    ; tid (M7: Q4_0 row buffer)
    call    matmul_q8_0_batch_range
    jmp     .grab
%endif

.run_fn:                                ; K == 3 (T171): f(ctx, lo, hi, tid)
    mov     rax, rdi
    mov     rdi, rsi
    mov     rsi, r14
    mov     rdx, r15
    mov     rcx, r12
    call    rax
    jmp     .grab

.job_done:
    ; Lock-free TSO release store to this core's private 64B cache line
    lea     rax, [rel tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6                      ; tid * 64
    mov     [rax + rcx], r13d
    jmp     .worker_wait

; T170: resync word 0 = the BSP asks this worker to adopt the current generation (no job is in flight then).
; Clobbers rax, rcx.
.resync_check:
    lea     rax, [rel tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6
    cmp     dword [rax + rcx + 4], 0
    jne     .resync_ret
    mov     r13d, [rel tp_gen]
    mov     dword [rax + rcx + 4], 1
.resync_ret:
    ret

ap_halt:
    cli
    hlt
    jmp     ap_halt

; ----------------------------------------------------------------------------
; EOI-only handler for the wake IPI and the BSP idle timer (x2APIC). Touches rax/rcx/rdx only.
; ----------------------------------------------------------------------------
lapic_eoi_isr:
    push    rax
    push    rcx
    push    rdx
    mov     ecx, X2APIC_EOI
    xor     eax, eax
    xor     edx, edx
    wrmsr
    pop     rdx
    pop     rcx
    pop     rax
    iretq

; ----------------------------------------------------------------------------
; void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
; Exact same ABI and 4-row-aligned partitioning as Phase 1 src/threads.asm!
; ----------------------------------------------------------------------------
tp_matmul_q8_0:
%if FAST_Q8
    ; Quantize input vector x[0..K-1] to Q8_0 ONCE before waking AP cores
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    mov     rdi, rsi                    ; x
    mov     rsi, r8                     ; K
    call    quantize_x_q8_0
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
%endif
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .single_thread

    push    rbx
    push    r12
    sub     rsp, 8                      ; 16B aligned
    mov     rbx, rax                    ; n_threads

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     [rel tp_K], r8
    TP_CHUNKS

    ; Full memory barrier + broadcast new generation to all spinning APs
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d                        ; r12d = new_gen

.run_bsp_slice:
    ; Wake parked workers (one broadcast IPI). The lock xadd above orders this load.
    cmp     dword [rel tp_n_parked], 0
    je      .no_wake
    mov     ecx, X2APIC_ICR
    mov     eax, 0x000C0000 | WAKE_VECTOR ; all-excluding-self, fixed, edge
    xor     edx, edx
    wrmsr
    inc     qword [rel tp_wakeups]
.no_wake:
    ; the BSP takes chunks like the APs (tid 0)
.bsp_grab:
    mov     r8, [rel tp_chunk]
    lock xadd [rel tp_next], r8         ; r0
    mov     r9, [rel tp_M]
    cmp     r8, r9
    jae     .wait_workers
    mov     rax, r8
    add     rax, [rel tp_chunk]
    cmp     rax, r9
    cmovb   r9, rax                     ; r1 = min(r0 + chunk, M)

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
%if FAST_Q8
    test    rcx, rcx
    jz      .bsp_attn
%ifdef QWEN35
    cmp     rcx, 1
    je      .bsp_dn
%endif
    cmp     rcx, 2
    je      .bsp_bmm
%endif
    cmp     rcx, 3
    je      .bsp_fn
    call    matmul_q8_0_range           ; r8 = r0, r9 = r1
    jmp     .bsp_grab
.bsp_fn:                                ; T171: f(ctx, lo, hi, tid 0)
    mov     rax, rdi
    mov     rdi, rsi
    mov     rsi, r8
    mov     rdx, r9
    xor     ecx, ecx
    call    rax
    jmp     .bsp_grab
%if FAST_Q8
.bsp_attn:
    mov     rcx, r8                     ; h0
    mov     r8,  r9                     ; h1
    call    gqa_attn_range
    jmp     .bsp_grab
%ifdef QWEN35
.bsp_dn:
    mov     rdi, r8                     ; h0
    mov     rsi, r9                     ; h1
    call    deltanet_heads_range
    jmp     .bsp_grab
%endif
.bsp_bmm:
    mov     rdi, r8                     ; r0
    mov     rsi, r9                     ; r1
    xor     edx, edx                    ; tid 0
    call    matmul_q8_0_batch_range
    jmp     .bsp_grab
%endif

.wait_workers:
    ; Spin-wait for each worker tid = 1 .. n_threads - 1
    lea     rdi, [rel tp_done_arr]
    mov     rcx, 1
.wait_tid:
    cmp     rcx, rbx
    jae     .all_done
    mov     rdx, rcx
    shl     rdx, 6
.spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .next_tid
    pause
    jmp     .spin_tid
.next_tid:
    inc     rcx
    jmp     .wait_tid

.all_done:
    lfence
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

.single_thread:
    mov     r9,  rcx                    ; r1 = M
    mov     rcx, r8                     ; K
    xor     r8d, r8d                    ; r0 = 0
    jmp     matmul_q8_0_range

; ----------------------------------------------------------------------------
; T171: void tp_run(void (*f)(uint64 ctx, uint64 lo, uint64 hi, uint64 tid), uint64 ctx, uint64 n)
; Job kind tp_K = 3: f over chunks of [0, n) on every thread in use (single thread: one call f(ctx, 0, n, 0)).
; ----------------------------------------------------------------------------
tp_run:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .fn_single
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax
    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_M], rdx
    mov     qword [rel tp_K], 3
    TP_CHUNKS
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d
    jmp     tp_matmul_q8_0.run_bsp_slice
.fn_single:
    mov     rax, rdi
    mov     rdi, rsi                    ; ctx
    xor     esi, esi                    ; lo = 0, hi = n (rdx)
    xor     ecx, ecx                    ; tid 0
    jmp     rax

%if FAST_Q8
; ----------------------------------------------------------------------------
; void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                  uint64 n_heads)
; Dispatches GQA attention across SMP AP cores (tp_K = 0 signals attn job).
; ----------------------------------------------------------------------------
tp_gqa_attn:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .attn_single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     qword [rel tp_K], 0
    TP_CHUNKS

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d
    jmp     tp_matmul_q8_0.run_bsp_slice

.attn_single:
    mov     r8, rcx                     ; h1 = n_heads
    xor     ecx, ecx                    ; h0 = 0
    jmp     gqa_attn_range

; ----------------------------------------------------------------------------
; ringzero (M4.8): void tp_matmul_q8_0_batch(const void *W, const float *x, float *out, uint64 M, uint64 K, uint64 B)
; B rows of x (stride bmm_xstride bytes, set by the caller) -> B rows of out (stride bmm_ostride).
; Quantizes every row once (same bytes as tp_matmul_q8_0), then one SMP job over the M weight rows.
; ----------------------------------------------------------------------------
tp_matmul_q8_0_batch:
    mov     [rel bmm_w], rdi
    mov     [rel bmm_out], rdx
    mov     [rel bmm_k], r8
    mov     [rel bmm_b], r9
    push    rcx
    mov     rdi, rsi
    call    quantize_batch_q8_0         ; 1 push + ret = 16 -> aligned
    pop     rcx
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .bmm_single
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax
    mov     [rel tp_M], rcx
    mov     qword [rel tp_K], 2
    TP_CHUNKS
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d
    jmp     tp_matmul_q8_0.run_bsp_slice
.bmm_single:
    xor     edi, edi
    mov     rsi, rcx
    xor     edx, edx
    jmp     matmul_q8_0_batch_range
%ifdef QWEN35

; ----------------------------------------------------------------------------
; void tp_deltanet(uint64 n_heads)   job kind tp_K = 1; params are in transformer.asm g_dn_job
; ----------------------------------------------------------------------------
tp_deltanet:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .dn_single
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax
    mov     [rel tp_M], rdi
    mov     qword [rel tp_K], 1
    TP_CHUNKS
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d
    jmp     tp_matmul_q8_0.run_bsp_slice
.dn_single:
    mov     rsi, rdi                    ; h1 = n_heads
    xor     edi, edi                    ; h0 = 0
    jmp     deltanet_heads_range
%endif
%endif

; ============================================================================
; Thread-pool state (.bss)
; ============================================================================
section .bss
alignb 64
tp_gen:            resd 1
tp_pad0:           resd 1
tp_n_threads:      resq 1
tp_W:              resq 1
tp_x:              resq 1
tp_out:            resq 1
tp_M:              resq 1
tp_K:              resq 1
tp_chunk:          resq 1

alignb 64
tp_next:           resq 1               ; next unclaimed row / head (own cache line)

alignb 64
tp_n_parked:       resd 1               ; own line: written by parking workers
tp_n_excl:         resd 1               ; T173: excluded workers in hlt (same line: both are sleep counters)
alignb 64
tp_park_enable:    resd 1               ; read-mostly (Rust writes between requests)
tp_n_online:       resd 1
tp_excl_park:      resd 1               ; T170: excluded workers hlt (Rust)
tp_park_tsc:       resq 1
alignb 64
tp_wakeups:        resq 1               ; BSP-only counter, kept off the workers' lines

alignb 64
tp_done_arr:       resb OS_MAX_CPUS * 64

alignb 64
ap_stacks:         resb OS_MAX_CPUS * AP_STACK_SIZE
