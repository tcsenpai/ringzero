; ringzero GPU blob: the upstream llm.asm NVIDIA GA10x bare-metal driver (gpu/upstream, MIT, alesha-pro/llm.asm
; commit 4329d9dd47dbe6484dba1863e0409ae3583f8409) assembled as one position-independent flat binary, with the
; few loader services it needs (console, 4 KiB frame allocator, PCI record) replaced by this shim.
; The kernel (kernel/src/gpu.rs) loads it in the identity-mapped arena (phys == virt: the GPU DMAs into its BSS),
; fills an RzEnv and calls the entry points listed in the header. Every entry point is SysV.
; bm_gpu_alloc and the bm_env setup of rz_engine come from upstream ga10x_qwen35.inc (MIT), adapted.

bits 64
default rel

%define QWEN35_ENGINE 1
%define GPU_TARGET_GA10X 1
%define GUEST 1
%define RINGZERO_GPU 1

; upstream loader.asm console macros
%macro say 1
    lea rdi,[rel %1]
    call puts
%endmacro
%macro field 2
    say %1
    mov rax,%2
    call hex
%endmacro

; constants data.inc refers to for the upstream UI and network tables (unused here)
%assign TH_N 0
%macro TH 1-*
%rep %0
%define %1 TH_N
%rotate 1
%endrep
%endmacro
TH TH_BG_CANVAS, TH_BG_PANEL, TH_BG_CHAT, TH_BG_BAR, TH_BG_PLOT, TH_BG_TRACK, TH_BORDER, TH_BORDER_FOCUS, TH_TEXT
TH TH_DIM, TH_MUTED, TH_GRID, TH_TEAL, TH_LIME, TH_AMBER, TH_RED, TH_VIOLET, TH_GREEN, TH_YOU_FG, TH_AI_FG
%define FAM_QWEN_CHATML 0
%define FAM_LLAMA3 1
%define FAM_GEMMA 2
%define FAM_DEEPSEEK 3
%define CF_FLAG_IM_TOKS 1
%define TCP_MAX_CONNS 32
%define TCP_RX_BUF_CAP 24576

; RzEnv (kernel/src/gpu.rs, same order)
%define RZ_BAR0      0
%define RZ_BAR1      8
%define RZ_BAR3      16
%define RZ_ECAM      24      ; identity-mapped config space of the GPU function (4 KiB)
%define RZ_BDF       32      ; segment << 16 | bus << 8 | devfn
%define RZ_ID        40      ; device << 16 | vendor
%define RZ_GSP       48      ; gsp_ga10x.bin, identity-mapped
%define RZ_GSP_LEN   56
%define RZ_POOL      64      ; [pool, pool_end): 4 KiB frames for the firmware copy, identity-mapped
%define RZ_POOL_END  72
%define RZ_PUTC      80      ; extern "C" fn(u8)
%define RZ_SYS       88      ; engine sysmem pool, identity-mapped
%define RZ_SYS_END   96
%define RZ_GGUF      104
%define RZ_GGUF_LEN  112
%define RZ_SAVED_RSP 120     ; address of bm_saved_rsp inside the engine (nm)

image:
    db 'RZGPU001'
    dd rz_init - image              ; +8   rz_init(env) -> 0 no GPU, 1 GSP + M2 smoke ok, 2 failed after probe
    dd rz_engine - image            ; +12  rz_engine(env) -> 1 engine up (llm ops filled), 0 failed
    dd rz_call - image              ; +16  rz_call(fn, a0, a1) -> rax; sets rz_failed if the engine bailed out
    dd rz_alloc - image             ; +20  rz_alloc(bytes, flags) -> gpu va (flags 2: sysmem, va == pa)
    dd rz_dma - image               ; +24  rz_dma(dst_va, src_va, bytes) -> 1 ok
    dd llm_ops_table - image        ; +28  8 engine function pointers (hal/llm_ops.inc)
    dd rz_failed - image            ; +32  byte
    dd mem_end - image              ; +36  bytes to reserve (image + BSS)
    dd vram_info - image            ; +40  vram base, limit, cur (3 qwords)

; ---- console: one byte at a time to the kernel (klog lines) ----

emit_serial_only:
emit:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rbp
    mov rbp,rsp
    and rsp,-16
    movzx edi,al
    mov rax,[rz_env]
    call [rax+RZ_PUTC]
    mov rsp,rbp
    pop rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

puts:
    push rdi
.loop:
    mov al,[rdi]
    inc rdi
    test al,al
    jz .done
    call emit
    jmp .loop
.done:
    pop rdi
    ret

nl:
    mov al,10
    jmp emit

hex:
    push rbx
    push rcx
    mov rbx,rax
    mov ecx,16
.digit:
    rol rbx,4
    mov eax,ebx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .emit
    add al,7
.emit:
    call emit
    loop .digit
    pop rcx
    pop rbx
    ret

print_dec:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    test rax,rax
    jnz .div
    dec rbx
    mov byte [rbx],'0'
    jmp .out
.div:
    test rax,rax
    jz .out
    xor edx,edx
    mov ecx,10
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div
.out:
    mov rdi,rbx
    call puts
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

; ---- 4 KiB frames from the kernel's pool (upstream walks the EFI memory map instead) ----
frame_alloc:
    mov rax,[alloc_next]
    lea rdx,[rax+4096]
    cmp rdx,[alloc_limit]
    ja .empty
    mov [alloc_next],rdx
    ret
.empty:
    xor eax,eax
    ret

rz_nop:
    xor eax,eax
    ret

; Upstream gpu_probe calls this after FWSEC, GSP boot and the M2 compute smoke test all passed.
ga102_run_qwen35:
    mov byte [rz_m2_ok],1
    ret

%macro SAVE 0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
%endmacro
%macro RESTORE 0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
%endmacro

; rz_init(rdi = RzEnv*) -> eax 0 no supported GPU, 1 GSP up + M2 PASS, 2 failed after the probe found the GPU
rz_init:
    SAVE
    cld
    mov [rz_env],rdi
    mov rbx,rdi
    mov rax,[rbx+RZ_POOL]
    mov [alloc_next],rax
    mov rax,[rbx+RZ_POOL_END]
    mov [alloc_limit],rax
    ; the one PCI record upstream's ECAM scan would have made (discovery.inc layout)
    lea rdi,[pci_list]
    mov eax,[rbx+RZ_BDF]
    mov [rdi],ax                        ; devfn, bus
    shr eax,16
    mov [rdi+2],ax                      ; segment
    mov eax,[rbx+RZ_ID]
    mov [rdi+4],eax
    mov rax,[rbx+RZ_BAR0]
    mov [rdi+8],rax
    mov rax,[rbx+RZ_BAR1]
    mov [rdi+16],rax
    mov rax,[rbx+RZ_BAR3]
    mov [rdi+32],rax
    mov [gpu_pci_record],rdi
    mov dword [pci_count],1
    mov rax,[rbx+RZ_ECAM]
    mov [gpu_ecam],rax
    mov rax,[rbx+RZ_GSP]
    mov [payloads+16],rax
    mov rax,[rbx+RZ_GSP_LEN]
    mov [payloads+24],rax
    mov byte [rz_m2_ok],0
    ; firmware sections (.fwimage, version, .fwsignature_ga10x), as upstream's loader does at file load
    mov rdi,[rbx+RZ_GSP]
    mov rsi,[rbx+RZ_GSP_LEN]
    lea rdx,[fw_ranges]
    call fw_sections
    test eax,eax
    jnz .fw_ok
    lea rdi,[k_rz_badfw]
    call puts
    mov eax,2
    jmp .out
.fw_ok:
    mov eax,[pci_list+4]
    call gpu_match_pci_id
    test rax,rax
    jz .out                             ; eax = 0: not in the table
    call gpu_probe
    movzx eax,byte [rz_m2_ok]
    test eax,eax
    jnz .vram
    mov eax,2
    jmp .out
.vram:
    mov rax,[m2_vram_base]
    mov [vram_info],rax
    mov rax,[m2_vram_limit]
    mov [vram_info+8],rax
    mov rax,[m2_vram_cur]
    mov [vram_info+16],rax
    mov eax,1
.out:
    RESTORE
    ret

; bm_gpu_alloc(rdi=size, rsi=flags) -> rax=gpu_va (0 on failure), upstream ga10x_qwen35.inc
;   flags & 2: identity-mapped coherent sysmem (VA == PA); else 256-byte bump in VRAM backed by 2 MiB pages
bm_gpu_alloc:
rz_alloc:
    push rbx
    push r12
    push r13
    push r14
    test esi,2
    jnz .alloc_sys
    lea r12,[rdi+255]
    and r12,-256
    test r12,r12
    jnz .vsz_ok
    mov r12d,256
.vsz_ok:
    mov rbx,[bm_vram_va_cur]
    lea r13,[rbx+r12]
    cmp r13,[bm_vram_va_mapped]
    jbe .vram_ok
    mov rax,r13
    sub rax,[bm_vram_va_mapped]
    add rax,0x1fffff
    shr rax,21
    mov r14,rax
    shl rax,21
    mov rcx,[m2_vram_cur]
    add rcx,rax
    cmp rcx,[m2_vram_limit]
    ja .oom
    mov rdi,[bm_vram_va_mapped]
    mov rsi,[m2_vram_cur]
    mov rdx,r14
    xor ecx,ecx
    xor r8d,r8d
    call m2_map_pages_2m
    test eax,eax
    jz .oom
    shl r14,21
    add [bm_vram_va_mapped],r14
    add [m2_vram_cur],r14
    call m2_tlb_invalidate
.vram_ok:
    mov [bm_vram_va_cur],r13
    mov rax,rbx
    jmp .out
.alloc_sys:
    lea r12,[rdi+4095]
    and r12,-4096
    test r12,r12
    jnz .ssz_ok
    mov r12d,4096
.ssz_ok:
    mov rbx,[bm_sys_cur]
    lea r13,[rbx+r12]
    cmp r13,[bm_sys_end]
    ja .oom
    mov rdi,rbx
    mov rcx,r12
    shr rcx,3
    xor eax,eax
    rep stosq
    sfence
    mov rdi,rbx
    mov rsi,rbx
    mov rdx,r12
    shr rdx,12
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .oom
    call m2_tlb_invalidate
    mov [bm_sys_cur],r13
    mov rax,rbx
    jmp .out
.oom:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

rz_dma:
    SAVE
    call m2_dma_copy
    RESTORE
    ret

; rz_engine(rdi = RzEnv*): the engine image is already at VA 0x400000 (the kernel maps and fills it).
; Builds upstream's bm_env, enters the engine; it parses the GGUF, uploads the weights, fills llm_ops_table and
; returns through ENV_OS_RUN (a no-op here). -> eax 1 if the ops table was filled.
rz_engine:
    SAVE
    mov [rz_env],rdi
    mov rbx,rdi
    mov rax,[rbx+RZ_SYS]
    mov [bm_sys_cur],rax
    mov rax,[rbx+RZ_SYS_END]
    mov [bm_sys_end],rax
    mov rax,0x0000002100000000
    mov [bm_vram_va_cur],rax
    mov [bm_vram_va_mapped],rax
    lea rdi,[q35_hud_metrics]
    xor eax,eax
    mov ecx,128/8
    rep stosq
    lea rdi,[llm_ops_table]
    mov ecx,8
    rep stosq
    lea r12,[q35_env]
    mov rdi,r12
    mov ecx,240/8
    rep stosq
    mov rax,[rbx+RZ_GGUF]
    mov [r12+0],rax
    mov rax,[rbx+RZ_GGUF_LEN]
    mov [r12+8],rax
    lea rax,[bm_gpu_alloc]
    mov [r12+16],rax
    lea rax,[m2_dma_copy]
    mov [r12+24],rax
    lea rax,[m2_submit_comp]
    mov [r12+32],rax
    lea rax,[m2_wait_u64]
    mov [r12+40],rax
    lea rax,[m2_fill_qmd_base]
    mov [r12+48],rax
    lea rax,[emit]
    mov [r12+56],rax
    mov [r12+64],rax
    lea rax,[rz_nop]
%assign o 72
%rep 6
    mov [r12+o],rax                     ; ui_enter, read_line, set_fg, reboot, poweroff, (timer port below)
%assign o o+8
%endrep
    mov qword [r12+112],0               ; ENV_TIMER_PORT (unused by the engine)
    mov [r12+120],rax                   ; tui_init
    mov [r12+128],rax                   ; tui_clear
    mov [r12+136],rax                   ; hud_refresh
    lea rcx,[q35_hud_metrics]
    mov [r12+144],rcx
    mov rcx,[m2_vram_limit]
    sub rcx,[m2_vram_cur]
    mov [r12+152],rcx                   ; ENV_VRAM_FREE
%assign o 160
%rep 6
    mov [r12+o],rax                     ; net poll, register, info, poll rx, announce, init: no network here
%assign o o+8
%endrep
    lea rcx,[llm_ops_table]
    mov [r12+208],rcx
    mov [r12+216],rax                   ; ENV_OS_RUN: return to us at once
    mov qword [r12+224],0               ; no PLE shard
    mov qword [r12+232],0
    mov rdi,r12
    mov eax,0x400000
    call rax
    mov rax,[m2_vram_cur]
    mov [vram_info+16],rax              ; VRAM in use after the weight upload
    xor eax,eax
    cmp qword [llm_ops_table+24],0      ; prefill filled in = the engine reached its ready point
    setne al
    RESTORE
    ret

; rz_call(rdi = fn, rsi = a0, rdx = a1) -> rax. Calls one engine op with bm_saved_rsp pointing here, so an engine
; `fatal` (which unwinds to bm_saved_rsp) lands back in our caller with rz_failed = 1 instead of in a dead frame.
rz_call:
    SAVE
    mov byte [rz_failed],1
    mov rax,[rz_env]
    mov rax,[rax+RZ_SAVED_RSP]
    mov [rax],rsp
    mov rax,rdi
    mov rdi,rsi
    mov rsi,rdx
    call rax
    mov byte [rz_failed],0
    RESTORE
    ret

k_rz_badfw: db 'rz: gsp firmware: no .fwimage / version / .fwsignature_ga10x section', 10, 0

%include "hal/gpu_ops.inc"
%include "drivers/nvidia_ga10x/r610_rpc.asm"
%include "drivers/nvidia_ga10x/radix3.asm"
%include "drivers/nvidia_ga10x/vbios_fwsec.asm"
%include "drivers/nvidia_ga10x/gmmu_v2.asm"
%include "drivers/nvidia_ga10x/ga10x_probe.inc"
%include "drivers/nvidia_ga10x/ga10x_m1.inc"
%include "drivers/nvidia_ga10x/ga10x_m2.inc"
%include "crc32.inc"
align 8, db 0
%include "data.inc"
%include "ga102_blobs.inc"
align 512, db 0
data_end:
absolute data_end
%imacro reserve_align 1
    resb (-($-image)) & (%1-1)
%endmacro
reserve_align 4096
%include "state.inc"
rz_env:     resq 1
rz_m2_ok:   resb 1
rz_failed:  resb 1
alignb 8
vram_info:  resq 3
reserve_align 4096
mem_end:
