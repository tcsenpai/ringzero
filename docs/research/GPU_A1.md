# GPU A1 (T166): upstream llm.asm GA10x engine inside ringzero

Status: stages 1-3 pass on an RTX 3080 Laptop (GA104M) in a q35 + OVMF guest (2026-12-08).

## What it is

A build-time option, `make iso GPU=1`, that adds an NVIDIA Ampere (GA10x, SM86) engine to the kernel. The
default build (GPU unset) does not compile any of it: the Cargo feature `gpu` is off and every hook in
`main.rs`, `procfs.rs`, `mem.rs` and `llm.rs` is behind `#[cfg(feature = "gpu")]`.

Upstream: alesha-pro/llm.asm (MIT), commit 4329d9dd47dbe6484dba1863e0409ae3583f8409, vendored in `gpu/upstream/`
with its license. Local changes to upstream files:

- `baremetal/drivers/nvidia_ga10x/pci_ids.inc`: one row for 10de:249c (RTX 3080 Laptop, GA104M).
- `baremetal/drivers/nvidia_ga10x/ga10x_m1.inc`: gspFwHeapSize aligned down to 1 MiB, as R610 does (upstream
  90735c7, backported).
- `baremetal/data.inc`, `baremetal/state.inc`: the includes of the upstream UI, network, OS shell and the embedded
  engine image are skipped when `RINGZERO_GPU` is defined.

Everything else in `gpu/upstream/` is byte-for-byte upstream.

## Layout

| Piece | What | Where it runs |
|---|---|---|
| `gpu/rz_gpu.asm` | shim + upstream driver (`ga10x_probe/m1/m2`, `r610_rpc`, `radix3`, `vbios_fwsec`, `gmmu_v2`), one flat position-independent binary (`gpu/build.sh` assembles it at two origins and checks the bytes are equal) | identity-mapped arena (the GPU DMAs into its BSS) |
| `qwen35_bm.bin` | upstream Qwen3.5 GPU engine (`bm_qwen35_main.asm` + `kernels/sm86/qwen35-moe`), linked at VA 0x400000 | a 32 MiB arena window mapped at VA 0x400000 (`mem::map_at`) |
| `kernel/src/gpu.rs` | PCI probe, module setup, calls into the two binaries, boot check, `/proc/driver/nvidia/{information,log}` | kernel |

The shim replaces what upstream's UEFI loader gives the driver: console (`puts`/`hex`/`emit` go to the kernel log,
one `gpu:` line per driver line), a 4 KiB frame allocator over a kernel-provided pool, the PCI record and a copy of
the device's config space (upstream reads ids and capabilities through an ECAM pointer). The engine gets upstream's
`bm_env` table; its UI, network and OS hooks are no-ops and `ENV_OS_RUN` returns at once, so the engine returns
to the kernel after it uploads the weights and fills its `llm_ops` table. Engine ops are called through `rz_call`,
which points the engine's `bm_saved_rsp` at its own frame: an engine `fatal` returns to the kernel with a failure
flag instead of jumping into a dead frame.

## Build

```
make iso GPU=1 MANUAL_VECTORS=0 \
  GSP_FIRMWARE=/path/gsp_ga10x.bin \            # driver 610.43.02, sha256 00da3fd9...25ce
  NVIDIA_SRC=/path/open-gpu-kernel-modules-610.43.02 \
  GGUF=/path/Qwen3.5-2B-Q8_0.gguf \
  MODEL=models/qwen35-2b-q8_0-v3.asmbin JUDGE= GPU_CMDLINE=gpu.poweroff
```

The firmware, the booter blobs extracted from NVIDIA_SRC and the GGUF stay build-local: they go into the ISO of
this build only (Limine modules `gsp.bin`, `model.gguf`) and are never committed. GPU ISOs are test artifacts,
not releases.

Kernel command line (`GPU_CMDLINE`): `gpu=off` (skip everything), `gpu=probe` (stop after the PCI probe),
`gpu.poweroff` (power off after the boot check).

## Boot flow

1. After the CPU model is up and before the embedder and the snapshot pool take the arena: probe (every PCI bus,
   BAR0 16 MiB mapped uncached, NV_PMC_BOOT_0, VBIOS image at BAR0 + 0x300000), then the driver (GSP-RM boot, M2
   SASS smoke test), then the engine (GGUF parse, weights to VRAM).
2. After the CPU boot bench: `gpu::check` runs three chat prompts on both engines: cosine of the prefill logits,
   16 greedy tokens each, then 128 GPU decode steps for tok/s. It prints `GPU CHECK PASS|FAIL`.

Any failure prints why and leaves the CPU engine as the only engine. Every wait in the upstream driver is bounded
(TSC deadlines of a few seconds, or loop counts).

## Results

Hardware: RTX 3080 Laptop 16 GB (GA104M, 10de:249c) passed through to a q35 + OVMF guest, 12 vCPUs, 12 GB RAM.
GPU ISO: base Qwen3.5-2B (CPU `.asmbin` Q8_0 and GPU GGUF Q8_0), embedder, gsp.bin, model.gguf, `gpu.poweroff`.

Stage 1, probe (serial log):

```
gpu: 01:00.0 NVIDIA 249c, BAR0 0x81000000 BAR1 0x380000000000 BAR3 0x380400000000, NV_PMC_BOOT_0 0xb74000a1 (arch 0x17 impl 0x4)
gpu: VBIOS image (55 AA + PCIR) at PROM offset 0x0
```

Stage 2, bring-up: FWSEC-FRTS, SEC2 BooterLoad, GSP-RM boot, `GSP_INIT_DONE res=0`, then upstream's M2 smoke test
`M2 PASS: 256/256 SM86 SASS THREADS + GDDR6X DMA VERIFIED`, 2.9 s from the blob call, 16054 MiB VRAM usable.
The first boot faulted in upstream code (see the local change to `ga10x_m2.inc`: the FB region loop read its record
through rax after debug prints that clobber it; upstream's loader maps page 0, so it read garbage there instead).

Stage 3, engine: GGUF parsed, weights uploaded, decode graph built: `engine ready in 650 ms`, 3894 MiB VRAM in use.

Boot check, CPU engine (`qwen35-2b-q8_0-v3.asmbin`) vs GPU engine (`Qwen3.5-2B-Q8_0.gguf`), same prompt ids:

| Prompt | Tokens | Prefill logits cos | Greedy 16 tokens |
|---|---:|---:|---|
| Say hi in 5 words. | 19 | 0.999732 | 16/16 |
| Explain how a CPU cache works in 3 concise sentences. | 25 | 0.999739 | 16/16 |
| List three prime numbers and add them up. | 21 | 0.999613 | 0/16: first token is a CPU near tie (top-2 gap 0.003) |
| What is the capital of France? | 19 | 0.998979 | 16/16 |
| Write a haiku about the sea. | 20 | 0.999843 | 16/16 |

Speeds on the GPU: 175.2 tok/s decode with the engine's own greedy head (128 steps, one doorbell per token);
through the llm.rs interface (logits copied to the CPU every token, the CPU sampler picks) the boot bench prompt runs
at 1388 tok/s prefill (25 tokens) and 157.3 tok/s decode (64 tokens). The CPU engine on the same guest: 130 tok/s
prefill, 14.1 tok/s decode. Upstream's own ISO on this card: 177.2 tok/s.

The two engines do not run the same weights: the CPU `.asmbin` exporter rounds with the fp16 scale and
round-half-to-even, llama.cpp with the fp32 scale and round-half-away; 0.74 to 0.83 % of the int8 values differ by one
(checked on three tensors, scales identical). `tools/export_weights.py --q8-round llamacpp` writes an `.asmbin` with
llama.cpp's rounding (0 differing values on the same tensors).

Boot check on identical weights (CPU `.asmbin` exported with `--q8-round llamacpp`, same GGUF on the GPU); the CPU
golden self-test still passes with this file:

| Prompt | Prefill logits cos | Greedy 16 tokens | Worst of 15 decode steps on the CPU's tokens |
|---|---:|---|---:|
| Say hi in 5 words. | 0.999700 | 16/16 | 0.997838 (after `</think>`, id 248045) |
| Explain how a CPU cache works in 3 concise sentences. | 0.999742 | 16/16 | 0.999750 |
| List three prime numbers and add them up. | 0.999650 | 16/16 | 0.999488 |
| What is the capital of France? | 0.999454 | 16/16 | 0.999537 |
| Write a haiku about the sea. | 0.999882 | 16/16 | 0.999755 |

`GPU CHECK PASS (worst prefill cos 0.999454, worst decode-step cos 0.997838, 0 of 5 prompts diverge at a CPU near
tie)`. The gate is the T166 one (prefill cosine > 0.999, same greedy tokens; a divergence at a CPU top-2 gap below
0.05 would be reported as a near tie); the decode-step cosine is reported, not gated. Setting the engine's
`use_imma` to 0 for the prefill gives the same cosines: prompts this short take the FP16 (HMMA) path already.
The remaining difference is the engines' arithmetic (FP16 activations and attention on the GPU, FP32 with FP16 KV
on the CPU).

Fallbacks: the GPU=1 ISO in QEMU without a GPU prints `gpu: no NVIDIA display controller on PCI, CPU engine only`
and boots on (SELFTEST PASS); with the card but without the gsp.bin module it prints `gpu: no gsp.bin module ...,
CPU engine only` and boots on (SELFTEST PASS).

## Runtime switch

`/sys/module/nvidia/parameters/enable` (N at boot): Y routes llm.rs single-turn generation (`/gen`, the bench)
through `gpu::prefill` / `gpu::decode`, which copy the GPU logits into the CPU engine's logits buffer every step, so
the sampler, temperature and top-p stay the CPU code. Any engine failure sets it back to N and says so. The boot
check turns it on through the file for its bench run and off again.

## Test protocol

Payloads are staged once on the hypervisor; each iteration ships only the kernel and `limine.conf` and rebuilds the
ISO there with xorriso (same flags as the Makefile), then one gpu-window run per ISO with `gpu.poweroff` on the
command line and the end marker `GPU CHECK|CPU engine only|GPU engine off|engine load FAILED|EXCEPTION|panicked`.

## What is left

- The agent, chat sessions and the boot prefix snapshot stay on the CPU engine: the KV and DeltaNet state live in
  VRAM, so snapshot, hibernation and multi-session need a GPU-side save/restore.
- Snapshot, hibernation and chat sessions on the GPU: out of scope (KV and DeltaNet state live in VRAM).
- `.asmbin` to VRAM loader (today the GPU reads its own GGUF module).
