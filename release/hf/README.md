---
license: other
license_name: ringzero-bundle
license_link: LICENSE.md
pipeline_tag: text-generation
tags:
  - operating-system
  - bare-metal
  - kernel
  - qwen3.5
  - iso
base_model:
  - Qwen/Qwen3.5-4B
  - Qwen/Qwen3.5-2B
  - Qwen/Qwen3-Embedding-0.6B
  - Mapika/decider-0.8b
---

# ringzero beta images

![ringzero](chip-wide.jpg)

Bootable images of [ringzero](https://github.com/tcsenpai/ringzero), an experimental x86-64 operating system
where a language model (Qwen3.5) and an embedding model (Qwen3-Embedding-0.6B) run in ring 0 on one inference
engine written in assembly. Website: https://tcsenpai.github.io/ringzero-site/

These are disk images for QEMU/KVM and the engine's own weight files, not model weights in a standard format: each
ISO contains the kernel, the Limine bootloader and the converted weights of its models. The fine-tuned weights in
standard format (merged safetensors and the LoRA adapter) are in their own repositories, grouped in the collection
"ringzero":
[ringzero-qwen3.5-4b-systemist](https://huggingface.co/Pleistocene/ringzero-qwen3.5-4b-systemist),
[ringzero-qwen3.5-2b-systemist](https://huggingface.co/Pleistocene/ringzero-qwen3.5-2b-systemist),
[ringzero-decider-0.8b-judge](https://huggingface.co/Pleistocene/ringzero-decider-0.8b-judge).

## Files

| File | Edition | Guest RAM |
|---|---|---|
| `ringzero-0.2.0-4b-q4.iso` | 4B systemist (Q4 MLP, Q8 attention) + Qwen3-Embedding-0.6B + goal judge, recommended | 8 GB |
| `ringzero-0.2.0-2b-q8.iso` | 2B systemist Q8 + Qwen3-Embedding-0.6B + goal judge, smaller and faster | 6 GB |
| `SHA256SUMS` | checksums of the 0.2.0 files | |

Current release: 0.2.0, the Toolbox Release (beta). It keeps the 0.1.3 models (the 2B and 4B systemist tool-call fine-tunes
of Qwen3.5 and the goal judge, off by default: `!set judge on`) and adds programs: the preinstalled programs run
precompiled on Wasmtime, a C compiler on the data disk, a client network (DHCP, DNS, ping, HTTPS fetches), a
graphical desktop and kernel events (both off by default). The 0.1.3 (`ringzero-0.1.3-*.iso`), 0.1.2
(`ringzero-0.1.2-*.iso`), 0.1.1 (`ringzero-0.1.1-*.iso`) and 0.1.0 (`ringzero-beta-*.iso`) images stay in this
repository; their checksums are on the GitHub releases v0.1.3, v0.1.2, v0.1.1 and v0.1.0-beta.

Engine files (`.asmbin`, the format the kernel loads; `make iso MODEL=path` boots any of them):

| File in `models/` | What | Source weights |
|---|---|---|
| `systemist-4b-q4_0mlp-v4.asmbin` | the 4B edition's agent | ringzero-qwen3.5-4b-systemist |
| `systemist-2b-q8_0-v3.asmbin` | the 2B edition's agent | ringzero-qwen3.5-2b-systemist |
| `decider-0.8b-judge-q8_0-v3.asmbin` | the goal judge | ringzero-decider-0.8b-judge |
| `qwen3-embed-0.6b-q8_0-v3.asmbin` | the embedder (stock) | Qwen/Qwen3-Embedding-0.6B |
| `SHA256SUMS` | checksums of these files | |

These files are unchanged since 0.1.3. The 0.1.2 engine files had the same names and are in this repository's history, at
[revision 6f17de0](https://huggingface.co/Pleistocene/ringzero/tree/6f17de051947/models) (`hf download Pleistocene/ringzero
--revision 6f17de051947 ...`); their checksums are in that revision's `models/SHA256SUMS`.

The data disk with the preinstalled programs (python3, sqlite3, jq, lua, QuickJS, ripgrep, coreutils, an
editor, the C compiler) is on the GitHub release page of the repository
(v0.2.0, `ringzero-0.2.0-disk.img.xz`).

## Run

See `docs/BETA.md` in the repository for requirements and the exact QEMU command lines. The CPU needs AVX2, FMA
and F16C.

## Licenses

- ringzero kernel and tools: GPL-2.0-or-later.
- Inference engine: [llm.asm](https://github.com/alesha-pro/llm.asm) by alesha-pro, MIT.
- Limine bootloader: BSD-2-Clause.
- Model weights: Qwen3.5-4B, Qwen3.5-2B and Qwen3-Embedding-0.6B by the Qwen team, Apache-2.0; the systemist
  fine-tunes of Qwen3.5-4B and Qwen3.5-2B, Apache-2.0; the goal judge, a fine-tune of decider-0.8b by Mapika,
  Apache-2.0. All converted to the engine's format. See LICENSE.md.
