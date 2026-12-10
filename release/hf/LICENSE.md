# Licenses of the files in this repository

The ISO images bundle several works under different licenses.

| Part | License | Source |
|---|---|---|
| ringzero kernel, tools and build scripts | GPL-2.0-or-later | https://github.com/tcsenpai/ringzero |
| llm.asm inference engine (vendored, modified) | MIT | https://github.com/alesha-pro/llm.asm |
| Limine bootloader | BSD-2-Clause | https://github.com/limine-bootloader/limine |
| MicroPython (built into the kernel) | MIT | https://github.com/micropython/micropython |
| wasmi (built into the kernel) | MIT OR Apache-2.0 | https://github.com/wasmi-labs/wasmi |
| Wasmtime runtime (built into the kernel, images after 0.1.3) | Apache-2.0 WITH LLVM-exception | https://github.com/bytecodealliance/wasmtime |
| smoltcp network stack (built into the kernel, images after 0.1.3) | 0BSD | https://github.com/smoltcp-rs/smoltcp |
| rustls, rustls-rustcrypto and the RustCrypto crates (built into the kernel, images after 0.1.3) | Apache-2.0 OR ISC OR MIT, MIT OR Apache-2.0, BSD-3-Clause (curve25519-dalek) | https://github.com/rustls/rustls |
| webpki-roots, Mozilla's root certificates (built into the kernel, images after 0.1.3) | CDLA-Permissive-2.0 | https://github.com/rustls/webpki-roots |
| Qwen3.5-4B, Qwen3.5-2B weights (converted) | Apache-2.0 | https://huggingface.co/Qwen |
| Qwen3-Embedding-0.6B weights (converted) | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-Embedding-0.6B |
| ringzero systemist fine-tunes of Qwen3.5-4B and Qwen3.5-2B (converted) | Apache-2.0 | https://huggingface.co/Pleistocene |
| ringzero goal judge, a fine-tune of decider-0.8b (converted) | Apache-2.0 | https://huggingface.co/Mapika/decider-0.8b |

The model weights are redistributed under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
They were converted from safetensors to ringzero's .asmbin format (Q8_0 and Q4_0 quantization). Since 0.1.2 the
agent models are LoRA fine-tunes of the Qwen3.5 weights (the "systemist" models) and the goal judge is a LoRA
fine-tune of decider-0.8b; their merged weights and adapters are published in their own repositories. The embedder
is unchanged. The full dependency list with versions is in INFO.md in the ringzero repository.
