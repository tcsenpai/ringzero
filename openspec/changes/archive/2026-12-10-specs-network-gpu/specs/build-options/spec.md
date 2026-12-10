## ADDED Requirements

### Requirement: Experimental GPU build
`make iso GPU=1` SHALL build the kernel with the Cargo feature `gpu`, which adds upstream llm.asm's NVIDIA GA10x driver and Qwen3.5 GPU engine and boots them from the gsp.bin and model.gguf modules; without GPU=1 none of it SHALL be compiled. Without a card, the firmware or the GGUF module the kernel SHALL log why and run on the CPU engine.
Source: Makefile GPU, GPU_FEATURES; kernel/src/gpu.rs init

#### Scenario: GPU=1 kernel without the firmware module
- **WHEN** a GPU=1 kernel boots with an NVIDIA card and no gsp.bin module
- **THEN** the log has a `gpu: no gsp.bin module` line and the system runs on the CPU engine

### Requirement: GPU engine switch
In a GPU=1 build, /sys/module/nvidia/parameters/enable SHALL be N at boot and SHALL accept Y only when the GPU engine is ready. With Y, /gen, the bench and the agent context SHALL run on the GPU engine; an engine failure SHALL hand the step to the CPU engine and set the switch back to N.
Source: kernel/src/gpu.rs param_write, ctx_forward, fail; kernel/src/llm.rs fwd

#### Scenario: Switch without an engine
- **WHEN** a GPU=1 kernel runs without a ready GPU engine and the user types `!write /sys/module/nvidia/parameters/enable Y`
- **THEN** the write fails with `no GPU engine (see /proc/driver/nvidia/information)`
