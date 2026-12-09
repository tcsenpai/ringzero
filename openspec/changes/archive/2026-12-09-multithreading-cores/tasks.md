## 1. Code
- [x] 1.1 T170 per-phase thread counts, excluded workers asleep, resync on raise, sysfs parameters
- [x] 1.2 T171 function job kind (tp_run, smp::run), BM25 passes on the pool, boot self-test
- [x] 1.3 T172 per-CPU topology from CPUID, sysfs topology files, /proc/cpuinfo ids
## 2. Test
- [x] 2.1 Build and boot on the build box: SELFTEST PASS, state hashes equal across thread counts
- [x] 2.2 Bench 2B q8 and 4B q4 prefill and decode, today vs the per-phase split (docs/research/MT_CORES.md)
- [ ] 2.3 GPU phase on GPU hardware (no GPU window was available)
## 3. Docs
- [x] 3.1 unix-tree and proc specs, INFO.md, MANUAL.md, ARCHITECTURE.md, MT_CORES.md
