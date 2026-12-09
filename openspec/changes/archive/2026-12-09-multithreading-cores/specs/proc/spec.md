## ADDED Requirements

### Requirement: /proc/cpuinfo topology lines
Each cpuinfo block SHALL also hold `physical id`, `core id` and `apicid` (the x2APIC id the CPU reads from CPUID leaf 0x1F or 0xB, else leaf 1), taken from the same per-CPU topology as /sys/devices/system/cpu/cpuN/topology.
Source: kernel/src/procfs.rs cpuinfo; kernel/src/smp.rs read_topo, topo, core_of

#### Scenario: QEMU guest
- **WHEN** the user types `!cat /proc/cpuinfo` in an 8-CPU QEMU guest
- **THEN** every block has physical id, core id and apicid lines
