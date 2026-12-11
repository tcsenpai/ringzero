// ringzero kernel (edition "ringzero Qwen35@2b-Qwen3@0.6b"): boot under Limine, IDT, engine arena, APs in the asm worker
// loop, Qwen3.5-2B + Qwen3-Embedding-0.6B on the same engine (context swap, embed.rs), Qwen3.5-2B golden self-test,
// virtio-blk + FAT32 at / (blk.rs, fs.rs), agentd (memory stores, persistent index, context compiler, idle
// consolidation), system-agent prefix (boot snapshot cache or prefill) + snapshot, then the shell on COM1 + PS/2.
#![no_std]
#![no_main]

extern crate alloc;

mod agent;
mod agentd;
mod event; // T21 kernel events for the agent
mod blk;
mod console;
mod embed;
mod judge; // T109 end-of-turn goal judge (decider-0.8b)
mod engine;
#[cfg(feature = "gpu")]
mod gpu; // T166 NVIDIA GA10x engine (GPU=1 builds)
mod fidx;
mod fs;
mod gs; // T76a GraphicServer (kernel command line gui)
mod procfs; // T54 /proc
mod sysfs; // T55 /sys
mod devfs; // T55 /dev
mod layout; // T55 /var/lib/ringzero, /etc, /tmp
mod idt;
mod wasm_eh; // T185 legacy wasm exceptions lowered for wasmi
mod fault; // T112 fault dump and halt
mod kbd;
mod mouse; // T76c PS/2 mouse, /dev/input/mice
mod llm;
mod multi; // M4.8a multi-stream decode
mod log;
mod mem;
mod net; // E8 virtio-net + smoltcp
mod http; // E8 HTTP/1.1 client, !curl
mod tls; // E8 https (rustls)
mod memidx;
mod memrank; // T72 design A ranking rules
mod mstore;
mod q4test;
mod setfile; // T124 /var/lib/ringzero/settings
mod shell;
mod smp;
mod snap;
mod sys;
mod upy; // M5 MicroPython
mod wasi; // T190 the WASI preview1 host layer of both engines
mod wasm; // M5b WASI runtime (wasmi, and the run front end)
#[cfg(feature = "wasmtime")]
mod wt; // T190: Wasmtime AOT, the shipped /bin apps precompiled to hash-pinned .cwasm
#[cfg(feature = "wasmtime")]
mod wt_config;
#[cfg(feature = "wasmtime")]
mod sha256; // T190: the .cwasm pins, SHA-NI when the CPU has it
mod gram; // M4.7a constrained decoding
mod hib; // M4.7b hibernation
mod docstate; // M4.8c document states (/read)

use core::arch::asm;
use limine::firmware_type::FirmwareType;
use limine::memory_map::EntryType;
use limine::request::*;
use limine::BaseRevision;
use raw_cpuid::CpuId;

#[used]
#[unsafe(link_section = ".requests")]
static BASE_REVISION: BaseRevision = BaseRevision::new();

#[used]
#[unsafe(link_section = ".requests")]
static BOOTLOADER: BootloaderInfoRequest = BootloaderInfoRequest::new();

#[used]
#[unsafe(link_section = ".requests")]
static FIRMWARE: FirmwareTypeRequest = FirmwareTypeRequest::new();

#[used]
#[unsafe(link_section = ".requests")]
static FRAMEBUFFER: FramebufferRequest = FramebufferRequest::new();

#[used]
#[unsafe(link_section = ".requests")]
static HHDM: HhdmRequest = HhdmRequest::new();

#[used]
#[unsafe(link_section = ".requests")]
static MEMMAP: MemoryMapRequest = MemoryMapRequest::new();

#[used]
#[unsafe(link_section = ".requests")]
static MP: MpRequest = MpRequest::new().with_flags(limine::mp::RequestFlags::X2APIC);

#[used]
#[unsafe(link_section = ".requests")]
static MODULES: ModuleRequest = ModuleRequest::new();

// T112: a 128 KiB boot stack (Limine's default is 64 KiB) whose lowest page becomes a guard page
const BOOT_STACK: u64 = 128 << 10;

#[used]
#[unsafe(link_section = ".requests")]
static STACK_SIZE: StackSizeRequest = StackSizeRequest::new().with_size(BOOT_STACK);

// T112: the kernel ELF, for the fault dump's symbols
#[used]
#[unsafe(link_section = ".requests")]
static KERNEL_FILE: ExecutableFileRequest = ExecutableFileRequest::new();

#[used]
#[unsafe(link_section = ".requests_start_marker")]
static _START: RequestsStartMarker = RequestsStartMarker::new();

#[used]
#[unsafe(link_section = ".requests_end_marker")]
static _END: RequestsEndMarker = RequestsEndMarker::new();

const MIB: u64 = 1024 * 1024;
/// M7: `make MODEL=9b` builds the 9B edition (Makefile sets RINGZERO_EDITION)
pub(crate) const EDITION: &str = match option_env!("RINGZERO_EDITION") {
    Some(e) => e,
    None => "ringzero Qwen35@2b-Qwen3@0.6b (Toolbox)",
};

pub(crate) const VERSION: &str = env!("CARGO_PKG_VERSION");
/// release channel shown next to the version (the release name is the edition tag, e.g. Toolbox)
pub(crate) const CHANNEL: &str = "beta";

/// T47: the boot banner (14 lines, at most 70 columns): the R0 die and the name, then version, edition, models and
/// the machine. Colors go through console::sgr (plain text when color is off); the kernel log gets one plain line.
fn banner(fb: Option<(usize, usize, usize)>) {
    use console::{sgr, DIM, PROMPT, RESET, TOOL};
    const RED: &str = "\x1b[31m";
    // package and pins (gold) and die (red) pieces alternate, package first; the name sits to the right
    const DIE: [&[&str]; 7] = [
        &["  |  |  |  |  "],
        &[" .+--+--+--+. "],
        &["-|  ", " ____ ", "  |-"],
        &["-|  ", "| R0 |", "  |-"],
        &["-|  ", "|____|", "  |-"],
        &[" '+--+--+--+' "],
        &["  |  |  |  |  "],
    ];
    const NAME: [&str; 7] = [
        "",
        r"        _",
        r"  _ __ (_)_ __   __ _ _______ _ __ ___",
        r" | '__|| | '_ \ / _` |_  / _ \ '__/ _ \",
        r" | |   | | | | | (_| |/ /  __/ | | (_) |",
        r" |_|   |_|_| |_|\__, /___\___|_|  \___/",
        r"                |___/",
    ];
    println!("");
    for (die, name) in DIE.iter().zip(NAME) {
        for (i, part) in die.iter().enumerate() {
            let c = if i % 2 == 0 { TOOL } else if part.contains("R0") { PROMPT } else { RED };
            print!("{}{}{}", sgr(c), part, sgr(RESET));
        }
        match name {
            "" => println!(""),
            _ => println!(" {}{}{}", sgr(PROMPT), name, sgr(RESET)),
        }
    }
    // models: the edition's names ("ringzero Qwen35@2b-Qwen3@0.6b (Toolbox)") next to the module sizes
    let mods = MODULES.get_response().map(|r| r.modules()).unwrap_or(&[]);
    let mib = |s: &[u8]| mods.iter().find(|m| m.path().to_bytes().ends_with(s)).map_or(0, |m| m.size() / MIB);
    let agent_mib = match mib(b"/model.asmbin") {
        0 => mods.first().map_or(0, |m| m.size() / MIB),
        n => n,
    };
    let names = EDITION.strip_prefix("ringzero ").unwrap_or("").split(" (").next().unwrap_or("");
    let mut nm = names.split('-').filter(|n| !n.is_empty() && !n.starts_with('('));
    let ram = MEMMAP.get_response().map_or(0, |m| m.entries().iter()
        .filter(|e| matches!(e.entry_type, EntryType::USABLE | EntryType::BOOTLOADER_RECLAIMABLE | EntryType::EXECUTABLE_AND_MODULES))
        .map(|e| e.length).sum::<u64>() / MIB);
    let cores = MP.get_response().map_or(1, |m| m.cpus().len());
    let fw = match FIRMWARE.get_response().map(|f| f.firmware_type()) {
        Some(f) if f == FirmwareType::UEFI_64 => "UEFI",
        Some(f) if f == FirmwareType::X86_BIOS => "BIOS",
        _ => "other firmware",
    };
    let (d, r) = (sgr(DIM), sgr(RESET));
    println!("");
    println!("  {}version{}  {}{} {}{}   {}", d, r, sgr(PROMPT), VERSION, CHANNEL, r, EDITION);
    print!("  {}models{}   agent {} ({} MiB)", d, r, nm.next().unwrap_or("model"), agent_mib);
    match mib(b"/embed.asmbin") {
        0 => println!(", no embedder"),
        e => println!(", embedder {} ({} MiB)", nm.next().unwrap_or("model"), e),
    }
    if let j @ 1.. = mib(b"/judge.asmbin") {
        println!("  {}judge{}    decider-0.8b ({} MiB), !set judge on", d, r, j);
    }
    print!("  {}machine{}  {} cores, {} MiB RAM, {}", d, r, cores, ram, fw);
    match fb {
        Some((w, h, _)) => println!(", framebuffer {}x{}", w, h),
        None => println!(", no framebuffer"),
    }
    println!("  {}Rust no_std kernel + NASM LLM engine in ring 0. Boot log below and in !log.{}", d, r);
    println!("");
    let mut l = log::SBuf::<200>::new();
    let _ = core::fmt::Write::write_fmt(&mut l, format_args!("ringzero {} {} {}, {} cores, {} MiB RAM, {}", VERSION, CHANNEL, EDITION, cores, ram, fw));
    log::record(b'I', l.as_str());
}

fn xgetbv0() -> u64 {
    let (lo, hi): (u32, u32);
    unsafe { asm!("xgetbv", in("ecx") 0, out("eax") lo, out("edx") hi, options(nomem, nostack)) };
    (hi as u64) << 32 | lo as u64
}

/// A word of the kernel command line (limine.conf `cmdline:`; make CMDLINE= / GPU_CMDLINE=).
pub fn cmdline_has(w: &str) -> bool {
    KERNEL_FILE.get_response().is_some_and(|k| k.file().string().to_bytes().split(|&b| b == b' ').any(|t| t == w.as_bytes()))
}

#[unsafe(no_mangle)]
extern "C" fn kmain() -> ! {
    let tsc_entry = smp::rdtsc();
    let entry_rsp: u64;
    unsafe { asm!("mov {}, rsp", out(reg) entry_rsp, options(nomem, nostack)) };
    assert!(BASE_REVISION.is_supported());
    if let Some(k) = KERNEL_FILE.get_response() {
        fault::set_elf(k.file().addr(), k.file().size());
    }

    let fb = FRAMEBUFFER.get_response().and_then(|r| r.framebuffers().next()).map(|f| console::Fb {
        addr: f.addr(),
        width: f.width() as usize,
        height: f.height() as usize,
        pitch: f.pitch() as usize,
        bpp: f.bpp() as usize,
    });
    let fb_desc = fb.as_ref().map(|f| (f.width, f.height, f.bpp));
    console::init(fb);
    idt::init();

    banner(fb_desc);
    if let Some(b) = BOOTLOADER.get_response() {
        klog!(b'I', "boot: {} {}, base revision {:?}", b.name(), b.version(), BASE_REVISION.loaded_revision());
    }
    if let Some(f) = FIRMWARE.get_response() {
        let fw = f.firmware_type();
        let name = if fw == FirmwareType::X86_BIOS { "BIOS" } else if fw == FirmwareType::UEFI_64 { "UEFI x64" } else { "other" };
        klog!(b'I', "boot: firmware {}", name);
    }
    match fb_desc {
        Some((w, h, bpp)) => klog!(b'I', "fb:   {}x{} {} bpp", w, h, bpp),
        None => klog!(b'I', "fb:   none"),
    }

    // ---- CPU: check features, enable SSE/AVX for the engine ----
    let cpuid = CpuId::new();
    let fi = cpuid.get_feature_info().expect("cpuid leaf 1");
    let ef = cpuid.get_extended_feature_info().expect("cpuid leaf 7");
    let (avx, avx2, fma, f16c, xsave) = (fi.has_avx(), ef.has_avx2(), fi.has_fma(), fi.has_f16c(), fi.has_xsave());
    if let Some(b) = cpuid.get_processor_brand_string() {
        klog!(b'I', "cpu:  {}", b.as_str().trim());
        unsafe { (*core::ptr::addr_of_mut!(sys::BRAND)).push(b.as_str().trim().as_bytes()) };
    }
    klog!(b'I', "cpu:  AVX={} AVX2={} FMA={} F16C={} XSAVE={}", avx, avx2, fma, f16c, xsave);
    if !(avx && avx2 && fma && f16c && xsave) {
        panic!("engine needs AVX2+FMA+F16C+XSAVE");
    }
    unsafe { engine::enable_avx_fpu() };
    let osxsave = CpuId::new().get_feature_info().unwrap().has_oxsave();
    klog!(b'I', "cpu:  enabled: CR4.OSXSAVE={} XCR0={:#x} (want 0x7, or 0xe7 with AVX-512)", osxsave, xgetbv0());

    let (hz, lo, hi) = smp::calibrate_tsc();
    klog!(b'I', "time: TSC {}.{:03} MHz (PIT ch2, median of 3 x 20 ms, spread {} kHz), entry TSC={} (~{} ms after TSC 0)",
        hz / 1_000_000, hz / 1000 % 1000, (hi - lo) / 1000, tsc_entry, tsc_entry / (hz / 1000).max(1));

    // ---- memory map ----
    let hhdm = HHDM.get_response().expect("hhdm").offset();
    let mm = MEMMAP.get_response().expect("memmap");
    let (mut usable, mut reclaim, mut modk, mut top) = (0u64, 0u64, 0u64, 0u64);
    let mut largest = (0u64, 0u64);
    for e in mm.entries() {
        let ty = match e.entry_type {
            EntryType::USABLE => "usable",
            EntryType::BOOTLOADER_RECLAIMABLE => "bootloader-reclaimable",
            EntryType::EXECUTABLE_AND_MODULES => "kernel+modules",
            EntryType::FRAMEBUFFER => "framebuffer",
            EntryType::ACPI_RECLAIMABLE => "acpi-reclaimable",
            EntryType::ACPI_NVS => "acpi-nvs",
            EntryType::BAD_MEMORY => "bad",
            _ => "reserved",
        };
        if e.length >= MIB {
            klog!(b'I', "mmap: {:#011x}-{:#011x} {:>5} MiB {}", e.base, e.base + e.length, e.length / MIB, ty);
        }
        match e.entry_type {
            EntryType::USABLE => {
                usable += e.length;
                if e.length > largest.1 {
                    largest = (e.base, e.length);
                }
            }
            EntryType::BOOTLOADER_RECLAIMABLE => reclaim += e.length,
            EntryType::EXECUTABLE_AND_MODULES => modk += e.length,
            _ => {}
        }
        if e.entry_type == EntryType::USABLE || e.entry_type == EntryType::EXECUTABLE_AND_MODULES {
            top = top.max(e.base + e.length);
        }
    }
    klog!(b'I', 
        "mem:  {} entries, usable {} MiB, bootloader-reclaimable {} MiB, kernel+modules {} MiB, top {:#x}",
        mm.entries().len(),
        usable / MIB,
        reclaim / MIB,
        modk / MIB,
        top
    );
    klog!(b'I', "mem:  largest usable run {:#x} + {} MiB, HHDM offset {:#x}", largest.0, largest.1 / MIB, hhdm);

    sys::USABLE.store(usable, core::sync::atomic::Ordering::Relaxed);
    sys::TOTAL.store(usable + reclaim + modk, core::sync::atomic::Ordering::Relaxed);
    mem::init(hhdm, largest.0, largest.1);
    // T112: guard page under the boot stack (only when Limine gave the size asked for: else the page below may be
    // someone else's), before the APs start (shared CR3)
    if STACK_SIZE.get_response().is_some() {
        fault::guard_stack(fault::GUARD_BOOT, entry_rsp, BOOT_STACK);
    }
    klog!(b'I', "mem:  engine arena identity-mapped at {:#x} ({} MiB), page size {} KiB (HHDM view: {} KiB)",
        mem::base(), largest.1 / MIB, mem::page_size(mem::base()) / 1024, mem::page_size(hhdm + mem::base()) / 1024);
    // the model too: lower-half identity map with 2 MiB pages, before the APs start (shared CR3)
    let mods = MODULES.get_response().map(|r| r.modules()).unwrap_or(&[]);
    let named = |s: &[u8]| mods.iter().find(|m| m.path().to_bytes().ends_with(s));
    let (model, emb) = (named(b"/model.asmbin").or(mods.first()), named(b"/embed.asmbin"));
    let jdg = named(b"/judge.asmbin");
    let map = |m: &&limine::file::File| {
        let p = m.addr() as u64 - hhdm;
        mem::map_low(p, m.size());
        p
    };
    let model_phys = model.map(map);
    let emb_phys = emb.map(map);
    let jdg_phys = jdg.map(map);
    #[cfg(feature = "gpu")]
    let gpu_mods = (named(b"/gsp.bin").map(|m| (map(m), m.size())), named(b"/model.gguf").map(|m| (map(m), m.size())));

    // ---- SMP ----
    match MP.get_response() {
        Some(mp) => {
            klog!(b'I', "smp:  {} CPUs reported by Limine MP, BSP LAPIC id {}", mp.cpus().len(), mp.bsp_lapic_id());
            smp::start(mp);
        }
        None => klog!(b'I', "smp:  no MP response, running on the BSP only"),
    }

    // ---- modules (the model) ----
    klog!(b'I', "mod:  {} module(s)", mods.len());
    for m in mods {
        let p = m.addr();
        let h = unsafe { core::slice::from_raw_parts(p as *const u8, 64) };
        let u32_at = |o: usize| u32::from_le_bytes([h[o], h[o + 1], h[o + 2], h[o + 3]]);
        let magic = core::str::from_utf8(&h[0..4]).unwrap_or("????");
        klog!(b'I', 
            "mod:  {} size {} B ({} MiB) at virt {:p} phys {:#x}",
            m.path().to_str().unwrap_or("?"),
            m.size(),
            m.size() / MIB,
            p,
            p as u64 - hhdm
        );
        klog!(b'I', 
            "mod:  magic \"{}\" header version {} dim {} layers {} vocab {}",
            magic,
            u32_at(4),
            u32_at(8),
            u32_at(16),
            u32_at(32)
        );
    }

    // ---- kernel heap, virtio disk, FAT32 at / ----
    mem::heap_init();
    klog!(b'I', "mem:  kernel heap {} MiB (linked_list_allocator, from the arena)", mem::HEAP_BYTES >> 20);
    fs::init();
    net::init(); // E8: virtio-net + DHCP (no NIC: one log line)
    fault::boot_save(); // T112: a fault dump the previous boot left in RAM goes to /var/lib/ringzero/crash/last.txt
    upy::init(); // M5: MicroPython heap + stack, before the snapshot pool takes the arena
    wasm::init(); // M5b: the wasm memory slot, same reason
    #[cfg(feature = "wasmtime")]
    wt::init(); // T190: the code region, same reason
    klog!(b'I', "wasm: command-line splitter self-test {}", if wasm::selftest() { "PASS" } else { "FAIL" });
    klog!(b'I', "wasm: change gate self-test (an agent run asks before its first change, a read-write open does not) {}",
        if wasi::gate_selftest() { "PASS" } else { "FAIL" });
    let (gb, gr, ga) = fault::guards();
    klog!(b'I', "fault: stack guard pages: boot stack {}, run stack {}, {} AP stacks; exceptions on per-CPU IST stacks",
        if gb { "yes" } else { "no" }, if gr { "yes" } else { "no" }, ga);
    klog!(b'I', "proc: /proc path table self-test {}", if procfs::selftest() { "PASS" } else { "FAIL" });
    let (ok, tids) = smp::run_selftest(); // T171
    klog!(b'I', "smp:  function job self-test (10007 indices, 1..{} threads, chunks taken by threads {:#x}) {}",
        smp::MAX_THREADS.load(core::sync::atomic::Ordering::Relaxed), tids, if ok { "PASS" } else { "FAIL" });
    klog!(b'I', "http: URL parser and chunked decoder self-test {}", if http::selftest() { "PASS" } else { "FAIL" });

    // ---- engine ABI test, model, golden self-test, REPL ----
    let ok = engine::selftest();
    klog!(b'I', "engine: M0 ABI self-test {}", if ok { "PASS" } else { "FAIL" });
    let (Some(m), Some(mp)) = (model, model_phys) else { panic!("no model module") };
    klog!(b'I', "mem:  model identity-mapped at {:#x}, page size {} KiB (HHDM view: {} KiB)",
        mp, mem::page_size(mp) / 1024, mem::page_size(m.addr() as u64) / 1024);
    sys::MODEL_BYTES.store(m.size() + emb.map_or(0, |e| e.size()) + jdg.map_or(0, |e| e.size()), core::sync::atomic::Ordering::Relaxed);
    if llm::init(mp as *const u8, m.size()) {
        #[cfg(feature = "gpu")]
        gpu::init(gpu_mods.0, gpu_mods.1); // T166: before the embedder and the snapshot pool take the arena
        if let Some(q4) = q4test::selftest() {
            klog!(b'I', "q4: Q4_0 kernel self-test {}", if q4 { "PASS" } else { "FAIL" });
        }
        // the embedder gets its own g_ctx (embed.rs) before the snapshot pool takes the rest of the arena
        match (emb, emb_phys) {
            (Some(e), Some(ep)) => {
                klog!(b'I', "mem:  embedder identity-mapped at {:#x} ({} MiB)", ep, e.size() / MIB);
                if embed::init(ep as *const u8, e.size()) {
                    embed::boot_check();
                }
            }
            _ => klog!(b'W', "embed: no embed.asmbin module, /embed /index /search and recall are off"),
        }
        // T109: the goal judge, a third g_ctx like the embedder (optional module: `make iso` ships it when the file exists)
        if let (Some(j), Some(jp)) = (jdg, jdg_phys) {
            klog!(b'I', "mem:  judge identity-mapped at {:#x} ({} MiB)", jp, j.size() / MIB);
            if judge::init(jp as *const u8, j.size()) {
                judge::boot_check();
            }
        }
        klog!(b'I', "judge: state and readout self-test {}", if judge::selftest() { "PASS" } else { "FAIL" });
        klog!(b'I', "index: memory index self-test (fp16, Q8_0 rows, ln, identifier gate, retain) {}", if memidx::selftest() { "PASS" } else { "FAIL" });
        klog!(b'I', "index: file indexer self-test (chunker, path checks) {}", if fidx::selftest() { "PASS" } else { "FAIL" });
        klog!(b'I', "agentd: self-test (record codec + torn tail, fact validation, grounding, calendar) {}",
            if mstore::selftest() && agentd::selftest() { "PASS" } else { "FAIL" });
        klog!(b'I', "event: self-test (payload filter rules, policy table, parameters) {}", if event::selftest() { "PASS" } else { "FAIL" });
        agentd::init(); // stores recovered, index loaded or rebuilt, files compared with the saved index
        llm::selftest(); // the 2B's golden test runs after the context swap round trip of the boot check
        klog!(b'I', "bench: 64-token decode, prompt \"Explain how a CPU cache works in 3 concise sentences.\"");
        llm::bench();
        #[cfg(feature = "gpu")]
        {
            gpu::check(); // T166: CPU vs GPU logits and greedy tokens, GPU decode speed
        }
        klog!(b'I', "agent: tool-call parser self-test {}", if agent::selftest() { "PASS" } else { "FAIL" });
        klog!(b'I', "agent: tool outcome self-test (output like NOT RUN or error is not a decline) {}",
            if agent::outcome_selftest() { "PASS" } else { "FAIL" });
        klog!(b'I', "agent: turn gate self-test (after a file read, overwrite and remember ask once) {}",
            if agent::turn_selftest() { "PASS" } else { "FAIL" });
        klog!(b'I', "agent: tool result encode self-test (a forged <|im_start|>system in a result is plain text) {}",
            if llm::data_selftest() { "PASS" } else { "FAIL" });
        gram::init();
        klog!(b'I', "gram: tool-call grammar self-test {}", if gram::selftest() { "PASS" } else { "FAIL" });
        gram::bench();
        klog!(b'I', "kbd:  PS/2 layout {} (change with '!kbd us|it')", kbd::layout());
        agent::init();
        #[cfg(feature = "gpu")]
        {
            gpu::long_check(); // F18: CPU vs GPU logits at growing positions (gpu.longcheck)
            gpu::det_check(); // F20: GPU logits bit for bit over three runs on fixed ids (gpu.detcheck)
            gpu::agent_check(); // T169: agent turns CPU vs GPU, and the fallback (kernel command line gpu.agentcheck)
            gpu::maybe_poweroff();
        }
        hib::boot(); // M4.7b: resume the hibernated conversation, if any
        agentd::booted();
        if cmdline_has("gui") {
            match gs::enable() {
                Ok(()) if cmdline_has("gui.bench") => gs::bench(),
                Ok(()) => {}
                Err(e) => klog!(b'W', "gs:   GUI not started: {}", e),
            }
        }
        shell::run();
    }
    loop {
        unsafe { asm!("cli; hlt") };
    }
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    fault::panic(info)
}
