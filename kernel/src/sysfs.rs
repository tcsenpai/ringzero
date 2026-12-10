// T55: /sys, a read-only virtual sysfs-like tree generated at read time (fs.rs mount_of routes every path under
// /sys here, as the path inside /sys): one value per file, familiar Linux paths. /sys/power/state is the one file
// that takes a write (`disk` hibernates and powers off, as on Linux). ringzero's own data is in /var/lib/ringzero.
use crate::{fs, procfs, smp};
use alloc::string::String;
use alloc::vec::Vec;
use alloc::{format, vec};
use core::sync::atomic::Ordering::Relaxed;

/// The writable file, as a path inside /sys.
pub const POWER: &str = "power/state";
/// T166 (GPU=1 builds): Y/N, routes single-turn generation to the GPU engine (gpu.rs)
#[cfg(feature = "gpu")]
pub const GPU_ENABLE: &str = "module/nvidia/parameters/enable";

/// T170: per-phase engine thread counts, module parameters of "ringzero" (0 = the cores setting)
const PARAMS: &str = "module/ringzero/parameters/";

/// The phases with a file in this build (gpu only with the GPU engine).
fn phases() -> &'static [&'static str] {
    if cfg!(feature = "gpu") { &smp::PHASES } else { &smp::PHASES[..2] }
}

/// The phase index of a `<phase>_threads` parameter path.
pub fn phase_param(r: &str) -> Option<usize> {
    let n = r.strip_prefix(PARAMS)?.strip_suffix("_threads")?;
    phases().iter().position(|p| *p == n)
}

/// `echo N > /sys/module/ringzero/parameters/<phase>_threads`
pub fn phase_write(p: usize, data: &[u8]) -> Result<(), &'static str> {
    let n = core::str::from_utf8(data).unwrap_or("").trim().parse::<u64>().map_err(|_| "invalid argument: a thread count (0 = the cores setting)")?;
    smp::set_phase_threads(p, n)
}

/// T172: Linux cpulist format of the threads where keep(i): "0-3,6".
fn cpulist(keep: impl Fn(u64) -> bool) -> String {
    let n = smp::MAX_THREADS.load(Relaxed);
    let mut o = String::new();
    let mut i = 0;
    while i < n {
        if !keep(i) {
            i += 1;
            continue;
        }
        let j = (i..n).find(|&j| !keep(j)).unwrap_or(n);
        let sep = if o.is_empty() { "" } else { "," };
        o += &if j - i == 1 { format!("{}{}", sep, i) } else { format!("{}{}-{}", sep, i, j - 1) };
        i = j;
    }
    o
}

/// T172: files of devices/system/cpu/cpuN/topology/
const TOPO_FILES: [&str; 4] = ["physical_package_id", "core_id", "thread_siblings_list", "core_cpus_list"];

/// T172: hybrid CPUs, as Linux: /sys/devices/cpu_core/cpus (P-cores) and /sys/devices/cpu_atom/cpus (E-cores).
fn hybrid() -> bool {
    (0..smp::MAX_THREADS.load(Relaxed)).any(|i| smp::topo(i).core_type != 0)
}

fn addr(d: u8, f: u8) -> String {
    format!("0000:00:{:02x}.{}", d, f)
}

/// Every path of the tree (directories end with '/'), generated from the hardware now.
fn nodes() -> Vec<String> {
    let mut v: Vec<String> = ["class/", "class/block/", "bus/", "bus/pci/", "bus/pci/devices/", "devices/", "devices/system/",
        "devices/system/cpu/", "devices/system/cpu/online", "devices/system/cpu/possible", "devices/system/cpu/inference",
        "power/", POWER].iter().map(|s| String::from(*s)).collect();
    v.extend(["module/", "module/ringzero/", PARAMS].map(String::from));
    v.extend(phases().iter().map(|p| format!("{}{}_threads", PARAMS, p)));
    v.extend(crate::event::PARAMS.map(String::from)); // T21
    v.push(String::from(crate::gs::PARAM)); // T76a
    v.push(String::from(crate::wasm::PARAM)); // T185
    #[cfg(feature = "wasmtime")]
    v.push(String::from(crate::wt::PARAM)); // T190
    #[cfg(feature = "gpu")] // T166: the GPU engine switch, as a module parameter
    v.extend(["module/nvidia/", "module/nvidia/parameters/", GPU_ENABLE].map(String::from));
    if crate::net::present() {
        v.extend(["class/net/", "class/net/eth0/", "class/net/eth0/statistics/"].map(String::from));
        v.extend(crate::net::SYS_KEYS.iter().map(|k| format!("class/net/eth0/{}", k)));
    }
    if crate::blk::location().is_some() {
        v.extend(["class/block/vda/", "class/block/vda/size", "class/block/vda/ro", "class/block/vda/device"].map(String::from));
    }
    for (d, f, ..) in procfs::pci_scan() {
        let a = addr(d, f);
        v.push(format!("bus/pci/devices/{}/", a));
        v.extend(["vendor", "device", "class", "driver"].map(|k| format!("bus/pci/devices/{}/{}", a, k)));
    }
    for i in 0..smp::MAX_THREADS.load(Relaxed) {
        v.push(format!("devices/system/cpu/cpu{}/", i));
        v.push(format!("devices/system/cpu/cpu{}/role", i));
        v.push(format!("devices/system/cpu/cpu{}/topology/", i));
        v.extend(TOPO_FILES.iter().map(|f| format!("devices/system/cpu/cpu{}/topology/{}", i, f)));
    }
    if hybrid() {
        v.extend(["devices/cpu_core/", "devices/cpu_core/cpus", "devices/cpu_atom/", "devices/cpu_atom/cpus"].map(String::from));
    }
    v
}

/// (is_dir, size) of a path inside /sys ("" = /sys), or None if it does not exist.
pub fn entry(r: &str) -> Option<(bool, u64)> {
    fs::tree_entry(&nodes(), r, read)
}

/// The entries of a /sys directory as (name, is_dir, size).
pub fn list(r: &str) -> Option<Vec<(String, bool, u64)>> {
    fs::tree_list(&nodes(), r, read)
}

/// What core i does (also the role line of /proc/cpuinfo).
pub fn role(i: u64) -> &'static str {
    match i {
        0 => "BSP: shell, agent loop, engine slice",
        _ if i < smp::base_threads() => "engine worker",
        _ => "engine worker, not used for inference now (!set cores)",
    }
}

fn range(n: u64) -> String {
    if n <= 1 { String::from("0") } else { format!("0-{}", n - 1) }
}

/// The content of a /sys file, generated now (one value and a newline).
pub fn read(r: &str) -> Option<Vec<u8>> {
    let cpus = smp::MAX_THREADS.load(Relaxed);
    let v: String = match r {
        "devices/system/cpu/online" | "devices/system/cpu/possible" => range(cpus),
        "devices/system/cpu/inference" => range(smp::base_threads()),
        "devices/cpu_core/cpus" if hybrid() => cpulist(|i| smp::topo(i).core_type == 0x40),
        "devices/cpu_atom/cpus" if hybrid() => cpulist(|i| smp::topo(i).core_type == 0x20),
        _ if crate::event::is_param(r) => crate::event::param_read(r),
        crate::gs::PARAM => crate::gs::param_read(),
        crate::wasm::PARAM => crate::wasm::param_read(),
        #[cfg(feature = "wasmtime")]
        crate::wt::PARAM => crate::wt::param_read(),
        _ if phase_param(r).is_some() => format!("{}", smp::phase_threads(phase_param(r)?)),
        POWER => String::from("disk"),
        #[cfg(feature = "gpu")]
        GPU_ENABLE => String::from(crate::gpu::param_read()),
        "class/block/vda/size" => format!("{}", crate::blk::size()? / 512),
        "class/block/vda/ro" => String::from("0"),
        "class/block/vda/device" => {
            let (d, f, _) = crate::blk::location()?;
            addr(d, f)
        }
        _ if r.starts_with("class/net/eth0/") => crate::net::sys_eth0(&r["class/net/eth0/".len()..])?,
        _ => {
            if let Some(n) = r.strip_prefix("devices/system/cpu/cpu").and_then(|x| x.strip_suffix("/role")) {
                let i: u64 = n.parse().ok().filter(|&i| i < cpus)?;
                String::from(role(i))
            } else if let Some((n, f)) = r.strip_prefix("devices/system/cpu/cpu").and_then(|x| x.split_once("/topology/")) {
                let i: u64 = n.parse().ok().filter(|&i| i < cpus)?;
                let (pkg, core) = smp::core_of(i);
                match f {
                    "physical_package_id" => format!("{}", pkg),
                    "core_id" => format!("{}", core),
                    "thread_siblings_list" | "core_cpus_list" => cpulist(|j| smp::core_of(j) == (pkg, core)),
                    _ => return None,
                }
            } else {
                let rest = r.strip_prefix("bus/pci/devices/")?;
                let (a, k) = rest.split_once('/')?;
                let (d, f, ven, dev, c, sc, pi, drv) = procfs::pci_scan().into_iter().find(|p| addr(p.0, p.1) == a)?;
                let _ = (d, f);
                match k {
                    "vendor" => format!("0x{:04x}", ven),
                    "device" => format!("0x{:04x}", dev),
                    "class" => format!("0x{:02x}{:02x}{:02x}", c, sc, pi),
                    "driver" => String::from(match drv {
                        "virtio-blk" => "virtio-blk",
                        _ => "none",
                    }),
                    _ => return None,
                }
            }
        }
    };
    let mut o = v.into_bytes();
    o.push(b'\n');
    Some(o)
}

/// `echo disk > /sys/power/state`: hibernate (the conversation goes to /var/lib/ringzero/hib) and power off.
/// Linux's other states have no ringzero counterpart: suspend to RAM needs ACPI S3 and device resume.
pub fn power_write(data: &[u8]) -> Result<(), &'static str> {
    match core::str::from_utf8(data).unwrap_or("").trim() {
        "disk" => crate::hib::power_disk(),
        "mem" | "freeze" | "standby" => Err("not supported: ringzero has no suspend to RAM (write disk to hibernate and power off)"),
        _ => Err("invalid argument: /sys/power/state takes disk"),
    }
}

/// Boot self-check of the path table.
pub fn selftest() -> bool {
    entry("") == Some((true, 0)) && entry("devices/system/cpu") == Some((true, 0)) && entry("nope").is_none()
        && read("devices/system/cpu/online").is_some_and(|v| v.ends_with(b"\n")) && range(8) == "0-7"
        && cpulist(|i| i == 0) == "0" && read("devices/system/cpu/cpu0/topology/core_cpus_list").is_some_and(|v| v.starts_with(b"0"))
        && list("power").is_some_and(|v| v == vec![(String::from("state"), false, 5)])
        && power_write(b"mem").is_err() && power_write(b"x").is_err()
        && phase_param("module/ringzero/parameters/decode_threads") == Some(smp::DECODE) && phase_param("module/ringzero/parameters/x_threads").is_none()
        && phase_write(smp::DECODE, b"x").is_err() && phase_write(smp::DECODE, b"9999").is_err() && crate::gs::selftest()
}
