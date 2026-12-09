// T55: /dev, the virtual device directory (fs.rs mount_of routes every path under /dev here). Programs read and
// write the devices through wasm.rs (Fd::Dev, Fd::Tty); the shell's and the agent's cat refuse them (fs::DEVICE)
// but /dev/null and /dev/fb0 (T76a: framebuffer info as text, never raw pixels), and !write / write_file to a data device is accepted and discarded (the console prints it).
// T76b: /dev/gs/<panel> (left, events, net, files), the GraphicServer's panels: a write is a command stream (gs.rs),
// a read the panel's size, owner and the command format.
// T76c: /dev/gs/new (a program that opens it gets an app tab, gs.rs) and /dev/input/mice (PS/2 mouse packets, mouse.rs).
use alloc::string::String;
use alloc::vec::Vec;

pub const NAMES: [&str; 8] = ["console", "fb0", "null", "random", "tty", "urandom", "vda", "zero"];

/// (is_dir, size) of a path inside /dev: devices list with size 0.
pub fn entry(r: &str) -> Option<(bool, u64)> {
    if r.is_empty() {
        return Some((true, 0));
    }
    if r == "gs" || r == "input" {
        return Some((true, 0));
    }
    (NAMES.contains(&r) || r == "input/mice" || r.strip_prefix("gs/").is_some_and(|p| p == "new" || crate::gs::panel(p).is_some()))
        .then_some((false, 0))
}

pub fn list(r: &str) -> Option<Vec<(String, bool, u64)>> {
    match r {
        "" => Some(NAMES.iter().map(|n| (String::from(*n), false, 0)).chain(["gs", "input"].map(|d| (String::from(d), true, 0))).collect()),
        "gs" => Some(crate::gs::PANELS.iter().chain(&["new"]).map(|n| (String::from(*n), false, 0)).collect()),
        "input" => Some(alloc::vec![(String::from("mice"), false, 0)]),
        _ => None,
    }
}

/// A write is accepted (everything but the disk).
pub fn writable(r: &str) -> bool {
    NAMES.contains(&r) && r != "vda" && r != "fb0"
}

pub fn is_console(r: &str) -> bool {
    r == "tty" || r == "console"
}
