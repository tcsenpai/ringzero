// A minimal WASI command for ringzero in Rust: args, the clock, a /proc file, and, when the GUI is on, a few
// lines in its own GraphicServer tab (/dev/gs/new). Exits 7. See ../../SKILL.md.
use std::fs;
use std::io::{Read, Write};
use std::time::{SystemTime, UNIX_EPOCH};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let up = fs::read_to_string("/proc/uptime").unwrap_or_default();
    println!("hello from Rust, args {:?}, unix time {}, uptime {}", &args[1..], t, up.split(' ').next().unwrap_or("?"));
    // reading /dev/gs/new tells whether the GUI is on ("size: none" when it is off)
    let info = fs::read_to_string("/dev/gs/new").unwrap_or_default();
    if info.contains("size: ") && !info.contains("size: none") {
        let mut tab = fs::OpenOptions::new().read(true).write(true).open("/dev/gs/new").expect("/dev/gs/new");
        tab.write_all(b"bold 2 1 C6140A HELLO an app tab of hello-rs\ntext 2 3 ECEAE6 drawn through /dev/gs/new\n").expect("draw");
        let mut buf = [0u8; 256];
        for _ in 0..3 {
            let n = tab.read(&mut buf).unwrap_or(0); // waits up to one second for `key NAME` / `click COL ROW`
            if n > 0 {
                print!("event: {}", String::from_utf8_lossy(&buf[..n]));
            }
        }
        println!("drew in a tab");
    }
    std::process::exit(7);
}
