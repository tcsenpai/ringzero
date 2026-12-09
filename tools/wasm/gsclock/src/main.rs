// T76c: a GraphicServer app tab. Opening /dev/gs/new read-write gives the program its own center tab (named after
// it, shown and focused); it draws with the panel command stream and reads its input events from the same file:
// `key NAME` and `click COL ROW`, one per line, a read waiting up to one second. The tab goes when the program ends.
//   gsclock        a clock (UTC), the seconds as a bar, the last key and click; q quits
use std::fs;
use std::io::{Read, Write};
use std::time::{SystemTime, UNIX_EPOCH};

const FG: &str = "ECEAE6";
const GRAY: &str = "6B6B6B";
const ACCENT: &str = "C6140A";

fn fail(what: &str, e: impl std::fmt::Display) -> ! {
    eprintln!("gsclock: {}: {}", what, e);
    std::process::exit(1);
}

/// Days since 1970-01-01 -> (year, month, day), proleptic Gregorian (Howard Hinnant's civil_from_days).
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, d)
}

fn main() {
    assert_eq!(civil(0), (1970, 1, 1));
    assert_eq!(civil(20431), (2025, 12, 9));
    // "size: COLS x ROWS cells, W x H pixels (cell CW x LH)"
    let info = fs::read_to_string("/dev/gs/new").unwrap_or_else(|e| fail("/dev/gs/new", e));
    let size = info.lines().find_map(|l| l.strip_prefix("size: ")).unwrap_or("");
    let n: Vec<usize> = size.split(|c: char| !c.is_ascii_digit()).filter_map(|w| w.parse().ok()).collect();
    let (cols, cw, lh) = (n.first().copied().unwrap_or(80), n.get(4).copied().unwrap_or(7), n.get(5).copied().unwrap_or(16));
    let mut tab = fs::OpenOptions::new().read(true).write(true).open("/dev/gs/new").unwrap_or_else(|e| fail("/dev/gs/new", e));
    let (mut key, mut click, mut events) = (String::from("none"), String::from("none"), 0u64);
    let row = |r: usize, color: &str, bold: bool, s: &str| {
        let t: String = s.chars().chain(std::iter::repeat(' ')).take(cols.saturating_sub(4)).collect();
        format!("{} 2 {} {} {}\n", if bold { "bold" } else { "text" }, r, color, t)
    };
    let mut buf = [0u8; 1024];
    loop {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
        let (y, mo, d) = civil(t.div_euclid(86400));
        let s = t.rem_euclid(86400);
        let mut out = row(1, ACCENT, true, "CLOCK  an app tab of gsclock (/dev/gs/new)");
        out += &row(3, FG, true, &format!("{:02}:{:02}:{:02} UTC", s / 3600, s / 60 % 60, s % 60));
        out += &row(4, FG, false, &format!("{}-{:02}-{:02}", y, mo, d));
        out += &format!("bar 0 {} {} {} 8 {} 60 {}\n", 2 * cw, 6 * lh + 4, 60 * cw, s % 60 + 1, ACCENT);
        out += &row(8, FG, false, &format!("last key: {}", key));
        out += &row(9, FG, false, &format!("last click: {}", click));
        out += &row(10, FG, false, &format!("events: {}", events));
        out += &row(12, GRAY, false, "q quits, Ctrl-Q stops the program, F1 F2 F3 the console tabs, a click marks a cell");
        if let Err(e) = tab.write_all(out.as_bytes()) {
            fail("/dev/gs/new", e);
        }
        let k = tab.read(&mut buf).unwrap_or_else(|e| fail("/dev/gs/new", e));
        for ev in String::from_utf8_lossy(&buf[..k]).lines() {
            events += 1;
            if ev == "key q" {
                println!("gsclock: {} events, last key {}, last click {}", events, key, click);
                // the tab is still open here: its line in /proc/gs/apps
                print!("{}", fs::read_to_string("/proc/gs/apps").unwrap_or_default());
                return;
            }
            if let Some(name) = ev.strip_prefix("key ") {
                key = String::from(name);
            } else if let Some(at) = ev.strip_prefix("click ") {
                click = String::from(at);
                let p: Vec<usize> = at.split(' ').filter_map(|w| w.parse().ok()).collect();
                if let [c, r] = p[..] {
                    // a mark on the clicked cell
                    let _ = tab.write_all(format!("rect 1 {} {} {} {} {}\n", c * cw, r * lh, cw, lh, ACCENT).as_bytes());
                }
            }
        }
    }
}
