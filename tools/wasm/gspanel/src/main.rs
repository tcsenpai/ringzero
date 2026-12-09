// T76b: a WASI client of the ringzero GraphicServer. The kernel runs it once a second at the idle prompt to fill the
// events and files panels; anyone can run it too (a run from the shell takes the panel until `release`).
//   gspanel events          the event switch, counts and the last lines of /proc/agentd/events
//   gspanel files           the directory the shell or the agent last worked in (`files:` in /proc/gs/status)
//   gspanel release PANEL   give PANEL back to the kernel
// The panel's size comes from reading /dev/gs/PANEL; every command is one line (that file has the format). Rows are
// written whole and padded, never cleared: the server redraws only the cells that changed.
use std::fs;
use std::io::Write;

const FG: &str = "ECEAE6";
const GRAY: &str = "6B6B6B";
const ACCENT: &str = "C6140A";

fn fail(what: &str, e: impl std::fmt::Display) -> ! {
    eprintln!("gspanel: {}: {}", what, e);
    std::process::exit(1);
}

/// 1234567 -> "1.2M", as the kernel's panels write sizes
fn bytes(n: u64) -> String {
    let (v, u) = match n {
        0..1024 => return format!("{}B", n),
        1024..1048576 => (n, "K"),
        1048576..1073741824 => (n >> 10, "M"),
        _ => (n >> 20, "G"),
    };
    format!("{}.{}{}", v >> 10, (v & 1023) * 10 >> 10, u)
}

struct Panel {
    cols: usize,
    rows: usize,
    out: String,
}

impl Panel {
    /// One whole row from column 1, cut or padded to the panel width.
    fn row(&mut self, r: usize, color: &str, bold: bool, s: &str) {
        let w = self.cols.saturating_sub(2);
        let t: String = s.chars().chain(std::iter::repeat(' ')).take(w).collect();
        self.out += &format!("{} 1 {} {} {}\n", if bold { "bold" } else { "text" }, r, color, t);
    }

    /// Row 0: the name, then `right` right-aligned in gray (padded: a shorter one leaves nothing behind).
    fn title(&mut self, name: &str, right: &str) {
        let (at, w) = (name.len() + 2, self.cols.saturating_sub(name.len() + 3));
        let r: String = right.chars().take(w).collect();
        self.out += &format!("bold 1 0 {} {}\n", ACCENT, name);
        self.out += &format!("text {} 0 {} {:>w$}\n", at, GRAY, r, w = w);
    }
}

fn events(p: &mut Panel) {
    let ev = fs::read_to_string("/proc/agentd/events").unwrap_or_else(|e| fail("/proc/agentd/events", e));
    p.title("EVENTS", "gspanel");
    let on = ev.lines().next().is_some_and(|l| l.ends_with(" on"));
    p.row(2, if on { FG } else { GRAY }, true, if on { "events on" } else { "events off" });
    // "fired 1, rate-limited 0, payload lines filtered 0, calls refused by the policy 3"
    let c: Vec<&str> = ev.lines().find(|l| l.starts_with("fired ")).unwrap_or("").split(", ")
        .map(|x| x.rsplit(' ').next().unwrap_or("0")).collect();
    let n = |i: usize| c.get(i).copied().unwrap_or("0");
    p.row(3, FG, false, &format!("fired {}  rate-limited {}", n(0), n(1)));
    p.row(4, FG, false, &format!("filtered {}  refused {}", n(2), n(3)));
    p.row(5, FG, false, "");
    let log: Vec<&str> = ev.lines().filter(|l| l.starts_with('[')).collect();
    for r in 6..p.rows {
        let line = match log.len().checked_sub(r - 5) {
            // "[   12.345] text" -> "12s text"
            Some(i) => log[i][1..].split_once(']').map_or(String::new(), |(t, rest)| format!("{}s{}", t.trim().split('.').next().unwrap_or(""), rest)),
            None if r == 6 && log.is_empty() => String::from("no events yet"),
            None => String::new(),
        };
        p.row(r, if log.is_empty() { GRAY } else { FG }, false, &line);
    }
}

fn files(p: &mut Panel) {
    let gs = fs::read_to_string("/proc/gs/status").unwrap_or_else(|e| fail("/proc/gs/status", e));
    let dir = gs.lines().find_map(|l| l.strip_prefix("files: ")).unwrap_or("/").to_string();
    p.title("FILES", &format!("{}  gspanel", dir));
    let mut v: Vec<(String, bool, u64)> = match fs::read_dir(&dir) {
        Ok(d) => d.flatten().map(|e| {
            let m = e.metadata().ok();
            (e.file_name().to_string_lossy().into_owned(), m.as_ref().is_some_and(|m| m.is_dir()), m.map_or(0, |m| m.len()))
        }).collect(),
        Err(e) => {
            p.row(2, GRAY, false, &format!("{}: {}", dir, e));
            (3..p.rows).for_each(|r| p.row(r, FG, false, ""));
            return;
        }
    };
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase())));
    let (cw, rows) = (26, p.rows.saturating_sub(2).max(1));
    let ncol = (p.cols.saturating_sub(1) / cw).max(1);
    let slots = ncol * rows;
    let mut grid = vec![vec![String::new(); ncol]; rows];
    for (i, (name, dir, size)) in v.iter().enumerate() {
        let cell = if i + 1 == slots && v.len() > slots {
            format!("+{} more", v.len() - i)
        } else {
            let n: String = name.chars().take(cw - 9).collect();
            if *dir { format!("{}/", n) } else { format!("{:<w$}{:>7}", n, bytes(*size), w = cw - 9) }
        };
        grid[i % rows][i / rows] = cell;
        if i + 1 == slots {
            break;
        }
    }
    if v.is_empty() {
        grid[0][0] = String::from("(empty directory)");
    }
    for (r, cells) in grid.iter().enumerate() {
        let line: String = cells.iter().map(|c| format!("{:<w$}", c, w = cw)).collect();
        p.row(2 + r, FG, false, &line);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let release = args.first().is_some_and(|a| a == "release");
    let name = args.get(release as usize).map_or("events", String::as_str);
    let dev = format!("/dev/gs/{}", name);
    let info = fs::read_to_string(&dev).unwrap_or_else(|e| fail(&dev, e));
    // "size: COLS x ROWS cells, ..."
    let size = info.lines().find_map(|l| l.strip_prefix("size: ")).unwrap_or("");
    let n: Vec<usize> = size.split(|c: char| !c.is_ascii_digit()).filter_map(|w| w.parse().ok()).collect();
    let mut p = Panel { cols: n.first().copied().unwrap_or(0), rows: n.get(1).copied().unwrap_or(0), out: String::new() };
    match (release, name) {
        (true, _) => p.out += "release\n",
        (_, "events") => events(&mut p),
        (_, "files") => files(&mut p),
        _ => fail(name, "gspanel draws the events or the files panel"),
    }
    if let Err(e) = fs::OpenOptions::new().write(true).open(&dev).and_then(|mut f| f.write_all(p.out.as_bytes())) {
        fail(&dev, e);
    }
}
