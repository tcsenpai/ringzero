// T76a: the GraphicServer. While the GUI is on it owns the Limine framebuffer and composites one surface per panel:
// a cell grid in the console font plus a list of primitives (rect, bar, sparkline, line) in surface pixels. Every
// change marks a damaged cell rectangle; a frame redraws only those (background, primitives, then cells) and never
// draws outside a surface. Frames run on the boot CPU from tick() (console writes, the shell's input poll), at most
// 60 per second, gauges at most 10 per second; nothing parks or takes engine workers. The console becomes the
// center panel: three tabs (agent, shell, log), the one written to is the route, the one shown is the view.
// Off by default (kernel command line `gui`, /sys/module/ringzero/parameters/gui); off, nothing here runs.
use crate::console::{self, Fb};
use crate::smp;
use alloc::string::String;
use alloc::vec::Vec;
use alloc::{format, vec};
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use spin::Mutex;

pub static ON: AtomicBool = AtomicBool::new(false);
static ROUTE: AtomicUsize = AtomicUsize::new(AGENT);

/// Panels (surface indices). T76b fills LEFT, EVENTS, NET and FILES with real content.
pub const LEFT: usize = 0;
pub const EVENTS: usize = 1;
pub const NET: usize = 2;
pub const FILES: usize = 3;
pub const TABS: usize = 4;
pub const AGENT: usize = 5;
pub const SHELL: usize = 6;
pub const LOG: usize = 7;
const N: usize = 8;
const TAB_NAMES: [&str; 3] = ["agent", "shell", "log"];

const LH: usize = 16;
const BG: u32 = 0x0B0B0D;
const FG: u32 = 0xECEAE6;
const GRAY: u32 = 0x6B6B6B;
const ACCENT: u32 = 0xC6140A; // the logo red
const PROMPT_FG: u32 = 0xC6140A;

pub fn on() -> bool {
    ON.load(Relaxed)
}

#[derive(Clone, Copy, PartialEq)]
pub struct Cell {
    pub ch: char,
    pub fg: u32,
    pub bg: u32,
    pub bold: bool,
}

/// Drawing primitives, in pixels inside the surface. Bar fills num/den of its width; Spark scales its samples to
/// `top` (0: the largest sample), one column per sample, newest on the right.
pub enum Prim {
    Rect { x: usize, y: usize, w: usize, h: usize, c: u32 },
    Bar { x: usize, y: usize, w: usize, h: usize, num: u32, den: u32, c: u32 },
    Spark { x: usize, y: usize, w: usize, h: usize, v: Vec<u32>, top: u32, c: u32 },
    Line { x0: usize, y0: usize, x1: usize, y1: usize, c: u32 },
}

impl Prim {
    fn bbox(&self) -> (usize, usize, usize, usize) {
        match *self {
            Prim::Rect { x, y, w, h, .. } | Prim::Bar { x, y, w, h, .. } | Prim::Spark { x, y, w, h, .. } => (x, y, x + w, y + h),
            Prim::Line { x0, y0, x1, y1, .. } => (x0.min(x1), y0.min(y1), x0.max(x1) + 1, y0.max(y1) + 1),
        }
    }
}

/// A panel: origin in screen pixels, a cols x rows cell grid, primitives, a text cursor and the damaged cells
/// (col0, row0, col1, row1), end exclusive.
pub struct Surface {
    pub x: usize,
    pub y: usize,
    pub cols: usize,
    pub rows: usize,
    pub bg: u32,
    cells: Vec<Cell>,
    cx: usize,
    cy: usize,
    prims: Vec<Option<Prim>>,
    dmg: Option<(usize, usize, usize, usize)>,
    /// rows scrolled so far (T76b: a mark survives scrolling)
    scrolls: usize,
}

impl Surface {
    fn new(x: usize, y: usize, cols: usize, rows: usize) -> Self {
        let blank = Cell { ch: ' ', fg: FG, bg: BG, bold: false };
        Surface { x, y, cols, rows, bg: BG, cells: vec![blank; cols * rows], cx: 0, cy: 0, prims: Vec::new(), dmg: None, scrolls: 0 }
    }

    fn blank(&self) -> Cell {
        Cell { ch: ' ', fg: FG, bg: self.bg, bold: false }
    }

    /// Mark cells c0..c1 x r0..r1 for the next frame (clipped to the grid).
    pub fn damage(&mut self, c0: usize, r0: usize, c1: usize, r1: usize) {
        let (c1, r1) = (c1.min(self.cols), r1.min(self.rows));
        if c0 >= c1 || r0 >= r1 {
            return;
        }
        self.dmg = Some(match self.dmg {
            Some((a, b, c, d)) => (a.min(c0), b.min(r0), c.max(c1), d.max(r1)),
            None => (c0, r0, c1, r1),
        });
    }

    pub fn damage_all(&mut self) {
        self.damage(0, 0, self.cols, self.rows);
    }

    /// Set one cell; damage only if it changed. Outside the grid: nothing.
    pub fn set(&mut self, col: usize, row: usize, c: Cell) {
        if col < self.cols && row < self.rows && self.cells[row * self.cols + col] != c {
            self.cells[row * self.cols + col] = c;
            self.damage(col, row, col + 1, row + 1);
        }
    }

    /// Text at (col, row), clipped at the right edge, no wrap.
    pub fn text(&mut self, col: usize, row: usize, s: &str, fg: u32, bold: bool) {
        for (i, ch) in s.chars().enumerate() {
            self.set(col + i, row, Cell { ch, fg, bg: self.bg, bold });
        }
    }

    /// Blank row `row` from column `col` to the end.
    pub fn clear_row(&mut self, col: usize, row: usize) {
        for c in col..self.cols {
            let b = self.blank();
            self.set(c, row, b);
        }
    }

    /// Replace primitive slot i (None removes it); the old and the new area are damaged.
    pub fn prim(&mut self, i: usize, p: Option<Prim>) {
        if self.prims.len() <= i {
            self.prims.resize_with(i + 1, || None);
        }
        for b in [self.prims[i].as_ref().map(Prim::bbox), p.as_ref().map(Prim::bbox)].into_iter().flatten() {
            let cw = console::cell_w();
            self.damage(b.0 / cw, b.1 / LH, b.2.div_ceil(cw), b.3.div_ceil(LH));
        }
        self.prims[i] = p;
    }

    /// Everything blank, cursor home, no primitives.
    pub fn clear(&mut self) {
        let b = self.blank();
        self.cells.fill(b);
        self.prims.clear();
        (self.cx, self.cy) = (0, 0);
        self.damage_all();
    }

    // ---- terminal behaviour (console tabs) ----

    pub fn put(&mut self, ch: char, fg: u32, bold: bool) {
        if self.cx >= self.cols {
            self.newline();
        }
        let (x, y) = (self.cx, self.cy);
        self.set(x, y, Cell { ch, fg, bg: self.bg, bold });
        self.cx += 1;
    }

    /// Next line; at the bottom the grid scrolls one row up (the whole surface is damaged).
    pub fn newline(&mut self) {
        self.cx = 0;
        if self.cy + 1 < self.rows {
            self.cy += 1;
            return;
        }
        if self.rows == 0 {
            return;
        }
        self.scrolls += 1;
        self.cells.rotate_left(self.cols);
        let b = self.blank();
        let n = self.cells.len();
        self.cells[n - self.cols..].fill(b);
        self.damage_all();
    }

    pub fn backspace(&mut self) {
        if self.cx > 0 {
            self.cx -= 1;
            let (b, x, y) = (self.blank(), self.cx, self.cy);
            self.set(x, y, b);
        }
    }

    /// T76b: blank from (col, row) (taken when `scrolls` was the scroll count) to the cursor row, cursor back there.
    fn erase_from(&mut self, col: usize, row: usize, scrolls: usize) {
        let up = self.scrolls - scrolls;
        let (col, row) = if up > row { (0, 0) } else { (col, row - up) };
        let end = ((self.cy + 1) * self.cols).min(self.cells.len());
        let b = self.blank();
        for i in (row * self.cols + col).min(end)..end {
            self.cells[i] = b;
        }
        self.damage(0, row, self.cols, self.cy + 1);
        (self.cx, self.cy) = (col, row);
    }

    /// A whole line of text (wraps), then a newline.
    fn line(&mut self, s: &str, fg: u32) {
        s.chars().for_each(|ch| self.put(ch, fg, false));
        self.newline();
    }
}

struct Gs {
    fb: Fb,
    s: Vec<Surface>,
    /// the console tab shown
    view: usize,
    wide: bool,
    /// the 1 px rules between panels: (x, y, w, h)
    rules: Vec<(usize, usize, usize, usize)>,
    full: bool,
    last_frame: u64,
    last_gauge: u64,
    frames: u64,
    full_frames: u64,
    pixels: u64,
    last_us: u64,
    max_us: u64,
    /// TSC ticks spent in tick() (frames and gauges) since the GUI went on, and when it went on
    cpu: u64,
    since: u64,
    /// wall clock: Unix seconds and TSC at enable
    t0: (u64, u64),
    /// the samples the sparkline shows now
    spark: Vec<u32>,
    /// T76b: who draws each side panel; the WASI runner's update time and failures in a row; /bin/gspanel found
    own: [Own; 4],
    wasi_us: [(u64, u64); 4],
    fails: [u8; 4],
    wasi_ok: Option<bool>,
    /// native update cost per panel: last and max microseconds
    upd: [(u64, u64); 4],
    /// per CPU: busy TSC ticks in the current second, busy % of the last seconds
    busy: Vec<u64>,
    load: Vec<Vec<u32>>,
    last_sec: u64,
    /// network: the byte counters at the last second, rx and tx bytes per second
    net0: Option<(u64, u64)>,
    rx: Vec<u32>,
    tx: Vec<u32>,
    /// what the events and files panels show: (log lines, counts, on), the listing generation
    ev: Option<(usize, [u64; 4], bool)>,
    dir: u64,
    /// client stream: commands applied, writes refused, the last refusal, the last and max write cost in us
    cmds: u64,
    refused: u64,
    why: String,
    cl_us: (u64, u64),
    /// where the shell's last prompt started: (tab, col, row, scrolls)
    mark: (usize, usize, usize, usize),
}

unsafe impl Send for Gs {}

static GS: Mutex<Option<Gs>> = Mutex::new(None);
/// Decode tok/s x 100 of the last generations (llm::print_speed), oldest first.
static TOKS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

fn fill(fb: &Fb, x: usize, y: usize, w: usize, h: usize, c: u32) {
    for r in y..y + h {
        let row = unsafe { core::slice::from_raw_parts_mut(fb.addr.add(r * fb.pitch + x * 4) as *mut u32, w) };
        row.fill(c);
    }
}

/// One pixel if it lies in the clip rectangle (x0, y0, x1, y1).
fn px(fb: &Fb, clip: (usize, usize, usize, usize), x: usize, y: usize, c: u32) {
    if x >= clip.0 && x < clip.2 && y >= clip.1 && y < clip.3 {
        unsafe { (fb.addr.add(y * fb.pitch + x * 4) as *mut u32).write_volatile(c) };
    }
}

/// Fill a rectangle intersected with the clip.
fn fill_clip(fb: &Fb, clip: (usize, usize, usize, usize), x: usize, y: usize, w: usize, h: usize, c: u32) {
    let (x0, y0, x1, y1) = (x.max(clip.0), y.max(clip.1), (x + w).min(clip.2), (y + h).min(clip.3));
    if x0 < x1 && y0 < y1 {
        fill(fb, x0, y0, x1 - x0, y1 - y0, c);
    }
}

fn draw_prim(fb: &Fb, clip: (usize, usize, usize, usize), ox: usize, oy: usize, p: &Prim) {
    match *p {
        Prim::Rect { x, y, w, h, c } => fill_clip(fb, clip, ox + x, oy + y, w, h, c),
        Prim::Bar { x, y, w, h, num, den, c } => {
            let k = (w as u64 * num.min(den) as u64 / den.max(1) as u64) as usize;
            fill_clip(fb, clip, ox + x, oy + y, k, h, c);
            fill_clip(fb, clip, ox + x + k, oy + y, w - k, h, 0x26262A);
        }
        Prim::Spark { x, y, w, h, ref v, top, c } => {
            let top = if top > 0 { top } else { v.iter().copied().max().unwrap_or(0).max(1) } as u64;
            let n = v.len().min(w);
            for (i, &s) in v[v.len() - n..].iter().enumerate() {
                let bh = ((s.min(top as u32) as u64 * h as u64 / top) as usize).max(1);
                fill_clip(fb, clip, ox + x + w - n + i, oy + y + h - bh, 1, bh, c);
            }
        }
        Prim::Line { x0, y0, x1, y1, c } => {
            // Bresenham
            let (mut x, mut y) = (x0 as isize, y0 as isize);
            let (dx, dy) = ((x1 as isize - x).abs(), -(y1 as isize - y).abs());
            let (sx, sy) = (if x < x1 as isize { 1 } else { -1 }, if y < y1 as isize { 1 } else { -1 });
            let mut e = dx + dy;
            loop {
                px(fb, clip, ox + x as usize, oy + y as usize, c);
                if x == x1 as isize && y == y1 as isize {
                    break;
                }
                let e2 = 2 * e;
                if e2 >= dy {
                    e += dy;
                    x += sx;
                }
                if e2 <= dx {
                    e += dx;
                    y += sy;
                }
            }
        }
    }
}

impl Gs {
    fn visible(&self, i: usize) -> bool {
        self.s[i].cols > 0 && self.s[i].rows > 0 && (i < AGENT || i == self.view)
    }

    /// Redraw the damaged cells of the visible surfaces (everything after a layout or view change); returns the
    /// pixels drawn.
    fn flush(&mut self) -> u64 {
        let cw = console::cell_w();
        let mut n = 0u64;
        if self.full {
            fill(&self.fb, 0, 0, self.fb.width, self.fb.height, BG);
            for &(x, y, w, h) in &self.rules {
                fill(&self.fb, x, y, w, h, ACCENT);
            }
            n += (self.fb.width * self.fb.height) as u64;
            self.full = false;
        }
        for i in 0..N {
            if !self.visible(i) {
                continue;
            }
            let s = &mut self.s[i];
            let Some((c0, r0, c1, r1)) = s.dmg.take() else { continue };
            let clip = (s.x + c0 * cw, s.y + r0 * LH, s.x + c1 * cw, s.y + r1 * LH);
            fill(&self.fb, clip.0, clip.1, clip.2 - clip.0, clip.3 - clip.1, s.bg);
            for p in s.prims.iter().flatten() {
                draw_prim(&self.fb, clip, s.x, s.y, p);
            }
            for r in r0..r1 {
                for c in c0..c1 {
                    let cell = s.cells[r * s.cols + c];
                    if cell.ch != ' ' || cell.bg != s.bg {
                        console::glyph(&self.fb, s.x + c * cw, s.y + r * LH, cell.ch, cell.fg, cell.bg, cell.bold);
                    }
                }
            }
            n += ((clip.2 - clip.0) * (clip.3 - clip.1)) as u64;
        }
        n
    }

    fn dirty(&self) -> bool {
        self.full || (0..N).any(|i| self.visible(i) && self.s[i].dmg.is_some())
    }

    /// One timed frame (counted in /proc/gs).
    fn frame(&mut self) -> u64 {
        let t = smp::rdtsc();
        let full = self.full;
        self.pixels += self.flush();
        let dt = smp::rdtsc() - t;
        self.last_frame = t;
        self.frames += 1;
        self.full_frames += full as u64;
        self.last_us = smp::tsc_to_us(dt);
        self.max_us = self.max_us.max(self.last_us);
        dt
    }

    fn tabs(&mut self) {
        let view = self.view;
        let s = &mut self.s[TABS];
        let mut col = 1;
        for (k, name) in TAB_NAMES.iter().enumerate() {
            let on = AGENT + k == view;
            let (fg, bg) = if on { (0xFFFFFF, ACCENT) } else { (GRAY, s.bg) };
            for (j, ch) in format!(" {} ", name).chars().enumerate() {
                s.set(col + j, 0, Cell { ch, fg, bg, bold: on });
            }
            col += name.len() + 3;
        }
        let hint = "F1 F2 F3";
        if s.cols > col + hint.len() + 1 {
            s.text(s.cols - hint.len() - 1, 0, hint, GRAY, false);
        }
    }

    /// Every 1/10 s: sample which CPUs a generation keeps busy. Every second: the native panels (the ones no client
    /// took), each timed for /proc/gs.
    fn gauges(&mut self, now: u64) {
        let dt = if self.last_gauge == 0 { 0 } else { now - self.last_gauge };
        self.last_gauge = now;
        if smp::GEN.load(Relaxed) {
            self.busy.iter_mut().take(smp::threads() as usize).for_each(|b| *b += dt);
        }
        let hz = smp::TSC_HZ.load(Relaxed).max(1);
        let win = now - self.last_sec;
        let sec = self.last_sec == 0 || win >= hz;
        if sec {
            for (b, l) in self.busy.iter_mut().zip(self.load.iter_mut()) {
                push(l, if self.last_sec == 0 { 0 } else { (*b * 100 / win.max(1)).min(100) as u32 }, 64);
                *b = 0;
            }
            self.last_sec = now;
        }
        for p in [LEFT, EVENTS, NET, FILES] {
            if self.own[p] != Own::Kernel || self.s[p].cols == 0 || !(sec || p == FILES) {
                continue;
            }
            let t = smp::rdtsc();
            let drew = match p {
                LEFT => self.left(now),
                EVENTS => self.events(),
                NET => self.net(win, hz),
                _ => self.files(),
            };
            if drew {
                let us = smp::tsc_to_us(smp::rdtsc() - t);
                self.upd[p] = (us, self.upd[p].1.max(us));
            }
        }
    }

    /// The system panel: clock, uptime, per-CPU load sparklines, RAM bar, decode tok/s sparkline, kernel heap bar.
    fn left(&mut self, now: u64) -> bool {
        let cw = console::cell_w();
        let up = crate::log::ms_since_boot() / 1000;
        let t = self.t0.0 + smp::tsc_to_us(now - self.t0.1) / 1_000_000;
        let toks = TOKS.lock().clone();
        let s = &mut self.s[LEFT];
        let w = (s.cols - 2) * cw;
        let d = crate::agentd::date(t);
        s.text(1, 2, &format!("{} UTC", d.split(' ').next().unwrap_or("")), FG, false);
        s.text(1, 3, &format!("{}:{:02}", d.split(' ').nth(1).unwrap_or(""), t % 60), FG, true);
        s.text(1, 5, "uptime", GRAY, false);
        s.text(1, 6, &format!("{} h {:02} min {:02} s", up / 3600, up / 60 % 60, up % 60), FG, false);
        // shortcut: at most 16 CPUs (or what fits) get a row; a bigger machine shows its first ones
        let k = self.load.len().min(16).min(s.rows.saturating_sub(24));
        s.text(1, 8, &format!("cpu load, {} of {} cores", k, self.load.len()), GRAY, false);
        for (i, l) in self.load.iter().take(k).enumerate() {
            let r = 9 + i;
            s.text(1, r, &format!("{:>2}", i), GRAY, false);
            s.text(s.cols - 5, r, &format!("{:>3}%", l.last().copied().unwrap_or(0)), FG, false);
            let sw = (s.cols - 10) * cw;
            if !matches!(s.prims.get(10 + i), Some(Some(Prim::Spark { v, .. })) if v == l) {
                s.prim(10 + i, Some(Prim::Spark { x: 4 * cw, y: r * LH + 2, w: sw, h: LH - 4, v: l.clone(), top: 100, c: ACCENT }));
            }
        }
        let r = 10 + k;
        let (total, usable) = (crate::sys::TOTAL.load(Relaxed) >> 20, crate::sys::USABLE.load(Relaxed) >> 20);
        let used = total - usable.saturating_sub(crate::mem::used() >> 20);
        s.text(1, r, "memory", GRAY, false);
        s.text(1, r + 1, &format!("{} / {} MiB used  ", used, total), FG, false);
        if !matches!(s.prims.get(3), Some(Some(Prim::Bar { num, .. })) if *num == used as u32) {
            s.prim(3, Some(Prim::Bar { x: cw, y: (r + 2) * LH + 4, w, h: 8, num: used as u32, den: total.max(1) as u32, c: ACCENT }));
        }
        s.text(1, r + 4, "decode tok/s", GRAY, false);
        let last = toks.last().map_or(String::from("-"), |v| format!("{}.{:02}", v / 100, v % 100));
        s.clear_row(1, r + 5);
        s.text(1, r + 5, &last, FG, true);
        if self.spark != toks || s.prims.get(1).is_none_or(Option::is_none) {
            s.prim(0, Some(Prim::Rect { x: cw, y: (r + 6) * LH + 4, w, h: 3 * LH - 4, c: 0x16161A }));
            s.prim(1, Some(Prim::Spark { x: cw, y: (r + 6) * LH + 4, w, h: 3 * LH - 4, v: toks.clone(), top: 0, c: ACCENT }));
            self.spark = toks;
        }
        let (hu, hf) = (crate::mem::heap_used() as u64, crate::mem::heap_free() as u64);
        s.text(1, r + 10, "kernel heap", GRAY, false);
        s.text(1, r + 11, &format!("{} KiB / {} MiB  ", hu >> 10, (hu + hf) >> 20), FG, false);
        if !matches!(s.prims.get(2), Some(Some(Prim::Bar { num, .. })) if *num == (hu >> 16) as u32) {
            s.prim(2, Some(Prim::Bar { x: cw, y: (r + 12) * LH + 4, w, h: 8, num: (hu >> 16) as u32, den: ((hu + hf) >> 16) as u32, c: ACCENT }));
        }
        true
    }

    /// The events panel: switch, counts, the last lines of /proc/agentd/events (newest first), when they change.
    fn events(&mut self) -> bool {
        let s = &mut self.s[EVENTS];
        let mut lines = Vec::new();
        let (on, c, n) = crate::event::recent(s.rows.saturating_sub(7), |l| lines.push(String::from(l)));
        if self.ev == Some((n, c, on)) {
            return false;
        }
        self.ev = Some((n, c, on));
        for r in 2..s.rows {
            s.clear_row(0, r);
        }
        s.text(1, 2, if on { "events on" } else { "events off" }, if on { FG } else { GRAY }, true);
        s.text(1, 3, &format!("fired {}  rate-limited {}", c[0], c[1]), FG, false);
        s.text(1, 4, &format!("filtered {}  refused {}", c[2], c[3]), FG, false);
        if lines.is_empty() {
            s.text(1, 6, "no events yet", GRAY, false);
        }
        for (i, l) in lines.iter().enumerate() {
            // "[   12.345] text" -> "12s text"
            let (t, rest) = l.strip_prefix('[').and_then(|x| x.split_once(']')).unwrap_or(("", l));
            let t = t.trim().split('.').next().unwrap_or("");
            s.text(1, 6 + i, &format!("{}s{}", t, rest), FG, false);
        }
        true
    }

    /// The network panel: link, address, router, rx and tx bytes per second as sparklines.
    fn net(&mut self, win: u64, hz: u64) -> bool {
        let Some(n) = crate::net::panel() else { return false };
        let cw = console::cell_w();
        let s = &mut self.s[NET];
        let Some((lease, rx, tx)) = n else {
            s.text(1, 2, "no network device", GRAY, false);
            return true;
        };
        let (prx, ptx) = self.net0.unwrap_or((rx, tx));
        let per_s = |d: u64| (d * hz / win.max(1)).min(u32::MAX as u64) as u32;
        push(&mut self.rx, per_s(rx - prx), 64);
        push(&mut self.tx, per_s(tx - ptx), 64);
        self.net0 = Some((rx, tx));
        s.clear_row(1, 2);
        s.text(1, 2, if lease.is_some() { "eth0 up" } else { "eth0 dormant (no DHCP lease)" }, FG, true);
        s.clear_row(1, 3);
        s.clear_row(1, 4);
        if let Some(l) = lease {
            s.text(1, 3, &format!("inet {}", l.addr), FG, false);
            s.text(1, 4, &format!("gateway {}", l.router.map_or(String::from("none"), |r| format!("{}", r))), FG, false);
        }
        let w = (s.cols - 2) * cw;
        for (k, (name, v, tot)) in [("rx", &self.rx, rx), ("tx", &self.tx, tx)].into_iter().enumerate() {
            let r = 6 + 4 * k;
            s.clear_row(1, r);
            s.text(1, r, &format!("{} {}/s  total {}", name, bytes(*v.last().unwrap_or(&0) as u64), bytes(tot)), FG, false);
            s.prim(4 + k, Some(Prim::Rect { x: cw, y: (r + 1) * LH + 2, w, h: 2 * LH - 4, c: 0x16161A }));
            s.prim(6 + k, Some(Prim::Spark { x: cw, y: (r + 1) * LH + 2, w, h: 2 * LH - 4, v: v.clone(), top: 0, c: ACCENT }));
        }
        true
    }

    /// The file strip: the directory the shell or the agent last worked in, directories first, when it changes.
    fn files(&mut self) -> bool {
        let d = DIR.lock();
        if d.3 == self.dir {
            return false;
        }
        self.dir = d.3;
        let s = &mut self.s[FILES];
        s.clear_row(7, 0);
        s.text(7, 0, &d.0, FG, true);
        for r in 2..s.rows {
            s.clear_row(0, r);
        }
        let (cw, rows) = (26, s.rows.saturating_sub(2));
        let slots = (s.cols.saturating_sub(1) / cw).max(1) * rows;
        match &d.2 {
            Some(e) => s.text(1, 2, e, GRAY, false),
            None if d.1.is_empty() => s.text(1, 2, "(empty directory)", GRAY, false),
            None => {
                for (i, (name, dir, size)) in d.1.iter().enumerate() {
                    let (col, row) = (1 + i / rows * cw, 2 + i % rows);
                    if i + 1 == slots && d.1.len() > slots {
                        s.text(col, row, &format!("+{} more", d.1.len() - i), GRAY, false);
                        break;
                    }
                    let n: String = name.chars().take(cw - 9).collect();
                    if *dir {
                        s.text(col, row, &format!("{}/", n), ACCENT, true);
                    } else {
                        s.text(col, row, &format!("{:<w$}{:>7}", n, bytes(*size), w = cw - 9), FG, false);
                    }
                }
            }
        }
        true
    }

    /// A side panel back to its native content (enable, a client's `release`): blank, title, redrawn next second.
    fn native(&mut self, p: usize) {
        let cw = console::cell_w();
        let s = &mut self.s[p];
        s.clear();
        s.text(1, 0, ["SYSTEM", "EVENTS", "NETWORK", "FILES"][p], ACCENT, true);
        let x1 = (s.cols.max(2) - 1) * cw;
        s.prim(9, Some(Prim::Line { x0: cw, y0: LH + 3, x1, y1: LH + 3, c: 0x3A3A3A }));
        self.own[p] = if WASI_PANELS.contains(&p) && self.wasi_ok != Some(false) { Own::Wasi } else { Own::Kernel };
        self.fails[p] = 0;
        match p {
            LEFT => self.spark.clear(),
            EVENTS => self.ev = None,
            FILES => self.dir = u64::MAX,
            _ => {}
        }
        self.last_sec = 0; // next tick
    }
}

/// Append v, keep the last n.
fn push(l: &mut Vec<u32>, v: u32, n: usize) {
    if l.len() == n {
        l.remove(0);
    }
    l.push(v);
}

/// 1234567 -> "1.2M" (binary units, short for the panels)
fn bytes(n: u64) -> String {
    match n {
        0..1024 => format!("{}B", n),
        1024..1048576 => format!("{}.{}K", n >> 10, (n & 1023) * 10 >> 10),
        1048576..1073741824 => format!("{}.{}M", n >> 20, (n >> 10 & 1023) * 10 >> 10),
        _ => format!("{}.{}G", n >> 30, (n >> 20 & 1023) * 10 >> 10),
    }
}

/// Who draws a side panel: the kernel's native code, the WASI runner (/bin/gspanel, at the idle prompt), or a client
/// that wrote to /dev/gs/<panel> (until its `release`).
#[derive(Clone, Copy, PartialEq)]
enum Own {
    Kernel,
    Wasi,
    Client,
}

impl Own {
    fn name(self) -> &'static str {
        match self {
            Own::Kernel => "kernel",
            Own::Wasi => "wasi (/bin/gspanel, the kernel runs it)",
            Own::Client => "client (`release` gives it back)",
        }
    }
}

/// T76b: the panels a WASI program fills (events, files: they change with commands and turns, so a run a second at
/// the idle prompt keeps them current). Left and net change during generations and stay native (docs/research/T76_GUI.md).
const WASI_PANELS: [usize; 2] = [EVENTS, FILES];
/// The runner's own writes do not make the panel a client's.
static RUNNER: AtomicBool = AtomicBool::new(false);
static LAST_RUN: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// A WASI panel that fails this many runs in a row goes back to the native code.
const FAILS: u8 = 3;

/// At the idle shell prompt (shell::readline, nothing typed): once a second, run /bin/gspanel for each panel the
/// WASI runner owns. A failing, slow (budget) or missing program puts the panel back on the native code.
pub fn idle() {
    let now = smp::rdtsc();
    if !on() || now - LAST_RUN.load(Relaxed) < smp::TSC_HZ.load(Relaxed) {
        return;
    }
    LAST_RUN.store(now, Relaxed);
    let todo: Vec<usize> = match GS.lock().as_ref() {
        Some(g) => WASI_PANELS.into_iter().filter(|&p| g.own[p] == Own::Wasi && g.s[p].cols > 0).collect(),
        None => return,
    };
    if todo.is_empty() {
        return;
    }
    let ok = GS.lock().as_ref().and_then(|g| g.wasi_ok);
    let ok = ok.unwrap_or_else(|| {
        let found = crate::fs::entry("/bin/gspanel.wasm").is_ok();
        if !found {
            // the log ring only: a console line here would land after the idle prompt
            crate::log::record(b'I', "gs:   no /bin/gspanel.wasm: the events and files panels are drawn by the kernel");
        }
        found
    });
    for p in todo {
        let t = smp::rdtsc();
        let r = if ok {
            RUNNER.store(true, Relaxed);
            let r = crate::wasm::panel_run(PANELS[p]);
            RUNNER.store(false, Relaxed);
            r
        } else {
            Err(String::new())
        };
        let dt = smp::rdtsc() - t;
        let us = smp::tsc_to_us(dt);
        let mut l = GS.lock();
        let Some(g) = l.as_mut() else { return };
        g.cpu += dt; // the runner is server time too
        g.wasi_ok = Some(ok);
        if r.is_ok() {
            g.fails[p] = 0;
            g.wasi_us[p] = (us, g.wasi_us[p].1.max(us));
            continue;
        }
        g.fails[p] += 1;
        if !ok || g.fails[p] >= FAILS {
            g.native(p);
            g.own[p] = Own::Kernel;
            if ok {
                g.why = format!("gspanel {}: {} (the kernel draws the panel now)", PANELS[p], r.err().unwrap_or_default());
            }
        }
    }
}

/// The file strip's directory: (path, entries sorted dirs first, the error if it could not be listed, generation).
static DIR: Mutex<(String, Vec<(String, bool, u64)>, Option<&'static str>, u64)> = Mutex::new((String::new(), Vec::new(), None, 0));

/// T76b: the shell or the agent worked in `path` (`ls` of a directory, or a file read, written or removed: its
/// directory). ringzero has no cd, so this is the "current directory" the file strip follows. Lists it now, in the
/// caller's context (a disk read never runs inside a frame).
pub fn worked_in(path: &str, is_dir: bool) {
    if on() && !path.starts_with("/dev/gs") {
        list_dir(path, is_dir);
    }
}

fn list_dir(path: &str, is_dir: bool) {
    let Ok(p) = crate::fs::canon(path) else { return };
    let d = if is_dir { p } else { String::from(p.rsplit_once('/').map_or("/", |(a, _)| if a.is_empty() { "/" } else { a })) };
    let (mut v, e) = match crate::fs::list(&d) {
        Ok(v) => (v, None),
        Err(e) => (Vec::new(), Some(e)),
    };
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase())));
    let mut g = DIR.lock();
    let n = g.3 + 1;
    *g = (d, v, e, n);
}

fn layout(fb: Fb) -> Gs {
    let cw = console::cell_w();
    let (w, h) = (fb.width, fb.height);
    let wide = w >= 1024 && h >= 768;
    let (m, g) = (4, 8); // screen margin, gap between panels (the rule sits in its middle)
    let side = |cols: usize| if wide { cols * cw } else { 0 };
    let (lw, rw) = (side(26), side(30));
    let files_h = if wide { 6 } else { 4 } * LH;
    let files_y = h - m - files_h;
    let top_h = files_y - g - m;
    let cx = if wide { m + lw + g } else { m };
    let cxe = if wide { w - m - rw - g } else { w - m };
    let ccols = (cxe - cx) / cw;
    let crows = (top_h - LH - g) / LH;
    let mut s = Vec::new();
    s.push(Surface::new(m, m, lw / cw, top_h / LH)); // LEFT
    let rx = w - m - rw;
    let er = top_h / LH / 2;
    s.push(Surface::new(rx, m, rw / cw, er)); // EVENTS
    s.push(Surface::new(rx, m + er * LH + g, rw / cw, (top_h - er * LH - g) / LH)); // NET
    s.push(Surface::new(m, files_y, (w - 2 * m) / cw, files_h / LH)); // FILES
    s.push(Surface::new(cx, m, ccols, 1)); // TABS
    for _ in 0..3 {
        s.push(Surface::new(cx, m + LH + g, ccols, crows)); // AGENT, SHELL, LOG
    }
    let mut rules = vec![(m, files_y - g / 2, w - 2 * m, 1), (cx, m + LH + g / 2, ccols * cw, 1)];
    if wide {
        rules.push((m + lw + g / 2, m, 1, top_h));
        rules.push((rx - g / 2, m, 1, top_h));
        rules.push((rx, m + er * LH + g / 2, rw, 1));
    }
    let now = smp::rdtsc();
    let cpus = smp::MAX_THREADS.load(Relaxed) as usize;
    let mut g = Gs {
        fb, s, view: AGENT, wide, rules, full: true, last_frame: 0, last_gauge: 0, frames: 0, full_frames: 0, pixels: 0,
        last_us: 0, max_us: 0, cpu: 0, since: now, t0: (crate::sys::unix_time(), now), spark: Vec::new(),
        own: [Own::Kernel; 4], wasi_us: [(0, 0); 4], fails: [0; 4], wasi_ok: None, upd: [(0, 0); 4], busy: vec![0; cpus], load: vec![Vec::new(); cpus], last_sec: 0, net0: None,
        rx: Vec::new(), tx: Vec::new(), ev: None, dir: u64::MAX, cmds: 0, refused: 0, why: String::new(), cl_us: (0, 0),
        mark: (usize::MAX, 0, 0, 0),
    };
    for p in [LEFT, EVENTS, NET, FILES] {
        g.native(p);
    }
    g
}

/// Turn the GUI on: the screen is redrawn from the surfaces, the log tab starts with the kernel log ring.
pub fn enable() -> Result<(), &'static str> {
    if on() {
        return Ok(());
    }
    let fb = console::fb().filter(|f| f.bpp == 32).ok_or("no such device: no 32 bpp framebuffer")?;
    if fb.width < 640 || fb.height < 400 {
        return Err("no such device: the framebuffer is smaller than 640x400");
    }
    let mut lines = Vec::new();
    crate::log::last(usize::MAX, |l| lines.push(String::from(l)));
    list_dir("/", true); // the file strip starts at /
    let mut g = layout(fb);
    for l in &lines {
        g.s[LOG].line(l, FG);
    }
    g.tabs();
    g.gauges(smp::rdtsc());
    *GS.lock() = Some(g);
    ROUTE.store(AGENT, Relaxed);
    ON.store(true, Relaxed);
    tick();
    Ok(())
}

/// Back to the raw console (blank screen, text from the top).
pub fn disable() {
    if ON.swap(false, Relaxed) {
        *GS.lock() = None;
        console::fb_reset();
    }
}

/// Called from console writes and the shell's input poll: a frame when something is damaged and the last one is
/// 1/60 s old, gauges every 1/10 s. try_lock: never waits on itself.
pub fn tick() {
    if !on() {
        return;
    }
    let Some(mut l) = GS.try_lock() else { return };
    let Some(g) = l.as_mut() else { return };
    let now = smp::rdtsc();
    let hz = smp::TSC_HZ.load(Relaxed);
    if now - g.last_gauge >= hz / 10 {
        g.gauges(now);
    }
    if g.dirty() && now - g.last_frame >= hz / 60 {
        g.frame();
    }
    g.cpu += smp::rdtsc() - now;
}

fn with_route(f: impl FnOnce(&mut Surface)) {
    if let Some(g) = GS.lock().as_mut() {
        f(&mut g.s[ROUTE.load(Relaxed)]);
    }
}

/// Console output (console.rs, inside its lock) into the route tab.
pub fn put(ch: char, fg: u32, bold: bool) {
    with_route(|s| s.put(ch, fg, bold));
}

pub fn newline() {
    with_route(Surface::newline);
}

pub fn backspace() {
    with_route(Surface::backspace);
}

pub fn clear() {
    with_route(Surface::clear);
}

/// Send console output to tab t (AGENT, SHELL, LOG); returns the previous route.
pub fn route(t: usize) -> usize {
    ROUTE.swap(t, Relaxed)
}

/// Show tab t.
pub fn show(t: usize) {
    if let Some(g) = GS.lock().as_mut() {
        if g.view != t {
            g.view = t;
            g.s[t].damage_all();
            g.tabs();
        }
    }
}

/// Typing shows the tab the prompt is in.
pub fn follow() {
    if on() {
        show(ROUTE.load(Relaxed));
    }
}

/// The shell is about to print its prompt (shell::show_prompt): remember where, in the route tab.
pub fn mark() {
    if let Some(g) = GS.lock().as_mut() {
        let t = ROUTE.load(Relaxed);
        let s = &g.s[t];
        g.mark = (t, s.cx, s.cy, s.scrolls);
    }
}

/// The shell starts a line in tab t: route and view go there. When the prompt was in another tab, the prompt and
/// the line move: T76b takes them out of the old tab (from the mark on) and writes them into t, so the line shows
/// once (the serial console has it once already).
pub fn enter(t: usize, prompt: &str, line: &str) {
    if !on() {
        return;
    }
    let old = route(t);
    if old != t {
        if let Some(g) = GS.lock().as_mut() {
            let (mt, col, row, sc) = g.mark;
            if mt == old {
                g.s[old].erase_from(col, row, sc);
            }
            let s = &mut g.s[t];
            s.newline();
            prompt.chars().for_each(|ch| s.put(ch, PROMPT_FG, true));
            s.line(line, FG);
        }
    }
    show(t);
}

/// llm::print_speed: decode tok/s x 100 of a generation, for the left panel.
pub fn note_toks(v: u64) {
    let mut t = TOKS.lock();
    if t.len() == 64 {
        t.remove(0);
    }
    t.push(v.min(u32::MAX as u64) as u32);
}

// ---- T76b: the client command stream, /dev/gs/<panel> ----

/// The panels a client can draw on, by their /dev/gs name.
pub const PANELS: [&str; 4] = ["left", "events", "net", "files"];
/// Primitive slots a client can use (0..SLOTS), bytes per write, commands per write, values per sparkline.
const SLOTS: usize = 32;
const WRITE_MAX: usize = 16 << 10;
const CMD_MAX: usize = 512;
const SPARK_MAX: usize = 1024;

const E_OFF: &str = "no such device: the GUI is off (/sys/module/ringzero/parameters/gui)";
const E_BIG: &str = "invalid argument: a /dev/gs write takes at most 16 KiB and 512 commands";
const E_UTF8: &str = "invalid argument: a /dev/gs command stream is UTF-8 text";
const E_CMD: &str = "invalid argument: unknown /dev/gs command (text bold rect bar spark line del clear release)";
const E_ARGS: &str = "invalid argument: wrong number of /dev/gs arguments (cat the panel file for the format)";
const E_NUM: &str = "invalid argument: a /dev/gs number is out of range (0 to 65535, slots 0 to 31)";
const E_COLOR: &str = "invalid argument: a /dev/gs color is 6 hex digits RRGGBB";

enum Cmd {
    Clear(Option<usize>),
    Text(usize, usize, u32, bool, String),
    Prim(usize, Option<Prim>),
    Release,
}

fn num(w: Option<&str>) -> Result<usize, &'static str> {
    w.ok_or(E_ARGS)?.parse::<u16>().map(usize::from).map_err(|_| E_NUM)
}

fn slot(w: Option<&str>) -> Result<usize, &'static str> {
    num(w).and_then(|v| if v < SLOTS { Ok(v) } else { Err(E_NUM) })
}

fn color(w: Option<&str>) -> Result<u32, &'static str> {
    let w = w.ok_or(E_ARGS)?;
    if w.len() != 6 {
        return Err(E_COLOR);
    }
    u32::from_str_radix(w, 16).map_err(|_| E_COLOR)
}

/// One line of the stream: Ok(None) for a blank line or a `#` comment. Numbers are 0..65535 pixels or cells, so no
/// size can overflow; the frame clips every primitive to the panel's damaged cells, text to its grid.
fn parse(line: &str) -> Result<Option<Cmd>, &'static str> {
    let t = line.trim_start(); // trailing spaces stay: a padded text row overwrites what was there
    let t = t.strip_suffix('\r').unwrap_or(t);
    if t.trim().is_empty() || t.starts_with('#') {
        return Ok(None);
    }
    let (op, rest) = t.split_once(' ').unwrap_or((t, ""));
    if op == "text" || op == "bold" {
        let mut w = rest.splitn(4, ' ');
        let (col, row, c) = (num(w.next())?, num(w.next())?, color(w.next())?);
        let s = w.next().unwrap_or("").chars().take(512).map(|ch| if ch.is_control() { ' ' } else { ch }).collect();
        return Ok(Some(Cmd::Text(col, row, c, op == "bold", s)));
    }
    let mut w = rest.split_ascii_whitespace();
    let cmd = match op {
        "clear" => Cmd::Clear(match w.next() {
            None => None,
            r => Some(num(r)?),
        }),
        "release" => Cmd::Release,
        "del" => Cmd::Prim(slot(w.next())?, None),
        "rect" => {
            let (i, x, y, w_, h, c) = (slot(w.next())?, num(w.next())?, num(w.next())?, num(w.next())?, num(w.next())?, color(w.next())?);
            Cmd::Prim(i, Some(Prim::Rect { x, y, w: w_, h, c }))
        }
        "bar" => {
            let (i, x, y, w_, h) = (slot(w.next())?, num(w.next())?, num(w.next())?, num(w.next())?, num(w.next())?);
            let (num_, den, c) = (num(w.next())? as u32, num(w.next())? as u32, color(w.next())?);
            Cmd::Prim(i, Some(Prim::Bar { x, y, w: w_, h, num: num_, den, c }))
        }
        "line" => {
            let (i, x0, y0, x1, y1, c) = (slot(w.next())?, num(w.next())?, num(w.next())?, num(w.next())?, num(w.next())?, color(w.next())?);
            Cmd::Prim(i, Some(Prim::Line { x0, y0, x1, y1, c }))
        }
        "spark" => {
            let (i, x, y, w_, h) = (slot(w.next())?, num(w.next())?, num(w.next())?, num(w.next())?, num(w.next())?);
            let (c, top) = (color(w.next())?, num(w.next())? as u32);
            let v = w.next().ok_or(E_ARGS)?.split(',').map(|x| x.parse::<u32>().map_err(|_| E_NUM)).collect::<Result<Vec<_>, _>>()?;
            if v.len() > SPARK_MAX {
                return Err(E_ARGS);
            }
            Cmd::Prim(i, Some(Prim::Spark { x, y, w: w_, h, v, top, c }))
        }
        _ => return Err(E_CMD),
    };
    if w.next().is_some() {
        return Err(E_ARGS);
    }
    Ok(Some(cmd))
}

/// The panel index of a /dev/gs name.
pub fn panel(name: &str) -> Option<usize> {
    PANELS.iter().position(|p| *p == name)
}

/// A write to /dev/gs/<name> (the shell's !write, the agent's write_file, a WASI program's fd_write by lines).
pub fn write(name: &str, data: &[u8]) -> Result<(), &'static str> {
    write_to(panel(name).ok_or("not found")?, data)
}

/// The whole write is parsed first: a refused line (logged with its number in /proc/gs) changes nothing. The first
/// accepted write takes the panel from the kernel until a `release`.
pub fn write_to(p: usize, data: &[u8]) -> Result<(), &'static str> {
    if !on() {
        return Err(E_OFF);
    }
    let t = smp::rdtsc();
    let parsed = (|| {
        if data.len() > WRITE_MAX {
            return Err((0, E_BIG));
        }
        let s = core::str::from_utf8(data).map_err(|_| (0, E_UTF8))?;
        let mut v = Vec::new();
        for (i, l) in s.lines().enumerate() {
            if let Some(c) = parse(l).map_err(|e| (i + 1, e))? {
                v.push(c);
            }
            if v.len() > CMD_MAX {
                return Err((i + 1, E_BIG));
            }
        }
        Ok(v)
    })();
    let mut l = GS.lock();
    let g = l.as_mut().ok_or(E_OFF)?;
    let cmds = match parsed {
        Ok(v) => v,
        Err((n, e)) => {
            g.refused += 1;
            g.why = format!("/dev/gs/{} line {}: {}", PANELS[p], n, e);
            return Err(e);
        }
    };
    if !RUNNER.load(Relaxed) {
        g.own[p] = Own::Client;
    }
    g.cmds += cmds.len() as u64;
    for c in cmds {
        let s = &mut g.s[p];
        match c {
            Cmd::Clear(None) => s.clear(),
            Cmd::Clear(Some(r)) => s.clear_row(0, r),
            Cmd::Text(col, row, c, bold, txt) => s.text(col, row, &txt, c, bold),
            Cmd::Prim(i, pr) => s.prim(i, pr),
            Cmd::Release => g.native(p),
        }
    }
    let us = smp::tsc_to_us(smp::rdtsc() - t);
    g.cl_us = (us, g.cl_us.1.max(us));
    Ok(())
}

/// Reading /dev/gs/<name>: the panel's size, owner and the command format.
pub fn info(name: &str) -> Option<Vec<u8>> {
    let p = panel(name)?;
    let l = GS.lock();
    let mut o = format!("panel: {}\n", name);
    match l.as_ref() {
        None => o.push_str("size: none (the GUI is off)\n"),
        Some(g) => {
            let (s, cw) = (&g.s[p], console::cell_w());
            let _ = writeln!(o, "size: {} x {} cells, {} x {} pixels (cell {} x {})", s.cols, s.rows, s.cols * cw, s.rows * LH, cw, LH);
            let _ = writeln!(o, "owner: {}", g.own[p].name());
        }
    }
    o.push_str("commands, one per line (numbers 0 to 65535, pixels inside the panel, colors RRGGBB, SLOT 0 to 31):\n\
        text COL ROW RRGGBB TEXT\nbold COL ROW RRGGBB TEXT\nrect SLOT X Y W H RRGGBB\nbar SLOT X Y W H NUM DEN RRGGBB\n\
        spark SLOT X Y W H RRGGBB TOP V,V,... (TOP 0: the largest value)\nline SLOT X0 Y0 X1 Y1 RRGGBB\ndel SLOT\n\
        clear [ROW]\nrelease\n");
    Some(o.into_bytes())
}

/// /sys/module/ringzero/parameters/gui
pub const PARAM: &str = "module/ringzero/parameters/gui";

pub fn param_read() -> String {
    String::from(if on() { "Y" } else { "N" })
}

pub fn param_write(data: &[u8]) -> Result<(), &'static str> {
    match core::str::from_utf8(data).unwrap_or("").trim() {
        "Y" | "y" | "1" => enable(),
        "N" | "n" | "0" => Ok(disable()),
        _ => Err("invalid argument: gui takes Y or N"),
    }
}

/// /dev/fb0: what the framebuffer is and who has it.
pub fn fb0() -> Vec<u8> {
    let Some(f) = console::fb() else { return Vec::from("framebuffer: none\n") };
    format!("framebuffer: Limine linear\nsize: {}x{}\npitch: {}\nbpp: {}\nowner: {}\n", f.width, f.height, f.pitch, f.bpp,
        if on() { "GraphicServer (gui on, raw writes refused)" } else { "console" }).into_bytes()
}

/// /proc/gs
pub fn proc(o: &mut String) {
    let l = GS.lock();
    let Some(g) = l.as_ref() else {
        let _ = writeln!(o, "gui: off");
        return;
    };
    let wall = smp::tsc_to_us(smp::rdtsc() - g.since);
    let cpu = smp::tsc_to_us(g.cpu);
    let _ = writeln!(o, "gui: on\nframebuffer: {}x{} {} bpp, pitch {}", g.fb.width, g.fb.height, g.fb.bpp, g.fb.pitch);
    let _ = writeln!(o, "layout: {}", if g.wide { "wide (system, console, events, network, files)" } else { "narrow (console, files)" });
    let _ = writeln!(o, "view: {}\nroute: {}", TAB_NAMES[g.view - AGENT], TAB_NAMES[ROUTE.load(Relaxed) - AGENT]);
    let _ = writeln!(o, "frames: {} ({} full redraws)\ndamaged pixels: {}", g.frames, g.full_frames, g.pixels);
    let _ = writeln!(o, "frame time: last {} us, max {} us", g.last_us, g.max_us);
    let _ = writeln!(o, "server cpu: {} us of {} ms with the GUI on ({}.{:02} %)", cpu, wall / 1000,
        cpu * 100 / wall.max(1), cpu * 10_000 / wall.max(1) % 100);
    for p in [LEFT, EVENTS, NET, FILES] {
        let _ = writeln!(o, "panel {}: {}, native update last {} us, max {} us{}", PANELS[p], g.own[p].name(), g.upd[p].0, g.upd[p].1,
            if WASI_PANELS.contains(&p) { format!(", gspanel run last {} us, max {} us", g.wasi_us[p].0, g.wasi_us[p].1) } else { String::new() });
    }
    let _ = writeln!(o, "client stream: {} commands, {} writes refused, write time last {} us, max {} us", g.cmds, g.refused,
        g.cl_us.0, g.cl_us.1);
    if !g.why.is_empty() {
        let _ = writeln!(o, "last refused: {}", g.why);
    }
    let _ = writeln!(o, "files: {}", DIR.lock().0);
}

/// Kernel command line `gui.bench`: 100 full redraws and 100 one-token updates (6 cells in the agent tab),
/// median and max frame time in the kernel log.
pub fn bench() {
    let mut r = [[0u64; 100]; 2];
    for k in 0..2 {
        for i in 0..100 {
            let mut l = GS.lock();
            let Some(g) = l.as_mut() else { return };
            if k == 0 {
                g.full = true;
                for s in g.s.iter_mut() {
                    s.damage_all();
                }
            } else {
                let v = g.view;
                "token ".chars().for_each(|ch| g.s[v].put(ch, FG, false));
            }
            r[k][i] = smp::tsc_to_us(g.frame());
        }
    }
    if let Some(g) = GS.lock().as_mut() {
        let v = g.view;
        g.s[v].clear(); // the bench's tokens are not output
    }
    for (k, what) in ["full redraw", "one-token update"].iter().enumerate() {
        r[k].sort_unstable();
        crate::klog!(b'I', "gs:   bench {}: median {} us, max {} us (100 frames)", what, r[k][50], r[k][99]);
    }
}

/// Surface logic without a framebuffer (sysfs self-test): wrap, scroll, damage union and clipping, the switch's
/// argument check.
pub fn selftest() -> bool {
    let mut s = Surface::new(0, 0, 4, 2);
    "abcde".chars().for_each(|c| s.put(c, FG, false));
    let wrap = s.cells[4].ch == 'e' && s.cy == 1 && s.dmg == Some((0, 0, 4, 2));
    s.dmg = None;
    s.newline(); // scrolls: "e" moves to row 0
    let scroll = s.cells[0].ch == 'e' && s.cells[4].ch == ' ' && s.dmg == Some((0, 0, 4, 2));
    s.dmg = None;
    s.text(3, 1, "xyz", FG, false); // clipped at the edge
    let clip = s.cells[7].ch == 'x' && s.dmg == Some((3, 1, 4, 2));
    s.dmg = None;
    s.text(3, 1, "x", FG, false); // unchanged: no damage
    // T76b: a mark survives a scroll; the stream parser takes the documented forms and refuses the rest
    let clean = s.dmg.is_none();
    s.erase_from(0, 1, 0); // marked at row 1 before the scroll above: row 0 now
    let erase = s.cells.iter().all(|c| c.ch == ' ') && (s.cx, s.cy) == (0, 0);
    let ok = ["text 1 2 FF0000 hi there", "bold 0 0 00ff00 x", "rect 0 1 2 3 4 112233", "bar 31 0 0 10 2 3 4 ABCDEF",
        "spark 2 0 0 50 10 C6140A 0 1,2,3", "line 3 0 0 65535 9 000000", "del 4", "clear", "clear 3", "release", "", "# note"]
        .iter().all(|l| parse(l).is_ok());
    let bad = ["blit 0 0", "rect 32 0 0 1 1 000000", "rect 0 0 0 1 1 00000", "rect 0 0 0 1 65536 000000", "bar 0 0 0 1 1 1",
        "line 0 0 0 1 1 000000 9", "spark 0 0 0 1 1 000000 0 1,x", "text -1 0 000000 a", "del", "clear x"]
        .iter().all(|l| parse(l).is_err());
    wrap && scroll && clip && clean && param_write(b"maybe").is_err() && erase && ok && bad && write("nope", b"").is_err()
}
