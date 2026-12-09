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
/// the largest one, one column per sample, newest on the right.
pub enum Prim {
    Rect { x: usize, y: usize, w: usize, h: usize, c: u32 },
    Bar { x: usize, y: usize, w: usize, h: usize, num: u32, den: u32, c: u32 },
    Spark { x: usize, y: usize, w: usize, h: usize, v: Vec<u32>, c: u32 },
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
}

impl Surface {
    fn new(x: usize, y: usize, cols: usize, rows: usize) -> Self {
        let blank = Cell { ch: ' ', fg: FG, bg: BG, bold: false };
        Surface { x, y, cols, rows, bg: BG, cells: vec![blank; cols * rows], cx: 0, cy: 0, prims: Vec::new(), dmg: None }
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
        Prim::Spark { x, y, w, h, ref v, c } => {
            let top = v.iter().copied().max().unwrap_or(0).max(1) as u64;
            let n = v.len().min(w);
            for (i, &s) in v[v.len() - n..].iter().enumerate() {
                let bh = ((s as u64 * h as u64 / top) as usize).max(1);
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

    /// The native left panel (T76a): clock, uptime, decode tok/s and its sparkline.
    fn gauges(&mut self, now: u64) {
        self.last_gauge = now;
        let up = crate::log::ms_since_boot() / 1000;
        let t = self.t0.0 + smp::tsc_to_us(now - self.t0.1) / 1_000_000;
        let toks = TOKS.lock().clone();
        let s = &mut self.s[LEFT];
        if s.cols == 0 {
            return;
        }
        let d = crate::agentd::date(t);
        s.text(1, 2, &format!("{} UTC", d.split(' ').next().unwrap_or("")), FG, false);
        s.text(1, 3, &format!("{}:{:02}", d.split(' ').nth(1).unwrap_or(""), t % 60), FG, true);
        s.text(1, 5, "uptime", GRAY, false);
        s.text(1, 6, &format!("{} h {:02} min {:02} s", up / 3600, up / 60 % 60, up % 60), FG, false);
        s.text(1, 8, "decode tok/s", GRAY, false);
        let last = toks.last().map_or(String::from("-"), |v| format!("{}.{:02}", v / 100, v % 100));
        s.clear_row(1, 9);
        s.text(1, 9, &last, FG, true);
        if self.spark != toks || s.prims.is_empty() {
            let w = (s.cols - 2) * console::cell_w();
            s.prim(0, Some(Prim::Rect { x: console::cell_w(), y: 10 * LH + 4, w, h: 3 * LH - 4, c: 0x16161A }));
            s.prim(1, Some(Prim::Spark { x: console::cell_w(), y: 10 * LH + 4, w, h: 3 * LH - 4, v: toks.clone(), c: ACCENT }));
            self.spark = toks;
        }
        let (used, free) = (crate::mem::heap_used() as u64, crate::mem::heap_free() as u64);
        s.text(1, 14, "kernel heap", GRAY, false);
        s.text(1, 15, &format!("{} KiB / {} MiB  ", used >> 10, (used + free) >> 20), FG, false);
        let w = (s.cols - 2) * console::cell_w();
        let bar = Prim::Bar { x: console::cell_w(), y: 16 * LH + 4, w, h: 8, num: (used >> 16) as u32, den: ((used + free) >> 16) as u32, c: ACCENT };
        if !matches!(s.prims.get(2), Some(Some(Prim::Bar { num, .. })) if *num == (used >> 16) as u32) {
            s.prim(2, Some(bar));
        }
    }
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
    for (i, title) in [(LEFT, "SYSTEM"), (EVENTS, "EVENTS"), (NET, "NETWORK"), (FILES, "FILES")] {
        s[i].text(1, 0, title, ACCENT, true);
        let x1 = (s[i].cols.max(2) - 1) * cw;
        s[i].prim(9, Some(Prim::Line { x0: cw, y0: LH + 3, x1, y1: LH + 3, c: 0x3A3A3A }));
        if i != LEFT {
            s[i].text(1, 2, "(T76b)", GRAY, false);
        }
    }
    let now = smp::rdtsc();
    Gs {
        fb, s, view: AGENT, wide, rules, full: true, last_frame: 0, last_gauge: 0, frames: 0, full_frames: 0, pixels: 0,
        last_us: 0, max_us: 0, cpu: 0, since: now, t0: (crate::sys::unix_time(), now), spark: Vec::new(),
    }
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

/// The shell starts a line in tab t: route and view go there; the prompt and the line are copied over when the
/// prompt was in another tab (the serial console has them once already).
pub fn enter(t: usize, prompt: &str, line: &str) {
    if !on() {
        return;
    }
    if route(t) != t {
        with_route(|s| {
            s.newline();
            prompt.chars().for_each(|ch| s.put(ch, PROMPT_FG, true));
            s.line(line, FG);
        });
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
    wrap && scroll && clip && s.dmg.is_none() && param_write(b"maybe").is_err()
}
