// Engine memory: a bump arena (sys_mmap_anon) carved from the largest usable memory-map region,
// identity-mapped in the lower half with 2 MiB pages (the engine treats negative pointers from
// sys_mmap_anon as errors, transformer.asm:529, so HHDM addresses cannot be used), plus a
// page-table walk to report the page size behind an address.
use core::alloc::GlobalAlloc;
use core::arch::asm;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

static ARENA_CUR: AtomicU64 = AtomicU64::new(0);
static ARENA_END: AtomicU64 = AtomicU64::new(0);
static ARENA_BASE: AtomicU64 = AtomicU64::new(0);
static HHDM: AtomicU64 = AtomicU64::new(0);

const MB2: u64 = 2 << 20;
const ADDR: u64 = 0x000F_FFFF_FFFF_F000;
// page-table pages, taken from the start of the arena region (phys). T190: 1 MiB (256 tables): the stack guards
// split a few 2 MiB pages, Wasmtime's code region (code_region_init) is split once at boot, 1 table per 2 MiB
const PT_POOL: u64 = 1 << 20;
static PT_NEXT: AtomicU64 = AtomicU64::new(0);
static PT_END: AtomicU64 = AtomicU64::new(0);
/// T190: bit 63 (no-execute) on the data mappings once EFER.NXE is on (Limine sets it on every CPU when the CPU has
/// NX): the arena (kernel heap, buffers, stacks) and the model modules hold data only
static NX: AtomicU64 = AtomicU64::new(0);

fn pt_alloc() -> u64 {
    let p = PT_NEXT.fetch_add(4096, Relaxed);
    assert!(p + 4096 <= PT_END.load(Relaxed), "page-table pool exhausted");
    PT_USED.fetch_add(1, Relaxed);
    unsafe { core::ptr::write_bytes((HHDM.load(Relaxed) + p) as *mut u8, 0, 4096) };
    p
}

static PT_USED: AtomicU64 = AtomicU64::new(0);

/// (page tables used, pool size in tables)
pub fn pt_usage() -> (u64, u64) {
    (PT_USED.load(Relaxed), PT_POOL / 4096)
}

/// Identity-map [phys, phys+len) (rounded out to 2 MiB) in the lower half, writable, write-back, not executable.
pub fn map_low(phys: u64, len: u64) {
    map(phys, len, 0x83 | NX.load(Relaxed)); // present | writable | 2 MiB (| NX)
}

/// T190: true if the data mappings carry NX (EFER.NXE was on at boot).
#[cfg(feature = "wasmtime")]
pub fn nx() -> bool {
    NX.load(Relaxed) != 0
}

/// Device MMIO (PCI BARs): identity map like map_low, uncached (PCD | PWT). BSP only, after the APs run:
/// the APs never touch these pages, so no TLB shootdown is needed.
pub fn map_mmio(phys: u64, len: u64) {
    map(phys, len, 0x9b);
}

fn map(phys: u64, len: u64, flags: u64) {
    map_va(phys, phys, len, flags);
}

/// T166: [va, va+len) -> [pa, ..) with 2 MiB pages (both 2 MiB aligned): the GPU engine image is linked at a fixed VA.
#[cfg(feature = "gpu")]
pub fn map_at(va: u64, pa: u64, len: u64) {
    assert!(va & (MB2 - 1) == 0 && pa & (MB2 - 1) == 0, "map_at: 2 MiB alignment");
    map_va(va, pa, len, 0x83);
}

fn map_va(va: u64, phys: u64, len: u64, flags: u64) {
    let hhdm = HHDM.load(Relaxed);
    let mut cr3: u64;
    unsafe { asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack)) };
    let ent = |table: u64, i: u64| (hhdm + (table & ADDR) + i * 8) as *mut u64;
    let mut a = phys & !(MB2 - 1);
    let off = va.wrapping_sub(phys); // 0 for the identity maps
    while a < phys + len {
        let v = a.wrapping_add(off);
        assert!(v < 1 << 47, "map: lower half only");
        unsafe {
            let l4 = ent(cr3, v >> 39 & 511);
            if *l4 & 1 == 0 {
                *l4 = pt_alloc() | 3;
            }
            let l3 = ent(*l4, v >> 30 & 511);
            if *l3 & 1 == 0 {
                *l3 = pt_alloc() | 3;
            }
            assert!(*l3 & 0x80 == 0, "map_low: 1 GiB page already there");
            *ent(*l3, v >> 21 & 511) = a | flags;
        }
        a += MB2;
    }
    unsafe { asm!("mov {0}, cr3", "mov cr3, {0}", inout(reg) cr3 => _, options(nostack)) };
}

/// True if [a, a+len) lies in the identity-mapped arena (phys == virt), so a device can DMA to it.
pub fn in_arena(a: u64, len: u64) -> bool {
    a >= ARENA_BASE.load(Relaxed) && a + len <= ARENA_END.load(Relaxed)
}

/// Arena = largest usable region. Must run before the APs start (they share this CR3, no shootdown).
/// T112: the region's last fault::AREA bytes (rounded down to 2 MiB) stay out of the arena: the fault dump's RAM copy.
pub fn init(hhdm: u64, phys: u64, len: u64) {
    HHDM.store(hhdm, Relaxed);
    let efer_lo: u32;
    unsafe { asm!("rdmsr", in("ecx") 0xC000_0080u32, out("eax") efer_lo, out("edx") _, options(nomem, nostack)) };
    if efer_lo >> 11 & 1 == 1 {
        NX.store(1 << 63, Relaxed);
    }
    PT_NEXT.store(phys, Relaxed);
    PT_END.store(phys + PT_POOL, Relaxed);
    let start = (phys + PT_POOL + MB2 - 1) & !(MB2 - 1);
    let end = (phys + len - crate::fault::AREA) & !(MB2 - 1);
    crate::fault::set_area(hhdm + end);
    map_low(start, end - start);
    ARENA_BASE.store(start, Relaxed);
    ARENA_CUR.store(start, Relaxed);
    ARENA_END.store(end, Relaxed);
}

// Kernel heap (alloc, for the FAT driver, the file indexer and wasmi): a fixed slice of the arena, taken at boot.
// M8: 192 MiB by default (RINGZERO_HEAP_MIB at build time): CPython's 31 MB module and wasmi's copy of it live here.
static HEAP: linked_list_allocator::LockedHeap = linked_list_allocator::LockedHeap::empty();
pub const HEAP_BYTES: usize = mib(option_env!("RINGZERO_HEAP_MIB"), 192) << 20;

const fn mib(s: Option<&str>, default: usize) -> usize {
    let Some(s) = s else { return default };
    let (b, mut i, mut v) = (s.as_bytes(), 0, 0);
    while i < b.len() {
        assert!(b[i].is_ascii_digit(), "RINGZERO_HEAP_MIB: digits only");
        v = v * 10 + (b[i] - b'0') as usize;
        i += 1;
    }
    v
}

// M8: wasmi allocates with infallible alloc, so a heap OOM would panic the kernel. Below HEAP_LOW free bytes the
// allocator raises a flag instead; wasm.rs stops the run at its next check and drops the store (everything is
// freed). HEAP_MIN_FREE is the low-water mark since the last heap_watch(): the peak use of a run, measured after
// each call (the moment a realloc holds both buffers is not seen). A single allocation bigger than the free heap
// still panics: wasm.rs only loads a module when 4x its size is free.
pub const HEAP_LOW: usize = 12 << 20;
static HEAP_IS_LOW: AtomicBool = AtomicBool::new(false);
static HEAP_MIN_FREE: AtomicU64 = AtomicU64::new(u64::MAX);

fn heap_check() {
    let free = HEAP.lock().free();
    HEAP_MIN_FREE.fetch_min(free as u64, Relaxed);
    if free < HEAP_LOW {
        HEAP_IS_LOW.store(true, Relaxed);
    }
}

/// Start watching (clears the flag and the low-water mark).
pub fn heap_watch() {
    HEAP_IS_LOW.store(false, Relaxed);
    HEAP_MIN_FREE.store(heap_free() as u64, Relaxed);
}

/// (heap below HEAP_LOW since heap_watch, lowest free bytes since heap_watch)
pub fn heap_low() -> (bool, u64) {
    (HEAP_IS_LOW.load(Relaxed), HEAP_MIN_FREE.load(Relaxed))
}

// M5b: the wasm slot, one region of the memory cap (wasm.rs) for one wasm linear memory. wasmi keeps a linear
// memory in a Vec<u8> and grows it by doubling (realloc); in the heap a 128 -> 256 MiB step needs 384 MiB at
// once. While wasm.rs instantiates a module the slot is armed: the first allocation of whole 64 KiB pages (the
// memory's initial size) takes it, and every realloc of it stays in place.
static SLOT: AtomicU64 = AtomicU64::new(0);
static SLOT_LEN: AtomicU64 = AtomicU64::new(0);
static SLOT_ARMED: AtomicBool = AtomicBool::new(false);
static SLOT_BUSY: AtomicBool = AtomicBool::new(false);

pub fn set_wasm_slot(p: *mut u8, len: usize) {
    SLOT_LEN.store(len as u64, Relaxed);
    SLOT.store(p as u64, Relaxed);
}

/// Around Linker::instantiate only (one memory per instance: a second one stays in the heap).
pub fn arm_wasm_slot(on: bool) {
    SLOT_ARMED.store(on, Relaxed);
}

fn in_slot(p: *mut u8) -> bool {
    let (s, n) = (SLOT.load(Relaxed), SLOT_LEN.load(Relaxed));
    s != 0 && (p as u64) >= s && (p as u64) < s + n
}

fn slot_take(size: usize, align: usize) -> Option<*mut u8> {
    let ok = SLOT_ARMED.load(Relaxed) && size % 65536 == 0 && size as u64 <= SLOT_LEN.load(Relaxed) && align <= 4096;
    (ok && SLOT_BUSY.compare_exchange(false, true, Relaxed, Relaxed).is_ok()).then(|| {
        SLOT_ARMED.store(false, Relaxed);
        SLOT.load(Relaxed) as *mut u8
    })
}

/// T190: the whole slot for Wasmtime's linear memory (wt.rs SlotMemory), None while it is in use.
#[cfg(feature = "wasmtime")]
pub fn slot_claim() -> Option<(*mut u8, usize)> {
    let (s, n) = (SLOT.load(Relaxed), SLOT_LEN.load(Relaxed) as usize);
    (s != 0 && SLOT_BUSY.compare_exchange(false, true, Relaxed, Relaxed).is_ok()).then_some((s as *mut u8, n))
}

#[cfg(feature = "wasmtime")]
pub fn slot_release() {
    SLOT_BUSY.store(false, Relaxed);
}

struct Alloc;
#[global_allocator]
static ALLOC: Alloc = Alloc;

unsafe impl GlobalAlloc for Alloc {
    unsafe fn alloc(&self, l: core::alloc::Layout) -> *mut u8 {
        match slot_take(l.size(), l.align()) {
            Some(p) => p,
            None => {
                let p = unsafe { HEAP.alloc(l) };
                heap_check();
                p
            }
        }
    }
    unsafe fn alloc_zeroed(&self, l: core::alloc::Layout) -> *mut u8 {
        match slot_take(l.size(), l.align()) {
            Some(p) => unsafe {
                core::ptr::write_bytes(p, 0, l.size()); // the slot is reused across runs
                p
            },
            None => {
                let p = unsafe { HEAP.alloc_zeroed(l) };
                heap_check();
                p
            }
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: core::alloc::Layout) {
        if in_slot(p) {
            SLOT_BUSY.store(false, Relaxed);
        } else {
            unsafe { HEAP.dealloc(p, l) }
        }
    }
    unsafe fn realloc(&self, p: *mut u8, l: core::alloc::Layout, new: usize) -> *mut u8 {
        // shortcut: a doubling step may ask for more than the slot (1088 KiB x 2^8 = 272 MiB > 256); the Vec only
        // writes up to its length, and StoreLimits keeps the memory within the slot. Only the linear memory is here.
        if in_slot(p) {
            return p;
        }
        let q = unsafe { HEAP.realloc(p, l, new) };
        heap_check();
        q
    }
}

pub fn heap_free() -> usize {
    HEAP.lock().free()
}

pub fn heap_init() {
    let p = sys_mmap_anon(HEAP_BYTES as u64);
    assert!((p as i64) > 0, "heap: arena full");
    unsafe { HEAP.lock().init(p, HEAP_BYTES) };
}

pub fn heap_used() -> usize {
    HEAP.lock().used()
}

/// Arena bytes not yet taken.
pub fn free() -> u64 {
    ARENA_END.load(Relaxed).saturating_sub(ARENA_CUR.load(Relaxed))
}

pub fn used() -> u64 {
    ARENA_CUR.load(Relaxed) - ARENA_BASE.load(Relaxed)
}

pub fn base() -> u64 {
    ARENA_BASE.load(Relaxed)
}

/// Engine import: 64-byte aligned, zeroed, never freed (same contract as runtime.asm). -12 on OOM.
#[unsafe(no_mangle)]
pub extern "C" fn sys_mmap_anon(size: u64) -> *mut u8 {
    let p = (ARENA_CUR.load(Relaxed) + 63) & !63;
    let n = (size + 63) & !63;
    if p + n > ARENA_END.load(Relaxed) {
        return -12i64 as *mut u8;
    }
    ARENA_CUR.store(p + n, Relaxed);
    unsafe { core::ptr::write_bytes(p as *mut u8, 0, n as usize) };
    p as *mut u8
}

#[unsafe(no_mangle)]
extern "C" fn sys_munmap(_ptr: *mut u8, _size: u64) -> i64 {
    0 // bump arena: freeing is a no-op, same as the asm OS
}

/// HHDM known: page_size and unmap_page can walk the tables.
pub fn ready() -> bool {
    HHDM.load(Relaxed) != 0
}

static SPLIT: spin::Mutex<()> = spin::Mutex::new(());

/// T112: unmap the 4 KiB page at `va` (a stack guard page), first splitting a 1 GiB or 2 MiB page around it into a
/// table of the same mappings one level down. false if `va` is not mapped. The APs call it for their own stacks
/// (the lock keeps two splits apart); other CPUs may keep a stale large-page TLB entry, harmless since every
/// other address maps as before and only the stack's owner touches the guard.
pub fn unmap_page(va: u64) -> bool {
    let _l = SPLIT.lock();
    let Some(e) = leaf_4k(va) else { return false };
    unsafe {
        e.write_volatile(e.read_volatile() & !1);
        asm!("invlpg [{}]", in(reg) va, options(nostack));
    }
    true
}

// T190: Wasmtime's code region. One block of the arena, every page split to 4 KiB once at boot, so publishing code
// never splits a page again (the spike split heap pages and never merged them: the 64-table pool ran out). The
// region is read-write and NX like the rest of the arena; wt.rs reads a .cwasm into it and protect() makes the
// pages of its .text read-only and executable (W^X), then writable and NX again when the module goes.
#[cfg(feature = "wasmtime")]
static CODE: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "wasmtime")]
static CODE_LEN: AtomicU64 = AtomicU64::new(0);

/// Boot (before the snapshot pool takes the arena): `len` bytes, 4 KiB aligned, pre-split. None if the arena is full.
#[cfg(feature = "wasmtime")]
pub fn code_region_init(len: u64) -> Option<(*mut u8, u64)> {
    let raw = sys_mmap_anon(len + 4096);
    if (raw as i64) <= 0 {
        return None;
    }
    let base = (raw as u64 + 4095) & !4095;
    let _l = SPLIT.lock();
    let mut a = base;
    while a < base + len {
        leaf_4k(a)?;
        a += 4096;
    }
    CODE.store(base, Relaxed);
    CODE_LEN.store(len, Relaxed);
    Some((base as *mut u8, len))
}

/// T190: W^X for Wasmtime's code (wt.rs): the 4 KiB pages of [va, va+len) read-only and executable (exec), or
/// writable and NX again (!exec). Only inside the code region (false elsewhere). BSP only: other CPUs may keep a
/// stale TLB entry, harmless since they never write or run wasm code.
#[cfg(feature = "wasmtime")]
pub fn protect(va: u64, len: u64, exec: bool) -> bool {
    let (base, n) = (CODE.load(Relaxed), CODE_LEN.load(Relaxed));
    if base == 0 || va < base || va + len > base + n {
        return false;
    }
    let _l = SPLIT.lock();
    let mut a = va & !0xfff;
    while a < va + len {
        let Some(e) = leaf_4k(a) else { return false };
        unsafe {
            let v = e.read_volatile();
            e.write_volatile(if exec { v & !(2 | 1 << 63) } else { v | 2 | NX.load(Relaxed) });
            asm!("invlpg [{}]", in(reg) a, options(nostack));
        }
        a += 4096;
    }
    true
}

/// The 4 KiB page-table entry that maps `va`, splitting a 1 GiB or 2 MiB page around it into a table of the same
/// mappings one level down; None if `va` is not mapped. Caller holds SPLIT.
fn leaf_4k(va: u64) -> Option<*mut u64> {
    let hhdm = HHDM.load(Relaxed);
    let mut t: u64;
    unsafe { asm!("mov {}, cr3", out(reg) t, options(nomem, nostack)) };
    t &= ADDR;
    for shift in [39u32, 30, 21, 12] {
        let e = (hhdm + t + ((va >> shift) & 511) * 8) as *mut u64;
        let v = unsafe { e.read_volatile() };
        if v & 1 == 0 {
            return None;
        }
        if shift == 12 {
            return Some(e);
        }
        if shift < 39 && v & 0x80 != 0 {
            // large page: same flags on 512 smaller ones (PAT moves from bit 12 to bit 7 on a 4 KiB entry)
            let n = pt_alloc();
            let (base, step) = (v & ADDR & !((1u64 << shift) - 1), 1u64 << (shift - 9));
            let (pat, flags) = (v >> 12 & 1, v & (0xFFF & !0x80 | 0xFFF0_0000_0000_0000));
            let child = if shift == 30 { flags | 0x80 | pat << 12 } else { flags | pat << 7 };
            for i in 0..512 {
                unsafe { ((hhdm + n + i * 8) as *mut u64).write_volatile(base + i * step | child) };
            }
            unsafe { e.write_volatile(n | 3 | v & 4) };
            t = n;
            continue;
        }
        t = v & ADDR;
    }
    None
}

/// Size of the page that maps `va` (4096, 2 MiB or 1 GiB), 0 if unmapped. Walks CR3 through the HHDM.
pub fn page_size(va: u64) -> u64 {
    let hhdm = HHDM.load(Relaxed);
    let mut t: u64;
    unsafe { asm!("mov {}, cr3", out(reg) t, options(nomem, nostack)) };
    t &= 0x000F_FFFF_FFFF_F000;
    for (lvl, shift) in [(4, 39u32), (3, 30), (2, 21), (1, 12)] {
        let e = unsafe { ((hhdm + t) as *const u64).add(((va >> shift) & 511) as usize).read_volatile() };
        if e & 1 == 0 {
            return 0;
        }
        if lvl == 1 || (lvl < 4 && e & 0x80 != 0) {
            return 1 << shift;
        }
        t = e & 0x000F_FFFF_FFFF_F000;
    }
    0
}
