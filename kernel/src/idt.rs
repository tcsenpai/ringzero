// IDT: CPU exceptions save the general registers and go to fault::exception (dump, halt every CPU). T112: they run
// on IST1, a per-CPU stack in a TSS of our own GDT, so a kernel stack overflow into its guard page still gets a
// stack to report on. Vector 0xF0 (wake IPI) and 0xF1 (BSP idle timer) are EOI-only (lapic_eoi_isr in smp.asm),
// 0xFF (LAPIC spurious) is a bare iretq. Same table on every CPU.
use core::arch::{asm, global_asm};
use core::ptr::{addr_of, addr_of_mut};

pub const WAKE_VECTOR: u8 = 0xF0;
pub const TIMER_VECTOR: u8 = 0xF1;

#[derive(Clone, Copy)]
#[repr(C)]
struct Entry {
    off_lo: u16,
    sel: u16,
    ist: u8,
    attr: u8,
    off_mid: u16,
    off_hi: u32,
    _r: u32,
}

static mut IDT: [Entry; 256] = [Entry { off_lo: 0, sel: 0, ist: 0, attr: 0, off_mid: 0, off_hi: 0, _r: 0 }; 256];

#[repr(C, packed)]
struct Idtr {
    limit: u16,
    base: u64,
}
static mut IDTR: Idtr = Idtr { limit: 0, base: 0 };

// Common exception tail: push the general registers, rsp -> ExcFrame { r15..rax, vector, err, rip, cs, rflags, rsp, ss }.
global_asm!(
    "exc_common:",
    "push rax", "push rbx", "push rcx", "push rdx", "push rsi", "push rdi", "push rbp",
    "push r8", "push r9", "push r10", "push r11", "push r12", "push r13", "push r14", "push r15",
    "cld",
    "mov rdi, rsp", // -> ExcFrame
    "and rsp, -16",
    "call exc_handler",
    "2: cli",
    "hlt",
    "jmp 2b",
    "spurious_isr:",
    "iretq",
);

// Exception stub: push a dummy error code where the CPU does not, then the vector.
macro_rules! stub {
    ($name:ident, $v:literal, false) => {
        global_asm!(concat!(".global ", stringify!($name), "\n", stringify!($name), ":\npush 0\npush ", $v, "\njmp exc_common\n"));
    };
    ($name:ident, $v:literal, true) => {
        global_asm!(concat!(".global ", stringify!($name), "\n", stringify!($name), ":\npush ", $v, "\njmp exc_common\n"));
    };
}
stub!(exc0, 0, false);
stub!(exc1, 1, false);
stub!(exc2, 2, false);
stub!(exc3, 3, false);
stub!(exc4, 4, false);
stub!(exc5, 5, false);
stub!(exc6, 6, false);
stub!(exc7, 7, false);
stub!(exc8, 8, true);
stub!(exc9, 9, false);
stub!(exc10, 10, true);
stub!(exc11, 11, true);
stub!(exc12, 12, true);
stub!(exc13, 13, true);
stub!(exc14, 14, true);
stub!(exc15, 15, false);
stub!(exc16, 16, false);
stub!(exc17, 17, true);
stub!(exc18, 18, false);
stub!(exc19, 19, false);
stub!(exc20, 20, false);
stub!(exc21, 21, true);
stub!(exc22, 22, false);
stub!(exc23, 23, false);
stub!(exc24, 24, false);
stub!(exc25, 25, false);
stub!(exc26, 26, false);
stub!(exc27, 27, false);
stub!(exc28, 28, false);
stub!(exc29, 29, true);
stub!(exc30, 30, true);
stub!(exc31, 31, false);

unsafe extern "C" {
    fn exc0(); fn exc1(); fn exc2(); fn exc3(); fn exc4(); fn exc5(); fn exc6(); fn exc7();
    fn exc8(); fn exc9(); fn exc10(); fn exc11(); fn exc12(); fn exc13(); fn exc14(); fn exc15();
    fn exc16(); fn exc17(); fn exc18(); fn exc19(); fn exc20(); fn exc21(); fn exc22(); fn exc23();
    fn exc24(); fn exc25(); fn exc26(); fn exc27(); fn exc28(); fn exc29(); fn exc30(); fn exc31();
    fn spurious_isr();
    fn lapic_eoi_isr();
}

#[repr(C)]
pub struct ExcFrame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub vector: u64,
    pub err: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
}

pub const NAMES: [&str; 32] = [
    "#DE divide", "#DB debug", "NMI", "#BP", "#OF", "#BR", "#UD invalid opcode", "#NM no FPU",
    "#DF double fault", "coproc", "#TS bad TSS", "#NP not present", "#SS stack", "#GP general protection",
    "#PF page fault", "reserved", "#MF x87", "#AC alignment", "#MC machine check", "#XM SIMD fp",
    "#VE virtualization", "#CP control protection", "22", "23", "24", "25", "26", "27", "28", "#VC", "#SX", "31",
];

#[unsafe(no_mangle)]
extern "C" fn exc_handler(f: &ExcFrame) -> ! {
    crate::fault::exception(f)
}

fn set(v: usize, handler: unsafe extern "C" fn(), cs: u16, ist: u8) {
    let a = handler as usize as u64;
    // present, DPL 0, 64-bit interrupt gate (IF cleared on entry)
    unsafe {
        (*core::ptr::addr_of_mut!(IDT))[v] = Entry {
            off_lo: a as u16,
            sel: cs,
            ist,
            attr: 0x8E,
            off_mid: (a >> 16) as u16,
            off_hi: (a >> 32) as u32,
            _r: 0,
        };
    }
}

/// Build the table (BSP, once) and load it with the BSP's GDT and TSS.
pub fn init() {
    load_gdt(0);
    let cs: u16;
    unsafe { asm!("mov {0:x}, cs", out(reg) cs, options(nomem, nostack)) };
    let ex: [unsafe extern "C" fn(); 32] = [
        exc0, exc1, exc2, exc3, exc4, exc5, exc6, exc7, exc8, exc9, exc10, exc11, exc12, exc13, exc14, exc15,
        exc16, exc17, exc18, exc19, exc20, exc21, exc22, exc23, exc24, exc25, exc26, exc27, exc28, exc29, exc30, exc31,
    ];
    for (v, h) in ex.iter().enumerate() {
        set(v, *h, cs, 1);
    }
    set(WAKE_VECTOR as usize, lapic_eoi_isr, cs, 0);
    set(TIMER_VECTOR as usize, lapic_eoi_isr, cs, 0);
    set(0xFF, spurious_isr, cs, 0);
    unsafe {
        IDTR = Idtr { limit: (core::mem::size_of::<[Entry; 256]>() - 1) as u16, base: addr_of!(IDT) as u64 };
    }
    load(0);
}

/// T190: the timer vector's handler (wt.rs: Wasmtime's epoch tick, an EOI-only handler that also counts ticks).
#[cfg(feature = "wasmtime")]
pub fn set_timer(handler: unsafe extern "C" fn()) {
    let cs: u16;
    unsafe { asm!("mov {0:x}, cs", out(reg) cs, options(nomem, nostack)) };
    set(TIMER_VECTOR as usize, handler, cs, 0);
}

/// GDT, TSS and lidt on the calling CPU (APs call this from ap_init with their worker tid, 1..63).
pub fn load(cpu: usize) {
    load_gdt(cpu);
    unsafe { asm!("lidt [{}]", in(reg) addr_of!(IDTR), options(readonly, nostack)) };
}

// ---- T112: GDT with one TSS per CPU, whose IST1 is that CPU's exception stack ----
pub const MAX_CPUS: usize = 64; // OS_MAX_CPUS in engine/smp.asm
const IST_BYTES: usize = 32 << 10;

#[repr(C, packed(4))]
struct Tss {
    _r0: u32,
    rsp: [u64; 3],
    _r1: u64,
    ist: [u64; 7],
    _r2: u64,
    _r3: u16,
    iomap: u16,
}

#[repr(C, align(16))]
struct IstStack([u8; IST_BYTES]);

static mut TSS: [Tss; MAX_CPUS] = [const { Tss { _r0: 0, rsp: [0; 3], _r1: 0, ist: [0; 7], _r2: 0, _r3: 0, iomap: 104 } }; MAX_CPUS];
static mut IST: [IstStack; MAX_CPUS] = [const { IstStack([0; IST_BYTES]) }; MAX_CPUS];
// null, kernel code 0x08, kernel data 0x10, then a 16-byte TSS descriptor per CPU at 0x18 + 16 * cpu
static mut GDT: [u64; 3 + 2 * MAX_CPUS] = {
    let mut g = [0u64; 3 + 2 * MAX_CPUS];
    g[1] = 0x00AF_9A00_0000_FFFF;
    g[2] = 0x00CF_9200_0000_FFFF;
    g
};

fn load_gdt(cpu: usize) {
    let cpu = cpu.min(MAX_CPUS - 1);
    unsafe {
        let tss = addr_of_mut!(TSS[cpu]);
        (*tss).ist[0] = addr_of!(IST[cpu]) as u64 + IST_BYTES as u64;
        let (b, lim) = (tss as u64, core::mem::size_of::<Tss>() as u64 - 1);
        let g = addr_of_mut!(GDT) as *mut u64;
        // available 64-bit TSS (type 9), present
        g.add(3 + 2 * cpu).write(lim & 0xFFFF | (b & 0xFF_FFFF) << 16 | 0x89 << 40 | (lim >> 16 & 0xF) << 48 | (b >> 24 & 0xFF) << 56);
        g.add(4 + 2 * cpu).write(b >> 32);
        let gdtr = Idtr { limit: (core::mem::size_of::<[u64; 3 + 2 * MAX_CPUS]>() - 1) as u16, base: g as u64 };
        asm!(
            "lgdt [{g}]",
            "push 0x08",
            "lea {t}, [rip + 2f]",
            "push {t}",
            "retfq",
            "2:",
            "mov {t:e}, 0x10",
            "mov ds, {t:e}",
            "mov es, {t:e}",
            "mov ss, {t:e}",
            "ltr {s:x}",
            g = in(reg) addr_of!(gdtr),
            t = out(reg) _,
            s = in(reg) (0x18 + 16 * cpu) as u16,
        );
    }
}
