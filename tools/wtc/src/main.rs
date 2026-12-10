// T190: `wtc IN.wasm OUT.cwasm` compiles a module on the build box for the kernel's Wasmtime (x86_64-unknown-none,
// kernel/src/wt_config.rs settings, SSE4.2 + FMA so compiled code makes no float libcalls). A module with legacy
// exceptions (XCC's setjmp/longjmp) is lowered first with the kernel's own pass (kernel/src/wasm_eh.rs), as wasmi
// does at load. Used by tools/cwasm.sh (`make cwasm`).
extern crate alloc;

#[path = "../../../kernel/src/wt_config.rs"]
mod wt_config;
#[path = "../../../kernel/src/wasm_eh.rs"]
#[allow(dead_code)]
mod wasm_eh;

fn main() -> wasmtime::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let [_, src, dst] = &a[..] else { wasmtime::bail!("usage: wtc IN.wasm OUT.cwasm") };
    let mut c = wasmtime::Config::new();
    c.target("x86_64-unknown-none")?;
    wt_config::tune(&mut c);
    for f in ["has_sse3", "has_ssse3", "has_sse41", "has_sse42", "has_fma"] {
        unsafe { c.cranelift_flag_enable(f) };
    }
    let wasm = std::fs::read(src)?;
    let wasm = match wasm_eh::lower(&wasm).map_err(wasmtime::Error::msg)? {
        Some(w) => {
            println!("{src}: legacy exceptions lowered");
            w
        }
        None => wasm,
    };
    let out = wasmtime::Engine::new(&c)?.precompile_module(&wasm)?;
    std::fs::write(dst, &out)?;
    println!("{src} -> {dst}: {} bytes", out.len());
    Ok(())
}
