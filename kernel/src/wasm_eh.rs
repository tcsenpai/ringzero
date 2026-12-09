//! T185: WebAssembly legacy exception handling (`try`, `catch`, `catch_all`, `throw`, `rethrow`) on wasmi, which has
//! none (2.0.5 and main, tracking issue wasmi-labs/wasmi#1137), by lowering it to plain wasm when a module is loaded.
//! XCC's wcc compiles setjmp/longjmp to these instructions (one tag, `__c_longjmp`, payload the jmp_buf address).
//!
//! The lowering: two new globals, `exc` (0 = none, else the thrown tag + 1) and `payload` (its i32 argument).
//! - `throw t`: store the payload, set `exc`, then propagate.
//! - after a `call` to a function that may throw, and after every `call_indirect`: if `exc` is set, propagate.
//! - propagate: `br` to the catch of the innermost enclosing `try` of this function, else `return` (zero results).
//! - `try BODY catch t HANDLER end` becomes `block block BODY br 1 end <catch path> HANDLER end`: the catch path
//!   checks the tag (no match: propagate), saves tag and payload in two new locals (for `rethrow`), clears `exc`
//!   and pushes the payload.
//! - an exported `_start` is wrapped: an exception that escapes it traps (`unreachable`).
//! Branch depths are renumbered for the extra block a `try` adds. Modules without a tag section are not touched.
//! Unsupported (an error, wcc never emits them): `delegate`, a try with a result type or more than one catch,
//! tags with a payload other than none or one i32, imported or exported tags, the new exnref proposal.

use alloc::{format, string::String, vec, vec::Vec};
use wasmparser::{BinaryReader, BlockType, CompositeInnerType, ExternalKind, FunctionBody, Operator, RecGroup, TypeRef, ValType};

fn leb(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn read_leb(b: &[u8], p: &mut usize) -> Result<u32, String> {
    let (mut v, mut shift) = (0u32, 0);
    loop {
        let x = *b.get(*p).ok_or("exceptions: truncated module")?;
        *p += 1;
        v |= ((x & 0x7f) as u32) << shift;
        if x & 0x80 == 0 {
            return Ok(v);
        }
        shift += 7;
        if shift > 28 {
            return Err(String::from("exceptions: bad leb128"));
        }
    }
}

fn section(out: &mut Vec<u8>, id: u8, content: &[u8]) {
    out.push(id);
    leb(out, content.len() as u32);
    out.extend_from_slice(content);
}

// the order of the known sections (the tag section sits between memory and global)
fn rank(id: u8) -> u8 {
    [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 11, 13, 6].get(id as usize).copied().unwrap_or(0)
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Plain,
    TryBody,
    Handler,
}

struct Frame {
    kind: Kind,
    labels: u32, // labels this frame has in the lowered code: 2 for a try body (outer block, catch block)
    local: u32,  // try: first of its two locals (tag, payload)
}

struct Fx<'a> {
    out: Vec<u8>,
    frames: Vec<Frame>,
    results: &'a [ValType],
    exc: u32,
}

impl Fx<'_> {
    // the lowered depth of an original branch to label `d`
    fn depth(&self, d: u32) -> Result<u32, String> {
        let n = self.frames.len();
        let t = n.checked_sub(1 + d as usize).ok_or("branch depth out of range")?;
        let mut s: u32 = self.frames[t + 1..].iter().map(|f| f.labels).sum();
        if self.frames[t].kind == Kind::TryBody {
            s += 1; // the try's own label is the outer block
        }
        Ok(s)
    }

    // the exception in `exc` leaves this point: to the innermost catch of this function, or out of it
    fn propagate(&mut self, extra: u32) -> Result<(), String> {
        let mut s = extra;
        for f in self.frames.iter().rev() {
            if f.kind == Kind::TryBody {
                self.out.push(0x0c);
                leb(&mut self.out, s);
                return Ok(());
            }
            s += f.labels;
        }
        for t in self.results {
            match t {
                ValType::I32 => self.out.extend_from_slice(&[0x41, 0]),
                ValType::I64 => self.out.extend_from_slice(&[0x42, 0]),
                ValType::F32 => self.out.extend_from_slice(&[0x43, 0, 0, 0, 0]),
                ValType::F64 => self.out.extend_from_slice(&[0x44, 0, 0, 0, 0, 0, 0, 0, 0]),
                ValType::V128 => {
                    self.out.extend_from_slice(&[0xfd, 0x0c]);
                    self.out.extend_from_slice(&[0; 16]);
                }
                ValType::Ref(_) => return Err(String::from("exceptions: reference results not supported")),
            }
        }
        self.out.push(0x0f);
        Ok(())
    }

    // after a call that may throw: `global.get exc; if; propagate; end`
    fn check(&mut self) -> Result<(), String> {
        self.out.push(0x23);
        leb(&mut self.out, self.exc);
        self.out.extend_from_slice(&[0x04, 0x40]);
        self.propagate(1)?;
        self.out.push(0x0b);
        Ok(())
    }

    // close a try body: normal exit leaves the outer block, then the catch path starts (in the outer block)
    fn end_body(&mut self) -> Result<u32, String> {
        let f = self.frames.last_mut().ok_or("catch outside try")?;
        if f.kind != Kind::TryBody {
            return Err(String::from("exceptions: only one catch per try supported"));
        }
        f.kind = Kind::Handler;
        f.labels = 1;
        let local = f.local;
        self.out.extend_from_slice(&[0x0c, 1, 0x0b]);
        Ok(local)
    }
}

pub fn lower(wasm: &[u8]) -> Result<Option<Vec<u8>>, String> {
    if wasm.len() < 8 {
        return Ok(None);
    }
    // the sections: (id, content range)
    let mut secs = Vec::new();
    let mut p = 8;
    while p < wasm.len() {
        let id = wasm[p];
        p += 1;
        let n = read_leb(wasm, &mut p)? as usize;
        if p + n > wasm.len() {
            return Err(String::from("exceptions: truncated section"));
        }
        secs.push((id, p, p + n));
        p += n;
    }
    if !secs.iter().any(|s| s.0 == 13) {
        return Ok(None);
    }
    let e = |e: wasmparser::BinaryReaderError| format!("exceptions: {}", e);
    // untrusted bytes in ring 0: the whole module is validated (legacy exceptions on) before anything below indexes
    // by its values; wasmi validates the lowered module again with its own features
    let mut features = wasmparser::WasmFeatures::default();
    features.insert(wasmparser::WasmFeatures::LEGACY_EXCEPTIONS);
    wasmparser::Validator::new_with_features(features).validate_all(wasm).map_err(|x| format!("exceptions: invalid module: {}", x))?;
    let rd = |s: usize, t: usize| BinaryReader::new(&wasm[s..t], s);
    let mut types: Vec<(Vec<ValType>, Vec<ValType>)> = Vec::new();
    let mut funcs: Vec<u32> = Vec::new(); // type of every function, imported first
    let mut nimp = 0u32;
    let mut nglobals = 0u32;
    let mut tags: Vec<bool> = Vec::new(); // has an i32 payload
    let mut start: Option<u32> = None;
    let mut bodies: Vec<FunctionBody> = Vec::new();
    for &(id, s, t) in &secs {
        match id {
            1 => {
                for g in wasmparser::TypeSectionReader::new(rd(s, t)).map_err(e)? {
                    let g: RecGroup = g.map_err(e)?;
                    for st in g.into_types() {
                        match &st.composite_type.inner {
                            CompositeInnerType::Func(f) => types.push((f.params().to_vec(), f.results().to_vec())),
                            _ => types.push((Vec::new(), Vec::new())),
                        }
                    }
                }
            }
            2 => {
                for i in wasmparser::ImportSectionReader::new(rd(s, t)).map_err(e)? {
                    match i.map_err(e)?.ty {
                        TypeRef::Func(ti) => {
                            funcs.push(ti);
                            nimp += 1;
                        }
                        TypeRef::Global(_) => nglobals += 1,
                        TypeRef::Tag(_) => return Err(String::from("exceptions: imported tags not supported")),
                        _ => {}
                    }
                }
            }
            3 => {
                for ti in wasmparser::FunctionSectionReader::new(rd(s, t)).map_err(e)? {
                    funcs.push(ti.map_err(e)?);
                }
            }
            6 => nglobals += wasmparser::GlobalSectionReader::new(rd(s, t)).map_err(e)?.count(),
            7 => {
                for x in wasmparser::ExportSectionReader::new(rd(s, t)).map_err(e)? {
                    let x = x.map_err(e)?;
                    match x.kind {
                        ExternalKind::Tag => return Err(String::from("exceptions: exported tags not supported")),
                        ExternalKind::Func if x.name == "_start" => start = Some(x.index),
                        _ => {}
                    }
                }
            }
            10 => {
                for b in wasmparser::CodeSectionReader::new(rd(s, t)).map_err(e)? {
                    bodies.push(b.map_err(e)?);
                }
            }
            13 => {
                for tg in wasmparser::TagSectionReader::new(rd(s, t)).map_err(e)? {
                    let p = &types.get(tg.map_err(e)?.func_type_idx as usize).ok_or("bad tag type")?.0;
                    match p[..] {
                        [] => tags.push(false),
                        [ValType::I32] => tags.push(true),
                        _ => return Err(String::from("exceptions: tag payloads other than one i32 not supported")),
                    }
                }
            }
            _ => {}
        }
    }
    let ty = |f: u32| -> Result<&(Vec<ValType>, Vec<ValType>), String> {
        types.get(*funcs.get(f as usize).ok_or("bad function index")? as usize).ok_or(String::from("bad type index"))
    };
    let (exc, payload) = (nglobals, nglobals + 1);

    // which defined functions may throw: they throw, call through a table, or call one that may throw
    let nd = bodies.len();
    let mut may = vec![false; nd];
    let mut callees: Vec<Vec<u32>> = vec![Vec::new(); nd];
    for (i, b) in bodies.iter().enumerate() {
        let mut ops = b.get_operators_reader().map_err(e)?;
        while !ops.eof() {
            match ops.read().map_err(e)? {
                Operator::Throw { .. } | Operator::Rethrow { .. } | Operator::CallIndirect { .. } => may[i] = true, // i < nd
                Operator::Call { function_index } if function_index >= nimp => callees[i].push(function_index - nimp),
                _ => {}
            }
        }
    }
    loop {
        let mut changed = false;
        for i in 0..nd {
            if !may[i] && callees[i].iter().any(|&c| may.get(c as usize).copied().unwrap_or(true)) {
                may[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // lower every body
    let mut code = Vec::new();
    leb(&mut code, (nd + start.is_some() as usize) as u32);
    for (i, b) in bodies.iter().enumerate() {
        let (params, results) = ty(nimp + i as u32)?;
        let locals = b.get_locals_reader().map_err(e)?;
        let mut nlocals = params.len() as u32;
        let lstart = locals.original_position();
        let ngroups = locals.get_count();
        let mut lr = locals;
        for _ in 0..ngroups {
            nlocals += lr.read().map_err(e)?.0;
        }
        let mut ops = b.get_operators_reader().map_err(e)?;
        let ostart = ops.original_position();
        let mut fx = Fx { out: Vec::new(), frames: vec![Frame { kind: Kind::Plain, labels: 1, local: 0 }], results, exc };
        let mut added = 0u32;
        while !ops.eof() {
            let (op, at) = ops.read_with_offset().map_err(e)?;
            let raw = &wasm[at..ops.original_position()];
            match op {
                Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => {
                    fx.frames.push(Frame { kind: Kind::Plain, labels: 1, local: 0 });
                    fx.out.extend_from_slice(raw);
                }
                Operator::Try { blockty } => {
                    if blockty != BlockType::Empty {
                        return Err(String::from("exceptions: try with a result type not supported"));
                    }
                    fx.frames.push(Frame { kind: Kind::TryBody, labels: 2, local: nlocals + added });
                    added += 2;
                    fx.out.extend_from_slice(&[0x02, 0x40, 0x02, 0x40]);
                }
                Operator::Catch { tag_index } => {
                    let pay = *tags.get(tag_index as usize).ok_or("bad tag index")?;
                    let l = fx.end_body()?;
                    // not this tag: it keeps going out
                    fx.out.push(0x23);
                    leb(&mut fx.out, exc);
                    fx.out.push(0x41);
                    leb(&mut fx.out, tag_index + 1); // small and positive: the same bytes as sleb128 below 64
                    if tag_index + 1 >= 64 {
                        return Err(String::from("exceptions: too many tags"));
                    }
                    fx.out.extend_from_slice(&[0x47, 0x04, 0x40]);
                    fx.propagate(1)?;
                    fx.out.push(0x0b);
                    fx.caught(l, payload, pay);
                }
                Operator::CatchAll => {
                    let l = fx.end_body()?;
                    fx.caught(l, payload, false);
                }
                Operator::End if fx.frames.last().map(|f| f.kind) == Some(Kind::TryBody) => {
                    fx.end_body()?; // a try without a catch: everything goes out
                    fx.propagate(0)?;
                    fx.out.push(0x0b);
                    fx.frames.pop();
                }
                Operator::End => {
                    fx.frames.pop();
                    fx.out.extend_from_slice(raw);
                }
                Operator::Throw { tag_index } => {
                    if *tags.get(tag_index as usize).ok_or("bad tag index")? {
                        fx.out.push(0x24);
                        leb(&mut fx.out, payload);
                    }
                    fx.out.push(0x41);
                    leb(&mut fx.out, tag_index + 1);
                    fx.out.push(0x24);
                    leb(&mut fx.out, exc);
                    fx.propagate(0)?;
                }
                Operator::Rethrow { relative_depth } => {
                    let n = fx.frames.len();
                    let f = n.checked_sub(1 + relative_depth as usize).map(|t| &fx.frames[t]).ok_or("bad rethrow depth")?;
                    if f.kind != Kind::Handler {
                        return Err(String::from("rethrow outside a catch"));
                    }
                    let l = f.local;
                    for (k, g) in [(l, exc), (l + 1, payload)] {
                        fx.out.push(0x20);
                        leb(&mut fx.out, k);
                        fx.out.push(0x24);
                        leb(&mut fx.out, g);
                    }
                    fx.propagate(0)?;
                }
                Operator::Br { relative_depth } | Operator::BrIf { relative_depth } => {
                    fx.out.push(raw[0]);
                    let d = fx.depth(relative_depth)?;
                    leb(&mut fx.out, d);
                }
                Operator::BrTable { targets } => {
                    fx.out.push(0x0e);
                    leb(&mut fx.out, targets.len());
                    for t in targets.targets() {
                        let d = fx.depth(t.map_err(e)?)?;
                        leb(&mut fx.out, d);
                    }
                    let d = fx.depth(targets.default())?;
                    leb(&mut fx.out, d);
                }
                Operator::Call { function_index } => {
                    fx.out.extend_from_slice(raw);
                    if function_index >= nimp && may.get((function_index - nimp) as usize).copied().unwrap_or(true) {
                        fx.check()?;
                    }
                }
                Operator::CallIndirect { .. } => {
                    fx.out.extend_from_slice(raw);
                    fx.check()?;
                }
                Operator::Delegate { .. } | Operator::TryTable { .. } | Operator::ThrowRef => {
                    return Err(String::from("exceptions: delegate and the exnref proposal not supported"));
                }
                _ => fx.out.extend_from_slice(raw),
            }
        }
        let mut body = Vec::new();
        leb(&mut body, ngroups + (added > 0) as u32);
        body.extend_from_slice(&wasm[lstart..ostart]);
        if added > 0 {
            leb(&mut body, added);
            body.push(0x7f);
        }
        body.extend_from_slice(&fx.out);
        leb(&mut code, body.len() as u32);
        code.extend_from_slice(&body);
    }
    // the _start wrapper: call it, trap if an exception got out
    let wrapper = nimp + nd as u32;
    if let Some(s) = start {
        let mut body = vec![0, 0x10];
        leb(&mut body, s);
        body.push(0x23);
        leb(&mut body, exc);
        body.extend_from_slice(&[0x04, 0x40, 0x00, 0x0b, 0x0b]);
        leb(&mut code, body.len() as u32);
        code.extend_from_slice(&body);
    }

    let mut out = wasm[..8].to_vec();
    let new_global = [0x7f, 0x01, 0x41, 0x00, 0x0b];
    let mut globals_done = false;
    for &(id, s, t) in &secs {
        if id != 0 && !globals_done && rank(id) > rank(6) {
            let mut c = vec![2];
            c.extend_from_slice(&new_global);
            c.extend_from_slice(&new_global);
            section(&mut out, 6, &c);
            globals_done = true;
        }
        match id {
            13 => {}
            6 => {
                let r = wasmparser::GlobalSectionReader::new(rd(s, t)).map_err(e)?;
                let mut c = Vec::new();
                leb(&mut c, r.count() + 2);
                c.extend_from_slice(&wasm[r.original_position()..t]);
                c.extend_from_slice(&new_global);
                c.extend_from_slice(&new_global);
                section(&mut out, 6, &c);
                globals_done = true;
            }
            3 if start.is_some() => {
                let r = wasmparser::FunctionSectionReader::new(rd(s, t)).map_err(e)?;
                let mut c = Vec::new();
                leb(&mut c, r.count() + 1);
                c.extend_from_slice(&wasm[r.original_position()..t]);
                leb(&mut c, *funcs.get(start.unwrap_or(0) as usize).ok_or("bad _start index")?);
                section(&mut out, 3, &c);
            }
            7 if start.is_some() => {
                let r = wasmparser::ExportSectionReader::new(rd(s, t)).map_err(e)?;
                let mut c = Vec::new();
                leb(&mut c, r.count());
                for x in r {
                    let x = x.map_err(e)?;
                    leb(&mut c, x.name.len() as u32);
                    c.extend_from_slice(x.name.as_bytes());
                    let (k, i) = match x.kind {
                        ExternalKind::Func if x.name == "_start" => (0, wrapper),
                        ExternalKind::Func => (0, x.index),
                        ExternalKind::Table => (1, x.index),
                        ExternalKind::Memory => (2, x.index),
                        ExternalKind::Global => (3, x.index),
                        ExternalKind::Tag => (4, x.index),
                    };
                    c.push(k);
                    leb(&mut c, i);
                }
                section(&mut out, 7, &c);
            }
            10 => section(&mut out, 10, &code),
            _ => section(&mut out, id, &wasm[s..t]),
        }
    }
    if !globals_done {
        let mut c = vec![2];
        c.extend_from_slice(&new_global);
        c.extend_from_slice(&new_global);
        section(&mut out, 6, &c);
    }
    Ok(Some(out))
}

impl Fx<'_> {
    // the catch path after the tag check: keep tag and payload for rethrow, clear the exception, push the payload
    fn caught(&mut self, l: u32, payload: u32, push: bool) {
        for (g, k) in [(self.exc, l), (payload, l + 1)] {
            self.out.push(0x23);
            leb(&mut self.out, g);
            self.out.push(0x21);
            leb(&mut self.out, k);
        }
        self.out.extend_from_slice(&[0x41, 0, 0x24]);
        leb(&mut self.out, self.exc);
        if push {
            self.out.push(0x20);
            leb(&mut self.out, l + 1);
        }
    }
}
