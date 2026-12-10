// T190 spike: CoreMark-like kernels (list sort/find, integer matrix, state machine, CRC) plus a float loop and a
// host-call loop, each timed by the program itself through clock_time_get so wasmi and Wasmtime are measured the
// same way. `wtbench hello` only prints a greeting. Output: one line per kernel (ms, checksum), then the total.
use std::hint::black_box;
use std::time::Instant;

fn crc16(mut crc: u16, data: u8) -> u16 {
    crc ^= data as u16;
    for _ in 0..8 {
        crc = if crc & 1 != 0 { (crc >> 1) ^ 0xA001 } else { crc >> 1 };
    }
    crc
}

fn list(n: usize, seed: u32) -> u32 {
    // linked list in a Vec (next indices), insertion-sorted by a scrambled key, then searched
    let mut key: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761) ^ seed).collect();
    let mut next = vec![usize::MAX; n];
    let mut head = usize::MAX;
    for i in 0..n {
        let (mut prev, mut cur) = (usize::MAX, head);
        while cur != usize::MAX && key[cur] < key[i] {
            prev = cur;
            cur = next[cur];
        }
        next[i] = cur;
        if prev == usize::MAX { head = i } else { next[prev] = i }
    }
    let mut sum = 0u32;
    for q in 0..n / 4 {
        let want = key[(q * 7) % n];
        let mut cur = head;
        while cur != usize::MAX && key[cur] != want {
            cur = next[cur];
        }
        sum = sum.wrapping_add(cur as u32);
    }
    key[0] = black_box(key[0]);
    sum
}

fn matrix(n: usize, seed: i32) -> u32 {
    let a: Vec<i32> = (0..n * n).map(|i| (i as i32 ^ seed) % 37 - 18).collect();
    let b: Vec<i32> = (0..n * n).map(|i| (i as i32).wrapping_mul(seed | 1) % 29 - 14).collect();
    let mut c = vec![0i32; n * n];
    for i in 0..n {
        for k in 0..n {
            let x = a[i * n + k];
            for j in 0..n {
                c[i * n + j] = c[i * n + j].wrapping_add(x.wrapping_mul(b[k * n + j]));
            }
        }
    }
    c.iter().fold(0u16, |h, &v| crc16(h, v as u8) ^ (v >> 8) as u16) as u32
}

fn state(n: usize, seed: u32) -> u32 {
    // CoreMark's core_state: classify comma-separated tokens as int, float, scientific or invalid
    let pats: [&[u8]; 6] = [b"5012", b"1234", b"-874", b"+122", b"35.54400", b"5.500e+3"];
    let mut buf = Vec::with_capacity(n * 10);
    let mut r = seed;
    for _ in 0..n {
        r = r.wrapping_mul(1103515245).wrapping_add(12345);
        buf.extend_from_slice(pats[(r >> 16) as usize % 6]);
        if r & 0x100 != 0 {
            let at = buf.len() - 2;
            buf[at] = b'x';
        }
        buf.push(b',');
    }
    let mut counts = [0u32; 5];
    let mut st = 0usize; // 0 start, 1 int, 2 float, 3 exp, 4 invalid
    for &ch in &buf {
        if ch == b',' {
            counts[st] += 1;
            st = 0;
            continue;
        }
        st = match (st, ch) {
            (0, b'+' | b'-' | b'0'..=b'9') => 1,
            (1, b'0'..=b'9') => 1,
            (1, b'.') => 2,
            (2, b'0'..=b'9') => 2,
            (2, b'e' | b'E') => 3,
            (3, b'0'..=b'9' | b'+' | b'-') => 3,
            _ => 4,
        };
    }
    counts.iter().fold(0u16, |h, &c| crc16(crc16(h, c as u8), (c >> 8) as u8)) as u32
}

fn floats(n: usize) -> u32 {
    let (mut x, mut v, mut e) = (1.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let a = -x / (1.0 + x * x).sqrt() + (i as f64 * 1e-6).sin() * 0.0;
        v += a * 0.001;
        x += v * 0.001;
        e += 0.5 * v * v + x.abs().mul_add(0.25, -0.125);
    }
    (e * 1000.0) as i64 as u32 ^ (x * 1e6) as i64 as u32
}

fn hostcalls(n: usize) -> u32 {
    let t = Instant::now();
    let mut s = 0u128;
    for _ in 0..n {
        s += black_box(t.elapsed()).as_nanos();
    }
    black_box(s);
    n as u32 // the sum is timing-dependent: keep the checksum deterministic
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("hello") {
        println!("hello from wtbench ({} args)", args.len());
        return;
    }
    let scale: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let all = Instant::now();
    let mut total = 0u32;
    let run = |name: &str, n: usize, f: &dyn Fn() -> u32, total: &mut u32| {
        let t = Instant::now();
        let c = f();
        let us = t.elapsed().as_micros();
        *total = total.wrapping_add(c);
        println!("{name:9} {:>9}.{:03} ms  check {c:08x}  ({n} per op: {} ns)", us / 1000, us % 1000, us * 1000 / n.max(1) as u128);
    };
    run("list", 2000 * scale, &|| (0..scale).fold(0, |h, s| h ^ list(2000, s as u32)), &mut total);
    run("matrix", 120 * scale, &|| (0..scale).fold(0, |h, s| h ^ matrix(120, s as i32 + 7)), &mut total);
    run("state", 200_000 * scale, &|| (0..scale).fold(0, |h, s| h ^ state(200_000, s as u32)), &mut total);
    run("crc", 4_000_000 * scale, &|| (0..4_000_000 * scale).fold(0xffff, |h, i| crc16(h, i as u8)) as u32, &mut total);
    run("floats", 2_000_000 * scale, &|| floats(2_000_000 * scale), &mut total);
    run("hostcall", 100_000 * scale, &|| hostcalls(100_000 * scale), &mut total);
    let us = all.elapsed().as_micros();
    println!("total     {:>9}.{:03} ms  check {total:08x}", us / 1000, us % 1000);
}
