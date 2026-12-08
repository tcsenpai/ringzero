// E8 phase 2/3: an HTTP/1.1 client over net::Tcp (http://) or tls::Tls (https://), and `!curl`.
// One request per connection (Connection: close), Content-Length, chunked or read-to-close bodies, redirects
// with -L (at most 5), body kept in memory up to MAX_BODY.
use crate::net::{self, Tcp};
use crate::{fs, println};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

const MAX_BODY: usize = 32 << 20;
const IO_MS: u64 = 30_000;
const UA: &str = concat!("ringzero/", env!("CARGO_PKG_VERSION"));

/// A byte stream the client talks to: plain TCP or TLS on top of it.
pub trait Conn {
    fn write_all(&mut self, d: &[u8]) -> Result<(), String>;
    /// Ok(0) = end of stream.
    fn read(&mut self, b: &mut [u8]) -> Result<usize, String>;
}

impl Conn for Tcp {
    fn write_all(&mut self, d: &[u8]) -> Result<(), String> {
        Tcp::write_all(self, d, IO_MS).map_err(String::from)
    }
    fn read(&mut self, b: &mut [u8]) -> Result<usize, String> {
        Tcp::read(self, b, IO_MS).map_err(String::from)
    }
}

pub struct Url {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    pub path: String,
}

pub fn parse_url(u: &str) -> Result<Url, String> {
    let (tls, rest) = if let Some(r) = u.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = u.strip_prefix("http://") {
        (false, r)
    } else if u.contains("://") {
        return Err(format!("unsupported scheme in {} (http and https only)", u));
    } else {
        (false, u) // curl's default: a bare host is http
    };
    let (hp, path) = match rest.find(['/', '?']) {
        Some(i) if rest.as_bytes()[i] == b'/' => (&rest[..i], rest[i..].to_string()),
        Some(i) => (&rest[..i], format!("/{}", &rest[i..])),
        None => (rest, "/".to_string()),
    };
    let (host, port) = match hp.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().map_err(|_| format!("bad port in {}", u))?),
        None => (hp, if tls { 443 } else { 80 }),
    };
    if host.is_empty() {
        return Err(format!("no host in {}", u));
    }
    Ok(Url { tls, host: host.to_ascii_lowercase(), port, path })
}

pub struct Response {
    pub status: u16,
    pub reason: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn header(&self, k: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str())
    }
}

fn open(u: &Url) -> Result<alloc::boxed::Box<dyn Conn>, String> {
    let ip = net::resolve(&u.host, 5000).map_err(|e| format!("{}: {}", u.host, e))?;
    let tcp = Tcp::connect(ip, u.port, 10_000).map_err(|e| format!("{} ({}:{}): {}", u.host, ip, u.port, e))?;
    if u.tls {
        Ok(alloc::boxed::Box::new(crate::tls::Tls::new(tcp, &u.host)?))
    } else {
        Ok(alloc::boxed::Box::new(tcp))
    }
}

/// One request; `head` = HEAD (no body). The body stops at MAX_BODY.
pub fn request(u: &Url, method: &str, extra: &[(&str, &str)], body: &[u8]) -> Result<Response, String> {
    let mut c = open(u)?;
    let host = if (u.tls && u.port == 443) || (!u.tls && u.port == 80) { u.host.clone() } else { format!("{}:{}", u.host, u.port) };
    let mut req = format!("{} {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: {}\r\nAccept: */*\r\nConnection: close\r\n", method, u.path, host, UA);
    for (k, v) in extra {
        req.push_str(&format!("{}: {}\r\n", k, v));
    }
    if !body.is_empty() || method == "POST" || method == "PUT" {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    req.push_str("\r\n");
    c.write_all(req.as_bytes())?;
    if !body.is_empty() {
        c.write_all(body)?;
    }
    // headers
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 16384];
    let hend = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        if buf.len() > 64 << 10 {
            return Err("response headers larger than 64 KiB".into());
        }
        let n = c.read(&mut tmp)?;
        if n == 0 {
            return Err("connection closed before the response headers".into());
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..hend]).into_owned();
    let mut rest = buf[hend + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let mut sp = status_line.splitn(3, ' ');
    let ver = sp.next().unwrap_or("");
    if !ver.starts_with("HTTP/") {
        return Err(format!("not an HTTP response: {:.60}", status_line));
    }
    let status = sp.next().and_then(|s| s.parse().ok()).ok_or("bad status line")?;
    let reason = sp.next().unwrap_or("").to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_string(), v.trim().to_string())))
        .collect();
    let mut r = Response { status, reason, headers, body: Vec::new() };
    if method == "HEAD" || status == 204 || status == 304 || (100..200).contains(&status) {
        return Ok(r);
    }
    let chunked = r.header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let clen = r.header("content-length").and_then(|v| v.parse::<usize>().ok());
    // read the raw body (to close, or to Content-Length), then decode chunks
    let want = if chunked { usize::MAX } else { clen.unwrap_or(usize::MAX) };
    while rest.len() < want.min(MAX_BODY + 1) {
        if chunked && chunked_done(&rest) {
            break;
        }
        let n = c.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        rest.extend_from_slice(&tmp[..n]);
    }
    if let Some(l) = clen {
        rest.truncate(l);
    }
    r.body = if chunked { dechunk(&rest)? } else { rest };
    r.body.truncate(MAX_BODY);
    Ok(r)
}

/// True once `b` holds the terminating zero-size chunk.
fn chunked_done(b: &[u8]) -> bool {
    let mut i = 0;
    loop {
        let Some(e) = b[i..].windows(2).position(|w| w == b"\r\n") else { return false };
        let line = core::str::from_utf8(&b[i..i + e]).unwrap_or("");
        let Ok(n) = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16) else { return false };
        if n == 0 {
            return true;
        }
        i += e + 2 + n + 2;
        if i > b.len() {
            return false;
        }
    }
}

fn dechunk(b: &[u8]) -> Result<Vec<u8>, String> {
    let mut o = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let e = b[i..].windows(2).position(|w| w == b"\r\n").ok_or("truncated chunk header")?;
        let line = core::str::from_utf8(&b[i..i + e]).map_err(|_| "bad chunk header")?;
        let n = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16).map_err(|_| "bad chunk size")?;
        if n == 0 {
            break;
        }
        let s = i + e + 2;
        o.extend_from_slice(&b[s..(s + n).min(b.len())]);
        i = s + n + 2;
    }
    Ok(o)
}

/// Follow redirects (at most 5) when `follow`; returns the last response and its URL.
pub fn get(url: &str, method: &str, follow: bool) -> Result<(Response, String), String> {
    let mut cur = url.to_string();
    for _ in 0..6 {
        let u = parse_url(&cur)?;
        let r = request(&u, method, &[], &[])?;
        if follow && matches!(r.status, 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = r.header("location") {
                cur = if loc.contains("://") {
                    loc.to_string()
                } else if loc.starts_with('/') {
                    format!("{}://{}:{}{}", if u.tls { "https" } else { "http" }, u.host, u.port, loc)
                } else {
                    let base = u.path.rsplit_once('/').map(|(b, _)| b).unwrap_or("");
                    format!("{}://{}:{}{}/{}", if u.tls { "https" } else { "http" }, u.host, u.port, base, loc)
                };
                continue;
            }
        }
        return Ok((r, cur));
    }
    Err("more than 5 redirects".into())
}

/// Write a body of any size (fs::write stops at fs::WRITE_MAX): create or empty the file, then append in blocks.
fn save(p: &str, data: &[u8]) -> Result<(), &'static str> {
    fs::write(p, &[])?;
    let mut f = fs::open(p)?;
    let mut off = 0u64;
    for ch in data.chunks(fs::WRITE_MAX) {
        off = fs::write_file_at(&mut f, off, ch)?;
    }
    Ok(())
}

/// `!curl [-L] [-I] [-o PATH] URL`
pub fn shell_cmd(arg: &str) {
    let (mut follow, mut head, mut out, mut url) = (false, false, None, None);
    let mut it = arg.split_whitespace();
    while let Some(a) = it.next() {
        match a {
            "-L" => follow = true,
            "-I" => head = true,
            "-o" => out = it.next(),
            _ if a.starts_with('-') => return println!("[curl] unknown option {} (supported: -L -I -o PATH)", a),
            _ => url = Some(a),
        }
    }
    let Some(url) = url else { return println!("usage: !curl [-L] [-I] [-o PATH] URL") };
    if !net::present() {
        return println!("[curl] no network device");
    }
    let (r, last) = match get(url, if head { "HEAD" } else { "GET" }, follow) {
        Ok(x) => x,
        Err(e) => return println!("[curl] {}", e),
    };
    if head {
        println!("HTTP/1.1 {} {}", r.status, r.reason);
        for (k, v) in &r.headers {
            println!("{}: {}", k, v);
        }
        return;
    }
    if !follow && matches!(r.status, 301 | 302 | 303 | 307 | 308) {
        println!("[curl] {} {}: redirect to {} (add -L to follow)", r.status, r.reason, r.header("location").unwrap_or("?"));
        return;
    }
    if let Some(p) = out {
        let p = match fs::canon(p) {
            Ok(p) => p,
            Err(e) => return println!("[curl] {}", e),
        };
        match save(&p, &r.body) {
            Ok(()) => println!("[curl] {} {}: {} bytes saved to {}{}", r.status, r.reason, r.body.len(), p,
                if last != url { format!(" (from {})", last) } else { String::new() }),
            Err(e) => println!("[curl] {}: {}", p, e),
        }
        return;
    }
    match core::str::from_utf8(&r.body) {
        Ok(t) => {
            let shown = t.char_indices().take_while(|(i, _)| *i < 64 << 10).map(|(_, c)| c).collect::<String>();
            println!("{}", shown);
            if shown.len() < t.len() {
                println!("[curl] first {} of {} bytes shown (use -o PATH)", shown.len(), t.len());
            }
            if r.status >= 400 {
                println!("[curl] HTTP {} {}", r.status, r.reason);
            }
        }
        Err(_) => println!("[curl] {} {}: {} bytes of binary data (use -o PATH)", r.status, r.reason, r.body.len()),
    }
}

/// Boot self-test of the URL parser and the chunk decoder (no network).
pub fn selftest() -> bool {
    let u = parse_url("https://Example.com:8443/a/b?x=1");
    let v = parse_url("example.com?q");
    let ok_url = u.is_ok_and(|u| u.tls && u.host == "example.com" && u.port == 8443 && u.path == "/a/b?x=1")
        && v.is_ok_and(|v| !v.tls && v.port == 80 && v.path == "/?q")
        && parse_url("ftp://x").is_err();
    let ch = b"4\r\nWiki\r\n5;x=y\r\npedia\r\n0\r\n\r\n";
    ok_url && chunked_done(ch) && !chunked_done(&ch[..10]) && dechunk(ch).is_ok_and(|b| b == b"Wikipedia")
}
