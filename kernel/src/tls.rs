// E8 phase 3: TLS client (https) on rustls 0.23 without std: its unbuffered API over net::Tcp, the pure-Rust
// RustCrypto provider (rustls-rustcrypto; the SIMD backends are off by --cfg in .cargo/config.toml, the kernel's
// Rust code has no SSE), Mozilla's root store (webpki-roots), the RTC as clock and RDRAND as the RNG.
use crate::http::Conn;
use crate::net::Tcp;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use rustls::client::UnbufferedClientConnection;
use rustls::unbuffered::{ConnectionState, EncodeError, EncryptError};
use rustls::ClientConfig;

#[derive(Debug)]
struct Clock;

impl rustls::time_provider::TimeProvider for Clock {
    fn current_time(&self) -> Option<rustls::pki_types::UnixTime> {
        Some(rustls::pki_types::UnixTime::since_unix_epoch(core::time::Duration::from_secs(crate::sys::unix_time())))
    }
}

/// RDRAND for getrandom (rustls-rustcrypto's key shares and nonces). No RDRAND: fail, so no TLS on such CPUs.
fn rdrand(buf: &mut [u8]) -> Result<(), getrandom::Error> {
    if unsafe { core::arch::x86_64::__cpuid(1) }.ecx & (1 << 30) == 0 {
        return Err(getrandom::Error::UNSUPPORTED);
    }
    for ch in buf.chunks_mut(8) {
        let mut v = 0u64;
        let mut ok = 0u8;
        for _ in 0..32 {
            unsafe { core::arch::asm!("rdrand {0}; setc {1}", out(reg) v, out(reg_byte) ok, options(nomem, nostack)) };
            if ok == 1 {
                break;
            }
        }
        if ok != 1 {
            return Err(getrandom::Error::UNSUPPORTED);
        }
        ch.copy_from_slice(&v.to_le_bytes()[..ch.len()]);
    }
    Ok(())
}
getrandom::register_custom_getrandom!(rdrand);

static CONFIG: spin::Once<Arc<ClientConfig>> = spin::Once::new();

fn config() -> Result<Arc<ClientConfig>, String> {
    if let Some(c) = CONFIG.get() {
        return Ok(c.clone());
    }
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let c = ClientConfig::builder_with_details(Arc::new(rustls_rustcrypto::provider()), Arc::new(Clock))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("TLS setup: {}", e))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(CONFIG.call_once(|| Arc::new(c)).clone())
}

pub struct Tls {
    tcp: Tcp,
    conn: UnbufferedClientConnection,
    inb: Vec<u8>,   // TLS bytes from the network, not processed yet
    used: usize,
    out: Vec<u8>,   // TLS bytes to send at the next TransmitTlsData
    plain: Vec<u8>, // decrypted application data not read yet
    eof: bool,
}

enum Step {
    Again,
    NeedNet,
    Sent,
    Idle,
    Eof,
}

impl Tls {
    pub fn new(tcp: Tcp, host: &str) -> Result<Tls, String> {
        let name = rustls::pki_types::ServerName::try_from(String::from(host)).map_err(|_| format!("bad TLS name {}", host))?;
        let conn = UnbufferedClientConnection::new(config()?, name).map_err(|e| format!("TLS: {}", e))?;
        let mut t = Tls { tcp, conn, inb: vec![0; 64 << 10], used: 0, out: Vec::new(), plain: Vec::new(), eof: false };
        // handshake: until the connection may send application data
        loop {
            match t.step(None)? {
                Step::Idle => return Ok(t),
                Step::NeedNet => t.fill()?,
                Step::Eof => return Err("TLS: the server closed the connection during the handshake".into()),
                Step::Again | Step::Sent => {}
            }
        }
    }

    /// More TLS bytes from TCP into inb.
    fn fill(&mut self) -> Result<(), String> {
        if self.used == self.inb.len() {
            self.inb.resize(self.inb.len() * 2, 0);
        }
        let n = Conn::read(&mut self.tcp, &mut self.inb[self.used..])?;
        if n == 0 {
            self.eof = true;
            return Err("connection closed by the server".into());
        }
        self.used += n;
        Ok(())
    }

    /// One state of the connection. `send`: application data to encrypt when the connection allows it.
    fn step(&mut self, send: Option<&[u8]>) -> Result<Step, String> {
        let st = self.conn.process_tls_records(&mut self.inb[..self.used]);
        let mut discard = st.discard;
        let state = st.state.map_err(|e| format!("TLS: {}", e))?;
        let r = match state {
            ConnectionState::ReadTraffic(mut s) => {
                while let Some(rec) = s.next_record() {
                    let rec = rec.map_err(|e| format!("TLS: {}", e))?;
                    discard += rec.discard;
                    self.plain.extend_from_slice(rec.payload);
                }
                Step::Again
            }
            ConnectionState::EncodeTlsData(mut s) => {
                let mut b = vec![0u8; 16 << 10];
                let n = match s.encode(&mut b) {
                    Ok(n) => n,
                    Err(EncodeError::InsufficientSize(e)) => {
                        b.resize(e.required_size, 0);
                        s.encode(&mut b).map_err(|e| format!("TLS: {}", e))?
                    }
                    Err(e) => return Err(format!("TLS: {}", e)),
                };
                self.out.extend_from_slice(&b[..n]);
                Step::Again
            }
            ConnectionState::TransmitTlsData(s) => {
                let o = core::mem::take(&mut self.out);
                Conn::write_all(&mut self.tcp, &o)?;
                s.done();
                Step::Again
            }
            ConnectionState::BlockedHandshake => Step::NeedNet,
            ConnectionState::WriteTraffic(mut w) => match send {
                Some(d) => {
                    let mut b = vec![0u8; d.len() + 1024];
                    let n = match w.encrypt(d, &mut b) {
                        Ok(n) => n,
                        Err(EncryptError::InsufficientSize(e)) => {
                            b.resize(e.required_size, 0);
                            w.encrypt(d, &mut b).map_err(|e| format!("TLS: {}", e))?
                        }
                        Err(e) => return Err(format!("TLS: {}", e)),
                    };
                    Conn::write_all(&mut self.tcp, &b[..n])?;
                    Step::Sent
                }
                None => Step::Idle,
            },
            ConnectionState::PeerClosed | ConnectionState::Closed => Step::Eof,
            _ => return Err("TLS: unexpected connection state".into()),
        };
        if discard > 0 {
            self.inb.copy_within(discard..self.used, 0);
            self.used -= discard;
        }
        Ok(r)
    }
}

impl Conn for Tls {
    fn write_all(&mut self, d: &[u8]) -> Result<(), String> {
        for chunk in d.chunks(16 << 10) {
            loop {
                match self.step(Some(chunk))? {
                    Step::Sent => break,
                    Step::NeedNet => self.fill()?,
                    Step::Eof => return Err("TLS: connection closed".into()),
                    Step::Again | Step::Idle => {}
                }
            }
        }
        Ok(())
    }

    fn read(&mut self, b: &mut [u8]) -> Result<usize, String> {
        loop {
            if !self.plain.is_empty() {
                let n = b.len().min(self.plain.len());
                b[..n].copy_from_slice(&self.plain[..n]);
                self.plain.drain(..n);
                return Ok(n);
            }
            if self.eof {
                return Ok(0);
            }
            match self.step(None)? {
                Step::Eof => {
                    self.eof = true;
                }
                // nothing decrypted yet: more bytes from the network (a server that closes without close_notify
                // ends the body here, as HTTP/1.1 with Connection: close allows)
                Step::Idle | Step::NeedNet => {
                    if self.fill().is_err() {
                        self.eof = true;
                    }
                }
                Step::Again | Step::Sent => {}
            }
        }
    }
}
