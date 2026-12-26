//! The QUIC connections of a relay or a client: `quinn-proto`'s state
//! machine, driven from the caller's own loop over one UDP socket (no async
//! runtime, no threads). What it sends goes through the [`Emulator`].
//!
//! A pass of the caller's loop is [`Link::poll`] (what arrived), any
//! [`Link::send`] and [`Link::repeat`], then [`Link::flush`] (what is due
//! leaves). Nothing blocks.
//!
//! **Goodbye.** QUIC's own close is sent once and never acknowledged: a peer
//! that misses it hears a reset or nothing, and not why. So [`Link::close`]
//! says the code and the reason on a stream of their own, ahead of what is
//! still on the packets' stream, and QUIC repeats them until they arrive.
//! The connection ends once the peer has acknowledged them, or closed it
//! after reading them, or after [`GOODBYE_LIMIT`].

use crate::{Emulator, Packet, REFUSED, receive};
use anyhow::{Context, Result, ensure};
use quinn_proto::congestion::{Controller, ControllerFactory, CubicConfig};
use quinn_proto::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn_proto::{
    ClientConfig, Connection, ConnectionError, ConnectionHandle, DatagramEvent, Dir, Endpoint, EndpointConfig,
    RttEstimator, ServerConfig, StreamEvent, StreamId, TransportConfig, VarInt,
};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, verify_tls12_signature, verify_tls13_signature};
use rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{CertificateError, DigitallySignedStruct, SignatureScheme};
use std::any::Any;
use std::collections::BTreeMap;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Both sides must name the same protocol: change it with [`Packet`].
const ALPN: &[u8] = b"ae-lockstep/7";

/// The name in the relay's certificate. The client checks the certificate's
/// hash, not this.
const RELAY_NAME: &str = "ae-relay";

/// The largest packet on a stream.
pub(crate) const MAX_PACKET: usize = 4 << 20;

/// A connection is lost after this long without a packet. The player may
/// join again.
const IDLE_MS: u32 = 10_000;

/// A peer that has not acknowledged a goodbye after this long is gone: as
/// long as a silent connection is kept.
const GOODBYE_LIMIT: Duration = Duration::from_millis(IDLE_MS as u64);

/// The longest goodbye.
const MAX_GOODBYE: usize = 64 * 1024;

/// The least that may be in flight. Random loss alone would otherwise take
/// the window down to two packets, and a game sends what its players order
/// whatever the network does: a tick of 100 orders is 5 kB, 20 kB with its
/// repeats, all within a round trip of 100 ms.
const MIN_WINDOW: u64 = 64 * 1024;

pub type Id = ConnectionHandle;

#[derive(Debug)]
pub enum Event {
    Connected,
    Packet(Packet),
    /// The connection is over. `code` is the peer's, if it closed it.
    Closed {
        code: Option<u32>,
        reason: String,
    },
}

struct Conn {
    inner: Connection,
    stream: Option<StreamId>,
    /// Bytes the stream has not taken yet, and bytes of an unfinished packet.
    out: Vec<u8>,
    inbox: Vec<u8>,
    /// Over for the caller, closed from here or by the peer: what still
    /// arrives is nobody's.
    closed: bool,
    /// What this side says as it closes, until the peer has it.
    goodbye: Option<Goodbye>,
    /// The stream of the peer's goodbye, and what came of it.
    farewell: Option<(StreamId, Vec<u8>)>,
}

struct Goodbye {
    stream: StreamId,
    /// Bytes the stream has not taken yet.
    out: Vec<u8>,
    code: u32,
    reason: String,
    until: Instant,
}

pub struct Link {
    socket: UdpSocket,
    endpoint: Endpoint,
    conns: BTreeMap<Id, Conn>,
    /// Connections at once, at most.
    room: usize,
    buf: Vec<u8>,
    pub net: Emulator,
}

/// SHA-256 of a certificate.
fn fingerprint(cert: &[u8]) -> [u8; 32] {
    ring::digest::digest(&ring::digest::SHA256, cert)
        .as_ref()
        .try_into()
        .unwrap()
}

/// Random bytes nobody can guess.
pub fn secret<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0; N];
    ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut bytes)
        .ok()
        .context("the system's random numbers")?;
    Ok(bytes)
}

/// ring's, for a build without the C toolchain and cmake aws-lc-rs needs. It
/// is marked deprecated for having no post-quantum key exchange; a match's
/// orders need no secrecy for decades.
#[allow(deprecated)]
fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn transport() -> Arc<TransportConfig> {
    let mut t = TransportConfig::default();
    t.max_concurrent_bidi_streams(1u32.into())
        // The goodbye's.
        .max_concurrent_uni_streams(1u32.into())
        .max_idle_timeout(Some(VarInt::from_u32(IDLE_MS).into()))
        .keep_alive_interval(Some(Duration::from_millis(2500)))
        // 1,200 bytes pass on any path: no probes for more.
        .mtu_discovery_config(None)
        // Old repeats make way for new ones.
        .datagram_send_buffer_size(16 * 1200)
        .congestion_controller_factory(Arc::new(Window));
    Arc::new(t)
}

impl Link {
    fn new(bind: SocketAddr, server: Option<Arc<ServerConfig>>, room: usize, net: Emulator) -> Result<Self> {
        let socket = UdpSocket::bind(bind).with_context(|| format!("bind {bind}"))?;
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket,
            endpoint: Endpoint::new(Arc::new(EndpointConfig::default()), server, false, None),
            conns: BTreeMap::new(),
            room,
            buf: vec![0; 65536],
            net,
        })
    }

    /// A relay on `bind` with a new certificate, and the certificate's hash.
    /// Beyond `room` connections it refuses more.
    pub fn relay(bind: SocketAddr, room: usize, net: Emulator) -> Result<(Self, [u8; 32])> {
        let made = rcgen::generate_simple_self_signed([RELAY_NAME.to_string()])?;
        let cert = made.cert.der().clone();
        let hash = fingerprint(&cert);
        let key = PrivatePkcs8KeyDer::from(made.signing_key.serialize_der());
        let mut tls = rustls::ServerConfig::builder_with_provider(provider())
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_no_client_auth()
            .with_single_cert(vec![cert], key.into())?;
        tls.alpn_protocols = vec![ALPN.to_vec()];
        let mut config = ServerConfig::with_crypto(Arc::new(QuicServerConfig::try_from(tls)?));
        config.transport_config(transport());
        Ok((Self::new(bind, Some(Arc::new(config)), room, net)?, hash))
    }

    /// A client of the relay at `to` whose certificate has this hash.
    pub fn client(to: SocketAddr, relay: [u8; 32], net: Emulator) -> Result<(Self, Id)> {
        // Any local address of the relay's family: the system picks the
        // interface that reaches the relay.
        let any = match to {
            SocketAddr::V4(_) => (Ipv4Addr::UNSPECIFIED, 0).into(),
            SocketAddr::V6(_) => (Ipv6Addr::UNSPECIFIED, 0).into(),
        };
        let mut tls = rustls::ClientConfig::builder_with_provider(provider())
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(Pinned {
                hash: relay,
                provider: provider(),
            }))
            .with_no_client_auth();
        tls.alpn_protocols = vec![ALPN.to_vec()];
        let mut config = ClientConfig::new(Arc::new(QuicClientConfig::try_from(tls)?));
        config.transport_config(transport());
        let mut link = Self::new(any, None, 1, net)?;
        let (id, inner) = link.endpoint.connect(Instant::now(), config, to, RELAY_NAME)?;
        link.conns.insert(id, Conn::new(inner));
        Ok((link, id))
    }

    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.socket.local_addr()?)
    }

    /// Take what arrived and run the timers.
    pub fn poll(&mut self) -> Vec<(Id, Event)> {
        let Self {
            socket,
            endpoint,
            conns,
            room,
            buf,
            net,
        } = self;
        let now = Instant::now();
        let mut out = Vec::new();
        receive(socket, buf, |bytes, from| {
            if net.cut() {
                return;
            }
            out.clear();
            match endpoint.handle(now, from, None, None, bytes.into(), &mut out) {
                Some(DatagramEvent::ConnectionEvent(id, event)) => {
                    if let Some(c) = conns.get_mut(&id) {
                        c.inner.handle_event(event);
                    }
                }
                Some(DatagramEvent::NewConnection(incoming)) => {
                    // An address is asked to prove it is one before it costs
                    // anything: a forged one never answers.
                    let reply = if incoming.may_retry() && !incoming.remote_address_validated() {
                        endpoint.retry(incoming, &mut out).ok()
                    } else if conns.len() >= *room {
                        Some(endpoint.refuse(incoming, &mut out))
                    } else {
                        match endpoint.accept(incoming, now, &mut out, None) {
                            Ok((id, inner)) => {
                                conns.insert(id, Conn::new(inner));
                                None
                            }
                            Err(e) => e.response,
                        }
                    };
                    if let Some(t) = reply {
                        net.send(t.destination, out[..t.size].to_vec());
                    }
                }
                Some(DatagramEvent::Response(t)) => net.send(t.destination, out[..t.size].to_vec()),
                None => {}
            }
        });
        let mut events = Vec::new();
        for (id, c) in conns.iter_mut() {
            if c.inner.poll_timeout().is_some_and(|t| t <= now) {
                c.inner.handle_timeout(now);
            }
            c.events(now, |e| events.push((*id, e)));
            if c.goodbye.as_ref().is_some_and(|g| g.until <= now) {
                c.end(now);
            }
        }
        events
    }

    /// Send on the connection's stream: it arrives once, in order.
    pub fn send(&mut self, id: Id, packet: &Packet) -> Result<()> {
        let bytes = packet.encode();
        ensure!(bytes.len() <= MAX_PACKET, "a packet of {} bytes", bytes.len());
        if let Some(c) = self.conns.get_mut(&id).filter(|c| !c.closed) {
            c.out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            c.out.extend_from_slice(&bytes);
        }
        Ok(())
    }

    /// Send each of `packets(room)` in a datagram of at most `room` bytes,
    /// which may be lost.
    pub fn repeat(&mut self, id: Id, packets: impl FnOnce(usize) -> Vec<Packet>) {
        if let Some(c) = self.conns.get_mut(&id).filter(|c| !c.closed)
            && let Some(room) = c.inner.datagrams().max_size()
        {
            for packet in packets(room) {
                // It fits, and the peer takes datagrams: nothing to fail.
                let _ = c.inner.datagrams().send(packet.encode().into(), true);
            }
        }
    }

    /// Bytes given to [`Link::send`] that have not left yet.
    pub fn backlog(&self, id: Id) -> usize {
        self.conns.get(&id).map_or(0, |c| c.out.len())
    }

    /// The connection's smoothed round trip.
    pub fn rtt(&self, id: Id) -> Duration {
        self.conns.get(&id).map_or(Duration::ZERO, |c| c.inner.rtt())
    }

    /// Close a connection, whatever is still on its stream, and see to it
    /// that the peer hears why: it takes more passes of the caller's loop,
    /// or [`Link::finish`]. Nothing more comes from it.
    pub fn close(&mut self, id: Id, code: u32, reason: &str) {
        if let Some(c) = self.conns.get_mut(&id) {
            c.close(Instant::now(), code, reason);
        }
    }

    /// Send everything that may leave now.
    pub fn flush(&mut self) {
        let now = Instant::now();
        let (endpoint, net) = (&mut self.endpoint, &mut self.net);
        let mut out = Vec::new();
        self.conns.retain(|id, c| {
            c.write();
            loop {
                out.clear();
                let Some(t) = c.inner.poll_transmit(now, 1, &mut out) else {
                    break;
                };
                net.send(t.destination, out[..t.size].to_vec());
            }
            while let Some(e) = c.inner.poll_endpoint_events() {
                if let Some(e) = endpoint.handle_event(*id, e) {
                    c.inner.handle_event(e);
                }
            }
            !c.inner.is_drained()
        });
        net.flush(&self.socket);
    }

    /// Before the link goes: stay until every peer of a closed connection
    /// has heard why, for `limit` at most.
    pub fn finish(&mut self, limit: Duration) {
        let started = Instant::now();
        loop {
            self.poll();
            self.flush();
            let heard = self.conns.values().all(|c| c.goodbye.is_none());
            if heard && self.net.idle() || started.elapsed() >= limit {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Conn {
    fn new(inner: Connection) -> Self {
        Self {
            inner,
            stream: None,
            out: Vec::new(),
            inbox: Vec::new(),
            closed: false,
            goodbye: None,
            farewell: None,
        }
    }

    /// Say goodbye. A peer whose handshake is not done has no stream to hear
    /// it on, and gets QUIC's close alone.
    fn close(&mut self, now: Instant, code: u32, reason: &str) {
        if self.closed {
            return;
        }
        self.closed = true;
        self.out.clear();
        let Some(stream) = self.inner.streams().open(Dir::Uni) else {
            self.inner.close(now, code.into(), reason.as_bytes().to_vec().into());
            return;
        };
        // Ahead of the bundles still on their way.
        let _ = self.inner.send_stream(stream).set_priority(1);
        let mut out = code.to_le_bytes().to_vec();
        out.extend_from_slice(reason.as_bytes());
        out.truncate(MAX_GOODBYE);
        self.goodbye = Some(Goodbye {
            stream,
            out,
            code,
            reason: reason.to_string(),
            until: now + GOODBYE_LIMIT,
        });
    }

    /// The peer has the goodbye, or never will.
    fn end(&mut self, now: Instant) {
        if let Some(g) = self.goodbye.take() {
            self.inner.close(now, g.code.into(), g.reason.into_bytes().into());
        }
    }

    /// Take what came of the peer's goodbye. Once it is whole the connection
    /// is over, and closing it tells the peer that it was heard.
    fn hear(&mut self, now: Instant, f: &mut impl FnMut(Event)) -> Result<()> {
        let Some((id, words)) = &mut self.farewell else {
            return Ok(());
        };
        let mut whole = false;
        if let Ok(mut chunks) = self.inner.recv_stream(*id).read(true) {
            while let Ok(next) = chunks.next(usize::MAX) {
                let Some(chunk) = next else {
                    whole = true;
                    break;
                };
                words.extend_from_slice(&chunk.bytes);
            }
            let _ = chunks.finalize();
        }
        ensure!(words.len() <= MAX_GOODBYE, "a goodbye of {} bytes", words.len());
        if whole {
            let (code, reason) = words.split_first_chunk().context("a goodbye without a code")?;
            f(Event::Closed {
                code: Some(u32::from_le_bytes(*code)),
                reason: String::from_utf8_lossy(reason).into_owned(),
            });
            self.closed = true;
            self.inner.close(now, 0u32.into(), Default::default());
        }
        Ok(())
    }

    /// Hand `f` what happened, packets decoded. A peer that sends no valid
    /// packet is cut off.
    fn events(&mut self, now: Instant, mut f: impl FnMut(Event)) {
        while let Some(event) = self.inner.poll() {
            if self.closed {
                let heard = match event {
                    quinn_proto::Event::Stream(StreamEvent::Finished { id }) => {
                        self.goodbye.as_ref().is_some_and(|g| g.stream == id)
                    }
                    quinn_proto::Event::ConnectionLost { .. } => true,
                    _ => false,
                };
                if heard {
                    self.end(now);
                }
                continue;
            }
            let read = match event {
                quinn_proto::Event::Connected => {
                    if self.inner.side().is_client() {
                        self.stream = self.inner.streams().open(Dir::Bi);
                    }
                    f(Event::Connected);
                    Ok(())
                }
                quinn_proto::Event::Stream(StreamEvent::Opened { dir: Dir::Bi }) => {
                    self.stream = self.inner.streams().accept(Dir::Bi).or(self.stream);
                    self.read(&mut f)
                }
                quinn_proto::Event::Stream(StreamEvent::Opened { dir: Dir::Uni }) => {
                    self.farewell = self.inner.streams().accept(Dir::Uni).map(|id| (id, Vec::new()));
                    self.hear(now, &mut f)
                }
                quinn_proto::Event::Stream(StreamEvent::Readable { id }) if id.dir() == Dir::Uni => {
                    self.hear(now, &mut f)
                }
                quinn_proto::Event::Stream(StreamEvent::Readable { .. }) => self.read(&mut f),
                quinn_proto::Event::DatagramReceived => self.datagrams(&mut f),
                quinn_proto::Event::ConnectionLost { reason } => {
                    f(match reason {
                        ConnectionError::ApplicationClosed(c) => Event::Closed {
                            code: u32::try_from(c.error_code.into_inner()).ok(),
                            reason: String::from_utf8_lossy(&c.reason).into_owned(),
                        },
                        other => Event::Closed {
                            code: None,
                            reason: other.to_string(),
                        },
                    });
                    Ok(())
                }
                _ => Ok(()),
            };
            if let Err(e) = read {
                let reason = format!("a bad packet: {e:#}");
                self.close(now, REFUSED, &reason);
                f(Event::Closed { code: None, reason });
            }
        }
    }

    fn datagrams(&mut self, f: &mut impl FnMut(Event)) -> Result<()> {
        while let Some(bytes) = self.inner.datagrams().recv() {
            f(Event::Packet(Packet::decode(&bytes)?));
        }
        Ok(())
    }

    /// Take what the stream has, and the whole packets in it.
    fn read(&mut self, f: &mut impl FnMut(Event)) -> Result<()> {
        let Some(id) = self.stream else { return Ok(()) };
        let mut stream = self.inner.recv_stream(id);
        if let Ok(mut chunks) = stream.read(true) {
            while let Ok(Some(chunk)) = chunks.next(usize::MAX) {
                self.inbox.extend_from_slice(&chunk.bytes);
            }
            // `flush` sends what this frees, with the rest.
            let _ = chunks.finalize();
        }
        let mut at = 0;
        while let Some(size) = self.inbox.get(at..at + 4) {
            let size = u32::from_le_bytes(size.try_into().unwrap()) as usize;
            ensure!(size <= MAX_PACKET, "{size} bytes");
            let Some(bytes) = self.inbox.get(at + 4..at + 4 + size) else {
                break;
            };
            f(Event::Packet(Packet::decode(bytes)?));
            at += 4 + size;
        }
        self.inbox.drain(..at);
        Ok(())
    }

    /// Give the stream what it takes of `out`, and the goodbye's its own.
    fn write(&mut self) {
        if let Some(g) = self.goodbye.as_mut().filter(|g| !g.out.is_empty()) {
            let mut stream = self.inner.send_stream(g.stream);
            while !g.out.is_empty()
                && let Ok(n) = stream.write(&g.out)
            {
                g.out.drain(..n);
            }
            if g.out.is_empty() {
                let _ = stream.finish();
            }
        }
        let Some(id) = self.stream else { return };
        let mut written = 0;
        while written < self.out.len()
            && let Ok(n) = self.inner.send_stream(id).write(&self.out[written..])
        {
            written += n;
        }
        self.out.drain(..written);
    }
}

/// Accepts the one certificate with this hash, whoever signed it and
/// whatever name it has. The handshake's signature proves that the relay
/// holds its key.
#[derive(Debug)]
struct Pinned {
    hash: [u8; 32],
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for Pinned {
    fn verify_server_cert(
        &self,
        cert: &CertificateDer,
        _: &[CertificateDer],
        _: &ServerName,
        _: &[u8],
        _: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        if fingerprint(cert) == self.hash {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(CertificateError::ApplicationVerificationFailure.into())
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(message, cert, dss, &self.provider.signature_verification_algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(message, cert, dss, &self.provider.signature_verification_algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider.signature_verification_algorithms.supported_schemes()
    }
}

/// Cubic, with at least [`MIN_WINDOW`].
struct Window;

impl ControllerFactory for Window {
    fn build(self: Arc<Self>, now: Instant, mtu: u16) -> Box<dyn Controller> {
        Box::new(Floored(Arc::new(CubicConfig::default()).build(now, mtu)))
    }
}

struct Floored(Box<dyn Controller>);

impl Controller for Floored {
    fn on_sent(&mut self, now: Instant, bytes: u64, last: u64) {
        self.0.on_sent(now, bytes, last);
    }
    fn on_ack(&mut self, now: Instant, sent: Instant, bytes: u64, app_limited: bool, rtt: &RttEstimator) {
        self.0.on_ack(now, sent, bytes, app_limited, rtt);
    }
    fn on_end_acks(&mut self, now: Instant, in_flight: u64, app_limited: bool, largest: Option<u64>) {
        self.0.on_end_acks(now, in_flight, app_limited, largest);
    }
    fn on_congestion_event(&mut self, now: Instant, sent: Instant, persistent: bool, lost: u64) {
        self.0.on_congestion_event(now, sent, persistent, lost);
    }
    fn on_mtu_update(&mut self, mtu: u16) {
        self.0.on_mtu_update(mtu);
    }
    fn window(&self) -> u64 {
        self.0.window().max(MIN_WINDOW)
    }
    fn clone_box(&self) -> Box<dyn Controller> {
        Box::new(Self(self.0.clone_box()))
    }
    fn initial_window(&self) -> u64 {
        self.0.initial_window().max(MIN_WINDOW)
    }
    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{checkpoint, header};
    use crate::{Invite, LEFT};
    use ae_replay::Checkpoint;
    use ae_sim::input::{Command, TickBundle};

    fn big(tick: u64) -> Packet {
        Packet::Bundle(TickBundle {
            tick,
            commands: (0..40)
                .map(|i| Command {
                    player: i,
                    stream: tick,
                    bytes: vec![i as u8; 2000],
                })
                .collect(),
        })
    }

    /// Both ends of a connection over loopback, each losing a tenth of what
    /// it sends: join, then packets far larger than a datagram and repeats
    /// in datagrams, then a close with its reason.
    #[test]
    fn packets_cross_a_bad_network() {
        let bad = |seed| Emulator::new(5, 10, 0.1, seed);
        let (mut relay, hash) = Link::relay("127.0.0.1:0".parse().unwrap(), 4, bad(7)).unwrap();
        let token = secret().unwrap();
        let invite: Invite = Invite { relay: hash, token }.to_string().parse().unwrap();
        let (mut client, id) = Link::client(relay.local_addr().unwrap(), invite.relay, bad(8)).unwrap();
        let hello = Packet::Hello {
            token,
            header: header(),
            tick: 0,
            game: None,
            snapshot: false,
        };
        let mut got: Vec<Packet> = Vec::new();
        let mut outbox = crate::repeat::Outbox::default();
        let (mut repeats, mut closed) = (0, None);
        let started = Instant::now();
        while closed.is_none() {
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "{} packets, {repeats} repeats",
                got.len()
            );
            for (peer, event) in relay.poll() {
                match event {
                    Event::Packet(p @ Packet::Hello { .. }) => {
                        assert_eq!(p, hello);
                        for tick in 0..20 {
                            relay.send(peer, &big(tick)).unwrap();
                        }
                    }
                    Event::Packet(Packet::Repeats { want, .. }) => {
                        relay.repeat(peer, |room| outbox.packets(want, room, true));
                    }
                    Event::Packet(Packet::Digest(Checkpoint { tick, .. })) => {
                        relay.close(peer, 1, &format!("after {tick}"))
                    }
                    Event::Connected => {}
                    other => panic!("{other:?}"),
                }
            }
            for (_, event) in client.poll() {
                match event {
                    Event::Connected => client.send(id, &hello).unwrap(),
                    Event::Packet(Packet::Repeats { .. }) => repeats += 1,
                    Event::Packet(p) => {
                        got.push(p);
                        if got.len() == 20 {
                            client.send(id, &Packet::Digest(checkpoint(20))).unwrap();
                        }
                    }
                    Event::Closed { code, reason } => closed = Some((code, reason)),
                }
            }
            client.repeat(id, |room| outbox.packets(5, room, true));
            relay.flush();
            client.flush();
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(closed, Some((Some(1), "after 20".to_string())));
        assert_eq!(got, (0..20).map(big).collect::<Vec<_>>());
        assert!(repeats > 0);
        assert!(relay.net.dropped > 0 && client.net.dropped > 0);
    }

    fn hello() -> Packet {
        Packet::Hello {
            token: [0; 16],
            header: header(),
            tick: 0,
            game: None,
            snapshot: false,
        }
    }

    /// Whoever closes a connection right after the handshake, the other side
    /// hears why, whichever datagrams are lost: with QUIC's close alone about
    /// 1 client in 70 heard a reset. Few clients a relay, so that its
    /// socket's buffer takes them all at once.
    #[test]
    fn a_goodbye_arrives_on_a_bad_network() {
        const RELAYS: u64 = 16;
        const CLIENTS: u64 = 16;
        let run = |seed: u64| {
            // Every other relay's clients leave; the others' are refused.
            let leave = seed % 2 == 1;
            let bad = |n| Emulator::new(30, 20, 0.05, (seed * (CLIENTS + 1) + n + 1) * 7919);
            let bind = "127.0.0.1:0".parse().unwrap();
            let (mut relay, hash) = Link::relay(bind, CLIENTS as usize, bad(CLIENTS)).unwrap();
            let addr = relay.local_addr().unwrap();
            let mut clients: Vec<_> = (0..CLIENTS)
                .map(|n| Link::client(addr, hash, bad(n)).unwrap())
                .collect();
            let mut ends = Vec::new();
            let started = Instant::now();
            while ends.len() < CLIENTS as usize {
                assert!(started.elapsed() < Duration::from_secs(20), "{} heard", ends.len());
                for (peer, event) in relay.poll() {
                    match event {
                        Event::Packet(_) => relay.close(peer, REFUSED, "no"),
                        Event::Closed { code, reason } => ends.push((code, reason)),
                        Event::Connected => {}
                    }
                }
                relay.flush();
                for (client, id) in &mut clients {
                    for (_, event) in client.poll() {
                        match event {
                            Event::Connected if leave => client.close(*id, LEFT, "bye"),
                            Event::Connected => client.send(*id, &hello()).unwrap(),
                            Event::Closed { code, reason } => ends.push((code, reason)),
                            other => panic!("{other:?}"),
                        }
                    }
                    client.flush();
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let right = if leave { (LEFT, "bye") } else { (REFUSED, "no") };
            ends.retain(|(code, reason)| (*code, reason.as_str()) != (Some(right.0), right.1));
            ends
        };
        let run = &run;
        let wrong: Vec<_> = std::thread::scope(|s| {
            let relays: Vec<_> = (0..RELAYS).map(|r| s.spawn(move || run(r))).collect();
            relays.into_iter().flat_map(|r| r.join().unwrap()).collect()
        });
        assert!(wrong.is_empty(), "{} of {}: {wrong:?}", wrong.len(), RELAYS * CLIENTS);
    }

    /// A relay and a client whose hello it has just taken.
    fn joined(net: impl Fn() -> Emulator) -> (Link, Id, Link) {
        let (mut relay, hash) = Link::relay("127.0.0.1:0".parse().unwrap(), 4, net()).unwrap();
        let (mut client, id) = Link::client(relay.local_addr().unwrap(), hash, net()).unwrap();
        let started = Instant::now();
        loop {
            assert!(started.elapsed() < Duration::from_secs(20));
            for (_, event) in client.poll() {
                assert!(matches!(event, Event::Connected), "{event:?}");
                client.send(id, &hello()).unwrap();
            }
            client.flush();
            for (peer, event) in relay.poll() {
                if let Event::Packet(_) = event {
                    return (relay, peer, client);
                }
            }
            relay.flush();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The network goes down as the relay closes, for longer than QUIC
    /// remembers a connection it closed: the client hears why once it is
    /// back, all of a reason longer than a datagram. Then both are done.
    #[test]
    fn a_goodbye_outlasts_an_outage() {
        let (mut relay, peer, mut client) = joined(|| Emulator::new(5, 5, 0.0, 3));
        let why = "no ".repeat(1000);
        relay.net.cut_off(Duration::ZERO, Duration::from_millis(1500));
        relay.close(peer, REFUSED, &why);
        let closing = Instant::now();
        let mut heard = None;
        while heard.is_none() {
            assert!(closing.elapsed() < Duration::from_secs(8));
            assert!(relay.poll().is_empty(), "it is closed for the relay");
            relay.flush();
            if let Some((_, Event::Closed { code, reason })) = client.poll().pop() {
                heard = Some((code, reason));
            }
            client.flush();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(heard, Some((Some(REFUSED), why)));
        assert!(closing.elapsed() >= Duration::from_millis(1500));
        let done = Instant::now();
        client.finish(Duration::from_secs(5));
        relay.finish(Duration::from_secs(5));
        assert!(done.elapsed() < Duration::from_secs(1), "{:?}", done.elapsed());
    }

    /// A peer that is gone without a word holds nobody up for good.
    #[test]
    fn a_goodbye_nobody_hears_ends() {
        let (mut relay, peer, client) = joined(|| Emulator::new(0, 0, 0.0, 1));
        drop(client);
        relay.close(peer, REFUSED, "no");
        let started = Instant::now();
        relay.finish(Duration::from_millis(100));
        assert!((100..2000).contains(&started.elapsed().as_millis()));
        let goodbye = relay.conns.get_mut(&peer).unwrap().goodbye.as_mut().unwrap();
        goodbye.until = Instant::now();
        while !relay.conns.is_empty() {
            assert!(started.elapsed() < Duration::from_secs(8), "its place is taken");
            relay.poll();
            relay.flush();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A relay with another certificate than the invite's is no relay.
    #[test]
    fn another_certificate_is_refused() {
        let clean = || Emulator::new(0, 0, 0.0, 1);
        let (mut relay, mut hash) = Link::relay("127.0.0.1:0".parse().unwrap(), 4, clean()).unwrap();
        hash[0] ^= 1;
        let (mut client, _) = Link::client(relay.local_addr().unwrap(), hash, clean()).unwrap();
        let started = Instant::now();
        loop {
            assert!(started.elapsed() < Duration::from_secs(20));
            relay.poll();
            match client.poll().pop() {
                Some((_, Event::Closed { code: None, .. })) => break,
                None => {}
                other => panic!("{other:?}"),
            }
            relay.flush();
            client.flush();
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
