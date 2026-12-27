//! The clock and the UDP calls of the connections and the [`Emulator`]: the
//! system's. A test may have its thread's own instead ([`simulate`]): time
//! that passes only in [`sleep`], and datagrams that arrive as they are
//! sent. A busy machine then changes no round trip and no timeout, and
//! every run is the same.
//!
//! [`Emulator`]: crate::Emulator

use std::io::Result;
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

pub(crate) fn now() -> Instant {
    #[cfg(test)]
    if let Some(now) = simulated::with(|s| s.now) {
        return now;
    }
    Instant::now()
}

pub(crate) fn sleep(time: Duration) {
    #[cfg(test)]
    if simulated::with(|s| s.now += time).is_some() {
        return;
    }
    std::thread::sleep(time);
}

pub(crate) fn send(socket: &UdpSocket, bytes: &[u8], to: SocketAddr) -> Result<()> {
    #[cfg(test)]
    if let Some(sent) = simulated::send(socket, bytes, to) {
        return sent;
    }
    socket.send_to(bytes, to).map(|_| ())
}

pub(crate) fn receive(socket: &UdpSocket, buf: &mut [u8]) -> Result<(usize, SocketAddr)> {
    #[cfg(test)]
    if let Some(got) = simulated::receive(socket, buf) {
        return got;
    }
    socket.recv_from(buf)
}

/// What an endpoint's random numbers start from: none, for the system's.
pub(crate) fn seed() -> Option<[u8; 32]> {
    #[cfg(test)]
    if let Some(endpoints) = simulated::with(|s| {
        s.endpoints += 1;
        s.endpoints
    }) {
        return Some([endpoints; 32]);
    }
    None
}

#[cfg(test)]
pub(crate) use simulated::simulate;

#[cfg(test)]
mod simulated {
    use super::*;
    use std::cell::RefCell;
    use std::collections::{BTreeMap, VecDeque};
    use std::io::ErrorKind;
    use std::net::Ipv4Addr;

    pub struct Simulated {
        pub now: Instant,
        /// How many there are.
        pub endpoints: u8,
        /// What waits at each port, and from where.
        ports: BTreeMap<u16, VecDeque<(SocketAddr, Vec<u8>)>>,
    }

    thread_local! {
        static SIMULATED: RefCell<Option<Simulated>> = const { RefCell::new(None) };
    }

    /// From here on this thread has its own clock and wire. Each test runs
    /// on a thread of its own.
    pub(crate) fn simulate() {
        let ports = BTreeMap::new();
        SIMULATED.set(Some(Simulated {
            now: Instant::now(),
            endpoints: 0,
            ports,
        }));
    }

    pub fn with<T>(f: impl FnOnce(&mut Simulated) -> T) -> Option<T> {
        SIMULATED.with_borrow_mut(|s| s.as_mut().map(f))
    }

    pub fn send(socket: &UdpSocket, bytes: &[u8], to: SocketAddr) -> Option<Result<()>> {
        with(|s| {
            let from = (Ipv4Addr::LOCALHOST, socket.local_addr()?.port()).into();
            s.ports.entry(to.port()).or_default().push_back((from, bytes.to_vec()));
            Ok(())
        })
    }

    pub fn receive(socket: &UdpSocket, buf: &mut [u8]) -> Option<Result<(usize, SocketAddr)>> {
        with(|s| {
            let waiting = s.ports.get_mut(&socket.local_addr()?.port());
            let (from, bytes) = waiting.and_then(VecDeque::pop_front).ok_or(ErrorKind::WouldBlock)?;
            buf[..bytes.len()].copy_from_slice(&bytes);
            Ok((bytes.len(), from))
        })
    }
}
