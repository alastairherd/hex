//! Blocking WebSocket connections using the platform TLS stack (`native-tls`)
//! and Hex's proxy rules (`proxy::proxy_for`), for real-time meeting
//! transcription streams.
//!
//! Error messages name only the host (`crate::net::host`), never request
//! headers, tokens, or query parameters.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use native_tls::TlsConnector;
use tungstenite::WebSocket;
use tungstenite::client::{IntoClientRequest, client_with_config};
use tungstenite::http::header::{HeaderName, HeaderValue};
use tungstenite::stream::MaybeTlsStream;

use super::host;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

pub type WsStream = WebSocket<MaybeTlsStream<TcpStream>>;

/// Connects to a `ws://` or `wss://` URL with custom handshake headers.
///
/// Honors `HTTPS_PROXY`/`HTTP_PROXY`/`ALL_PROXY`/`NO_PROXY` and system proxy
/// settings via an HTTP `CONNECT` tunnel for non-loopback hosts. The returned
/// socket has `read_timeout` applied so streaming loops can poll non-blockingly
/// between outbound audio frames.
pub fn connect(
    url: &str,
    headers: &[(String, String)],
    read_timeout: Duration,
) -> Result<WsStream, String> {
    let parsed =
        url::Url::parse(url).map_err(|_| format!("invalid WebSocket URL for {}", host(url)))?;
    let scheme = parsed.scheme();
    if !matches!(scheme, "ws" | "wss") {
        return Err("WebSocket URL must use ws:// or wss://".into());
    }
    let target_host = parsed
        .host_str()
        .ok_or_else(|| "WebSocket URL is missing a host".to_string())?
        .to_owned();
    let port = parsed
        .port_or_known_default()
        .ok_or_else(|| "WebSocket URL is missing a port".to_string())?;
    let use_tls = scheme == "wss";

    let tcp = open_tcp(url, &target_host, port, use_tls)?;
    let _ = tcp.set_nodelay(true);
    let _ = tcp.set_read_timeout(Some(CONNECT_TIMEOUT));
    let _ = tcp.set_write_timeout(Some(CONNECT_TIMEOUT));

    let mut request = url
        .into_client_request()
        .map_err(|_| format!("invalid WebSocket request for {}", host(url)))?;
    for (name, value) in headers {
        let header_name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| "invalid WebSocket header name".to_string())?;
        let header_value = HeaderValue::from_str(value)
            .map_err(|_| "invalid WebSocket header value".to_string())?;
        request.headers_mut().insert(header_name, header_value);
    }

    let stream = if use_tls {
        let tls = TlsConnector::builder()
            .build()
            .map_err(|error| format!("TLS setup failed for {}: {error}", host(url)))?;
        let tls_stream = tls
            .connect(&target_host, tcp)
            .map_err(|error| format!("TLS handshake failed for {}: {error}", host(url)))?;
        MaybeTlsStream::NativeTls(tls_stream)
    } else {
        MaybeTlsStream::Plain(tcp)
    };

    let (mut socket, _response) = client_with_config(request, stream, None)
        .map_err(|error| format_handshake_error(url, &error))?;
    // Ensure the read timeout stays configured after handshake completion.
    set_read_timeout(&mut socket, Some(read_timeout));
    Ok(socket)
}

/// Updates the read timeout on an active WebSocket stream.
pub fn set_read_timeout(socket: &mut WsStream, timeout: Option<Duration>) {
    match socket.get_mut() {
        MaybeTlsStream::Plain(tcp) => {
            let _ = tcp.set_read_timeout(timeout);
        }
        MaybeTlsStream::NativeTls(tls) => {
            let _ = tls.get_mut().set_read_timeout(timeout);
        }
        _ => {}
    }
}

/// Returns whether a tungstenite error simply reflects a read timeout so the
/// caller should keep polling.
pub fn is_timeout(error: &tungstenite::Error) -> bool {
    match error {
        tungstenite::Error::Io(io) => {
            matches!(
                io.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            )
        }
        _ => false,
    }
}

fn open_tcp(url: &str, target_host: &str, port: u16, use_tls: bool) -> Result<TcpStream, String> {
    let is_loopback = is_loopback_host(target_host);
    if !is_loopback {
        let proxy_url = if use_tls {
            format!("https://{target_host}:{port}/")
        } else {
            format!("http://{target_host}:{port}/")
        };
        if let Some(proxy) = super::proxy::proxy_for(&proxy_url) {
            return open_via_proxy(url, proxy.host(), proxy.port(), target_host, port);
        }
    }
    connect_addr(url, target_host, port)
}

fn is_loopback_host(target_host: &str) -> bool {
    target_host.eq_ignore_ascii_case("localhost")
        || target_host
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

fn connect_addr(url: &str, target_host: &str, port: u16) -> Result<TcpStream, String> {
    let host_clean = target_host.trim_matches(['[', ']']);
    let addrs: Vec<_> = (host_clean, port)
        .to_socket_addrs()
        .map_err(|_| {
            format!(
                "Couldn't reach {}: the name couldn't be looked up (DNS)",
                host(url)
            )
        })?
        .collect();
    if addrs.is_empty() {
        return Err(format!(
            "Couldn't reach {}: the name couldn't be looked up (DNS)",
            host(url)
        ));
    }
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
            Ok(stream) => return Ok(stream),
            Err(error) => last_err = Some(error),
        }
    }
    Err(format!(
        "Couldn't reach {}: {}",
        host(url),
        last_err.map_or_else(|| "connection failed".into(), |e| e.to_string())
    ))
}

fn open_via_proxy(
    url: &str,
    proxy_host: &str,
    proxy_port: u16,
    target_host: &str,
    target_port: u16,
) -> Result<TcpStream, String> {
    let mut tcp = connect_addr(url, proxy_host, proxy_port)?;
    let _ = tcp.set_read_timeout(Some(CONNECT_TIMEOUT));
    let _ = tcp.set_write_timeout(Some(CONNECT_TIMEOUT));
    let authority = if target_host.contains(':') && !target_host.starts_with('[') {
        format!("[{target_host}]:{target_port}")
    } else {
        format!("{target_host}:{target_port}")
    };
    let req = format!("CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n\r\n");
    tcp.write_all(req.as_bytes())
        .and_then(|()| tcp.flush())
        .map_err(|error| format!("proxy tunnel failed for {}: {error}", host(url)))?;
    let mut reader = BufReader::new(&mut tcp);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|error| format!("proxy tunnel response failed for {}: {error}", host(url)))?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status_code) {
        return Err(format!(
            "Couldn't reach {}: the proxy refused (HTTP {status_code})",
            host(url)
        ));
    }
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|error| format!("proxy tunnel header failed for {}: {error}", host(url)))?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }
    drop(reader);
    Ok(tcp)
}

fn format_handshake_error(
    url: &str,
    error: &tungstenite::HandshakeError<tungstenite::ClientHandshake<MaybeTlsStream<TcpStream>>>,
) -> String {
    match error {
        tungstenite::HandshakeError::Interrupted(_) => {
            format!("WebSocket handshake with {} was interrupted", host(url))
        }
        tungstenite::HandshakeError::Failure(tungstenite::Error::Http(response)) => {
            let code = response.status().as_u16();
            format!(
                "WebSocket handshake with {} failed with HTTP {code}",
                host(url)
            )
        }
        tungstenite::HandshakeError::Failure(tungstenite::Error::Tls(detail)) => {
            format!("TLS error connecting to {}: {detail}", host(url))
        }
        tungstenite::HandshakeError::Failure(other) => {
            format!("WebSocket connection to {} failed: {other}", host(url))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use tungstenite::Message;

    #[test]
    fn rejects_non_websocket_schemes() {
        let err = connect("https://example.com/ws", &[], Duration::from_millis(200)).unwrap_err();
        assert!(err.contains("ws:// or wss://"), "{err}");
    }

    #[test]
    fn connects_and_exchanges_messages_on_loopback() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut seen_header = None;
            let mut ws = tungstenite::accept_hdr(
                stream,
                |req: &tungstenite::handshake::server::Request, resp| {
                    seen_header = req
                        .headers()
                        .get("x-test-auth")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    Ok(resp)
                },
            )
            .unwrap();
            assert_eq!(seen_header.as_deref(), Some("token-123"));
            let msg = ws.read().unwrap();
            assert_eq!(msg.into_text().unwrap().as_str(), "hello");
            ws.send(Message::Text("world".into())).unwrap();
            let _ = ws.close(None);
        });

        let url = format!("ws://{addr}/realtime?intent=transcription");
        let mut client = connect(
            &url,
            &[("x-test-auth".into(), "token-123".into())],
            Duration::from_millis(250),
        )
        .unwrap();
        client.send(Message::Text("hello".into())).unwrap();
        let reply = client.read().unwrap();
        assert_eq!(reply.into_text().unwrap().as_str(), "world");
        let _ = client.close(None);
        server.join().unwrap();
    }

    #[test]
    fn handshake_uses_connect_timeout_before_applying_read_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            std::thread::sleep(Duration::from_millis(60));
            let mut ws = tungstenite::accept(stream).unwrap();
            std::thread::sleep(Duration::from_millis(120));
            let _ = ws.close(None);
        });

        let url = format!("ws://{addr}/realtime");
        let mut client = connect(&url, &[], Duration::from_millis(15)).unwrap();
        let err = client.read().unwrap_err();
        assert!(is_timeout(&err), "expected read timeout, got {err}");
        let _ = client.close(None);
        server.join().unwrap();
    }
}
