//! HTTP proxy helpers for llama-server and flm.

use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, Request, Response, Uri};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use loom_core::WorkerConfig;
use thiserror::Error;

pub type HttpClient = Client<HttpConnector, Full<Bytes>>;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("invalid upstream URI: {0}")]
    Uri(String),
    #[error("upstream request failed: {0}")]
    Request(String),
}

pub fn client() -> HttpClient {
    Client::builder(TokioExecutor::new()).build(HttpConnector::new())
}

pub fn join_uri(endpoint: &str, path_and_query: &str) -> Result<Uri, BackendError> {
    let base = endpoint.trim_end_matches('/');
    let path = if path_and_query.starts_with('/') {
        path_and_query.to_string()
    } else {
        format!("/{path_and_query}")
    };
    format!("{base}{path}")
        .parse()
        .map_err(|_| BackendError::Uri(format!("{base}{path}")))
}

pub async fn forward(
    client: &HttpClient,
    worker: &WorkerConfig,
    method: http::Method,
    path_and_query: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<Response<Incoming>, BackendError> {
    let endpoint = worker
        .endpoint()
        .map_err(|err| BackendError::Uri(err.to_string()))?;
    let uri = join_uri(endpoint, path_and_query)?;
    let mut builder = Request::builder().method(method).uri(uri);
    {
        let out = builder.headers_mut().expect("request builder");
        copy_end_to_end_headers(headers, out);
        if !out.contains_key(http::header::HOST)
            && let Some(host) = host_header(endpoint)
        {
            out.insert(http::header::HOST, host);
        }
    }
    let request = builder
        .body(Full::new(body))
        .map_err(|err| BackendError::Request(err.to_string()))?;
    client
        .request(request)
        .await
        .map_err(|err| BackendError::Request(err.to_string()))
}

pub fn copy_end_to_end_headers(src: &HeaderMap, dst: &mut HeaderMap) {
    for (name, value) in src {
        if is_hop_by_hop(name) {
            continue;
        }
        dst.append(name, value.clone());
    }
}

pub fn stamp_loom_headers(headers: &mut HeaderMap, device: &str, fallback: &str) {
    if let (Ok(device_name), Ok(device_value), Ok(reason_name), Ok(reason_value)) = (
        HeaderName::from_bytes(b"x-loom-device"),
        HeaderValue::from_str(device),
        HeaderName::from_bytes(b"x-loom-fallback-reason"),
        HeaderValue::from_str(fallback),
    ) {
        headers.insert(device_name, device_value);
        headers.insert(reason_name, reason_value);
    }
}

fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
    )
}

fn host_header(endpoint: &str) -> Option<HeaderValue> {
    let uri: Uri = endpoint.parse().ok()?;
    let host = uri.host()?;
    let value = match uri.port_u16() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_string(),
    };
    HeaderValue::from_str(&value).ok()
}

pub async fn collect_body(body: Incoming) -> Result<Bytes, BackendError> {
    body.collect()
        .await
        .map(|buf| buf.to_bytes())
        .map_err(|err| BackendError::Request(err.to_string()))
}

/// `POST /slots/{id}?action=save|restore|erase` with JSON `filename`.
pub async fn slot_action(
    client: &HttpClient,
    worker: &WorkerConfig,
    slot: u32,
    action: &str,
    filename: Option<&str>,
) -> Result<Bytes, BackendError> {
    let path = format!("/slots/{slot}?action={action}");
    let body = match filename {
        Some(name) => Bytes::from(format!("{{\"filename\":\"{name}\"}}")),
        None => Bytes::from_static(b"{}"),
    };
    let mut headers = HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    let response = forward(client, worker, http::Method::POST, &path, &headers, body).await?;
    let status = response.status();
    let bytes = collect_body(response.into_body()).await?;
    if !status.is_success() {
        return Err(BackendError::Request(format!(
            "slot {action} {slot} failed: {status} {}",
            String::from_utf8_lossy(&bytes)
        )));
    }
    Ok(bytes)
}

pub async fn save_slot(
    client: &HttpClient,
    worker: &WorkerConfig,
    slot: u32,
    filename: &str,
) -> Result<Bytes, BackendError> {
    slot_action(client, worker, slot, "save", Some(filename)).await
}

pub async fn restore_slot(
    client: &HttpClient,
    worker: &WorkerConfig,
    slot: u32,
    filename: &str,
) -> Result<Bytes, BackendError> {
    slot_action(client, worker, slot, "restore", Some(filename)).await
}

pub async fn erase_slot(
    client: &HttpClient,
    worker: &WorkerConfig,
    slot: u32,
) -> Result<Bytes, BackendError> {
    slot_action(client, worker, slot, "erase", None).await
}

pub async fn post_path(
    client: &HttpClient,
    worker: &WorkerConfig,
    path: &str,
    body: Bytes,
) -> Result<(http::StatusCode, Bytes), BackendError> {
    let mut headers = HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    let response = forward(client, worker, http::Method::POST, path, &headers, body).await?;
    let status = response.status();
    let bytes = collect_body(response.into_body()).await?;
    Ok((status, bytes))
}
