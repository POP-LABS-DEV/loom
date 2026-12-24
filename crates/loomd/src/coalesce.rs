//! 15-25 ms micro-batch coalescing for embeddings and SystemOne.

use bytes::Bytes;
use loom_backend::{HttpClient, post_path};
use loom_core::WorkerConfig;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::oneshot;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CoalesceKind {
    Embeddings,
    Systemone,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct QueueKey {
    kind: CoalesceKind,
    worker_id: String,
    path: String,
    model: String,
}

struct Pending {
    body: Bytes,
    worker: WorkerConfig,
    path: String,
    reply: oneshot::Sender<Result<Bytes, String>>,
}

#[derive(Default)]
struct Queue {
    pending: Vec<Pending>,
    flushing: bool,
}

pub struct Coalescer {
    client: HttpClient,
    queues: Mutex<HashMap<QueueKey, Queue>>,
}

impl Coalescer {
    pub fn new(client: HttpClient) -> Self {
        Self {
            client,
            queues: Mutex::new(HashMap::new()),
        }
    }

    pub async fn submit(
        self: &std::sync::Arc<Self>,
        kind: CoalesceKind,
        window_ms: u64,
        worker: WorkerConfig,
        path: String,
        body: Bytes,
    ) -> Result<Bytes, String> {
        if window_ms == 0 {
            return self.forward_one(&worker, &path, body).await;
        }
        let key = QueueKey {
            kind,
            worker_id: worker.id.clone(),
            path: path.clone(),
            model: request_model(&body),
        };
        let (tx, rx) = oneshot::channel();
        let start_flush = {
            let mut queues = self.queues.lock().expect("coalesce queues");
            let queue = queues.entry(key.clone()).or_default();
            queue.pending.push(Pending {
                body,
                worker,
                path,
                reply: tx,
            });
            if queue.flushing {
                false
            } else {
                queue.flushing = true;
                true
            }
        };
        if start_flush {
            let coalescer = std::sync::Arc::clone(self);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(window_ms)).await;
                coalescer.flush(key).await;
            });
        }
        rx.await
            .map_err(|_| "coalesce waiter dropped".to_string())?
    }

    async fn flush(&self, key: QueueKey) {
        let batch = {
            let mut queues = self.queues.lock().expect("coalesce queues");
            let Some(queue) = queues.get_mut(&key) else {
                return;
            };
            queue.flushing = false;
            std::mem::take(&mut queue.pending)
        };
        if batch.is_empty() {
            return;
        }
        match key.kind {
            CoalesceKind::Embeddings => self.flush_embeddings(batch).await,
            CoalesceKind::Systemone => self.flush_systemone(batch).await,
        }
    }

    async fn flush_embeddings(&self, batch: Vec<Pending>) {
        if batch.len() == 1 {
            let item = batch.into_iter().next().expect("one");
            let result = self.forward_one(&item.worker, &item.path, item.body).await;
            let _ = item.reply.send(result);
            return;
        }
        let worker = batch[0].worker.clone();
        let path = batch[0].path.clone();
        match merge_embeddings(&batch) {
            Ok((merged, counts)) => match self.forward_one(&worker, &path, merged).await {
                Ok(response) => match split_embeddings(&response, &counts) {
                    Ok(parts) => {
                        for (item, part) in batch.into_iter().zip(parts) {
                            let _ = item.reply.send(Ok(part));
                        }
                    }
                    Err(_) => self.forward_each(batch).await,
                },
                Err(_) => self.forward_each(batch).await,
            },
            Err(_) => self.forward_each(batch).await,
        }
    }

    async fn flush_systemone(&self, batch: Vec<Pending>) {
        if batch.len() == 1 {
            let item = batch.into_iter().next().expect("one");
            let result = self.forward_one(&item.worker, &item.path, item.body).await;
            let _ = item.reply.send(result);
            return;
        }
        let worker = batch[0].worker.clone();
        let path = batch[0].path.clone();
        let requests: Vec<Value> = batch
            .iter()
            .filter_map(|item| serde_json::from_slice(&item.body).ok())
            .collect();
        if requests.len() != batch.len() {
            self.forward_each(batch).await;
            return;
        }
        let merged = Bytes::from(json!({ "requests": requests }).to_string());
        match self.forward_one(&worker, &path, merged).await {
            Ok(response) => {
                if let Ok(value) = serde_json::from_slice::<Value>(&response)
                    && let Some(parts) = value.get("responses").and_then(|item| item.as_array())
                    && parts.len() == batch.len()
                {
                    for (item, part) in batch.into_iter().zip(parts) {
                        let _ = item.reply.send(Ok(Bytes::from(part.to_string())));
                    }
                    return;
                }
                self.forward_each(batch).await;
            }
            Err(_) => self.forward_each(batch).await,
        }
    }

    async fn forward_each(&self, batch: Vec<Pending>) {
        for item in batch {
            let result = self.forward_one(&item.worker, &item.path, item.body).await;
            let _ = item.reply.send(result);
        }
    }

    async fn forward_one(
        &self,
        worker: &WorkerConfig,
        path: &str,
        body: Bytes,
    ) -> Result<Bytes, String> {
        let (status, bytes) = post_path(&self.client, worker, path, body)
            .await
            .map_err(|err| err.to_string())?;
        if status.is_success() {
            Ok(bytes)
        } else {
            Err(format!(
                "upstream {status}: {}",
                String::from_utf8_lossy(&bytes)
            ))
        }
    }
}

fn request_model(body: &[u8]) -> String {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|value| {
            value
                .get("model")
                .and_then(|model| model.as_str())
                .map(str::to_string)
        })
        .unwrap_or_default()
}

fn merge_embeddings(batch: &[Pending]) -> Result<(Bytes, Vec<usize>), String> {
    let mut inputs = Vec::new();
    let mut counts = Vec::new();
    let mut model = None;
    for item in batch {
        let value: Value = serde_json::from_slice(&item.body).map_err(|err| err.to_string())?;
        if model.is_none() {
            model = value.get("model").cloned();
        }
        match value.get("input") {
            Some(Value::Array(items)) => {
                counts.push(items.len());
                inputs.extend(items.iter().cloned());
            }
            Some(other) => {
                counts.push(1);
                inputs.push(other.clone());
            }
            None => return Err("embeddings request missing input".to_string()),
        }
    }
    let mut merged = json!({ "input": inputs });
    if let Some(model) = model {
        merged["model"] = model;
    }
    Ok((Bytes::from(merged.to_string()), counts))
}

fn split_embeddings(response: &[u8], counts: &[usize]) -> Result<Vec<Bytes>, String> {
    let value: Value = serde_json::from_slice(response).map_err(|err| err.to_string())?;
    let data = value
        .get("data")
        .and_then(|item| item.as_array())
        .ok_or_else(|| "embeddings batch missing data".to_string())?;
    let mut offset = 0;
    let mut out = Vec::new();
    for count in counts {
        let end = offset + count;
        if end > data.len() {
            return Err("embeddings batch shorter than inputs".to_string());
        }
        let mut slice = data[offset..end].to_vec();
        for (idx, item) in slice.iter_mut().enumerate() {
            if let Some(obj) = item.as_object_mut() {
                obj.insert("index".to_string(), json!(idx));
            }
        }
        let mut body = value.clone();
        body["data"] = Value::Array(slice);
        out.push(Bytes::from(body.to_string()));
        offset = end;
    }
    Ok(out)
}
