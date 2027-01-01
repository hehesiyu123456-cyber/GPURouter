// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Thread-safe Server-Sent Events (SSE) broadcast bus and `RouteObserver` adapter.

use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use gpurouter_engine::{RouteObserver, RouteProgressEvent};

use crate::json::JsonValue;

/// Canonical six-stage pipeline names (matches v2.4 `telemetry.STAGES`).
pub const PIPELINE_STAGES: &[(&str, f64)] = &[
    ("load", 0.05),
    ("constraints", 0.05),
    ("fanout", 0.10),
    ("pathfinder", 0.55),
    ("smooth", 0.15),
    ("drc", 0.10),
];

/// One immutable SSE event published to all active subscribers.
#[derive(Clone, Debug)]
pub struct SseEvent {
    pub id: u64,
    pub event: String,
    pub data: JsonValue,
}

impl SseEvent {
    /// Format this event as a spec-compliant SSE wire frame.
    pub fn format_frame(&self) -> String {
        let mut out = String::new();
        if self.id > 0 {
            out.push_str(&format!("id: {}\n", self.id));
        }
        if !self.event.is_empty() {
            out.push_str(&format!("event: {}\n", self.event.replace(['\r', '\n'], "")));
        }
        let payload = self.data.to_json_string();
        for line in payload.split('\n') {
            out.push_str("data: ");
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
        out
    }
}

/// Format an SSE comment heartbeat frame.
pub fn heartbeat_frame() -> String {
    format!(": heartbeat ts={}\n\n", unix_ts_secs())
}

/// Current Unix timestamp in seconds.
pub fn unix_ts_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

struct BusInner {
    next_id: u64,
    subscribers: Vec<SyncSender<SseEvent>>,
    recent: Vec<SseEvent>,
    max_recent: usize,
}

/// Cloneable multi-producer, multi-subscriber SSE event bus.
#[derive(Clone)]
pub struct EventBus {
    inner: Arc<Mutex<BusInner>>,
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new(128)
    }
}

impl EventBus {
    /// Create a new bus retaining up to `max_recent` events for replay.
    pub fn new(max_recent: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(BusInner {
                next_id: 1,
                subscribers: Vec::new(),
                recent: Vec::new(),
                max_recent: max_recent.max(1),
            })),
        }
    }

    /// Subscribe to future events.
    pub fn subscribe(&self) -> Receiver<SseEvent> {
        let (tx, rx) = mpsc::sync_channel(256);
        if let Ok(mut guard) = self.inner.lock() {
            guard.subscribers.push(tx);
        }
        rx
    }

    /// Publish an event to all live subscribers and append to the replay ring.
    pub fn publish(&self, event: impl Into<String>, data: JsonValue) -> SseEvent {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let id = guard.next_id;
        guard.next_id += 1;
        let evt = SseEvent {
            id,
            event: event.into(),
            data,
        };
        guard.recent.push(evt.clone());
        if guard.recent.len() > guard.max_recent {
            let overflow = guard.recent.len() - guard.max_recent;
            guard.recent.drain(0..overflow);
        }
        guard.subscribers.retain(|tx| match tx.try_send(evt.clone()) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) => true,
            Err(TrySendError::Disconnected(_)) => false,
        });
        evt
    }

    /// Return recent events with `id > last_event_id`.
    pub fn replay_since(&self, last_event_id: u64) -> Vec<SseEvent> {
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard
            .recent
            .iter()
            .filter(|e| e.id > last_event_id)
            .cloned()
            .collect()
    }

    /// Number of currently registered subscribers.
    pub fn subscriber_count(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.subscribers.len()
    }
}

/// Bridges `gpurouter_engine::RouteObserver` directly onto the SSE `EventBus`.
pub struct SseRouteObserver {
    pub job_id: String,
    pub bus: EventBus,
    pub events_emitted: usize,
    pub on_stage: Option<Box<dyn FnMut(&RouteProgressEvent) + Send>>,
}

impl SseRouteObserver {
    pub fn new(job_id: impl Into<String>, bus: EventBus) -> Self {
        Self {
            job_id: job_id.into(),
            bus,
            events_emitted: 0,
            on_stage: None,
        }
    }
}

impl RouteObserver for SseRouteObserver {
    fn on_event(&mut self, event: &RouteProgressEvent) {
        self.events_emitted += 1;
        if let Some(cb) = self.on_stage.as_mut() {
            cb(event);
        }
        let payload = JsonValue::from_pairs([
            ("job_id", JsonValue::str(&self.job_id)),
            ("stage", JsonValue::str(&event.stage)),
            ("phase", JsonValue::str(&event.stage)),
            ("iteration", JsonValue::uint(event.iteration as u64)),
            ("max_iters", JsonValue::uint(event.max_iterations as u64)),
            ("conflicts", JsonValue::uint(event.conflicts as u64)),
            ("overall_pct", JsonValue::Number(event.completion_pct as f64)),
            ("elapsed_ms", JsonValue::Number(event.elapsed_ms)),
            ("message", JsonValue::str(&event.message)),
            ("ts", JsonValue::uint(unix_ts_secs())),
        ]);
        self.bus.publish("stage", payload);
    }
}
