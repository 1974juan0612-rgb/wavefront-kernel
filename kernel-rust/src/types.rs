use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub type ActionId = String;
pub type FrontierId = String;
pub type EventId = String;
pub type Timestamp = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EventType {
    FrontierDispatched,
    CompensationRequested,
    FrontierBarrierPassed,
    ActionStarted,
    ActionCompleted,
    ActionFailed,
    CompensationCompleted,
    CompensationFailed,
    WorkflowStarted,
    WorkflowCompleted,
    WorkflowFailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ActionStatus {
    Pending,
    Ready,
    Dispatched,
    Running,
    Completed,
    Failed,
    Compensated,
    Skipped,
}

pub const SNAPSHOT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionRef {
    pub action_id: ActionId,
    pub priority: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Frontier {
    pub frontier_id: FrontierId,
    pub actions: Vec<ActionRef>,
    pub created_at: Timestamp,
    pub max_actions: usize,
}

impl Frontier {
    pub fn new(frontier_id: FrontierId, actions: Vec<ActionRef>, created_at: Timestamp) -> Self {
        Self { frontier_id, actions, created_at, max_actions: 32 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompensationRequest {
    pub action_id: ActionId,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    pub event_id: EventId,
    pub event_type: EventType,
    pub frontier_id: Option<FrontierId>,
    pub timestamp: Timestamp,
    pub payload: HashMap<String, serde_json::Value>,
}

impl Event {
    pub fn new(event_type: EventType, frontier_id: Option<FrontierId>) -> Self {
        use std::time::{SystemTime, UNIX_EPOCH};
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        Self {
            event_id: uuid::Uuid::new_v4().to_string()[..16].to_string(),
            event_type,
            frontier_id,
            timestamp: ts,
            payload: HashMap::new(),
        }
    }

    pub fn with_payload(mut self, key: &str, value: serde_json::Value) -> Self {
        self.payload.insert(key.to_string(), value);
        self
    }
}
