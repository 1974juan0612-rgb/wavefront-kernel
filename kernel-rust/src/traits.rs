use crate::types::{CompensationRequest, Event, Frontier};

pub type Definition = Box<dyn std::any::Any>;

pub trait Projection {
    fn apply(&mut self, event: &Event);
    fn compute_frontier(&self) -> Frontier;
    fn handle_failure(&self, failed_action_id: &str, error: &str, frontier_id: &str) -> Vec<CompensationRequest>;
    fn snapshot(&self) -> serde_json::Value;
    fn from_snapshot(definition: &serde_json::Value, data: &serde_json::Value) -> Self
    where
        Self: Sized;
}

pub trait Runtime: Send + Sync {
    fn execute(&self, action_id: &str) -> Result<serde_json::Value, String>;
    fn compensate(&self, action_id: &str, reason: &str) -> Result<(), String>;
}

impl<T: Runtime + Send + Sync> Runtime for std::sync::Arc<T> {
    fn execute(&self, action_id: &str) -> Result<serde_json::Value, String> {
        (**self).execute(action_id)
    }
    fn compensate(&self, action_id: &str, reason: &str) -> Result<(), String> {
        (**self).compensate(action_id, reason)
    }
}
