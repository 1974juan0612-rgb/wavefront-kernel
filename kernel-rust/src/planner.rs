use std::collections::HashMap;
use serde::{Deserialize, Serialize};

use crate::traits::Projection;
use crate::types::{
    ActionRef, CompensationRequest, Event, EventType, Frontier,
};

// ── Core domain types ──────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum GoalStatus {
    Unexplored,
    Expanding,
    Expanded,
    Executing,
    Satisfied,
    Failed,
    Unfeasible,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Goal {
    pub id: String,
    pub description: String,
    pub constraints: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalTreeNode {
    pub goal: Goal,
    pub status: GoalStatus,
    pub parent_goal_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecompositionProposal {
    pub sub_goals: Vec<Goal>,
    pub execution_edges: Vec<(String, String)>,
    pub fallback_strategies: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskDefinition {
    pub id: String,
    pub description: String,
    pub constraints: Vec<String>,
    pub dependencies: Vec<String>,
    pub priority: f64,
    pub retry_limit: u32,
}

// ── Synthesizer: proposal → kernel DAG ─────────────────────────────

pub struct DagSynthesizer;

impl DagSynthesizer {
    pub fn build_kernel_dag(
        proposal: &DecompositionProposal,
        max_actions_cap: usize,
    ) -> Result<HashMap<String, TaskDefinition>, String> {
        let mut tasks = HashMap::new();
        for goal in &proposal.sub_goals {
            let deps: Vec<String> = proposal
                .execution_edges
                .iter()
                .filter(|(_, to)| to == &goal.id)
                .map(|(from, _)| from.clone())
                .collect();
            tasks.insert(
                goal.id.clone(),
                TaskDefinition {
                    id: goal.id.clone(),
                    description: goal.description.clone(),
                    constraints: goal.constraints.clone(),
                    dependencies: deps,
                    priority: 50.0,
                    retry_limit: 2,
                },
            );
        }
        if tasks.len() > max_actions_cap {
            return Err(format!(
                "BACKPRESSURE: decomposition exceeds max_actions_cap={}",
                max_actions_cap
            ));
        }
        Ok(tasks)
    }
}

// ── Planner Projection: goal-tree state machine ────────────────────

pub struct PlannerProjection {
    pub goal_tree: HashMap<String, GoalTreeNode>,
    pub completed_goals: Vec<String>,
    pub structural_version: u32,
    root_id: String,
}

impl PlannerProjection {
    pub fn new(root_description: &str) -> Self {
        let root_id = uuid::Uuid::new_v4().to_string()[..16].to_string();
        let mut tree = HashMap::new();
        tree.insert(
            root_id.clone(),
            GoalTreeNode {
                goal: Goal {
                    id: root_id.clone(),
                    description: root_description.to_string(),
                    constraints: vec![],
                },
                status: GoalStatus::Unexplored,
                parent_goal_id: None,
            },
        );
        Self {
            goal_tree: tree,
            completed_goals: vec![],
            structural_version: 1,
            root_id,
        }
    }

    pub fn root_id(&self) -> &str {
        &self.root_id
    }

    fn set_status(&mut self, id: &str, status: GoalStatus) {
        if let Some(node) = self.goal_tree.get_mut(id) {
            node.status = status;
        }
    }

    fn ingest_decomposition(
        &mut self,
        parent_id: &str,
        proposal: &DecompositionProposal,
    ) {
        self.set_status(parent_id, GoalStatus::Expanded);
        for sub in &proposal.sub_goals {
            if !self.goal_tree.contains_key(&sub.id) {
                self.goal_tree.insert(
                    sub.id.clone(),
                    GoalTreeNode {
                        goal: sub.clone(),
                        status: GoalStatus::Unexplored,
                        parent_goal_id: Some(parent_id.to_string()),
                    },
                );
            }
        }
        self.structural_version += 1;
    }
}

impl Projection for PlannerProjection {
    fn apply(&mut self, event: &Event) {
        let aid = event
            .payload
            .get("action_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        // Ensure node exists (handles replay-from-WAL where events reference unknown IDs)
        if !aid.is_empty() && !self.goal_tree.contains_key(&aid) {
            let parent = if aid.starts_with("expand:") {
                Some(aid.trim_start_matches("expand:").to_string())
            } else {
                None
            };
            self.goal_tree.insert(
                aid.clone(),
                GoalTreeNode {
                    goal: Goal {
                        id: aid.clone(),
                        description: String::new(),
                        constraints: vec![],
                    },
                    status: GoalStatus::Unexplored,
                    parent_goal_id: parent,
                },
            );
        }
        match event.event_type {
            EventType::ActionStarted => {
                if let Some(node) = self.goal_tree.get_mut(&aid) {
                    if node.status == GoalStatus::Unexplored {
                        node.status = GoalStatus::Executing;
                    }
                }
            }
            EventType::ActionCompleted => {
                self.set_status(&aid, GoalStatus::Satisfied);
                self.completed_goals.push(aid.clone());
                // If this was an expand action, ingest the decomposition
                if aid.starts_with("expand:") {
                    if let Some(output) = event.payload.get("output") {
                        if let Ok(proposal) =
                            serde_json::from_value::<DecompositionProposal>(output.clone())
                        {
                            let goal_id = aid.trim_start_matches("expand:").to_string();
                            // Ensure parent goal node exists (important for WAL replay)
                            if !self.goal_tree.contains_key(&goal_id) {
                                self.goal_tree.insert(
                                    goal_id.clone(),
                                    GoalTreeNode {
                                        goal: Goal {
                                            id: goal_id.clone(),
                                            description: String::new(),
                                            constraints: vec![],
                                        },
                                        status: GoalStatus::Unexplored,
                                        parent_goal_id: None,
                                    },
                                );
                            }
                            self.root_id = goal_id.clone();
                            self.ingest_decomposition(&goal_id, &proposal);
                        }
                    }
                }
            }
            EventType::ActionFailed => {
                self.set_status(&aid, GoalStatus::Failed);
            }
            EventType::CompensationCompleted => {
                self.set_status(&aid, GoalStatus::Unexplored);
            }
            _ => {}
        }
    }

    fn compute_frontier(&self) -> Frontier {
        let mut actions = vec![];
        // Find root if unexplored → schedule expand
        if let Some(root) = self.goal_tree.get(&self.root_id) {
            if root.status == GoalStatus::Unexplored {
                actions.push(ActionRef {
                    action_id: format!("expand:{}", self.root_id),
                    priority: 100.0,
                });
            }
        }
        // Find unexplored non-root goals that have all ancestors satisfied
        let mut ready = vec![];
        for (id, node) in &self.goal_tree {
            if id == &self.root_id {
                continue;
            }
            if node.status != GoalStatus::Unexplored {
                continue;
            }
            let parent_ok = match &node.parent_goal_id {
                Some(pid) => self
                    .goal_tree
                    .get(pid)
                    .map(|p| p.status == GoalStatus::Expanded || p.status == GoalStatus::Satisfied)
                    .unwrap_or(false),
                None => true,
            };
            if parent_ok {
                ready.push(ActionRef {
                    action_id: id.clone(),
                    priority: 50.0,
                });
            }
        }
        ready.sort_by(|a, b| b.action_id.cmp(&a.action_id));
        actions.extend(ready);

        let fid = uuid::Uuid::new_v4().to_string()[..16].to_string();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        Frontier::new(fid, actions, ts)
    }

    fn handle_failure(
        &self,
        failed_action_id: &str,
        _error: &str,
        _frontier_id: &str,
    ) -> Vec<CompensationRequest> {
        // Compensate siblings of the failed goal
        let mut requests = vec![];
        if let Some(node) = self.goal_tree.get(failed_action_id) {
            if let Some(parent_id) = &node.parent_goal_id {
                for (id, sibling) in &self.goal_tree {
                    if id != failed_action_id
                        && sibling.parent_goal_id.as_deref() == Some(parent_id.as_str())
                        && sibling.status == GoalStatus::Satisfied
                    {
                        requests.push(CompensationRequest {
                            action_id: id.clone(),
                            reason: format!("Sibling failed: {}", failed_action_id),
                        });
                    }
                }
            }
        }
        requests
    }

    fn snapshot(&self) -> serde_json::Value {
        let tree: HashMap<String, serde_json::Value> = self
            .goal_tree
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    serde_json::json!({
                        "status": format!("{:?}", v.status),
                        "parent": v.parent_goal_id,
                    }),
                )
            })
            .collect();
        serde_json::json!({
            "goal_tree": tree,
            "completed_goals": self.completed_goals,
            "structural_version": self.structural_version,
            "root_id": self.root_id,
        })
    }

    fn from_snapshot(
        definition: &serde_json::Value,
        data: &serde_json::Value,
    ) -> Self {
        let root_desc = definition.get("root_description").and_then(|v| v.as_str()).unwrap_or("restored");
        let mut proj = PlannerProjection {
            goal_tree: HashMap::new(),
            completed_goals: vec![],
            structural_version: data.get("structural_version").and_then(|v| v.as_u64()).unwrap_or(1) as u32,
            root_id: String::new(),
        };
        // Restore goal tree from snapshot
        if let Some(tree) = data.get("goal_tree").and_then(|v| v.as_object()) {
            for (id, info) in tree {
                let status_str = info.get("status").and_then(|v| v.as_str()).unwrap_or("Unexplored");
                let status = match status_str {
                    "Expanding" => GoalStatus::Expanding,
                    "Expanded" => GoalStatus::Expanded,
                    "Executing" => GoalStatus::Executing,
                    "Satisfied" => GoalStatus::Satisfied,
                    "Failed" => GoalStatus::Failed,
                    "Unfeasible" => GoalStatus::Unfeasible,
                    _ => GoalStatus::Unexplored,
                };
                let parent = info.get("parent").and_then(|v| v.as_str()).map(|s| s.to_string());
                proj.goal_tree.insert(
                    id.clone(),
                    GoalTreeNode {
                        goal: Goal {
                            id: id.clone(),
                            description: String::new(),
                            constraints: vec![],
                        },
                        status,
                        parent_goal_id: parent,
                    },
                );
            }
        }
        // Restore root_id from snapshot (important: must match the tree)
        if let Some(rid) = data.get("root_id").and_then(|v| v.as_str()) {
            proj.root_id = rid.to_string();
            if !proj.goal_tree.contains_key(rid) {
                proj.goal_tree.insert(
                    rid.to_string(),
                    GoalTreeNode {
                        goal: Goal {
                            id: rid.to_string(),
                            description: root_desc.to_string(),
                            constraints: vec![],
                        },
                        status: GoalStatus::Unexplored,
                        parent_goal_id: None,
                    },
                );
            }
        }
        if let Some(completed) = data.get("completed_goals").and_then(|v| v.as_array()) {
            for g in completed {
                if let Some(s) = g.as_str() {
                    proj.completed_goals.push(s.to_string());
                }
            }
        }
        proj
    }
}

// ── Planner Runtime: LLM calls via HTTP ────────────────────────────

pub struct PlannerRuntime {
    pub llm_endpoint: Option<String>,
    pub executed: std::sync::Mutex<Vec<String>>,
}

impl PlannerRuntime {
    pub fn new(llm_endpoint: Option<String>) -> Self {
        Self {
            llm_endpoint,
            executed: std::sync::Mutex::new(vec![]),
        }
    }

    fn client(&self) -> reqwest::blocking::Client {
        reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .unwrap_or_default()
    }

    pub fn executed_snapshot(&self) -> Vec<String> {
        self.executed.lock().unwrap().clone()
    }
}

impl crate::traits::Runtime for PlannerRuntime {
    fn execute(&self, action_id: &str) -> Result<serde_json::Value, String> {
        self.executed.lock().unwrap().push(action_id.to_string());

        if action_id.starts_with("expand:") {
            let goal_desc = action_id.trim_start_matches("expand:");
            match &self.llm_endpoint {
                Some(endpoint) => {
                    let prompt = format!(
                        r#"Descompón el objetivo '{}' en sub-objetivos atómicos.
Responde SOLO con JSON estructurado:
{{
  "sub_goals": [{{"id": "...", "description": "...", "constraints": []}}],
  "execution_edges": [["id1", "id2"]],
  "fallback_strategies": {{}}
}}"#, goal_desc
                    );
                    let resp = self
                        .client()
                        .post(endpoint)
                        .json(&serde_json::json!({
                            "prompt": prompt,
                            "temperature": 0.0
                        }))
                        .send()
                        .map_err(|e| format!("LLM_NETWORK_ERROR: {}", e))?;
                    let text = resp
                        .text()
                        .map_err(|e| format!("LLM_READ_ERROR: {}", e))?;
                    serde_json::from_str(&text)
                        .map_err(|e| format!("LLM_CONTRACT_VIOLATION: {}", e))
                }
                None => {
                    // Mock deterministic decomposition for demo/testing
                    let mock = DecompositionProposal {
                        sub_goals: vec![
                            Goal {
                                id: format!("sg1_{}", &goal_desc[..4.min(goal_desc.len())]),
                                description: format!("Sub-goal 1 of: {}", goal_desc),
                                constraints: vec![],
                            },
                            Goal {
                                id: format!("sg2_{}", &goal_desc[..4.min(goal_desc.len())]),
                                description: format!("Sub-goal 2 of: {}", goal_desc),
                                constraints: vec![],
                            },
                        ],
                        execution_edges: vec![],
                        fallback_strategies: HashMap::new(),
                    };
                    serde_json::to_value(&mock)
                        .map_err(|e| format!("SERIALIZE_ERROR: {}", e))
                }
            }
        } else {
            // Leaf goal execution: call LLM or return mock
            match &self.llm_endpoint {
                Some(endpoint) => {
                    let prompt = format!("Ejecuta la tarea '{}' y devuelve el resultado como JSON.", action_id);
                    let resp = self
                        .client()
                        .post(endpoint)
                        .json(&serde_json::json!({
                            "prompt": prompt,
                            "temperature": 0.0
                        }))
                        .send()
                        .map_err(|e| format!("LLM_NETWORK_ERROR: {}", e))?;
                    let text = resp
                        .text()
                        .map_err(|e| format!("LLM_READ_ERROR: {}", e))?;
                    serde_json::from_str(&text)
                        .map_err(|e| format!("LLM_CONTRACT_VIOLATION: {}", e))
                }
                None => Ok(serde_json::json!({
                    "result": format!("{}_completed", action_id),
                    "status": "ok"
                })),
            }
        }
    }

    fn compensate(&self, _action_id: &str, _reason: &str) -> Result<(), String> {
        Ok(())
    }
}
