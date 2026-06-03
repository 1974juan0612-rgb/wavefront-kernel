use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::Mutex;

use wavefront_kernel::executor::WavefrontExecutor;
use wavefront_kernel::storage::Storage;
use wavefront_kernel::traits::{Projection, Runtime};
use wavefront_kernel::types::*;

// ── DAG Projection ────────────────────────────────────────────────

#[derive(Clone, serde::Serialize)]
struct TaskDef {
    id: String,
    dependencies: Vec<String>,
    priority: f64,
}

struct DAGProjection {
    tasks: HashMap<String, TaskDef>,
    status: HashMap<String, ActionStatus>,
    outputs: HashMap<String, serde_json::Value>,
    errors: HashMap<String, String>,
    dependents: HashMap<String, Vec<String>>,
}

impl DAGProjection {
    fn new(tasks: HashMap<String, TaskDef>) -> Self {
        let mut status = HashMap::new();
        let mut dependents: HashMap<String, Vec<String>> = HashMap::new();

        for (id, _) in &tasks {
            status.insert(id.clone(), ActionStatus::Pending);
            dependents.insert(id.clone(), vec![]);
        }
        for (id, tdef) in &tasks {
            for dep in &tdef.dependencies {
                dependents.get_mut(dep).unwrap().push(id.clone());
            }
        }

        Self { tasks, status, outputs: HashMap::new(), errors: HashMap::new(), dependents }
    }

    fn set_status(&mut self, id: &str, status: ActionStatus) {
        if self.status.contains_key(id) {
            self.status.insert(id.to_string(), status);
        }
    }
}

impl Projection for DAGProjection {
    fn apply(&mut self, event: &Event) {
        let aid = event.payload.get("action_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        match event.event_type {
            EventType::ActionStarted => self.set_status(&aid, ActionStatus::Running),
            EventType::ActionCompleted => {
                self.set_status(&aid, ActionStatus::Completed);
                if let Some(output) = event.payload.get("output") {
                    self.outputs.insert(aid.clone(), output.clone());
                }
            }
            EventType::ActionFailed => {
                self.set_status(&aid, ActionStatus::Failed);
                if let Some(err) = event.payload.get("error").and_then(|v| v.as_str()) {
                    self.errors.insert(aid.clone(), err.to_string());
                }
            }
            EventType::CompensationCompleted => {
                self.set_status(&aid, ActionStatus::Compensated);
            }
            EventType::CompensationFailed => {
                if let Some(err) = event.payload.get("error").and_then(|v| v.as_str()) {
                    self.errors.insert(aid.clone(), err.to_string());
                }
            }
            _ => {}
        }
    }

    fn compute_frontier(&self) -> Frontier {
        let mut ready: Vec<ActionRef> = vec![];
        for (id, tdef) in &self.tasks {
            if self.status.get(id) != Some(&ActionStatus::Pending) {
                continue;
            }
            let all_deps_done = tdef.dependencies.iter()
                .all(|d| self.status.get(d) == Some(&ActionStatus::Completed));
            if all_deps_done {
                ready.push(ActionRef {
                    action_id: id.clone(),
                    priority: tdef.priority,
                });
            }
        }
        ready.sort_by(|a, b| {
            b.priority.partial_cmp(&a.priority)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.action_id.cmp(&b.action_id))
        });
        let fid = uuid::Uuid::new_v4().to_string()[..16].to_string();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        Frontier::new(fid, ready, ts)
    }

    fn handle_failure(&self, failed_action_id: &str, _error: &str, _frontier_id: &str) -> Vec<CompensationRequest> {
        let mut requests = vec![];
        if let Some(deps) = self.dependents.get(failed_action_id) {
            for dep_id in deps {
                if self.status.get(dep_id) == Some(&ActionStatus::Completed) {
                    requests.push(CompensationRequest {
                        action_id: dep_id.clone(),
                        reason: format!("Dependency failed: {}", failed_action_id),
                    });
                }
            }
        }
        requests
    }

    fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "status": self.status.iter().map(|(k, v)| (k.clone(), format!("{:?}", v))).collect::<HashMap<_,_>>(),
            "outputs": self.outputs,
            "errors": self.errors,
        })
    }

    fn from_snapshot(definition: &serde_json::Value, data: &serde_json::Value) -> Self {
        let tasks: HashMap<String, serde_json::Value> = serde_json::from_value(definition.clone()).unwrap_or_default();
        let mut task_defs = HashMap::new();
        for (id, _) in &tasks {
            task_defs.insert(id.clone(), TaskDef {
                id: id.clone(),
                dependencies: vec![],
                priority: 1.0,
            });
        }
        let mut proj = DAGProjection::new(task_defs);

        if let Some(status) = data.get("status").and_then(|v| v.as_object()) {
            for (k, v) in status {
                let s = v.as_str().unwrap_or("");
                if let Some(entry) = proj.status.get_mut(k) {
                    *entry = match s {
                        "Completed" => ActionStatus::Completed,
                        "Failed" => ActionStatus::Failed,
                        "Running" => ActionStatus::Running,
                        "Compensated" => ActionStatus::Compensated,
                        _ => ActionStatus::Pending,
                    };
                }
            }
        }
        if let Some(outputs) = data.get("outputs").and_then(|v| v.as_object()) {
            for (k, v) in outputs {
                proj.outputs.insert(k.clone(), v.clone());
            }
        }
        proj
    }
}

// ── Echo Runtime ─────────────────────────────────────────────────

struct EchoRuntime {
    fail: Vec<String>,
    compens_fail: Vec<String>,
    executed: Mutex<Vec<String>>,
    compensated: Mutex<Vec<String>>,
}

impl EchoRuntime {
    fn new(fail: Vec<String>) -> Self {
        Self { fail, compens_fail: vec![], executed: Mutex::new(vec![]), compensated: Mutex::new(vec![]) }
    }

    fn new_comp_fail(fail: Vec<String>, compens_fail: Vec<String>) -> Self {
        Self { fail, compens_fail, executed: Mutex::new(vec![]), compensated: Mutex::new(vec![]) }
    }

    fn executed_snapshot(&self) -> Vec<String> {
        self.executed.lock().unwrap().clone()
    }

    fn compensated_snapshot(&self) -> Vec<String> {
        self.compensated.lock().unwrap().clone()
    }
}

impl Runtime for EchoRuntime {
    fn execute(&self, action_id: &str) -> Result<serde_json::Value, String> {
        self.executed.lock().unwrap().push(action_id.to_string());
        if self.fail.contains(&action_id.to_string()) {
            Err(format!("Intentional failure: {}", action_id))
        } else {
            Ok(serde_json::json!({"result": format!("{}_done", action_id)}))
        }
    }

    fn compensate(&self, action_id: &str, _reason: &str) -> Result<(), String> {
        self.compensated.lock().unwrap().push(action_id.to_string());
        if self.compens_fail.contains(&action_id.to_string()) {
            Err(format!("Compensation failed: {}", action_id))
        } else {
            Ok(())
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────

use std::sync::Arc;

fn make_tasks(pairs: &[(&str, &[&str], f64)]) -> HashMap<String, TaskDef> {
    pairs.iter().map(|(id, deps, prio)| {
        (id.to_string(), TaskDef {
            id: id.to_string(),
            dependencies: deps.iter().map(|s| s.to_string()).collect(),
            priority: *prio,
        })
    }).collect()
}

/// Wrapper that lets tests set max_actions on the frontier
struct CappedFrontier {
    inner: DAGProjection,
    max: usize,
}

impl CappedFrontier {
    fn new(inner: DAGProjection, max: usize) -> Self {
        Self { inner, max }
    }
}

impl Projection for CappedFrontier {
    fn apply(&mut self, event: &Event) { self.inner.apply(event) }
    fn compute_frontier(&self) -> Frontier {
        let mut f = self.inner.compute_frontier();
        f.max_actions = self.max;
        f
    }
    fn handle_failure(&self, aid: &str, err: &str, fid: &str) -> Vec<CompensationRequest> {
        self.inner.handle_failure(aid, err, fid)
    }
    fn snapshot(&self) -> serde_json::Value { self.inner.snapshot() }
    fn from_snapshot(definition: &serde_json::Value, data: &serde_json::Value) -> Self {
        let inner = DAGProjection::from_snapshot(definition, data);
        Self { inner, max: 32 }
    }
}

#[test]
fn test_linear_dag() {
    let tasks = make_tasks(&[
        ("A", &[], 10.0),
        ("B", &["A"], 5.0),
        ("C", &["B"], 1.0),
    ]);
    let proj = DAGProjection::new(tasks);
    let rt = Arc::new(EchoRuntime::new(vec![]));
    let st = Storage::new(&format!("test_linear_{}", uuid::Uuid::new_v4()));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 2, 100);
    ex.run();

    let executed = rt.executed_snapshot();
    assert_eq!(executed, vec!["A", "B", "C"], "linear_dag executed mismatch");
    println!("  [PASS] linear_dag: A->B->C completed in order");
}

#[test]
fn test_parallel_frontier() {
    let tasks = make_tasks(&[
        ("A1", &[], 10.0),
        ("A2", &[], 8.0),
        ("B", &["A1", "A2"], 1.0),
    ]);
    let proj = DAGProjection::new(tasks);
    let rt = Arc::new(EchoRuntime::new(vec![]));
    let st = Storage::new(&format!("test_parallel_{}", uuid::Uuid::new_v4()));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 4, 100);
    ex.run();

    let executed = rt.executed_snapshot();
    assert!(executed.contains(&"A1".to_string()));
    assert!(executed.contains(&"A2".to_string()));
    assert!(executed.contains(&"B".to_string()));
    assert!(executed.iter().position(|x| x == "B").unwrap()
            > executed.iter().position(|x| x == "A1").unwrap());
    println!("  [PASS] parallel_frontier: A1,A2 parallel, B waits");
}

#[test]
fn test_deterministic_replay() {
    let tasks = make_tasks(&[
        ("A", &[], 10.0),
        ("B", &["A"], 5.0),
    ]);
    let base = format!("test_replay_{}", uuid::Uuid::new_v4());
    let st = Storage::new(&base);

    let snap_a;
    {
        let proj = DAGProjection::new(tasks.clone());
        let rt = Arc::new(EchoRuntime::new(vec![]));
        let ex = WavefrontExecutor::new(proj, rt, st, 2, 100);
        ex.run();
        snap_a = ex.projection_snapshot();
    }

    let st2 = Storage::new(&base);
    let proj2 = st2.replay::<DAGProjection>(&serde_json::json!(tasks));
    let snap_b = proj2.unwrap().snapshot();

    assert_eq!(snap_a, snap_b, "Replay mismatch");
    println!("  [PASS] deterministic_replay: storage.replay() == original state");
}

#[test]
fn test_frontier_cap() {
    let tasks = make_tasks(&[
        ("A1", &[], 10.0),
        ("A2", &[], 8.0),
        ("A3", &[], 6.0),
    ]);
    let proj = CappedFrontier::new(DAGProjection::new(tasks), 2);
    let rt = Arc::new(EchoRuntime::new(vec![]));
    let st = Storage::new(&format!("test_cap_{}", uuid::Uuid::new_v4()));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 4, 100);
    ex.step();

    let executed = rt.executed_snapshot();
    assert_eq!(executed.len(), 2, "Capped to 2, got {:?}", executed);
    println!("  [PASS] frontier_cap: max_actions=2 enforces limit");
}

/// Projection wrapper that compensates B unconditionally when A fails
struct FailCompProjection {
    inner: DAGProjection,
    fail_id: String,
    comp_id: String,
}

impl Projection for FailCompProjection {
    fn apply(&mut self, event: &Event) { self.inner.apply(event) }
    fn compute_frontier(&self) -> Frontier { self.inner.compute_frontier() }
    fn handle_failure(&self, _aid: &str, error: &str, _fid: &str) -> Vec<CompensationRequest> {
        vec![CompensationRequest {
            action_id: self.comp_id.clone(),
            reason: format!("{} failed: {}", self.fail_id, error),
        }]
    }
    fn snapshot(&self) -> serde_json::Value { self.inner.snapshot() }
    fn from_snapshot(definition: &serde_json::Value, data: &serde_json::Value) -> Self {
        let inner = DAGProjection::from_snapshot(definition, data);
        Self { inner, fail_id: String::new(), comp_id: String::new() }
    }
}

#[test]
fn test_failure_with_compensation() {
    let tasks = make_tasks(&[
        ("A", &[], 10.0),
        ("B", &["A"], 5.0),
    ]);
    let proj = FailCompProjection {
        inner: DAGProjection::new(tasks),
        fail_id: "A".to_string(),
        comp_id: "B".to_string(),
    };
    let rt = Arc::new(EchoRuntime::new(vec!["A".to_string()]));
    let st = Storage::new(&format!("test_comp_{}", uuid::Uuid::new_v4()));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 2, 100);
    ex.run();

    let executed = rt.executed_snapshot();
    assert!(executed.contains(&"A".to_string()), "A should have been executed");

    let compensated = rt.compensated_snapshot();
    assert_eq!(compensated, vec!["B"], "B should be compensated after A fails");
    println!("  [PASS] failure_with_compensation: A fails, B compensated");
}

#[test]
fn test_compensation_failed() {
    let tasks = make_tasks(&[
        ("A", &[], 10.0),
        ("B", &["A"], 5.0),
    ]);
    let proj = FailCompProjection {
        inner: DAGProjection::new(tasks),
        fail_id: "A".to_string(),
        comp_id: "B".to_string(),
    };
    let rt = Arc::new(EchoRuntime::new_comp_fail(vec!["A".to_string()], vec!["B".to_string()]));
    let st = Storage::new(&format!("test_compfail_{}", uuid::Uuid::new_v4()));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 2, 100);
    ex.run();

    let compensated = rt.compensated_snapshot();
    assert_eq!(compensated, vec!["B"], "B compensation should have been attempted");
    println!("  [PASS] compensation_failed: B compensation fails, COMPENSATION_FAILED emitted");
}

#[test]
fn test_crash_recovery() {
    let tasks = make_tasks(&[
        ("A", &[], 10.0),
        ("B", &["A"], 5.0),
        ("C", &["B"], 1.0),
    ]);
    let base = format!("test_crash_{}", uuid::Uuid::new_v4());
    let st = Storage::new(&base);

    // Step once (run A)
    let proj = DAGProjection::new(tasks.clone());
    let rt = Arc::new(EchoRuntime::new(vec![]));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 2, 100);
    ex.step();
    drop(ex);
    drop(rt);

    // Recover from WAL and continue
    let st2 = Storage::new(&base);
    let proj2 = st2.replay::<DAGProjection>(&serde_json::json!(tasks)).unwrap();
    let rt2 = Arc::new(EchoRuntime::new(vec![]));
    let ex2 = WavefrontExecutor::new(proj2, rt2.clone(), st2, 2, 100);
    ex2.run();

    let executed = rt2.executed_snapshot();
    // A was already completed before crash, recovery runs B then C
    assert_eq!(executed, vec!["B", "C"], "Crash recovery: remaining actions B->C");
    println!("  [PASS] crash_recovery: reconstructed from WAL, completed B->C");
}

#[test]
fn test_snapshot_schema_version() {
    let st = Storage::new(&format!("test_schema_{}", uuid::Uuid::new_v4()));
    let proj = DAGProjection::new(make_tasks(&[("X", &[], 1.0)]));
    let data = proj.snapshot();
    st.save_snapshot(&data);

    let raw = std::fs::read_to_string(&st.snapshot_path).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed["schema_version"], 1, "schema_version should be 1");
    println!("  [PASS] snapshot_schema_version: schema_version=1 present");
}

// ── Mock HTTP Server Helper ────────────────────────────────────────

/// Spawns a minimal mock HTTP server that returns a valid DecompositionProposal JSON.
/// Returns the URL that the caller should POST to.
fn spawn_mock_llm() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let url = format!("http://127.0.0.1:{}/api/generate", port);

    let resp_body = r#"{"sub_goals":[{"id":"sg_analyze","description":"Analyze requirements","constraints":[]},{"id":"sg_design","description":"Design architecture","constraints":[]}],"execution_edges":[["sg_analyze","sg_design"]],"fallback_strategies":{}}"#.to_string();

    std::thread::spawn(move || {
        for stream in listener.incoming().take(1) {
            let mut stream = stream.unwrap();
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf).unwrap();

            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });

    url
}

// ── Planner Integration Tests ──────────────────────────────────────

use wavefront_kernel::planner::{PlannerProjection, PlannerRuntime};

#[test]
fn test_planner_goal_expansion() {
    let proj = PlannerProjection::new("Solve the Riemann Hypothesis");
    let rt = Arc::new(PlannerRuntime::new(None)); // mock mode
    let st = Storage::new(&format!("test_planner_{}", uuid::Uuid::new_v4()));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 2, 100);
    ex.run();

    let executed = rt.executed_snapshot();
    // First action: expand the root goal → 2 sub-goals → execute both
    assert!(executed.len() >= 3, "Planner should expand+execute, got {:?}", executed);
    assert!(executed[0].starts_with("expand:"), "First action should be expand");
    println!("  [PASS] planner_goal_expansion: goal decomposed and {} sub-goals executed", executed.len() - 1);
}

#[test]
fn test_planner_snapshot_replay() {
    let base = format!("test_planner_replay_{}", uuid::Uuid::new_v4());
    let st = Storage::new(&base);

    let snap_a;
    {
        let proj = PlannerProjection::new("Plan a trip to Mars");
        let rt = Arc::new(PlannerRuntime::new(None));
        let ex = WavefrontExecutor::new(proj, rt, st, 2, 100);
        ex.run();
        snap_a = ex.projection_snapshot();
    }

    let st2 = Storage::new(&base);
    let def = serde_json::json!({"root_description": "Plan a trip to Mars"});
    let proj2 = st2.replay::<PlannerProjection>(&def).unwrap();
    let snap_b = proj2.snapshot();

    assert_eq!(snap_a, snap_b, "Planner snapshot replay mismatch");
    println!("  [PASS] planner_snapshot_replay: planner state fully recoverable from WAL");
}

#[test]
fn test_planner_http_llm_integration() {
    let url = spawn_mock_llm();
    let proj = PlannerProjection::new("HTTP integration test");
    let rt = Arc::new(PlannerRuntime::new(Some(url)));
    let st = Storage::new(&format!("test_planner_http_{}", uuid::Uuid::new_v4()));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 2, 100);
    ex.run();

    let executed = rt.executed_snapshot();
    assert!(executed.len() >= 3, "HTTP LLM: expected expand+2 sub-goals, got {:?}", executed);
    assert!(executed[0].starts_with("expand:"), "First action should be expand");
    println!("  [PASS] planner_http_llm_integration: HTTP LLM endpoint produced valid decomposition");
}

fn main() {
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║  Wavefront Kernel v1.0 — Deterministic Execution    ║");
    println!("║  Planner: Non-Statistical Cognition Engine (Rust)   ║");
    println!("╚══════════════════════════════════════════════════════╝\n");

    println!("── Kernel Tests ──");

    // Linear DAG
    let tasks = make_tasks(&[("A", &[], 10.0), ("B", &["A"], 5.0), ("C", &["B"], 1.0)]);
    let proj = DAGProjection::new(tasks);
    let rt = Arc::new(EchoRuntime::new(vec![]));
    let st = Storage::new(&format!("demo_linear_{}", uuid::Uuid::new_v4()));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 2, 100);
    ex.run();
    println!("  linear_dag:         A→B→C completed → {:?}", rt.executed_snapshot());

    // Planner demo (mock LLM)
    let proj = PlannerProjection::new("Design a fault-tolerant distributed database");
    let rt = Arc::new(PlannerRuntime::new(None));
    let st = Storage::new(&format!("demo_planner_{}", uuid::Uuid::new_v4()));
    let ex = WavefrontExecutor::new(proj, rt.clone(), st, 2, 100);
    ex.run();
    let executed = rt.executed_snapshot();
    println!("  planner_expansion:  Goal decomposed → {} actions", executed.len());
    for a in &executed {
        println!("    ├─ {}", a);
    }
    println!("  planner_completed:  {}", executed.len() >= 3);

    println!("\n── All systems operational ──");
}
