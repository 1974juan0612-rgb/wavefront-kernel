use std::sync::Mutex;
use std::thread;

use crate::storage::Storage;
use crate::traits::{Projection, Runtime};
use crate::types::{Event, EventType};

pub struct WavefrontExecutor<P: Projection, R: Runtime> {
    projection: Mutex<P>,
    runtime: R,
    storage: Storage,
    max_workers: usize,
    snapshot_threshold: u64,
    event_count: Mutex<u64>,
    running: Mutex<bool>,
}

impl<P: Projection, R: Runtime + Sync> WavefrontExecutor<P, R> {
    pub fn new(
        projection: P,
        runtime: R,
        storage: Storage,
        max_workers: usize,
        snapshot_threshold: u64,
    ) -> Self {
        Self {
            projection: Mutex::new(projection),
            runtime,
            storage,
            max_workers,
            snapshot_threshold,
            event_count: Mutex::new(0),
            running: Mutex::new(false),
        }
    }

    pub fn step(&self) -> bool {
        let frontier = {
            let proj = self.projection.lock().unwrap();
            proj.compute_frontier()
        };

        if frontier.actions.is_empty() {
            return false;
        }

        let actions: Vec<_> = frontier.actions.iter()
            .take(frontier.max_actions)
            .cloned()
            .collect();
        let f_id = &frontier.frontier_id;

        self.write_event(
            EventType::FrontierDispatched,
            Some(f_id),
            vec![("actions", serde_json::json!(actions.iter().map(|a| &a.action_id).collect::<Vec<_>>()))],
        );

        let results = self.execute_frontier(f_id, &actions);

        let mut compensations = vec![];
        for (action_id, success, output_or_error) in &results {
            if *success {
                self.write_event(
                    EventType::ActionCompleted,
                    Some(f_id),
                    vec![("action_id", serde_json::json!(action_id)),
                     ("output", output_or_error.clone())],
                );
            } else {
                self.write_event(
                    EventType::ActionFailed,
                    Some(f_id),
                    vec![("action_id", serde_json::json!(action_id)),
                     ("error", output_or_error.clone())],
                );
                let plan = {
                    let proj = self.projection.lock().unwrap();
                    proj.handle_failure(action_id, output_or_error.as_str().unwrap_or(""), f_id)
                };
                compensations.extend(plan);
            }
        }

        for comp in &compensations {
            self.write_event(
                EventType::CompensationRequested,
                Some(f_id),
                vec![("action_id", serde_json::json!(&comp.action_id)),
                 ("reason", serde_json::json!(&comp.reason))],
            );
            match self.runtime.compensate(&comp.action_id, &comp.reason) {
                Ok(()) => {
                    self.write_event(
                        EventType::CompensationCompleted,
                        Some(f_id),
                        vec![("action_id", serde_json::json!(&comp.action_id))],
                    );
                }
                Err(e) => {
                    eprintln!("Compensation failed for {}: {}", comp.action_id, e);
                    self.write_event(
                        EventType::CompensationFailed,
                        Some(f_id),
                        vec![("action_id", serde_json::json!(&comp.action_id)),
                         ("error", serde_json::json!(e))],
                    );
                }
            }
        }

        let completed: Vec<String> = results.iter()
            .filter(|(_, s, _)| *s)
            .map(|(a, _, _)| a.clone())
            .collect();
        let failed: Vec<String> = results.iter()
            .filter(|(_, s, _)| !*s)
            .map(|(a, _, _)| a.clone())
            .collect();

        self.write_event(
            EventType::FrontierBarrierPassed,
            Some(f_id),
            vec![("completed", serde_json::json!(completed)),
             ("failed", serde_json::json!(failed))],
        );

        {
            let mut ec = self.event_count.lock().unwrap();
            if *ec >= self.snapshot_threshold {
                let proj = self.projection.lock().unwrap();
                self.storage.save_snapshot(&proj.snapshot());
                *ec = 0;
            }
        }

        true
    }

    fn execute_frontier(&self, frontier_id: &str, actions: &[crate::types::ActionRef]) -> Vec<(String, bool, serde_json::Value)> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let results = Mutex::new(Vec::new());
        let completed = AtomicUsize::new(0);

        thread::scope(|s| {
            for aref in actions {
                self.write_event(
                    EventType::ActionStarted,
                    Some(frontier_id),
                    vec![("action_id", serde_json::json!(&aref.action_id))],
                );

                let aid = aref.action_id.clone();
                let runtime = &self.runtime;
                let results_ref = &results;
                let completed_ref = &completed;

                s.spawn(move || {
                    let outcome = runtime.execute(&aid);
                    let mut r = results_ref.lock().unwrap();
                    match outcome {
                        Ok(output) => r.push((aid, true, output)),
                        Err(e) => r.push((aid, false, serde_json::json!(e))),
                    }
                    completed_ref.fetch_add(1, Ordering::Relaxed);
                });
            }
        });

        results.into_inner().unwrap()
    }

    fn write_event(&self, event_type: EventType, frontier_id: Option<&str>, extra: Vec<(&str, serde_json::Value)>) {
        let mut event = Event::new(event_type, frontier_id.map(|s| s.to_string()));
        for (k, v) in extra {
            event = event.with_payload(k, v);
        }
        self.storage.write(&event);
        {
            let mut proj = self.projection.lock().unwrap();
            proj.apply(&event);
        }
        let mut ec = self.event_count.lock().unwrap();
        *ec += 1;
    }

    pub fn run(&self) {
        *self.running.lock().unwrap() = true;
        while *self.running.lock().unwrap() {
            if !self.step() {
                break;
            }
        }
    }

    pub fn halt(&self) {
        *self.running.lock().unwrap() = false;
    }

    pub fn projection_snapshot(&self) -> serde_json::Value {
        let proj = self.projection.lock().unwrap();
        proj.snapshot()
    }
}
