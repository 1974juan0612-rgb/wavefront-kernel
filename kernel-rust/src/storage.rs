use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::Mutex;

use serde_json;

use crate::traits::Projection;
use crate::types::{Event, SNAPSHOT_SCHEMA_VERSION};

pub struct Storage {
    pub wal_path: String,
    pub snapshot_path: String,
    lock: Mutex<StorageInner>,
}

struct StorageInner {
    event_count: u64,
}

impl Storage {
    pub fn new(base_path: &str) -> Self {
        Self {
            wal_path: format!("{}.wal", base_path),
            snapshot_path: format!("{}.snapshot", base_path),
            lock: Mutex::new(StorageInner { event_count: 0 }),
        }
    }

    pub fn write(&self, event: &Event) {
        let mut inner = self.lock.lock().unwrap();
        inner.event_count += 1;

        let line = serde_json::json!({
            "event_id": event.event_id,
            "event_type": event.event_type,
            "frontier_id": event.frontier_id,
            "timestamp": event.timestamp,
            "payload": event.payload,
        });

        if let Some(parent) = Path::new(&self.wal_path).parent() {
            let _ = fs::create_dir_all(parent);
        }

        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.wal_path)
            .unwrap();
        writeln!(f, "{}", serde_json::to_string(&line).unwrap()).unwrap();
        f.flush().unwrap();
    }

    pub fn save_snapshot(&self, projection_snapshot: &serde_json::Value) {
        let mut inner = self.lock.lock().unwrap();

        let payload = serde_json::json!({
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "snapshot": projection_snapshot,
            "event_count": inner.event_count,
        });

        let temp = format!("{}.tmp", self.snapshot_path);
        if let Some(parent) = Path::new(&self.snapshot_path).parent() {
            let _ = fs::create_dir_all(parent);
        }

        let mut f = fs::File::create(&temp).unwrap();
        write!(f, "{}", serde_json::to_string(&payload).unwrap()).unwrap();
        f.flush().unwrap();
        drop(f);

        fs::rename(&temp, &self.snapshot_path).unwrap();
        let _ = fs::File::create(&self.wal_path).unwrap();
        inner.event_count = 0;
    }

    pub fn read_all_events(&self) -> Vec<Event> {
        let path = Path::new(&self.wal_path);
        if !path.exists() {
            return vec![];
        }

        let f = fs::File::open(path).unwrap();
        let reader = BufReader::new(f);
        let mut events = vec![];

        for line in reader.lines() {
            let line = line.unwrap();
            let line = line.trim().to_string();
            if line.is_empty() {
                continue;
            }
            let data: serde_json::Value = serde_json::from_str(&line).unwrap();
            events.push(Event {
                event_id: data["event_id"].as_str().unwrap().to_string(),
                event_type: serde_json::from_value(data["event_type"].clone()).unwrap(),
                frontier_id: data["frontier_id"].as_str().map(|s| s.to_string()),
                timestamp: data["timestamp"].as_u64().unwrap_or(0),
                payload: data["payload"].as_object()
                    .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                    .unwrap_or_default(),
            });
        }
        events
    }

    pub fn read_snapshot(&self) -> Option<serde_json::Value> {
        let path = Path::new(&self.snapshot_path);
        if !path.exists() {
            return None;
        }
        let content = fs::read_to_string(path).ok()?;
        serde_json::from_str(&content).ok()
    }

    pub fn replay<P: Projection>(&self, definition: &serde_json::Value) -> Option<P> {
        let snap = self.read_snapshot();
        let mut proj: Option<P> = None;

        if let Some(snap_data) = snap {
            proj = Some(P::from_snapshot(
                definition,
                &snap_data["snapshot"],
            ));
        }

        for event in self.read_all_events() {
            if proj.is_none() {
                proj = Some(P::from_snapshot(definition, &serde_json::json!({})));
            }
            if let Some(ref mut p) = proj {
                p.apply(&event);
            }
        }
        proj
    }
}
