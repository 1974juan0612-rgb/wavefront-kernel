import json
import os
import threading
from typing import Any, Dict, List, Optional, Type

from .types import Event, EventType, SNAPSHOT_SCHEMA_VERSION


class Storage:
    def __init__(self, base_path: str = "wavefront_vault"):
        self.base_path = base_path
        self.wal_path = f"{base_path}.wal"
        self.snapshot_path = f"{base_path}.snapshot"
        self.lock = threading.Lock()
        self._event_count = 0

    def write(self, event: Event) -> None:
        with self.lock:
            self._event_count += 1
            line = json.dumps({
                "event_id": event.event_id,
                "event_type": event.event_type.value,
                "frontier_id": event.frontier_id,
                "timestamp": event.timestamp,
                "payload": event.payload,
            }, ensure_ascii=False)
            os.makedirs(os.path.dirname(self.wal_path) or ".", exist_ok=True)
            with open(self.wal_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())

    def save_snapshot(self, projection_snapshot: Dict[str, Any]) -> None:
        temp = f"{self.snapshot_path}.tmp"
        with self.lock:
            payload = {
                "schema_version": SNAPSHOT_SCHEMA_VERSION,
                "snapshot": projection_snapshot,
                "event_count": self._event_count,
            }
            os.makedirs(os.path.dirname(self.snapshot_path) or ".", exist_ok=True)
            with open(temp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(temp, self.snapshot_path)
            with open(self.wal_path, "w") as f:
                f.truncate(0)
            self._event_count = 0

    def read_all_events(self) -> List[Event]:
        events: List[Event] = []
        if os.path.exists(self.wal_path):
            with open(self.wal_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    events.append(Event(
                        event_id=data["event_id"],
                        event_type=EventType(data["event_type"]),
                        frontier_id=data.get("frontier_id"),
                        timestamp=data["timestamp"],
                        payload=data.get("payload", {}),
                    ))
        return events

    def read_snapshot(self) -> Optional[Dict[str, Any]]:
        if os.path.exists(self.snapshot_path):
            with open(self.snapshot_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def replay(
        self, projection_cls: Type, definition: Any
    ) -> Optional[Any]:
        snap = self.read_snapshot()
        projection = None
        if snap is not None:
            projection = projection_cls.from_snapshot(definition, snap["snapshot"])
        for event in self.read_all_events():
            if projection is None:
                projection = projection_cls.from_snapshot(definition, {})
            projection.apply(event)
        return projection
