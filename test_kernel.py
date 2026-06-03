import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

from kernel import (
    ActionRef, ActionStatus, CompensationRequest, Event, EventType,
    Frontier, Projection, Runtime, Storage, WavefrontExecutor,
)


@dataclass
class TaskDef:
    task_id: str
    task_type: str
    dependencies: List[str]
    priority: float
    input: dict = field(default_factory=dict)
    output_schema: dict = field(default_factory=dict)
    retry_limit: int = 2
    compensator: Optional[str] = None


class DAGProjection(Projection):
    def __init__(self, tasks: Dict[str, TaskDef]):
        self.tasks = tasks
        self._status: Dict[str, ActionStatus] = {t: ActionStatus.PENDING for t in tasks}
        self._outputs: Dict[str, Any] = {}
        self._errors: Dict[str, str] = {}
        self._build_dependents()

    def _build_dependents(self):
        self._dependents: Dict[str, List[str]] = {t: [] for t in self.tasks}
        for tid, tdef in self.tasks.items():
            for dep in tdef.dependencies:
                if dep in self._dependents:
                    self._dependents[dep].append(tid)

    def apply(self, event: Event) -> None:
        t = event.event_type
        aid = event.payload.get("action_id", "")
        if t == EventType.ACTION_STARTED:
            self._set_status(aid, ActionStatus.RUNNING)
        elif t == EventType.ACTION_COMPLETED:
            self._set_status(aid, ActionStatus.COMPLETED)
            self._outputs[aid] = event.payload.get("output")
        elif t == EventType.ACTION_FAILED:
            self._set_status(aid, ActionStatus.FAILED)
            self._errors[aid] = event.payload.get("error", "")
        elif t == EventType.COMPENSATION_COMPLETED:
            self._set_status(aid, ActionStatus.COMPENSATED)
        elif t == EventType.COMPENSATION_FAILED:
            self._errors[aid] = event.payload.get("error", "")

    def _set_status(self, aid: str, status: ActionStatus):
        if aid in self._status:
            self._status[aid] = status

    def compute_frontier(self) -> Frontier:
        ready = []
        for tid, tdef in self.tasks.items():
            if self._status[tid] != ActionStatus.PENDING:
                continue
            if all(self._status[d] == ActionStatus.COMPLETED for d in tdef.dependencies):
                ready.append(ActionRef(action_id=tid, priority=tdef.priority))
        ready.sort(key=lambda r: (-r.priority, r.action_id))
        return Frontier(
            frontier_id=uuid4().hex[:16],
            actions=ready,
            created_at=__import__("time").time_ns() // 1_000_000,
        )

    def handle_failure(self, failed_action_id: str, error: str, frontier_id: str) -> List[CompensationRequest]:
        requests = []
        for dep_id in self._dependents.get(failed_action_id, []):
            if self._status.get(dep_id) == ActionStatus.COMPLETED:
                requests.append(CompensationRequest(
                    action_id=dep_id,
                    reason=f"Dependency failed: {failed_action_id}: {error[:60]}",
                ))
        return requests

    def snapshot(self) -> Dict[str, Any]:
        return {
            "status": {k: v.value for k, v in self._status.items()},
            "outputs": self._outputs,
            "errors": self._errors,
        }

    @classmethod
    def from_snapshot(cls, definition: Any, data: Dict[str, Any]) -> "DAGProjection":
        proj = cls(definition)
        for tid, s in data.get("status", {}).items():
            if tid in proj._status:
                proj._status[tid] = ActionStatus(s)
        proj._outputs.update(data.get("outputs", {}))
        proj._errors.update(data.get("errors", {}))
        return proj


class EchoRuntime(Runtime):
    def __init__(self, fail: Optional[List[str]] = None):
        self.fail = fail or []
        self.executed: List[str] = []
        self.compensated: List[str] = []

    def execute(self, action_id: str) -> Dict[str, Any]:
        self.executed.append(action_id)
        if action_id in self.fail:
            raise RuntimeError(f"Intentional failure: {action_id}")
        return {"result": f"{action_id}_done"}

    def compensate(self, action_id: str, reason: str) -> None:
        self.compensated.append(action_id)


def test_linear_dag():
    tasks = {
        "A": TaskDef("A", "worker", [], priority=10),
        "B": TaskDef("B", "worker", ["A"], priority=5),
        "C": TaskDef("C", "worker", ["B"], priority=1),
    }
    proj = DAGProjection(tasks)
    rt = EchoRuntime()
    st = Storage(base_path=tempfile.mktemp())

    ex = WavefrontExecutor(proj, rt, st, max_workers=2, snapshot_threshold=100)
    ex.run()

    assert rt.executed == ["A", "B", "C"], f"Got {rt.executed}"
    assert len(rt.compensated) == 0

    events = st.read_all_events()
    types = [e.event_type.value for e in events]
    assert types.count("ACTION_COMPLETED") == 3
    assert types.count("FRONTIER_BARRIER_PASSED") == 3
    print("  [PASS] linear_dag: A->B->C completed in order")


def test_failure_with_compensation():
    tasks = {
        "A": TaskDef("A", "worker", [], priority=10),
        "B": TaskDef("B", "worker", [], priority=5),
    }
    proj = DAGProjection(tasks)
    # Override handle_failure: if A fails, compensate B (same wave semantics)
    proj.handle_failure = lambda aid, err, fid: (
        [CompensationRequest(action_id="B", reason=f"A failed: {err}")]
        if aid == "A" else []
    )
    rt = EchoRuntime(fail=["A"])
    st = Storage(base_path=tempfile.mktemp())

    ex = WavefrontExecutor(proj, rt, st, max_workers=2, snapshot_threshold=100)
    ex.run()

    assert "COMPENSATED" in [s.value for s in proj._status.values()], \
        f"Statuses: {[(k, v.value) for k, v in proj._status.items()]}"
    assert rt.compensated == ["B"], f"Compensated: {rt.compensated}"

    events = st.read_all_events()
    types = [e.event_type.value for e in events]
    assert "COMPENSATION_REQUESTED" in types
    assert "COMPENSATION_COMPLETED" in types
    print("  [PASS] failure_with_compensation: B compensated after A failed")


def test_parallel_frontier():
    tasks = {
        "A1": TaskDef("A1", "worker", [], priority=10),
        "A2": TaskDef("A2", "worker", [], priority=8),
        "B":  TaskDef("B",  "worker", ["A1", "A2"], priority=1),
    }
    proj = DAGProjection(tasks)
    rt = EchoRuntime()
    st = Storage(base_path=tempfile.mktemp())

    ex = WavefrontExecutor(proj, rt, st, max_workers=4, snapshot_threshold=100)
    ex.run()

    assert set(rt.executed) == {"A1", "A2", "B"}
    assert rt.executed.index("B") > rt.executed.index("A1")
    assert rt.executed.index("B") > rt.executed.index("A2")

    events = st.read_all_events()
    frontiers = [e for e in events if e.event_type == EventType.FRONTIER_DISPATCHED]
    assert len(frontiers) == 2
    print("  [PASS] parallel_frontier: A1,A2 parallel, B waits")


def test_deterministic_replay():
    tasks = {
        "A": TaskDef("A", "worker", [], priority=10),
        "B": TaskDef("B", "worker", ["A"], priority=5),
    }
    proj = DAGProjection(tasks)
    rt = EchoRuntime()
    st = Storage(base_path=tempfile.mktemp())

    ex = WavefrontExecutor(proj, rt, st, max_workers=2, snapshot_threshold=100)
    ex.run()

    snap_a = proj.snapshot()

    proj2 = st.replay(DAGProjection, tasks)
    snap_b = proj2.snapshot()

    assert snap_a == snap_b, f"Replay mismatch:\n  A={snap_a}\n  B={snap_b}"
    print("  [PASS] deterministic_replay: storage.replay() == original state")


def test_crash_recovery():
    tasks = {
        "A": TaskDef("A", "worker", [], priority=10),
        "B": TaskDef("B", "worker", ["A"], priority=5),
        "C": TaskDef("C", "worker", ["B"], priority=1),
    }
    st = Storage(base_path=tempfile.mktemp())

    proj = DAGProjection(tasks)
    rt = EchoRuntime()
    ex = WavefrontExecutor(proj, rt, st, max_workers=2, snapshot_threshold=100)
    ex.step()
    assert rt.executed == ["A"], f"After step 1: {rt.executed}"

    mid_state = proj.snapshot()

    recovered = st.replay(DAGProjection, tasks)
    assert recovered.snapshot() == mid_state, (
        f"Recovery mismatch:\n  mid={mid_state}\n  recovered={recovered.snapshot()}"
    )

    rt2 = EchoRuntime()
    st2 = Storage(base_path=st.base_path)
    ex2 = WavefrontExecutor(recovered, rt2, st2, max_workers=2, snapshot_threshold=100)
    ex2.run()

    assert rt2.executed == ["B", "C"], f"After recovery: {rt2.executed}"
    assert recovered.snapshot()["status"]["B"] == "COMPLETED"
    assert recovered.snapshot()["status"]["C"] == "COMPLETED"
    print("  [PASS] crash_recovery: recovery mid-state + continue completes remaining")


def test_frontier_cap():
    tasks = {
        "A1": TaskDef("A1", "worker", [], priority=10),
        "A2": TaskDef("A2", "worker", [], priority=8),
        "A3": TaskDef("A3", "worker", [], priority=6),
    }
    proj = DAGProjection(tasks)
    rt = EchoRuntime()
    st = Storage(base_path=tempfile.mktemp())

    proj.compute_frontier = lambda: Frontier(
        frontier_id="test", created_at=0, max_actions=2,
        actions=[ActionRef("A1", 10), ActionRef("A2", 8), ActionRef("A3", 6)],
    )
    ex = WavefrontExecutor(proj, rt, st, max_workers=4, snapshot_threshold=100)
    ex.step()

    assert len(rt.executed) == 2, f"Capped to 2, got {rt.executed}"
    print("  [PASS] frontier_cap: max_actions=2 enforces limit")


def test_compensation_failed():
    tasks = {
        "A": TaskDef("A", "worker", [], priority=10),
    }
    proj = DAGProjection(tasks)
    proj.handle_failure = lambda aid, err, fid: [
        CompensationRequest(action_id="A", reason="test failure")
    ]
    failing_rt = EchoRuntime(fail=["A"])
    failing_rt.compensate = lambda aid, reason: (_ for _ in ()).throw(RuntimeError("compensation failed"))

    st = Storage(base_path=tempfile.mktemp())
    ex = WavefrontExecutor(proj, failing_rt, st, max_workers=2, snapshot_threshold=100)
    ex.run()

    events = st.read_all_events()
    types = [e.event_type.value for e in events]
    assert "COMPENSATION_FAILED" in types, f"No COMPENSATION_FAILED event: {types}"
    print("  [PASS] compensation_failed: COMPENSATION_FAILED event emitted")


def test_snapshot_schema_version():
    st = Storage(base_path=tempfile.mktemp())
    proj = DAGProjection({"A": TaskDef("A", "worker", [], priority=10)})
    ex = WavefrontExecutor(proj, EchoRuntime(), st, max_workers=2, snapshot_threshold=1)
    ex.step()

    snap = st.read_snapshot()
    assert snap is not None, "No snapshot written"
    assert snap.get("schema_version") == 1, f"Bad schema_version: {snap.get('schema_version')}"
    print("  [PASS] snapshot_schema_version: schema_version=1 in snapshot")


if __name__ == "__main__":
    import os
    import logging
    logging.basicConfig(level=logging.WARNING)

    print("Testing Wavefront Kernel...\n")
    test_linear_dag()
    test_failure_with_compensation()
    test_parallel_frontier()
    test_deterministic_replay()
    test_crash_recovery()
    test_frontier_cap()
    test_compensation_failed()
    test_snapshot_schema_version()
    print("\nAll tests passed.")
