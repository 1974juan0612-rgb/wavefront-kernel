import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

from .types import Event, EventType, Frontier
from .projection import Projection
from .runtime import Runtime
from .storage import Storage

logger = logging.getLogger(__name__)


class WavefrontExecutor:
    def __init__(
        self,
        projection: Projection,
        runtime: Runtime,
        storage: Storage,
        max_workers: int = 4,
        snapshot_threshold: int = 10,
    ):
        self._projection = projection
        self._runtime = runtime
        self._storage = storage
        self._max_workers = max_workers
        self._snapshot_threshold = snapshot_threshold
        self._event_count = 0
        self._running = False

    def step(self) -> bool:
        frontier = self._projection.compute_frontier()

        if not frontier.actions:
            return False

        actions = frontier.actions[:frontier.max_actions]
        f_id = frontier.frontier_id

        self._write(EventType.FRONTIER_DISPATCHED, frontier_id=f_id,
                     actions=[a.action_id for a in actions])

        results = self._execute_frontier(f_id, actions)

        compensations = []
        for action_id, success, output_or_error in results:
            if success:
                self._write(EventType.ACTION_COMPLETED, frontier_id=f_id,
                            action_id=action_id, output=output_or_error)
            else:
                self._write(EventType.ACTION_FAILED, frontier_id=f_id,
                            action_id=action_id, error=output_or_error)
                plan = self._projection.handle_failure(
                    action_id, output_or_error, f_id
                )
                compensations.extend(plan)

        for comp in compensations:
            self._write(EventType.COMPENSATION_REQUESTED, frontier_id=f_id,
                        action_id=comp.action_id, reason=comp.reason)
            try:
                self._runtime.compensate(comp.action_id, comp.reason)
                self._write(EventType.COMPENSATION_COMPLETED, frontier_id=f_id,
                            action_id=comp.action_id)
            except Exception as e:
                logger.error("Compensation failed for %s: %s", comp.action_id, e)
                self._write(EventType.COMPENSATION_FAILED, frontier_id=f_id,
                            action_id=comp.action_id, error=str(e))

        self._write(EventType.FRONTIER_BARRIER_PASSED, frontier_id=f_id,
                    completed=[a for a, s, _ in results if s],
                    failed=[a for a, s, _ in results if not s])

        if self._event_count >= self._snapshot_threshold:
            self._storage.save_snapshot(self._projection.snapshot())
            self._event_count = 0

        return True

    def _execute_frontier(self, frontier_id: str, actions: List) -> List:
        results = []
        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futs = {}
            for aref in actions:
                self._write(EventType.ACTION_STARTED, frontier_id=frontier_id,
                            action_id=aref.action_id)
                fut = pool.submit(self._runtime.execute, aref.action_id)
                futs[fut] = aref.action_id

            for fut in as_completed(futs):
                aid = futs[fut]
                try:
                    out = fut.result()
                    results.append((aid, True, out))
                except Exception as e:
                    results.append((aid, False, str(e)))

        return results

    def _write(self, event_type: EventType, **payload):
        event = Event.new(event_type,
                          frontier_id=payload.pop("frontier_id", None),
                          **payload)
        self._storage.write(event)
        self._projection.apply(event)
        self._event_count += 1

    def run(self):
        self._running = True
        while self._running:
            if not self.step():
                break

    def halt(self):
        self._running = False
