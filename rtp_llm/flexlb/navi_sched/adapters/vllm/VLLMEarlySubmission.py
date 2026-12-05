"""Local state for optional submission before native batch formation.

No lifecycle report is emitted here. The normal native batch retains completion
ownership; this state only prevents a second ADD and preserves early outcomes.
Callers serialize adoption with the existing execution bookkeeping boundaries.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EarlyStep:
    started_ns: int
    prefill_tokens: dict[int, int] = field(default_factory=dict)
    completed_request_ids: set[int] = field(default_factory=set)
    completed_ns: int = 0
    global_padded_tokens: int | None = None
    physical_prefill_request_ids: frozenset[int] = frozenset()
    decode_request_count: int = 0
    decode_tokens: int = 0
    success: bool = True


@dataclass
class EarlyRequest:
    request_id: int
    engine_request: Any
    preprocessed_request: Any
    accepted_ns: int
    enqueued: bool = False
    cancelled: bool = False
    failed: bool = False
    terminal: bool = False
    initial_cache_hit_tokens: int | None = None
    initial_external_cache_hit_tokens: int = -1
    execution_policy_input: tuple[int, int, int] | None = None
    steps: dict[int, EarlyStep] = field(default_factory=dict)
    adopted_state: Any = None

    def claim_submission(self) -> bool:
        if (
            self.enqueued
            or self.cancelled
            or self.failed
            or self.adopted_state is not None
        ):
            return False
        # Claim before enqueue: EngineCore may consume an ADD immediately.
        self.enqueued = True
        return True

    def record_step(self, step: EarlyStep) -> None:
        previous = self.steps.setdefault(step.started_ns, step)
        if previous is not step:
            raise ValueError("different early executions share a step identity")

    @property
    def prefill_complete(self) -> bool:
        return any(
            step.completed_ns > 0
            and step.success
            and self.request_id in step.completed_request_ids
            for step in self.steps.values()
        )


def unique_steps(requests: list[EarlyRequest]) -> tuple[EarlyStep, ...]:
    """Shared execution steps count once even if many requests share them."""
    steps = {}
    for request in requests:
        for identity, step in request.steps.items():
            previous = steps.setdefault(identity, step)
            if previous is not step:
                raise ValueError("inconsistent early execution identity")
    return tuple(steps.values())


class VisibleWorkloadScheduler:
    """Keep pre-formation members under their existing native workload owner.

    Physical execution and token timing continue to use the real scheduler.
    Only the external workload snapshot uses this view, preventing the native
    unbatched request and its early scheduler copy from being counted twice.
    """

    def __init__(self, scheduler, hidden_request_ids):
        self._scheduler = scheduler
        self.requests = {
            key: value
            for key, value in scheduler.requests.items()
            if str(key) not in hidden_request_ids
        }

        def visible(value):
            return str(getattr(value, "request_id", value)) not in hidden_request_ids

        self.running = tuple(value for value in scheduler.running if visible(value))
        self.waiting = tuple(value for value in scheduler.waiting if visible(value))

    def __getattr__(self, name):
        return getattr(self._scheduler, name)
