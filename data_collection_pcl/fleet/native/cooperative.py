"""Cooperate at existing step_fn boundaries; only the owner advances native physics.

Control atoms retain their Python stack, measured gates and finally blocks. This
uses greenlets on one OS thread, not threads or independent simulation worlds.
"""

import json
import threading
from dataclasses import dataclass, field

import greenlet


@dataclass
class Job:
    name: str
    function: object
    logical_action_id: int
    resources: tuple = ()
    dependencies: tuple = ()
    ready: object = None
    state: str = "pending"
    remaining_steps: int = 0
    fiber: object = None
    fiber_started: bool = False
    result: object = None
    error: object = None
    start_step: object = None
    end_step: object = None
    wait_reason: str = "dependencies"
    rows: dict = field(default_factory=dict)


class CooperativeRuntime:
    def __init__(self, runtime, *, journal=None, emergency_stop=None):
        self.runtime = runtime
        self.original_step = runtime.step
        self.owner = greenlet.getcurrent()
        self.owner_thread = threading.get_ident()
        self.jobs = {}
        self.resource_owners = {}
        self.journal = journal
        self.emergency_stop = emergency_stop or (lambda: None)
        self.failed = None
        self.inside_native_step = False
        self.total_native_steps = 0
        self.events = []
        runtime.step = self.step
        runtime.report["parallel_motion"] = {
            "backend": "greenlet",
            "backend_version": greenlet.__version__,
            "single_os_thread": True,
            "single_native_step_owner": True,
            "events": self.events,
            "native_steps": 0,
            "waits": [],
            "original_runtime_step_implementation_preserved": True,
        }

    def bind_quanta(self, fleet):
        for robot in fleet.robots.values():
            robot.step_fn = self.step

    def event(self, job, kind, **extra):
        row = dict(
            event=kind,
            job=job.name,
            logical_action_id=job.logical_action_id,
            physics_step=self.runtime.budget.steps,
            **extra,
        )
        self.events.append(row)
        if self.journal is not None:
            with self.journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")

    def spawn(
        self, name, function, *, logical_action_id, resources=(), dependencies=(), ready=None
    ):
        if greenlet.getcurrent() is not self.owner or self.inside_native_step:
            raise RuntimeError("Jobs must be declared by the owner between native ticks")
        if name in self.jobs or not callable(function):
            raise ValueError("A fresh named callable is required")
        if not all(dependency in self.jobs for dependency in dependencies):
            raise ValueError("Declare job dependencies before their consumers")
        job = Job(name, function, logical_action_id, tuple(resources), tuple(dependencies), ready)
        self.jobs[name] = job
        self.event(job, "declared", dependencies=list(dependencies), resources=list(resources))
        return job

    def _startable(self, job):
        if any(self.jobs[name].state != "passed" for name in job.dependencies):
            job.wait_reason = "dependencies"
            return False
        if any(resource in self.resource_owners for resource in job.resources):
            job.wait_reason = "resource_occupied"
            return False
        if job.ready is not None and not job.ready():
            job.wait_reason = "measured_interlock"
            return False
        return True

    def abort(self, error):
        """Latch coordinator failures as well as failures inside control atoms."""
        self.failed = error
        self.emergency_stop()
        for job in self.jobs.values():
            if job.state in ("pending", "running"):
                job.state = "cancelled"
                job.end_step = self.runtime.budget.steps
                self.event(job, "cancelled", reason=type(error).__name__)

    def pump(self):
        if greenlet.getcurrent() is not self.owner or self.inside_native_step:
            raise RuntimeError("Only the owner may resume jobs outside native stepping")
        if self.failed:
            raise RuntimeError("Cooperative runtime already failed") from self.failed
        for job in list(self.jobs.values()):
            if job.state == "pending":
                if not self._startable(job):
                    continue
                for resource in job.resources:
                    self.resource_owners[resource] = job.name
                job.fiber = greenlet.greenlet(job.function, parent=self.owner)
                job.fiber.a42_job = job
                job.state = "running"
                job.start_step = self.runtime.budget.steps
                self.event(job, "started")
            if job.state != "running" or job.remaining_steps:
                continue
            try:
                if not job.fiber_started:
                    job.fiber_started = True
                    value = job.fiber.switch()
                else:
                    value = job.fiber.switch(job.rows)
            except BaseException as exc:
                job.state, job.error = "failed", exc
                job.end_step = self.runtime.budget.steps
                self.event(job, "failed", error=type(exc).__name__ + ": " + str(exc))
                self.failed = exc
                self.emergency_stop()
                for other in self.jobs.values():
                    if other is not job and other.state in ("pending", "running"):
                        other.state = "cancelled"
                        self.event(other, "cancelled", reason="peer_failure")
                raise
            if job.fiber.dead:
                job.state, job.result = "passed", value
                job.end_step = self.runtime.budget.steps
                for resource in job.resources:
                    assert self.resource_owners.pop(resource) == job.name
                self.event(job, "passed")
            elif not job.remaining_steps:
                raise RuntimeError("A job yielded outside an explicit physics-step request")

    def _advance_one(self, render=False):
        self.pump()
        self.inside_native_step = True
        try:
            rows = self.original_step(steps=1, render=render)
        except BaseException as exc:
            self.failed = exc
            self.emergency_stop()
            for job in self.jobs.values():
                if job.state in ("pending", "running"):
                    job.state = "cancelled"
                    self.event(job, "cancelled", reason="native_step_failure")
            raise
        finally:
            self.inside_native_step = False
        self.total_native_steps += 1
        self.runtime.report["parallel_motion"]["native_steps"] = self.total_native_steps
        for job in self.jobs.values():
            if job.state == "running" and job.remaining_steps:
                job.remaining_steps -= 1
                job.rows = rows
        self.pump()
        return rows

    def step(self, steps=1, render=False):
        if threading.get_ident() != self.owner_thread:
            raise RuntimeError("Physics requests from a different OS thread are forbidden")
        if self.failed:
            raise RuntimeError(
                "No physics may advance after a cooperative failure"
            ) from self.failed
        if self.inside_native_step or getattr(self.runtime, "_stepping", False):
            raise RuntimeError("A callback attempted nested physics stepping")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
            raise ValueError("A positive integer physics-step request is required")
        current = greenlet.getcurrent()
        if current is self.owner:
            rows = {}
            for _ in range(steps):
                rows = self._advance_one(render)
            return rows
        job = getattr(current, "a42_job", None)
        if job is None or self.jobs.get(job.name) is not job:
            raise RuntimeError("Unknown coroutine attempted to advance physics")
        if render:
            raise RuntimeError("Background jobs must use the shared native recording path")
        job.remaining_steps = steps
        return self.owner.switch()

    def wait(self, job, *, maximum_steps, reason):
        start = self.runtime.budget.steps
        if not reason:
            raise ValueError("Waiting requires an explicit dependency reason")
        current = greenlet.getcurrent()
        if current is self.owner:
            self.pump()
        else:
            own = getattr(current, "a42_job", None)
            if own is None:
                raise RuntimeError("Unknown coroutine attempted a dependency wait")
            if job.state == "pending" and set(own.resources) & set(job.resources):
                raise RuntimeError("Dependency wait holds the required actor resource")
        receipt = self._wait_receipt(reason, start)
        while job.state not in ("passed", "failed", "cancelled"):
            if self.runtime.budget.steps - start >= maximum_steps:
                error = TimeoutError("Dependency deadline: " + reason)
                self.abort(error)
                raise error
            self.step()
        receipt.update(
            end_step=self.runtime.budget.steps, waited_ticks=self.runtime.budget.steps - start
        )
        if job.state != "passed":
            raise RuntimeError("Required job did not pass: " + job.name) from job.error
        return job.result

    def wait_until(self, condition, *, maximum_steps, reason):
        start = self.runtime.budget.steps
        if not reason:
            raise ValueError("Waiting requires an explicit dependency reason")
        receipt = self._wait_receipt(reason, start)
        while not condition():
            if self.runtime.budget.steps - start >= maximum_steps:
                error = TimeoutError("Measured interlock deadline: " + reason)
                self.abort(error)
                raise error
            self.step()
        receipt.update(
            end_step=self.runtime.budget.steps, waited_ticks=self.runtime.budget.steps - start
        )

    def _wait_receipt(self, reason, start):
        job = getattr(greenlet.getcurrent(), "a42_job", None)
        receipt = dict(
            reason=reason,
            start_step=start,
            waiter="foreground" if job is None else job.name,
            concurrent_running_jobs=[
                name for name, j in self.jobs.items() if j.state == "running" and j is not job
            ],
        )
        self.runtime.report["parallel_motion"]["waits"].append(receipt)
        return receipt

    def assert_drained(self):
        unfinished = [name for name, job in self.jobs.items() if job.state != "passed"]
        if unfinished or self.resource_owners:
            raise RuntimeError("Unfinished cooperative jobs: " + repr(unfinished))
