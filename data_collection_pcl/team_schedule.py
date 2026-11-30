"""Validate a dependency plan and advance its controllers on one physics clock."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    id: str
    action: str
    parameters: dict
    dependencies: tuple[str, ...]
    resources: frozenset[str]


def compile_plan(rows, describe):
    """Derive resource usage on the simulator side, before any action can run."""
    jobs = {}
    for row in rows:
        ident = row["id"]
        if ident in jobs:
            raise ValueError(f"Duplicate step ID {ident}")
        raw = row.get("depends_on", [])
        if len(raw) != len(set(raw)):
            raise ValueError(f"Duplicate dependency on {ident}")
        parameters = {k: v for k, v in row.items() if k not in {"id", "action", "depends_on"}}
        resources = describe(row["action"], parameters)
        jobs[ident] = Job(ident, row["action"], parameters, tuple(raw), frozenset(resources))

    ancestors = {}
    visiting = set()

    def visit(ident):
        if ident in ancestors:
            return ancestors[ident]
        if ident in visiting or ident not in jobs:
            raise ValueError(f"Cyclic or unknown step dependency {ident}")
        visiting.add(ident)
        parents = set(jobs[ident].dependencies)
        parents.update(parent for dep in jobs[ident].dependencies for parent in visit(dep))
        visiting.remove(ident)
        ancestors[ident] = parents
        return parents

    for ident in jobs:
        visit(ident)
    ordered = tuple(jobs[ident] for ident in ancestors)
    for index, a in enumerate(ordered):
        for b in ordered[index + 1:]:
            conflict = a.resources & b.resources
            if conflict and a.id not in ancestors[b.id] and b.id not in ancestors[a.id]:
                raise ValueError(f"Order steps {a.id} and {b.id}; both use {', '.join(sorted(conflict))}")
    return ordered


class PhysicsSchedule:
    """Resume blocking controller code only at explicit physics-step boundaries."""

    def __init__(self, tick):
        self.tick = tick
        self.step = 0
        self.events = []
        self.results = {}
        self.failed_results = {}
        self.owner = None

    def advance(self, count):
        from greenlet import getcurrent

        current = getcurrent()
        if current is self.owner or current.parent is not self.owner or type(count) is not int or count < 1:
            raise RuntimeError("A controller must yield a positive tick count to its scheduler")
        self.owner.switch(count)

    def run(self, plan, execute, *, limit):
        from greenlet import getcurrent, greenlet

        self.owner = getcurrent()
        pending, running, completed = list(plan), {}, self.results
        try:
            while pending or running:
                for job in pending[:]:
                    if all(dependency in completed for dependency in job.dependencies):
                        pending.remove(job)
                        running[job.id] = (greenlet(lambda job=job: execute(job), parent=self.owner), self.step)
                        self.events.append({"id": job.id, "event": "started", "physics_step": self.step})
                for ident, (fiber, ready_at) in tuple(running.items()):
                    if ready_at > self.step:
                        continue
                    try:
                        value = fiber.switch()
                    except Exception:
                        self.events.append({"id": ident, "event": "failed", "physics_step": self.step})
                        raise
                    if fiber.dead:
                        running.pop(ident)
                        if not value.get("passed"):
                            self.failed_results[ident] = value
                            self.events.append({"id": ident, "event": "failed", "physics_step": self.step})
                            raise RuntimeError(f"Step {ident} did not pass its measured gate")
                        completed[ident] = value
                        self.events.append({"id": ident, "event": "succeeded", "physics_step": self.step})
                    elif type(value) is int and value > 0:
                        running[ident] = (fiber, self.step + value)
                    else:
                        raise RuntimeError(f"Step {ident} yielded outside the physics clock")
                if running:
                    if self.step >= limit:
                        raise TimeoutError("Team physics step limit")
                    self.tick()
                    self.step += 1
                elif pending and not any(all(dep in completed for dep in job.dependencies) for job in pending):
                    raise RuntimeError("Team scheduler has no runnable step")
            return completed
        except BaseException:
            for fiber, _ in running.values():
                if not fiber.dead:
                    fiber.throw()
            raise
        finally:
            self.owner = None
