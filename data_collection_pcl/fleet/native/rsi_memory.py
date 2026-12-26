"""Durable execution receipts and agent-authored lessons shared between episodes."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

JSON = dict[str, Any]
TRAY_CLASS = "optical_breadboard_tray"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(data: JSON) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(tmp, path)
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            tmp.unlink(missing_ok=True)


class ExperienceMemory:
    schema = "a42.rsi-experience-memory.v1"

    def __init__(self, path: Path):
        self.path = path
        self.execution_records: list[JSON] = []
        self.learned_lessons: list[JSON] = []
        self.file_sha256: str | None = None

    @classmethod
    def load_or_create(cls, path: str | Path) -> ExperienceMemory:
        memory = cls(Path(path))
        memory.path.parent.mkdir(parents=True, exist_ok=True)
        if not memory.path.exists():
            memory.save()
            return memory
        raw = memory.path.read_bytes()
        data = json.loads(raw)
        if data.pop("checksum_sha256", None) != sha256(encode(data)):
            raise ValueError("Experience memory checksum mismatch")
        if data["schema"] != cls.schema or not all(isinstance(data[k], list)
                for k in ("execution_records", "learned_lessons")):
            raise ValueError("Unsupported experience memory format")
        memory.execution_records = data["execution_records"]
        memory.learned_lessons = data["learned_lessons"]
        memory.file_sha256 = sha256(raw)
        return memory

    def save(self) -> str:
        data = dict(schema=self.schema, execution_records=self.execution_records,
                    learned_lessons=self.learned_lessons)
        data["checksum_sha256"] = sha256(encode(data))
        raw = encode(data) + b"\n"
        # A second writer must reload before committing observations to this history.
        with self.path.with_name(self.path.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            previous = sha256(self.path.read_bytes()) if self.path.exists() else None
            if previous != self.file_sha256:
                raise RuntimeError("Experience memory changed concurrently")
            atomic_write(self.path, raw)
            self.file_sha256 = sha256(raw)
        return self.file_sha256

    def _append(self, rows: list[JSON], row: JSON) -> JSON:
        rows.append(row)
        try:
            self.save()
        except Exception:
            rows.pop()
            raise
        return row

    def record_execution(self, *, episode_id: str, step_index: int, task_id: str, skill: str,
                         agent_id: str, target_object: str, status: str, measured_feedback: JSON,
                         failure_code: str | None = None, failure_summary: str | None = None,
                         provider: str | None = None) -> JSON:
        if status not in ("passed", "failed") or (status == "failed") != bool(failure_code):
            raise ValueError("Execution status and failure code disagree")
        return self._append(self.execution_records, dict(
            episode_id=episode_id, step_index=step_index, task_id=task_id, skill=skill,
            agent_id=agent_id, target_object=target_object, status=status, failure_code=failure_code,
            failure_summary=failure_summary, measured_feedback=measured_feedback,
            provider=provider, timestamp_utc=utc_now()))

    def add_lesson(self, *, episode_id: str, source_task_id: str, agent_id: str, target_object: str,
                   conclusion: str, recommended_agent: str, provider: str | None = None, operation: str | None = None) -> JSON:
        return self._append(self.learned_lessons, dict(
            lesson_id=uuid4().hex, episode_id=episode_id, source_task_id=source_task_id,
            agent_id=agent_id, target_object=target_object, conclusion=conclusion, operation=operation,
            recommended_agent=recommended_agent, provider=provider, created_at=utc_now()))

    def to_prompt_payload(self) -> JSON:
        # Alignment, retreat and review successes are not successful lifts.
        outcomes: Counter = Counter()
        for row in self.execution_records:
            feedback = row["measured_feedback"]
            if (not feedback.get("operation") and row["task_id"]=="inspect"
                    and row["skill"]=="Aliengo: Manhattan inspection route"):
                outcomes[(row["agent_id"],"corridor_inspection","inbound_corridor",row["status"])] += 1
            if feedback.get("operation") and feedback.get("object_class"):
                outcomes[(row["agent_id"], feedback["operation"], feedback["object_class"], row["status"])] += 1
        return dict(schema=self.schema, record_count=len(self.execution_records),
                    operation_outcomes=[dict(agent_id=agent, operation=op, object_class=cls, status=status, count=n)
                                        for (agent,op,cls,status),n in sorted(outcomes.items())],
                    grasp_outcomes=[dict(agent_id=agent, object_class=cls, status=status, count=n)
                                    for (agent,op,cls,status),n in sorted(outcomes.items()) if op == "tray_grasp"],
                    recent_records=self.execution_records[-3:], learned_lessons=self.learned_lessons.copy())
