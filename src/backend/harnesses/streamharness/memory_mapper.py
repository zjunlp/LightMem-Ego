from __future__ import annotations

from streamharness import MemoryRecord as RuntimeMemoryRecord, TaskItem as RuntimeTaskItem
from contracts.memory import MemoryRecord as AppMemoryRecord
from contracts.tasks import TaskRecord as AppTaskRecord


def map_memory_record(rec: RuntimeMemoryRecord) -> AppMemoryRecord:
    return AppMemoryRecord(
        memory_id=rec.memory_id,
        session_id=rec.session_id,
        tier=rec.tier,
        content=rec.content,
        timestamp_ns=rec.timestamp_ns,
        stream_id=rec.stream_id,
        payload_ref=rec.payload_ref,
        version=rec.version,
        editable=True,
        metadata=dict(rec.metadata),
    )


def map_task_record(task: RuntimeTaskItem) -> AppTaskRecord:
    return AppTaskRecord(
        task_id=task.task_id,
        session_id=task.session_id,
        title=task.title,
        instruction=task.instruction,
        trigger_keywords=list(task.trigger_keywords),
        status=task.status,
        created_at_ns=task.created_at_ns,
        updated_at_ns=task.updated_at_ns,
        expires_at_ns=task.expires_at_ns,
        trigger_count=task.trigger_count,
        last_triggered_ns=task.last_triggered_ns,
        metadata=dict(task.metadata),
    )
