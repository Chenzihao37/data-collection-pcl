"""Host prerequisites shared by native startup and lazy physics admission."""

import shutil
from pathlib import Path


def blockers():
    result = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().split(b"\0")
        except OSError:
            continue
        for value in args:
            item = value.decode(errors="replace")
            if (
                item.endswith("/render_full.py")
                or item.endswith("/job.py")
                and "a42_full_export_" in item
            ):
                result.append(dict(pid=int(path.parent.name), reason="existing_video_export"))
                break
            if item.endswith("/native_entry.py") or item.endswith("/bin/run_native.py"):
                result.append(dict(pid=int(path.parent.name), reason="existing_native_workflow"))
                break
            if item.endswith("/workflow_revision/run.py") and b"_worker" in args:
                result.append(
                    dict(pid=int(path.parent.name), reason="queued_native_workflow_has_priority")
                )
                break
    return result


def host_blockers(output, minimum_gib):
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(memory["MemAvailable"].split()[0]) * 1024
    blocked = blockers()
    if available < minimum_gib * 1024**3:
        blocked.append(dict(reason=f"requires_{minimum_gib}GiB_available_memory", available_bytes=available))
    if shutil.disk_usage(output).free < 10 * 1024**3:
        blocked.append(dict(reason="requires_10GiB_disk_space"))
    return blocked
