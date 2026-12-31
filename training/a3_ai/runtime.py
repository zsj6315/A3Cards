"""Runtime helpers for training runs: GPU memory probes and a run lock.

Windows reports per-process GPU memory through a driver API that overflows for
large values, so the numbers printed by PyTorch error messages can be
meaningless. The probes here rely on ``torch.cuda.mem_get_info`` and
``torch.cuda.memory_allocated`` instead, which report the values the current
process actually owns.
"""

from __future__ import annotations

import atexit
import json
import os
import time
from pathlib import Path
from typing import Any

import torch


def cuda_memory_mb() -> dict[str, float] | None:
    """Return GPU memory statistics in MiB, or ``None`` without CUDA."""

    if not torch.cuda.is_available():
        return None
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
    except Exception:  # noqa: BLE001 - probing must never break training
        free_bytes = total_bytes = 0
    return {
        "free_mb": free_bytes / (1024 * 1024),
        "total_mb": total_bytes / (1024 * 1024),
        "allocated_mb": torch.cuda.memory_allocated() / (1024 * 1024),
        "reserved_mb": torch.cuda.memory_reserved() / (1024 * 1024),
        "max_allocated_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
    }


def format_memory(memory: dict[str, float] | None) -> str:
    if memory is None:
        return "cuda=n/a"
    return (
        f"cuda_free={memory['free_mb']:.0f}MB "
        f"cuda_alloc={memory['allocated_mb']:.0f}MB "
        f"cuda_reserved={memory['reserved_mb']:.0f}MB "
        f"cuda_peak={memory['max_allocated_mb']:.0f}MB"
    )


def process_alive(pid: int) -> bool:
    """Return ``True`` when a process with ``pid`` is still running."""

    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(
            process_query_limited_information,
            False,
            pid,
        )
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class RunLock:
    """Single-instance lock for a training checkpoint directory.

    A stale lock file whose owner process is gone is taken over; a lock held
    by a live process blocks the new run with an actionable message.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._owned = False

    def acquire(self, *, run_name: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            owner = self._read_owner()
            if owner is not None and process_alive(int(owner.get("pid", -1))):
                raise RuntimeError(
                    f"another training run holds {self.path} "
                    f"(pid={owner.get('pid')}, run={owner.get('run_name')}, "
                    f"started_at={owner.get('started_at')}); "
                    "stop it or delete the lock file if it is stale"
                )
            self.path.unlink(missing_ok=True)
        payload = {
            "pid": os.getpid(),
            "run_name": run_name,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._owned = True
        atexit.register(self.release)

    def release(self) -> None:
        if not self._owned:
            return
        owner = self._read_owner()
        if owner is not None and int(owner.get("pid", -1)) != os.getpid():
            return
        self.path.unlink(missing_ok=True)
        self._owned = False
        try:
            atexit.unregister(self.release)
        except Exception:  # noqa: BLE001 - unregister is best effort
            pass

    def _read_owner(self) -> dict[str, Any] | None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        return payload
