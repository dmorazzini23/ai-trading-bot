"""Diagnostic timing only. No trading inputs or broker results are cached here."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import time


_stages: ContextVar[tuple[str, dict[str, float]] | None] = ContextVar(
    "paper_pretrade_stages", default=None,
)


@contextmanager
def recording(prefix: str, stages: dict[str, float] | None) -> Iterator[None]:
    token = _stages.set((prefix, stages) if stages is not None else None)
    try:
        yield
    finally:
        _stages.reset(token)


@contextmanager
def measure(name: str) -> Iterator[None]:
    target = _stages.get()
    if target is None:
        yield
        return
    prefix, stages = target
    key = f"{prefix}_{name}"
    start = time.perf_counter()
    try:
        yield
    finally:
        stages[key] = stages.get(key, 0.0) + (time.perf_counter() - start) * 1000


def host_sample(proc: Path = Path("/proc")) -> dict[str, float]:
    """Read Linux aggregate stall counters and available memory at cycle end."""
    sample = {"monotonic_s": time.monotonic(), "process_cpu_s": time.process_time()}
    for resource in ("cpu", "memory", "io"):
        try:
            with (proc / "pressure" / resource).open(encoding="ascii") as stream:
                fields = stream.readline().split()
            if fields and fields[0] == "some":
                for field in fields:
                    if field.startswith("total="):
                        count = int(field[6:])
                        if count >= 0:
                            sample[f"{resource}_stall_us"] = float(count)
        except (OSError, ValueError, OverflowError):
            continue
    try:
        with (proc / "meminfo").open(encoding="ascii") as stream:
            for line in stream:
                match line.split():
                    case ["MemAvailable:", value, "kB"] if int(value) >= 0:
                        sample["available_kib"] = float(int(value))
                        break
    except (OSError, ValueError, OverflowError):
        pass
    return sample


def host_delta(previous: dict[str, float], current: dict[str, float]) -> dict[str, float]:
    result = {k: v for k, v in current.items() if k == "available_kib"}
    elapsed = current["monotonic_s"] - previous.get("monotonic_s", current["monotonic_s"])
    if elapsed > 0:
        result["interval_s"] = elapsed
        for key in ("cpu_stall_us", "memory_stall_us", "io_stall_us", "process_cpu_s"):
            if key in previous and key in current and current[key] >= previous[key]:
                result[key] = current[key] - previous[key]
    return result
