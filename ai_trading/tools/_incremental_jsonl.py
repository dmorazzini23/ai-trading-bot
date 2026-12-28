"""Process-local folds of runtime JSONL artifacts."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from threading import Lock
from typing import BinaryIO, Generic, TypeVar


_Key = TypeVar("_Key")
_Value = TypeVar("_Value")


def _signature(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass(frozen=True)
class _Checkpoint(Generic[_Key, _Value]):
    path: Path
    identity: tuple[int, int]
    offset: int
    checksum: bytes
    fragment_checksum: bytes | None
    complete: dict[_Key, _Value]
    result: dict[_Key, _Value]


class IncrementalJsonlFold(Generic[_Key, _Value]):
    """Cache the latest file's complete-line fold and its latest result.

    Supply a copy function when folding mutates values in the mapping. A byte
    limit caps retained checkpoints while still allowing reads of larger files.
    """

    def __init__(
        self,
        fold_line: Callable[[dict[_Key, _Value], str], None],
        *,
        copy_fold: Callable[[dict[_Key, _Value]], dict[_Key, _Value]] = dict.copy,
        max_checkpoint_bytes: int | None = None,
    ) -> None:
        self._fold_line = fold_line
        self._copy_fold = copy_fold
        self._max_checkpoint_bytes = max_checkpoint_bytes
        self._checkpoint: _Checkpoint[_Key, _Value] | None = None
        self._lock = Lock()

    def read(self, path: Path) -> Mapping[_Key, _Value]:
        """Return a snapshot after checking file identity."""
        path = path.absolute()
        with self._lock:
            for _ in range(3):
                with path.open("rb") as handle:
                    signature = _signature(os.fstat(handle.fileno()))
                    candidate = self._scan(path, handle, signature)
                    if (
                        candidate is not None
                        and signature == _signature(os.fstat(handle.fileno()))
                        and signature == _signature(path.stat())
                    ):
                        if (
                            self._max_checkpoint_bytes is None
                            or signature[2] <= self._max_checkpoint_bytes
                        ):
                            self._checkpoint = candidate
                        else:
                            self._checkpoint = None
                        return candidate.result
        raise OSError(f"Runtime evidence changed while reading {path}")

    def _scan(
        self,
        path: Path,
        handle: BinaryIO,
        signature: tuple[int, int, int, int, int],
    ) -> _Checkpoint[_Key, _Value] | None:
        identity = signature[0], signature[1]
        size = signature[2]
        digest = sha256()
        offset = 0
        complete: dict[_Key, _Value] = {}
        previous = self._checkpoint
        if (
            previous
            and previous.path == path
            and previous.identity == identity
            and previous.offset <= size
        ):
            # Equal metadata can hide an in-place rewrite. Check every cached byte
            # without re-parsing old rows before using the prior fold.
            remaining = previous.offset
            while remaining:
                block = handle.read(min(remaining, 1024 * 1024))
                if not block:
                    return None
                digest.update(block)
                remaining -= len(block)
            if digest.digest() == previous.checksum:
                offset = previous.offset
                if offset == size and previous.fragment_checksum is None:
                    return previous
                complete = previous.complete
            else:
                handle.seek(0)
                digest = sha256()
                previous = None
        else:
            previous = None

        fragment = b""
        while offset < size:
            raw = handle.readline(size - offset)
            if not raw:
                return None
            # Text-mode readers also recognize bare CR and CRLF.
            lines = raw.splitlines(keepends=True) if b"\r" in raw else (raw,)
            for line in lines:
                if line.endswith((b"\n", b"\r")):
                    if previous is not None and complete is previous.complete:
                        complete = self._copy_fold(complete)
                    self._fold_line(complete, line.decode("utf-8"))
                    digest.update(line)
                    offset += len(line)
                else:
                    fragment = line
            if fragment:
                break

        result = complete
        fragment_checksum = None
        if fragment:
            # The former text-mode reader included a final line without a newline.
            # Re-read it on growth, since an append may complete or change that row.
            fragment_checksum = sha256(fragment).digest()
            if (
                previous
                and previous.offset == offset
                and previous.fragment_checksum == fragment_checksum
            ):
                return previous
            result = self._copy_fold(complete)
            self._fold_line(result, fragment.decode("utf-8"))
        return _Checkpoint(path, identity, offset, digest.digest(), fragment_checksum, complete, result)
