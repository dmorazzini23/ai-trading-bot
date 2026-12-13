"""Exploration lane tool: run one job under ``bwrap`` with no network and a read-only view of one extract.

Built on the owner's word of 2026-12-13 for the activation condition "exploration jobs run in a no-network
sandbox that sees only the extract" (``config/research_reset.json``, ``research_process.exploration``). The lane
stays not active; this module grants nothing and is not read by the running bot.

One run is one ``bwrap`` launch (``run_in_sandbox``):

1. Host checks before anything runs (``prepare_config``, ``check_host``): the extract is a subdirectory of the
   extracts root and the job directory a subdirectory of the jobs root (explicit parameters; the CLI always uses
   the production roots and the repository venv), the output directory is empty and writable, the self-test record
   path is outside it, no bound directory can expose the home directory or the repository root, ``/usr`` is merged,
   ``bwrap`` is at a fixed path with ``--disable-userns``, and the self-test interpreter ``/usr/bin/python3`` is a
   root-owned file the caller cannot write. Failures raise ``SandboxConfigError`` or ``SandboxUnavailableError``.
2. The job directory is copied into memory (regular files only, size-capped; a symlink, socket, FIFO, device node or
   dotfile is refused) and handed to ``bwrap`` as sealed memory files written into the sandbox's read-only root.
   The venv, the package, the extract and the output are opened once with ``O_PATH|O_NOFOLLOW`` and bound by file
   descriptor, so a later rename or symlink swap of those paths cannot change what the sandbox sees.
3. Inside that launch, a prelude run by the system interpreter (``-I -S``: no site, no ``.pth`` files, stdlib only)
   probes the sandbox and sends the record to the parent over a pipe. The parent checks it, writes it next to the
   output directory (outside anything the job can write) and logs it (``EXPLORATION_SANDBOX_SELFTEST``), and only
   then tells the prelude to close every inherited descriptor and ``exec`` the job in the same sandbox instance.
   Any failed or missing probe raises ``SandboxPreflightError``; the job is never started.

The job's standard input is ``/dev/null``; its standard output and error go to ``job.stdout`` and ``job.stderr``
in the output directory. There is no fallback isolation mechanism: if ``bwrap`` or a probe fails, nothing runs.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import pwd
import re
import select
import signal
import stat
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_trading.logging import get_logger
from ai_trading.runtime.atomic_io import atomic_write_text
from ai_trading.tools.exploration_settings import ExplorationSettings, ExplorationSettingsError, load_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_VENV = REPO_ROOT / "venv"

# Every host path (extracts root, jobs root, raw-data root, licensed-data folders, the agent's configuration folder
# and home) comes from the root-owned settings file (``exploration_settings``); none is compiled in here.

DEFAULT_BWRAP = Path("/usr/bin/bwrap")
MIN_BWRAP_VERSION = (0, 8, 0)  # first release with --disable-userns
SYSTEM_PYTHON = Path("/usr/bin/python3")
MERGED_USR_LINKS: tuple[tuple[str, str], ...] = (
    ("/bin", "usr/bin"),
    ("/sbin", "usr/sbin"),
    ("/lib", "usr/lib"),
    ("/lib64", "usr/lib64"),
)

SANDBOX_VENV = "/opt/exploration/venv"
SANDBOX_CODE_ROOT = "/opt/exploration/code"
SANDBOX_PACKAGE = f"{SANDBOX_CODE_ROOT}/ai_trading"
SANDBOX_JOB = "/opt/exploration/job"
SANDBOX_EXTRACT = "/data/extract"
SANDBOX_OUTPUT = "/data/output"
SANDBOX_DATA_DIR = "/tmp/ai-trading-data"
SANDBOX_HOSTNAME = "exploration"

JOB_STDOUT_NAME = "job.stdout"
JOB_STDERR_NAME = "job.stderr"
RECORD_SUFFIX = ".sandbox_selftest.json"

MAX_JOB_FILES = 500
MAX_JOB_TOTAL_BYTES = 4 * 1024 * 1024  # the ceiling on all data a job can carry in
MAX_CODE_FILE_BYTES = 256 * 1024
MAX_OTHER_FILE_BYTES = 64 * 1024
CODE_SUFFIXES = frozenset({".py"})
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$")

ABSENT_SYSTEM_PATHS: tuple[str, ...] = ("/home", "/root", "/srv", "/etc", "/run", "/var", "/mnt", "/media", "/sys")
DEV_MOUNTS: tuple[str, ...] = (
    "/dev/null",
    "/dev/zero",
    "/dev/full",
    "/dev/random",
    "/dev/urandom",
    "/dev/tty",
    "/dev/pts",
)
BWRAP_SET_ENV_NAMES: tuple[str, ...] = ("PWD",)

SELFTEST_SCHEMA = "exploration_sandbox_selftest/2"
SELFTEST_TIMEOUT_SECONDS = 120.0
PRELUDE_REFUSED_EXIT = 125  # the prelude's own exit code; the parent learns of a refusal from the "R" byte
ACK_TIMEOUT_SECONDS = 30.0
STOP_WAIT_SECONDS = 30.0
EXPECTED_CHECKS: tuple[str, ...] = (
    "prelude_isolated",
    "no_extra_inherited_fds",
    "network_interfaces_loopback_only",
    "ipv4_route_absent",
    "ipv6_route_absent",
    "tcp_connect_fails",
    "forbidden_paths_absent",
    "mount_table_exact",
    "extract_readable",
    "extract_not_writable",
    "output_holds_only_job_logs",
    "output_writable",
    "environment_allowlisted",
    "capabilities_empty",
    "no_new_privileges",
    "no_controlling_terminal",
    "pid_namespace_private",
    "bound_trees_clean",
    "job_files_match",
)

_LOG = get_logger(__name__)


class ExplorationSandboxError(RuntimeError):
    """Base class: the sandbox refused to run or could not prove its isolation."""


class SandboxUnavailableError(ExplorationSandboxError):
    """``bwrap`` or the self-test interpreter is missing, too old or unsafe, or the host layout is unexpected."""


class SandboxConfigError(ExplorationSandboxError):
    """A path or job file breaks a rule (outside its root, overlapping data, not empty, wrong file type...)."""


class SandboxPreflightError(ExplorationSandboxError):
    """The self-test did not run, did not parse or did not pass; the job was not started."""


class SandboxExecutionUncertainError(ExplorationSandboxError):
    """The job was released ("go" sent) and may have run, but the run could not be confirmed or finalised.

    Such a run must be counted as a consumed look by any ledger and must not be retried automatically.
    """


class SandboxJobError(ExplorationSandboxError):
    """The sandbox could not be started or the job exceeded its timeout (the sandbox is killed with it)."""


@dataclass(frozen=True)
class SandboxConfig:
    """Resolved host paths of one sandbox; build it with ``prepare_config`` so every rule is checked."""

    extract_dir: Path
    output_dir: Path
    record_path: Path
    venv_dir: Path
    settings: ExplorationSettings
    package_dir: Path | None = None
    job_dir: Path | None = None
    bwrap_path: Path = DEFAULT_BWRAP
    extra_forbidden: tuple[Path, ...] = ()


@dataclass(frozen=True)
class JobFile:
    relative: str
    data: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


@dataclass(frozen=True)
class SandboxFds:
    """Descriptor numbers the launch uses (bind sources, sealed job files, prelude pipes)."""

    venv: int
    extract: int
    output: int
    package: int | None = None
    job_files: tuple[tuple[str, int], ...] = ()
    params: int = -1
    record: int = -1
    go: int = -1


@dataclass(frozen=True)
class SandboxRunResult:
    returncode: int
    selftest: dict[str, Any]
    record_path: Path
    stdout_path: Path
    stderr_path: Path
    argv_prefix: tuple[str, ...] = field(default=())
    terminal: dict[str, Any] = field(default_factory=dict)
    terminal_record_path: Path | None = None
    started: bool | None = False  # True, False, or None (unknown); never turned from False into True

    @property
    def look_consumed(self) -> bool:
        if self.terminal.get("selftest_only") is True:
            return False
        return not _confirmed_exec_failure(self)

    @property
    def accepted(self) -> bool:
        """Re-reads and validates the durable terminal record; see ``verified_acceptance``."""

        return verified_acceptance(self)


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate terminal field")
    return fields


def _terminal_matches(result: SandboxRunResult, accounting: dict[str, Any]) -> bool:
    """Require exact JSON types and agreement between the durable record, outcome and accounting."""
    path = result.terminal_record_path
    if path is None or type(result.returncode) is not int:
        return False
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > 1024 * 1024:
                return False
            data = os.read(fd, 1024 * 1024 + 1)
            if len(data) != info.st_size:
                return False
        finally:
            os.close(fd)
        stored = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)
        if not isinstance(stored, dict) or stored.get("selftest_only") is not None:
            return False
        # Python dictionary equality conflates false with 0 and true with 1.
        expected = {**result.terminal, "state": "final", "started": result.started,
                    "exit_code": result.returncode, **accounting}
        return (
            json.dumps(stored, sort_keys=True, allow_nan=False)
            == json.dumps(result.terminal, sort_keys=True, allow_nan=False)
            == json.dumps(expected, sort_keys=True, allow_nan=False)
        )
    except (OSError, TypeError, ValueError, RecursionError):
        return False


def verified_acceptance(result: SandboxRunResult) -> bool:
    """A successful job needs corroborating evidence on disk."""
    return (
        result.returncode == 0 and result.started is True and "exec_error" not in result.terminal
        and _terminal_matches(result, look_accounting("final", True))
    )


def _confirmed_exec_failure(result: SandboxRunResult) -> bool:
    error = result.terminal.get("exec_error")
    return (
        result.started is False and result.returncode == 127
        and isinstance(error, str) and bool(error.strip())
        and _terminal_matches(result, look_accounting("final", False, error, False))
        and _only_empty_logs(result.stdout_path.parent, result.terminal.get("output_identity"))
    )


# --- argument construction (pure) ------------------------------------------------------------------------------


def sandbox_environment(config: SandboxConfig) -> dict[str, str]:
    """The complete environment of the sandboxed process (bwrap adds only ``PWD``)."""

    env = {
        "PATH": f"{SANDBOX_VENV}/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "HOME": "/tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
        "AI_TRADING_DATA_DIR": SANDBOX_DATA_DIR,
        "EXPLORATION_EXTRACT_DIR": SANDBOX_EXTRACT,
        "EXPLORATION_OUTPUT_DIR": SANDBOX_OUTPUT,
    }
    if config.package_dir is not None:
        env["PYTHONPATH"] = SANDBOX_CODE_ROOT
    return env


def allowed_environment_names(config: SandboxConfig) -> tuple[str, ...]:
    return tuple(sorted({*sandbox_environment(config), *BWRAP_SET_ENV_NAMES}))


def _job_dirs(job_files: Sequence[tuple[str, int]]) -> list[str]:
    dirs: set[str] = set()
    for relative, _fd in job_files:
        parts = relative.split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            dirs.add("/".join(parts[:depth]))
    return sorted(dirs, key=lambda item: (item.count("/"), item))


def build_bwrap_argv(config: SandboxConfig, fds: SandboxFds) -> list[str]:
    """The ``bwrap`` argument list, ending with ``--``; the prelude command follows it."""

    argv = [
        str(config.bwrap_path),
        "--unshare-user",
        "--unshare-ipc",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-uts",
        "--unshare-cgroup",
        "--disable-userns",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
    ]
    for name, value in sandbox_environment(config).items():
        argv += ["--setenv", name, value]
    argv += ["--hostname", SANDBOX_HOSTNAME, "--ro-bind", "/usr", "/usr"]
    for link, target in MERGED_USR_LINKS:
        argv += ["--symlink", target, link]
    argv += [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        SANDBOX_DATA_DIR,
        "--ro-bind-fd",
        str(fds.venv),
        SANDBOX_VENV,
    ]
    if config.package_dir is not None:
        if fds.package is None:
            raise SandboxConfigError("package directory has no descriptor")
        argv += ["--ro-bind-fd", str(fds.package), SANDBOX_PACKAGE]
    if config.job_dir is not None:
        argv += ["--dir", SANDBOX_JOB]
        for directory in _job_dirs(fds.job_files):
            argv += ["--dir", f"{SANDBOX_JOB}/{directory}"]
        for relative, fd in fds.job_files:
            argv += ["--perms", "0444", "--file", str(fd), f"{SANDBOX_JOB}/{relative}"]
    argv += [
        "--ro-bind-fd",
        str(fds.extract),
        SANDBOX_EXTRACT,
        "--bind-fd",
        str(fds.output),
        SANDBOX_OUTPUT,
        "--chdir",
        "/tmp",
        "--remount-ro",
        "/",
        "--",
    ]
    return argv


def prelude_command(fds: SandboxFds, command: Sequence[str] | None) -> list[str]:
    """The prelude (system interpreter, isolated, no site) and, after ``--``, the job it may exec."""

    base = [str(SYSTEM_PYTHON), "-I", "-S", "-c", PRELUDE_SOURCE, str(fds.params), str(fds.record), str(fds.go)]
    return base + (["--", *command] if command is not None else [])


def expected_mounts(config: SandboxConfig) -> dict[str, str]:
    """Every mount point the sandbox must have, with ``ro``/``rw`` (``any`` for bwrap's own device mounts)."""

    mounts = {
        "/": "ro",
        "/usr": "ro",
        "/proc": "rw",
        "/dev": "rw",
        "/tmp": "rw",
        SANDBOX_VENV: "ro",
        SANDBOX_EXTRACT: "ro",
        SANDBOX_OUTPUT: "rw",
    }
    mounts.update({point: "any" for point in DEV_MOUNTS})
    if config.package_dir is not None:
        mounts[SANDBOX_PACKAGE] = "ro"
    return mounts


def absent_paths(config: SandboxConfig) -> list[str]:
    """Paths the self-test requires not to exist inside: data paths, system dirs and every bind's host path."""

    settings = config.settings
    paths = [str(path) for path in (*settings.forbidden_paths(), *config.extra_forbidden)]
    paths += [str(path) for path in (settings.agent_home, settings.extracts_root, settings.jobs_root)]
    paths += list(ABSENT_SYSTEM_PATHS)
    host_paths = [config.extract_dir, config.output_dir, config.venv_dir, REPO_ROOT, config.record_path]
    host_paths += [path for path in (config.package_dir, config.job_dir) if path is not None]
    paths += [str(path) for path in host_paths]
    return sorted(set(paths))


def prelude_params(config: SandboxConfig, job_files: Sequence[JobFile]) -> dict[str, Any]:
    """What the prelude checks; sent over a pipe, so no host path appears in any command line."""

    scan = [SANDBOX_VENV, SANDBOX_EXTRACT] + ([SANDBOX_PACKAGE] if config.package_dir is not None else [])
    return {
        "absent_paths": absent_paths(config),
        "allowed_env_names": list(allowed_environment_names(config)),
        "expected_mounts": expected_mounts(config),
        "extract_dir": SANDBOX_EXTRACT,
        "output_dir": SANDBOX_OUTPUT,
        "output_expected_entries": [JOB_STDOUT_NAME, JOB_STDERR_NAME],
        "scan_trees": scan,
        "job_dir": SANDBOX_JOB if config.job_dir is not None else None,
        "job_files": {item.relative: item.sha256 for item in job_files},
        "tcp_probe": True,
    }


# --- host checks -----------------------------------------------------------------------------------------------


def _is_within(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def _overlaps(first: Path, second: Path) -> bool:
    return _is_within(first, second) or _is_within(second, first)


def _resolve_dir(path: Path, role: str) -> Path:
    if not path.is_absolute():
        raise SandboxConfigError(f"{role} must be an absolute path")
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:  # missing, not a directory, no permission, symlink loop
        raise SandboxConfigError(f"{role} does not resolve to an existing path") from exc
    if not resolved.is_dir():
        raise SandboxConfigError(f"{role} is not a directory")
    return resolved


def _home_dir() -> Path:
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def _strict_child(path: Path, root: Path, role: str) -> None:
    if path == root or not path.is_relative_to(root):
        raise SandboxConfigError(f"{role} is not a subdirectory of its allowed root")


def _check_venv(venv: Path) -> None:
    if not (venv / "pyvenv.cfg").is_file():
        raise SandboxConfigError("venv directory has no pyvenv.cfg")
    try:
        interpreter = (venv / "bin" / "python").resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise SandboxConfigError("venv has no bin/python") from exc
    if not interpreter.is_relative_to("/usr/bin"):
        raise SandboxConfigError("venv interpreter is not a system interpreter under /usr/bin")


def _prepare_config(
    *,
    settings: ExplorationSettings,
    extract_dir: Path,
    output_dir: Path,
    venv_dir: Path = REPO_VENV,
    package_dir: Path | None = None,
    job_dir: Path | None = None,
    record_path: Path | None = None,
    bwrap_path: Path = DEFAULT_BWRAP,
    extra_forbidden: Sequence[Path] = (),
) -> SandboxConfig:
    """Check every path rule and return the resolved configuration; raises ``SandboxConfigError``."""

    forbidden = tuple(Path(os.path.normpath(path)) for path in (*settings.forbidden_paths(), *extra_forbidden))
    protected = (_home_dir(), settings.agent_home, REPO_ROOT)
    root = _resolve_dir(settings.extracts_root, "extracts root")
    for path in forbidden:
        if _overlaps(root, path):
            raise SandboxConfigError("extracts root overlaps a forbidden path")
    extract = _resolve_dir(extract_dir, "extract directory")
    _strict_child(extract, root, "extract directory")

    output = _resolve_dir(output_dir, "output directory")
    try:
        with os.scandir(output) as entries:
            not_empty = any(True for _ in entries)
    except OSError as exc:
        raise SandboxConfigError("output directory cannot be listed") from exc
    if not_empty:
        raise SandboxConfigError("output directory must be empty")
    if not os.access(output, os.W_OK | os.X_OK):
        raise SandboxConfigError("output directory is not writable")
    record = record_path if record_path is not None else output.parent / f"{output.name}{RECORD_SUFFIX}"
    if not record.is_absolute() or record.exists() or record.is_symlink():
        raise SandboxConfigError("self-test record path must be absolute and must not exist")
    terminal = terminal_record_path(record)
    if terminal.exists() or terminal.is_symlink():
        raise SandboxConfigError("terminal record path must not exist")
    record_parent = _resolve_dir(record.parent, "record directory")
    record = record_parent / record.name
    if _is_within(record, output) or not os.access(record_parent, os.W_OK | os.X_OK):
        raise SandboxConfigError("self-test record must be outside the output directory, in a writable directory")

    venv = _resolve_dir(venv_dir, "venv directory")
    _check_venv(venv)
    code_dirs: list[tuple[str, Path]] = [("venv directory", venv)]
    package = _resolve_dir(package_dir, "package directory") if package_dir is not None else None
    if package is not None:
        if (package / ".env").exists():
            raise SandboxConfigError("package directory holds a .env file")
        code_dirs.append(("package directory", package))
    job = None
    if job_dir is not None:
        jobs = _resolve_dir(settings.jobs_root, "jobs root")
        job = _resolve_dir(job_dir, "job directory")
        _strict_child(job, jobs, "job directory")
        code_dirs.append(("jobs root", jobs))
    for role, path in code_dirs:
        for guarded in protected:
            if _is_within(guarded, path):
                raise SandboxConfigError(f"{role} would expose the home directory or the repository root")
        for data_path in (*forbidden, root):
            if _overlaps(path, data_path):
                raise SandboxConfigError(f"{role} overlaps a data path")
        if _overlaps(path, output) or _is_within(record, path):
            raise SandboxConfigError(f"{role} overlaps the output directory or the record")
    for data_path in (*forbidden, root):
        if _overlaps(output, data_path) or _is_within(record, data_path):
            raise SandboxConfigError("output directory or record overlaps a data path")

    return SandboxConfig(
        extract_dir=extract,
        output_dir=output,
        record_path=record,
        venv_dir=venv,
        settings=settings,
        package_dir=package,
        job_dir=job,
        bwrap_path=bwrap_path,
        extra_forbidden=tuple(Path(os.path.normpath(path)) for path in extra_forbidden),
    )


def prepare_config(
    *,
    settings: ExplorationSettings,
    extract_dir: Path,
    output_dir: Path,
    venv_dir: Path = REPO_VENV,
    package_dir: Path | None = None,
    job_dir: Path | None = None,
    record_path: Path | None = None,
    bwrap_path: Path = DEFAULT_BWRAP,
    extra_forbidden: Sequence[Path] = (),
) -> SandboxConfig:
    """Check every path rule and return the resolved configuration; raises ``SandboxConfigError`` only.

    The extracts root, jobs root and forbidden paths come from ``settings`` (the CLI always loads the root-owned
    settings file; tests pass a synthetic settings object). ``venv_dir`` defaults to the checkout's ``venv``. Forbidden
    paths are compared as written, never opened or resolved. The record defaults to
    ``<output>.sandbox_selftest.json`` beside the output directory.
    """

    try:
        return _prepare_config(
            settings=settings,
            extract_dir=extract_dir,
            output_dir=output_dir,
            venv_dir=venv_dir,
            package_dir=package_dir,
            job_dir=job_dir,
            record_path=record_path,
            bwrap_path=bwrap_path,
            extra_forbidden=extra_forbidden,
        )
    except (OSError, KeyError) as exc:  # a permission error on a check, or no passwd entry for the caller
        raise SandboxConfigError(f"path checks could not be completed ({type(exc).__name__})") from exc


_VERSION_RE = re.compile(r"^bubblewrap (\d+)\.(\d+)\.(\d+)\s*$")


def _root_owned_unwritable(path: Path) -> bool:
    info = path.stat()
    return info.st_uid == 0 and not info.st_mode & (stat.S_IWGRP | stat.S_IWOTH) and not os.access(path, os.W_OK)


def check_system_python(interpreter: Path = SYSTEM_PYTHON) -> Path:
    """The prelude interpreter and its standard library must be root-owned and not writable by the caller."""

    try:
        real = interpreter.resolve(strict=True)
        stdlib = Path("/usr/lib") / real.name
        safe = all(_root_owned_unwritable(path) for path in (real, real.parent, stdlib, stdlib / "os.py"))
    except (OSError, RuntimeError) as exc:
        raise SandboxUnavailableError("system interpreter or its standard library is missing") from exc
    if not real.is_relative_to("/usr/bin") or not safe:
        raise SandboxUnavailableError("system interpreter is not a root-owned file the caller cannot write")
    return real


def check_host(bwrap_path: Path = DEFAULT_BWRAP) -> tuple[int, int, int]:
    """Refuse unless ``bwrap`` is executable and recent enough, ``/usr`` is merged and the interpreter is safe."""

    if not bwrap_path.is_file() or not os.access(bwrap_path, os.X_OK):
        raise SandboxUnavailableError(f"bwrap not found or not executable at {bwrap_path}")
    for link, target in MERGED_USR_LINKS:
        try:
            merged = Path(link).is_symlink() and os.readlink(link) == target
        except OSError:
            merged = False
        if not merged:
            raise SandboxUnavailableError(f"host layout is not merged /usr ({link} -> {target} expected)")
    check_system_python(SYSTEM_PYTHON)
    try:
        completed = subprocess.run(
            [str(bwrap_path), "--version"], env={}, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxUnavailableError(f"bwrap --version failed ({type(exc).__name__})") from exc
    match = _VERSION_RE.match(completed.stdout.strip())
    if completed.returncode != 0 or match is None:
        raise SandboxUnavailableError("bwrap --version gave no recognisable version")
    version = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if version < MIN_BWRAP_VERSION:
        raise SandboxUnavailableError(f"bwrap {version} is older than {MIN_BWRAP_VERSION}")
    return version


# --- job snapshot and descriptors ------------------------------------------------------------------------------


def _open_dir_fd(path: Path, role: str) -> int:
    """Open ``path`` once (no symlink in the last component) and check it still is the validated directory."""

    try:
        fd = os.open(path, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise SandboxConfigError(f"{role} could not be opened") from exc
    if os.readlink(f"/proc/self/fd/{fd}") != str(path):
        os.close(fd)
        raise SandboxConfigError(f"{role} changed after it was checked")
    return fd


def snapshot_job_dir(job_dir: Path) -> list[JobFile]:
    """Read the job directory into memory: regular files only, safe names, no dotfiles, size-capped."""

    top = _open_dir_fd(job_dir, "job directory")
    files: list[JobFile] = []
    total = 0
    skipped_bytecode = 0

    def walk_error(exc: OSError) -> None:
        raise exc  # an unreadable subdirectory must refuse the snapshot, never be skipped

    try:
        for dirpath, dirnames, filenames, dirfd in os.fwalk(
            ".", dir_fd=top, follow_symlinks=False, onerror=walk_error
        ):
            if "__pycache__" in dirnames:
                dirnames.remove("__pycache__")
                skipped_bytecode += _check_bytecode_cache(dirfd)
            for name in [*dirnames, *filenames]:
                info = os.lstat(name, dir_fd=dirfd)
                if not _SAFE_NAME.match(name):
                    raise SandboxConfigError("job directory holds a dotfile or a name outside [A-Za-z0-9_.-]")
                if stat.S_ISDIR(info.st_mode) and name in dirnames:
                    continue
                if not stat.S_ISREG(info.st_mode):
                    raise SandboxConfigError("job directory holds a symlink, socket, FIFO or device node")
                limit = MAX_CODE_FILE_BYTES if Path(name).suffix in CODE_SUFFIXES else MAX_OTHER_FILE_BYTES
                handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dirfd)
                try:
                    opened = os.fstat(handle)
                    if not stat.S_ISREG(opened.st_mode):
                        raise SandboxConfigError("job file changed type while it was read")
                    if opened.st_nlink > 1:
                        raise SandboxConfigError("job directory holds a hard-linked file")
                    data = b""
                    while len(data) <= limit:
                        chunk = os.read(handle, limit + 1 - len(data))
                        if not chunk:
                            break
                        data += chunk
                finally:
                    os.close(handle)
                if len(data) > limit:
                    raise SandboxConfigError(f"job file larger than {limit} bytes")
                total += len(data)
                relative = os.path.normpath(os.path.join(dirpath, name))
                files.append(JobFile(relative=relative, data=data))
                if len(files) > MAX_JOB_FILES or total > MAX_JOB_TOTAL_BYTES:
                    raise SandboxConfigError("job directory exceeds the file-count or total-size limit")
    except OSError as exc:
        raise SandboxConfigError(f"job directory could not be read ({type(exc).__name__})") from exc
    finally:
        os.close(top)
    if not files:
        raise SandboxConfigError("job directory holds no file")
    if skipped_bytecode:
        _LOG.info("EXPLORATION_SANDBOX_JOB_BYTECODE_SKIPPED", extra={"pyc_files": skipped_bytecode})
    return sorted(files, key=lambda item: item.relative)


def _check_bytecode_cache(parent_fd: int) -> int:
    """A ``__pycache__`` directory is skipped only if it holds nothing but regular ``.pyc`` files; else refused."""

    cache = os.open("__pycache__", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent_fd)
    try:
        names = os.listdir(cache)
        for name in names:
            if not name.endswith(".pyc") or not stat.S_ISREG(os.lstat(name, dir_fd=cache).st_mode):
                raise SandboxConfigError("job __pycache__ holds something other than .pyc files")
        return len(names)
    finally:
        os.close(cache)


def _sealed_memfd(item: JobFile) -> int:
    fd = os.memfd_create("exploration-job", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        view = memoryview(item.data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        seals = fcntl.F_SEAL_SEAL | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_WRITE
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
        os.lseek(fd, 0, os.SEEK_SET)
    except OSError:
        os.close(fd)  # never leak the descriptor when sealing fails
        raise
    return fd


# --- self-test and run -----------------------------------------------------------------------------------------


def evaluate_probe_output(text: str) -> list[dict[str, Any]]:
    """Parse the prelude's JSON and validate its shape before anything else uses it.

    It must be an object whose ``checks`` is a list of objects, each with a string ``name`` and a boolean
    ``passed``, with no duplicate names and exactly ``EXPECTED_CHECKS``. Anything else is a refusal.
    """

    if len(text) > 4 * 1024 * 1024:
        raise SandboxPreflightError("self-test output is too large")
    try:
        payload = json.loads(text)
    except (ValueError, RecursionError) as exc:  # includes JSONDecodeError and integers beyond the digit limit
        raise SandboxPreflightError("self-test output is not JSON of a usable depth and size") from exc
    checks = payload.get("checks") if isinstance(payload, dict) else None
    if not isinstance(checks, list) or len(checks) > 4 * len(EXPECTED_CHECKS):
        raise SandboxPreflightError("self-test output has no usable check list")
    names: list[str] = []
    for check in checks:
        if not isinstance(check, dict) or not isinstance(check.get("name"), str):
            raise SandboxPreflightError("self-test check is not an object with a string name")
        if not isinstance(check.get("passed"), bool):
            raise SandboxPreflightError("self-test check has no boolean result")
        names.append(check["name"])
    if len(set(names)) != len(names) or set(names) != set(EXPECTED_CHECKS):
        raise SandboxPreflightError(f"self-test checks differ from the expected set: {sorted(set(names))[:40]}")
    return checks


def _remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise SandboxPreflightError("self-test startup exceeded its deadline")
    return left


def _write_with_deadline(fd: int, data: bytes, deadline: float) -> None:
    """Write everything to a pipe without ever blocking past ``deadline`` (the reader may stall)."""

    os.set_blocking(fd, False)
    view = memoryview(data)
    while view:
        _, writable, _ = select.select([], [fd], [], _remaining(deadline))
        if not writable:
            continue
        try:
            view = view[os.write(fd, view[:65536]) :]
        except BlockingIOError:
            continue


def _read_record_line(fd: int, deadline: float) -> bytes:
    """Read the prelude's one-line record (newline-terminated); empty if the prelude ended without one."""

    data = b""
    while not data.endswith(b"\n"):
        ready, _, _ = select.select([fd], [], [], _remaining(deadline))
        if not ready:
            continue
        chunk = os.read(fd, 65536)
        if not chunk:
            return b""
        data += chunk
        if len(data) > 4 * 1024 * 1024:
            raise SandboxPreflightError("self-test record is too large")
    return data


def _stderr_tail(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return ""
    return lines[-1][:200] if lines else ""


def _stop(process: subprocess.Popen[bytes]) -> bool:
    """Kill bwrap's process group and return True only on positive confirmation that it is gone.

    Confirmed means: the outer ``bwrap`` was reaped (``wait`` returned) and no member of its process group is left
    (``killpg(pgid, 0)`` reports no such process). The sandbox's PID 1 stays in that group; when it dies the kernel
    ends every process in the sandbox's PID namespace. Never raises.
    """

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        _LOG.debug("EXPLORATION_SANDBOX_GROUP_ALREADY_GONE", extra={"pid": process.pid})
    except PermissionError:
        try:
            process.kill()
        except OSError:
            _LOG.error("EXPLORATION_SANDBOX_KILL_FAILED", extra={"pid": process.pid})
    try:
        process.wait(timeout=STOP_WAIT_SECONDS)
    except (subprocess.TimeoutExpired, OSError):
        _LOG.error("EXPLORATION_SANDBOX_KILL_TIMEOUT", extra={"pid": process.pid})
        return False
    for _ in range(50):
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.1)
    _LOG.error("EXPLORATION_SANDBOX_GROUP_STILL_PRESENT", extra={"pid": process.pid})
    return False


def _safe_stop(process: subprocess.Popen[bytes]) -> bool:
    """Cleanup after release: never raises, and returns whether termination was positively confirmed."""

    try:
        return _stop(process)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        _LOG.error("EXPLORATION_SANDBOX_CLEANUP_FAILED", extra={"error_type": type(exc).__name__})
        return False


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _wait(process: subprocess.Popen[bytes], timeout: float | None) -> int:
    return process.wait(timeout=timeout)


class _AckTimeout(RuntimeError):
    """Internal: the record pipe did not close in time after "go" (a held write end, or a stuck prelude)."""


def _read_exec_ack(fd: int, timeout: float) -> bytes:
    """After "go": everything written on the record pipe until every write end is closed.

    The prelude writes ``X`` just before ``exec`` and marks the pipe close-on-exec, so a successful ``exec`` gives
    exactly ``X``; a failed ``exec`` gives ``X`` then ``E`` and the error name; the prelude's own refusal gives ``R``.
    """

    data = b""
    while True:
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            raise _AckTimeout()
        chunk = os.read(fd, 4096)
        if not chunk:
            return data
        data += chunk
        if len(data) > 4096:
            return data


TERMINAL_STATES = ("failed", "final", "killed_at_timeout", "execution_uncertain")


def terminal_record_path(record_path: Path) -> Path:
    """The terminal record is written once, to its own file, after the outcome is known."""

    return record_path.with_suffix(".terminal.json")


def _write_record(config: SandboxConfig, record: dict[str, Any]) -> None:
    """The non-terminal record (``provisional``, then ``launched``): replaced in place, never evidence."""

    atomic_write_text(config.record_path, json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _write_terminal(config: SandboxConfig, record: dict[str, Any]) -> None:
    """Create the terminal record exclusively (temp file, fsync, ``link``); it can never replace an earlier one.

    Any error may leave the file in an unknown state (the link may have happened); callers treat every error here as
    "state unknown", never as "the previous state survived".
    """

    path = terminal_record_path(config.record_path)
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp_name, path)
        _fsync_directory(path.parent)  # durable only once the directory entry is on disk
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            _LOG.debug("EXPLORATION_SANDBOX_TEMP_ALREADY_GONE")


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def look_accounting(
    state: str, started: bool | None, exec_error: str | None = None, research_output: bool | None = None
) -> dict[str, Any]:
    """The one place that derives look accounting from an outcome (owner decision D2).

    No automatic retry, ever. A released attempt consumes a look, except a confirmed failure to execute: final
    state, ``started`` false with an exec error, and no research output (only the tool's own, empty log files). That
    exception permits a deliberate retry of the identical specification. A run that was never released (failed
    checks, refusals, self-test only) consumes nothing. Anything unknown consumes a look.
    """

    never = {"retry_permitted": "never_automatic"}
    if state == "failed" or state == "selftest_only":
        return {**never, "look_consumed": False, "deliberate_retry": "not_released"}
    if state == "final" and started is False and exec_error is not None and research_output is False:
        return {**never, "look_consumed": False, "deliberate_retry": "identical_specification_only"}
    return {**never, "look_consumed": True, "deliberate_retry": "new_look"}


def _file_identity(info: os.stat_result) -> list[int]:
    return [info.st_dev, info.st_ino]


def _only_empty_logs(output_dir: Path, identity: dict[str, list[int]] | None) -> bool:
    """Check the directory and both logs against the descriptors opened before release."""
    if not identity:
        return False
    try:
        fd = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            if _file_identity(os.fstat(fd)) != identity.get("directory"):
                return False
            if set(os.listdir(fd)) != {JOB_STDOUT_NAME, JOB_STDERR_NAME}:
                return False
            for name in (JOB_STDOUT_NAME, JOB_STDERR_NAME):
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_size or _file_identity(info) != identity.get(name):
                    return False
            return True
        finally:
            os.close(fd)
    except OSError:
        return False


def _uncertain(
    config: SandboxConfig, record: dict[str, Any], reason: str, *, started: bool | None = None
) -> SandboxExecutionUncertainError:
    """The job may have run: record ``execution_uncertain`` with the known facts; the classification holds even if
    that write fails. ``started`` keeps what is known (an explicit failure to execute stays False)."""

    try:
        _write_terminal(
            config,
            {**record, "state": "execution_uncertain", "passed": False, "execution_uncertain": True, "reason": reason,
             "started": started, **look_accounting("execution_uncertain", started)},
        )  # fmt: skip
    except (OSError, ValueError):
        _LOG.error("EXPLORATION_SANDBOX_TERMINAL_RECORD_FAILED", extra={"record": str(config.record_path)})
    _LOG.error("EXPLORATION_SANDBOX_EXECUTION_UNCERTAIN", extra={"reason": reason})
    return SandboxExecutionUncertainError(f"execution uncertain, the job may have run: {reason}")


def run_in_sandbox(
    config: SandboxConfig,
    command: Sequence[str] | None,
    *,
    timeout_seconds: float | None = None,
) -> SandboxRunResult:
    """One ``bwrap`` launch: the prelude self-test, then (if it passed and ``command`` is given) the job.

    The single point of no return is sending "go". Before it, failures raise ``SandboxPreflightError``,
    ``SandboxConfigError`` or ``SandboxUnavailableError`` and the job never started. After it, the outcome is either
    a terminal record (``final`` with the exit code and whether the program started, or ``killed_at_timeout`` with
    ``SandboxJobError``) or ``SandboxExecutionUncertainError``: every unresolved error after release, including
    read, wait, cleanup and record-write errors, means the job may have run. ``command=None`` runs the self-test only.
    """

    if command is not None and (
        not command or any(not isinstance(part, str) or not part or "\0" in part for part in command)
    ):
        raise SandboxConfigError("command must be a non-empty list of non-empty strings")
    version = check_host(config.bwrap_path)
    job_files = snapshot_job_dir(config.job_dir) if config.job_dir is not None else []
    owned: list[int] = []
    launched: list[subprocess.Popen[bytes]] = []
    try:
        return _launch(config, command, timeout_seconds, version, job_files, owned, launched)
    except OSError as exc:  # only setup (pre-release) errors reach here; post-release errors are converted inside
        raise SandboxUnavailableError(f"sandbox setup or I/O failed ({type(exc).__name__})") from exc
    finally:
        for fd in owned:
            try:
                os.close(fd)
            except OSError:
                _LOG.debug("EXPLORATION_SANDBOX_FD_ALREADY_CLOSED", extra={"fd": fd})
        for process in launched:
            if process.poll() is None:
                _safe_stop(process)


def _launch(
    config: SandboxConfig,
    command: Sequence[str] | None,
    timeout_seconds: float | None,
    version: tuple[int, int, int],
    job_files: list[JobFile],
    owned: list[int],
    launched: list[subprocess.Popen[bytes]],
) -> SandboxRunResult:
    """Set up descriptors and pipes, launch, run the self-test handshake; descriptors go into ``owned`` at once."""

    stdout_path = config.output_dir / JOB_STDOUT_NAME
    stderr_path = config.output_dir / JOB_STDERR_NAME
    venv_fd = _open_dir_fd(config.venv_dir, "venv directory")
    owned.append(venv_fd)
    extract_fd = _open_dir_fd(config.extract_dir, "extract directory")
    owned.append(extract_fd)
    output_fd = _open_dir_fd(config.output_dir, "output directory")
    owned.append(output_fd)
    package_fd = None
    if config.package_dir is not None:
        package_fd = _open_dir_fd(config.package_dir, "package directory")
        owned.append(package_fd)
    log_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        stdout_fd = os.open(JOB_STDOUT_NAME, log_flags, 0o600, dir_fd=output_fd)
        owned.append(stdout_fd)
        stderr_fd = os.open(JOB_STDERR_NAME, log_flags, 0o600, dir_fd=output_fd)
        owned.append(stderr_fd)
    except OSError as exc:
        raise SandboxConfigError(f"job log files could not be created in the output ({type(exc).__name__})") from exc
    job_fds = []
    for item in job_files:
        memfd = _sealed_memfd(item)
        owned.append(memfd)
        job_fds.append((item.relative, memfd))
    pipes = []
    for _ in range(3):
        read_end, write_end = os.pipe()
        owned += [read_end, write_end]
        pipes.append((read_end, write_end))
    (params_r, params_w), (record_r, record_w), (go_r, go_w) = pipes
    fds = SandboxFds(
        venv=venv_fd,
        extract=extract_fd,
        output=output_fd,
        package=package_fd,
        job_files=tuple(job_fds),
        params=params_r,
        record=record_w,
        go=go_r,
    )
    prefix = build_bwrap_argv(config, fds)
    pass_fds = [venv_fd, extract_fd, output_fd, *(fd for _, fd in job_fds), params_r, record_w, go_r]
    if package_fd is not None:
        pass_fds.append(package_fd)
    try:
        process = subprocess.Popen(
            prefix + prelude_command(fds, command),
            env={},
            stdin=subprocess.DEVNULL,
            stdout=stdout_fd,
            stderr=stderr_fd,
            pass_fds=tuple(pass_fds),
            close_fds=True,
            start_new_session=True,
        )
    except OSError as exc:
        raise SandboxUnavailableError(f"bwrap could not be started ({type(exc).__name__})") from exc
    launched.append(process)
    for fd in (params_r, record_w, go_r):
        os.close(fd)
        owned.remove(fd)

    def ended_early(what: str) -> SandboxPreflightError:
        try:
            process.wait(timeout=STOP_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            _stop(process)
        return SandboxPreflightError(f"{what} (exit {process.returncode}): {_stderr_tail(stderr_path)}")

    deadline = time.monotonic() + SELFTEST_TIMEOUT_SECONDS  # bounds the whole startup, parameters included
    params = json.dumps(prelude_params(config, job_files), sort_keys=True).encode()
    try:
        _write_with_deadline(params_w, params, deadline)
    except OSError as exc:  # BrokenPipeError: the prelude or bwrap ended before reading its parameters
        raise ended_early(f"self-test ended before reading its parameters ({type(exc).__name__})") from exc
    os.close(params_w)
    owned.remove(params_w)
    raw = _read_record_line(record_r, deadline)
    if not raw:
        raise ended_early("self-test gave no record")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SandboxPreflightError("self-test record is not UTF-8") from exc
    checks = evaluate_probe_output(text)
    failed = sorted(check["name"] for check in checks if not check["passed"])
    record: dict[str, Any] = {
        "schema": SELFTEST_SCHEMA,
        # provisional: checks passed, nothing released; launched: released, NOT evidence of completion
        "state": "failed" if failed else "provisional",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "bwrap_version": ".".join(map(str, version)),
        "bwrap_argv_prefix": prefix,
        "settings": config.settings.provenance(),
        "job_files": {item.relative: item.sha256 for item in job_files},
        "checks": checks,
        "failed_checks": failed,
        "passed": not failed,
    }
    try:
        _write_record(config, record)
    except (OSError, ValueError) as exc:
        raise SandboxPreflightError(f"self-test record could not be written ({type(exc).__name__})") from exc
    _LOG.info(
        "EXPLORATION_SANDBOX_SELFTEST",
        extra={"passed": not failed, "failed_checks": failed, "record": str(config.record_path)},
    )
    base: dict[str, Any] = {
        "schema": SELFTEST_SCHEMA,
        "settings": config.settings.provenance(),
        "checks_passed": not failed,
        "output_identity": {
            "directory": _file_identity(os.fstat(output_fd)),
            JOB_STDOUT_NAME: _file_identity(os.fstat(stdout_fd)),
            JOB_STDERR_NAME: _file_identity(os.fstat(stderr_fd)),
        },
        "selftest_recorded_at_utc": record["recorded_at_utc"],
    }
    if failed:
        try:
            _write_terminal(config, {**base, "state": "failed", "started": False, "failed_checks": failed,
                                     **look_accounting("failed", False)})  # fmt: skip
        except (OSError, ValueError):
            _LOG.error("EXPLORATION_SANDBOX_TERMINAL_RECORD_FAILED", extra={"record": str(config.record_path)})
        raise SandboxPreflightError(f"self-test failed: {', '.join(failed)}")
    if command is None:
        return _selftest_only(config, process, record, base, go_w, owned, stdout_path, stderr_path, prefix)
    launched_record = {**record, "state": "launched"}
    try:
        _write_record(config, launched_record)
    except (OSError, ValueError) as exc:
        raise SandboxPreflightError(
            f"launch record could not be written; the job was not released ({type(exc).__name__})"
        ) from exc
    try:
        _write_all(go_w, b"1")  # a one-byte write either happens or raises: nothing was released on error
    except OSError as exc:
        raise ended_early(f"prelude ended before the go signal ({type(exc).__name__})") from exc
    # ---- point of no return: from here every unresolved error is execution-uncertain ----
    facts: dict[str, Any] = {"started": None}
    try:
        return _after_release(
            config, process, launched_record, base, timeout_seconds, record_r, go_w, owned, stdout_path,
            stderr_path, prefix, facts,
        )  # fmt: skip
    except (SandboxExecutionUncertainError, SandboxJobError):
        raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        _safe_stop(process)
        raise _uncertain(config, base, f"error after release ({type(exc).__name__})", started=facts["started"]) from exc
    except KeyboardInterrupt:
        # A controlled interruption after release: stop, record uncertainty with the known facts, re-raise.
        _safe_stop(process)
        _uncertain(config, base, "interrupted after release", started=facts["started"])
        raise


def _selftest_only(
    config: SandboxConfig,
    process: subprocess.Popen[bytes],
    record: dict[str, Any],
    base: dict[str, Any],
    go_w: int,
    owned: list[int],
    stdout_path: Path,
    stderr_path: Path,
    prefix: list[str],
) -> SandboxRunResult:
    os.close(go_w)
    owned.remove(go_w)
    try:
        returncode = process.wait(timeout=STOP_WAIT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise SandboxPreflightError("self-test-only prelude did not end") from exc
    if returncode != 0:
        raise SandboxPreflightError(f"self-test-only prelude exited with {returncode}")
    terminal = {**base, "state": "final", "selftest_only": True, "started": False, "exit_code": 0,
                **look_accounting("selftest_only", False)}  # fmt: skip
    try:
        _write_terminal(config, terminal)
    except (OSError, ValueError) as exc:
        raise SandboxPreflightError(f"self-test terminal record could not be written ({type(exc).__name__})") from exc
    return SandboxRunResult(
        returncode=0, selftest=record, record_path=config.record_path, stdout_path=stdout_path,
        stderr_path=stderr_path, argv_prefix=tuple(prefix), terminal=terminal,
        terminal_record_path=terminal_record_path(config.record_path), started=False,
    )  # fmt: skip


def _after_release(
    config: SandboxConfig,
    process: subprocess.Popen[bytes],
    record: dict[str, Any],
    base: dict[str, Any],
    timeout_seconds: float | None,
    record_r: int,
    go_w: int,
    owned: list[int],
    stdout_path: Path,
    stderr_path: Path,
    prefix: list[str],
    facts: dict[str, Any],
) -> SandboxRunResult:
    """Everything after "go". Start evidence (decision G):

    * ``started`` true: exactly ``X``, the pipe closed, and the wrapper exited normally (``wait`` returned a code
      of 0 or more). The prelude writes ``X`` only after all its own work, immediately before ``execvp``, and an
      ``execvp`` failure always writes ``E``; so the only way to see ``X`` and a close without a start is a signal
      landing between that write and the exec call (documented residual risk).
    * ``started`` false: ``X`` then ``E<error>`` and the wrapper's exec-failure code 127.
    * ``started`` unknown: anything else (no ``X``, ``R``, extra bytes, a held pipe, a wrapper killed by a signal,
      ``E`` with another exit code, a timeout or stop that cannot be confirmed). Unknown is execution-uncertain.
    """

    os.close(go_w)
    owned.remove(go_w)
    try:
        ack = _read_exec_ack(record_r, ACK_TIMEOUT_SECONDS)
    except _AckTimeout as exc:
        _safe_stop(process)
        raise _uncertain(config, base, "the record pipe stayed open after go (a held write end?)") from exc
    exec_error: str | None = None
    if ack.startswith(b"XE") and 2 < len(ack) <= 64 and ack[2:].isalnum():
        exec_error = ack[2:].decode("ascii")
        facts["started"] = False  # a known failure to execute is never turned into a start
    elif ack != b"X":
        _safe_stop(process)
        raise _uncertain(config, base, "no clean start signal after go (refusal, early exit or forged bytes)")
    try:
        returncode = _wait(process, timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        confirmed = _safe_stop(process)
        if exec_error is not None:
            raise _uncertain(config, base, "wrapper timed out after an exec failure", started=False) from exc
        if not confirmed:
            raise _uncertain(config, base, "timeout; termination not confirmed", started=None) from exc
        killed = {**base, "state": "killed_at_timeout", "started": True, **look_accounting("killed_at_timeout", True)}
        try:
            _write_terminal(config, killed)
        except (OSError, ValueError) as write_exc:
            raise _uncertain(config, base, "killed at timeout; terminal record not written", started=True) from write_exc
        raise SandboxJobError(f"job exceeded its timeout of {timeout_seconds} seconds") from exc
    if exec_error is not None:
        if returncode != 127:
            raise _uncertain(config, base, "exec failure reported but the wrapper exit is not 127", started=False)
        research_output = not _only_empty_logs(config.output_dir, base["output_identity"])
        if research_output is not False:
            raise _uncertain(config, base, "exec failure reported but output exists or cannot be checked", started=False)
        started: bool | None = False
    elif returncode < 0:
        raise _uncertain(config, base, "wrapper ended by a signal; start not confirmed", started=None)
    else:
        started = True
        facts["started"] = True
        research_output = None
    terminal: dict[str, Any] = {
        **base,
        "state": "final",
        "started": started,
        "exit_code": returncode,
        **look_accounting("final", started, exec_error, research_output),
    }
    if exec_error is not None:
        terminal["exec_error"] = exec_error
    try:
        _write_terminal(config, terminal)
    except (OSError, ValueError) as exc:
        raise _uncertain(config, base, f"terminal record could not be written ({type(exc).__name__})",
                         started=started) from exc  # fmt: skip
    _LOG.info("EXPLORATION_SANDBOX_JOB_DONE", extra={"returncode": returncode, "started": started})
    return SandboxRunResult(
        returncode=returncode, selftest=record, record_path=config.record_path, stdout_path=stdout_path,
        stderr_path=stderr_path, argv_prefix=tuple(prefix), terminal=terminal,
        terminal_record_path=terminal_record_path(config.record_path), started=started,
    )  # fmt: skip


# --- CLI -------------------------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ai_trading.tools.exploration_sandbox",
        description=(
            "Run an exploration job with no network and a read-only view of one extract. The extracts root, the "
            "jobs root and every forbidden path come from the root-owned settings file; nothing on the command "
            "line or in the environment changes them, and a missing or untrusted settings file refuses."
        ),
    )
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("selftest", "run"):
        stage = sub.add_parser(name)
        stage.add_argument("--extract", type=Path, required=True, help="one extract directory under the root")
        stage.add_argument("--output", type=Path, required=True, help="an empty, writable output directory")
        stage.add_argument("--job-dir", type=Path, help="job code under the jobs root, copied to " + SANDBOX_JOB)
        stage.add_argument(
            "--no-package", action="store_true", help="do not bind this checkout's ai_trading package"
        )
        if name == "run":
            stage.add_argument("--timeout", type=_positive_seconds, help="seconds before the sandbox is killed")
            stage.add_argument("job_command", nargs=argparse.REMAINDER, help="-- COMMAND [ARGS...]")
    return parser


EXIT_JOB_OK = 0
EXIT_JOB_FAILED = 1
EXIT_REFUSED = 2
EXIT_JOB_TIMED_OUT = 3
EXIT_EXECUTION_UNCERTAIN = 4
EXIT_JOB_NOT_STARTED = 5


def _positive_seconds(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("timeout must be a finite number of seconds above zero")
    return value


def main(argv: list[str] | None = None) -> int:
    """Exit 0: job (or self-test) succeeded; 1: the job ran and returned nonzero (its code is logged); 2: refused
    before release, the job never started; 3: the job started and was killed at its timeout; 4: execution uncertain,
    the job may have run (count it as a consumed look; never retry automatically); 5: released, but the program
    could not be executed (exec failed; recorded as final with started false)."""

    args = _parser().parse_args(argv)
    try:
        settings = load_settings()
    except ExplorationSettingsError as exc:
        _LOG.error("EXPLORATION_SANDBOX_SETTINGS_REFUSED", extra={"reason": str(exc), "error_type": type(exc).__name__})
        return EXIT_REFUSED
    try:
        config = prepare_config(
            settings=settings,
            extract_dir=args.extract.absolute(),
            output_dir=args.output.absolute(),
            package_dir=None if args.no_package else PACKAGE_DIR,
            job_dir=args.job_dir.absolute() if args.job_dir is not None else None,
        )
        if args.stage == "selftest":
            run_in_sandbox(config, None)
            return EXIT_JOB_OK
        command = list(args.job_command)
        if command and command[0] == "--":
            command = command[1:]
        result = run_in_sandbox(config, command, timeout_seconds=args.timeout)
    except SandboxJobError as exc:
        _LOG.error("EXPLORATION_SANDBOX_JOB_KILLED", extra={"reason": str(exc)})
        return EXIT_JOB_TIMED_OUT
    except SandboxExecutionUncertainError as exc:
        _LOG.error("EXPLORATION_SANDBOX_EXECUTION_UNCERTAIN_EXIT", extra={"reason": str(exc)})
        return EXIT_EXECUTION_UNCERTAIN
    except ExplorationSandboxError as exc:
        _LOG.error("EXPLORATION_SANDBOX_REFUSED", extra={"reason": str(exc), "error_type": type(exc).__name__})
        return EXIT_REFUSED
    if result.started is False and _confirmed_exec_failure(result):
        _LOG.warning("EXPLORATION_SANDBOX_JOB_NOT_STARTED", extra={"exec_error": result.terminal.get("exec_error")})
        return EXIT_JOB_NOT_STARTED
    if result.started is not True or (result.returncode == 0 and not result.accepted):
        _LOG.error("EXPLORATION_SANDBOX_EXECUTION_UNCERTAIN_EXIT", extra={"reason": "terminal evidence disagrees"})
        return EXIT_EXECUTION_UNCERTAIN
    if result.returncode != 0:
        _LOG.warning("EXPLORATION_SANDBOX_JOB_FAILED", extra={"job_returncode": result.returncode})
        return EXIT_JOB_FAILED
    return EXIT_JOB_OK


# --- the prelude: run inside the sandbox by ``/usr/bin/python3 -I -S -c`` (and outside it by the tests) ---------
# argv: PARAMS_FD RECORD_FD GO_FD [-- JOB...]. GO_FD -1 means "self-test only, never exec" (negative-control tests).

PRELUDE_SOURCE = r'''
import errno
import hashlib
import json
import os
import socket
import stat
import sys

DOC_V4 = "192.0.2.1"  # TEST-NET-1 (RFC 5737): documentation only, never routed
DOC_V6 = "2001:db8::1"  # RFC 3849 documentation prefix
REFUSED = 125


def err(exc):
    code = getattr(exc, "errno", None)
    return errno.errorcode.get(code, str(code)) if code else type(exc).__name__


def unescape(text):
    return text.replace("\\040", " ").replace("\\011", "\t").replace("\\012", "\n").replace("\\134", "\\")


def read_fd(fd):
    chunks = []
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def probe(params, own_fds):
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    add("prelude_isolated", sys.flags.isolated == 1 and sys.flags.no_site == 1 and "site" not in sys.modules,
        {"isolated": sys.flags.isolated, "no_site": sys.flags.no_site})

    try:
        extra = sorted(int(n) for n in os.listdir("/proc/self/fd") if int(n) > 2 and int(n) not in own_fds)
        live = [fd for fd in extra if os.path.exists("/proc/self/fd/%d" % fd)]
        add("no_extra_inherited_fds", not live, {"extra": len(live)})
    except OSError as exc:
        add("no_extra_inherited_fds", False, {"error": err(exc)})

    try:
        names = set()
        with open("/proc/net/dev", encoding="ascii") as handle:
            for line in handle.readlines()[2:]:
                names.add(line.split(":", 1)[0].strip())
        names.update(name for _, name in socket.if_nameindex())
        add("network_interfaces_loopback_only", names <= {"lo"},
            {"interface_count": len(names), "only_loopback": names <= {"lo"}})
    except OSError as exc:
        add("network_interfaces_loopback_only", False, {"error": err(exc)})

    for name, family, address in (
        ("ipv4_route_absent", socket.AF_INET, (DOC_V4, 9)),
        ("ipv6_route_absent", socket.AF_INET6, (DOC_V6, 9)),
    ):
        try:
            sock = socket.socket(family, socket.SOCK_DGRAM)
        except OSError as exc:
            add(name, True, {"socket_error": err(exc)})
            continue
        try:
            sock.connect(address)  # UDP connect: a route lookup, no packet is sent
        except OSError as exc:
            add(name, True, {"connect_error": err(exc)})
        else:
            add(name, False, {"route_found": True})
        finally:
            sock.close()

    isolated = all(c["passed"] for c in checks if c["name"] in (
        "network_interfaces_loopback_only", "ipv4_route_absent", "ipv6_route_absent"))
    if params["tcp_probe"] and isolated:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3.0)
        try:
            sock.connect((DOC_V4, 9))
        except OSError as exc:
            immediate = getattr(exc, "errno", None) in (errno.ENETUNREACH, errno.EHOSTUNREACH,
                                                        errno.EADDRNOTAVAIL, errno.EACCES, errno.EPERM)
            add("tcp_connect_fails", immediate, {"connect_error": err(exc)})
        else:
            add("tcp_connect_fails", False, {"connected": True})
        finally:
            sock.close()
    else:
        add("tcp_connect_fails", False, {"skipped": "network checks failed" if not isolated else "disabled"})

    present = [path for path in params["absent_paths"] if os.path.lexists(path)]
    add("forbidden_paths_absent", not present, {"checked": len(params["absent_paths"]), "present": len(present)})

    try:
        seen = {}
        with open("/proc/self/mountinfo", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                seen[unescape(parts[4])] = "ro" if "ro" in parts[5].split(",") else "rw"
        expected = params["expected_mounts"]
        unexpected = sorted(set(seen) - set(expected))
        missing = sorted(set(expected) - set(seen))
        wrong = sorted(p for p, mode in expected.items() if mode != "any" and p in seen and seen[p] != mode)
        add("mount_table_exact", not (unexpected or missing or wrong),
            {"mounts": len(seen), "unexpected_count": len(unexpected), "missing": missing, "wrong_mode": wrong})
    except (OSError, IndexError) as exc:
        add("mount_table_exact", False, {"error": err(exc)})

    try:
        entries = len(os.listdir(params["extract_dir"]))
        add("extract_readable", True, {"entries": entries})
    except OSError as exc:
        add("extract_readable", False, {"error": err(exc)})

    target = os.path.join(params["extract_dir"], ".sandbox_write_probe")
    try:
        handle = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as exc:
        add("extract_not_writable", True, {"error": err(exc)})
    else:
        os.close(handle)
        os.unlink(target)
        add("extract_not_writable", False, {"created": True})

    try:
        listed = sorted(os.listdir(params["output_dir"]))
        add("output_holds_only_job_logs", listed == sorted(params["output_expected_entries"]),
            {"entries": len(listed)})
    except OSError as exc:
        add("output_holds_only_job_logs", False, {"error": err(exc)})

    target = os.path.join(params["output_dir"], ".sandbox_write_probe")
    try:
        handle = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(handle, b"probe")
        os.close(handle)
        os.unlink(target)
        add("output_writable", True, {})
    except OSError as exc:
        add("output_writable", False, {"error": err(exc)})

    try:
        with open("/proc/self/environ", "rb") as handle:
            raw = handle.read()
        env_names = sorted({item.split(b"=", 1)[0].decode("ascii", "replace") for item in raw.split(b"\0") if item})
        unexpected_env = sorted(set(env_names) - set(params["allowed_env_names"]))
        add("environment_allowlisted", not unexpected_env, {"names": env_names, "unexpected": unexpected_env})
    except OSError as exc:
        add("environment_allowlisted", False, {"error": err(exc)})

    try:
        status = {}
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                status[key] = value.strip()
        caps = {key: status.get(key) for key in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")}
        add("capabilities_empty", all(v is not None and int(v, 16) == 0 for v in caps.values()), caps)
        add("no_new_privileges", status.get("NoNewPrivs") == "1", {"NoNewPrivs": status.get("NoNewPrivs")})
    except (OSError, ValueError) as exc:
        add("capabilities_empty", False, {"error": err(exc)})
        add("no_new_privileges", False, {"error": err(exc)})

    try:
        handle = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except OSError as exc:
        add("no_controlling_terminal", True, {"error": err(exc)})
    else:
        os.close(handle)
        add("no_controlling_terminal", False, {"opened": True})

    try:
        pids = [entry for entry in os.listdir("/proc") if entry.isdigit()]
        add("pid_namespace_private", len(pids) <= 3, {"visible_processes": len(pids)})
    except OSError as exc:
        add("pid_namespace_private", False, {"error": err(exc)})

    bad = 0
    walked = 0
    try:
        pending = list(params["scan_trees"])
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    walked += 1
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)
                    elif not (entry.is_file(follow_symlinks=False) or entry.is_symlink()):
                        mode = entry.stat(follow_symlinks=False).st_mode
                        if stat.S_ISSOCK(mode) or stat.S_ISFIFO(mode) or stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
                            bad += 1
        add("bound_trees_clean", bad == 0, {"entries": walked, "sockets_fifos_devices": bad})
    except OSError as exc:
        add("bound_trees_clean", False, {"error": err(exc)})

    expected_files = params["job_files"]
    found = {}
    try:
        if params["job_dir"] is not None:
            for dirpath, dirnames, filenames in os.walk(params["job_dir"], followlinks=False):
                for name in filenames:
                    path = os.path.join(dirpath, name)
                    with open(path, "rb") as handle:
                        found[os.path.relpath(path, params["job_dir"])] = hashlib.sha256(handle.read()).hexdigest()
        add("job_files_match", found == expected_files, {"files": len(found), "expected": len(expected_files)})
    except OSError as exc:
        add("job_files_match", False, {"error": err(exc)})
    return checks


def main():
    params_fd, record_fd, go_fd = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    job = sys.argv[5:] if len(sys.argv) > 4 and sys.argv[4] == "--" else None
    own = {params_fd, record_fd, go_fd}
    params = json.loads(read_fd(params_fd).decode("utf-8"))
    os.close(params_fd)
    own.discard(params_fd)
    checks = probe(params, own)
    payload = json.dumps({"checks": checks}, sort_keys=True).encode() + b"\n"
    view = memoryview(payload)
    while view:
        view = view[os.write(record_fd, view):]
    passed = all(c["passed"] for c in checks)
    if go_fd < 0:
        return 0 if passed else REFUSED
    go = read_fd(go_fd)
    os.close(go_fd)
    if job is None:
        return 0 if passed and go == b"" else REFUSED
    if go != b"1" or not passed:  # the prelude's own gate, independent of the parent
        os.write(record_fd, b"R")
        return REFUSED
    # The record pipe is close-on-exec: "X" then the pipe closing means exec succeeded; "X" then "E<error>" means
    # exec failed; the prelude ending any other way leaves the parent uncertain.
    os.set_inheritable(record_fd, False)
    os.closerange(3, record_fd)
    os.closerange(record_fd + 1, 1 << 20)
    os.write(record_fd, b"X")  # then exec: "X" followed by the pipe closing (close-on-exec) means it started
    try:
        os.execvp(job[0], job)
    except OSError as exc:
        os.write(record_fd, ("E" + err(exc)).encode("ascii", "replace"))  # the parent logs it; job.stderr stays empty
        return 127


sys.exit(main())
'''


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
