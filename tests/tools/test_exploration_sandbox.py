"""The exploration sandbox wrapper: argument construction everywhere, isolation proofs where bwrap really runs.

Tests using the ``real_bwrap`` fixture start bwrap on this machine and skip, naming the reason, when a real probe
(the module's host check plus a minimal unprivileged bwrap run) fails, for example on a CI runner without
unprivileged user namespaces. No test contacts a real host: network probes are a UDP ``connect`` to a documentation
address (a route lookup, no packet), interface inspection, or a TCP attempt only inside an isolated namespace.
"""

from __future__ import annotations

import inspect
import json
import os
import pwd
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from ai_trading.tools import exploration_sandbox as sandbox
from ai_trading.tools import exploration_settings as settings_mod

SYNTHETIC_SETTINGS = {
    "schema_version": 2,
    "extracts_root": "/synthetic/extracts",
    "jobs_root": "/synthetic/jobs",
    "raw_data_root": "/synthetic/research/raw",
    "licensed_data_dirs": ["/synthetic/home/agent/licensed"],
    "agent_config_dir": "/synthetic/home/agent/.config",
    "agent_home": "/synthetic/home/agent",
    "agent_uid": 4321,
    "agent_account_name": "agent",
    "trusted_admin_uids": [2000],
}
SETTINGS = settings_mod.settings_from_mapping(SYNTHETIC_SETTINGS)


def layout_settings_mapping(layout: dict[str, Path]) -> dict[str, Any]:
    """Synthetic settings pointing at a test layout (stand-ins for the forbidden data paths under tmp)."""

    tmp = layout["tmp"]
    return {
        **SYNTHETIC_SETTINGS,
        "extracts_root": str(layout["root"]),
        "jobs_root": str(layout["jobs"]),
        "raw_data_root": str(tmp / "standin_raw"),
        "licensed_data_dirs": [str(tmp / "standin_licensed")],
        "agent_config_dir": str(tmp / "standin_agent_config"),
        "agent_home": str(tmp / "standin_agent_home"),
    }


@pytest.fixture(autouse=True)
def _freeze_clock() -> None:
    """Override the suite's frozen clock here: subprocess timeouts and the die-with-parent wait need real time."""


# --- pure argument construction (runs everywhere) ---------------------------------------------------------------


def _fake_config(**overrides: Any) -> sandbox.SandboxConfig:
    values: dict[str, Any] = {
        "extract_dir": Path("/synthetic/extracts/e1"),
        "output_dir": Path("/work/out"),
        "record_path": Path("/work/out.sandbox_selftest.json"),
        "venv_dir": Path("/work/venv"),
        "package_dir": Path("/work/repo/ai_trading"),
        "job_dir": Path("/work/jobs/j1"),
        "settings": SETTINGS,
    }
    values.update(overrides)
    return sandbox.SandboxConfig(**values)


FAKE_FDS = sandbox.SandboxFds(
    venv=3, extract=4, output=5, package=6, job_files=(("job.py", 9), ("sub/helper.py", 10)), params=11, record=12,
    go=13,
)  # fmt: skip

EXPECTED_ARGV = [
    "/usr/bin/bwrap",
    "--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-net", "--unshare-uts", "--unshare-cgroup",
    "--disable-userns", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
    "--setenv", "PATH", "/opt/exploration/venv/bin:/usr/bin:/bin",
    "--setenv", "LANG", "C.UTF-8",
    "--setenv", "TZ", "UTC",
    "--setenv", "HOME", "/tmp",
    "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
    "--setenv", "PYTHONNOUSERSITE", "1",
    "--setenv", "PYTHONHASHSEED", "0",
    "--setenv", "AI_TRADING_DATA_DIR", "/tmp/ai-trading-data",
    "--setenv", "EXPLORATION_EXTRACT_DIR", "/data/extract",
    "--setenv", "EXPLORATION_OUTPUT_DIR", "/data/output",
    "--setenv", "PYTHONPATH", "/opt/exploration/code",
    "--hostname", "exploration",
    "--ro-bind", "/usr", "/usr",
    "--symlink", "usr/bin", "/bin",
    "--symlink", "usr/sbin", "/sbin",
    "--symlink", "usr/lib", "/lib",
    "--symlink", "usr/lib64", "/lib64",
    "--proc", "/proc",
    "--dev", "/dev",
    "--tmpfs", "/tmp",
    "--dir", "/tmp/ai-trading-data",
    "--ro-bind-fd", "3", "/opt/exploration/venv",
    "--ro-bind-fd", "6", "/opt/exploration/code/ai_trading",
    "--dir", "/opt/exploration/job",
    "--dir", "/opt/exploration/job/sub",
    "--perms", "0444", "--file", "9", "/opt/exploration/job/job.py",
    "--perms", "0444", "--file", "10", "/opt/exploration/job/sub/helper.py",
    "--ro-bind-fd", "4", "/data/extract",
    "--bind-fd", "5", "/data/output",
    "--chdir", "/tmp",
    "--remount-ro", "/",
    "--",
]  # fmt: skip


def test_bwrap_argv_is_exactly_the_reviewed_list() -> None:
    assert sandbox.build_bwrap_argv(_fake_config(), FAKE_FDS) == EXPECTED_ARGV


def test_host_directories_are_bound_by_descriptor_only() -> None:
    config = _fake_config()
    argv = sandbox.build_bwrap_argv(config, FAKE_FDS) + sandbox.prelude_command(FAKE_FDS, ["python", "x.py"])
    path_binds = [argv[i + 1] for i, arg in enumerate(argv) if arg in ("--ro-bind", "--bind")]
    assert path_binds == ["/usr"]
    for forbidden in ("--share-net", "--bind-try", "--dev-bind", "--ro-bind-try", "--unshare-all", "--cap-add"):
        assert forbidden not in argv
    joined = "\0".join(argv)
    for host_path in (config.extract_dir, config.output_dir, config.venv_dir, config.package_dir, config.job_dir,
                      config.record_path, sandbox.REPO_ROOT):  # fmt: skip
        assert str(host_path) not in joined


def test_prelude_runs_the_system_interpreter_isolated_without_site() -> None:
    command = sandbox.prelude_command(FAKE_FDS, ["python", "x.py"])
    assert command[:5] == ["/usr/bin/python3", "-I", "-S", "-c", sandbox.PRELUDE_SOURCE]
    assert command[5:] == ["11", "12", "13", "--", "python", "x.py"]
    assert sandbox.prelude_command(FAKE_FDS, None)[5:] == ["11", "12", "13"]


def test_optional_code_binds_are_omitted_when_not_requested() -> None:
    config = _fake_config(package_dir=None, job_dir=None)
    argv = sandbox.build_bwrap_argv(config, sandbox.SandboxFds(venv=3, extract=4, output=5))
    assert "/opt/exploration/code/ai_trading" not in argv
    assert "/opt/exploration/job" not in argv
    assert "PYTHONPATH" not in argv
    assert sandbox.SANDBOX_PACKAGE not in sandbox.expected_mounts(config)


def test_environment_is_a_small_explicit_allowlist() -> None:
    assert sandbox.allowed_environment_names(_fake_config()) == (
        "AI_TRADING_DATA_DIR", "EXPLORATION_EXTRACT_DIR", "EXPLORATION_OUTPUT_DIR", "HOME", "LANG", "PATH", "PWD",
        "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED", "PYTHONNOUSERSITE", "PYTHONPATH", "TZ",
    )  # fmt: skip


def test_absent_paths_cover_data_paths_system_dirs_bind_sources_and_record() -> None:
    paths = set(sandbox.absent_paths(_fake_config(extra_forbidden=(Path("/x/secret"),))))
    assert {"/synthetic/research/raw", "/synthetic/home/agent/licensed", "/synthetic/home/agent/.config"} <= paths
    assert {"/synthetic/home/agent", "/synthetic/extracts", "/synthetic/jobs"} <= paths
    assert {"/home", "/srv", "/etc", "/run", "/var", "/root", "/sys"} <= paths
    assert {"/work/out", "/work/venv", "/work/jobs/j1", "/work/repo/ai_trading", "/x/secret",
            "/work/out.sandbox_selftest.json", str(sandbox.REPO_ROOT)} <= paths  # fmt: skip


def test_roots_come_only_from_settings_and_the_cli_cannot_override_them() -> None:
    parameters = inspect.signature(sandbox.prepare_config).parameters
    assert "extracts_root" not in parameters and "jobs_root" not in parameters
    assert parameters["settings"].default is inspect.Parameter.empty  # required: no fallback paths
    assert parameters["venv_dir"].default == sandbox.REPO_ROOT / "venv"
    subparsers = sandbox._parser()._subparsers._group_actions[0].choices  # type: ignore[union-attr]
    help_text = "".join(action.format_help() for action in subparsers.values())
    for flag in ("--extracts-root", "--jobs-root", "--venv", "--root", "--record", "--settings", "--config"):
        assert flag not in help_text
    with pytest.raises(SystemExit):
        sandbox.main(["selftest", "--extract", "/x", "--output", "/y", "--venv", "/tmp"])


# --- host-side path rules -----------------------------------------------------------------------------------------


@pytest.fixture()
def layout(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "extracts"
    extract = root / "e1"
    extract.mkdir(parents=True)
    (extract / "sample.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    output = tmp_path / "out"
    output.mkdir()
    jobs = tmp_path / "jobs"
    job = jobs / "j1"
    job.mkdir(parents=True)
    (job / "job.py").write_text("import sys\n", encoding="utf-8")
    return {"root": root, "extract": extract, "output": output, "jobs": jobs, "job": job, "tmp": tmp_path}


def _prepare(layout: dict[str, Path], **overrides: Any) -> sandbox.SandboxConfig:
    values: dict[str, Any] = {
        "extract_dir": layout["extract"],
        "output_dir": layout["output"],
        "settings": settings_mod.settings_from_mapping(layout_settings_mapping(layout)),
        "venv_dir": Path(sys.prefix),
        "job_dir": layout["job"],
    }
    values.update(overrides)
    return sandbox.prepare_config(**values)


@pytest.fixture()
def venv_required() -> None:
    if sys.prefix == sys.base_prefix:
        pytest.skip("tests must run from a virtual environment for the venv bind")


def test_prepare_config_accepts_a_valid_layout(layout: dict[str, Path], venv_required: None) -> None:
    config = _prepare(layout)
    assert config.extract_dir == layout["extract"].resolve()
    assert config.record_path == layout["tmp"].resolve() / "out.sandbox_selftest.json"


def _fake_venv(base: Path, interpreter: str) -> Path:
    venv = base / "fakevenv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (venv / "bin" / "python").symlink_to(interpreter)
    return venv


@pytest.mark.parametrize(
    "case",
    ["outside_root", "is_root", "symlink_escape", "relative", "missing", "output_not_empty", "output_in_root",
     "output_in_extract", "record_in_output", "record_exists", "job_outside_jobs_root", "job_is_jobs_root",
     "job_symlink_to_repo", "job_is_repo_docs", "venv_is_home", "venv_not_system_interpreter", "root_in_forbidden",
     "production_roots_default"],
)  # fmt: skip
def test_prepare_config_refuses_bad_paths(layout: dict[str, Path], venv_required: None, case: str) -> None:
    tmp = layout["tmp"]
    overrides: dict[str, Any] = {}
    if case == "outside_root":
        other = tmp / "elsewhere"
        other.mkdir()
        overrides["extract_dir"] = other
    elif case == "is_root":
        overrides["extract_dir"] = layout["root"]
    elif case == "symlink_escape":
        target = tmp / "copy_of_raw"
        target.mkdir()
        (layout["root"] / "link").symlink_to(target)
        overrides["extract_dir"] = layout["root"] / "link"
    elif case == "relative":
        overrides["extract_dir"] = Path("extracts/e1")
    elif case == "missing":
        overrides["extract_dir"] = layout["root"] / "nope"
    elif case == "output_not_empty":
        (layout["output"] / "old.json").write_text("{}", encoding="utf-8")
    elif case == "output_in_root":
        inside = layout["root"] / "out"
        inside.mkdir()
        overrides["output_dir"] = inside
    elif case == "output_in_extract":
        inside = layout["extract"] / "out"
        inside.mkdir()
        overrides["output_dir"] = inside
    elif case == "record_in_output":
        overrides["record_path"] = layout["output"] / "record.json"
    elif case == "record_exists":
        (tmp / "out.sandbox_selftest.json").write_text("{}", encoding="utf-8")
    elif case == "job_outside_jobs_root":
        private_copy = tmp / "private_copy_of_licensed_data"
        private_copy.mkdir()
        overrides["job_dir"] = private_copy
    elif case == "job_is_jobs_root":
        overrides["job_dir"] = layout["jobs"]
    elif case == "job_symlink_to_repo":
        (layout["jobs"] / "repo_link").symlink_to(sandbox.REPO_ROOT)
        overrides["job_dir"] = layout["jobs"] / "repo_link"
    elif case == "job_is_repo_docs":
        overrides["job_dir"] = sandbox.REPO_ROOT / "docs"
    elif case == "venv_is_home":
        overrides["venv_dir"] = Path(pwd.getpwuid(os.getuid()).pw_dir)
    elif case == "venv_not_system_interpreter":
        fake_python = tmp / "python"
        fake_python.write_text("#!/bin/sh\n", encoding="utf-8")
        overrides["venv_dir"] = _fake_venv(tmp, str(fake_python))
    elif case == "root_in_forbidden":
        overrides["extra_forbidden"] = (tmp,)
    elif case == "production_roots_default":  # roots other than the layout's: the settings decide
        elsewhere = tmp / "other_root"
        (elsewhere / "e1").mkdir(parents=True)
        mapping = {**layout_settings_mapping(layout), "extracts_root": str(elsewhere)}
        overrides["settings"] = settings_mod.settings_from_mapping(mapping)
    with pytest.raises(sandbox.SandboxConfigError):
        _prepare(layout, **overrides)


def test_cli_refuses_without_the_settings_file(layout: dict[str, Path]) -> None:
    # The real loader: on a host without the root-owned settings file (the normal state) the CLI refuses.
    if settings_mod.SETTINGS_PATH.exists():
        pytest.skip("a settings file is installed on this host")
    code = sandbox.main(["selftest", "--extract", str(layout["extract"]), "--output", str(layout["output"])])
    assert code == sandbox.EXIT_REFUSED
    assert list(layout["output"].iterdir()) == []


def test_cli_refuses_an_extract_outside_the_settings_extracts_root(
    layout: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "load_settings", lambda: SETTINGS)  # roots under /synthetic
    code = sandbox.main(["selftest", "--extract", str(layout["extract"]), "--output", str(layout["output"])])
    assert code == sandbox.EXIT_REFUSED
    assert list(layout["output"].iterdir()) == []


def test_cli_run_uses_production_defaults_and_passes_the_command_through(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_prepare(**kwargs: Any) -> sandbox.SandboxConfig:
        seen["prepare"] = kwargs
        return _fake_config()

    def fake_run(config: sandbox.SandboxConfig, command: list[str] | None, **kwargs: Any) -> sandbox.SandboxRunResult:
        seen["command"], seen["run"] = command, kwargs
        return sandbox.SandboxRunResult(
            returncode=7, selftest={}, record_path=Path("/r"), stdout_path=Path("/o"), stderr_path=Path("/e"),
            started=True,
        )

    monkeypatch.setattr(sandbox, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(sandbox, "prepare_config", fake_prepare)
    monkeypatch.setattr(sandbox, "run_in_sandbox", fake_run)
    code = sandbox.main(["run", "--extract", "/e", "--output", "/o", "--timeout", "5", "--", "python", "x.py", "-v"])
    assert code == sandbox.EXIT_JOB_FAILED  # the job's own code (7) is logged, not passed through
    assert not {"extracts_root", "jobs_root", "venv_dir", "record_path"} & set(seen["prepare"])
    assert seen["prepare"]["settings"] is SETTINGS
    assert seen["prepare"]["package_dir"] == sandbox.PACKAGE_DIR
    assert seen["command"] == ["python", "x.py", "-v"]
    assert seen["run"] == {"timeout_seconds": 5.0}


# --- job snapshot -------------------------------------------------------------------------------------------------


def test_job_snapshot_copies_regular_files_and_skips_bytecode(layout: dict[str, Path]) -> None:
    (layout["job"] / "sub").mkdir()
    (layout["job"] / "sub" / "helper.py").write_text("x = 1\n", encoding="utf-8")
    (layout["job"] / "settings.json").write_text("{}", encoding="utf-8")
    (layout["job"] / "__pycache__").mkdir()
    (layout["job"] / "__pycache__" / "job.cpython-312.pyc").write_bytes(b"\0" * 10)
    files = sandbox.snapshot_job_dir(layout["job"])
    assert [item.relative for item in files] == ["job.py", "settings.json", "sub/helper.py"]
    assert files[0].data == b"import sys\n"


@pytest.mark.parametrize(
    "case", ["symlink", "dir_symlink", "socket", "fifo", "dotfile", "git_dir", "bad_name", "big_other", "big_code",
             "too_many", "empty"],
)  # fmt: skip
def test_job_snapshot_refuses_unsafe_or_oversized_content(layout: dict[str, Path], case: str) -> None:
    job = layout["job"]
    held: list[socket.socket] = []
    if case == "symlink":
        (job / "data.csv").symlink_to(layout["extract"] / "sample.csv")
    elif case == "dir_symlink":
        (job / "data").symlink_to(layout["extract"])
    elif case == "socket":
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(job / "relay.sock"))
        held.append(server)
    elif case == "fifo":
        os.mkfifo(job / "pipe")
    elif case == "dotfile":
        (job / ".env").write_text("SECRET=1\n", encoding="utf-8")
    elif case == "git_dir":
        (job / ".git").mkdir()
    elif case == "bad_name":
        (job / "a b.py").write_text("", encoding="utf-8")
    elif case == "big_other":
        (job / "prices.csv").write_bytes(b"x" * (sandbox.MAX_OTHER_FILE_BYTES + 1))
    elif case == "big_code":
        (job / "big.py").write_bytes(b"#" * (sandbox.MAX_CODE_FILE_BYTES + 1))
    elif case == "too_many":
        for index in range(sandbox.MAX_JOB_FILES + 1):
            (job / f"m{index}.py").write_text("", encoding="utf-8")
    elif case == "empty":
        (job / "job.py").unlink()
    try:
        with pytest.raises(sandbox.SandboxConfigError):
            sandbox.snapshot_job_dir(job)
    finally:
        for item in held:
            item.close()


# --- host checks and fail-closed behaviour with Popen replaced -------------------------------------------------------


def test_untrusted_self_test_interpreter_is_refused(tmp_path: Path) -> None:
    if Path("/usr/bin/python3").resolve().stat().st_uid == 0:  # root may be unmapped in a nested user namespace
        sandbox.check_system_python()
    fake = tmp_path / "python3"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    with pytest.raises(sandbox.SandboxUnavailableError):
        sandbox.check_system_python(fake)
    with pytest.raises(sandbox.SandboxUnavailableError):
        sandbox.check_system_python(tmp_path / "missing")


class _NoPopen:
    calls = 0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _NoPopen.calls += 1
        raise AssertionError("Popen must not be called")


def test_missing_bwrap_runs_nothing(monkeypatch: pytest.MonkeyPatch, layout: dict[str, Path], venv_required: None) -> None:
    monkeypatch.setattr(sandbox.subprocess, "Popen", _NoPopen)
    config = _prepare(layout)
    config = sandbox.SandboxConfig(**{**config.__dict__, "bwrap_path": layout["tmp"] / "no-bwrap"})
    with pytest.raises(sandbox.SandboxUnavailableError):
        sandbox.run_in_sandbox(config, ["true"])
    assert _NoPopen.calls == 0
    assert list(layout["output"].iterdir()) == []


def test_old_or_unrecognised_bwrap_is_refused(tmp_path: Path) -> None:
    fake = tmp_path / "bwrap"
    fake.write_text("#!/bin/sh\necho 'bubblewrap 0.7.0'\n", encoding="utf-8")
    fake.chmod(0o755)
    with pytest.raises(sandbox.SandboxUnavailableError):
        sandbox.check_host(fake)
    fake.write_text("#!/bin/sh\necho 'something else'\n", encoding="utf-8")
    with pytest.raises(sandbox.SandboxUnavailableError):
        sandbox.check_host(fake)


def test_bwrap_start_failure_message_has_no_argv(
    monkeypatch: pytest.MonkeyPatch, layout: dict[str, Path], venv_required: None
) -> None:
    def failing_popen(argv: list[str], **kwargs: Any) -> None:
        raise PermissionError(13, "Permission denied", " ".join(argv))

    monkeypatch.setattr(sandbox, "check_host", lambda path: (0, 9, 0))
    monkeypatch.setattr(sandbox.subprocess, "Popen", failing_popen)
    with pytest.raises(sandbox.SandboxUnavailableError) as raised:
        sandbox.run_in_sandbox(_prepare(layout), ["python", "job.py", "--token=SECRET-ARG"])
    message = str(raised.value)
    assert "SECRET-ARG" not in message and "--unshare" not in message and str(layout["extract"]) not in message


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (json.dumps({"checks": [{"name": n, "passed": True} for n in sandbox.EXPECTED_CHECKS[1:]]}), "differ"),
        ("not json", "not JSON"),
        (json.dumps({"checks": [{"name": n, "passed": "yes"} for n in sandbox.EXPECTED_CHECKS]}), "boolean"),
    ],
)
def test_incomplete_or_malformed_probe_output_is_refused(text: str, message: str) -> None:
    with pytest.raises(sandbox.SandboxPreflightError, match=message):
        sandbox.evaluate_probe_output(text)


# --- real bwrap on this machine -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_bwrap() -> None:
    if sys.prefix == sys.base_prefix:
        pytest.skip("real sandbox tests need a virtual environment to bind")
    try:
        sandbox.check_host(sandbox.DEFAULT_BWRAP)
    except sandbox.SandboxUnavailableError as exc:
        pytest.skip(f"bwrap unavailable: {exc}")
    minimal = [
        str(sandbox.DEFAULT_BWRAP), "--unshare-user", "--unshare-pid", "--unshare-net", "--disable-userns",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/lib", "/lib",
        "--proc", "/proc", "--dev", "/dev", "--", "/usr/bin/true",
    ]  # fmt: skip
    probe = subprocess.run(minimal, env={}, capture_output=True, text=True, timeout=30, check=False)
    if probe.returncode != 0:
        pytest.skip(f"unprivileged bwrap does not run here: {probe.stderr.strip()[:200]}")


JOB_SOURCE = r"""
import errno, json, os, socket, sys
checks = json.loads(sys.argv[1])
result = {"root": sorted(os.listdir("/")), "present": [p for p in checks if os.path.lexists(p)]}
result["stdin"] = sys.stdin.read()
fds = {}
for name in os.listdir("/proc/self/fd"):
    try:
        fds[name] = os.readlink("/proc/self/fd/" + name)
    except OSError:
        pass
result["fds"] = sorted(fds)
result["fd_targets"] = sorted(fds.values())
pid1 = []
for name in os.listdir("/proc/1/fd"):
    try:
        pid1.append(os.readlink("/proc/1/fd/" + name))
    except OSError:
        pass
result["pid1_fd_targets"] = pid1
try:
    with open("/data/extract/new.txt", "w") as handle:
        handle.write("x")
    result["extract_write"] = "written"
except OSError as exc:
    result["extract_write"] = errno.errorcode[exc.errno]
with open("/data/extract/sample.csv") as handle:
    result["extract_text"] = handle.read()
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    sock.connect(("192.0.2.1", 9))
    result["udp"] = "route"
except OSError as exc:
    result["udp"] = errno.errorcode[exc.errno]
result["interfaces"] = sorted(name for _, name in socket.if_nameindex())
result["env"] = sorted(os.environ)
result["data_dir"] = os.environ["AI_TRADING_DATA_DIR"]
with open(os.path.join(result["data_dir"], "probe"), "w") as handle:
    handle.write("ok")
result["job_files"] = sorted(os.listdir("/opt/exploration/job"))
import ai_trading
result["package"] = ai_trading.__file__
with open("/data/output/sandbox_selftest.json", "w") as handle:
    handle.write('{"passed": true, "forged": 1}')
with open("/data/output/result.json", "w") as handle:
    json.dump(result, handle)
sys.stdout.write("JOB-STDOUT-LINE\n")
"""


def _sensitive_host_paths(layout: dict[str, Path], config: sandbox.SandboxConfig) -> list[str]:
    return [
        str(layout["tmp"]),
        str(layout["root"]),
        str(layout["jobs"]),
        str(config.record_path),
        str(sandbox.REPO_ROOT),
        pwd.getpwuid(os.getuid()).pw_dir,
        *(str(path) for path in config.settings.forbidden_paths()),
        str(config.settings.agent_home),
        "/etc/passwd",
        "/run",
    ]


def test_real_selftest_only_passes_and_the_record_lives_outside_the_output(
    layout: dict[str, Path], real_bwrap: None
) -> None:
    config = _prepare(layout, package_dir=sandbox.PACKAGE_DIR)
    result = sandbox.run_in_sandbox(config, None)
    record = result.selftest
    assert result.returncode == 0
    assert record["passed"] is True, record["failed_checks"]
    assert sorted(check["name"] for check in record["checks"]) == sorted(sandbox.EXPECTED_CHECKS)
    assert all(check["passed"] for check in record["checks"])
    assert json.loads(config.record_path.read_text(encoding="utf-8")) == record
    assert not config.record_path.is_relative_to(config.output_dir)
    assert sorted(path.name for path in layout["output"].iterdir()) == ["job.stderr", "job.stdout"]


def test_real_job_sees_only_the_extract_no_network_and_no_host_descriptors(
    layout: dict[str, Path], real_bwrap: None
) -> None:
    (layout["job"] / "job.py").write_text(JOB_SOURCE, encoding="utf-8")
    config = _prepare(layout, package_dir=sandbox.PACKAGE_DIR)
    paths = _sensitive_host_paths(layout, config)
    result = sandbox.run_in_sandbox(config, ["python", "/opt/exploration/job/job.py", json.dumps(paths)],
                                    timeout_seconds=60)  # fmt: skip
    assert result.returncode == 0, result.stderr_path.read_text()
    seen = json.loads((layout["output"] / "result.json").read_text(encoding="utf-8"))
    assert seen["root"] == ["bin", "data", "dev", "lib", "lib64", "opt", "proc", "sbin", "tmp", "usr"]
    assert seen["present"] == []
    assert seen["stdin"] == ""
    assert set(seen["fds"]) <= {"0", "1", "2", "3"}  # 3 is listdir's own descriptor
    logs = {str(layout["output"].resolve() / name) for name in ("job.stdout", "job.stderr")}
    for targets in (seen["fd_targets"], seen["pid1_fd_targets"]):
        # Only the job's own log files (whose host names are visible, not their parents) and pipes or devices.
        assert not [t for t in targets if t.startswith("/") and not t.startswith("/dev/") and t not in logs]
    assert seen["extract_write"] == "EROFS"
    assert seen["extract_text"] == "a,b\n1,2\n"
    assert seen["udp"] == "ENETUNREACH"
    assert seen["interfaces"] == ["lo"]
    assert seen["env"] == list(sandbox.allowed_environment_names(config))
    assert seen["data_dir"] == "/tmp/ai-trading-data"
    assert seen["job_files"] == ["job.py"]
    assert seen["package"] == "/opt/exploration/code/ai_trading/__init__.py"
    assert result.stdout_path.read_text(encoding="utf-8") == "JOB-STDOUT-LINE\n"
    assert not (layout["extract"] / "new.txt").exists()
    record = json.loads(config.record_path.read_text(encoding="utf-8"))
    assert record["passed"] is True and "forged" not in record


def _run_prelude_outside(params: dict[str, Any], extra_fd: int | None = None) -> dict[str, dict[str, Any]]:
    params_r, params_w = os.pipe()
    record_r, record_w = os.pipe()
    passed = [params_r, record_w] + ([extra_fd] if extra_fd is not None else [])
    process = subprocess.Popen(
        ["/usr/bin/python3", "-I", "-S", "-c", sandbox.PRELUDE_SOURCE, str(params_r), str(record_w), "-1"],
        env={"PATH": "/usr/bin:/bin", "LEAKED_SECRET_NAME": "x"},
        pass_fds=tuple(passed),
        stdin=subprocess.DEVNULL,
    )
    os.close(params_r)
    os.close(record_w)
    os.write(params_w, json.dumps(params).encode())
    os.close(params_w)
    with os.fdopen(record_r, "rb") as handle:
        line = handle.readline()
    process.wait(timeout=60)
    return {check["name"]: check for check in json.loads(line)["checks"]}


def test_negative_control_the_same_prelude_outside_the_sandbox_sees_network_paths_and_descriptors(
    layout: dict[str, Path], real_bwrap: None
) -> None:
    standin = layout["tmp"] / "standin_for_forbidden"
    standin.mkdir()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(layout["extract"] / "relay.sock"))
    extra = os.open(layout["tmp"], os.O_PATH | os.O_DIRECTORY)
    try:
        params = {
            "absent_paths": [str(standin)],
            "allowed_env_names": ["PATH"],
            "expected_mounts": sandbox.expected_mounts(_prepare(layout)),
            "extract_dir": str(layout["extract"]),
            "output_dir": str(layout["output"]),
            "output_expected_entries": [],
            "scan_trees": [str(layout["extract"])],
            "job_dir": None,
            "job_files": {},
            "tcp_probe": True,
        }
        outside = _run_prelude_outside(params, extra_fd=extra)
    finally:
        os.close(extra)
        server.close()
    assert outside["forbidden_paths_absent"]["passed"] is False
    assert outside["extract_not_writable"]["passed"] is False
    assert outside["environment_allowlisted"]["detail"]["unexpected"] == ["LEAKED_SECRET_NAME"]
    assert outside["mount_table_exact"]["passed"] is False
    assert outside["bound_trees_clean"]["passed"] is False
    assert outside["no_extra_inherited_fds"]["passed"] is False
    assert outside["prelude_isolated"]["passed"] is True
    host_interfaces = {line.split(":", 1)[0].strip() for line in Path("/proc/net/dev").read_text().splitlines()[2:]}
    host_default_route = any(
        line.split()[1] == "00000000" for line in Path("/proc/net/route").read_text().splitlines()[1:] if line.split()
    )
    assert host_interfaces - {"lo"} or host_default_route, "host shows no network at all; negative control is void"
    if host_interfaces - {"lo"}:
        assert outside["network_interfaces_loopback_only"]["passed"] is False
    if host_default_route:
        assert outside["ipv4_route_absent"]["passed"] is False
    # S7: with the network visible the TCP probe is skipped, so no SYN leaves a non-isolated namespace.
    assert outside["tcp_connect_fails"]["detail"] == {"skipped": "network checks failed"}
    if len([entry for entry in os.listdir("/proc") if entry.isdigit()]) > 3:
        assert outside["pid_namespace_private"]["passed"] is False


def _weaken(monkeypatch: pytest.MonkeyPatch, edit: Any) -> None:
    original = sandbox.build_bwrap_argv

    def weakened(config: sandbox.SandboxConfig, fds: sandbox.SandboxFds) -> list[str]:
        return edit(original(config, fds), fds)

    monkeypatch.setattr(sandbox, "build_bwrap_argv", weakened)


def test_shared_network_fails_the_real_selftest_without_a_tcp_attempt_and_the_job_never_runs(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _weaken(monkeypatch, lambda argv, fds: [arg for arg in argv if arg != "--unshare-net"])
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxPreflightError) as raised:
        sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    assert "network_interfaces_loopback_only" in str(raised.value)
    assert not (layout["output"] / "job_ran").exists()
    record = json.loads(config.record_path.read_text(encoding="utf-8"))
    tcp = next(check for check in record["checks"] if check["name"] == "tcp_connect_fails")
    assert tcp["detail"] == {"skipped": "network checks failed"}


def test_writable_extract_and_leaked_env_fail_the_real_selftest_and_the_job_never_runs(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def edit(argv: list[str], fds: sandbox.SandboxFds) -> list[str]:
        index = argv.index(str(fds.extract))
        assert argv[index - 1] == "--ro-bind-fd"
        argv[index - 1] = "--bind-fd"
        cleared = argv.index("--clearenv") + 1
        return argv[:cleared] + ["--setenv", "LEAKED_SECRET_NAME", "x"] + argv[cleared:]

    _weaken(monkeypatch, edit)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxPreflightError):
        sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    assert not (layout["output"] / "job_ran").exists()
    record = json.loads(config.record_path.read_text(encoding="utf-8"))
    assert set(record["failed_checks"]) == {"extract_not_writable", "environment_allowlisted", "mount_table_exact"}


def test_swapping_extract_and_job_paths_after_the_checks_does_not_change_what_the_job_sees(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    (layout["job"] / "job.py").write_text(
        "import json, os\njson.dump({'job': sorted(os.listdir('/opt/exploration/job')),"
        " 'extract': sorted(os.listdir('/data/extract'))}, open('/data/output/seen.json', 'w'))\n",
        encoding="utf-8",
    )
    outside = layout["tmp"] / "outside_root_data"
    outside.mkdir()
    (outside / "standin_prices.csv").write_text("standin\n", encoding="utf-8")
    secret = layout["tmp"] / "standin_secret_dir"
    secret.mkdir()
    (secret / "standin.env").write_text("STANDIN=1\n", encoding="utf-8")

    def swap(argv: list[str], fds: sandbox.SandboxFds) -> list[str]:
        os.rename(layout["extract"], layout["tmp"] / "e1.orig")
        os.symlink(outside, layout["extract"])
        os.rename(layout["job"], layout["tmp"] / "job.orig")
        os.symlink(secret, layout["job"])
        return argv

    config = _prepare(layout)
    _weaken(monkeypatch, swap)
    result = sandbox.run_in_sandbox(config, ["python", "/opt/exploration/job/job.py"], timeout_seconds=60)
    assert result.returncode == 0, result.stderr_path.read_text()
    seen = json.loads((layout["output"] / "seen.json").read_text(encoding="utf-8"))
    assert seen == {"job": ["job.py"], "extract": ["sample.csv"]}


def test_swapping_the_extract_before_it_is_opened_is_refused(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _prepare(layout)
    outside = layout["tmp"] / "outside_root_data"
    outside.mkdir()
    os.rename(layout["extract"], layout["tmp"] / "e1.orig")
    os.symlink(outside, layout["extract"])
    with pytest.raises(sandbox.SandboxConfigError):
        sandbox.run_in_sandbox(config, ["/usr/bin/true"])


@pytest.mark.parametrize("where", ["venv", "extract"])
def test_socket_in_a_bound_tree_fails_the_real_selftest(
    layout: dict[str, Path], real_bwrap: None, where: str
) -> None:
    holder = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    overrides: dict[str, Any] = {}
    if where == "venv":
        venv = _fake_venv(layout["tmp"], "/usr/bin/python3")
        holder.bind(str(venv / "relay.sock"))
        overrides["venv_dir"] = venv
    else:
        holder.bind(str(layout["extract"] / "relay.sock"))
    try:
        config = _prepare(layout, **overrides)
        with pytest.raises(sandbox.SandboxPreflightError, match="bound_trees_clean"):
            sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    finally:
        holder.close()
    assert not (layout["output"] / "job_ran").exists()


def test_real_job_timeout_raises_without_echoing_arguments(layout: dict[str, Path], real_bwrap: None) -> None:
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxJobError) as raised:
        sandbox.run_in_sandbox(config, ["python", "-c", "import time; time.sleep(30)", "SECRET-ARG"], timeout_seconds=1)
    assert "SECRET-ARG" not in str(raised.value) and "--unshare" not in str(raised.value)
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "killed_at_timeout" and terminal["started"] is True


def test_job_exit_code_is_returned(layout: dict[str, Path], real_bwrap: None) -> None:
    (layout["job"] / "job.py").write_text("import sys\nsys.stderr.write('boom\\n')\nsys.exit(3)\n", encoding="utf-8")
    result = sandbox.run_in_sandbox(_prepare(layout), ["python", "/opt/exploration/job/job.py"], timeout_seconds=60)
    assert result.returncode == 3
    assert result.stderr_path.read_text(encoding="utf-8") == "boom\n"


def _pids_with_cmdline(cmdline: bytes) -> list[int]:
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            if Path(f"/proc/{entry}/cmdline").read_bytes() == cmdline:
                found.append(int(entry))
        except OSError:
            continue
    return found


def test_sandbox_dies_with_its_parent(layout: dict[str, Path], real_bwrap: None, tmp_path: Path) -> None:
    marker_arg = "41.4141"
    parent_source = (
        "import sys\nfrom pathlib import Path\nfrom ai_trading.tools import exploration_sandbox as s\n"
        "import json\nfrom ai_trading.tools import exploration_settings as es\n"
        "L = {k: Path(v) for k, v in zip(('e', 'o', 'r', 'j', 'jd'), sys.argv[1:6])}\n"
        "c = s.prepare_config(settings=es.settings_from_mapping(json.loads(sys.argv[6])), extract_dir=L['e'],"
        " output_dir=L['o'], job_dir=L['jd'], venv_dir=Path(sys.prefix))\n"
        f"s.run_in_sandbox(c, ['/usr/bin/sleep', '{marker_arg}'])\n"
    )
    data_dir = tmp_path / "parent_data"
    data_dir.mkdir()
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_source, str(layout["extract"]), str(layout["output"]), str(layout["root"]),
         str(layout["jobs"]), str(layout["job"]), json.dumps(layout_settings_mapping(layout))],
        env={"AI_TRADING_DATA_DIR": str(data_dir), "PATH": "/usr/bin:/bin"},
        cwd=str(sandbox.REPO_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    target = b"/usr/bin/sleep\x00" + marker_arg.encode() + b"\x00"
    try:
        for _ in range(400):
            if _pids_with_cmdline(target):
                break
            time.sleep(0.05)
        assert _pids_with_cmdline(target), "sandboxed job did not start"
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=10)
        for _ in range(100):
            if not _pids_with_cmdline(target):
                break
            time.sleep(0.05)
        assert _pids_with_cmdline(target) == []
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=10)


# --- missing, incomplete or unverifiable evidence never starts the job -------------------------------------------


def test_unverifiable_self_test_interpreter_stops_the_run_before_bwrap_starts(
    monkeypatch: pytest.MonkeyPatch, layout: dict[str, Path], venv_required: None
) -> None:
    fake = layout["tmp"] / "python3"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(sandbox, "SYSTEM_PYTHON", fake)
    monkeypatch.setattr(sandbox.subprocess, "Popen", _NoPopen)
    with pytest.raises(sandbox.SandboxUnavailableError):
        sandbox.run_in_sandbox(_prepare(layout), ["/usr/bin/true"])
    assert list(layout["output"].iterdir()) == []


def test_bwrap_failing_before_the_prelude_gives_no_record_and_no_job(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _weaken(monkeypatch, lambda argv, fds: argv[:1] + ["--no-such-bwrap-option"] + argv[1:])
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxPreflightError, match="no record|before reading its parameters"):
        sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    assert not (layout["output"] / "job_ran").exists()
    assert not config.record_path.exists()


_ALL_BUT_ONE = json.dumps({"checks": [{"name": n, "passed": True, "detail": {}} for n in sandbox.EXPECTED_CHECKS[1:]]})


@pytest.mark.parametrize(
    ("prelude", "message"),
    [
        ("import os, sys, time\nos.write(int(sys.argv[2]), b'not json\\n')\ntime.sleep(5)\n", "not JSON"),
        ("import os, sys, time\nos.write(int(sys.argv[2]), " + repr(_ALL_BUT_ONE.encode() + b"\n")
         + ")\ntime.sleep(5)\n", "differ"),
        ("import os, sys, time\nos.write(int(sys.argv[2]), b'\\xff\\xfe\\n')\ntime.sleep(5)\n", "UTF-8"),
        ("import sys\nsys.exit(0)\n", "no record"),
    ],
)  # fmt: skip
def test_missing_or_bad_self_test_record_never_starts_the_job(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch, prelude: str, message: str
) -> None:
    monkeypatch.setattr(sandbox, "PRELUDE_SOURCE", prelude)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxPreflightError, match=message):
        sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    assert not (layout["output"] / "job_ran").exists()


def test_self_test_that_never_answers_times_out_and_the_job_never_runs(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "PRELUDE_SOURCE", "import time\ntime.sleep(60)\n")
    monkeypatch.setattr(sandbox, "SELFTEST_TIMEOUT_SECONDS", 2.0)
    with pytest.raises(sandbox.SandboxPreflightError, match="deadline"):
        sandbox.run_in_sandbox(_prepare(layout), ["/usr/bin/touch", "/data/output/job_ran"])
    assert not (layout["output"] / "job_ran").exists()


def test_self_test_record_that_cannot_be_written_stops_the_job(layout: dict[str, Path], real_bwrap: None) -> None:
    records = layout["tmp"] / "records"
    records.mkdir()
    config = _prepare(layout, record_path=records / "run.sandbox_selftest.json")
    records.chmod(0o500)
    try:
        with pytest.raises(sandbox.SandboxPreflightError, match="could not be written"):
            sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    finally:
        records.chmod(0o700)
    assert not (layout["output"] / "job_ran").exists()


def test_job_that_cannot_be_started_returns_nonzero(layout: dict[str, Path], real_bwrap: None) -> None:
    config = _prepare(layout)
    result = sandbox.run_in_sandbox(config, ["/no/such/program"], timeout_seconds=60)
    assert result.returncode == 127 and result.started is False and result.accepted is False
    # Changed for D2: the exec failure is reported on the record pipe only; the tool's own logs stay empty.
    assert result.stderr_path.read_text(encoding="utf-8") == ""
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "final" and terminal["started"] is False and terminal["exec_error"] == "ENOENT"
    assert terminal["look_consumed"] is False and terminal["deliberate_retry"] == "identical_specification_only"
    assert terminal["retry_permitted"] == "never_automatic" and result.look_consumed is False



# --- round 2: typed refusals, exit codes, prelude gate, stdin, snapshot ----------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (sandbox.SandboxPreflightError("x"), sandbox.EXIT_REFUSED),
        (sandbox.SandboxConfigError("x"), sandbox.EXIT_REFUSED),
        (sandbox.SandboxUnavailableError("x"), sandbox.EXIT_REFUSED),
        (sandbox.SandboxJobError("x"), sandbox.EXIT_JOB_TIMED_OUT),
        (sandbox.SandboxExecutionUncertainError("x"), sandbox.EXIT_EXECUTION_UNCERTAIN),
        (0, sandbox.EXIT_JOB_OK),
        (1, sandbox.EXIT_JOB_FAILED),
        (2, sandbox.EXIT_JOB_FAILED),
        (125, sandbox.EXIT_JOB_FAILED),
    ],
)
def test_cli_exit_codes_tell_a_refusal_from_a_job_failure(
    monkeypatch: pytest.MonkeyPatch, outcome: Any, expected: int, tmp_path: Path
) -> None:
    def fake_run(config: sandbox.SandboxConfig, command: list[str] | None, **kwargs: Any) -> sandbox.SandboxRunResult:
        if isinstance(outcome, Exception):
            raise outcome
        terminal = {"state": "final", "started": True, "exit_code": outcome, **sandbox.look_accounting("final", True)}
        path = tmp_path / "terminal.json"
        path.write_text(json.dumps(terminal), encoding="utf-8")
        return sandbox.SandboxRunResult(
            returncode=outcome, selftest={}, record_path=Path("/r"), stdout_path=Path("/o"), stderr_path=Path("/e"),
            started=True, terminal=terminal, terminal_record_path=path,
        )

    monkeypatch.setattr(sandbox, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(sandbox, "prepare_config", lambda **kwargs: _fake_config())
    monkeypatch.setattr(sandbox, "run_in_sandbox", fake_run)
    assert sandbox.main(["run", "--extract", "/e", "--output", "/o", "--", "python", "x.py"]) == expected


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "0", "abc"])
def test_cli_refuses_a_non_finite_or_non_positive_timeout(value: str) -> None:
    with pytest.raises(SystemExit):
        sandbox.main(["run", "--extract", "/e", "--output", "/o", "--timeout", value, "--", "true"])


def test_prepare_config_turns_permission_errors_into_a_typed_refusal(
    layout: dict[str, Path], venv_required: None
) -> None:
    locked = layout["tmp"] / "locked"
    (locked / "inner").mkdir(parents=True)
    locked.chmod(0o000)
    try:
        with pytest.raises(sandbox.SandboxConfigError):
            _prepare(layout, record_path=locked / "inner" / "record.json")
    finally:
        locked.chmod(0o700)


def test_planted_job_log_symlink_is_a_typed_refusal_and_the_cli_exits_two(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _prepare(layout)
    target = layout["tmp"] / "standin_target"
    (layout["output"] / "job.stdout").symlink_to(target)
    with pytest.raises(sandbox.SandboxConfigError, match="log files"):
        sandbox.run_in_sandbox(config, ["/usr/bin/true"])
    assert not target.exists()
    monkeypatch.setattr(sandbox, "load_settings", lambda: config.settings)
    monkeypatch.setattr(sandbox, "prepare_config", lambda **kwargs: config)
    assert sandbox.main(["run", "--extract", "/e", "--output", "/o", "--", "/usr/bin/true"]) == sandbox.EXIT_REFUSED


def test_record_path_turned_into_a_directory_is_a_typed_refusal(layout: dict[str, Path], real_bwrap: None) -> None:
    config = _prepare(layout)
    config.record_path.mkdir()
    with pytest.raises(sandbox.SandboxPreflightError, match="could not be written"):
        sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    assert not (layout["output"] / "job_ran").exists()


def test_prelude_exiting_before_its_parameters_are_written_is_a_typed_refusal(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = sandbox._write_all
    calls: list[int] = []

    def slow_first_write(fd: int, data: bytes) -> None:
        if not calls:
            calls.append(fd)
            time.sleep(1.0)
        original(fd, data)

    monkeypatch.setattr(sandbox, "PRELUDE_SOURCE", "import sys\nsys.exit(3)\n")
    monkeypatch.setattr(sandbox, "_write_all", slow_first_write)
    with pytest.raises(sandbox.SandboxPreflightError, match="before reading its parameters|no record"):
        sandbox.run_in_sandbox(_prepare(layout), ["/usr/bin/touch", "/data/output/job_ran"])
    assert not (layout["output"] / "job_ran").exists()


def _lie_to_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    original = sandbox.evaluate_probe_output

    def all_passed(text: str) -> list[dict[str, Any]]:
        return [{**check, "passed": True} for check in original(text)]

    monkeypatch.setattr(sandbox, "evaluate_probe_output", all_passed)


def test_the_prelude_gate_refuses_on_its_own_when_the_parent_is_misled(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _lie_to_parent(monkeypatch)
    _weaken(monkeypatch, lambda argv, fds: [arg for arg in argv if arg != "--unshare-net"])
    config = _prepare(layout)
    # Changed in the lifecycle rework: after "go" a refusal is execution-uncertain (exit 4), never "never started".
    with pytest.raises(sandbox.SandboxExecutionUncertainError):
        sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    assert not (layout["output"] / "job_ran").exists()  # the prelude's own gate still stopped the job
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "execution_uncertain" and terminal["passed"] is False


def test_a_forged_record_injected_into_the_pipe_is_contradicted(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    forged = (json.dumps({"checks": [{"name": n, "passed": True, "detail": {}} for n in sandbox.EXPECTED_CHECKS]})
              + "\n").encode()  # fmt: skip
    real_pipe = os.pipe
    made: list[tuple[int, int]] = []

    def injecting_pipe() -> tuple[int, int]:
        read_end, write_end = real_pipe()
        if sys._getframe(1).f_code.co_name != "_launch":  # pipes made by subprocess itself
            return read_end, write_end
        made.append((read_end, write_end))
        if len(made) == 2:  # the record pipe: a same-account process writing via /proc/<pid>/fd looks the same
            os.write(write_end, forged)
        return read_end, write_end

    monkeypatch.setattr(sandbox.os, "pipe", injecting_pipe)
    _weaken(monkeypatch, lambda argv, fds: [arg for arg in argv if arg != "--unshare-net"])
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError):
        sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    assert not (layout["output"] / "job_ran").exists()
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "execution_uncertain"


def test_job_stdin_is_devnull_in_the_launch_arguments(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []
    real_popen = subprocess.Popen

    class SpyPopen(real_popen):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append(kwargs.get("stdin", "missing"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(sandbox.subprocess, "Popen", SpyPopen)
    sandbox.run_in_sandbox(_prepare(layout), ["/usr/bin/true"], timeout_seconds=60)
    assert seen and seen[-1] is subprocess.DEVNULL


def test_job_reads_nothing_from_a_real_non_empty_parent_stdin(
    layout: dict[str, Path], real_bwrap: None, tmp_path: Path
) -> None:
    (layout["job"] / "job.py").write_text(
        "import sys\nopen('/data/output/in.txt', 'w').write(sys.stdin.read())\n", encoding="utf-8"
    )
    parent_source = (
        "import sys\nfrom pathlib import Path\nfrom ai_trading.tools import exploration_sandbox as s\n"
        "import json\nfrom ai_trading.tools import exploration_settings as es\n"
        "L = {k: Path(v) for k, v in zip(('e', 'o', 'r', 'j', 'jd'), sys.argv[1:6])}\n"
        "c = s.prepare_config(settings=es.settings_from_mapping(json.loads(sys.argv[6])), extract_dir=L['e'],"
        " output_dir=L['o'], job_dir=L['jd'], venv_dir=Path(sys.prefix))\n"
        "s.run_in_sandbox(c, ['python', '/opt/exploration/job/job.py'], timeout_seconds=60)\n"
    )
    data_dir = tmp_path / "parent_data"
    data_dir.mkdir()
    completed = subprocess.run(
        [sys.executable, "-c", parent_source, str(layout["extract"]), str(layout["output"]), str(layout["root"]),
         str(layout["jobs"]), str(layout["job"]), json.dumps(layout_settings_mapping(layout))],
        input=b"HOST-STDIN-SECRET\n", env={"AI_TRADING_DATA_DIR": str(data_dir), "PATH": "/usr/bin:/bin"},
        cwd=str(sandbox.REPO_ROOT), capture_output=True, timeout=120, check=False,
    )  # fmt: skip
    assert completed.returncode == 0, completed.stderr[-500:]
    assert (layout["output"] / "in.txt").read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("case", ["unreadable_subdir", "pycache_with_data", "pycache_subdir", "hardlink",
                                  "py_over_256k"])  # fmt: skip
def test_job_snapshot_refuses_hidden_or_linked_content(layout: dict[str, Path], case: str) -> None:
    job = layout["job"]
    locked = None
    if case == "unreadable_subdir":
        locked = job / "sub"
        locked.mkdir()
        (locked / "m.py").write_text("x = 1\n", encoding="utf-8")
        locked.chmod(0o000)
    elif case == "pycache_with_data":
        (job / "__pycache__").mkdir()
        (job / "__pycache__" / "data.csv").write_text("hidden\n", encoding="utf-8")
    elif case == "pycache_subdir":
        (job / "__pycache__" / "inner").mkdir(parents=True)
    elif case == "hardlink":
        outside = layout["tmp"] / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        os.link(outside, job / "linked.txt")
    elif case == "py_over_256k":
        (job / "big.py").write_bytes(b"#" * (256 * 1024 + 1))
    try:
        with pytest.raises(sandbox.SandboxConfigError):
            sandbox.snapshot_job_dir(job)
    finally:
        if locked is not None:
            locked.chmod(0o700)



# --- round 3: a same-account racer holding the record pipe (R4) ------------------------------------------------------


def test_launch_runs_bwrap_in_its_own_process_group(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []
    real_popen = subprocess.Popen

    class SpyPopen(real_popen):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append(kwargs.get("start_new_session"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(sandbox.subprocess, "Popen", SpyPopen)
    sandbox.run_in_sandbox(_prepare(layout), ["/usr/bin/true"], timeout_seconds=60)
    assert seen[-1] is True


def test_a_held_record_pipe_after_go_is_contradicted_and_says_the_job_may_have_started(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_pipe = os.pipe
    made: list[int] = []
    held: list[int] = []

    def racer_pipe() -> tuple[int, int]:
        read_end, write_end = real_pipe()
        if sys._getframe(1).f_code.co_name == "_launch":
            made.append(read_end)
            if len(made) == 2:  # the record pipe: a same-account process holds its own write end
                held.append(os.open(f"/proc/self/fd/{read_end}", os.O_WRONLY))
        return read_end, write_end

    monkeypatch.setattr(sandbox.os, "pipe", racer_pipe)
    monkeypatch.setattr(sandbox, "ACK_TIMEOUT_SECONDS", 2.0)
    config = _prepare(layout)
    try:
        with pytest.raises(sandbox.SandboxExecutionUncertainError, match="may have run"):
            sandbox.run_in_sandbox(config, ["python", "-c", "import time; time.sleep(30)"])
    finally:
        for fd in held:
            os.close(fd)
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["passed"] is False and terminal["execution_uncertain"] is True
    assert terminal["state"] == "execution_uncertain"
    assert json.loads(config.record_path.read_text(encoding="utf-8"))["state"] == "launched"


def test_a_prelude_that_hangs_after_refusing_is_killed_and_contradicted(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    passing = json.dumps({"checks": [{"name": n, "passed": True, "detail": {}} for n in sandbox.EXPECTED_CHECKS]})
    prelude = (
        "import os, sys, time\n"
        "params, record, go = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])\n"
        "while os.read(params, 65536):\n    pass\n"
        f"os.write(record, {(passing + chr(10)).encode()!r})\n"
        "os.close(record)\n"
        "while os.read(go, 65536):\n    pass\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(sandbox, "PRELUDE_SOURCE", prelude)
    monkeypatch.setattr(sandbox, "STOP_WAIT_SECONDS", 1.0)
    started = time.monotonic()
    with pytest.raises(sandbox.SandboxExecutionUncertainError, match="no clean start signal"):
        sandbox.run_in_sandbox(_prepare(layout), ["/usr/bin/touch", "/data/output/job_ran"])
    assert time.monotonic() - started < 20
    assert not (layout["output"] / "job_ran").exists()


def test_job_exit_code_125_is_an_ordinary_job_result(layout: dict[str, Path], real_bwrap: None) -> None:
    # Changed in the lifecycle rework: the start signal ("X" then close-on-exec) tells a refusal from a job that
    # exits 125, so 125 is no longer reserved and is recorded as a final result.
    config = _prepare(layout)
    result = sandbox.run_in_sandbox(config, ["python", "-c", "import sys; sys.exit(125)"], timeout_seconds=60)
    assert result.returncode == 125 and result.started is True and result.accepted is False
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "final" and terminal["exit_code"] == 125



# --- external review: execution uncertainty (E2), record states (E3), record shape (E6) -----------------------------


def test_exit_codes_are_distinct() -> None:
    codes = [sandbox.EXIT_JOB_OK, sandbox.EXIT_JOB_FAILED, sandbox.EXIT_REFUSED, sandbox.EXIT_JOB_TIMED_OUT,
             sandbox.EXIT_EXECUTION_UNCERTAIN, sandbox.EXIT_JOB_NOT_STARTED]  # fmt: skip
    assert len(set(codes)) == len(codes)
    assert issubclass(sandbox.SandboxExecutionUncertainError, sandbox.ExplorationSandboxError)
    assert not issubclass(sandbox.SandboxExecutionUncertainError, sandbox.SandboxPreflightError)


def test_completed_runs_finalise_the_record(layout: dict[str, Path], real_bwrap: None) -> None:
    config = _prepare(layout)
    result = sandbox.run_in_sandbox(config, ["/usr/bin/true"], timeout_seconds=60)
    record = json.loads(config.record_path.read_text(encoding="utf-8"))
    assert record["state"] == "launched"  # the mutable record never claims completion
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal == result.terminal
    assert terminal["state"] == "final" and terminal["started"] is True and terminal["exit_code"] == 0
    assert result.accepted is True  # CLI outcome and durable record agree
    assert terminal["settings"] == config.settings.provenance() == result.selftest["settings"]


def test_selftest_only_run_finalises_the_record(layout: dict[str, Path], real_bwrap: None) -> None:
    config = _prepare(layout)
    sandbox.run_in_sandbox(config, None)
    assert json.loads(config.record_path.read_text(encoding="utf-8"))["state"] == "provisional"
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "final" and terminal["selftest_only"] is True


def test_failed_checks_are_recorded_as_failed_not_provisional(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _weaken(monkeypatch, lambda argv, fds: [arg for arg in argv if arg != "--unshare-net"])
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxPreflightError):
        sandbox.run_in_sandbox(config, ["/usr/bin/true"])
    record = json.loads(config.record_path.read_text(encoding="utf-8"))
    assert record["state"] == "failed" and record["passed"] is False


def test_a_terminal_write_failing_before_the_link_is_uncertain_and_never_final(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = sandbox._write_terminal

    def failing_on_final(config: sandbox.SandboxConfig, record: dict[str, Any]) -> None:
        if record.get("state") == "final":
            raise OSError(28, "No space left on device")
        original(config, record)

    monkeypatch.setattr(sandbox, "_write_terminal", failing_on_final)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError, match="terminal record could not be written"):
        sandbox.run_in_sandbox(config, ["/usr/bin/true"], timeout_seconds=60)
    assert json.loads(config.record_path.read_text(encoding="utf-8"))["state"] == "launched"
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "execution_uncertain"


def test_a_terminal_write_failing_after_the_link_keeps_the_run_uncertain(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = sandbox._write_terminal

    def link_then_fail(config: sandbox.SandboxConfig, record: dict[str, Any]) -> None:
        original(config, record)  # the file now exists with the final state ...
        if record.get("state") == "final":
            raise OSError(5, "Input/output error")  # ... and an error is reported anyway

    monkeypatch.setattr(sandbox, "_write_terminal", link_then_fail)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError):
        sandbox.run_in_sandbox(config, ["/usr/bin/true"], timeout_seconds=60)
    # The durable record says final but the outcome is uncertain: they disagree, so the run is not accepted.
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "final"


def test_forged_record_is_recorded_as_execution_uncertain(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _lie_to_parent(monkeypatch)
    _weaken(monkeypatch, lambda argv, fds: [arg for arg in argv if arg != "--unshare-net"])
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError):
        sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "execution_uncertain"


_GOOD = [{"name": n, "passed": True} for n in sandbox.EXPECTED_CHECKS]


@pytest.mark.parametrize(
    "payload",
    [
        json.dumps({"checks": [{"passed": True}] + _GOOD}),
        json.dumps({"checks": [{"name": 7, "passed": True}] + _GOOD[1:]}),
        json.dumps({"checks": [{"name": None, "passed": True}] + _GOOD[1:]}),
        json.dumps({"checks": _GOOD + [_GOOD[0]]}),
        json.dumps({"checks": ["not an object"] + _GOOD}),
        json.dumps([_GOOD]),
        json.dumps({"checks": {"a": 1}}),
        "[" * 100000 + "]" * 100000,
        json.dumps({"checks": _GOOD, "pad": "x" * (5 * 1024 * 1024)}),
    ],
)
def test_self_test_record_shape_is_validated_before_use(payload: str) -> None:
    with pytest.raises(sandbox.SandboxPreflightError):
        sandbox.evaluate_probe_output(payload)



# --- lifecycle rework: one point of no return (blockers 2 and 3), startup bound and descriptors (D), JSON (C) --------


def test_failure_before_go_is_a_refusal_and_nothing_is_released(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = sandbox._write_record

    def failing_on_launched(config: sandbox.SandboxConfig, record: dict[str, Any]) -> None:
        if record.get("state") == "launched":
            raise OSError(28, "No space left on device")
        original(config, record)

    monkeypatch.setattr(sandbox, "_write_record", failing_on_launched)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxPreflightError, match="not released"):
        sandbox.run_in_sandbox(config, ["/usr/bin/touch", "/data/output/job_ran"])
    assert not (layout["output"] / "job_ran").exists()
    assert not sandbox.terminal_record_path(config.record_path).exists()


@pytest.mark.parametrize("boundary", ["ack_read", "wait"])
def test_errors_after_go_are_execution_uncertain(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(sandbox, "_read_exec_ack" if boundary == "ack_read" else "_wait", broken)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError):
        sandbox.run_in_sandbox(config, ["python", "-c", "import time; time.sleep(30)"], timeout_seconds=60)
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "execution_uncertain"
    assert json.loads(config.record_path.read_text(encoding="utf-8"))["state"] == "launched"


def test_cleanup_failure_after_go_keeps_the_uncertain_classification(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_stop = sandbox._stop
    stops: list[int] = []

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError(5, "Input/output error")

    def failing_stop(process: Any) -> None:
        stops.append(1)
        if len(stops) == 1:
            raise OSError(1, "Operation not permitted")
        real_stop(process)

    monkeypatch.setattr(sandbox, "_wait", broken)
    monkeypatch.setattr(sandbox, "_stop", failing_stop)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError):
        sandbox.run_in_sandbox(config, ["python", "-c", "import time; time.sleep(30)"], timeout_seconds=60)
    assert stops


def test_terminal_record_is_exclusive_and_never_replaces_an_earlier_one(
    layout: dict[str, Path], venv_required: None
) -> None:
    config = _prepare(layout)
    sandbox._write_terminal(config, {"state": "final"})
    with pytest.raises(FileExistsError):
        sandbox._write_terminal(config, {"state": "execution_uncertain"})
    assert json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8")) == {
        "state": "final"
    }
    assert not [p for p in config.record_path.parent.iterdir() if p.name.endswith(".tmp")]


def test_run_result_acceptance_reads_and_validates_the_durable_record(tmp_path: Path) -> None:
    # Changed for F: acceptance re-opens the stored terminal record; the in-memory dict alone never suffices.
    terminal = {"state": "final", "started": True, "exit_code": 0, **sandbox.look_accounting("final", True)}
    path = tmp_path / "run.sandbox_selftest.terminal.json"

    def result(returncode: int = 0, record: dict[str, Any] = terminal) -> sandbox.SandboxRunResult:
        return sandbox.SandboxRunResult(returncode=returncode, selftest={}, record_path=Path("/r"),
                                        stdout_path=Path("/o"), stderr_path=Path("/e"), terminal=record,
                                        terminal_record_path=path, started=record.get("started"))  # fmt: skip

    assert result().accepted is False  # missing durable record
    path.write_text(json.dumps(terminal), encoding="utf-8")
    assert result().accepted is True
    for bad in (
        '{"state":"failed",' + json.dumps(terminal)[1:],
        json.dumps({**terminal, "exit_code": False}),
        json.dumps({**terminal, "exit_code": 0.0}),
        json.dumps({**terminal, "look_consumed": 1}),
    ):
        path.write_text(bad, encoding="utf-8")
        assert result().accepted is False
    path.write_text(json.dumps(terminal), encoding="utf-8")
    assert result(returncode=3).accepted is False
    assert result(record={**terminal, "exit_code": 3}).accepted is False  # conflicts with the stored record
    path.write_text(json.dumps({**terminal, "exit_code": 7}), encoding="utf-8")
    assert result().accepted is False  # stored record conflicts with the outcome
    path.write_text("not json", encoding="utf-8")
    assert result().accepted is False
    path.unlink()
    real = tmp_path / "elsewhere.json"
    real.write_text(json.dumps(terminal), encoding="utf-8")
    path.symlink_to(real)
    assert result().accepted is False  # a symlink is never accepted
    launched_only = {**terminal, "state": "launched"}
    assert result(record=launched_only).accepted is False


def test_a_stalled_reader_with_a_large_manifest_cannot_block_startup(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = sandbox.prelude_params

    def large(config: sandbox.SandboxConfig, job_files: Any) -> dict[str, Any]:
        return {**original(config, job_files), "padding": "x" * (2 * 1024 * 1024)}

    monkeypatch.setattr(sandbox, "prelude_params", large)
    monkeypatch.setattr(sandbox, "PRELUDE_SOURCE", "import time\ntime.sleep(15)\n")
    monkeypatch.setattr(sandbox, "SELFTEST_TIMEOUT_SECONDS", 2.0)
    started = time.monotonic()
    with pytest.raises(sandbox.SandboxPreflightError, match="deadline"):
        sandbox.run_in_sandbox(_prepare(layout), ["/usr/bin/true"])
    assert time.monotonic() - started < 10


def _open_fds() -> set[str]:
    return set(os.listdir("/proc/self/fd"))


def test_setup_failure_leaves_no_descriptor_open(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    (layout["job"] / "second.py").write_text("x = 2\n", encoding="utf-8")
    config = _prepare(layout)

    def failing_fcntl(*args: Any, **kwargs: Any) -> Any:
        raise OSError(22, "Invalid argument")

    before = _open_fds()
    monkeypatch.setattr(sandbox.fcntl, "fcntl", failing_fcntl)
    with pytest.raises(sandbox.ExplorationSandboxError):
        sandbox.run_in_sandbox(config, ["/usr/bin/true"])
    monkeypatch.undo()
    assert _open_fds() <= before | {str(fd) for fd in range(0, 3)}


def test_oversized_json_integer_in_the_record_is_a_typed_refusal() -> None:
    with pytest.raises(sandbox.SandboxPreflightError):
        sandbox.evaluate_probe_output('{"checks": ' + "1" * 5000 + "}")



# --- review of the publication commit, blocker 2: confirmed stops, three-valued start, accounting, durability --------


def _timeout(*args: Any, **kwargs: Any) -> int:
    raise subprocess.TimeoutExpired(cmd="job", timeout=1)


def test_timeout_with_an_unconfirmed_stop_is_execution_uncertain(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_stop = sandbox._stop
    monkeypatch.setattr(sandbox, "_wait", _timeout)
    monkeypatch.setattr(sandbox, "_stop", lambda process: (real_stop(process), False)[1])  # stop not confirmed
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError, match="not confirmed"):
        sandbox.run_in_sandbox(config, ["python", "-c", "import time; time.sleep(30)"], timeout_seconds=1)
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "execution_uncertain" and terminal["started"] is None
    assert terminal["look_consumed"] is True


def test_timeout_after_an_exec_failure_with_cleanup_failure_keeps_started_false(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_stop = sandbox._stop
    calls: list[int] = []

    def failing_stop(process: Any) -> bool:
        calls.append(1)
        real_stop(process)
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(sandbox, "_wait", _timeout)
    monkeypatch.setattr(sandbox, "_stop", failing_stop)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError):
        sandbox.run_in_sandbox(config, ["/no/such/program"], timeout_seconds=1)
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "execution_uncertain" and terminal["started"] is False  # never turned into True
    assert calls


def test_confirmed_timeout_is_recorded_as_killed(layout: dict[str, Path], real_bwrap: None) -> None:
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxJobError):
        sandbox.run_in_sandbox(config, ["python", "-c", "import time; time.sleep(30)"], timeout_seconds=1)
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "killed_at_timeout" and terminal["started"] is True and terminal["look_consumed"]


def test_stop_reports_confirmation(layout: dict[str, Path], real_bwrap: None) -> None:
    process = subprocess.Popen(["/usr/bin/sleep", "30"], start_new_session=True)
    assert sandbox._stop(process) is True
    assert sandbox._safe_stop(process) is True  # already gone: still confirmed


def test_a_controlled_interruption_after_go_leaves_uncertain_evidence(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(sandbox, "_wait", interrupted)
    config = _prepare(layout)
    with pytest.raises(KeyboardInterrupt):
        sandbox.run_in_sandbox(config, ["python", "-c", "import time; time.sleep(30)"], timeout_seconds=60)
    assert json.loads(config.record_path.read_text(encoding="utf-8"))["state"] == "launched"
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["state"] == "execution_uncertain" and terminal["look_consumed"] is True


@pytest.mark.parametrize(("wait_code", "command", "started"), [(-9, ["/usr/bin/true"], None),
                                                               (1, ["/no/such/program"], False)])  # fmt: skip
def test_ambiguous_wrapper_exits_are_uncertain(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch, wait_code: int, command: list[str],
    started: bool | None,
) -> None:
    real_wait = sandbox._wait

    def odd_wait(process: Any, timeout: Any) -> int:
        real_wait(process, timeout)
        return wait_code

    monkeypatch.setattr(sandbox, "_wait", odd_wait)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError):
        sandbox.run_in_sandbox(config, command, timeout_seconds=60)
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["started"] is started


def test_a_job_exiting_127_is_a_started_job_not_an_exec_failure(layout: dict[str, Path], real_bwrap: None) -> None:
    result = sandbox.run_in_sandbox(_prepare(layout), ["python", "-c", "import sys; sys.exit(127)"],
                                    timeout_seconds=60)  # fmt: skip
    assert result.returncode == 127 and result.started is True and result.terminal["look_consumed"] is True


def test_exec_failure_with_research_output_is_uncertain(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "_only_empty_logs", lambda output, identity: False)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError, match="output exists"):
        sandbox.run_in_sandbox(config, ["/no/such/program"], timeout_seconds=60)
    terminal = json.loads(sandbox.terminal_record_path(config.record_path).read_text(encoding="utf-8"))
    assert terminal["started"] is False and terminal["look_consumed"] is True


def _output_identity(out: Path) -> dict[str, list[int]]:
    return {
        key: sandbox._file_identity(path.stat())
        for key, path in (("directory", out), ("job.stdout", out / "job.stdout"), ("job.stderr", out / "job.stderr"))
    }


def test_research_output_check(tmp_path: Path) -> None:
    out = tmp_path / "output"
    out.mkdir()
    (out / "job.stdout").touch()
    stderr = out / "job.stderr"
    stderr.touch()
    identity = _output_identity(out)
    assert sandbox._only_empty_logs(out, identity)
    stderr.write_text("x", encoding="utf-8")
    assert not sandbox._only_empty_logs(out, identity)
    stderr.write_text("", encoding="utf-8")
    (out / "result.csv").touch()
    assert not sandbox._only_empty_logs(out, identity)


@pytest.mark.parametrize("change", ["empty", "one_log", "symlink", "replaced_log", "replaced_directory"])
def test_original_empty_logs_required(tmp_path: Path, change: str) -> None:
    out = tmp_path / "output"
    out.mkdir()
    stdout = out / "job.stdout"
    stderr = out / "job.stderr"
    stdout.touch()
    stderr.touch()
    identity = _output_identity(out)
    if change == "replaced_directory":
        original = out.rename(tmp_path / "previous")
        out.mkdir()
        (original / stdout.name).rename(stdout)
        (original / stderr.name).rename(stderr)
    else:
        stderr.rename(tmp_path / "previous")
        if change == "empty":
            stdout.unlink()
        elif change == "symlink":
            stderr.symlink_to(stdout)
        elif change == "replaced_log":
            stderr.touch()
    assert not sandbox._only_empty_logs(out, identity)


@pytest.mark.parametrize(
    ("args", "consumed", "deliberate"),
    [
        (("final", False, "ENOENT", False), False, "identical_specification_only"),
        (("final", False, "ENOENT", True), True, "new_look"),
        (("final", False, "ENOENT", None), True, "new_look"),
        (("final", True, None, None), True, "new_look"),
        (("killed_at_timeout", True, None, None), True, "new_look"),
        (("execution_uncertain", None, None, None), True, "new_look"),
        (("execution_uncertain", False, None, None), True, "new_look"),
        (("failed", False, None, None), False, "not_released"),
        (("selftest_only", False, None, None), False, "not_released"),
    ],
)
def test_look_accounting_is_derived_in_one_place(args: tuple[Any, ...], consumed: bool, deliberate: str) -> None:
    accounting = sandbox.look_accounting(*args)
    assert accounting == {"look_consumed": consumed, "retry_permitted": "never_automatic", "deliberate_retry": deliberate}


@pytest.mark.parametrize("case", ["agreed", "missing", "conflict", "duplicate", "no_error", "missing_log", "output"])
def test_cli_exit_5_only_when_the_evidence_agrees(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "job.stdout").touch()
    (out / "job.stderr").touch()
    identity = _output_identity(out)
    if case == "missing_log":
        (out / "job.stderr").unlink()
    if case == "output":
        (out / "result.csv").touch()
    terminal = {
        "state": "final", "started": False, "exit_code": 127, "exec_error": "ENOENT",
        "output_identity": identity,
        **sandbox.look_accounting("final", False, "ENOENT", False),
    }
    if case == "no_error":
        del terminal["exec_error"]
    path = tmp_path / "terminal.json"
    if case != "missing":
        text = json.dumps(terminal)
        if case == "conflict":
            text = json.dumps({**terminal, "started": True})
        if case == "duplicate":
            text = '{"look_consumed":true,' + text[1:]
        path.write_text(text, encoding="utf-8")
    result = sandbox.SandboxRunResult(
        returncode=127, selftest={}, record_path=tmp_path / "record.json", stdout_path=out / "job.stdout",
        stderr_path=out / "job.stderr", terminal=terminal, terminal_record_path=path, started=False,
    )
    monkeypatch.setattr(sandbox, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(sandbox, "prepare_config", lambda **kwargs: _fake_config())
    monkeypatch.setattr(sandbox, "run_in_sandbox", lambda *args, **kwargs: result)
    code = sandbox.main(["run", "--extract", "/e", "--output", "/o", "--", "x"])
    assert code == (sandbox.EXIT_JOB_NOT_STARTED if case == "agreed" else sandbox.EXIT_EXECUTION_UNCERTAIN)
    assert result.look_consumed is (case != "agreed")


def test_terminal_record_syncs_its_directory(layout: dict[str, Path], venv_required: None,
                                             monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    synced: list[Path] = []
    real = sandbox._fsync_directory
    monkeypatch.setattr(sandbox, "_fsync_directory", lambda directory: (synced.append(directory), real(directory)))
    config = _prepare(layout)
    sandbox._write_terminal(config, {"state": "final"})
    assert synced == [config.record_path.parent]


def test_a_failed_directory_sync_after_go_is_uncertain(
    layout: dict[str, Path], real_bwrap: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(directory: Path) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(sandbox, "_fsync_directory", failing)
    config = _prepare(layout)
    with pytest.raises(sandbox.SandboxExecutionUncertainError, match="terminal record could not be written"):
        sandbox.run_in_sandbox(config, ["/usr/bin/true"], timeout_seconds=60)
