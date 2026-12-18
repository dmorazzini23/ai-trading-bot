"""Offline regression checks for the optional paper close service."""

import configparser
from pathlib import Path
import shlex
import subprocess
import sys

UNIT = Path(__file__).resolve().parents[1] / "packaging/systemd/ai-trading-paper-close.service"
ROOT = Path("/home/aiuser/ai-trading-bot")


def _service() -> configparser.SectionProxy:
    config = configparser.ConfigParser(interpolation=None, strict=True)
    config.optionxform = str  # type: ignore[method-assign]
    # Keep duplicate security directives visible as errors. Only Environment repeats.
    lines = UNIT.read_text().splitlines()
    assert [line for line in lines if line.startswith("Environment=")] == [
        "Environment=AI_TRADING_DATA_DIR=/tmp/paper-close",
        "Environment=AI_TRADING_LOG_DIR=/tmp/paper-close/logs",
    ]
    config.read_string("\n".join(line for line in lines if not line.startswith("Environment=")))
    return config["Service"]


def test_close_service_mounts_only_package_and_venv_from_home() -> None:
    service = _service()
    assert service["User"] == service["Group"] == "aiuser"
    assert service["ProtectHome"] == "tmpfs"
    assert service["ProtectSystem"] == "strict"
    assert shlex.split(service["BindReadOnlyPaths"]) == [str(ROOT / "ai_trading"), str(ROOT / "venv")]
    assert service["InaccessiblePaths"].split() == ["/proc", "-/run/ai-trading-bot"]
    assert not {"BindPaths", "ReadWritePaths", "EnvironmentFile", "PassEnvironment"} & set(service)
    assert service["StateDirectory"] == "ai-trading-paper-close"
    assert service["StateDirectoryMode"] == "0700"
    assert service["UMask"] == "0077"
    assert service["PrivateTmp"] == "true"
    assert service["WorkingDirectory"] == str(ROOT)
    assert shlex.split(service["ExecStart"]) == [
        str(ROOT / "venv/bin/python"), "-E", "-s", "-B", "-m", "ai_trading.tools.paper_close_report",
        "--runtime", "/var/lib/ai-trading-bot/runtime", "--output", "/var/lib/ai-trading-paper-close",
    ]


def test_close_service_blocks_local_and_remote_socket_io() -> None:
    service = _service()
    assert service["PrivateNetwork"] == "true"
    assert service["NoNewPrivileges"] == "true"
    assert service["RestrictNamespaces"] == "yes"
    assert service["RestrictAddressFamilies"] == "none"
    assert service["SystemCallArchitectures"] == "native"
    assert set(service["SystemCallFilter"].split()) == {
        "~@network-io", "io_uring_setup", "io_uring_enter", "io_uring_register",
    }
    assert service["SystemCallErrorNumber"] == "EPERM"


def test_close_python_ignores_user_imports(tmp_path: Path) -> None:
    flags = shlex.split(_service()["ExecStart"])[1:4]
    injected = tmp_path / "injected"
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    user_site = tmp_path / ".local" / "lib" / version / "site-packages"
    for directory in (injected, user_site):
        directory.mkdir(parents=True)
        (directory / "paper_close_canary.py").write_text("raise AssertionError()\n")
    subprocess.run(
        [sys.executable, *flags, "-c",
         "import importlib.util, site, sys; assert not site.ENABLE_USER_SITE; "
         "assert sys.flags.no_user_site and sys.flags.ignore_environment; "
         "assert importlib.util.find_spec('paper_close_canary') is None"],
        cwd=tmp_path,
        env={"HOME": str(tmp_path), "PYTHONPATH": str(injected)},
        check=True,
        timeout=15,
    )
