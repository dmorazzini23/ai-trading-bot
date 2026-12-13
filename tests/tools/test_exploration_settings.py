"""The shared exploration settings file: trust rules, schema, fail-closed refusals, and both tools agreeing.

Every path here is synthetic. The real settings file cannot be created in a test (it must be root-owned), so the
loader's trust checks are exercised through its test seam (``_load_settings`` with ``adjust_stat``), which presents
chosen files and directories as root-owned; the production entry point ``load_settings`` has no such parameter.
"""

from __future__ import annotations

import inspect
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from ai_trading.tools import exploration_audit as audit
from ai_trading.tools import exploration_sandbox as sandbox
from ai_trading.tools import exploration_settings as settings_mod

GOOD = {
    "schema_version": 2,
    "extracts_root": "/synthetic/extracts",
    "jobs_root": "/synthetic/jobs",
    "raw_data_root": "/synthetic/research/raw",
    "licensed_data_dirs": ["/synthetic/home/agent/licensed", "/synthetic/vendor/files"],
    "agent_config_dir": "/synthetic/home/agent/.config",
    "agent_home": "/synthetic/home/agent",
    "agent_uid": 4321,
    "agent_account_name": "agent",
    "trusted_admin_uids": [2000],
}
INITIAL = ((0, 0, 4294967295),)
OWNER = settings_mod.IdentityState(
    uid_map=INITIAL, gid_map=INITIAL, status_uids=(0, 0, 0, 0), status_gids=(0, 0, 0, 0), resuid=(0, 0, 0),
    resgid=(0, 0, 0), loginuid=2000, ld_preload=False,
)  # fmt: skip


def _as_root(info: os.stat_result, mode: int | None = None) -> os.stat_result:
    values = list(info)
    values[stat.ST_UID] = 0
    values[stat.ST_GID] = 0
    if mode is not None:
        values[stat.ST_MODE] = stat.S_IFMT(info.st_mode) | mode
    return os.stat_result(values)


def _seam(file_mode: int | None = 0o644, parent_mode: int = 0o755, untrusted_parent: Path | None = None,
          file_root: bool = True) -> Any:  # fmt: skip
    """Present every directory as root-owned 0755 (or one parent as writable) and the file as chosen."""

    def adjust(where: Path, info: os.stat_result) -> os.stat_result:
        if stat.S_ISDIR(info.st_mode):
            return _as_root(info, 0o777 if where == untrusted_parent else parent_mode)
        if not file_root:
            return info
        return _as_root(info, file_mode)

    return adjust


def _write(tmp_path: Path, content: Any) -> Path:
    path = tmp_path / "conf" / "settings.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


def _load(path: Path, **seam: Any) -> settings_mod.ExplorationSettings:
    identity = seam.pop("identity", OWNER)
    return settings_mod._load_settings(path, identity=identity, adjust_stat=_seam(**seam))


# --- trusted loading -------------------------------------------------------------------------------------------


def test_a_trusted_valid_file_loads_and_records_its_provenance(tmp_path: Path) -> None:
    path = _write(tmp_path, GOOD)
    loaded = _load(path)
    assert loaded.extracts_root == Path("/synthetic/extracts")
    assert loaded.licensed_data_dirs == (Path("/synthetic/home/agent/licensed"), Path("/synthetic/vendor/files"))
    assert loaded.agent_uid == 4321 and loaded.agent_account_name == "agent"
    assert loaded.provenance() == {
        "path": str(path),
        "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
        "owner_uid": 0,
        "mode": "0o644",
    }


def test_missing_file_and_missing_directory_refuse_cleanly(tmp_path: Path) -> None:
    (tmp_path / "conf").mkdir()
    with pytest.raises(settings_mod.SettingsMissingError, match="not installed"):
        _load(tmp_path / "conf" / "settings.json")
    with pytest.raises(settings_mod.SettingsMissingError):
        _load(tmp_path / "absent_dir" / "settings.json")


def test_symlinked_settings_file_is_refused(tmp_path: Path) -> None:
    real = _write(tmp_path, GOOD)
    link = real.parent / "link.json"
    link.symlink_to(real)
    with pytest.raises(settings_mod.SettingsUntrustedError):
        _load(link)


def test_file_not_owned_by_root_is_refused(tmp_path: Path) -> None:
    with pytest.raises(settings_mod.SettingsUntrustedError, match="owned by root"):
        _load(_write(tmp_path, GOOD), file_root=False)


@pytest.mark.parametrize("mode", [0o664, 0o646, 0o666])
def test_group_or_other_writable_file_is_refused(tmp_path: Path, mode: int) -> None:
    with pytest.raises(settings_mod.SettingsUntrustedError):
        _load(_write(tmp_path, GOOD), file_mode=mode)


def test_untrusted_parent_directory_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, GOOD)
    with pytest.raises(settings_mod.SettingsUntrustedError, match="parent directory"):
        _load(path, untrusted_parent=path.parent)


def test_real_ownership_of_a_temporary_directory_is_refused_without_the_seam(tmp_path: Path) -> None:
    path = _write(tmp_path, GOOD)
    with pytest.raises(settings_mod.SettingsUntrustedError):
        settings_mod._load_settings(path, identity=OWNER, adjust_stat=None)


def test_fifo_at_the_settings_path_is_refused_without_waiting(tmp_path: Path) -> None:
    (tmp_path / "conf").mkdir()
    fifo = tmp_path / "conf" / "settings.json"
    os.mkfifo(fifo)
    with pytest.raises(settings_mod.SettingsUntrustedError, match="regular file"):
        _load(fifo)


def test_outside_the_initial_user_namespace_nothing_is_trusted(tmp_path: Path) -> None:
    mapped = settings_mod.IdentityState(**{**OWNER.__dict__, "uid_map": ((0, 4321, 1),), "gid_map": ((0, 4321, 1),)})
    with pytest.raises(settings_mod.SettingsUntrustedError, match="initial user namespace"):
        _load(_write(tmp_path, GOOD), identity=mapped)


def test_oversized_file_is_refused(tmp_path: Path) -> None:
    padded = {**GOOD, "agent_account_name": "agent"}
    text = json.dumps(padded) + " " * (settings_mod.MAX_SETTINGS_BYTES + 1)
    with pytest.raises(settings_mod.SettingsInvalidError, match="larger"):
        _load(_write(tmp_path, text))


# --- schema ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["{not json", '{"schema_version": 2, "schema_version": 1}', '{"agent_uid": NaN}', "[1, 2]",
     '{"agent_uid": ' + "1" * 5000 + "}", "\udcff".encode("utf-8", "surrogatepass").decode("latin-1")],
)  # fmt: skip
def test_malformed_json_is_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(settings_mod.SettingsInvalidError):
        _load(_write(tmp_path, text))


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 1},
        {"schema_version": True},
        {"extracts_root": "relative/path"},
        {"jobs_root": "/synthetic/a/../b"},
        {"raw_data_root": "/synthetic//raw"},
        {"agent_home": "/"},
        {"agent_config_dir": "/synthetic/x/"},
        {"licensed_data_dirs": []},
        {"licensed_data_dirs": "/synthetic/one"},
        {"licensed_data_dirs": ["/synthetic/one", "/synthetic/one"]},
        {"licensed_data_dirs": ["relative"]},
        {"agent_uid": 0},
        {"agent_uid": -5},
        {"agent_uid": True},
        {"agent_uid": "4321"},
        {"agent_account_name": "Agent Name"},
        {"agent_account_name": ""},
        {"jobs_root": "/synthetic/extracts"},
        {"trusted_admin_uids": [4321]},
        {"trusted_admin_uids": [0]},
        {"trusted_admin_uids": [2000, 2000]},
        {"trusted_admin_uids": [True]},
        {"trusted_admin_uids": 2000},
        {"trusted_admin_uids": ["2000"]},
    ],
)
def test_schema_violations_are_refused(tmp_path: Path, change: dict[str, Any]) -> None:
    with pytest.raises(settings_mod.SettingsInvalidError):
        _load(_write(tmp_path, {**GOOD, **change}))


def test_missing_and_extra_keys_are_refused(tmp_path: Path) -> None:
    missing = {key: value for key, value in GOOD.items() if key != "agent_home"}
    with pytest.raises(settings_mod.SettingsInvalidError, match="missing"):
        _load(_write(tmp_path, missing))
    with pytest.raises(settings_mod.SettingsInvalidError, match="unexpected"):
        _load(_write(tmp_path, {**GOOD, "extracts_root_override": "/x"}))


# --- no override route ------------------------------------------------------------------------------------------


def test_the_production_loader_has_no_parameter_environment_or_fallback_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert inspect.signature(settings_mod.load_settings).parameters == {}
    assert settings_mod.SETTINGS_PATH == Path("/etc/exploration-lane/settings.json")
    source = Path(settings_mod.__file__).read_text(encoding="utf-8")
    assert "os.environ" not in source and "getenv" not in source
    for module in (sandbox, audit):
        text = Path(module.__file__).read_text(encoding="utf-8")
        assert "SETTINGS_PATH" not in text and "_load_settings(" not in text and "adjust_stat" not in text
    monkeypatch.setenv("EXPLORATION_SETTINGS", "/tmp/elsewhere.json")
    if not settings_mod.SETTINGS_PATH.exists():
        # Missing on a normal host; untrusted when the test itself runs inside a user namespace.
        with pytest.raises((settings_mod.SettingsMissingError, settings_mod.SettingsUntrustedError)):
            settings_mod.load_settings()


def test_this_host_has_no_settings_file_so_the_real_loader_refuses() -> None:
    if settings_mod.SETTINGS_PATH.exists():
        pytest.skip("a settings file is installed on this host")
    with pytest.raises(settings_mod.ExplorationSettingsError):
        settings_mod.load_settings()


def test_both_clis_refuse_without_the_settings_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if settings_mod.SETTINGS_PATH.exists():
        pytest.skip("a settings file is installed on this host")
    monkeypatch.setattr(audit, "load_settings", settings_mod.load_settings)
    monkeypatch.setattr(sandbox, "load_settings", settings_mod.load_settings)
    source = tmp_path / "export.log"
    source.write_text("type=SERVICE_START msg=audit(1797170100.000:1): x=1\n", encoding="utf-8")
    report = tmp_path / "summary.json"
    code = audit.main(["--input", str(source), "--output", str(report), "--start", "2026-12-13T14:00:00+00:00",
                       "--end", "2026-12-13T15:00:00+00:00"])  # fmt: skip
    assert code == 2 and not report.exists()
    out = tmp_path / "out"
    out.mkdir()
    assert sandbox.main(["selftest", "--extract", str(tmp_path), "--output", str(out)]) == sandbox.EXIT_REFUSED
    assert list(out.iterdir()) == []
    for main_args in (["--settings", "/tmp/x"], ["--config", "/tmp/x"]):
        with pytest.raises(SystemExit):
            audit.main(["--input", "-", "--output", str(report), *main_args])


# --- one configuration for both tools ----------------------------------------------------------------------------


def test_both_tools_agree_on_what_is_forbidden_licensed_and_redacted() -> None:
    settings = settings_mod.settings_from_mapping(GOOD)
    config = sandbox.SandboxConfig(
        extract_dir=Path("/synthetic/extracts/e1"), output_dir=Path("/work/out"),
        record_path=Path("/work/out.sandbox_selftest.json"), venv_dir=Path("/work/venv"), settings=settings,
    )  # fmt: skip
    absent = set(sandbox.absent_paths(config))
    for licensed in settings.licensed_paths():
        assert str(licensed) in absent  # the sandbox hides it
        assert audit.argument_names_licensed_path(f"{licensed}/file.csv", None, settings)  # the audit flags it
        assert audit.display_executable(f"{licensed}/tool", settings).startswith("[")  # and redacts it
    assert str(settings.agent_config_dir) in absent
    assert str(settings.agent_home) in absent
    assert audit.argument_names_licensed_path("~agent/licensed/x", None, settings)
    assert audit.argument_names_licensed_path("$HOME/licensed/x", None, settings)
    assert audit.display_executable("/synthetic/home/agent/bin/tool", settings).startswith("agent-home:")
    assert audit.display_executable("/synthetic/extracts/e1/tool", settings).startswith("extracts:")


def test_provenance_of_the_settings_reaches_the_audit_summary() -> None:
    settings = settings_mod.settings_from_mapping(GOOD, source_path="/synthetic/etc/settings.json", sha256="ab" * 32,
                                                  owner_uid=0, mode="0o644")  # fmt: skip
    parsed = audit.parse_audit_bytes(b"type=SERVICE_START msg=audit(1797170100.000:1): x=1\n")
    from datetime import UTC, datetime

    summary = audit.summarize(parsed, settings=settings, start=datetime(2026, 12, 13, 14, tzinfo=UTC),
                              end=datetime(2026, 12, 13, 15, tzinfo=UTC), run_by_uid=0, identity=OWNER)  # fmt: skip
    assert summary["provenance"]["settings"] == settings.provenance()
    assert summary["agent_auid"] == 4321


def test_the_documented_example_is_a_valid_synthetic_settings_file() -> None:
    example = Path(settings_mod.__file__).resolve().parents[2] / "docs/research/exploration_settings.example.json"
    loaded = settings_mod.settings_from_mapping(json.loads(example.read_text(encoding="utf-8")))
    assert all(str(path).startswith("/synthetic/") for path in (*loaded.forbidden_paths(), loaded.agent_home))


def test_an_empty_administrator_list_means_root_only(tmp_path: Path) -> None:
    loaded = _load(_write(tmp_path, {**GOOD, "trusted_admin_uids": []}))
    assert loaded.trusted_admin_uids == ()
