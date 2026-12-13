"""Exploration lane: the one host settings file shared by the sandbox wrapper and the audit reader.

Every local path and the agent account's identity live in a single root-owned JSON file at ``SETTINGS_PATH``,
outside the repository. Both tools load it through ``load_settings()`` before doing any other work, so they cannot
disagree on what is forbidden, licensed or redacted. There is no command-line option, environment variable or
fallback constant for any of these values: a missing, malformed or untrusted file is a typed refusal.

Trust rules (all must hold, checked in this order):

1. the process is in the initial user namespace (file ownership is relative inside any other);
2. every directory from ``/`` down to the file's parent is a real directory (not a symlink), owned by root and not
   writable by group or others;
3. the file opens with ``O_NOFOLLOW`` (no symlink), is a regular file, owned by root, not writable by group or
   others, and at most ``MAX_SETTINGS_BYTES`` long;
4. it is UTF-8 JSON with no duplicate keys and no NaN/Infinity, an object with exactly ``SETTINGS_KEYS``,
   ``schema_version`` equal to ``SCHEMA_VERSION``, every path absolute and normalised (no ``..``, not ``/``), the
   licensed-data directories a non-empty list without duplicates, the agent uid a positive integer and the agent
   account name a plain account name.

Nothing here touches the filesystem at import time.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SETTINGS_PATH = Path("/etc/exploration-lane/settings.json")  # fixed; no override exists in production
SCHEMA_VERSION = 2  # 2 added trusted_admin_uids (owner decision D3)
MAX_SETTINGS_BYTES = 64 * 1024
SETTINGS_KEYS = frozenset(
    {
        "schema_version",
        "extracts_root",
        "jobs_root",
        "raw_data_root",
        "licensed_data_dirs",
        "agent_config_dir",
        "agent_home",
        "agent_uid",
        "agent_account_name",
        "trusted_admin_uids",
    }
)
_ACCOUNT_NAME = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")


class ExplorationSettingsError(RuntimeError):
    """The settings file is missing, untrusted or malformed; nothing else may run."""


class SettingsMissingError(ExplorationSettingsError):
    """No settings file at the fixed location (the normal state until the owner installs one)."""


class SettingsUntrustedError(ExplorationSettingsError):
    """The file or a parent directory is not root-controlled, or the process is not in the initial namespace."""


class SettingsInvalidError(ExplorationSettingsError):
    """The file is not valid JSON or does not match the schema."""


# --- identity of the running process (shared with the audit reader) ----------------------------------------------

INITIAL_ID_MAP: tuple[tuple[int, int, int], ...] = ((0, 0, 4294967295),)


def parse_id_map(text: str) -> tuple[tuple[int, int, int], ...] | None:
    """Parse ``/proc/self/uid_map`` or ``gid_map`` text; None if any line is not three whole numbers."""

    entries = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 3 or not all(part.isdigit() and len(part) <= 10 for part in parts):
            return None
        entries.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return tuple(entries) if entries else None


@dataclass(frozen=True)
class IdentityState:
    """What the process can observe about who it is. In a namespace the caller built, all of it can be faked."""

    uid_map: tuple[tuple[int, int, int], ...] | None
    gid_map: tuple[tuple[int, int, int], ...] | None
    status_uids: tuple[int, ...] | None
    status_gids: tuple[int, ...] | None
    resuid: tuple[int, ...]
    resgid: tuple[int, ...]
    loginuid: int | None
    ld_preload: bool

    @property
    def initial_user_namespace(self) -> bool:
        return self.uid_map == INITIAL_ID_MAP and self.gid_map == INITIAL_ID_MAP

    def reasons(self, agent_uid: int) -> list[str]:
        found: list[str] = []
        if self.uid_map is None or self.gid_map is None:
            found.append("user_namespace_unverifiable")
        elif not self.initial_user_namespace:
            found.append("not_in_initial_user_namespace")
        if (
            self.status_uids is None
            or self.status_gids is None
            or self.status_uids[:3] != self.resuid
            or self.status_gids[:3] != self.resgid
        ):
            found.append("identity_inconsistent")
        if self.loginuid == agent_uid:
            found.append("run_from_agent_login_session")
        if self.ld_preload:
            found.append("ld_preload_set")
        return found

    def record(self) -> dict[str, Any]:
        return {
            "uid_map": [list(entry) for entry in self.uid_map] if self.uid_map is not None else None,
            "gid_map": [list(entry) for entry in self.gid_map] if self.gid_map is not None else None,
            "initial_user_namespace": self.initial_user_namespace,
            "status_uids": list(self.status_uids) if self.status_uids is not None else None,
            "status_gids": list(self.status_gids) if self.status_gids is not None else None,
            "resuid": list(self.resuid),
            "resgid": list(self.resgid),
            "loginuid": self.loginuid,
            "ld_preload": self.ld_preload,
        }


def _read_small(path: str) -> str | None:
    try:
        with open(path, encoding="ascii", errors="replace") as handle:
            return handle.read(65536)
    except OSError:
        return None


def observe_identity() -> IdentityState:
    """Read the user-namespace maps, the status id lines, loginuid and the environment of this process."""

    uid_text = _read_small("/proc/self/uid_map")
    gid_text = _read_small("/proc/self/gid_map")
    status = _read_small("/proc/self/status") or ""
    ids: dict[str, tuple[int, ...] | None] = {"Uid": None, "Gid": None}
    for line in status.splitlines():
        key, _, value = line.partition(":")
        if key in ids:
            parts = value.split()
            ids[key] = tuple(int(part) for part in parts) if parts and all(p.isdigit() for p in parts) else None
    login_text = (_read_small("/proc/self/loginuid") or "").strip()
    try:
        with open("/proc/self/environ", "rb") as handle:
            environ = handle.read()
        preload = any(item.startswith(b"LD_PRELOAD=") for item in environ.split(b"\0"))
    except OSError:
        preload = True  # cannot show it is absent
    return IdentityState(
        uid_map=parse_id_map(uid_text) if uid_text is not None else None,
        gid_map=parse_id_map(gid_text) if gid_text is not None else None,
        status_uids=ids["Uid"],
        status_gids=ids["Gid"],
        resuid=tuple(os.getresuid()),
        resgid=tuple(os.getresgid()),
        loginuid=int(login_text) if login_text.isdigit() and len(login_text) <= 10 else None,
        ld_preload=preload,
    )


# --- the settings object -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExplorationSettings:
    """Every host-specific value both tools use; build it with ``load_settings`` (or ``settings_from_mapping`` in
    tests, which marks it as not loaded from the trusted file)."""

    extracts_root: Path
    jobs_root: Path
    raw_data_root: Path
    licensed_data_dirs: tuple[Path, ...]
    agent_config_dir: Path
    agent_home: Path
    agent_uid: int
    agent_account_name: str
    trusted_admin_uids: tuple[int, ...] = ()
    source_path: str | None = None
    sha256: str | None = None
    owner_uid: int | None = None
    mode: str | None = None

    def forbidden_paths(self) -> tuple[Path, ...]:
        """Paths no sandboxed job may see and no bind may overlap."""

        return (self.raw_data_root, *self.licensed_data_dirs, self.agent_config_dir)

    def licensed_paths(self) -> tuple[Path, ...]:
        """Paths the audit reader treats as licensed data (redacted in output, findings when touched)."""

        return (self.raw_data_root, *self.licensed_data_dirs)

    def licensed_path_classes(self) -> tuple[tuple[Path, str], ...]:
        return ((self.raw_data_root, "[raw-data path]"),) + tuple(
            (path, "[licensed-data path]") for path in self.licensed_data_dirs
        )

    def provenance(self) -> dict[str, Any]:
        return {"path": self.source_path, "sha256": self.sha256, "owner_uid": self.owner_uid, "mode": self.mode}


def _checked_path(value: Any, key: str) -> Path:
    if not isinstance(value, str) or not value.startswith("/") or "\0" in value:
        raise SettingsInvalidError(f"{key} must be an absolute path")
    if os.path.normpath(value) != value or value == "/" or ".." in value.split("/"):
        raise SettingsInvalidError(f"{key} must be a normalised path other than / without ..")
    return Path(value)


def settings_from_mapping(
    data: Any,
    *,
    source_path: str | None = None,
    sha256: str | None = None,
    owner_uid: int | None = None,
    mode: str | None = None,
) -> ExplorationSettings:
    """Validate the schema strictly and build the settings object; raises ``SettingsInvalidError``."""

    if not isinstance(data, dict):
        raise SettingsInvalidError("settings must be a JSON object")
    keys = set(data)
    if keys != SETTINGS_KEYS:
        missing = sorted(SETTINGS_KEYS - keys)
        extra = sorted(keys - SETTINGS_KEYS)
        raise SettingsInvalidError(f"settings keys differ: missing {missing}, unexpected {extra[:10]}")
    version = data["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != SCHEMA_VERSION:
        raise SettingsInvalidError(f"schema_version must be {SCHEMA_VERSION}")
    licensed = data["licensed_data_dirs"]
    if not isinstance(licensed, list) or not licensed or len(licensed) > 32:
        raise SettingsInvalidError("licensed_data_dirs must be a non-empty list of at most 32 paths")
    licensed_paths = tuple(_checked_path(item, "licensed_data_dirs entry") for item in licensed)
    if len(set(licensed_paths)) != len(licensed_paths):
        raise SettingsInvalidError("licensed_data_dirs holds duplicates")
    uid = data["agent_uid"]
    if isinstance(uid, bool) or not isinstance(uid, int) or not 0 < uid < 2**31:
        raise SettingsInvalidError("agent_uid must be a positive integer (not root)")
    name = data["agent_account_name"]
    if not isinstance(name, str) or not _ACCOUNT_NAME.match(name):
        raise SettingsInvalidError("agent_account_name must be a plain account name")
    admins = data["trusted_admin_uids"]
    if not isinstance(admins, list) or len(admins) > 32 or any(
        isinstance(item, bool) or not isinstance(item, int) or not 0 < item < 2**31 for item in admins
    ):
        raise SettingsInvalidError("trusted_admin_uids must be a list of positive non-root uids (empty means root only)")
    if len(set(admins)) != len(admins) or uid in admins:
        raise SettingsInvalidError("trusted_admin_uids must not repeat and must not include the agent uid")
    settings = ExplorationSettings(
        extracts_root=_checked_path(data["extracts_root"], "extracts_root"),
        jobs_root=_checked_path(data["jobs_root"], "jobs_root"),
        raw_data_root=_checked_path(data["raw_data_root"], "raw_data_root"),
        licensed_data_dirs=licensed_paths,
        agent_config_dir=_checked_path(data["agent_config_dir"], "agent_config_dir"),
        agent_home=_checked_path(data["agent_home"], "agent_home"),
        agent_uid=uid,
        agent_account_name=name,
        trusted_admin_uids=tuple(admins),
        source_path=source_path,
        sha256=sha256,
        owner_uid=owner_uid,
        mode=mode,
    )
    single = [settings.extracts_root, settings.jobs_root, settings.raw_data_root, settings.agent_config_dir,
              settings.agent_home, *licensed_paths]  # fmt: skip
    if len(set(single)) != len(single):
        raise SettingsInvalidError("settings paths must all differ")
    return settings


def _root_controlled(info: os.stat_result) -> bool:
    return info.st_uid == 0 and not info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)


StatAdjust = Callable[[Path, os.stat_result], os.stat_result]


def _load_settings(path: Path, *, identity: IdentityState, adjust_stat: StatAdjust | None) -> ExplorationSettings:
    """The loader. ``adjust_stat`` exists only so tests can present their own files as root-owned; the production
    entry point ``load_settings`` never passes it."""

    def seen(where: Path, info: os.stat_result) -> os.stat_result:
        return adjust_stat(where, info) if adjust_stat is not None else info

    if not identity.initial_user_namespace:
        raise SettingsUntrustedError("not in the initial user namespace; file ownership cannot be trusted")
    parents = [*reversed(path.parents)]
    for directory in parents:
        try:
            info = seen(directory, os.lstat(directory))
        except FileNotFoundError as exc:
            raise SettingsMissingError(f"no settings file at {path} (its directory does not exist)") from exc
        except OSError as exc:
            raise SettingsUntrustedError(f"settings directory cannot be examined ({type(exc).__name__})") from exc
        if not stat.S_ISDIR(info.st_mode) or not _root_controlled(info):
            raise SettingsUntrustedError(
                "a parent directory of the settings file is not a root-owned directory closed to group and others"
            )
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError as exc:
        raise SettingsMissingError(f"no settings file at {path}; the owner has not installed one") from exc
    except OSError as exc:
        raise SettingsUntrustedError(f"settings file cannot be opened ({type(exc).__name__}; symlinks refused)") from exc
    try:
        info = seen(path, os.fstat(fd))
        if not stat.S_ISREG(info.st_mode):
            raise SettingsUntrustedError("settings file is not a regular file")
        if not _root_controlled(info):
            raise SettingsUntrustedError("settings file is not owned by root or is writable by group or others")
        if info.st_size > MAX_SETTINGS_BYTES:
            raise SettingsInvalidError(f"settings file is larger than {MAX_SETTINGS_BYTES} bytes")
        data = os.read(fd, MAX_SETTINGS_BYTES + 1)
    except OSError as exc:
        raise SettingsUntrustedError(f"settings file cannot be read ({type(exc).__name__})") from exc
    finally:
        os.close(fd)
    if len(data) > MAX_SETTINGS_BYTES:
        raise SettingsInvalidError(f"settings file is larger than {MAX_SETTINGS_BYTES} bytes")

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _ in pairs]
        if len(set(keys)) != len(keys):
            raise SettingsInvalidError("settings JSON repeats a key")
        return dict(pairs)

    def no_constants(name: str) -> Any:
        raise SettingsInvalidError(f"settings JSON holds {name}")

    try:
        parsed = json.loads(data.decode("utf-8"), object_pairs_hook=no_duplicates, parse_constant=no_constants)
    except (ValueError, RecursionError) as exc:  # bad UTF-8, bad JSON, integers beyond the digit limit
        raise SettingsInvalidError(f"settings file is not valid UTF-8 JSON ({type(exc).__name__})") from exc
    return settings_from_mapping(
        parsed,
        source_path=str(path),
        sha256=hashlib.sha256(data).hexdigest(),
        owner_uid=info.st_uid,
        mode=oct(stat.S_IMODE(info.st_mode)),
    )


def load_settings() -> ExplorationSettings:
    """Load and verify the settings file at the fixed ``SETTINGS_PATH``; raises ``ExplorationSettingsError``."""

    return _load_settings(SETTINGS_PATH, identity=observe_identity(), adjust_stat=None)
