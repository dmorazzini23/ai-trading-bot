"""Exploration lane tool: counts-and-verdict summary of the agent account's audit records for one time window.

Built on the owner's word of 2026-12-13 for the activation condition "command-log audit before each confirmation
covers raw-data reads and data-API or web price fetches" (``config/research_reset.json``,
``research_process.exploration``). The lane stays not active; nothing here grants anything.

The agent account cannot read the audit log. The owner exports the window with the administrator account in
ausearch's **raw** format (lines exactly as auditd wrote them: ``type=X msg=audit(SECONDS.MMM:SERIAL): k=v ...``,
optionally with the enriched part after a ``\\x1d`` separator, which is ignored) and pipes or saves it for this
reader. Input is split on ``\\n`` only. ausearch's default output carries the same record lines plus ``----`` and
``time->`` lines, which are skipped; interpreted output (``-i``) does not parse and counts as malformed.

The reader groups records into events by ``msg=audit(ts:serial)`` and reports, for the window, counts only:

* ``rawread`` (opens under the raw-data directory): events, failed events, events by the agent account (auid, uid,
  euid or fsuid equal to it) and the executables. Every such event, and every event whose identity fields do not
  parse, is a finding.
* ``agentnet`` (``connect`` calls): counts by executable and destination class: loopback, unix, netlink, private
  (RFC 1918, IPv4 link-local, ULA, IPv6 link-local), public (every other address, including CGNAT, benchmark,
  documentation, 6to4, Teredo and NAT64 ranges), other family (anything else, AF_UNSPEC included) and unknown.
  Public and private destinations are listed as address:port counts. Findings: a public destination not in the
  owner's allowlist; a private one not in it (unless ``private_is_finding`` is off); any other family; a destination
  that cannot be decoded.
* ``agentexec`` (``execve`` calls): counts by executable. Findings: a network-fetch tool (``FETCH_TOOLS``) not
  allowlisted by name; an executable, script or working directory under a licensed-data path; an argument or option
  value that names a licensed-data path after normalisation. Arguments are decoded to check this, never written out.
* Coverage: the export must start at or before the window and end at or after it; no gap between records, from the
  last one before the window to the first one after it, may exceed the limit; no auditd lifecycle, rule-change,
  kernel audit-state or feature-change record may appear inside the window, nor outside it unless the owner
  acknowledges it; no malformed line (threshold 0 by default); and no in-window event may be damaged (auxiliary
  records without a usable SYSCALL record, several SYSCALL records under one id, a repeated field). Otherwise the
  verdict is "not covered", never "clean"; every SYSCALL record is still evaluated for findings.

Executables are printed only in a sanitised form (safe characters, length cap, a short hash to tell entries apart),
and never with a name under a licensed-data path. Command lines, arguments, process titles, file names read and
socket paths are never written out.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import ipaddress
import json
import math
import os
import pwd
import re
import stat
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_trading.logging import get_logger
from ai_trading.tools.exploration_settings import (
    INITIAL_ID_MAP,
    ExplorationSettings,
    ExplorationSettingsError,
    IdentityState,
    load_settings,
    observe_identity,
    parse_id_map,
)

MIN_IPV4_PREFIX = 16
MIN_IPV6_PREFIX = 32
EVIDENCE_NOTE = (
    "may_proceed true means only that no blocking condition was found by a run that passed this reader's checks: "
    "not run by the agent account, in the initial user namespace, consistent identity, no LD_PRELOAD, a root-owned "
    "input file and allowlist the agent account cannot write, an output directory it cannot write, default "
    "settings. It is NOT a certification. Certification is the owner's procedure, which this tool cannot verify: "
    "the owner's own export, the owner's own run from the administrator account in the initial namespace, and the "
    "owner's own comparison of provenance.input_sha256 with that export. A run in a namespace or filesystem view the "
    "caller controls can fake every check here. A summary run by the agent account is advisory only."
)
METADATA_ADDRESSES = frozenset({ipaddress.ip_address("169.254.169.254"), ipaddress.ip_address("fd00:ec2::254")})
RULE_CHANGE_OPS = frozenset({"add_rule", "remove_rule", "updated_rules"})
KEY_RAWREAD = "rawread"
KEY_AGENTNET = "agentnet"
KEY_AGENTEXEC = "agentexec"
DEFAULT_MAX_GAP_SECONDS = 1800.0
DEFAULT_MALFORMED_THRESHOLD = 0
SUMMARY_SCHEMA = "exploration_audit_summary/2"
EXE_DISPLAY_LIMIT = 32

FETCH_TOOLS = frozenset(
    {
        "curl", "wget", "wget2", "aria2c", "axel", "http", "https", "xh", "lwp-request", "lwp-download", "GET",
        "POST", "HEAD", "nc", "ncat", "netcat", "nc.openbsd", "nc.traditional", "socat", "telnet", "ftp", "lftp",
        "sftp", "scp", "tftp", "rsync", "ssh", "yt-dlp",
    }
)  # fmt: skip
# auditd lifecycle, rule changes, kernel audit state and feature changes, by name and by number (UNKNOWN[n]).
LIFECYCLE_TYPES = frozenset(
    {
        "DAEMON_START", "DAEMON_END", "DAEMON_ABORT", "DAEMON_CONFIG", "DAEMON_RECONFIG", "DAEMON_RESUME",
        "DAEMON_ERR", "CONFIG_CHANGE", "KERNEL", "FEATURE_CHANGE",
    }
)  # fmt: skip
LIFECYCLE_NUMBERS = frozenset({1200, 1201, 1202, 1203, 1204, 1206, 1209, 1305, 2000, 1328})
ROTATE_TYPES = frozenset({"DAEMON_ROTATE", "UNKNOWN[1205]"})
# Records the kernel emits only together with a SYSCALL record of the same event.
SYSCALL_AUX_TYPES = frozenset(
    {"CWD", "PATH", "SOCKADDR", "EXECVE", "PROCTITLE", "OBJ_PID", "FD_PAIR", "MMAP", "BPRM_FCAPS", "CAPSET",
     "MQ_OPEN", "MQ_SENDRECV", "MQ_NOTIFY", "MQ_GETSETATTR", "IPC", "SOCKETCALL", "EOE"}
)  # fmt: skip
UNIQUE_PER_EVENT = ("SYSCALL", "CWD", "SOCKADDR", "PROCTITLE")
REQUIRED_SYSCALL_FIELDS = ("syscall", "key", "auid", "uid", "exe")
IDENTITY_FIELDS = ("auid", "uid", "euid", "fsuid")
VERDICTS = ("clean", "findings", "not_covered", "findings_and_not_covered")
# The verdict in plain terms: findings mean a violation, not covered means indeterminate. Only "clean" may proceed.
OUTCOMES = {
    "clean": "clean",
    "findings": "violation",
    "not_covered": "indeterminate",
    "findings_and_not_covered": "violation_and_indeterminate",
}

PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "fc00::/7", "fe80::/10")
)
LOOPBACK_NETWORKS = tuple(ipaddress.ip_network(net) for net in ("127.0.0.0/8", "::1/128", "0.0.0.0/32", "::/128"))

_HEADER_RE = re.compile(
    r"^(?:node=\S+ )?type=(?P<type>\S+) msg=audit\((?P<sec>\d{1,11})\.(?P<ms>\d{3}):(?P<serial>\d{1,20})\):"
    r"\s?(?P<body>.*)$"
)
_FIELD_RE = re.compile(r"([A-Za-z_][\w\[\]\-]*)=(\"[^\"]*\"|'[^']*'|\S*)")
_HEX_RE = re.compile(r"(?:[0-9A-Fa-f]{2})+")
_ARG_RE = re.compile(r"^a(\d{1,6})(?:\[(\d{1,6})\])?$")
_ARG_LOOSE = re.compile(r"^a\d+(?:\[\d*\])?$")
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._+\-]")
_GLOB = re.compile(r"[*?\[]")
DIRECTORY_CLASSES: tuple[tuple[str, str], ...] = (
    ("/usr/", "system"),
    ("/bin/", "system"),
    ("/sbin/", "system"),
    ("/lib", "system"),
    ("/opt/exploration/", "sandbox"),
    ("/tmp/", "temporary"),
    ("/var/tmp/", "temporary"),
    ("/dev/shm/", "temporary"),
)
_ARG_SPLIT = re.compile(r"[=:,;\s'\"]+")
_IGNORED_PREFIXES = ("----", "time->", "<no matches>")

_LOG = get_logger(__name__)


class AuditInputError(ValueError):
    """The window, the allowlist or the input could not be used; no summary is produced."""


@dataclass(frozen=True)
class Record:
    type: str
    time: float
    serial: int
    fields: dict[str, list[str]]

    def get(self, name: str) -> str | None:
        values = self.fields.get(name)
        return values[0] if values else None

    def repeated(self) -> bool:
        return any(len(values) > 1 for values in self.fields.values())


@dataclass
class ParsedLog:
    records: list[Record] = field(default_factory=list)
    lines: int = 0
    malformed: int = 0
    ignored: int = 0
    sha256: str | None = None  # set when parsed from bytes; provenance of the input
    size: int | None = None


@dataclass(frozen=True)
class Allowlist:
    networks: tuple[tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, int | None], ...] = ()
    executables: frozenset[str] = frozenset()
    rules: tuple[str, ...] = ()
    sha256: str | None = None
    owner_uid: int | None = None
    mode: str | None = None
    owner_controlled: bool = False

    def allows_destination(self, address: ipaddress.IPv4Address | ipaddress.IPv6Address, port: int) -> bool:
        return any(address in net and (allowed is None or allowed == port) for net, allowed in self.networks)


# --- parsing ---------------------------------------------------------------------------------------------------


def _parse_line(raw_line: str, parsed: ParsedLog) -> None:
    parsed.lines += 1
    line = raw_line.split("\x1d", 1)[0].rstrip("\r").rstrip()
    if not line or line.startswith(_IGNORED_PREFIXES):
        parsed.ignored += 1
        return
    match = _HEADER_RE.match(line)
    if match is None:
        parsed.malformed += 1
        return
    try:
        moment = int(match.group("sec")) + int(match.group("ms")) / 1000
        serial = int(match.group("serial"))
    except (ValueError, OverflowError):
        parsed.malformed += 1
        return
    fields: dict[str, list[str]] = {}
    for key, value in _FIELD_RE.findall(match.group("body")):
        fields.setdefault(key, []).append(value)
    parsed.records.append(Record(type=match.group("type").upper(), time=moment, serial=serial, fields=fields))


def parse_audit_lines(lines: Iterable[str]) -> ParsedLog:
    """Parse already-split lines (each one record line, without its ``\\n``)."""

    parsed = ParsedLog()
    for line in lines:
        _parse_line(line, parsed)
    return parsed


def parse_audit_bytes(data: bytes) -> ParsedLog:
    """Split on ``\\n`` only (``\\x1d`` and other separators stay inside the line) and parse."""

    parts = data.split(b"\n")
    if parts and parts[-1] == b"":
        parts.pop()
    parsed = parse_audit_lines(part.decode("utf-8", "replace") for part in parts)
    parsed.sha256 = hashlib.sha256(data).hexdigest()
    parsed.size = len(data)
    return parsed


def decode_untrusted(token: str | None) -> str | None:
    """Decode an audit string field: quoted text as is, unquoted hex as UTF-8, ``(null)``/``(none)`` as None."""

    if token is None or token in ("(null)", "(none)", "?", ""):
        return None
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        return token[1:-1]
    if _HEX_RE.fullmatch(token):
        return bytes.fromhex(token).decode("utf-8", "replace")
    return token


def decode_sockaddr(token: str | None) -> dict[str, Any]:
    """Destination of a SOCKADDR ``saddr`` (always hex): family, and address/port for inet families."""

    if token is None or not _HEX_RE.fullmatch(token):
        return {"family": "unknown"}
    raw = bytes.fromhex(token)
    if len(raw) < 2:
        return {"family": "unknown"}
    family = int.from_bytes(raw[0:2], "little")
    if family == 0:
        return {"family": "unspec"}  # connect(AF_UNSPEC) dissolves a UDP association: a disconnect
    if family == 1:
        return {"family": "unix"}
    if family == 16:
        return {"family": "netlink"}
    if family == 2:
        if len(raw) < 8:
            return {"family": "unknown"}
        return {"family": "inet", "port": int.from_bytes(raw[2:4], "big"), "address": ipaddress.IPv4Address(raw[4:8])}
    if family == 10:
        if len(raw) < 24:
            return {"family": "unknown"}
        address6 = ipaddress.IPv6Address(raw[8:24])
        port = int.from_bytes(raw[2:4], "big")
        if address6.ipv4_mapped is not None:
            return {"family": "inet", "port": port, "address": address6.ipv4_mapped}
        return {"family": "inet6", "port": port, "address": address6}
    return {"family": f"other:{family}"}


def destination_class(destination: dict[str, Any]) -> str:
    family = destination["family"]
    if family == "unspec":
        return "disconnect"
    if family in ("unix", "netlink", "unknown"):
        return str(family)
    if family not in ("inet", "inet6"):
        return "other_family"
    address = destination["address"]
    if any(address in net for net in LOOPBACK_NETWORKS if net.version == address.version):
        return "loopback"
    if any(address in net for net in PRIVATE_NETWORKS if net.version == address.version):
        return "private"
    return "public"


def _format_destination(destination: dict[str, Any]) -> str:
    address = destination["address"]
    if address.version == 6:
        return f"[{address}]:{destination['port']}"
    return f"{address}:{destination['port']}"


def directory_classes(settings: ExplorationSettings) -> tuple[tuple[str, str], ...]:
    """Generic system classes plus the classes the settings define (agent home, extracts root, jobs root)."""

    local = (
        (f"{settings.extracts_root}/", "extracts"),
        (f"{settings.jobs_root}/", "jobs"),
        (f"{settings.agent_home}/", "agent-home"),
    )
    return local + DIRECTORY_CLASSES


def display_executable(exe: str, settings: ExplorationSettings) -> str:
    """Directory class plus a restricted basename (``[A-Za-z0-9._+-]``, at most 32 characters) and a short hash.

    A path under a licensed-data directory (from the settings) shows only its class. Executable names stay a small
    agent-controlled channel into the summary; this keeps it narrow, it does not close it.
    """

    digest = hashlib.sha256(exe.encode("utf-8", "surrogateescape")).hexdigest()[:8]
    normalised = os.path.normpath(exe) if exe.startswith("/") else exe
    for root, label in settings.licensed_path_classes():
        if _within(normalised, [str(root)]):
            return f"{label}#{digest}"
    directory = next(
        (label for prefix, label in directory_classes(settings) if normalised.startswith(prefix)), "other"
    )
    if not normalised.startswith("/"):
        directory = "unknown"
    name = _UNSAFE_NAME.sub("?", normalised.rsplit("/", 1)[-1])[:EXE_DISPLAY_LIMIT]
    return f"{directory}:{name}#{digest}"


# --- allowlist and window --------------------------------------------------------------------------------------


def _is_private_network(network: ipaddress.IPv4Network | ipaddress.IPv6Network) -> bool:
    return any(
        network.version == other.version and network.subnet_of(other)  # type: ignore[arg-type]
        for other in (*PRIVATE_NETWORKS, *LOOPBACK_NETWORKS)
    )


def _parse_allowlist_text(text: str) -> tuple[list[tuple[Any, int | None]], set[str], list[str]]:
    networks: list[tuple[Any, int | None]] = []
    executables: set[str] = set()
    rules: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        tokens = line.split("#", 1)[0].split()
        if not tokens:
            continue
        if tokens[0] == "net" and len(tokens) == 3:
            try:
                network = ipaddress.ip_network(tokens[1], strict=True)
            except ValueError as exc:
                raise AuditInputError(f"allowlist line {number}: bad address or network") from exc
            limit = MIN_IPV4_PREFIX if network.version == 4 else MIN_IPV6_PREFIX
            if network.prefixlen < limit:
                raise AuditInputError(f"allowlist line {number}: network broader than /{limit}")
            if tokens[2] == "*":
                single_host = network.num_addresses == 1
                if not single_host and not _is_private_network(network):
                    raise AuditInputError(f"allowlist line {number}: wildcard port on a public range needs one host")
                port: int | None = None
            elif tokens[2].isdigit() and len(tokens[2]) <= 5 and 0 < int(tokens[2]) < 65536:
                port = int(tokens[2])
            else:
                raise AuditInputError(f"allowlist line {number}: port must be 1-65535 or *")
            networks.append((network, port))
        elif tokens[0] == "exec" and len(tokens) == 2 and "/" not in tokens[1]:
            executables.add(tokens[1])
        else:
            raise AuditInputError(f"allowlist line {number}: expected 'net ADDRESS PORT' or 'exec NAME'")
        rules.append(" ".join(tokens))
    return networks, executables, rules


def allowlist_from_text(text: str, *, owner_controlled: bool = False) -> Allowlist:
    """An allowlist built in memory (library use and tests); not owner-controlled unless the caller says so."""

    networks, executables, rules = _parse_allowlist_text(text)
    return Allowlist(
        networks=tuple(networks),
        executables=frozenset(executables),
        rules=tuple(rules),
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        owner_controlled=owner_controlled,
    )


def _trusted_owner_uids() -> set[int]:
    return {0}  # root only: the data account is not trusted to vouch for network expectations


def _agent_groups(agent_uid: int) -> set[int] | None:
    try:
        entry = pwd.getpwuid(agent_uid)
        return set(os.getgrouplist(entry.pw_name, entry.pw_gid))
    except (KeyError, OSError):
        return None


def file_is_owner_controlled(info: os.stat_result, settings: ExplorationSettings) -> bool:
    """Owned by root and not writable by the agent account (from the settings) through its mode bits."""

    groups = _agent_groups(settings.agent_uid)
    group_writable = bool(info.st_mode & stat.S_IWGRP) and (groups is None or info.st_gid in groups)
    return (
        info.st_uid in _trusted_owner_uids()
        and info.st_uid != settings.agent_uid
        and not info.st_mode & stat.S_IWOTH
        and not group_writable
    )


@dataclass(frozen=True)
class FileEvidence:
    """Owner and mode of the input file or the output directory, and whether the owner controls it."""

    kind: str  # "file", "stdin" or "directory"
    path: str | None
    owner_uid: int | None
    mode: str | None
    owner_controlled: bool
    reason: str | None = None  # why the agent account could write it (None when it cannot)

    def record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "path": self.path,
            "owner_uid": self.owner_uid,
            "mode": self.mode,
            "owner_controlled": self.owner_controlled,
            "agent_write_reason": self.reason,
        }


def _agent_write_reason(
    info: os.stat_result, path: str | int, identity: IdentityState, settings: ExplorationSettings
) -> str | None:
    """Why the agent account could write this file or directory, or None if it cannot.

    What matters is the agent's effective access, not who owns the object: an owner's private directory owned by a
    non-root administrator is fine. Ownership is only meaningful in the initial user namespace.
    """

    if not identity.initial_user_namespace:
        return "ownership_unverifiable_outside_initial_user_namespace"
    if info.st_uid == settings.agent_uid:
        return "owned_by_agent_account"
    if info.st_mode & stat.S_IWOTH:
        return "writable_by_others"
    groups = _agent_groups(settings.agent_uid)
    if info.st_mode & stat.S_IWGRP and (groups is None or info.st_gid in groups):
        return "writable_by_agent_group" if groups is not None else "group_writable_agent_groups_unknown"
    if os.getuid() == settings.agent_uid:
        target = f"/proc/self/fd/{path}" if isinstance(path, int) else path
        if os.access(target, os.W_OK):
            return "writable_by_access_check"
    return None


def _owner_reason(
    info: os.stat_result, path: Path, handle: str | int, identity: IdentityState, settings: ExplorationSettings
) -> str | None:
    """Why the audit input or output directory is NOT owner-controlled, or None (owner decision D3).

    Owner-controlled means: in the initial user namespace; owned by root or a trusted administrator listed in the
    settings; not writable by the agent account (effective access: owner, other bits, the agent's groups, and an
    access check when run as the agent); and no parent directory up to ``/`` writable by the agent account.
    """

    if not identity.initial_user_namespace:
        return "ownership_unverifiable_outside_initial_user_namespace"
    if info.st_uid == settings.agent_uid:
        return "owned_by_agent_account"
    if info.st_uid != 0 and info.st_uid not in settings.trusted_admin_uids:
        return "owner_not_root_or_trusted_administrator"
    reason = _agent_write_reason(info, handle, identity, settings)
    if reason is not None:
        return reason
    for parent in path.parents:
        try:
            parent_info = os.stat(parent)
        except OSError:
            return "parent_directory_unverifiable"
        if _agent_write_reason(parent_info, str(parent), identity, settings) is not None:
            return "parent_directory_writable_by_agent"
    return None


def output_location_evidence(output: Path, identity: IdentityState, settings: ExplorationSettings) -> FileEvidence:
    """The directory the summary is created in; the agent account must not be able to write it."""

    directory = output.absolute().parent
    try:
        info = os.stat(directory)
    except OSError as exc:
        raise AuditInputError(f"output directory cannot be examined ({type(exc).__name__})") from exc
    reason = "not_a_directory" if not stat.S_ISDIR(info.st_mode) else _owner_reason(
        info, directory, str(directory), identity, settings
    )
    return FileEvidence(
        kind="directory",
        path=str(directory),
        owner_uid=info.st_uid,
        mode=oct(stat.S_IMODE(info.st_mode)),
        owner_controlled=reason is None,
        reason=reason,
    )


def load_allowlist(path: Path, *, settings: ExplorationSettings, identity: IdentityState | None = None) -> Allowlist:
    """Owner-supplied expectations, one rule per line (``#`` starts a comment):

    ``net <address-or-network> <port|*>`` allows connect destinations (no broader than /16 IPv4 or /32 IPv6; a
    wildcard port on a public range only for a single host); ``exec <name>`` allows a network-fetch tool by name.
    Any other line is refused, as is a symlink, a FIFO or anything but a regular file. The sha256, owner, mode and
    rules are recorded; the file counts as owner-controlled only if it is root-owned, not writable by the agent
    account through its mode bits and, when the reader runs as the agent account, ``os.access`` denies writing.
    """

    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise AuditInputError(f"allowlist could not be opened ({type(exc).__name__}; symlinks are refused)") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1024 * 1024:
            raise AuditInputError("allowlist is not a regular file under 1 MiB")
        data = os.read(fd, 1024 * 1024 + 1)
    except OSError as exc:
        raise AuditInputError(f"allowlist could not be read ({type(exc).__name__})") from exc
    finally:
        os.close(fd)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AuditInputError("allowlist is not UTF-8") from exc
    networks, executables, rules = _parse_allowlist_text(text)
    controlled = file_is_owner_controlled(info, settings)
    if not (identity if identity is not None else observe_identity()).initial_user_namespace:
        controlled = False  # file ownership is relative inside a user namespace
    if os.getuid() == settings.agent_uid and os.access(path, os.W_OK, follow_symlinks=False):
        controlled = False  # writable for the agent despite the mode bits (an ACL, for example)
    return Allowlist(
        networks=tuple(networks),
        executables=frozenset(executables),
        rules=tuple(rules),
        sha256=hashlib.sha256(data).hexdigest(),
        owner_uid=info.st_uid,
        mode=oct(stat.S_IMODE(info.st_mode)),
        owner_controlled=controlled,
    )


def parse_window_bound(text: str) -> datetime:
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as exc:
        raise AuditInputError(f"window bound is not ISO-8601: {text!r}") from exc
    if moment.tzinfo is None:
        raise AuditInputError("window bounds must carry a UTC offset")
    try:
        bound = moment.astimezone(UTC)
        bound.timestamp()
    except (OverflowError, ValueError, OSError) as exc:
        raise AuditInputError("window bound is outside the representable range") from exc
    return bound


# --- analysis --------------------------------------------------------------------------------------------------


def _within(path: str, roots: Sequence[str]) -> bool:
    return any(path == root or path.startswith(root + "/") for root in roots)


def _event_args(records: list[Record]) -> tuple[list[str], bool]:
    """Reassembled EXECVE arguments, and whether an argument key was malformed (e.g. thousands of digits)."""

    parts: dict[int, dict[int, str]] = {}
    malformed = False
    for record in records:
        if record.type != "EXECVE":
            continue
        for key, tokens in record.fields.items():
            match = _ARG_RE.match(key)
            if match is None:
                malformed = malformed or bool(_ARG_LOOSE.match(key))
                continue
            for token in tokens:
                decoded = decode_untrusted(token) or ""
                parts.setdefault(int(match.group(1)), {})[int(match.group(2) or 0)] = decoded
    args = ["".join(chunks[index] for index in sorted(chunks)) for _, chunks in sorted(parts.items())]
    return args, malformed


_PLAIN_ARG = re.compile(r"^a(\d{1,6})$")
_SPLIT_ARG = re.compile(r"^a(\d{1,6})\[(\d{1,6})\]$")
_ARG_LEN = re.compile(r"^a(\d{1,6})_len$")


def _token_bytes(token: str) -> int | None:
    """Byte length of an audit string value: quoted text as UTF-8, unquoted hex as decoded bytes."""

    if len(token) >= 2 and token[0] == token[-1] == '"':
        return len(token[1:-1].encode("utf-8"))
    if _HEX_RE.fullmatch(token):
        return len(token) // 2
    return None


_EXIT_VALUE = re.compile(r"^-?\d{1,10}$")


def syscall_status(syscall: Record) -> str | None:
    """``"yes"`` or ``"no"`` only from exactly one recognised ``success`` field with a parseable ``exit``."""

    success = syscall.fields.get("success", [])
    exits = syscall.fields.get("exit", [])
    if len(success) != 1 or success[0] not in ("yes", "no") or len(exits) != 1 or not _EXIT_VALUE.match(exits[0]):
        return None
    return success[0]


def _absolute_cwd(record: Record) -> str | None:
    cwd = decode_untrusted(record.get("cwd"))
    return cwd if cwd is not None and cwd.startswith("/") else None


def path_record_problems(syscall: Record, records: list[Record], *, require_path: bool) -> list[str]:
    """PATH and CWD consistency for one event: ``items`` equals the PATH records present, their ``item`` indexes are
    unique and contiguous from 0, every PATH has a nonempty ``name``, and every CWD has an absolute ``cwd`` (a
    relative name needs one). Names and directories are never reported, only the problem."""

    problems: list[str] = []
    paths = [record for record in records if record.type == "PATH"]
    items = syscall.fields.get("items", [])
    if len(items) != 1 or not items[0].isdigit() or len(items[0]) > 4 or int(items[0]) != len(paths):
        problems.append("items_do_not_match_path_records")
    indexes = [record.fields.get("item", []) for record in paths]
    if any(len(index) != 1 or not index[0].isdigit() or len(index[0]) > 4 for index in indexes) or sorted(
        int(index[0]) for index in indexes if len(index) == 1 and index[0].isdigit() and len(index[0]) <= 4
    ) != list(range(len(paths))):
        problems.append("path_item_indexes_not_unique_and_contiguous")
    names = [decode_untrusted(record.get("name")) for record in paths]
    if not all(names):
        problems.append("path_record_without_usable_name")
    if require_path and not paths:
        problems.append("missing_path_record")
    cwds = [record for record in records if record.type == "CWD"]
    if any(_absolute_cwd(record) is None for record in cwds):
        problems.append("cwd_record_without_usable_cwd")
    if any(name and not name.startswith("/") for name in names) and not cwds:
        problems.append("relative_name_without_cwd")
    return problems


def execve_problems(records: list[Record], *, require: bool) -> list[str]:
    """Why the EXECVE evidence of one event is incomplete or inconsistent (names only, never argument values).

    ``require`` is true for a successful execve: then an EXECVE record, a PATH record and an absolute CWD must exist.
    A failed execve may carry less, but whatever it carries must still be consistent.
    """

    execves = [record for record in records if record.type == "EXECVE"]
    problems: list[str] = []
    if require:
        if not execves:
            return ["missing_execve_record"]
        if not any(r.type == "PATH" for r in records) or not any(
            r.type == "CWD" and _absolute_cwd(r) is not None for r in records
        ):
            problems.append("missing_path_or_cwd_record")
    if not execves:
        return problems
    argc_values = [value for record in execves for value in record.fields.get("argc", [])]
    if len(argc_values) != 1 or not argc_values[0].isdigit() or len(argc_values[0]) > 6:
        return problems + ["argc_missing_or_invalid"]
    argc = int(argc_values[0])
    plain: Counter[int] = Counter()
    fragments: dict[int, Counter[int]] = {}
    pieces: dict[int, dict[int, str]] = {}
    lengths: dict[int, list[str]] = {}
    for record in execves:
        for key, tokens in record.fields.items():
            if key == "argc":
                continue
            if (match := _PLAIN_ARG.match(key)) is not None:
                plain[int(match.group(1))] += len(tokens)
            elif (match := _SPLIT_ARG.match(key)) is not None:
                index, fragment = int(match.group(1)), int(match.group(2))
                fragments.setdefault(index, Counter())[fragment] += len(tokens)
                pieces.setdefault(index, {})[fragment] = tokens[0]
            elif (match := _ARG_LEN.match(key)) is not None:
                lengths.setdefault(int(match.group(1)), []).extend(tokens)
            else:
                problems.append("unexpected_execve_field")
    if any(count > 1 for count in plain.values()) or any(
        count > 1 for counter in fragments.values() for count in counter.values()
    ):
        problems.append("duplicate_argument_or_fragment")
    if set(plain) & set(fragments):
        problems.append("argument_both_whole_and_split")
    if set(plain) | set(fragments) != set(range(argc)):
        problems.append("argument_indexes_do_not_match_argc")
    for index, counter in fragments.items():
        if sorted(counter) != list(range(len(counter))):
            problems.append("fragment_indexes_not_contiguous")
        declared = lengths.get(index, [])
        sizes = [_token_bytes(pieces[index][fragment]) for fragment in sorted(pieces[index])]
        if len(declared) != 1 or not declared[0].isdigit() or None in sizes or int(declared[0]) != sum(
            size for size in sizes if size is not None
        ):
            problems.append("fragment_length_mismatch")
    if set(lengths) - set(fragments):
        problems.append("length_without_fragments")
    return sorted(set(problems))


def _abs(path: str, cwd: str | None) -> str:
    """Absolute, normalised path: repeated slashes collapsed (including a leading //), then . and .. resolved."""

    joined = path if path.startswith("/") or cwd is None else os.path.join(cwd, path)
    return os.path.normpath(re.sub(r"/+", "/", joined))


def _collapse(text: str) -> str:
    text = re.sub(r"/+", "/", text)
    while "/./" in text:
        text = text.replace("/./", "/")
    return text


def _expand_home(text: str, settings: ExplorationSettings) -> str:
    home = str(settings.agent_home)
    text = re.sub(r"\$\{HOME(?::?[-=+?][^}]*)?\}", lambda _m: home, text)
    text = text.replace("$HOME", home)
    name = re.escape(settings.agent_account_name)
    return re.sub(rf"(^|[=:,;\s\"'])~(?:{name})?(?=/|$)", lambda m: m.group(1) + home, text)


def _glob_reaches(pattern: str, roots: Sequence[str]) -> bool:
    """True if an absolute glob pattern names a licensed directory or something inside it, component by component."""

    parts = [part for part in pattern.split("/") if part]
    for root in roots:
        root_parts = [part for part in root.split("/") if part]
        if len(parts) >= len(root_parts) and all(
            fnmatch.fnmatchcase(root_part, part) for part, root_part in zip(parts, root_parts, strict=False)
        ):
            return True
    return False


def argument_names_licensed_path(arg: str, cwd: str | None, settings: ExplorationSettings) -> bool:
    """True if the argument, an option value in it, or a path-like piece of it names a licensed path.

    ``~``, ``~<agent account>``, ``$HOME``, ``${HOME}`` and ``${HOME:-...}`` are expanded to the agent's home (all
    from the settings) and quotes are
    dropped. A glob piece counts only if it contains ``/`` and, matched component by component (relative ones
    against the working directory), could name a licensed directory or something inside it. The shell expands these
    before ``exec`` in normal use, so this is defence in depth.
    """

    roots = [os.path.normpath(str(path)) for path in settings.licensed_paths()]
    expanded = _expand_home(arg, settings).replace('"', "").replace("'", "")
    # Whole path components only: a sibling sharing a prefix (<root>-other) or a path resolving outside the root
    # (<root>/../x) is not a match; descendants, option values and globs are.
    for piece in [expanded, *_ARG_SPLIT.split(expanded)]:
        if not piece or piece.startswith("-"):
            continue
        if _GLOB.search(piece) is not None:
            if "/" in piece and (piece.startswith("/") or cwd is not None):
                if _glob_reaches(_abs(piece, cwd), roots):
                    return True
            continue
        if "/" in piece or piece in (".", ".."):
            if _within(_abs(piece, cwd), roots):
                return True
    return False


def _is_lifecycle(kind: str) -> bool:
    if kind in LIFECYCLE_TYPES:
        return True
    match = re.fullmatch(r"UNKNOWN\[(\d{1,6})\]", kind)
    return match is not None and int(match.group(1)) in LIFECYCLE_NUMBERS


def _is_rule_change(record: Record) -> bool:
    """A CONFIG_CHANGE that adds, removes or updates an audit rule, or changes whether auditing is enabled."""

    if record.type not in ("CONFIG_CHANGE", "UNKNOWN[1305]"):
        return False
    ops = {decode_untrusted(token) for token in record.fields.get("op", [])}
    return bool(ops & RULE_CHANGE_OPS) or "audit_enabled" in record.fields


def _coverage(
    parsed: ParsedLog,
    start: float,
    end: float,
    max_gap_seconds: float,
    malformed_threshold: int,
    anomalies: Counter[str],
    acknowledge_outside_state_changes: bool,
) -> dict[str, Any]:
    times = sorted(record.time for record in parsed.records)
    reasons: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {
        "max_gap_allowed_seconds": max_gap_seconds,
        "malformed_lines": parsed.malformed,
        "malformed_threshold": malformed_threshold,
        "event_anomalies_in_window": dict(sorted(anomalies.items())),
    }
    if not times:
        reasons.append("no_records")
    else:
        report["export_first_record_utc"] = datetime.fromtimestamp(times[0], UTC).isoformat()
        report["export_last_record_utc"] = datetime.fromtimestamp(times[-1], UTC).isoformat()
        if times[0] > start:
            reasons.append("export_starts_after_window_start")
        if times[-1] < end:
            reasons.append("export_ends_before_window_end")
        if not any(start <= t <= end for t in times):
            reasons.append("no_records_in_window")  # brackets and gaps alone never show observation
        before = [t for t in times if t <= start]
        after = [t for t in times if t >= end]
        low = before[-1] if before else times[0]
        high = after[0] if after else times[-1]
        span = [t for t in times if low <= t <= high]
        gaps = [(b - a, a) for a, b in zip(span, span[1:], strict=False)]
        largest = max(gaps, default=(0.0, low))
        report["max_gap_seconds"] = round(largest[0], 3)
        report["max_gap_starts_utc"] = datetime.fromtimestamp(largest[1], UTC).isoformat()
        if largest[0] > max_gap_seconds:
            reasons.append("gap_exceeds_limit")
    inside = Counter(r.type for r in parsed.records if _is_lifecycle(r.type) and start <= r.time <= end)
    outside_records = [r for r in parsed.records if _is_lifecycle(r.type) and not start <= r.time <= end]
    outside = Counter(r.type for r in outside_records)
    rule_changes = sum(1 for r in parsed.records if _is_rule_change(r))
    report["lifecycle_records_in_window"] = dict(sorted(inside.items()))
    report["lifecycle_records_outside_window"] = dict(sorted(outside.items()))
    report["rule_changes_in_export"] = rule_changes
    report["rotations_in_window"] = sum(1 for r in parsed.records if r.type in ROTATE_TYPES and start <= r.time <= end)
    if inside:
        reasons.append("audit_state_change_in_window")
    if rule_changes:
        reasons.append("audit_rules_changed_in_export")  # never acknowledgeable
    if any(not _is_rule_change(r) for r in outside_records):
        if acknowledge_outside_state_changes:
            warnings.append("audit_state_change_outside_window_acknowledged")
        else:
            reasons.append("audit_state_change_outside_window")
    if parsed.malformed > malformed_threshold:
        reasons.append("malformed_lines_above_threshold")
    if anomalies:
        reasons.append("damaged_events_in_window")
    report["reasons"] = reasons
    report["warnings"] = warnings
    report["covered"] = not reasons
    return report


@dataclass
class _Tally:
    """Counters for one side of the window; only the in-window tally is reported in full."""

    raw_exes: Counter[str] = field(default_factory=Counter)
    raw: Counter[str] = field(default_factory=Counter)
    net_class: Counter[str] = field(default_factory=Counter)
    net_exe_class: Counter[tuple[str, str]] = field(default_factory=Counter)
    listed: dict[str, Counter[tuple[str, str, bool]]] = field(
        default_factory=lambda: {"public": Counter(), "private": Counter()}
    )
    exec_exes: Counter[str] = field(default_factory=Counter)
    fetch: Counter[str] = field(default_factory=Counter)
    licensed_exec: Counter[str] = field(default_factory=Counter)
    licensed_args: Counter[str] = field(default_factory=Counter)
    findings: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    other_keys: Counter[str] = field(default_factory=Counter)
    anomalies: Counter[str] = field(default_factory=Counter)
    syscalls: int = 0


def _analyse_event(
    records: list[Record], tally: _Tally, rules: Allowlist, settings: ExplorationSettings, private_is_finding: bool
) -> None:
    roots = [os.path.normpath(str(path)) for path in settings.licensed_paths()]
    agent_uid = settings.agent_uid
    types = Counter(record.type for record in records)
    syscalls = [record for record in records if record.type == "SYSCALL"]
    if any(types[kind] > 1 for kind in UNIQUE_PER_EVENT):
        tally.anomalies["duplicate_records_under_one_event_id"] += 1
    if any(record.repeated() for record in records):
        tally.anomalies["repeated_field_in_record"] += 1
    if not syscalls:
        if any(kind in SYSCALL_AUX_TYPES for kind in types):
            tally.anomalies["syscall_records_without_syscall"] += 1
        return
    cwd_record = next((r for r in records if r.type == "CWD"), None)
    cwd = _absolute_cwd(cwd_record) if cwd_record else None
    path_names = [
        name
        for r in records
        if r.type == "PATH"
        for name in (decode_untrusted(token) for token in r.fields.get("name", []))
        if name
    ]
    touched_licensed = any(
        _within(_abs(name, cwd), roots) for name in path_names if name.startswith("/") or cwd is not None
    )
    args, args_malformed = _event_args(records)
    if args_malformed:
        tally.anomalies["malformed_execve_argument_key"] += 1
    for syscall in syscalls:
        tally.syscalls += 1
        if any(syscall.get(name) is None for name in REQUIRED_SYSCALL_FIELDS):
            tally.anomalies["unusable_syscall_record"] += 1
        keys = {
            key for token in syscall.fields.get("key", []) for key in (decode_untrusted(token) or "").split("\x01") if key
        }
        exe_raw = decode_untrusted(syscall.get("exe")) or "(unknown)"
        exe = display_executable(exe_raw, settings)
        if not keys & {KEY_RAWREAD, KEY_AGENTNET, KEY_AGENTEXEC}:
            tally.other_keys["(none)" if not keys else "other"] += 1
        identities: list[int | None] = []
        for name in IDENTITY_FIELDS:
            for value in syscall.fields.get(name) or [""]:
                identities.append(int(value) if value.isdigit() and len(value) <= 10 else None)
        status = syscall_status(syscall)
        if keys & {KEY_RAWREAD, KEY_AGENTNET, KEY_AGENTEXEC} and status is None:
            tally.anomalies["unrecognised_syscall_status"] += 1  # no leniency without a recognised outcome
        if KEY_RAWREAD in keys:
            if path_record_problems(syscall, records, require_path=True):
                tally.anomalies["incomplete_open_evidence"] += 1
            tally.raw["events"] += 1
            tally.raw_exes[exe] += 1
            if syscall.get("success") != "yes":
                tally.raw["failed_events"] += 1
            if agent_uid in identities:
                tally.raw["events_by_agent"] += 1
                tally.findings[("raw_read_by_agent", exe, "")] += 1
            if None in identities:
                tally.raw["identity_unparseable"] += 1
                tally.findings[("raw_read_identity_unparseable", exe, "")] += 1
        elif touched_licensed and (agent_uid in identities or None in identities):
            tally.raw["licensed_path_records_without_rawread_key"] += 1
            tally.findings[("licensed_path_in_record_by_agent", exe, "")] += 1
        if KEY_AGENTNET in keys:
            sockaddr_records = [r for r in records if r.type == "SOCKADDR"]
            if len(sockaddr_records) != 1 or sockaddr_records[0].get("saddr") is None or path_record_problems(
                syscall, records, require_path=False
            ):
                tally.anomalies["incomplete_connect_evidence"] += 1
            for sockaddr in [r for r in records if r.type == "SOCKADDR"] or [None]:
                destination = decode_sockaddr(sockaddr.get("saddr") if sockaddr else None)
                klass = destination_class(destination)
                tally.net_class[klass] += 1
                tally.net_exe_class[(exe, klass)] += 1
                if klass == "unknown":
                    tally.findings[("connect_destination_unknown", exe, "")] += 1
                elif klass == "other_family":
                    tally.findings[("connect_unexpected_family", exe, str(destination["family"]))] += 1
                elif klass in ("public", "private"):
                    shown = _format_destination(destination)
                    if destination["address"] in METADATA_ADDRESSES:
                        tally.listed[klass][(shown, exe, False)] += 1
                        tally.findings[("cloud_metadata_destination", exe, shown)] += 1  # never allowlisted
                        continue
                    allowed = rules.allows_destination(destination["address"], destination["port"])
                    tally.listed[klass][(shown, exe, allowed)] += 1
                    if not allowed and (klass == "public" or private_is_finding):
                        tally.findings[(f"unexpected_{klass}_destination", exe, shown)] += 1
        if KEY_AGENTEXEC in keys:
            # Failed-execution leniency only for a recognised "no"; a missing or odd status is treated as success.
            if execve_problems(records, require=status != "no") or path_record_problems(
                syscall, records, require_path=status != "no"
            ):
                tally.anomalies["incomplete_execve_evidence"] += 1
            tally.exec_exes[exe] += 1
            name = exe_raw.rsplit("/", 1)[-1]
            if name in FETCH_TOOLS:
                tally.fetch[exe] += 1
                if name not in rules.executables:
                    tally.findings[("network_fetch_tool_executed", exe, "")] += 1
            scripts = [decode_untrusted(r.get("name")) for r in records if r.type == "PATH" and r.get("item") == "0"]
            places = [exe_raw] + [_abs(script, cwd) for script in scripts if script] + ([cwd] if cwd else [])
            if any(_within(os.path.normpath(place), roots) for place in places if place.startswith("/")):
                tally.licensed_exec[exe] += 1
                tally.findings[("executed_from_licensed_path", exe, "")] += 1
            if any(argument_names_licensed_path(arg, cwd, settings) for arg in args[1:]):
                tally.licensed_args[exe] += 1
                tally.findings[("argument_references_licensed_path", exe, "")] += 1


def _finding_rows(findings: Counter[tuple[str, str, str]]) -> list[dict[str, Any]]:
    return [
        {"type": kind, "executable": exe, **({"detail": dest} if dest else {}), "count": count}
        for (kind, exe, dest), count in sorted(findings.items())
    ]


def _reader_sha256() -> str:
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except OSError:
        return "unreadable"


def summarize(
    parsed: ParsedLog,
    *,
    start: datetime,
    end: datetime,
    settings: ExplorationSettings,
    allowlist: Allowlist | None = None,
    max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS,
    malformed_threshold: int = DEFAULT_MALFORMED_THRESHOLD,
    private_is_finding: bool = True,
    acknowledge_outside_state_changes: bool = False,
    run_by_uid: int | None = None,
    identity: IdentityState | None = None,
    input_evidence: FileEvidence | None = None,
    output_evidence: FileEvidence | None = None,
) -> dict[str, Any]:
    """Counts, findings, coverage and verdict for ``[start, end]``; never includes arguments or file names.

    The agent identity, licensed paths and redaction come from ``settings`` (the CLI loads the root-owned file). ``run_by_uid`` defaults to the real uid (the CLI has no option
    for it). The outcome is indeterminate (``may_proceed`` false) when the reader runs as the agent account, when a
    finding lies outside the window in the supplied export, when a setting is not the default, when either flag is
    used by the agent account, when the allowlist is not owner-controlled, or when the input was not hashed.
    """

    if start.tzinfo is None or end.tzinfo is None:
        raise AuditInputError("window bounds must be timezone-aware")
    if end <= start:
        raise AuditInputError("window end must be after its start")
    if isinstance(max_gap_seconds, bool) or not isinstance(max_gap_seconds, (int, float)):
        raise AuditInputError("maximum gap must be a number")
    if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise AuditInputError("maximum gap must be a finite number above zero")
    if isinstance(malformed_threshold, bool) or not isinstance(malformed_threshold, int) or malformed_threshold < 0:
        raise AuditInputError("malformed threshold must be a whole number of at least zero")
    runner = os.getuid() if run_by_uid is None else run_by_uid
    observed = identity if identity is not None else observe_identity()
    agent_run = runner == settings.agent_uid
    rules = allowlist or Allowlist()
    lo, hi = start.timestamp(), end.timestamp()

    events: dict[tuple[float, int], list[Record]] = {}
    for record in parsed.records:
        events.setdefault((record.time, record.serial), []).append(record)
    inside, outside = _Tally(), _Tally()
    for (moment, _serial), records in events.items():
        _analyse_event(records, inside if lo <= moment <= hi else outside, rules, settings, private_is_finding)

    coverage = _coverage(
        parsed, lo, hi, max_gap_seconds, malformed_threshold, inside.anomalies, acknowledge_outside_state_changes
    )
    finding_rows = _finding_rows(inside.findings)
    outside_rows = _finding_rows(outside.findings)
    non_default = [
        name
        for name, value, default in (
            ("max_gap_seconds", max_gap_seconds, DEFAULT_MAX_GAP_SECONDS),
            ("malformed_threshold", malformed_threshold, DEFAULT_MALFORMED_THRESHOLD),
        )
        if value != default
    ]
    indeterminate = list(coverage["reasons"])
    if agent_run:
        indeterminate.append("run_by_agent_account")
        if not private_is_finding:
            indeterminate.append("private_not_finding_used_by_agent_account")
        if acknowledge_outside_state_changes:
            indeterminate.append("acknowledgement_used_by_agent_account")
    if outside_rows:
        indeterminate.append("findings_outside_window")
    if non_default:
        indeterminate.append("non_default_settings")
    indeterminate.extend(observed.reasons(settings.agent_uid))
    if run_by_uid is None and observed.resuid[0] != runner and "identity_inconsistent" not in indeterminate:
        indeterminate.append("identity_inconsistent")
    if input_evidence is None:
        indeterminate.append("input_provenance_unknown")
    elif input_evidence.kind == "stdin":
        indeterminate.append("input_from_stdin_unverifiable")
    elif not input_evidence.owner_controlled:
        indeterminate.append("input_not_owner_controlled")
    if output_evidence is None:
        indeterminate.append("output_location_unknown")
    elif not output_evidence.owner_controlled:
        indeterminate.append("output_location_agent_writable")
    if allowlist is not None and not (allowlist.owner_controlled and observed.initial_user_namespace):
        indeterminate.append("allowlist_not_owner_controlled")
    if parsed.sha256 is None:
        indeterminate.append("input_not_hashed")
    has_findings = bool(finding_rows)
    if not indeterminate:
        verdict = "findings" if has_findings else "clean"
    else:
        verdict = "findings_and_not_covered" if has_findings else "not_covered"

    def destinations(klass: str) -> list[dict[str, Any]]:
        return [
            {"destination": dest, "executable": exe, "allowed": allowed, "count": count}
            for (dest, exe, allowed), count in sorted(inside.listed[klass].items())
        ]

    raw_counts = {
        name: inside.raw[name]
        for name in ("events", "events_by_agent", "failed_events", "identity_unparseable",
                     "licensed_path_records_without_rawread_key")
    }  # fmt: skip
    return {
        "schema": SUMMARY_SCHEMA,
        "window": {"start_utc": start.astimezone(UTC).isoformat(), "end_utc": end.astimezone(UTC).isoformat()},
        "provenance": {
            "input_sha256": parsed.sha256,
            "input_bytes": parsed.size,
            "input_lines": parsed.lines,
            "reader_sha256": _reader_sha256(),
            "run_by_uid": runner,
            "identity": observed.record(),
            "settings": settings.provenance(),
            "input_file": input_evidence.record() if input_evidence is not None else None,
            "output_directory": output_evidence.record() if output_evidence is not None else None,
        },
        "input": {
            "lines": parsed.lines,
            "records": len(parsed.records),
            "events": len(events),
            "syscall_records_in_window": inside.syscalls,
            "malformed_lines": parsed.malformed,
            "ignored_lines": parsed.ignored,
            "syscall_records_without_watched_key": dict(sorted(inside.other_keys.items())),
        },
        "agent_auid": settings.agent_uid,
        "run_by_uid": runner,
        "evidence_note": EVIDENCE_NOTE,
        "settings": {
            "max_gap_seconds": max_gap_seconds,
            "malformed_threshold": malformed_threshold,
            "private_is_finding": private_is_finding,
            "acknowledge_outside_state_changes": acknowledge_outside_state_changes,
            "non_default": non_default,
        },
        "coverage": coverage,
        "indeterminate_reasons": indeterminate,
        "rawread": {**raw_counts, "executables": dict(sorted(inside.raw_exes.items()))},
        "agentnet": {
            "events": sum(inside.net_class.values()),
            "by_class": dict(sorted(inside.net_class.items())),
            "by_executable_and_class": [
                {"executable": exe, "class": klass, "count": count}
                for (exe, klass), count in sorted(inside.net_exe_class.items())
            ],
            "public_destinations": destinations("public"),
            "private_destinations": destinations("private"),
            "private_is_finding": private_is_finding,
        },
        "agentexec": {
            "events": sum(inside.exec_exes.values()),
            "executables": dict(sorted(inside.exec_exes.items())),
            "network_fetch_tools": dict(sorted(inside.fetch.items())),
            "licensed_path_executions": dict(sorted(inside.licensed_exec.items())),
            "licensed_path_arguments": dict(sorted(inside.licensed_args.items())),
        },
        "allowlist": {
            "supplied": allowlist is not None,
            "net_rules": len(rules.networks),
            "exec_rules": len(rules.executables),
            "rules": list(rules.rules),
            "sha256": rules.sha256,
            "owner_uid": rules.owner_uid,
            "mode": rules.mode,
            "owner_controlled": rules.owner_controlled if allowlist is not None else None,
        },
        "findings": finding_rows,
        "outside_window_findings": outside_rows,
        "verdict": verdict,
        "outcome": OUTCOMES[verdict],
        "may_proceed": verdict == "clean",
    }


# --- CLI -------------------------------------------------------------------------------------------------------


def _read_input(source: str, identity: IdentityState, settings: ExplorationSettings) -> tuple[ParsedLog, FileEvidence]:
    """Standard input (``-``) or a regular file; anything else (a FIFO, a device) is refused, never waited on."""

    try:
        if source == "-":
            data = sys.stdin.buffer.read()
            return parse_audit_bytes(data), FileEvidence("stdin", None, None, None, False)
        fd = os.open(source, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise AuditInputError("audit input must be a regular file or -")
            reason = _owner_reason(info, Path(source).absolute(), handle.fileno(), identity, settings)
            evidence = FileEvidence(
                kind="file",
                path=str(Path(source).absolute()),
                owner_uid=info.st_uid,
                mode=oct(stat.S_IMODE(info.st_mode)),
                owner_controlled=reason is None,
                reason=reason,
            )
            data = handle.read()
    except AuditInputError:
        raise
    except (OSError, ValueError) as exc:
        raise AuditInputError(f"audit text could not be read ({type(exc).__name__})") from exc
    return parse_audit_bytes(data), evidence


def _check_output_target(output: Path, sources: list[str]) -> None:
    """The output must be a new file and never the input or the allowlist, compared by resolved path and, for
    existing files, by device and inode. The final write is exclusive as well (``_write_new_file``)."""

    resolved = output.resolve(strict=False)
    for path in sources:
        if Path(path).resolve(strict=False) == resolved:
            raise AuditInputError("output is the same file as the input or the allowlist")
        try:
            if os.path.lexists(output) and os.path.samefile(path, output):
                raise AuditInputError("output is the same file as the input or the allowlist")
        except OSError:
            continue
    if os.path.lexists(output):
        raise AuditInputError("output already exists; the summary is only ever written to a new file")


def _write_new_file(path: Path, text: str) -> None:
    """Write ``text`` to a file that must not exist yet: temp file, fsync, then ``link`` (fails if it exists)."""

    directory = path.absolute().parent
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp_name, path)
        except FileExistsError as exc:
            raise AuditInputError("output appeared while the summary was written; nothing was replaced") from exc
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            _LOG.debug("EXPLORATION_AUDIT_TEMP_ALREADY_GONE")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ai_trading.tools.exploration_audit",
        description=(
            "Counts-and-verdict summary of exported raw audit records for one window, written to a NEW --output file "
            "(exit 0 only if may_proceed; 1 for violation or indeterminate; 2 for refused input, nothing written)."
        ),
    )
    parser.add_argument("--input", required=True, help="raw audit text file, or - for standard input")
    parser.add_argument("--output", type=Path, required=True, help="new file the summary JSON is written to")
    parser.add_argument("--start", required=True, help="window start, ISO-8601 with UTC offset")
    parser.add_argument("--end", required=True, help="window end, ISO-8601 with UTC offset")
    parser.add_argument("--allowlist", type=Path, help="owner-supplied expected destinations and tools")
    parser.add_argument("--max-gap-minutes", type=float, default=DEFAULT_MAX_GAP_SECONDS / 60)
    parser.add_argument("--malformed-threshold", type=int, default=DEFAULT_MALFORMED_THRESHOLD)
    parser.add_argument(
        "--private-not-finding",
        action="store_true",
        help="count private (RFC 1918, link-local, ULA) destinations without making them findings",
    )
    parser.add_argument(
        "--acknowledge-outside-state-changes",
        action="store_true",
        help="auditd lifecycle records outside the window were reviewed; report them as warnings",
    )
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except ExplorationSettingsError as exc:
        _LOG.error("EXPLORATION_AUDIT_SETTINGS_REFUSED", extra={"reason": str(exc), "error_type": type(exc).__name__})
        return 2
    try:
        start = parse_window_bound(args.start)
        end = parse_window_bound(args.end)
        identity = observe_identity()
        sources = [path for path in (args.input, args.allowlist) if path is not None and path != "-"]
        _check_output_target(args.output, [str(path) for path in sources])
        allowlist = (
            load_allowlist(args.allowlist, settings=settings, identity=identity) if args.allowlist is not None else None
        )
        parsed, input_evidence = _read_input(args.input, identity, settings)
        output_evidence = output_location_evidence(args.output, identity, settings)
        summary = summarize(
            parsed,
            start=start,
            end=end,
            allowlist=allowlist,
            max_gap_seconds=args.max_gap_minutes * 60,
            malformed_threshold=args.malformed_threshold,
            private_is_finding=not args.private_not_finding,
            acknowledge_outside_state_changes=args.acknowledge_outside_state_changes,
            settings=settings,
            identity=identity,
            input_evidence=input_evidence,
            output_evidence=output_evidence,
        )
        text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        _write_new_file(args.output, text)
    except AuditInputError as exc:
        _LOG.error("EXPLORATION_AUDIT_REFUSED", extra={"reason": str(exc)})
        return 2
    except ValueError as exc:  # a value JSON cannot represent; never written
        _LOG.error("EXPLORATION_AUDIT_REFUSED", extra={"reason": f"summary not representable ({type(exc).__name__})"})
        return 2
    except OSError as exc:
        _LOG.error("EXPLORATION_AUDIT_REFUSED", extra={"reason": f"summary could not be written ({type(exc).__name__})"})
        return 2
    _LOG.info(
        "EXPLORATION_AUDIT_SUMMARY",
        extra={
            "verdict": summary["verdict"],
            "outcome": summary["outcome"],
            "may_proceed": summary["may_proceed"],
            "findings": len(summary["findings"]),
            "indeterminate_reasons": summary["indeterminate_reasons"],
            "output": str(args.output),
        },
    )
    return 0 if summary["may_proceed"] is True else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
