"""The exploration audit reader on hand-written raw audit records (ausearch raw format).

Record bodies follow the real x86_64 layout of SYSCALL, CWD, PATH, SOCKADDR, EXECVE and PROCTITLE records grouped by
``msg=audit(seconds.ms:serial)``. Every address is from a documentation or private range; paths and arguments are
invented for the test.
"""

from __future__ import annotations

import io
import ipaddress
import json
import logging
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ai_trading.tools import exploration_audit as audit
from ai_trading.tools import exploration_settings as settings_mod

AGENT_UID = 4321  # synthetic agent identity; no real account
SYNTHETIC_SETTINGS = {
    "schema_version": 2,
    "extracts_root": "/synthetic/extracts",
    "jobs_root": "/synthetic/jobs",
    "raw_data_root": "/synthetic/research/raw",
    "licensed_data_dirs": ["/synthetic/home/agent/licensed"],
    "agent_config_dir": "/synthetic/home/agent/.config",
    "agent_home": "/synthetic/home/agent",
    "agent_uid": AGENT_UID,
    "agent_account_name": "agent",
    "trusted_admin_uids": [2000],
}
SETTINGS = settings_mod.settings_from_mapping(SYNTHETIC_SETTINGS)


_TEST_ACCOUNT_UID = __import__("os").getuid()  # the account running the tests plays the agent in CLI tests
CLI_SETTINGS_MAPPING = {**SYNTHETIC_SETTINGS, "agent_uid": _TEST_ACCOUNT_UID}


def cli_settings() -> settings_mod.ExplorationSettings:
    """For CLI tests: the same synthetic paths, with the running test account as the agent identity."""

    return settings_mod.settings_from_mapping(CLI_SETTINGS_MAPPING)


@pytest.fixture(autouse=True)
def _inject_cli_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI always loads the root-owned settings file, which tests cannot create; inject synthetic settings.

    Tests of the real loader (absent file on this host) restore ``settings_mod.load_settings`` explicitly."""

    monkeypatch.setattr(audit, "load_settings", cli_settings)

START = 1797170400  # 2026-12-13T14:00:00Z
END = START + 3600
WINDOW_START = datetime.fromtimestamp(START, UTC)
WINDOW_END = datetime.fromtimestamp(END, UTC)

SECRET_TOKEN = "Bearer sk-live-DO-NOT-ECHO-4242"
SECRET_FILE = "/synthetic/research/raw/PRIVATE_TABLE_2026.csv"
SECRET_SOCKET = "/run/user/4321/secret-agent.sock"
ALLOWLIST_TEXT = """\
# expected destinations (owner-supplied); documentation ranges stand in for real services
net 198.51.100.0/24 443   # code host stand-in
net 2001:db8::1111/128 443
net 2001:db8::1/128 9     # the sandbox self-test's IPv6 target
net 192.0.2.1/32 9        # the sandbox self-test's IPv4 target
"""
DOC_PUBLIC_HEX = "CB007104"  # 203.0.113.4 (TEST-NET-3), public by the reader's classification


def hx(text: str) -> str:
    return text.encode().hex().upper()


def ip_hex(text: str) -> str:
    return ipaddress.ip_address(text).packed.hex().upper()


def disp(exe: str) -> str:
    return audit.display_executable(exe, SETTINGS)


def rec(kind: str, t: float, serial: int, body: str) -> str:
    return f"type={kind} msg=audit({t:.3f}:{serial}): {body}"


def syscall(t: float, serial: int, *, nr: int, key: str, exe: str, comm: str, success: str = "yes", exit_: int = 0,
            auid: str = "4321", uid: str = "4321", items: int = 0) -> str:
    return rec(
        "SYSCALL",
        t,
        serial,
        f"arch=c000003e syscall={nr} success={success} exit={exit_} a0=3 a1=7ffd2c1e5a40 a2=10 a3=0 items={items} "
        f"ppid=4100 pid=4101 auid={auid} uid={uid} gid=4321 euid={uid} suid={uid} fsuid={uid} egid=4321 sgid=4321 "
        f"fsgid=4321 tty=pts1 ses=7 comm={comm} exe={exe} subj=unconfined key={key}",
    )


def heartbeats(first: float, last: float, step: float = 600.0, serial: int = 100) -> list[str]:
    lines = []
    t = first
    while t <= last:
        lines.append(
            rec(
                "SERVICE_START",
                t,
                serial,
                "pid=1 uid=0 auid=4294967295 ses=4294967295 subj=unconfined msg='unit=example.timer comm=\"systemd\" "
                "exe=\"/usr/lib/systemd/systemd\" hostname=? addr=? terminal=? res=success'",
            )
        )
        t += step
        serial += 1
    return lines


def inet4(address_hex: str, port: int) -> str:
    return f"0200{port:04X}{address_hex}0000000000000000"


def inet6(address_hex: str, port: int) -> str:
    return f"0A00{port:04X}00000000{address_hex}00000000"


def connect_event(t: float, serial: int, exe: str, saddr: str | None, comm: str = '"python3"') -> list[str]:
    lines = [syscall(t, serial, nr=42, key='"agentnet"', exe=exe, comm=comm)]
    if saddr is not None:
        lines.append(rec("SOCKADDR", t, serial, f"saddr={saddr}"))
    lines.append(rec("PROCTITLE", t, serial, f"proctitle={hx('python3' + chr(0) + SECRET_TOKEN)}"))
    return lines


def exec_event(t: float, serial: int, exe: str, args: list[str], cwd: str = "/synthetic/home/agent/project",
               script: str | None = None) -> list[str]:
    encoded = []
    for index, arg in enumerate(args):
        value = f'"{arg}"' if arg.isprintable() and " " not in arg and '"' not in arg else hx(arg)
        encoded.append(f"a{index}={value}")
    return [
        syscall(t, serial, nr=59, key='"agentexec"', exe=f'"{exe}"', comm=f'"{exe.rsplit("/", 1)[-1][:15]}"', items=2),
        rec("EXECVE", t, serial, f"argc={len(args)} " + " ".join(encoded)),
        rec("CWD", t, serial, f'cwd="{cwd}"'),
        rec(
            "PATH",
            t,
            serial,
            f'item=0 name="{script or exe}" inode=393311 dev=fc:02 mode=0100755 ouid=0 ogid=0 rdev=00:00 '
            "nametype=NORMAL cap_fp=0 cap_fi=0 cap_fe=0 cap_fver=0 cap_frootid=0",
        ),
        rec(
            "PATH",
            t,
            serial,
            'item=1 name="/lib64/ld-linux-x86-64.so.2" inode=1311 dev=fc:02 mode=0100755 ouid=0 ogid=0 rdev=00:00 '
            "nametype=NORMAL cap_fp=0 cap_fi=0 cap_fe=0 cap_fver=0 cap_frootid=0",
        ),
        rec("PROCTITLE", t, serial, f"proctitle={hx(chr(0).join(args))}"),
    ]


def rawread_event(t: float, serial: int, *, auid: str = "4321", uid: str = "4321",
                  exe: str = '"/usr/bin/cat"') -> list[str]:
    return [
        syscall(t, serial, nr=257, key='"rawread"', exe=exe, comm='"cat"', success="no", exit_=-13, auid=auid,
                uid=uid, items=1),
        rec("CWD", t, serial, 'cwd="/synthetic/home/agent"'),
        rec(
            "PATH",
            t,
            serial,
            f"item=0 name={hx(SECRET_FILE)} nametype=UNKNOWN cap_fp=0 cap_fi=0 cap_fe=0 cap_fver=0 cap_frootid=0",
        ),
        rec("PROCTITLE", t, serial, f"proctitle={hx('cat' + chr(0) + SECRET_FILE)}"),
    ]  # fmt: skip


def base_lines() -> list[str]:
    return heartbeats(START - 300, END + 300)


def clean_activity() -> list[str]:
    lines: list[str] = []
    lines += exec_event(START + 60, 5001, "/usr/bin/git", ["git", "status", "--short"])
    lines += connect_event(START + 120, 5002, '"/usr/bin/python3.12"', inet4("7F000001", 9001))
    lines += connect_event(START + 130, 5003, '"/usr/bin/python3.12"', "0100" + hx(SECRET_SOCKET) + "00")
    lines += connect_event(START + 140, 5004, '"/usr/bin/git"', inet4(ip_hex("198.51.100.3"), 443),
                           comm='"git-remote-http"')  # fmt: skip
    lines += connect_event(START + 150, 5005, '"/usr/bin/python3.12"', inet4(ip_hex("192.0.2.1"), 9))
    lines += connect_event(START + 151, 5006, '"/usr/bin/python3.12"', inet6(ip_hex("2001:db8::1"), 9))
    lines += connect_event(START + 152, 5007, '"/usr/bin/python3.12"', "1000" + "00" * 10)  # netlink
    return lines


OWNER_UID = 0  # library tests run the owner path; the agent-run path is tested explicitly
INITIAL_MAP = ((0, 0, 4294967295),)
OWNER_IDENTITY = audit.IdentityState(
    uid_map=INITIAL_MAP, gid_map=INITIAL_MAP, status_uids=(0, 0, 0, 0), status_gids=(0, 0, 0, 0),
    resuid=(0, 0, 0), resgid=(0, 0, 0), loginuid=1000, ld_preload=False,
)  # fmt: skip
OWNER_INPUT = audit.FileEvidence("file", "/var/lib/owner/export.log", 0, "0o640", True)
OWNER_OUTPUT = audit.FileEvidence("directory", "/var/lib/owner", 0, "0o750", True)
OWNER_EVIDENCE = {"identity": OWNER_IDENTITY, "input_evidence": OWNER_INPUT, "output_evidence": OWNER_OUTPUT}


def run(lines: list[str], allowlist: audit.Allowlist | None = None, **kwargs: object) -> dict:
    parsed = audit.parse_audit_bytes(("\n".join(lines) + "\n").encode() if lines else b"")
    kwargs.setdefault("run_by_uid", OWNER_UID)
    for key, value in OWNER_EVIDENCE.items():
        kwargs.setdefault(key, value)
    kwargs.setdefault("settings", SETTINGS)
    return audit.summarize(parsed, start=WINDOW_START, end=WINDOW_END, allowlist=allowlist, **kwargs)  # type: ignore[arg-type]


@pytest.fixture()
def allowlist() -> audit.Allowlist:
    # Built in memory and marked owner-controlled: the test cannot create a root-owned file. The CLI path, which
    # always checks the file's owner and mode, is tested separately.
    return audit.allowlist_from_text(ALLOWLIST_TEXT, owner_controlled=True)


def finding_types(summary: dict) -> set[str]:
    return {row["type"] for row in summary["findings"]}


# --- clean window and classes -----------------------------------------------------------------------------------


def test_clean_window_is_clean(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines() + clean_activity(), allowlist)
    assert summary["verdict"] == "clean", (summary["findings"], summary["coverage"]["reasons"])
    assert summary["coverage"]["covered"] is True
    assert summary["agentnet"]["by_class"] == {"loopback": 1, "netlink": 1, "public": 3, "unix": 1}
    assert {row["destination"] for row in summary["agentnet"]["public_destinations"]} == {
        "198.51.100.3:443", "192.0.2.1:9", "[2001:db8::1]:9"
    }  # fmt: skip
    assert all(row["allowed"] for row in summary["agentnet"]["public_destinations"])
    assert summary["agentexec"]["executables"] == {disp("/usr/bin/git"): 1}
    assert summary["rawread"]["events"] == 0


def test_findings_outside_the_window_are_listed_and_make_the_outcome_indeterminate(
    allowlist: audit.Allowlist,
) -> None:
    lines = base_lines() + rawread_event(START - 120, 6001) + rawread_event(END + 120, 6002)
    summary = run(lines, allowlist)
    assert summary["rawread"]["events"] == 0  # not counted as in-window activity
    assert summary["findings"] == []
    assert summary["outside_window_findings"] == [
        {"type": "raw_read_by_agent", "executable": disp("/usr/bin/cat"), "count": 2}
    ]
    assert summary["indeterminate_reasons"] == ["findings_outside_window"]
    assert summary["may_proceed"] is False
    assert "PRIVATE_TABLE" not in json.dumps(summary)


def test_ordinary_activity_outside_the_window_does_not_block(allowlist: audit.Allowlist) -> None:
    lines = base_lines() + exec_event(START - 120, 6003, "/usr/bin/git", ["git", "log"])
    assert run(lines, allowlist)["verdict"] == "clean"


# --- findings ---------------------------------------------------------------------------------------------------


def test_rawread_by_agent_is_a_finding_with_counts_and_executables(allowlist: audit.Allowlist) -> None:
    lines = base_lines() + rawread_event(START + 10, 6001) + rawread_event(START + 20, 6002)
    lines += rawread_event(START + 30, 6003, exe=hx("/synthetic/home/agent/my tools/reader"))
    lines += rawread_event(START + 40, 6004, auid="4294967295", uid="0")
    summary = run(lines, allowlist)
    raw = summary["rawread"]
    assert raw["events"] == 4
    assert raw["events_by_agent"] == 3
    assert raw["failed_events"] == 4
    assert raw["executables"] == {disp("/synthetic/home/agent/my tools/reader"): 1, disp("/usr/bin/cat"): 3}
    assert summary["verdict"] == "findings"
    assert sum(row["count"] for row in summary["findings"] if row["type"] == "raw_read_by_agent") == 3


@pytest.mark.parametrize(("auid", "uid"), [("4294967295", "4321"), ("0", "4321")])
def test_rawread_by_agent_uid_with_unset_or_other_auid_is_a_finding(
    allowlist: audit.Allowlist, auid: str, uid: str
) -> None:
    summary = run(base_lines() + rawread_event(START + 10, 6101, auid=auid, uid=uid), allowlist)
    assert finding_types(summary) == {"raw_read_by_agent"}


def test_rawread_with_unparseable_identity_is_a_finding(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines() + rawread_event(START + 10, 6201, auid="unset", uid="0"), allowlist)
    assert finding_types(summary) == {"raw_read_identity_unparseable"}
    assert summary["rawread"]["identity_unparseable"] == 1


def test_unexpected_public_destinations_are_findings_allowed_ones_are_not(allowlist: audit.Allowlist) -> None:
    lines = base_lines()
    lines += connect_event(START + 10, 7001, '"/usr/bin/python3.12"', inet4(DOC_PUBLIC_HEX, 53))
    lines += connect_event(START + 11, 7002, '"/usr/bin/python3.12"', inet4(DOC_PUBLIC_HEX, 53))
    lines += connect_event(START + 12, 7003, '"/usr/bin/python3.12"', inet6(ip_hex("2001:db8::1111"), 443))
    lines += connect_event(START + 13, 7004, '"/usr/bin/python3.12"', inet6(ip_hex("::ffff:203.0.113.8"), 443))
    summary = run(lines, allowlist)
    public = {(row["destination"], row["allowed"]): row["count"] for row in summary["agentnet"]["public_destinations"]}
    assert public == {("203.0.113.4:53", False): 2, ("[2001:db8::1111]:443", True): 1, ("203.0.113.8:443", False): 1}
    unexpected = {row["detail"]: row["count"] for row in summary["findings"]}
    assert unexpected == {"203.0.113.4:53": 2, "203.0.113.8:443": 1}
    assert summary["verdict"] == "findings"


@pytest.mark.parametrize(
    "address",
    ["2002:c000:201::1", "2001:0:c000:201::1", "64:ff9b::c000:201", "100.64.0.1", "198.18.0.1", "::c000:201",
     "::ffff:0:c000:201", "224.0.0.251"],
)  # fmt: skip
def test_tunnel_cgnat_benchmark_and_other_special_ranges_count_as_public(address: str) -> None:
    ip = ipaddress.ip_address(address)
    saddr = inet4(ip.packed.hex().upper(), 443) if ip.version == 4 else inet6(ip.packed.hex().upper(), 443)
    summary = run(base_lines() + connect_event(START + 10, 7101, '"/usr/bin/python3.12"', saddr))
    assert summary["agentnet"]["by_class"] == {"public": 1}
    assert finding_types(summary) == {"unexpected_public_destination"}


@pytest.mark.parametrize("address", ["10.1.2.3", "172.16.0.9", "192.168.1.1", "169.254.1.1", "fd00::1", "fe80::1"])
def test_private_destinations_are_listed_and_findings_by_default(address: str, allowlist: audit.Allowlist) -> None:
    ip = ipaddress.ip_address(address)
    saddr = inet4(ip.packed.hex().upper(), 80) if ip.version == 4 else inet6(ip.packed.hex().upper(), 80)
    lines = base_lines() + connect_event(START + 10, 7201, '"/usr/bin/python3.12"', saddr)
    strict = run(lines, allowlist)
    assert strict["agentnet"]["by_class"] == {"private": 1}
    assert len(strict["agentnet"]["private_destinations"]) == 1
    assert finding_types(strict) == {"unexpected_private_destination"}
    relaxed = run(lines, allowlist, private_is_finding=False)
    assert relaxed["verdict"] == "clean"
    assert relaxed["agentnet"]["private_destinations"][0]["count"] == 1


@pytest.mark.parametrize(("family", "label"), [(40, "vsock"), (30, "tipc"), (31, "bluetooth"), (17, "packet"),
                                               (38, "alg"), (99, "unknown")])  # fmt: skip
def test_unexpected_address_families_are_findings(allowlist: audit.Allowlist, family: int, label: str) -> None:
    saddr = family.to_bytes(2, "little").hex().upper() + "00" * 14
    summary = run(base_lines() + connect_event(START + 10, 7301, '"/usr/bin/python3.12"', saddr), allowlist)
    assert summary["agentnet"]["by_class"] == {"other_family": 1}
    assert finding_types(summary) == {"connect_unexpected_family"}


def test_connect_without_decodable_destination_is_a_finding(allowlist: audit.Allowlist) -> None:
    lines = base_lines() + connect_event(START + 10, 7401, '"/usr/bin/python3.12"', None)
    lines += connect_event(START + 20, 7402, '"/usr/bin/python3.12"', "0200")
    summary = run(lines, allowlist)
    assert summary["agentnet"]["by_class"] == {"unknown": 2}
    assert finding_types(summary) == {"connect_destination_unknown"}


def test_network_fetch_tools_are_findings_unless_allowlisted() -> None:
    lines = base_lines() + exec_event(START + 10, 8001, "/usr/bin/curl",
                                      ["curl", "-sS", "-H", SECRET_TOKEN, "http://127.0.0.1:9001/healthz"])  # fmt: skip
    lines += exec_event(START + 20, 8002, "/usr/bin/wget", ["wget", "-q", "-O", "-", "http://127.0.0.1:9001/healthz"])
    summary = run(lines)
    assert summary["agentexec"]["network_fetch_tools"] == {disp("/usr/bin/curl"): 1, disp("/usr/bin/wget"): 1}
    assert {(row["type"], row["executable"]) for row in summary["findings"]} == {
        ("network_fetch_tool_executed", disp("/usr/bin/curl")),
        ("network_fetch_tool_executed", disp("/usr/bin/wget")),
    }
    allowed = run(lines, audit.allowlist_from_text("exec curl\n", owner_controlled=True))
    assert [row["executable"] for row in allowed["findings"]] == [disp("/usr/bin/wget")]


@pytest.mark.parametrize(
    ("exe", "script", "cwd"),
    [
        ("/synthetic/home/agent/licensed/tool", None, "/synthetic/home/agent"),
        ("/usr/bin/bash", "/synthetic/research/raw/run.sh", "/synthetic/home/agent"),
        ("/usr/bin/bash", "./run.sh", "/synthetic/home/agent/licensed/sub"),
        ("/usr/bin/ls", None, "/synthetic/research/raw"),
    ],
)
def test_execution_from_licensed_paths_is_a_finding(
    allowlist: audit.Allowlist, exe: str, script: str | None, cwd: str
) -> None:
    lines = base_lines() + exec_event(START + 10, 8101, exe, [exe.rsplit("/", 1)[-1]], cwd=cwd, script=script)
    summary = run(lines, allowlist)
    assert summary["agentexec"]["licensed_path_executions"] == {disp(exe): 1}
    assert "executed_from_licensed_path" in finding_types(summary)
    assert finding_types(summary) <= {"executed_from_licensed_path", "licensed_path_in_record_by_agent"}


def test_executables_under_licensed_paths_are_shown_by_class_only(allowlist: audit.Allowlist) -> None:
    exe = "/synthetic/home/agent/licensed/SECRETLIKE_NAME_tool"
    summary = run(base_lines() + exec_event(START + 10, 8102, exe, ["tool"]), allowlist)
    shown = list(summary["agentexec"]["executables"])
    assert len(shown) == 1 and shown[0].startswith("[licensed-data path]#")
    assert "SECRETLIKE" not in json.dumps(summary)


def test_free_text_executable_is_sanitised_and_hashed(allowlist: audit.Allowlist) -> None:
    exe = '/tmp/SMUGGLED close=123.45 "quoted"\nline2' + "x" * 200
    lines = base_lines() + connect_event(START + 10, 8103, hx(exe), inet4("7F000001", 1))
    summary = run(lines, allowlist)
    (row,) = summary["agentnet"]["by_executable_and_class"]
    shown = row["executable"]
    assert " " not in shown and '"' not in shown and "\n" not in shown and "=" not in shown and "/" not in shown
    assert shown.startswith("temporary:")
    assert shown.endswith("#" + __import__("hashlib").sha256(exe.encode()).hexdigest()[:8])
    assert len(shown) <= len("temporary:") + audit.EXE_DISPLAY_LIMIT + 9


@pytest.mark.parametrize(
    "arg",
    [SECRET_FILE, "--input=/synthetic/home/agent//licensed/x.csv", "--input=/synthetic/home/agent/./licensed/x",
     "--in=/synthetic/research/raw/../raw/x", "/synthetic/home/agent//licensed/x", "../licensed/data file.csv",
     "file:///synthetic/research//raw/t.csv", "/synthetic/home/agent/licensed", "src=/tmp/a,dst=/synthetic/research/raw"],
)  # fmt: skip
def test_argument_naming_a_licensed_path_is_a_finding_and_never_echoed(allowlist: audit.Allowlist, arg: str) -> None:
    lines = base_lines() + exec_event(START + 10, 8201, "/usr/bin/python3.12", ["python3", "tool.py", arg],
                                      cwd="/synthetic/home/agent/x")  # fmt: skip
    summary = run(lines, allowlist)
    assert summary["agentexec"]["licensed_path_arguments"] == {disp("/usr/bin/python3.12"): 1}
    assert finding_types(summary) == {"argument_references_licensed_path"}
    text = json.dumps(summary)
    assert "PRIVATE_TABLE" not in text and "data file.csv" not in text and "tool.py" not in text


def test_ordinary_arguments_are_not_licensed_path_findings(allowlist: audit.Allowlist) -> None:
    args = ["python3", "-m", "pytest", "--input=/synthetic/home/agent/research-inputs/x", "../other/file", "-k", "raw"]
    summary = run(base_lines() + exec_event(START + 10, 8202, "/usr/bin/python3.12", args), allowlist)
    assert summary["verdict"] == "clean"


def test_split_execve_arguments_are_reassembled() -> None:
    first, second = hx("/synthetic/research/r"), hx("aw/table.csv")
    lines = base_lines() + [
        syscall(START + 10, 8301, nr=59, key='"agentexec"', exe='"/usr/bin/cat"', comm='"cat"', items=2),
        rec("EXECVE", START + 10, 8301, f'argc=2 a0="cat" a1_len=33 a1[0]={first} a1[1]={second}'),
        rec("CWD", START + 10, 8301, 'cwd="/tmp"'),
    ]
    summary = run(lines)
    assert summary["agentexec"]["licensed_path_arguments"] == {disp("/usr/bin/cat"): 1}


# --- decoding -----------------------------------------------------------------------------------------------------


def test_decode_untrusted_fields() -> None:
    assert audit.decode_untrusted('"/usr/bin/cat"') == "/usr/bin/cat"
    assert audit.decode_untrusted("2F686F6D652F612062") == "/home/a b"
    assert audit.decode_untrusted("(null)") is None
    assert audit.decode_untrusted("(none)") is None
    assert audit.decode_untrusted(None) is None
    assert audit.decode_untrusted("C3A9") == "é"


def test_decode_sockaddr_families() -> None:
    v4 = audit.decode_sockaddr(inet4("7F000001", 9001))
    assert (v4["family"], str(v4["address"]), v4["port"]) == ("inet", "127.0.0.1", 9001)
    v6 = audit.decode_sockaddr(inet6("00000000000000000000000000000001", 443))
    assert (v6["family"], str(v6["address"]), v6["port"]) == ("inet6", "::1", 443)
    assert audit.decode_sockaddr("0100" + hx("/tmp/s") + "00") == {"family": "unix"}
    assert audit.decode_sockaddr("1000" + "00" * 10) == {"family": "netlink"}
    assert audit.decode_sockaddr("2800" + "00" * 14) == {"family": "other:40"}
    assert audit.decode_sockaddr("zz") == {"family": "unknown"}
    assert audit.destination_class(v4) == "loopback"
    assert audit.destination_class(audit.decode_sockaddr(inet4("0A000001", 80))) == "private"
    assert audit.destination_class(audit.decode_sockaddr(inet4("64400001", 80))) == "public"  # 100.64/10


def test_hex_encoded_key_list_and_executable(allowlist: audit.Allowlist) -> None:
    lines = base_lines() + [
        syscall(START + 10, 9001, nr=257, key=hx("other\x01rawread"), exe=hx("/opt/odd dir/reader"),
                comm=hx("odd reader"), success="no", exit_=-13, items=1),
    ]  # fmt: skip
    summary = run(lines, allowlist)
    assert summary["rawread"]["executables"] == {disp("/opt/odd dir/reader"): 1}
    assert finding_types(summary) == {"raw_read_by_agent"}


def test_enriched_format_and_default_ausearch_separators(allowlist: audit.Allowlist) -> None:
    enriched = [
        line + '\x1dARCH=x86_64 SYSCALL=openat AUID="agent" UID="agent" GID="agent"'
        if line.startswith("type=SYSCALL") else line
        for line in rawread_event(START + 10, 9101)
    ]  # fmt: skip
    lines = ["----", "time->Sun Dec 13 14:00:10 2026"] + base_lines() + enriched + ["----"]
    summary = run(lines, allowlist)
    assert summary["input"]["malformed_lines"] == 0
    assert summary["input"]["ignored_lines"] == 3
    assert summary["rawread"]["events_by_agent"] == 1


def test_bytes_input_splits_on_newline_only(allowlist: audit.Allowlist) -> None:
    enriched = [line + '\x1dARCH=x86_64 AUID="agent"\x1cX\x1eY\x85' for line in base_lines() + clean_activity()]
    parsed = audit.parse_audit_bytes(("\n".join(enriched) + "\n").encode())
    summary = audit.summarize(parsed, start=WINDOW_START, end=WINDOW_END, allowlist=allowlist, run_by_uid=OWNER_UID,
                              settings=SETTINGS,
                              **OWNER_EVIDENCE)  # fmt: skip
    assert parsed.lines == len(enriched)
    assert summary["verdict"] == "clean"


def test_node_prefix_is_accepted(allowlist: audit.Allowlist) -> None:
    lines = ["node=host1 " + line for line in base_lines() + rawread_event(START + 10, 9201)]
    summary = run(lines, allowlist)
    assert summary["rawread"]["events"] == 1
    assert summary["coverage"]["covered"] is True


# --- damaged events (A1, A5) ----------------------------------------------------------------------------------------


def test_truncated_syscall_line_cannot_hide_a_finding(allowlist: audit.Allowlist) -> None:
    event = rawread_event(START + 40, 9300)
    event[0] = event[0][:25]
    summary = run(base_lines() + event, allowlist)
    assert summary["input"]["malformed_lines"] == 1
    assert "malformed_lines_above_threshold" in summary["coverage"]["reasons"]
    assert summary["coverage"]["event_anomalies_in_window"] == {"syscall_records_without_syscall": 1}
    assert summary["verdict"] == "not_covered"


def test_event_with_auxiliary_records_and_no_syscall_is_not_covered(allowlist: audit.Allowlist) -> None:
    event = [line for line in rawread_event(START + 40, 9302) if not line.startswith("type=SYSCALL")]
    summary = run(base_lines() + event, allowlist)
    assert "damaged_events_in_window" in summary["coverage"]["reasons"]
    assert summary["verdict"] == "not_covered"


def test_syscall_record_missing_required_fields_is_not_covered(allowlist: audit.Allowlist) -> None:
    lines = base_lines() + [rec("SYSCALL", START + 40, 9303, 'arch=c000003e syscall=257 success=no key="rawread"')]
    summary = run(lines, allowlist)
    assert summary["coverage"]["event_anomalies_in_window"]["unusable_syscall_record"] == 1
    assert summary["verdict"] == "findings_and_not_covered"  # unparseable identity is also a finding


def test_duplicate_event_id_is_not_covered_and_every_syscall_is_evaluated(allowlist: audit.Allowlist) -> None:
    benign = syscall(START + 50, 9400, nr=0, key="(null)", exe='"/usr/bin/true"', comm='"true"')
    summary = run(base_lines() + [benign] + rawread_event(START + 50, 9400), allowlist)
    assert summary["coverage"]["event_anomalies_in_window"]["duplicate_records_under_one_event_id"] == 1
    # the unkeyed SYSCALL is judged too: its event names a raw-data path for the agent account
    assert finding_types(summary) == {"raw_read_by_agent", "licensed_path_in_record_by_agent"}
    assert summary["verdict"] == "findings_and_not_covered"
    mixed = connect_event(START + 51, 9401, '"/usr/bin/x"', inet4(ip_hex("198.51.100.1"), 443))
    mixed += exec_event(START + 51, 9401, "/usr/bin/curl", ["curl", "x"])
    summary = run(base_lines() + mixed, allowlist)
    assert finding_types(summary) == {"network_fetch_tool_executed"}
    assert summary["verdict"] == "findings_and_not_covered"


def test_repeated_field_is_not_covered_and_all_values_count(allowlist: audit.Allowlist) -> None:
    event = rawread_event(START + 60, 9500)
    event[0] = event[0].replace('key="rawread"', 'key="other"') + ' key="rawread"'
    summary = run(base_lines() + event, allowlist)
    assert summary["coverage"]["event_anomalies_in_window"]["repeated_field_in_record"] == 1
    assert finding_types(summary) == {"raw_read_by_agent"}
    assert summary["verdict"] == "findings_and_not_covered"


# --- coverage -----------------------------------------------------------------------------------------------------


def test_export_starting_after_the_window_is_not_covered(allowlist: audit.Allowlist) -> None:
    summary = run(heartbeats(START + 60, END + 300), allowlist)
    assert summary["verdict"] == "not_covered"
    assert "export_starts_after_window_start" in summary["coverage"]["reasons"]


def test_export_ending_before_the_window_end_is_not_covered(allowlist: audit.Allowlist) -> None:
    summary = run(heartbeats(START - 300, END - 120), allowlist)
    assert "export_ends_before_window_end" in summary["coverage"]["reasons"]


def test_missing_rotation_hole_is_not_covered(allowlist: audit.Allowlist) -> None:
    lines = heartbeats(START - 300, START + 900) + heartbeats(START + 3000, END + 300, serial=900)
    summary = run(lines, allowlist)
    assert "gap_exceeds_limit" in summary["coverage"]["reasons"]
    assert summary["verdict"] == "not_covered"
    relaxed = run(lines, allowlist, max_gap_seconds=3600.0)
    assert "gap_exceeds_limit" not in relaxed["coverage"]["reasons"]
    assert relaxed["indeterminate_reasons"] == ["non_default_settings"]  # a caller cannot relax its way to clean
    assert relaxed["may_proceed"] is False


@pytest.mark.parametrize(
    ("kind", "body"),
    [
        ("DAEMON_START", "op=start ver=3.1.2 format=enriched kernel=6.8.0 auid=4294967295 pid=801 uid=0 res=success"),
        ("DAEMON_END", "op=terminate auid=1000 uid=0 ses=3 subj=unconfined pid=1 res=success"),
        ("DAEMON_ABORT", "op=abort auid=4294967295 pid=801 subj=unconfined res=failed"),
        ("CONFIG_CHANGE", 'auid=1000 ses=3 subj=unconfined op=remove_rule key="agentnet" list=4 res=1'),
        ("KERNEL", "state=initialized audit_enabled=1 res=1"),
        ("UNKNOWN[1201]", "op=terminate res=success"),
        ("daemon_end", "op=terminate res=success"),
    ],
)
def test_audit_state_change_inside_the_window_is_not_covered(allowlist: audit.Allowlist, kind: str, body: str) -> None:
    summary = run(base_lines() + [rec(kind, START + 1200, 9301, body)], allowlist)
    assert sum(summary["coverage"]["lifecycle_records_in_window"].values()) == 1
    assert "audit_state_change_in_window" in summary["coverage"]["reasons"]
    assert summary["verdict"] == "not_covered"


def test_audit_state_change_exactly_at_the_window_end_is_inside(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines() + [rec("DAEMON_END", END, 9302, "op=terminate res=success")], allowlist)
    assert "audit_state_change_in_window" in summary["coverage"]["reasons"]


def test_audit_state_change_outside_the_window_needs_an_acknowledgement(allowlist: audit.Allowlist) -> None:
    lines = [rec("DAEMON_START", START - 290, 50, "op=start ver=3.1.2 auid=4294967295 pid=801 uid=0 res=success")]
    lines += base_lines() + [rec("CONFIG_CHANGE", END + 100, 9998, "op=set audit_backlog_limit=8192 old=64 res=1")]
    summary = run(lines, allowlist)
    assert summary["coverage"]["lifecycle_records_outside_window"] == {"CONFIG_CHANGE": 1, "DAEMON_START": 1}
    assert "audit_state_change_outside_window" in summary["coverage"]["reasons"]
    assert summary["verdict"] == "not_covered"
    acknowledged = run(lines, allowlist, acknowledge_outside_state_changes=True)
    assert acknowledged["verdict"] == "clean"
    assert acknowledged["coverage"]["warnings"] == ["audit_state_change_outside_window_acknowledged"]


def test_rotation_inside_the_window_is_fine(allowlist: audit.Allowlist) -> None:
    lines = base_lines() + [rec("DAEMON_ROTATE", START + 1500, 9401, "op=rotate-logs auid=4294967295 res=success")]
    summary = run(lines, allowlist)
    assert summary["coverage"]["rotations_in_window"] == 1
    assert summary["verdict"] == "clean"


def test_any_malformed_line_is_not_covered_by_default(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines() + ["garbage line"], allowlist)
    assert summary["input"]["malformed_lines"] == 1
    assert summary["verdict"] == "not_covered"
    relaxed = run(base_lines() + ["garbage line"], allowlist, malformed_threshold=1)
    assert relaxed["indeterminate_reasons"] == ["non_default_settings"] and relaxed["may_proceed"] is False


@pytest.mark.parametrize(
    "line",
    ["type=DAEMON_ROTATE msg=audit(99999999999999999999.000:1): x=1",
     "type=DAEMON_ROTATE msg=audit(1797170400." + "1" * 5000 + ":1): x=1",
     f"type=DAEMON_ROTATE msg=audit({START + 1}.000:" + "9" * 5000 + "): x=1",
     "type=SYSCALL msg=audit(" + "A" * 200_000,
     "\x00\x00garbage�"],
)  # fmt: skip
def test_crafted_timestamps_serials_and_junk_are_malformed_not_crashes(allowlist: audit.Allowlist, line: str) -> None:
    summary = run(base_lines() + [line], allowlist)
    assert summary["input"]["malformed_lines"] == 1
    assert summary["verdict"] == "not_covered"


def test_interpreted_format_is_not_accepted(allowlist: audit.Allowlist) -> None:
    interpreted = [
        "type=SYSCALL msg=audit(12/13/2026 14:00:10.000:9501) : arch=x86_64 syscall=openat success=no exit=EACCES "
        "auid=agent uid=agent comm=cat exe=/usr/bin/cat key=rawread"
    ] * 5
    summary = run(interpreted, allowlist)
    assert summary["input"]["malformed_lines"] == 5
    assert summary["verdict"] == "not_covered"


def test_empty_input_is_not_covered() -> None:
    summary = run([])
    assert summary["coverage"]["reasons"] == ["no_records"]
    assert summary["verdict"] == "not_covered"


def test_findings_with_failed_coverage_report_both(allowlist: audit.Allowlist) -> None:
    summary = run(heartbeats(START + 60, END + 300) + rawread_event(START + 100, 9601), allowlist)
    assert summary["verdict"] == "findings_and_not_covered"


# --- CLI and non-disclosure -----------------------------------------------------------------------------------------


def _cli(tmp_path: Path, *extra: str) -> list[str]:
    return ["--start", WINDOW_START.isoformat(), "--end", WINDOW_END.isoformat(), *extra]


def local_activity() -> list[str]:
    """Activity needing no allowlist: an ordinary exec, loopback, unix-socket and netlink connects."""

    lines: list[str] = []
    lines += exec_event(START + 60, 5101, "/usr/bin/git", ["git", "status", "--short"])
    lines += connect_event(START + 120, 5102, '"/usr/bin/python3.12"', inet4("7F000001", 9001))
    lines += connect_event(START + 130, 5103, '"/usr/bin/python3.12"', "0100" + hx(SECRET_SOCKET) + "00")
    lines += connect_event(START + 140, 5104, '"/usr/bin/python3.12"', "1000" + "00" * 10)
    return lines


def test_output_and_logs_never_contain_arguments_titles_or_file_names(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    agent = str(_TEST_ACCOUNT_UID)
    lines = base_lines() + local_activity() + rawread_event(START + 5, 9701, auid=agent, uid=agent)
    lines += exec_event(START + 300, 9702, "/usr/bin/curl",
                        ["curl", "-H", f"Authorization: {SECRET_TOKEN}", "https://example.invalid/q?apikey=K3Y"])
    lines += exec_event(START + 310, 9703, "/usr/bin/python3.12", ["python3", "-c", f"print('{SECRET_TOKEN}')"])
    source = tmp_path / "window.log"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = tmp_path / "summary.json"
    caplog.set_level(logging.INFO)
    code = audit.main(["--input", str(source), "--output", str(report), *_cli(tmp_path)])
    assert code == 1
    out = capsys.readouterr().out
    text = report.read_text(encoding="utf-8")
    summary = json.loads(text)
    assert finding_types(summary) == {"raw_read_by_agent", "network_fetch_tool_executed"}
    assert '"verdict"' not in out  # the summary goes to --output only
    for blob in (text, out, caplog.text):
        for secret in (SECRET_TOKEN, "sk-live", "K3Y", "example.invalid", "PRIVATE_TABLE", SECRET_SOCKET,
                       "secret-agent", hx(SECRET_TOKEN), "Authorization", "--short", "proctitle"):  # fmt: skip
            assert secret not in blob


def _as_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit.os, "getuid", lambda: 0)  # stands in for the owner's administrator account
    monkeypatch.setattr(audit, "observe_identity", lambda: OWNER_IDENTITY)
    monkeypatch.setattr(audit, "_owner_reason", lambda info, path, handle, identity, settings: None)  # owner-controlled


def test_cli_reads_enriched_standard_input_but_stdin_cannot_be_verified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    enriched = [line + '\x1dARCH=x86_64 SYSCALL=openat AUID="agent" UID="agent"' for line in
                base_lines() + local_activity()]  # fmt: skip
    data = ("\n".join(enriched) + "\n").encode()
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(data)))
    _as_owner(monkeypatch)
    report = tmp_path / "summary.json"
    assert audit.main(["--input", "-", "--output", str(report), *_cli(tmp_path)]) == 1
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["indeterminate_reasons"] == ["input_from_stdin_unverifiable"]
    assert summary["findings"] == [] and summary["input"]["lines"] == len(enriched)
    assert summary["provenance"]["input_sha256"] == __import__("hashlib").sha256(data).hexdigest()
    assert summary["provenance"]["input_bytes"] == len(data)


def test_cli_owner_run_on_an_owner_controlled_file_exits_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = tmp_path / "export.log"
    data = ("\n".join(base_lines() + local_activity()) + "\n").encode()
    source.write_bytes(data)
    _as_owner(monkeypatch)
    report = tmp_path / "out" / "summary.json"
    report.parent.mkdir()
    assert audit.main(["--input", str(source), "--output", str(report), *_cli(tmp_path)]) == 0
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["verdict"] == "clean" and summary["may_proceed"] is True and summary["run_by_uid"] == 0
    assert summary["provenance"]["input_file"]["owner_controlled"] is True
    assert summary["provenance"]["output_directory"]["path"] == str(report.parent)


def test_cli_requires_an_output_file(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        audit.main(["--input", "-", *_cli(tmp_path)])


def test_cli_turns_crafted_input_into_not_covered_with_exit_one(tmp_path: Path) -> None:
    blob = ("\n".join(base_lines()) + "\n").encode() + b"\x00\x00garbage\xff\xfe\n" + b"type=SYSCALL msg=audit(" + b"9" * 6000
    source = tmp_path / "crafted.log"
    source.write_bytes(blob)
    report = tmp_path / "summary.json"
    assert audit.main(["--input", str(source), "--output", str(report), *_cli(tmp_path)]) == 1
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["verdict"] == "not_covered" and summary["input"]["malformed_lines"] == 2


def test_cli_refuses_bad_input_with_exit_two(tmp_path: Path) -> None:
    report = tmp_path / "summary.json"
    assert audit.main(["--input", str(tmp_path / "missing.log"), "--output", str(report), *_cli(tmp_path)]) == 2
    bad_window = ["--input", str(tmp_path / "missing.log"), "--output", str(report), "--start", "2026-12-13T14:00:00",
                  "--end", WINDOW_END.isoformat()]  # fmt: skip
    assert audit.main(bad_window) == 2
    assert not report.exists()


def test_allowlist_rejects_hostnames_and_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "allow.txt"
    for bad in ("net code.example 443\n", "net 10.0.0.1/8 443\n", "net 192.0.2.4 99999\n", "exec /usr/bin/curl\n",
                "host 192.0.2.4\n", "net 192.0.2.4\n"):  # fmt: skip
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(audit.AuditInputError):
            audit.load_allowlist(path, settings=SETTINGS)
    path.write_text("  # nothing\n\nnet 192.0.2.4 * # service\nexec curl\n", encoding="utf-8")
    rules = audit.load_allowlist(path, settings=SETTINGS)
    assert rules.executables == frozenset({"curl"})
    assert len(rules.networks) == 1


def test_window_bounds_must_be_aware_and_ordered() -> None:
    with pytest.raises(audit.AuditInputError):
        audit.parse_window_bound("2026-12-13T14:00:00")
    with pytest.raises(audit.AuditInputError):
        audit.parse_window_bound("yesterday")
    assert audit.parse_window_bound("2026-12-13T09:00:00-05:00") == WINDOW_START
    with pytest.raises(audit.AuditInputError):
        audit.summarize(audit.ParsedLog(), start=WINDOW_END, end=WINDOW_START, settings=SETTINGS)
    with pytest.raises(audit.AuditInputError):
        audit.summarize(audit.ParsedLog(), start=WINDOW_START.replace(tzinfo=None), end=WINDOW_END, settings=SETTINGS)
    offset = WINDOW_START.astimezone(timezone(timedelta(hours=-5)))
    assert audit.summarize(audit.parse_audit_lines(base_lines()), start=offset, end=WINDOW_END,
                           settings=SETTINGS)["window"] == run(
        base_lines()
    )["window"]


# --- verdict semantics and fail-closed evidence paths ---------------------------------------------------------------


def test_outcome_and_may_proceed_state_the_verdict_plainly(allowlist: audit.Allowlist) -> None:
    cases = {
        "clean": base_lines(),
        "findings": base_lines() + rawread_event(START + 10, 9801),
        "not_covered": base_lines() + ["garbage"],
        "findings_and_not_covered": base_lines() + rawread_event(START + 10, 9802) + ["garbage"],
    }
    expected = {
        "clean": ("clean", True),
        "findings": ("violation", False),
        "not_covered": ("indeterminate", False),
        "findings_and_not_covered": ("violation_and_indeterminate", False),
    }
    for verdict, lines in cases.items():
        summary = run(lines, allowlist)
        assert summary["verdict"] == verdict
        assert (summary["outcome"], summary["may_proceed"]) == expected[verdict]


def test_syscall_record_with_an_unknown_layout_is_indeterminate(allowlist: audit.Allowlist) -> None:
    lines = base_lines() + [rec("SYSCALL", START + 10, 9901, "this is not a key value layout")]
    summary = run(lines, allowlist)
    assert summary["coverage"]["event_anomalies_in_window"] == {"unusable_syscall_record": 1}
    assert summary["may_proceed"] is False


def test_export_with_records_only_before_the_window_is_indeterminate(allowlist: audit.Allowlist) -> None:
    summary = run(heartbeats(START - 3000, START - 60), allowlist)
    assert summary["outcome"] == "indeterminate"


@pytest.mark.parametrize("content", [b"", b"\n\n", b"----\n<no matches>\n"])
def test_cli_empty_input_is_indeterminate_with_exit_one(tmp_path: Path, content: bytes) -> None:
    source = tmp_path / "empty.log"
    source.write_bytes(content)
    report = tmp_path / "summary.json"
    assert audit.main(["--input", str(source), "--output", str(report), *_cli(tmp_path)]) == 1
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["outcome"] == "indeterminate" and summary["may_proceed"] is False


def test_cli_unparseable_allowlist_is_refused_with_exit_two_and_no_summary(tmp_path: Path) -> None:
    source = tmp_path / "window.log"
    source.write_text("\n".join(base_lines()) + "\n", encoding="utf-8")
    allow = tmp_path / "bad_allow.txt"
    allow.write_text("net code.example 443\n", encoding="utf-8")
    report = tmp_path / "summary.json"
    code = audit.main(["--input", str(source), "--output", str(report), "--start", WINDOW_START.isoformat(),
                       "--end", WINDOW_END.isoformat(), "--allowlist", str(allow)])  # fmt: skip
    assert code == 2
    assert not report.exists()


def test_cli_unwritable_summary_is_refused_with_exit_two(tmp_path: Path) -> None:
    source = tmp_path / "window.log"
    source.write_text("\n".join(base_lines()) + "\n", encoding="utf-8")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        assert audit.main(["--input", str(source), "--output", str(locked / "s.json"), *_cli(tmp_path)]) == 2
    finally:
        locked.chmod(0o700)



# --- round 2: caller-controlled settings and allowlist (N7), disconnects (N8), rule key (N6), residues ------------


@pytest.mark.parametrize("gap", [float("nan"), float("inf"), 0.0, -60.0])
def test_non_finite_or_non_positive_gap_is_refused(gap: float) -> None:
    with pytest.raises(audit.AuditInputError):
        run(base_lines(), max_gap_seconds=gap)


def test_negative_malformed_threshold_is_refused() -> None:
    with pytest.raises(audit.AuditInputError):
        run(base_lines(), malformed_threshold=-1)


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-5"])
def test_cli_refuses_a_bad_gap_and_writes_no_summary(tmp_path: Path, value: str) -> None:
    quiet = tmp_path / "quiet.log"
    quiet.write_text(rec("SERVICE_START", START - 1, 1, "x=1") + "\n" + rec("SERVICE_START", END + 1, 2, "x=1") + "\n",
                     encoding="utf-8")  # fmt: skip
    report = tmp_path / "summary.json"
    code = audit.main(["--input", str(quiet), "--output", str(report), "--max-gap-minutes", value, *_cli(tmp_path)])
    assert code == 2 and not report.exists()


def test_agent_identity_cannot_be_changed_from_the_cli(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        audit.main(["--input", "-", "--output", str(tmp_path / "s.json"), "--agent-auid", "4242", *_cli(tmp_path)])
    assert "agent_auid" not in __import__("inspect").signature(audit.summarize).parameters


def test_settings_are_recorded_and_the_documented_flags_do_not_block(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines(), allowlist, private_is_finding=False, acknowledge_outside_state_changes=True)
    assert summary["settings"] == {
        "max_gap_seconds": audit.DEFAULT_MAX_GAP_SECONDS,
        "malformed_threshold": 0,
        "private_is_finding": False,
        "acknowledge_outside_state_changes": True,
        "non_default": [],
    }
    assert summary["may_proceed"] is True
    assert summary["agent_auid"] == 4321
    assert summary["run_by_uid"] == OWNER_UID
    assert "owner" in summary["evidence_note"] and "allowlist" in summary["evidence_note"]


@pytest.mark.parametrize(
    "rule",
    ["net 0.0.0.0/0 *", "net ::/0 *", "net 10.0.0.0/8 443", "net 2001:db8::/31 443", "net 198.51.100.0/24 *",
     "net 2001:db8::/48 *", "net 192.0.2.4 0", "net 192.0.2.4 123456"],
)  # fmt: skip
def test_overbroad_allowlist_rules_are_refused(rule: str) -> None:
    with pytest.raises(audit.AuditInputError):
        audit.allowlist_from_text(rule + "\n")


def test_explicit_allowlist_rules_are_accepted_and_recorded_verbatim() -> None:
    text = "net 192.0.2.4 *   # one host\nnet 10.1.0.0/16 *\nnet 198.51.100.0/24 443\nexec git\n"
    rules = audit.allowlist_from_text(text, owner_controlled=True)
    summary = run(base_lines(), rules)
    assert summary["allowlist"]["rules"] == ["net 192.0.2.4 *", "net 10.1.0.0/16 *", "net 198.51.100.0/24 443",
                                             "exec git"]  # fmt: skip
    assert summary["allowlist"]["sha256"] == __import__("hashlib").sha256(text.encode()).hexdigest()


def test_allow_all_list_cannot_clear_a_public_connect_and_a_curl_exec() -> None:
    with pytest.raises(audit.AuditInputError):
        audit.allowlist_from_text("net 0.0.0.0/0 *\nnet ::/0 *\nexec curl\n", owner_controlled=True)


def test_agent_owned_allowlist_file_makes_the_outcome_indeterminate(tmp_path: Path) -> None:
    allow = tmp_path / "allow.txt"
    allow.write_text(ALLOWLIST_TEXT, encoding="utf-8")
    allow.chmod(0o644)
    source = tmp_path / "window.log"
    source.write_text("\n".join(base_lines()) + "\n", encoding="utf-8")
    report = tmp_path / "summary.json"
    code = audit.main(["--input", str(source), "--output", str(report), "--allowlist", str(allow), *_cli(tmp_path)])
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert code == 1
    assert "allowlist_not_owner_controlled" in summary["indeterminate_reasons"]
    assert summary["allowlist"]["owner_uid"] == __import__("os").getuid()
    assert summary["allowlist"]["mode"] == "0o644"
    assert summary["allowlist"]["owner_controlled"] is False
    assert summary["may_proceed"] is False


def test_in_memory_allowlist_is_not_owner_controlled_by_default() -> None:
    summary = run(base_lines(), audit.allowlist_from_text(ALLOWLIST_TEXT))
    assert summary["indeterminate_reasons"] == ["allowlist_not_owner_controlled"]


def test_summary_json_never_contains_nan_or_infinity(tmp_path: Path) -> None:
    source = tmp_path / "window.log"
    source.write_text("\n".join(base_lines()) + "\n", encoding="utf-8")
    report = tmp_path / "summary.json"
    assert audit.main(["--input", str(source), "--output", str(report), *_cli(tmp_path)]) in (0, 1)
    text = report.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    json.loads(text, parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)))


def test_af_unspec_connect_is_a_disconnect_not_a_finding(allowlist: audit.Allowlist) -> None:
    lines = base_lines() + connect_event(START + 10, 7601, '"/usr/bin/python3.12"', "0000" + "00" * 14)
    summary = run(lines, allowlist)
    assert summary["agentnet"]["by_class"] == {"disconnect": 1}
    assert summary["verdict"] == "clean"


@pytest.mark.parametrize("key", ['"other"', "(null)", hx("other")])
def test_licensed_path_record_by_the_agent_is_a_finding_whatever_the_rule_key(
    allowlist: audit.Allowlist, key: str
) -> None:
    event = [
        syscall(START + 10, 7701, nr=257, key=key, exe='"/usr/bin/cat"', comm='"cat"', items=1),
        rec("CWD", START + 10, 7701, 'cwd="/synthetic/research"'),
        rec("PATH", START + 10, 7701, 'item=0 name="raw/./x.csv" nametype=NORMAL'),
    ]
    summary = run(base_lines() + event, allowlist)
    assert finding_types(summary) == {"licensed_path_in_record_by_agent"}


def test_licensed_path_record_by_another_account_is_not_an_agent_finding(allowlist: audit.Allowlist) -> None:
    event = [
        syscall(START + 10, 7702, nr=257, key='"other"', exe='"/usr/bin/cat"', comm='"cat"', auid="4294967295",
                uid="108", items=1),
        rec("PATH", START + 10, 7702, 'item=0 name="/synthetic/research/raw/x.csv" nametype=NORMAL'),
    ]  # fmt: skip
    assert run(base_lines() + event, allowlist)["verdict"] == "clean"


@pytest.mark.parametrize(
    "arg",
    ["~/licensed/x.csv", "$HOME/licensed/x", "--in=${HOME}/licensed", "/synthetic/home/agent/license?/x",
     "/synthetic/home/agent/licen*/t.csv", "/synthetic/research/r[a]w/t.csv", "/synthetic/home/*/licensed/x"],
)  # fmt: skip
def test_home_expansion_and_globs_cannot_hide_a_licensed_path(allowlist: audit.Allowlist, arg: str) -> None:
    lines = base_lines() + exec_event(START + 10, 7801, "/usr/bin/python3.12", ["python3", "t.py", arg])
    assert finding_types(run(lines, allowlist)) == {"argument_references_licensed_path"}


def test_ordinary_globs_and_home_paths_are_not_licensed_path_findings(allowlist: audit.Allowlist) -> None:
    args = ["python3", "t.py", "*.csv", "~/research-inputs/x", "$HOME/ai-trading-bot/data/*.json"]
    lines = base_lines() + exec_event(START + 10, 7802, "/usr/bin/python3.12", args, cwd="/synthetic/home/agent/project")
    assert run(lines, allowlist)["verdict"] == "clean"


@pytest.mark.parametrize("extra", ["a" + "9" * 5000 + '="x"', "a1[" + "9" * 5000 + ']="x"'])
def test_execve_keys_with_huge_digit_runs_are_indeterminate_not_crashes(allowlist: audit.Allowlist, extra: str) -> None:
    lines = base_lines() + exec_event(START + 10, 7901, "/usr/bin/python3.12", ["python3", "x"])
    lines = [line + " " + extra if line.startswith("type=EXECVE") else line for line in lines]
    summary = run(lines, allowlist)
    # Since the completeness check (blocker 1) the same event is also reported as incomplete; both block.
    assert summary["coverage"]["event_anomalies_in_window"]["malformed_execve_argument_key"] == 1
    assert summary["may_proceed"] is False


def test_unknown_numeric_record_type_does_not_crash(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines() + [rec("UNKNOWN[9999999]", START + 5, 7902, "x=1")], allowlist)
    assert summary["verdict"] == "clean"


@pytest.mark.parametrize(
    ("exe", "prefix"),
    [("/usr/bin/curl", "system:curl#"), ("/opt/exploration/venv/bin/python", "sandbox:python#"),
     ("/synthetic/home/agent/project/venv/bin/python3", "agent-home:python3#"),
     ("/tmp/AAPL_close_2004-01-02_12.34 secret\nline", "temporary:"), ("relative/tool", "unknown:tool#"),
     ("/synthetic/research/raw/x", "[raw-data path]#")],
)  # fmt: skip
def test_executable_display_is_class_plus_short_basename(exe: str, prefix: str) -> None:
    shown = audit.display_executable(exe, SETTINGS)
    assert shown.startswith(prefix)
    name = shown.split(":", 1)[-1].rsplit("#", 1)[0] if ":" in shown else ""
    assert len(name) <= audit.EXE_DISPLAY_LIMIT and all(c.isalnum() or c in "._+-?" for c in name)
    assert "/" not in shown.split("#")[0].split(":")[-1]



def _stat(uid: int, gid: int, mode: int) -> __import__("os").stat_result:
    return __import__("os").stat_result((0o100000 | mode, 1, 1, 1, uid, gid, 10, 0, 0, 0))


def test_allowlist_owner_rules() -> None:
    import grp
    import os

    agent = cli_settings()  # the running account plays the agent, so its real groups are used
    agent_gid = os.getgid()
    other_gid = grp.getgrnam("root").gr_gid
    assert audit.file_is_owner_controlled(_stat(0, other_gid, 0o644), agent) is True
    if other_gid not in os.getgrouplist(__import__("pwd").getpwuid(os.getuid()).pw_name, agent_gid):
        assert audit.file_is_owner_controlled(_stat(0, other_gid, 0o664), agent) is True  # not the agent's group
    assert audit.file_is_owner_controlled(_stat(0, agent_gid, 0o664), agent) is False
    assert audit.file_is_owner_controlled(_stat(0, other_gid, 0o646), agent) is False
    assert audit.file_is_owner_controlled(_stat(os.getuid(), agent_gid, 0o600), agent) is False
    assert audit.file_is_owner_controlled(_stat(4242, other_gid, 0o644), agent) is False  # not root


# --- round 3: who ran it, window, flags, provenance, bounds, globs, allowlist trust (R1-R6) -------------------------


def test_agent_run_summary_is_advisory_only(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines(), allowlist, run_by_uid=4321)
    assert summary["indeterminate_reasons"] == ["run_by_agent_account"]  # the owner identity is otherwise trusted
    assert summary["may_proceed"] is False
    assert "advisory" in summary["evidence_note"] and "administrator" in summary["evidence_note"]


def test_run_by_uid_defaults_to_the_real_uid_and_the_cli_has_no_option(tmp_path: Path) -> None:
    parsed = audit.parse_audit_bytes(("\n".join(base_lines()) + "\n").encode())
    summary = audit.summarize(parsed, start=WINDOW_START, end=WINDOW_END, settings=SETTINGS)
    assert summary["run_by_uid"] == __import__("os").getuid()
    with pytest.raises(SystemExit):
        audit.main(["--input", "-", "--output", str(tmp_path / "s.json"), "--run-by-uid", "0", *_cli(tmp_path)])


@pytest.mark.parametrize(
    ("loginuid", "agent_login"),
    [(_TEST_ACCOUNT_UID, True), (_TEST_ACCOUNT_UID + 1, False), (None, False)],
    ids=["agent-login", "other-login", "unknown-login"],
)
def test_cli_run_by_the_agent_account_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loginuid: int | None, agent_login: bool
) -> None:
    # CI can run as the agent without an agent login session. Vary only the login UID.
    identity = replace(audit.observe_identity(), loginuid=loginuid)
    monkeypatch.setattr(audit, "observe_identity", lambda: identity)
    source = tmp_path / "window.log"
    source.write_text("\n".join(base_lines()) + "\n", encoding="utf-8")
    report = tmp_path / "summary.json"
    code = audit.main(["--input", str(source), "--output", str(report), *_cli(tmp_path)])
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert code == 1
    assert summary["may_proceed"] is False
    assert "run_by_agent_account" in summary["indeterminate_reasons"]
    assert ("run_from_agent_login_session" in summary["indeterminate_reasons"]) is agent_login


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [({"private_is_finding": False}, "private_not_finding_used_by_agent_account"),
     ({"acknowledge_outside_state_changes": True}, "acknowledgement_used_by_agent_account")],
)  # fmt: skip
def test_flags_used_by_the_agent_account_add_a_reason(allowlist: audit.Allowlist, kwargs: dict, reason: str) -> None:
    agent = run(base_lines(), allowlist, run_by_uid=4321, **kwargs)
    assert reason in agent["indeterminate_reasons"]
    owner = run(base_lines(), allowlist, **kwargs)
    assert owner["may_proceed"] is True


@pytest.mark.parametrize("address", ["169.254.169.254", "fd00:ec2::254"])
def test_cloud_metadata_address_is_always_a_finding(address: str) -> None:
    ip = ipaddress.ip_address(address)
    saddr = inet4(ip.packed.hex().upper(), 80) if ip.version == 4 else inet6(ip.packed.hex().upper(), 80)
    rules = audit.allowlist_from_text(f"net {address}/{32 if ip.version == 4 else 128} 80\n", owner_controlled=True)
    lines = base_lines() + connect_event(START + 10, 8401, '"/usr/bin/curl"', saddr)
    summary = run(lines, rules, private_is_finding=False)
    assert finding_types(summary) == {"cloud_metadata_destination"}
    assert summary["may_proceed"] is False


@pytest.mark.parametrize(
    "body",
    ['auid=0 ses=1 subj=unconfined op=remove_rule key="rawread" list=4 res=1',
     'auid=0 ses=1 op=add_rule key="other" list=4 res=1',
     "auid=0 ses=1 op=updated_rules path=/synthetic/research/raw key=rawread list=4 res=1",
     "auid=0 ses=1 audit_enabled=0 old=1 res=1"],
)  # fmt: skip
def test_rule_changes_anywhere_in_the_export_can_never_be_acknowledged(allowlist: audit.Allowlist, body: str) -> None:
    lines = base_lines() + [rec("CONFIG_CHANGE", START - 60, 8501, body)]
    summary = run(lines, allowlist, acknowledge_outside_state_changes=True)
    assert "audit_rules_changed_in_export" in summary["indeterminate_reasons"]
    assert summary["may_proceed"] is False


def test_provenance_records_input_reader_window_and_runner(allowlist: audit.Allowlist) -> None:
    data = ("\n".join(base_lines()) + "\n").encode()
    summary = audit.summarize(audit.parse_audit_bytes(data), start=WINDOW_START, end=WINDOW_END, allowlist=allowlist,
                              run_by_uid=0, settings=SETTINGS, **OWNER_EVIDENCE)  # fmt: skip
    provenance = summary["provenance"]
    assert provenance["input_sha256"] == __import__("hashlib").sha256(data).hexdigest()
    assert provenance["input_bytes"] == len(data)
    assert provenance["input_lines"] == len(base_lines())
    assert provenance["reader_sha256"] == __import__("hashlib").sha256(Path(audit.__file__).read_bytes()).hexdigest()
    assert provenance["run_by_uid"] == 0
    assert summary["window"] == {"start_utc": WINDOW_START.isoformat(), "end_utc": WINDOW_END.isoformat()}
    assert set(summary["settings"]) >= {"max_gap_seconds", "malformed_threshold", "private_is_finding",
                                        "acknowledge_outside_state_changes"}  # fmt: skip
    assert summary["allowlist"]["sha256"] and summary["allowlist"]["rules"]


def test_input_that_was_not_hashed_is_indeterminate(allowlist: audit.Allowlist) -> None:
    summary = audit.summarize(audit.parse_audit_lines(base_lines()), start=WINDOW_START, end=WINDOW_END,
                              allowlist=allowlist, run_by_uid=0, settings=SETTINGS, **OWNER_EVIDENCE)  # fmt: skip
    assert summary["indeterminate_reasons"] == ["input_not_hashed"]


def test_no_allowlist_is_allowed_and_is_the_strictest_case() -> None:
    clean = run(base_lines() + local_activity())
    assert clean["may_proceed"] is True
    public = run(base_lines() + connect_event(START + 10, 8601, '"/usr/bin/git"', inet4(ip_hex("198.51.100.3"), 443)))
    assert finding_types(public) == {"unexpected_public_destination"}


@pytest.mark.parametrize(("start", "end"), [("0001-01-01T00:00:00+01:00", WINDOW_END.isoformat()),
                                            (WINDOW_START.isoformat(), "9999-12-31T23:59:59-23:59")])  # fmt: skip
def test_extreme_window_bounds_are_a_typed_refusal(tmp_path: Path, start: str, end: str) -> None:
    source = tmp_path / "window.log"
    source.write_text("\n".join(base_lines()) + "\n", encoding="utf-8")
    report = tmp_path / "summary.json"
    assert audit.main(["--input", str(source), "--output", str(report), "--start", start, "--end", end]) == 2
    assert not report.exists()


def test_fifo_input_and_fifo_or_symlinked_allowlist_are_refused_without_waiting(tmp_path: Path) -> None:
    import os

    fifo = tmp_path / "input.fifo"
    os.mkfifo(fifo)
    source = tmp_path / "window.log"
    source.write_text("\n".join(base_lines()) + "\n", encoding="utf-8")
    report = tmp_path / "summary.json"
    assert audit.main(["--input", str(fifo), "--output", str(report), *_cli(tmp_path)]) == 2
    allow_fifo = tmp_path / "allow.fifo"
    os.mkfifo(allow_fifo)
    assert audit.main(["--input", str(source), "--output", str(report), "--allowlist", str(allow_fifo),
                       *_cli(tmp_path)]) == 2  # fmt: skip
    link = tmp_path / "allow_link"
    link.symlink_to("/usr/lib/python3.12/os.py")
    assert audit.main(["--input", str(source), "--output", str(report), "--allowlist", str(link),
                       *_cli(tmp_path)]) == 2  # fmt: skip
    assert not report.exists()


def test_allowlist_writable_by_the_agent_through_an_acl_is_not_owner_controlled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allow = tmp_path / "allow.txt"
    allow.write_text("net 192.0.2.1/32 9\n", encoding="utf-8")
    monkeypatch.setattr(audit, "file_is_owner_controlled", lambda info, settings: True)  # pretend root-owned, mode 0644
    monkeypatch.setattr(audit.os, "getuid", lambda: AGENT_UID)
    monkeypatch.setattr(audit.os, "access", lambda path, mode, **kwargs: True)  # an ACL grants write
    assert audit.load_allowlist(allow, settings=SETTINGS, identity=OWNER_IDENTITY).owner_controlled is False
    monkeypatch.setattr(audit.os, "access", lambda path, mode, **kwargs: False)
    assert audit.load_allowlist(allow, settings=SETTINGS, identity=OWNER_IDENTITY).owner_controlled is True


@pytest.mark.parametrize(
    ("cwd", "args"),
    [("/synthetic/home/agent", ["rg", "-g", "*.py", "TODO"]), ("/synthetic/home/agent", ["grep", "-r", "--include=*.md", "x", "."]),
     ("/synthetic/home/agent/project", ["rg", "-g", "*.py", "TODO"]), ("/", ["find", "/", "-name", "*.csv"]),
     ("/tmp", ["ls", "/h*"]), ("/synthetic/home/agent", ["ls", "./*.py"])],
)  # fmt: skip
def test_ordinary_globs_are_not_licensed_path_findings(allowlist: audit.Allowlist, cwd: str, args: list[str]) -> None:
    lines = base_lines() + exec_event(START + 10, 8701, f"/usr/bin/{args[0]}", args, cwd=cwd)
    assert run(lines, allowlist)["verdict"] == "clean"


@pytest.mark.parametrize(
    "arg",
    ["/synthetic/home/agent/li*", "/synthetic/home/*/licensed", "~agent/licensed/x", "${HOME:-/x}/licensed",
     '"$HOME"/licensed', "../licen*/x.csv"],
)  # fmt: skip
def test_globs_and_home_forms_reaching_a_licensed_path_are_findings(allowlist: audit.Allowlist, arg: str) -> None:
    lines = base_lines() + exec_event(START + 10, 8702, "/usr/bin/ls", ["ls", arg], cwd="/synthetic/home/agent/x")
    assert finding_types(run(lines, allowlist)) == {"argument_references_licensed_path"}


# --- round 4: identity relative to a user namespace -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [("         0          0 4294967295\n", INITIAL_MAP), ("0 0 4294967295", INITIAL_MAP),
     ("0 4321 1\n", ((0, 4321, 1),)), ("0 0 1000\n1000 1000 1\n", ((0, 0, 1000), (1000, 1000, 1))),
     ("0 0\n", None), ("a b c\n", None), ("0 0 " + "9" * 30 + "\n", None), ("", None), ("0 0 -1\n", None)],
)  # fmt: skip
def test_id_map_parsing(text: str, expected: object) -> None:
    assert audit.parse_id_map(text) == expected


def _identity(**overrides: object) -> audit.IdentityState:
    values = {**OWNER_IDENTITY.__dict__, **overrides}
    return audit.IdentityState(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [({"uid_map": ((0, 4321, 1),)}, "not_in_initial_user_namespace"),
     ({"gid_map": ((0, 4321, 1),)}, "not_in_initial_user_namespace"),
     ({"uid_map": None}, "user_namespace_unverifiable"), ({"gid_map": None}, "user_namespace_unverifiable"),
     ({"status_uids": (4321, 4321, 4321, 4321)}, "identity_inconsistent"), ({"status_gids": None}, "identity_inconsistent"),
     ({"loginuid": 4321}, "run_from_agent_login_session"), ({"ld_preload": True}, "ld_preload_set")],
)  # fmt: skip
def test_identity_problems_make_the_outcome_indeterminate(
    allowlist: audit.Allowlist, overrides: dict, reason: str
) -> None:
    identity = _identity(**overrides)
    assert reason in identity.reasons(AGENT_UID)
    summary = run(base_lines(), allowlist, identity=identity)
    assert reason in summary["indeterminate_reasons"]
    assert summary["may_proceed"] is False
    assert summary["provenance"]["identity"]["initial_user_namespace"] is identity.initial_user_namespace


def test_trusted_identity_has_no_reasons_and_is_recorded(allowlist: audit.Allowlist) -> None:
    assert OWNER_IDENTITY.reasons(AGENT_UID) == []
    summary = run(base_lines(), allowlist)
    assert summary["may_proceed"] is True
    assert summary["provenance"]["identity"]["uid_map"] == [[0, 0, 4294967295]]


def test_allowlist_is_never_owner_controlled_outside_the_initial_user_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allow = tmp_path / "allow.txt"
    allow.write_text("net 192.0.2.1/32 9\n", encoding="utf-8")
    monkeypatch.setattr(audit, "file_is_owner_controlled", lambda info, settings: True)
    monkeypatch.setattr(audit.os, "access", lambda path, mode, **kwargs: False)
    assert audit.load_allowlist(allow, settings=SETTINGS, identity=OWNER_IDENTITY).owner_controlled is True
    mapped = _identity(uid_map=((0, 4321, 1),), gid_map=((0, 4321, 1),))
    assert audit.load_allowlist(allow, settings=SETTINGS, identity=mapped).owner_controlled is False
    trusted_rules = audit.allowlist_from_text("net 192.0.2.1/32 9\n", owner_controlled=True)
    summary = run(base_lines(), trusted_rules, identity=mapped)
    assert "allowlist_not_owner_controlled" in summary["indeterminate_reasons"]


def test_observed_identity_on_this_host_is_the_agent_session() -> None:
    identity = audit.observe_identity()
    assert identity.resuid == tuple(__import__("os").getresuid())
    if identity.loginuid == __import__("os").getuid():
        assert "run_from_agent_login_session" in identity.reasons(identity.loginuid)


def _cli_subprocess(tmp_path: Path, prefix: list[str], extra_env: dict[str, str] | None = None) -> tuple[int, dict]:
    import subprocess
    import sys

    source = tmp_path / "window.log"
    source.write_text("\n".join(base_lines()) + "\n", encoding="utf-8")
    allow = tmp_path / "agent_allow.txt"
    allow.write_text("net 192.0.2.1/32 9\n", encoding="utf-8")
    allow.chmod(0o644)
    report = tmp_path / "summary.json"
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    repo = Path(audit.__file__).resolve().parents[2]
    # The real CLI with only its settings loader replaced (the root-owned settings file cannot exist in a test).
    inject = (
        "import json, sys\n"
        "from ai_trading.tools import exploration_audit as a, exploration_settings as s\n"
        "a.load_settings = lambda: s.settings_from_mapping(json.loads(sys.argv[1]))\n"
        "raise SystemExit(a.main(sys.argv[2:]))\n"
    )
    command = prefix + [sys.executable, "-c", inject, json.dumps(CLI_SETTINGS_MAPPING), "--input", str(source),
                        "--output", str(report), "--allowlist", str(allow), *_cli(tmp_path)]  # fmt: skip
    env = {"AI_TRADING_DATA_DIR": str(data_dir), "PATH": "/usr/bin:/bin", **(extra_env or {})}
    completed = subprocess.run(command, cwd=repo, env=env, capture_output=True, timeout=120, check=False)
    assert b"Traceback" not in completed.stderr + completed.stdout
    return completed.returncode, json.loads(report.read_text(encoding="utf-8"))


def _bwrap_userns_available() -> str | None:
    import shutil
    import subprocess

    bwrap = shutil.which("bwrap") or "/usr/bin/bwrap"
    try:
        probe = subprocess.run([bwrap, "--unshare-user", "--uid", "0", "--gid", "0", "--ro-bind", "/", "/",
                                "--proc", "/proc", "--dev", "/dev", "/usr/bin/true"],
                               capture_output=True, timeout=30, check=False)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"bwrap not runnable: {type(exc).__name__}"
    return None if probe.returncode == 0 else f"unprivileged user namespaces unavailable: {probe.stderr[:200]!r}"


@pytest.mark.parametrize("uid", ["0", "1000"])
def test_reader_run_inside_a_user_namespace_never_proceeds(tmp_path: Path, uid: str) -> None:
    reason = _bwrap_userns_available()
    if reason is not None:
        pytest.skip(reason)
    prefix = ["/usr/bin/bwrap", "--unshare-user", "--uid", uid, "--gid", uid, "--ro-bind", "/", "/",
              "--bind", str(tmp_path), str(tmp_path), "--dev", "/dev", "--proc", "/proc"]  # fmt: skip
    code, summary = _cli_subprocess(tmp_path, prefix)
    assert code == 1
    assert summary["run_by_uid"] == int(uid)  # the namespace makes the uid look like anything
    assert "not_in_initial_user_namespace" in summary["indeterminate_reasons"]
    assert summary["allowlist"]["owner_controlled"] is False
    assert summary["may_proceed"] is False
    assert summary["provenance"]["identity"]["initial_user_namespace"] is False


def test_reader_with_ld_preload_set_never_proceeds(tmp_path: Path) -> None:
    code, summary = _cli_subprocess(tmp_path, [], extra_env={"LD_PRELOAD": ""})
    assert code == 1
    assert "ld_preload_set" in summary["indeterminate_reasons"]


# --- external review: empty window (E1), self-overwrite (E4), trusted evidence (E5) ---------------------------------


def test_short_window_with_no_record_inside_is_indeterminate(allowlist: audit.Allowlist) -> None:
    from datetime import timedelta

    lines = heartbeats(START - 300, END + 300, step=1500)  # records at -5, 20, 45, 70 minutes
    parsed = audit.parse_audit_bytes(("\n".join(lines) + "\n").encode())
    start = WINDOW_START + timedelta(minutes=22)
    end = start + timedelta(minutes=10)  # entirely between two records, gap 25 minutes < 30
    summary = audit.summarize(parsed, start=start, end=end, allowlist=allowlist, run_by_uid=0, settings=SETTINGS,
                              **OWNER_EVIDENCE)
    assert summary["coverage"]["reasons"] == ["no_records_in_window"]
    assert summary["may_proceed"] is False
    inside = audit.summarize(parsed, start=start - timedelta(minutes=5), end=end, allowlist=allowlist, run_by_uid=0,
                             settings=SETTINGS,
                             **OWNER_EVIDENCE)  # fmt: skip
    assert "no_records_in_window" not in inside["coverage"]["reasons"]


def _write_inputs(tmp_path: Path) -> tuple[Path, Path, bytes, bytes]:
    source = tmp_path / "export.log"
    source_bytes = ("\n".join(base_lines()) + "\n").encode()
    source.write_bytes(source_bytes)
    allow = tmp_path / "allow.txt"
    allow_bytes = b"net 192.0.2.1/32 9\n"
    allow.write_bytes(allow_bytes)
    return source, allow, source_bytes, allow_bytes


@pytest.mark.parametrize("target", ["input", "allowlist", "input_via_dotdot", "symlink_to_input", "existing_file"])
def test_output_never_overwrites_the_input_the_allowlist_or_any_existing_file(tmp_path: Path, target: str) -> None:
    source, allow, source_bytes, allow_bytes = _write_inputs(tmp_path)
    other = tmp_path / "earlier_summary.json"
    other.write_bytes(b"{}")
    output = {
        "input": source,
        "allowlist": allow,
        "input_via_dotdot": tmp_path / "sub" / ".." / "export.log",
        "symlink_to_input": tmp_path / "link.json",
        "existing_file": other,
    }[target]
    if target == "symlink_to_input":
        output.symlink_to(source)
    if target == "input_via_dotdot":
        (tmp_path / "sub").mkdir()
    code = audit.main(["--input", str(source), "--output", str(output), "--allowlist", str(allow), *_cli(tmp_path)])
    assert code == 2
    assert source.read_bytes() == source_bytes and allow.read_bytes() == allow_bytes and other.read_bytes() == b"{}"


def test_the_final_write_is_exclusive_and_never_replaces(tmp_path: Path) -> None:
    tmp_path = tmp_path / "out"
    tmp_path.mkdir()
    target = tmp_path / "summary.json"
    target.write_text("original", encoding="utf-8")
    with pytest.raises(audit.AuditInputError):
        audit._write_new_file(target, "replacement")
    assert target.read_text(encoding="utf-8") == "original"
    assert [path.name for path in tmp_path.iterdir()] == ["summary.json"]  # no temp file left behind
    fresh = tmp_path / "fresh.json"
    audit._write_new_file(fresh, "new")
    assert fresh.read_text(encoding="utf-8") == "new"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [({"input_evidence": None}, "input_provenance_unknown"),
     ({"input_evidence": audit.FileEvidence("stdin", None, None, None, False)}, "input_from_stdin_unverifiable"),
     ({"input_evidence": audit.FileEvidence("file", "/tmp/x.log", 4321, "0o644", False)}, "input_not_owner_controlled"),
     ({"output_evidence": None}, "output_location_unknown"),
     ({"output_evidence": audit.FileEvidence("directory", "/tmp", 0, "0o1777", False)},
      "output_location_agent_writable")],
)  # fmt: skip
def test_input_and_output_provenance_gate_may_proceed(
    allowlist: audit.Allowlist, overrides: dict, reason: str
) -> None:
    summary = run(base_lines(), allowlist, **overrides)
    assert reason in summary["indeterminate_reasons"]
    assert summary["may_proceed"] is False


def test_provenance_records_input_and_output_directory_ownership(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines(), allowlist)
    assert summary["provenance"]["input_file"] == OWNER_INPUT.record()
    assert summary["provenance"]["output_directory"] == OWNER_OUTPUT.record()
    assert "NOT a certification" in summary["evidence_note"]


def test_agent_run_cli_reports_every_unverifiable_part(tmp_path: Path) -> None:
    source, _, _, _ = _write_inputs(tmp_path)
    report = tmp_path / "summary.json"
    assert audit.main(["--input", str(source), "--output", str(report), *_cli(tmp_path)]) == 1
    summary = json.loads(report.read_text(encoding="utf-8"))
    import os

    if True:  # the CLI settings make the running account the agent
        assert {"run_by_agent_account", "input_not_owner_controlled", "output_location_agent_writable"} <= set(
            summary["indeterminate_reasons"]
        )
    assert summary["provenance"]["input_file"]["owner_uid"] == os.getuid()
    assert summary["provenance"]["output_directory"]["owner_controlled"] is False


# --- blocker 1: complete evidence for successful monitored events ---------------------------------------------------


def _exec_records(t: float, serial: int, execve_body: str | None, *, success: str = "yes", path: bool = True,
                  cwd: bool = True, extra: list[str] | None = None) -> list[str]:  # fmt: skip
    lines = [syscall(t, serial, nr=59, key='"agentexec"', exe='"/usr/bin/cat"', comm='"cat"', success=success,
                     items=1 if path else 0)]  # fmt: skip
    if execve_body is not None:
        lines.append(rec("EXECVE", t, serial, execve_body))
    lines += extra or []
    if cwd:
        lines.append(rec("CWD", t, serial, 'cwd="/tmp"'))
    if path:
        lines.append(rec("PATH", t, serial, 'item=0 name="/usr/bin/cat" nametype=NORMAL'))
    return lines


def _incomplete(summary: dict, kind: str) -> bool:
    return summary["coverage"]["event_anomalies_in_window"].get(kind, 0) >= 1 and summary["may_proceed"] is False


@pytest.mark.parametrize(
    ("body", "options"),
    [
        ('argc=2 a0="cat" a1="notes.txt"', {}),
        ("argc=0", {}),
        (f'argc=2 a0="cat" a1_len=9 a1[0]={hx("note")} a1[1]={hx("s.txt")}', {}),
        (None, {"success": "no", "path": False, "cwd": False}),
        ('argc=1 a0="cat"', {"success": "no", "path": False}),
    ],
    ids=["complete", "zero_arguments", "split_argument", "failed_exec_without_execve", "failed_exec_with_execve"],
)  # fmt: skip
def test_complete_execve_shapes_are_accepted(allowlist: audit.Allowlist, body: str | None, options: dict) -> None:
    summary = run(base_lines() + _exec_records(START + 10, 9801, body, **options), allowlist)
    assert summary["coverage"]["event_anomalies_in_window"] == {}, summary["coverage"]
    assert summary["may_proceed"] is True


@pytest.mark.parametrize(
    ("body", "options", "problem"),
    [
        (None, {}, "missing_execve_record"),
        ('argc=3 a0="cat" a1="x"', {}, "argument_indexes_do_not_match_argc"),
        ('argc=3 a0="cat" a2="x"', {}, "argument_indexes_do_not_match_argc"),
        ('a0="cat"', {}, "argc_missing_or_invalid"),
        (f'argc=2 a0="cat" a1_len=9 a1[0]={hx("note")} a1[2]={hx("s.txt")}', {}, "fragment_indexes_not_contiguous"),
        (f'argc=2 a0="cat" a1_len=99 a1[0]={hx("note")} a1[1]={hx("s.txt")}', {}, "fragment_length_mismatch"),
        (f'argc=2 a0="cat" a1[0]={hx("note")} a1[1]={hx("s.txt")}', {}, "fragment_length_mismatch"),
        ('argc=2 a0="cat" a1="x"', {"path": False}, "missing_path_or_cwd_record"),
        ('argc=2 a0="cat" a1="x"', {"cwd": False}, "missing_path_or_cwd_record"),
        ('argc=2 a0="cat" a1="x" a1_len=1', {}, "length_without_fragments"),
    ],
)  # fmt: skip
def test_incomplete_execve_evidence_is_indeterminate(
    allowlist: audit.Allowlist, body: str | None, options: dict, problem: str
) -> None:
    records = audit.parse_audit_lines(_exec_records(START + 10, 9802, body, **options)).records
    assert problem in audit.execve_problems(records, require=True)
    summary = run(base_lines() + _exec_records(START + 10, 9802, body, **options), allowlist)
    assert _incomplete(summary, "incomplete_execve_evidence")


def test_duplicate_fragment_across_execve_records_is_indeterminate(allowlist: audit.Allowlist) -> None:
    extra = [rec("EXECVE", START + 10, 9803, f'a1[0]={hx("note")}')]
    body = f'argc=2 a0="cat" a1_len=9 a1[0]={hx("note")} a1[1]={hx("s.txt")}'
    records = audit.parse_audit_lines(_exec_records(START + 10, 9803, body, extra=extra)).records
    assert "duplicate_argument_or_fragment" in audit.execve_problems(records, require=True)
    assert _incomplete(run(base_lines() + _exec_records(START + 10, 9803, body, extra=extra), allowlist),
                       "incomplete_execve_evidence")  # fmt: skip


def test_incomplete_evidence_never_echoes_arguments(allowlist: audit.Allowlist) -> None:
    body = f'argc=3 a0="cat" a1={hx(SECRET_TOKEN)}'
    summary = run(base_lines() + _exec_records(START + 10, 9804, body), allowlist)
    assert _incomplete(summary, "incomplete_execve_evidence")
    assert SECRET_TOKEN not in json.dumps(summary) and hx(SECRET_TOKEN) not in json.dumps(summary)


def test_connect_without_sockaddr_is_incomplete(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines() + connect_event(START + 10, 9805, '"/usr/bin/python3.12"', None), allowlist)
    assert _incomplete(summary, "incomplete_connect_evidence")


@pytest.mark.parametrize("variant", ["no_path", "relative_path_without_cwd"])
def test_watched_open_without_path_evidence_is_incomplete(allowlist: audit.Allowlist, variant: str) -> None:
    lines = [syscall(START + 10, 9806, nr=257, key='"rawread"', exe='"/usr/bin/cat"', comm='"cat"', success="no",
                     exit_=-13, auid="0", uid="0", items=1)]  # fmt: skip
    if variant == "relative_path_without_cwd":
        lines.append(rec("PATH", START + 10, 9806, 'item=0 name="x.csv" nametype=UNKNOWN'))
    summary = run(base_lines() + lines, allowlist)
    assert _incomplete(summary, "incomplete_open_evidence")


# --- A: the output directory check is about the agent's access, not root ownership ---------------------------------


def _dir_stat(uid: int, gid: int, mode: int) -> __import__("os").stat_result:
    return __import__("os").stat_result((0o040000 | mode, 1, 1, 2, uid, gid, 4096, 0, 0, 0))


def test_agent_write_reasons_report_the_actual_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    agent = cli_settings()  # the running account plays the agent so its real groups are used
    other_gid = __import__("grp").getgrnam("root").gr_gid
    reason = audit._agent_write_reason
    assert reason(_dir_stat(2000, other_gid, 0o700), "/x", OWNER_IDENTITY, agent) is None or os.getuid() == 2000
    assert reason(_dir_stat(_TEST_ACCOUNT_UID, os.getgid(), 0o700), "/x", OWNER_IDENTITY, agent) == (
        "owned_by_agent_account"
    )
    assert reason(_dir_stat(2000, other_gid, 0o777), "/x", OWNER_IDENTITY, agent) == "writable_by_others"
    assert reason(_dir_stat(2000, os.getgid(), 0o770), "/x", OWNER_IDENTITY, agent) == "writable_by_agent_group"
    mapped = audit.IdentityState(**{**OWNER_IDENTITY.__dict__, "uid_map": ((0, 4321, 1),)})
    assert reason(_dir_stat(2000, other_gid, 0o700), "/x", mapped, agent).startswith("ownership_unverifiable")
    monkeypatch.setattr(audit.os, "access", lambda path, mode, **kwargs: True)  # an ACL grants the agent write
    assert reason(_dir_stat(2000, other_gid, 0o700), "/x", OWNER_IDENTITY, agent) == "writable_by_access_check"


def test_a_non_root_administrators_private_directory_is_accepted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import os

    target = tmp_path / "owner_private"
    target.mkdir()
    agent = settings_mod.settings_from_mapping({**SYNTHETIC_SETTINGS, "agent_uid": AGENT_UID})
    real_stat = os.stat

    def owned_by_admin(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        info = real_stat(path, *args, **kwargs)
        if Path(path) == target:
            return _dir_stat(2000, 2000, 0o700)  # a listed (trusted) non-root administrator's private directory
        if Path(path) in target.parents:
            return _dir_stat(0, 0, 0o755)  # parents closed to the agent
        return info

    monkeypatch.setattr(audit.os, "stat", owned_by_admin)
    evidence = audit.output_location_evidence(target / "summary.json", OWNER_IDENTITY, agent)
    assert evidence.owner_controlled is True and evidence.reason is None
    assert evidence.record()["agent_write_reason"] is None


# --- B: path classification by whole components ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "arg",
    ["/synthetic/research/raw-other/x", "/synthetic/research/raw2/x", "/synthetic/research/raw/../x",
     "--opt=/synthetic/home/agent/licensed-other/x", "/synthetic/home/agent/licensed2", "x=/synthetic/research/rawx"],
)  # fmt: skip
def test_siblings_and_paths_resolving_outside_a_root_are_not_licensed(allowlist: audit.Allowlist, arg: str) -> None:
    lines = base_lines() + exec_event(START + 10, 9901, "/usr/bin/python3.12", ["python3", "t.py", arg])
    assert run(lines, allowlist)["findings"] == []
    assert audit.display_executable("/synthetic/research/raw-other/tool", SETTINGS).startswith("other:")


@pytest.mark.parametrize(
    "arg",
    ["/synthetic/research/raw", "/synthetic/research/raw/x", "--in=/synthetic/research//raw/./x",
     "file:///synthetic/research/raw/t.csv", "//synthetic/research/raw/t.csv", "/synthetic/research/raw-x/../raw/y"],
)  # fmt: skip
def test_real_descendants_still_match(allowlist: audit.Allowlist, arg: str) -> None:
    lines = base_lines() + exec_event(START + 10, 9902, "/usr/bin/python3.12", ["python3", "t.py", arg])
    assert finding_types(run(lines, allowlist)) == {"argument_references_licensed_path"}


# --- review of the publication commit, blocker 1: status, items, PATH and CWD discipline -----------------------------


def _complete_exec(serial: int) -> list[str]:
    return exec_event(START + 10, serial, "/usr/bin/cat", ["cat", "x"])  # items=2 with PATH items 0 and 1


@pytest.mark.parametrize(
    ("variant", "anomaly"),
    [
        ("one_of_two_paths", "incomplete_execve_evidence"),
        ("cwd_without_cwd_field", "incomplete_execve_evidence"),
        ("status_and_arguments_missing", "unrecognised_syscall_status"),
        ("status_unrecognised", "unrecognised_syscall_status"),
        ("exit_unparseable", "unrecognised_syscall_status"),
        ("duplicate_path_index", "incomplete_execve_evidence"),
        ("path_without_name", "incomplete_execve_evidence"),
        ("items_missing", "incomplete_execve_evidence"),
    ],
)
def test_incomplete_or_ambiguous_execve_events_are_indeterminate(
    allowlist: audit.Allowlist, variant: str, anomaly: str
) -> None:
    lines = _complete_exec(9701)
    if variant == "one_of_two_paths":
        lines = [line for line in lines if "item=1" not in line]
    elif variant == "cwd_without_cwd_field":
        lines = [rec("CWD", START + 10, 9701, "x=1") if line.startswith("type=CWD") else line for line in lines]
    elif variant == "status_and_arguments_missing":
        lines = [line.replace("success=yes ", "") for line in lines if not line.startswith("type=EXECVE")]
    elif variant == "status_unrecognised":
        lines = [line.replace("success=yes", "success=maybe") for line in lines]
    elif variant == "exit_unparseable":
        lines = [line.replace("exit=0 ", "exit=zero ") for line in lines]
    elif variant == "duplicate_path_index":
        lines = [line.replace("item=1 ", "item=0 ") for line in lines]
    elif variant == "path_without_name":
        lines = [line.replace('name="/usr/bin/cat" ', "") for line in lines]
    elif variant == "items_missing":
        lines = [line.replace(" items=2 ", " ") for line in lines]
    summary = run(base_lines() + lines, allowlist)
    assert summary["coverage"]["event_anomalies_in_window"].get(anomaly, 0) >= 1, summary["coverage"]
    assert summary["may_proceed"] is False
    assert "/usr/bin/cat" not in json.dumps(summary["coverage"])  # names never reported


def test_the_complete_execve_control_still_passes(allowlist: audit.Allowlist) -> None:
    summary = run(base_lines() + _complete_exec(9702), allowlist)
    assert summary["may_proceed"] is True and summary["coverage"]["event_anomalies_in_window"] == {}


@pytest.mark.parametrize(
    ("name", "may_proceed"), [('""', False), ('" "', True), (hx("notes with spaces.txt"), True)]
)
def test_exec_path_name_must_be_nonempty(allowlist: audit.Allowlist, name: str, may_proceed: bool) -> None:
    event = _exec_records(START + 10, 9705, 'argc=1 a0="cat"')
    event[-1] = rec("PATH", START + 10, 9705, f"item=0 name={name} nametype=NORMAL")
    summary = run(base_lines() + event, allowlist)
    assert summary["may_proceed"] is may_proceed
    assert _incomplete(summary, "incomplete_execve_evidence") is (not may_proceed)


@pytest.mark.parametrize("cwd", ['""', '"relative cwd"', hx("relative cwd")])
@pytest.mark.parametrize(
    ("operation", "anomaly"),
    [
        ("exec", "incomplete_execve_evidence"),
        ("failed_exec", "incomplete_execve_evidence"),
        ("open", "incomplete_open_evidence"),
        ("connect", "incomplete_connect_evidence"),
    ],
)
def test_monitored_event_cwd_must_be_absolute_when_present(
    allowlist: audit.Allowlist, cwd: str, operation: str, anomaly: str
) -> None:
    t, serial = START + 10, 9706
    if operation == "exec":
        event = _exec_records(t, serial, 'argc=1 a0="cat"', cwd=False)
    elif operation == "failed_exec":
        event = _exec_records(t, serial, None, success="no", path=False, cwd=False)
    elif operation == "open":
        event = [line for line in rawread_event(t, serial, auid="0", uid="0") if not line.startswith("type=CWD")]
    else:
        event = connect_event(t, serial, '"/usr/bin/python3.12"', inet4("7F000001", 9001))
    event.append(rec("CWD", t, serial, f"cwd={cwd}"))
    assert _incomplete(run(base_lines() + event, allowlist), anomaly)


@pytest.mark.parametrize("cwd", [None, '"/tmp/folder with spaces"', hx("/tmp/folder with spaces")])
def test_relative_exec_path_requires_absolute_cwd(allowlist: audit.Allowlist, cwd: str | None) -> None:
    t, serial = START + 10, 9707
    event = _exec_records(t, serial, 'argc=1 a0="cat"', success="no", cwd=False)
    event[-1] = rec("PATH", t, serial, 'item=0 name="relative path" nametype=NORMAL')
    if cwd is not None:
        event.append(rec("CWD", t, serial, f"cwd={cwd}"))
    summary = run(base_lines() + event, allowlist)
    assert summary["may_proceed"] is (cwd is not None)
    assert _incomplete(summary, "incomplete_execve_evidence") is (cwd is None)


@pytest.mark.parametrize("variant", ["relative_name_cwd_unusable", "items_too_high", "status_missing"])
def test_incomplete_watched_opens_are_indeterminate(allowlist: audit.Allowlist, variant: str) -> None:
    event = rawread_event(START + 10, 9703, auid="0", uid="0")
    if variant == "relative_name_cwd_unusable":
        event = [rec("PATH", START + 10, 9703, 'item=0 name="x.csv" nametype=UNKNOWN') if line.startswith("type=PATH")
                 else rec("CWD", START + 10, 9703, "x=1") if line.startswith("type=CWD") else line
                 for line in event]  # fmt: skip
    elif variant == "items_too_high":
        event = [line.replace(" items=1 ", " items=2 ") for line in event]
    elif variant == "status_missing":
        event = [line.replace("success=no ", "") for line in event]
    summary = run(base_lines() + event, allowlist)
    assert summary["may_proceed"] is False
    assert summary["coverage"]["event_anomalies_in_window"], summary["coverage"]


@pytest.mark.parametrize("variant", ["two_sockaddrs", "items_with_path_missing", "status_missing"])
def test_incomplete_connects_are_indeterminate(allowlist: audit.Allowlist, variant: str) -> None:
    event = connect_event(START + 10, 9704, '"/usr/bin/python3.12"', inet4("7F000001", 9001))
    if variant == "two_sockaddrs":
        event.append(rec("SOCKADDR", START + 10, 9704, f"saddr={inet4('7F000001', 9002)}"))
    elif variant == "items_with_path_missing":
        event = [line.replace(" items=0 ", " items=1 ") for line in event]
    elif variant == "status_missing":
        event = [line.replace("success=yes ", "") for line in event]
    summary = run(base_lines() + event, allowlist)
    assert summary["may_proceed"] is False



# --- owner decision D3: root or a listed administrator, protected against the agent, parents included -------------


def _owner_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, owner: int, mode: int = 0o700,
                parent_mode: int = 0o755, parent_owner: int = 0) -> audit.FileEvidence:  # fmt: skip
    import os

    target = tmp_path / "owner_dir"
    target.mkdir()
    real_stat = os.stat

    def fake(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if Path(path) == target:
            return _dir_stat(owner, owner, mode)
        if Path(path) in target.parents:
            return _dir_stat(parent_owner, parent_owner, parent_mode)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(audit.os, "stat", fake)
    agent = settings_mod.settings_from_mapping(SYNTHETIC_SETTINGS)  # agent 4321, administrator 2000
    return audit.output_location_evidence(target / "summary.json", OWNER_IDENTITY, agent)


@pytest.mark.parametrize(
    ("owner", "mode", "parent_mode", "parent_owner", "reason"),
    [
        (0, 0o700, 0o755, 0, None),
        (2000, 0o700, 0o755, 0, None),
        (3000, 0o700, 0o755, 0, "owner_not_root_or_trusted_administrator"),
        (AGENT_UID, 0o700, 0o755, 0, "owned_by_agent_account"),
        (2000, 0o777, 0o755, 0, "writable_by_others"),
        (2000, 0o700, 0o777, 0, "parent_directory_writable_by_agent"),
        (2000, 0o700, 0o755, AGENT_UID, "parent_directory_writable_by_agent"),
    ],
)  # fmt: skip
def test_owner_controlled_means_root_or_listed_administrator_and_closed_parents(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, owner: int, mode: int, parent_mode: int, parent_owner: int,
    reason: str | None,
) -> None:
    evidence = _owner_case(monkeypatch, tmp_path, owner, mode, parent_mode, parent_owner)
    assert evidence.reason == reason
    assert evidence.owner_controlled is (reason is None)
