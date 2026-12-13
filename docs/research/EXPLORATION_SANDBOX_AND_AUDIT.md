# Exploration lane: sandbox wrapper and audit reader

**Status: the exploration lane is NOT ACTIVE.** These tools were built on
the owner's word of 2026-12-13 for two of the lane's open activation
conditions (`config/research_reset.json`, `research_process.exploration`):

- "exploration jobs run in a no-network sandbox that sees only the extract":
  `ai_trading/tools/exploration_sandbox.py`
- "command-log audit before each confirmation covers raw-data reads and
  data-API or web price fetches": `ai_trading/tools/exploration_audit.py`
- both read one host settings file through `ai_trading/tools/exploration_settings.py`

The tools existing does not meet either condition, and nothing here activates
the lane. Activation stays a separate owner decision after every condition is
met. The extract writer, the ledger tool, the fixed-schema runner and the
qualification script are not built, and each needs the owner's word.
Unregistered searches stay forbidden.

The tools went through several independent reviews. Each finding, its
correction and its regression test are listed in section 6. Section 7 lists
what the tools still cannot guarantee. All paths, account names and ids in this
document, in the tests and in the example settings file are synthetic.

## 1. The settings file (shared by both tools)

Every host-specific value lives in **one root-owned JSON file outside the
repository**, at the fixed path `/etc/exploration-lane/settings.json`. The
owner approved this location (decision D1). The file is not installed.

- Both tools load it with `load_settings()` before doing any other work.
- No command-line option, environment variable or compiled-in fallback can
  change any of these values.
- If the file is missing, malformed or untrusted, the tool refuses:
  - the sandbox exits 2, and nothing runs;
  - the audit reader exits 2, and nothing is written.
- A missing file is the normal state until the owner installs one.

**Schema** (version 2, exact key set). An example with synthetic values is in
`docs/research/exploration_settings.example.json`.

| Key | Meaning |
| --- | --- |
| `schema_version` | `1` |
| `extracts_root` | the folder holding owner-written extracts; an extract must be a subdirectory |
| `jobs_root` | the folder holding job code; a job directory must be a subdirectory |
| `raw_data_root` | the raw licensed data, unreadable to the agent account |
| `licensed_data_dirs` | a non-empty list of other licensed-data folders |
| `agent_config_dir` | the agent account's configuration folder |
| `agent_home` | the agent account's home |
| `agent_uid` | the agent account's uid (positive, not root) |
| `agent_account_name` | the agent account's name (for `~name` expansion) |
| `trusted_admin_uids` | the administrator accounts trusted to own audit inputs and output directories: positive, non-root, not the agent, no duplicates; empty means root only (decision D3; added in version 2) |

**Trust rules.** All must hold, or the file is refused:

1. The process is in the initial user namespace.
2. Every directory from `/` down to the file's parent is a real directory,
   owned by root and not writable by group or others.
3. The file opens with `O_NOFOLLOW` (no symlink) and is a regular file, owned
   by root, not writable by group or others, and at most 64 KiB.
4. The content passes these checks:
   - it is UTF-8 JSON with no duplicate keys, no NaN or Infinity, and no
     oversized integers;
   - it has exactly the schema's keys, and the version matches;
   - every path is absolute and normalised (no `..`, not `/`, no trailing or
     doubled slash), and all paths differ;
   - the licensed list has no duplicates.

The loader has a test seam that presents chosen files as root-owned. Only the
tests use it: the production entry point `load_settings()` takes no
parameters.

**One configuration for both tools.** The settings object builds everything
local in both tools:

- the sandbox's forbidden and absent paths;
- the audit reader's licensed-path matching;
- home expansion (`~`, `~name`, `$HOME`, `${HOME}`, `${HOME:-…}`);
- executable redaction and directory classes;
- the agent identity.

The two tools therefore cannot disagree. This is tested by
`test_both_tools_agree_on_what_is_forbidden_licensed_and_redacted`. The
settings file's sha256, owner and mode are recorded in the sandbox's records
and in the audit summary's `provenance.settings`.

The repository venv is derived from the checkout (`<checkout>/venv`), not
taken from the settings.

**What the owner must do with the settings (H):**

- Before relying on a sandbox run or an audit summary, compare the settings
  digest recorded by the sandbox run (`settings.sha256` in its records) with
  the one in the audit summary (`provenance.settings.sha256`). They must
  match.
- The tools check where the file is and who owns it, not whether it is right.
  The owner must confirm that the configured identities and paths reflect the
  host.

## 2. Sandbox wrapper

### One run is one bwrap launch

1. **Host checks.** These run before anything is launched:
   - the extract must be under `extracts_root`, and the job directory under
     `jobs_root`;
   - the venv's interpreter must resolve under `/usr/bin`;
   - the output directory must be empty and writable;
   - the record paths must not exist yet;
   - no bound directory may be, or contain, a home directory or the
     repository root, and none may overlap a data path;
   - `/usr` must be merged;
   - `bwrap` must be at version 0.8.0 or later;
   - `/usr/bin/python3` and its standard library must be root-owned and not
     writable by the caller.
2. **Job snapshot.** The job directory is read into memory once.
   - Only regular files with safe ASCII names are taken. Each of these is
     refused: a symlink, socket, FIFO or device node; a dotfile; a hard link;
     an unreadable subdirectory; a `__pycache__` that holds anything other
     than `.pyc` files.
   - Limits: 256 KiB per `.py` file, 64 KiB per other file, 500 files and
     **4 MiB in total**. That total is the ceiling on data a job can embed in
     its own files.
   - The files enter the sandbox as sealed memory files in its read-only root.
3. **Descriptor binds.** The venv, package, extract and output are opened once
   with `O_PATH|O_DIRECTORY|O_NOFOLLOW`. Each descriptor's real path is
   checked, and the descriptor is bound with `--ro-bind-fd` or `--bind-fd`.
   Every descriptor is owned and closed on every path, including failures
   during setup.
4. **Prelude in the same instance.**
   - `/usr/bin/python3 -I -S` runs the self-test. Its parameters arrive over a
     pipe, written without blocking under the same deadline as the whole
     startup.
   - It sends one JSON line back. The parent validates its shape before
     anything else: string names, boolean results, exactly the expected
     checks, no oversized integers, a bounded size.
   - The parent writes the record as `provisional`, and then as `launched`
     just before it sends "go".
5. **Point of no return: sending "go".**
   - Before it, every failure is a refusal (exit 2) and the job never
     started.
   - After it, every unresolved error is **execution uncertain** (exit 4):
     acknowledgement read errors, wait errors, cleanup failures and
     terminal-record write failures. It stays uncertain even if later cleanup
     also fails.
6. **Start signal and the three-valued `started` (G).**
   - The prelude's own gate refuses unless its checks passed; it then writes
     `R`.
   - Otherwise it finishes all of its own work and writes `X` immediately
     before `execvp`. The record pipe is close-on-exec, and an `execvp`
     failure always writes `E` and the error name.
   - The parent decides `started` as follows:

     | `started` | Evidence |
     | --- | --- |
     | `true` | exactly `X`, the pipe closed, and the wrapper exited normally (a code of 0 or more) |
     | `false` | `X` then `E<error>`, and the wrapper's exec-failure code 127 |
     | unknown (`null`) | anything else: no `X`, `R`, extra bytes, a held pipe, a wrapper ended by a signal, `E` with another exit code, or a timeout or stop that cannot be confirmed |

   - Unknown is always execution uncertain.
   - A known failure to execute is never later turned into a start.
   - A program that runs and exits 125 or 127 is an ordinary started job; it
     is not a failure to execute.
7. **Job I/O.** Standard input is `/dev/null`; standard output and error go to
   `job.stdout` and `job.stderr` in the output directory.

There is no fallback isolation. If `bwrap` is missing or unusable, nothing
runs. In particular, `systemd-run --user` with `PrivateNetwork` silently keeps
the network and is never used.

### Records and the acceptance rule

Two files sit beside the output directory: a mutable record, and a terminal
record that is written once (exclusive create, then `link`).

| File | `state` | Meaning |
| --- | --- | --- |
| `<output>.sandbox_selftest.json` | `provisional` | The checks passed; nothing was released. Not evidence. |
| same | `launched` | "go" is about to be sent or was sent. **Not evidence of completion.** |
| same | `failed` | A check failed; the job never started. |
| `<output>.sandbox_selftest.terminal.json` | `failed` | The checks failed; never started. |
| same | `final` | Written only after the wait returned. It records `exit_code` and `started`. `started: false` with `exec_error` means the program could not be executed. Self-test-only runs carry `selftest_only: true`. |
| same | `killed_at_timeout` | The job started and termination was **positively confirmed**: `bwrap` was reaped and no member of its process group remains. |
| same | `execution_uncertain` | The job was released and may have run. Holds the known `started` value (`false`, `true` or `null`). |

Every terminal record also carries `look_consumed`, `retry_permitted` (always
`never_automatic`) and `deliberate_retry`. They are derived in one place,
`look_accounting`.

**Look accounting rule for the future ledger (owner decision D2):**

- There are **never automatic retries**.
- Every released attempt **consumes a look**, including an uncertain one,
  with one exception: a **confirmed failure to execute**. It consumes no look
  only when all of these agree:
  - CLI exit 5;
  - a terminal record that is `final`, with `started: false` and an
    `exec_error`;
  - no research output: the output holds only the tool's own `job.stdout`
    and `job.stderr`, and both are empty.

  The attempt is still recorded, and a retry must be deliberate and of the
  identical specification (`deliberate_retry: identical_specification_only`).
  If output exists, or cannot be checked, the run is execution uncertain.
- A program that started and returned nonzero is not covered by the
  exception.
- An attempt that was never released (failed checks, refusals, self-test
  only) consumes nothing.
- A hard crash (a SIGKILL or SIGTERM to the parent, power loss) leaves a
  `launched` record with no terminal record. A controlled interruption
  (KeyboardInterrupt) after release stops the sandbox, writes
  `execution_uncertain` and re-raises. **A missing terminal record, or a
  `launched`-only record, must be treated by any ledger as a consumed look
  with no automatic retry.**

**Acceptance rule (F).** A run is accepted only when the CLI outcome and the
durable terminal record agree. `SandboxRunResult.accepted` calls
`verified_acceptance`, which re-opens the stored terminal record and requires
all of these:

- no symlink, and a bounded regular file;
- strict JSON containing the accounting keys;
- equal to the in-memory record;
- `state` `final`, `started: true`, and `exit_code` equal to the returned code
  and 0.

The in-memory record alone never suffices. Both successful acceptance and
the exit-5 exception reject duplicate JSON fields, nonfinite numbers and
type changes such as a boolean in place of an integer. Exit 5 also requires
the recorded execution error, child code 127 and both empty regular log
files. Device and inode numbers must match the directory and both logs
opened before release. Missing or conflicting evidence gives exit 4. The
ledger must reconcile the observed exit and evidence again before crediting
an unused look.

None of these ever authorises a retry or proves completion:

- a missing terminal record;
- a `provisional` or `launched` record;
- a record that conflicts with the CLI outcome.

An error while writing the terminal record may leave the file in an unknown
state, because the link may already have happened. That includes the `fsync`
of the containing directory (E), which runs after the link and before success
is reported. The run is then execution uncertain, and the tool never claims
that the previous state survived. Because
the terminal file is created exclusively, an earlier record can never be
mistaken for a later one.

### CLI exit codes

| Exit | Meaning | Log line |
| --- | --- | --- |
| 0 | job (or self-test) succeeded | `EXPLORATION_SANDBOX_JOB_DONE` |
| 1 | the job started and returned nonzero (its code is logged) | `EXPLORATION_SANDBOX_JOB_FAILED` |
| 2 | refused before release: **the job never started** (includes missing or untrusted settings) | `EXPLORATION_SANDBOX_REFUSED`, `EXPLORATION_SANDBOX_SETTINGS_REFUSED` |
| 3 | the job started and was killed at its timeout, **with termination positively confirmed** (otherwise exit 4) | `EXPLORATION_SANDBOX_JOB_KILLED` |
| 4 | **execution uncertain: the job may have run** | `EXPLORATION_SANDBOX_EXECUTION_UNCERTAIN` |
| 5 | released, but the program could not be executed; only when the terminal record agrees (`final`, `started: false`, `look_consumed: false`, no research output) | `EXPLORATION_SANDBOX_JOB_NOT_STARTED` |

**An exit-4 run counts as a consumed look for any future ledger and must never
be retried automatically.** Exit code 125 is no longer reserved: the start
signal tells a refusal from a job that exits 125.

### What the job sees

| Inside | Source | Mode |
| --- | --- | --- |
| `/usr` (with `/bin`, `/sbin`, `/lib`, `/lib64` links) | host `/usr` | read-only |
| `/opt/exploration/venv` | repository venv (descriptor) | read-only |
| `/opt/exploration/code/ai_trading` | this checkout's package (descriptor; `--no-package` drops it) | read-only |
| `/opt/exploration/job/...` | copy of the job files | read-only |
| `/data/extract` | one extract (descriptor) | read-only |
| `/data/output` | the output directory (descriptor) | writable |
| `/tmp` | private tmpfs (holds `AI_TRADING_DATA_DIR`) | writable |

Nothing else exists inside. The environment is a fixed list. The namespaces are
user, IPC, PID, network, UTS and cgroup, with `--disable-userns`,
`--die-with-parent`, `--new-session` and `--cap-drop ALL`.

The self-test runs 19 checks:

- the prelude runs isolated and inherited no other descriptors;
- only the loopback interface exists, and there is no IPv4 or IPv6 route;
- a TCP connect fails at once (tried only after the network checks pass);
- the forbidden and host paths are absent;
- the mount table is exact;
- the extract can be read but not written, and the output can be written;
- the environment holds allowlisted names only;
- no capabilities, `no_new_privs` set, no controlling terminal, private PID
  namespace;
- the bound trees hold no socket, FIFO or device node;
- the job files match their hashes.

## 3. Audit reader

### Owner workflow

1. The owner exports the window with the administrator account, in ausearch's
   raw format, unfiltered. Start a little before the window and end a little
   after it. Save the export to **a file owned by root or a listed
   administrator** (`trusted_admin_uids`), in directories the agent account
   cannot write.
2. The owner runs the reader **from the administrator account**, in the
   initial namespace. The summary goes to a new file **in a directory the
   agent account cannot write**:

   ```
   ./venv/bin/python -m ai_trading.tools.exploration_audit --input <export file> --output <new file> \
       --start 2026-12-13T09:00:00-05:00 --end 2026-12-13T17:00:00-05:00 [--allowlist <root-owned file>]
   ```

3. The owner compares `provenance.input_sha256` with their own export.

Standard input (`--input -`) is accepted, but it is advisory only
(`input_from_stdin_unverifiable`). A summary run by the agent account is
advisory only (`run_by_agent_account`).

### What the reader checks before `may_proceed` can be true

- **Settings:** trusted and loaded first; otherwise exit 2.
- **The run:**
  - not the agent account;
  - in the initial user namespace;
  - status ids agree with `getresuid` and `getresgid`;
  - login uid not the agent's;
  - no `LD_PRELOAD`.
- **Input (decision D3):** a regular file, in the initial namespace, that
  passes all of these:
  - owned by **root or an administrator listed in `trusted_admin_uids`**. A
    file owned by any other account is not owner-controlled
    (`owner_not_root_or_trusted_administrator`);
  - not writable by the agent account: not owned by the agent, not
    other-writable, not group-writable for the agent's groups, and, when run
    as the agent, `os.access` denies writing;
  - **no parent directory up to `/` writable by the agent account**.

  The summary reports the actual reason.
- **Output:** a **new** file, never the input or the allowlist; the final
  write is exclusive. Its directory must meet the same owner rule (root or a
  listed administrator, not agent-writable, closed parents).
- **Allowlist:** absent (the strictest case), or a **root-owned** file that
  the agent account cannot write. Its rules are bounded: no network broader
  than /16 for IPv4 or /32 for IPv6, and a wildcard port on a public range
  only for a single host.
- **Settings and flags:** default gap limit and malformed threshold. The two
  flags (`--private-not-finding`, `--acknowledge-outside-state-changes`) are
  allowed only for a non-agent run.
- **Coverage:**
  - at least one record inside the window;
  - the export brackets the window;
  - no gap over 30 minutes;
  - no audit lifecycle or rule-change record (a rule change can never be
    acknowledged);
  - no malformed line;
  - no damaged event.
- **Complete evidence for each monitored event:**
  - **Status:** the outcome must be a recognised `success=yes|no` with a
    parseable `exit`. A missing or unrecognised status is
    `unrecognised_syscall_status`, and it never earns the failed-execution
    leniency.
  - **PATH and CWD records:** the SYSCALL `items` count must equal the PATH
    records present. Their `item=` indexes must be unique and contiguous from
    0, every PATH needs a usable `name`, every CWD needs a usable `cwd`, and a
    relative name needs a CWD.
  - **A successful execve:** an EXECVE record whose `argc` matches argument
    indexes contiguous from 0, with split arguments (`aN[i]`, `aN_len`)
    contiguous and of the declared byte length, and no duplicate fragments,
    plus PATH and CWD as above.
  - **A failed execve** (only on a recognised `success=no`): may carry less,
    but whatever it carries must be consistent.
  - **Connect:** exactly one SOCKADDR record with an address, plus the PATH
    and CWD rules.
  - **A watched open:** at least one PATH record, plus the PATH and CWD
    rules.

  Anything else is `incomplete_*_evidence`, which is indeterminate. Argument
  values are never logged.
- **Findings anywhere in the export,** including outside the window, block.

`may_proceed: true` means only that **no blocking condition was found by a run
that passed these checks**. It is **not a certification**. Certification is
the owner's procedure (own export, own run from the administrator account,
own hash comparison), which the tool cannot verify.

### Outcome

| `verdict` | `outcome` | `may_proceed` | exit |
| --- | --- | --- | --- |
| `clean` | clean | `true` | 0 |
| `findings` | violation | `false` | 1 |
| `not_covered` | indeterminate | `false` | 1 |
| `findings_and_not_covered` | violation and indeterminate | `false` | 1 |
| refused: settings, input, allowlist, window, setting, output | none | none | 2, nothing written |

### Findings and matching

**Path matching** uses whole path components after `.` and `..` are resolved
and repeated slashes are collapsed, against the roots in the settings. A
sibling that shares a prefix (`<root>-other`, `<root>2`) does not match, and
neither does a path that resolves outside the root (`<root>/../x`). Real
descendants do match, and so do option values (`--in=<root>/x`), URLs
(`file://<root>/x`) and globs that contain `/` and could reach a root.

These are findings:

- **raw reads:** a raw read by the agent identity, or one whose identity is
  unparseable; any PATH record of an agent event under a licensed path,
  whatever its rule key;
- **connections:**
  - a public destination not in the allowlist;
  - a private destination not in the allowlist (by default);
  - the cloud metadata addresses (always, never allowlisted);
  - an unexpected address family;
  - a destination that cannot be decoded;

  AF_UNSPEC is counted as a disconnect, not a finding;
- **executions:** a network-fetch tool not allowlisted; an execution from a
  licensed path; an argument naming a licensed path.

**Output never contains** command lines, arguments, process titles, names of
files read or socket paths. An executable is shown only as its class plus a
basename of at most 32 restricted characters, plus a hash. Licensed paths
show their class only.

## 4. Missing, incomplete or unverifiable evidence

None of these can authorise progression or a job start:

- **Settings:**
  - missing, symlinked, not root-owned, writable by group or others, under an
    untrusted parent, oversized, malformed, with the wrong keys or paths, or
    read outside the initial namespace: refused (sandbox exit 2, audit exit 2).
  - Tests: `test_missing_file_and_missing_directory_refuse_cleanly`,
    `test_symlinked_settings_file_is_refused`,
    `test_file_not_owned_by_root_is_refused`,
    `test_group_or_other_writable_file_is_refused`,
    `test_untrusted_parent_directory_is_refused`,
    `test_oversized_file_is_refused`, `test_malformed_json_is_refused`,
    `test_schema_violations_are_refused`,
    `test_missing_and_extra_keys_are_refused`,
    `test_outside_the_initial_user_namespace_nothing_is_trusted`,
    `test_both_clis_refuse_without_the_settings_file`,
    `test_cli_refuses_without_the_settings_file`.
- **Sandbox before release:**
  - bwrap or interpreter unverifiable; record missing, malformed or
    oversized; startup deadline exceeded; record write failure; launch-record
    write failure: refused, never started.
  - Tests: `test_missing_bwrap_runs_nothing`,
    `test_unverifiable_self_test_interpreter_stops_the_run_before_bwrap_starts`,
    `test_missing_or_bad_self_test_record_never_starts_the_job`,
    `test_self_test_record_shape_is_validated_before_use`,
    `test_a_stalled_reader_with_a_large_manifest_cannot_block_startup`,
    `test_self_test_record_that_cannot_be_written_stops_the_job`,
    `test_failure_before_go_is_a_refusal_and_nothing_is_released`.
- **Sandbox after release:**
  - any unresolved error: execution uncertain.
  - Tests: `test_errors_after_go_are_execution_uncertain`,
    `test_cleanup_failure_after_go_keeps_the_uncertain_classification`,
    `test_a_held_record_pipe_after_go_is_contradicted_and_says_the_job_may_have_started`,
    `test_a_terminal_write_failing_before_the_link_is_uncertain_and_never_final`,
    `test_a_terminal_write_failing_after_the_link_keeps_the_run_uncertain`.
- **Audit:**
  - empty or partial export, no record in the window, malformed lines, damaged
    or incomplete events, findings outside the window, agent-controlled
    input, output or allowlist, stdin, an agent-run or namespaced run,
    `LD_PRELOAD`: indeterminate (exit 1). Unreadable input, a bad allowlist, a
    bad window or setting, or an existing or self-overwriting output: exit 2,
    nothing written.
  - Tests: `test_short_window_with_no_record_inside_is_indeterminate`,
    `test_incomplete_execve_evidence_is_indeterminate`,
    `test_connect_without_sockaddr_is_incomplete`,
    `test_watched_open_without_path_evidence_is_incomplete`,
    `test_output_never_overwrites_the_input_the_allowlist_or_any_existing_file`,
    `test_reader_run_inside_a_user_namespace_never_proceeds`, and the tests
    listed in section 6.

## 5. Lifecycle state table (sandbox)

| Stage | Before "go" | After "go" |
| --- | --- | --- |
| Host or settings checks fail | exit 2, no records | n/a |
| Self-test fails | exit 2, record and terminal `failed` | n/a |
| Record or launch-record write fails | exit 2, never started | n/a |
| `X`, pipe close, wrapper exit of 0 or more | n/a | terminal `final` (`started: true`), exit 0 or 1, look consumed |
| `X`, pipe close, wrapper ended by a signal | n/a | `execution_uncertain` (`started: null`), exit 4 |
| `XE<error>`, wrapper 127, no research output | n/a | terminal `final` (`started: false`), exit 5, no look consumed |
| `XE<error>` with another wrapper code, research output, or a timeout | n/a | `execution_uncertain` (`started: false`), exit 4 |
| `R`, extra bytes, early close, held pipe | n/a | `execution_uncertain` (`started: null`), exit 4 |
| Wait or read error, cleanup failure | n/a | `execution_uncertain` (known `started` kept), exit 4 |
| Timeout, termination confirmed | n/a | terminal `killed_at_timeout`, exit 3 |
| Timeout, termination not confirmed | n/a | `execution_uncertain`, exit 4 |
| KeyboardInterrupt after "go" | n/a | sandbox stopped, `execution_uncertain` written, interrupt re-raised |
| Hard crash after "go" | n/a | `launched` record only: a consumed look, no automatic retry |
| Terminal write or directory sync fails | n/a | exit 4; terminal state unknown |

## 6. Review findings and their corrections

Tests are in `tests/tools/test_exploration_sandbox.py`,
`tests/tools/test_exploration_audit.py` and
`tests/tools/test_exploration_settings.py`.

**Settings change (owner-approved).** All local paths and the agent identity
moved into one root-owned settings file.

- Correction: `exploration_settings.py` (`load_settings`, `_load_settings`,
  `settings_from_mapping`, `ExplorationSettings`; identity checks moved here),
  `prepare_config(settings=...)`, `summarize(settings=...)`, and both `main`
  functions.
- Tests: every test in `test_exploration_settings.py`, plus
  `test_roots_come_only_from_settings_and_the_cli_cannot_override_them` and
  `test_cli_refuses_an_extract_outside_the_settings_extracts_root`.

**Review of the published commit (blockers and corrections)**

| Finding | Correction | Regression tests |
| --- | --- | --- |
| Blocker 1: incomplete execve, connect or open evidence could pass | `exploration_audit.py:execve_problems`, `_analyse_event` (`incomplete_execve_evidence`, `incomplete_connect_evidence`, `incomplete_open_evidence`) | `test_complete_execve_shapes_are_accepted`, `test_incomplete_execve_evidence_is_indeterminate`, `test_duplicate_fragment_across_execve_records_is_indeterminate`, `test_incomplete_evidence_never_echoes_arguments`, `test_connect_without_sockaddr_is_incomplete`, `test_watched_open_without_path_evidence_is_incomplete` |
| Blocker 2: post-release errors reported "never started" | `exploration_sandbox.py:_launch` (single point of no return), `_after_release`, `_safe_stop`, `_wait` | `test_failure_before_go_is_a_refusal_and_nothing_is_released`, `test_errors_after_go_are_execution_uncertain[ack_read, wait]`, `test_cleanup_failure_after_go_keeps_the_uncertain_classification` |
| Blocker 3: final evidence could contradict the outcome | start signal (`X` with close-on-exec, `XE<error>`, `R`); `launched` state; terminal record written once after the wait (`_write_terminal`, exclusive link); `SandboxRunResult.accepted`; exit 5 | `test_job_that_cannot_be_started_returns_nonzero`, `test_real_job_timeout_raises_without_echoing_arguments`, `test_completed_runs_finalise_the_record`, `test_a_terminal_write_failing_before_the_link_is_uncertain_and_never_final`, `test_a_terminal_write_failing_after_the_link_keeps_the_run_uncertain`, `test_terminal_record_is_exclusive_and_never_replaces_an_earlier_one`, `test_run_result_acceptance_needs_agreement`, `test_job_exit_code_125_is_an_ordinary_job_result` |
| A: output directory required root ownership | `_agent_write_reason` (effective access for the agent; actual reason recorded), `FileEvidence.reason`; owner workflow in section 3 | `test_agent_write_reasons_report_the_actual_cause`, `test_a_non_root_administrators_private_directory_is_accepted` |
| B: prefix siblings and `..` paths matched | `argument_names_licensed_path` (components only), `_abs` | `test_siblings_and_paths_resolving_outside_a_root_are_not_licensed`, `test_real_descendants_still_match` |
| C: oversized JSON integers raised `ValueError` | `evaluate_probe_output`; settings loader | `test_oversized_json_integer_in_the_record_is_a_typed_refusal`, `test_malformed_json_is_refused` |
| D: startup deadline, descriptor leaks | `_write_with_deadline`, one deadline for the whole startup; `_sealed_memfd` closes on failure | `test_a_stalled_reader_with_a_large_manifest_cannot_block_startup`, `test_setup_failure_leaves_no_descriptor_open` |

**Earlier rounds** (corrections kept, tests still passing)

| Finding | Regression tests |
| --- | --- |
| S1–S8 (same-instance launch, descriptor binds, system interpreter, stdin, sockets, `/proc` names, TCP probe, argv in messages) | `test_swapping_extract_and_job_paths_after_the_checks_does_not_change_what_the_job_sees`, `test_prelude_runs_the_system_interpreter_isolated_without_site`, `test_job_stdin_is_devnull_in_the_launch_arguments`, `test_job_reads_nothing_from_a_real_non_empty_parent_stdin`, `test_socket_in_a_bound_tree_fails_the_real_selftest`, `test_host_directories_are_bound_by_descriptor_only`, `test_shared_network_fails_the_real_selftest_without_a_tcp_attempt_and_the_job_never_runs`, `test_bwrap_start_failure_message_has_no_argv` |
| A1–A10 (damaged lines, stdin splitting, uid checks, families and ranges, duplicates, executable display, path normalisation, crafted values, stdout, lifecycle records) | `test_truncated_syscall_line_cannot_hide_a_finding`, `test_bytes_input_splits_on_newline_only`, `test_rawread_by_agent_uid_with_unset_or_other_auid_is_a_finding`, `test_unexpected_address_families_are_findings`, `test_repeated_field_is_not_covered_and_all_values_count`, `test_executable_display_is_class_plus_short_basename`, `test_argument_naming_a_licensed_path_is_a_finding_and_never_echoed`, `test_crafted_timestamps_serials_and_junk_are_malformed_not_crashes`, `test_cli_requires_an_output_file`, `test_audit_state_change_outside_the_window_needs_an_acknowledgement` |
| N1–N8 and residues (prelude gate, typed refusals, snapshot, rule key, settings and allowlist, AF_UNSPEC, globs, digit runs) | `test_the_prelude_gate_refuses_on_its_own_when_the_parent_is_misled`, `test_planted_job_log_symlink_is_a_typed_refusal_and_the_cli_exits_two`, `test_job_snapshot_refuses_hidden_or_linked_content`, `test_licensed_path_record_by_the_agent_is_a_finding_whatever_the_rule_key`, `test_overbroad_allowlist_rules_are_refused`, `test_af_unspec_connect_is_a_disconnect_not_a_finding`, `test_home_expansion_and_globs_cannot_hide_a_licensed_path`, `test_execve_keys_with_huge_digit_runs_are_indeterminate_not_crashes` |
| R1–R7 (who ran it, window, flags, provenance, bounds, globs, allowlist trust, user namespace) | `test_agent_run_summary_is_advisory_only`, `test_findings_outside_the_window_are_listed_and_make_the_outcome_indeterminate`, `test_flags_used_by_the_agent_account_add_a_reason`, `test_rule_changes_anywhere_in_the_export_can_never_be_acknowledged`, `test_provenance_records_input_reader_window_and_runner`, `test_extreme_window_bounds_are_a_typed_refusal`, `test_ordinary_globs_are_not_licensed_path_findings`, `test_allowlist_writable_by_the_agent_through_an_acl_is_not_owner_controlled`, `test_reader_run_inside_a_user_namespace_never_proceeds` |
| E1–E6 (empty window, execution uncertainty, record states, self-overwrite, trusted evidence, record shape) | `test_short_window_with_no_record_inside_is_indeterminate`, `test_exit_codes_are_distinct`, `test_failed_checks_are_recorded_as_failed_not_provisional`, `test_the_final_write_is_exclusive_and_never_replaces`, `test_input_and_output_provenance_gate_may_proceed`, `test_self_test_record_shape_is_validated_before_use` |

**Final review of audit values and stored evidence**

| Finding | Correction | Regression tests |
| --- | --- | --- |
| Empty path names or empty and relative working directories could pass | Require a nonempty decoded name and an absolute working directory whenever present or required | `test_exec_path_name_must_be_nonempty`, `test_monitored_event_cwd_must_be_absolute_when_present`, `test_relative_exec_path_requires_absolute_cwd` |
| Missing or replaced logs and unavailable terminal evidence could exempt a failed start | Verify the stored failure and the original output directory and both empty logs | `test_cli_exit_5_only_when_the_evidence_agrees`, `test_original_empty_logs_required` |
| Repeated JSON keys and changed value types could pass acceptance | Reject duplicates and compare typed JSON with the expected outcome and accounting | `test_run_result_acceptance_reads_and_validates_the_durable_record` |

**Review of the publication commit (blockers 1–2, decisions D1–D3, items E–I)**

| Item | Correction | Regression tests |
| --- | --- | --- |
| Blocker 1: one of two PATH records, CWD without `cwd`, or a missing status passed | `exploration_audit.py:syscall_status`, `path_record_problems`, `_analyse_event` (no leniency without a recognised `success=no`; `items` and PATH indexes; usable `name` and `cwd`; same discipline for opens and connects) | `test_incomplete_or_ambiguous_execve_events_are_indeterminate` (8 cases, including the reviewer's three), `test_the_complete_execve_control_still_passes`, `test_incomplete_watched_opens_are_indeterminate`, `test_incomplete_connects_are_indeterminate`, `test_complete_execve_shapes_are_accepted` |
| Blocker 2: a timeout certified an unconfirmed stop; an exec failure was turned into a start | `exploration_sandbox.py:_stop` and `_safe_stop` return confirmation; `_after_release` (`killed_at_timeout` only when confirmed; three-valued `started`, never false→true); KeyboardInterrupt handling | `test_timeout_with_an_unconfirmed_stop_is_execution_uncertain`, `test_timeout_after_an_exec_failure_with_cleanup_failure_keeps_started_false`, `test_confirmed_timeout_is_recorded_as_killed`, `test_stop_reports_confirmation`, `test_a_controlled_interruption_after_go_leaves_uncertain_evidence` |
| D1 settings location | approved and documented; not installed | `test_the_production_loader_has_no_parameter_environment_or_fallback_route` |
| D2 look accounting | `look_accounting` (one place), `_only_empty_logs`, `_confirmed_exec_failure`, terminal fields, CLI exit 5 only on agreement, prelude leaves `job.stderr` empty | `test_look_accounting_is_derived_in_one_place`, `test_cli_exit_5_only_when_the_evidence_agrees`, `test_exec_failure_with_research_output_is_uncertain`, `test_research_output_check`, `test_job_that_cannot_be_started_returns_nonzero` |
| D3 audit ownership | settings schema 2 `trusted_admin_uids`; `_owner_reason` (root or listed administrator, not agent-writable, closed parents) for input and output directory | `test_owner_controlled_means_root_or_listed_administrator_and_closed_parents` (7 cases), `test_a_non_root_administrators_private_directory_is_accepted`, `test_schema_violations_are_refused` (administrator cases), `test_an_empty_administrator_list_means_root_only` |
| E directory sync | `_fsync_directory` after the link; failure means execution uncertain | `test_terminal_record_syncs_its_directory`, `test_a_failed_directory_sync_after_go_is_uncertain` |
| F verified acceptance | `verified_acceptance` re-reads the durable record | `test_run_result_acceptance_reads_and_validates_the_durable_record` |
| G start evidence | `X` written after all prelude work, just before `execvp`; the table above; ambiguous wrapper exits are uncertain | `test_ambiguous_wrapper_exits_are_uncertain`, `test_a_job_exiting_127_is_a_started_job_not_an_exec_failure`, `test_job_exit_code_125_is_an_ordinary_job_result` |
| H settings digests | owner instruction in section 1 | (procedural) |

Tests changed for this review:

- `test_run_result_acceptance_needs_agreement` became
  `..._reads_and_validates_the_durable_record`, because acceptance now
  re-reads the file.
- The missing-program test now expects an empty `job.stderr` (D2).
- The bwrap-option test accepts either refusal message, because the parameter
  write can now fail first.
- The settings tests use schema 2, and version 1 is now one of the invalid
  cases.

**Tests changed in the previous pass, and why:**

- `test_job_exit_code_125_after_the_acknowledgement_is_contradicted` became
  `test_job_exit_code_125_is_an_ordinary_job_result`. Exit code 125 is no
  longer ambiguous, because the start signal now tells a refusal apart from a
  job exit.
- `test_a_failed_finalising_write_leaves_the_record_provisional_and_is_uncertain`
  became the two terminal-write tests. The terminal record is now a separate,
  exclusive file.
- `test_forged_record_is_recorded_as_contradicted_state` became
  `..._as_execution_uncertain`, and the prelude-gate and forged-record tests
  now expect exit 4. After "go" there is no "never started" outcome.
- The CLI tests inject a synthetic settings loader. The production-roots
  tests became settings-root tests.
- Allowlist ownership no longer trusts the data account (round 3). The test
  now uses the running account's real groups instead of host account names.

## 7. Residual risks and unverified assumptions

- **The agent account is not contained, and identity checks can be faked.**
  The sandbox contains the job. A same-account host process can ptrace the
  sandbox, forge pipe bytes (including the start signal) or hold the record
  pipe open. A held pipe ends as execution uncertain; a fully forged start
  signal cannot be detected. A caller who controls its own mount and user
  namespace can fake `/proc`, file ownership and the identity checks of
  either tool. The guarantees are therefore procedural: the owner's own
  export, the owner's own run from the administrator account, and the
  owner's own hash comparison.
- **The settings file is trusted on ownership alone.** Root ownership and
  closed parent directories are checked, but its contents are the owner's
  responsibility. The owner must validate that the identities and paths
  reflect the host, and must compare the settings digests recorded by the
  sandbox and by the audit. It does not exist on this host yet, so neither
  tool has run with a real settings file.
- **Start evidence has one unclosable window.** A signal that lands between
  the prelude's `X` and the `execvp` call is indistinguishable from a started
  job that was killed by that signal.
- **Stop confirmation relies on the process group.** `bwrap`'s sandbox PID 1
  stays in the group, and its death ends the sandbox's PID namespace. A
  process that escaped the namespace would not be covered.
- **A hard crash of the parent leaves only a `launched` record.** The ledger
  rule above covers it: a consumed look, no automatic retry.
- **Data channels into the sandbox:**
  - the venv and package are writable by the agent account;
  - job files can embed up to 4 MiB;
  - the output directory stays host-writable during a run, and the job can
    write anything into it.

  The fixed-schema runner, which would limit outputs, is not built.
- **No seccomp and no resource limits.** A kernel exploit could escape the
  namespaces.
- **Host path names are visible inside the sandbox** through `/proc`
  (mount roots and the job log names). The data behind them is not.
- **What the audit cannot see:**
  - processes without the agent identity;
  - reads outside the watched raw folder (copies, other licensed folders,
    extracts) unless named in a path record or an argument;
  - fetches through an allowlisted destination;
  - network use without `connect`;
  - fetch tools under other names (the dynamic loader, busybox, a renamed
    copy): only their connects show;
  - lost events;
  - whether the rules were loaded when the window began.
- **The caller chooses the window.** Findings in the supplied export block
  even outside the window. An export that omits a period is caught only by
  the coverage checks.
- **Nothing binds a summary to the owner's export** beyond the recorded input
  hash.
- **The audit reader has only been validated on hand-written fixtures.** It
  has never been run on a real export from this host.
- **Possible false indeterminates and false findings:**
  - a quiet host can fail the gap check;
  - private destinations are findings by default;
  - getaddrinfo route probes and the sandbox's own documentation-address
    connects must be allowlisted;
  - globs can over-match.
- **Executable basenames** remain a small agent-controlled channel into the
  summary.

## 8. Public-repo hygiene

Audit exports, real allowlists, settings files, summaries and records are
private. Keep them out of the repository. Every path in the tests, in this
document and in the example settings file is synthetic.
