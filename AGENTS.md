# AGENTS: Operating Contract & Playbook

**Last updated:** 2026-12-13
**Runtime targets:** Ubuntu 24.04 • Python 3.12.3 • zoneinfo-only • API on :9001 • health on shared `:9001` or standalone `HEALTHCHECK_PORT` (default :8081)

This document is the authoritative playbook for Codex-style editing in this repository. If reality drifts, update this file immediately.

---

## 1. Runtime Invariants
- **Python:** 3.12 (`requires-python=">=3.12,<3.13"`). Target `cp312` wheels only.
- **Timezones:** Use stdlib **zoneinfo** exclusively; `pytz` is forbidden.
- **Service topology:**
  - Flask **API on :9001** (0.0.0.0:9001).
  - The main API serves `/health`, `/healthz`, and `/metrics` on `API_PORT`.
  - A standalone health app may be launched with `RUN_HEALTHCHECK=1 ./venv/bin/python -m ai_trading.app` on `HEALTHCHECK_PORT` (default 8081).
  - In the main runtime, if `HEALTHCHECK_PORT == API_PORT`, the API serves health endpoints on the shared port; otherwise an auxiliary health thread/process may bind `HEALTHCHECK_PORT`.
  - During startup validation, `RUN_HEALTHCHECK=1` requires `HEALTHCHECK_PORT != API_PORT`.
  - Health routes must be registered through the shared canonical helpers; do not add bespoke per-entrypoint health implementations.
- **Configuration access:** via `ai_trading.config.management` only (`get_env`, `reload_env`, `SEED`). No ad-hoc `os.environ` walks in runtime code.
- **SDK policy:**
  - Runtime: **`alpaca-py` 0.42.1**.
  - Avoid `alpaca-trade-api` in runtime paths.
- **Logging:** Structured logger only; no raw `print` in runtime or tests unless asserting stdout.
- **Shims:** **No shims.** Fix root causes directly; do not add compatibility layers or wrapper modules.
- **Compatibility entrypoints:** Existing legacy entrypoints may remain only when
  they are tested or documented operator surfaces. They must stay thin,
  import-only/CLI-only delegations to canonical `ai_trading.*` modules and must
  not gain business logic.

---

## 2. Editing Contract (Codex Editing Contract)
- Use one agent by default. Delegate only when independent work justifies the
  additional context and execution; do not automatically invoke swarm skills.
- Keep each task focused on its requested outcome. Read relevant files and
  current evidence; avoid rereading archival reports or entire logs.
- Save lengthy command output to an artifact and return the relevant excerpt.
  Reuse successful checks until code changes or new evidence require rerunning.
- Leave a concise handoff for long tasks: current state, changed files, checks,
  blockers, and the next action. Follow the validation requirements below.
- Codex efficiency defaults and task restart guidance are documented in
  `docs/CODEX_EFFICIENCY.md`.
- Start continuations with `docs/CODEX_HANDOFF.md`; verify only facts needed for
  the current task. Update that short handoff at meaningful milestones.
- Default tool output to 1,500 tokens; extract JSON fields or bounded log excerpts.
  Save full output to artifacts. Increase the limit only for a specific need.
- For running jobs, prefer 20-30 second completion waits. Do not repeatedly poll
  with one-second waits; inspect logs only on new output, failure, or a milestone.
- Reuse successful validation for unchanged code. Record command, scope, result,
  and changed paths in the handoff; run additional checks for subsequent changes.
- Keep the accepted scope bounded. A status/next-step question does not authorize
  a new experiment. Recommend a fresh task at milestones; do not create one
  without the user's explicit request.
- All edits must use **`apply_patch`**.
- Keep diffs surgical; touch only what is necessary and preserve context.
- Do not introduce new shims, compatibility facades, or bulk rewrites.
- Respect existing module boundaries; no large refactors unless explicitly requested.
- Honor runtime invariants (SDK choice, ports, zoneinfo, logging).
- Ensure new imports do not execute work at import time.

---

## 3. Documentation Authority
- Current runtime authority lives in:
  - `AGENTS.md`
  - `README.md`
  - `ARCHITECTURE.md`
  - `API_DOCUMENTATION.md`
  - `DEPLOYING.md`
  - `docs/DEPLOYING.md`
  - `docs/OPERATIONS.md`
- Root-level `*_SUMMARY.md`, `*_FIX_*`, `*_REPORT.md`, `*_REMOVAL_*`, and similar implementation-snapshot documents are archival unless explicitly refreshed. Do not treat them as the sole source of truth for ports, env vars, entrypoints, or deployment behavior.

## 4. Validation Requirements
Agents must run and report validation when changing runtime or library code.
The default post-patch command is:

- `bash scripts/agent_validate_changed.sh`

This script runs changed-file lint/type/compile checks, maps changed files to
likely regression tests, scans for forbidden runtime patterns, and performs
runtime smoke checks for runtime/ops surfaces.

During market hours, use targeted tests plus live runtime validation unless a
broad test run is explicitly approved. Use:

- `bash scripts/agent_validate_changed.sh --market-hours`

For explicit full validation outside market hours, use:

- `bash scripts/agent_validate_changed.sh --full`

For explicit full validation during market hours, use only after the user
approves broad validation:

- `bash scripts/agent_validate_changed.sh --full --market-hours --force-broad`

Docs-only changes may run:

- `bash scripts/agent_validate_changed.sh --docs-only`

Full validation remains:
- `./venv/bin/pytest -q`
- `./venv/bin/ruff check`
- `./venv/bin/mypy`
- `bash scripts/typecheck_strict.sh`
- `./venv/bin/python -m py_compile $(git ls-files '*.py')`

Always add or update unit tests when fixing bugs or adding behavior.
If a regression test is impossible or inappropriate, explain why in the final
answer. Runtime changes require a health smoke check. Alerting/ops changes
require a non-sending incident snapshot check. Trading decision changes require
targeted replay/backtest or a clear reason they were deferred.

---

## 5. PR Deliverables
Every agent-authored PR must include:
- **WORKLOG** — summary of intent, root cause, and scope.
- **PATCHSET** — list of `apply_patch` diffs (no file dumps or editors).
- **REGRESSION COVERAGE** — tests added or updated, or why none were appropriate.
- **VALIDATION** — commands executed (`bash scripts/agent_validate_changed.sh`, targeted checks, or full validation) with outcomes.
- **RUNTIME CHECK** — health/alert/replay smoke checks for runtime-sensitive changes, or why skipped.
- **RISK & ROLLBACK** — risk assessment and how to revert.

Agent final responses for code changes should include:
- **Changed** — files or behavior changed.
- **Regression Coverage** — tests added or updated.
- **Validation** — commands run and outcomes.
- **Runtime Check** — live or non-sending smoke checks when relevant.
- **Residual Risk** — remaining risk, skipped checks, or follow-up validation.

---

## 6. Greppable Anchors
Use these stable strings to anchor surgical edits:
- `IMPORT_PREFLIGHT_OK`
- `HEALTHCHECK_PORT_CONFLICT`
- `TRADING_PARAMS_VALIDATED`
- `ExecutionEngine initialized`

---

## 7. Operational Notes
- The checked-in `packaging/systemd/ai-trading.service` currently exposes `/healthz` on `:9001` because it sets `HEALTHCHECK_PORT=9001`.
- Packaged systemd services sync `/home/aiuser/ai-trading-bot/.env` to
  `/run/ai-trading-bot/ai-trading-runtime.env` on service start. Do not add a
  second packaged source of truth under `/etc/ai-trading-bot`; after unit
  deployment, editing `.env` plus restarting the service refreshes runtime env.
- Project-scoped Codex Marketplace guardrails live under `.codex/` and
  `.agents/`; see `docs/CODEX_MARKETPLACE_GUARDRAILS.md`. Keep secret scanning,
  dangerous-command blocking, AGENTS.md loading, command logging, and change
  logging enabled. Do not install auto-git-add, smart-commit, auto-push,
  auto-format, broad auto-test, deployment, or Slack notification hooks in this
  repository.
- Validate the surface that matches the deployment mode:
  - packaged main service: `curl -sS http://127.0.0.1:9001/healthz`
  - standalone health app: `curl -sS http://127.0.0.1:${HEALTHCHECK_PORT}/healthz`
- During market hours, do not run broad `./venv/bin/pytest -q` unless explicitly
  approved. Prefer live runtime validation for runtime changes:
  `systemctl status ai-trading.service`,
  `curl -sS http://127.0.0.1:9001/healthz`, and
  `journalctl -u ai-trading.service`.
- **Repo ownership:** this checkout is owned by `aiuser`. Do not run repo-local
  development commands with `sudo` because they create root-owned source files,
  caches, test artifacts, venv packages, and model directories that later break
  tests and editing. Use the repo venv as `aiuser`, for example
  `./venv/bin/python`, `./venv/bin/pytest`, `./venv/bin/ruff`, and
  `./venv/bin/mypy`. `sudo` is acceptable for system-level service control that
  does not write into the checkout, such as
  `sudo systemctl restart ai-trading.service` and
  `sudo systemctl status ai-trading.service --no-pager`. Read the service
  journal without `sudo` (`journalctl -u ai-trading.service --no-pager`);
  `aiuser` can read it directly, and `sudo journalctl` is not permitted.
- Health endpoints must degrade gracefully (never raise uncaught exceptions); log structured diagnostics.
- Keep health response construction and route registration on the shared canonical path; entrypoints may adapt payload context but must not fork health semantics.
- Respect fail-fast configuration: missing required env vars should raise immediately with actionable errors.

---

## 8. Anti-Patterns to Avoid

- The research reset that began September 8, 2026 no longer pauses new work
  (early review of November 14, 2026:
  `docs/RESEARCH_RESET_REVIEW_20261114.md`). Follow `config/research_reset.json`,
  `docs/RESEARCH_RESET.md` and the research-process amendment
  `docs/RESEARCH_PROCESS_AMENDMENT_20261212.md`. Allowed: building portfolio
  manager mode per `docs/PORTFOLIO_MANAGER_MODE_PROPOSAL_20261025.md` (offline,
  then paper), and new strategy research under one pre-registered contract per
  hypothesis, with an idea card passing Gate 2 before a contract is drafted,
  the sampling-support audit passing before a trial is claimed and the owner's
  word for each claim. Published ideas get one full-sample test against
  characteristic-matched stocks. While the exploration track is not active, an
  original (unpublished) idea follows the same path, with no exploration. At
  most four confirmation tests a calendar year. A passing idea gets its one
  holdout check only on the owner's word, then one out-of-time check at a date
  fixed in its contract; nothing is computed from out-of-time data before that
  date. Stock-level research is reviewed on 2027-12-31 or after six
  confirmation tests, whichever is first.
  Still forbidden: unregistered searches (the exploration track is approved in
  principle but not active); scheduled or automatic training (keep
  `enabled: true` in the policy file, which is what blocks it); scheduled
  research jobs beyond the three reset steps; retraining the day-sleeve model
  (its runtime serving was removed on November 24, 2026, and the legacy
  startup model load on November 25, 2026); scoring the September 9–December 8
  holdout; reusing consumed campaign budgets; any change to the real-money gate.
- Reintroducing shims, optional import helpers, or dynamic SDK swaps.
- Adding behavior to legacy compatibility entrypoints instead of the canonical
  package module.
- Adding new direct `os.getenv` / `os.environ` runtime access outside `ai_trading.config.management`, except for tightly justified non-runtime validation code.
- Adding raw `print` statements or silent exception handling.
- Migrating runtime off pinned `alpaca-py` without explicit approval.
- Conflating API and health ports, or assuming shared-port deployment without checking `HEALTHCHECK_PORT`.
- Running `sudo pytest`, `sudo python`, `sudo pip`, `sudo git`, or other
  repo-local write commands from `/home/aiuser/ai-trading-bot`.
