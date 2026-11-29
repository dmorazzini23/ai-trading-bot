"""Decision-loop watchdog behaviour over time, with an injected clock.

``test_decision_loop_watchdog`` checks single evaluations. These tests drive the
watchdog's own check loop (``_run``) the way the daemon thread does, check after
check, on a fake clock and a fake stop event, so nothing sleeps and nothing real
is sent: the alert sender is replaced by a recorder.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from ai_trading.monitoring import decision_loop_watchdog as watchdog

THRESHOLD = watchdog.DECISION_LOOP_STALL_THRESHOLD_SECONDS
REPEAT = watchdog.DECISION_LOOP_STALL_REPEAT_SECONDS
CHECK = 30.0
# Wednesday 2026-11-25: regular session 14:30-21:00 UTC (EST).
OPEN = datetime(2026, 11, 25, 14, 30, tzinfo=UTC)
MIDDAY = datetime(2026, 11, 25, 16, 0, tzinfo=UTC)
CLOSE = datetime(2026, 11, 25, 21, 0, tzinfo=UTC)


class _Clock:
    """Wall and monotonic clock that only moves when the test moves it."""

    def __init__(self, start: datetime) -> None:
        self.now = start
        self.mono = 1_000_000.0

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)
        self.mono += seconds

    def jump_wall(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock(MIDDAY)

    class _FakeDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return fake.now if tz is None else fake.now.astimezone(tz)

    monkeypatch.setattr(watchdog, "datetime", _FakeDatetime)
    monkeypatch.setattr(watchdog, "time", SimpleNamespace(monotonic=lambda: fake.mono))
    return fake


@pytest.fixture(autouse=True)
def _fresh_watchdog():
    watchdog._reset_decision_loop_watchdog_for_tests()
    yield
    watchdog._reset_decision_loop_watchdog_for_tests()


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replaces the alert sender: nothing is logged to the alert poller or sent."""

    calls: list[dict[str, Any]] = []

    def _record(event: str, **kwargs: Any) -> None:
        calls.append({"event": event, **kwargs})

    monkeypatch.setattr(watchdog, "emit_runtime_alert", _record)
    return calls


@pytest.fixture
def warnings_logged(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    records: list[tuple[str, dict[str, Any]]] = []

    def _spy(msg: str, *_args: Any, **kwargs: Any) -> None:
        records.append((msg, dict(kwargs.get("extra") or {})))

    monkeypatch.setattr(watchdog.logger, "warning", _spy)
    return records


class _Ticks:
    """A stop event that grants ``count`` checks, each ``CHECK`` seconds apart.

    ``on_tick(index)`` runs after the clock moved and before the check, as the
    scheduler loop would between two checks. Nothing waits for real time.
    """

    def __init__(
        self,
        clock: _Clock,
        count: int,
        on_tick: Callable[[int], None] | None = None,
    ) -> None:
        self._clock = clock
        self._left = count
        self._on_tick = on_tick
        self.index = 0
        self.waits: list[float] = []

    def wait(self, timeout: float) -> bool:
        self.waits.append(timeout)
        if self._left <= 0:
            return True
        self._left -= 1
        self.index += 1
        self._clock.advance(timeout)
        if self._on_tick is not None:
            self._on_tick(self.index)
        return False


def _run(clock: _Clock, count: int, on_tick: Callable[[int], None] | None = None) -> _Ticks:
    ticks = _Ticks(clock, count, on_tick)
    watchdog._WATCHDOG._run(ticks, CHECK)  # type: ignore[arg-type]
    return ticks


def _arm(clock: _Clock, *, loop_interval_seconds: float | None = None) -> None:
    watchdog._WATCHDOG.arm(mono=clock.mono, loop_interval_seconds=loop_interval_seconds)


def _progress(clock: _Clock, cycle_index: int) -> None:
    watchdog.note_decision_loop_progress(cycle_index=cycle_index, now=clock.now, mono=clock.mono)


def _alert_times(sent: list[dict[str, Any]]) -> list[float]:
    return [call["details"]["seconds_since_progress"] for call in sent]


# --- alert cadence -------------------------------------------------------------


def test_a_stalled_loop_alerts_once_per_repeat_window_not_once_per_check(
    clock: _Clock, sent: list[dict[str, Any]]
) -> None:
    _arm(clock)
    _progress(clock, 5)

    # 30-second checks until the first alert, then the rest of one repeat window.
    first_alert_check = int(THRESHOLD // CHECK) + 1
    _run(clock, first_alert_check - 1)
    assert sent == []
    _run(clock, 1)
    assert [call["details"]["alert_number"] for call in sent] == [1]
    _run(clock, int(REPEAT // CHECK) - 1)
    assert len(sent) == 1  # 59 further checks, still one alert

    _run(clock, 1)
    assert [call["details"]["alert_number"] for call in sent] == [1, 2]
    assert all(call["event"] == "ALERT_DECISION_LOOP_STALLED" for call in sent)
    assert all(call["severity"] == "error" for call in sent)
    assert all(call["details"]["last_cycle_index"] == 5 for call in sent)


def test_cycles_just_under_the_threshold_never_alert_through_a_session(
    clock: _Clock, sent: list[dict[str, Any]]
) -> None:
    _arm(clock)
    _progress(clock, 0)
    cycle_seconds = THRESHOLD - 20.0
    done = {"at": clock.mono, "n": 0}

    def _loop(_tick: int) -> None:
        if clock.mono - done["at"] >= cycle_seconds:
            done["at"] = clock.mono
            done["n"] += 1
            _progress(clock, done["n"])

    # Three hours of 880-second cycles in 30-second checks (the slowest healthy loop).
    ticks = _run(clock, int(3 * 3600 // CHECK), _loop)

    assert done["n"] >= 10
    assert sent == []
    assert watchdog.get_decision_loop_snapshot(mono=clock.mono)["stalled"] is False
    assert set(ticks.waits[:-1]) == {CHECK}


def test_one_cycle_longer_than_the_threshold_alerts_once_then_recovers_once(
    clock: _Clock, sent: list[dict[str, Any]], warnings_logged: list[tuple[str, dict[str, Any]]]
) -> None:
    _arm(clock)
    _progress(clock, 1)
    long_cycle_checks = int((THRESHOLD + 100) // CHECK)

    def _finish(tick: int) -> None:
        if tick == long_cycle_checks:
            _progress(clock, 2)

    _run(clock, long_cycle_checks + 20, _finish)

    assert len(sent) == 1
    recovered = [extra for msg, extra in warnings_logged if msg == "DECISION_LOOP_RECOVERED"]
    assert len(recovered) == 1
    assert recovered[0]["alerts_sent"] == 1
    snapshot = watchdog.get_decision_loop_snapshot(mono=clock.mono)
    assert (snapshot["stalled"], snapshot["alerts_sent"]) == (False, 0)


def test_a_second_stall_soon_after_recovery_alerts_without_waiting_out_the_repeat_window(
    clock: _Clock, sent: list[dict[str, Any]]
) -> None:
    _arm(clock)
    _progress(clock, 1)
    _run(clock, int(THRESHOLD // CHECK) + 1)
    assert len(sent) == 1
    first_alert_mono = clock.mono

    # The loop resumes and cycles healthily for five minutes, then stalls again.
    _progress(clock, 2)
    _run(clock, 1)
    for cycle in range(3, 6):
        _run(clock, 3)
        _progress(clock, cycle)
    last_progress_mono = clock.mono
    _run(clock, int(THRESHOLD // CHECK) + 1)

    # Well inside the 30-minute repeat window of the first stall's alert.
    assert clock.mono - first_alert_mono < REPEAT
    assert [call["details"]["alert_number"] for call in sent] == [1, 1]
    assert sent[1]["details"]["last_cycle_index"] == 5
    assert sent[1]["details"]["seconds_since_progress"] == pytest.approx(
        clock.mono - last_progress_mono, abs=CHECK
    )


# --- the checking thread survives failures --------------------------------------


def test_alert_sender_failure_is_logged_and_the_check_loop_keeps_running(
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
    warnings_logged: list[tuple[str, dict[str, Any]]],
) -> None:
    attempts: list[float] = []

    def _broken_sender(_event: str, **_kwargs: Any) -> None:
        attempts.append(clock.mono)
        raise RuntimeError("alert sender down")

    monkeypatch.setattr(watchdog, "emit_runtime_alert", _broken_sender)
    _arm(clock)
    _progress(clock, 1)

    ticks = _run(clock, int(THRESHOLD // CHECK) + 20)

    # Every granted check ran; the loop only stopped when the event was set.
    assert ticks.index == int(THRESHOLD // CHECK) + 20
    assert attempts
    failures = [extra for msg, extra in warnings_logged if msg == "DECISION_LOOP_WATCHDOG_CHECK_FAILED"]
    assert failures
    assert failures[0] == {"error": "alert sender down", "error_type": "RuntimeError"}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "defect: evaluate() records the alert as sent (_last_alert_mono, _alerts_sent) before "
        "emit_runtime_alert runs, so a failed send is not retried until the next repeat window"
    ),
)
def test_alert_that_failed_to_send_is_retried_on_the_next_check(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    attempts: list[float] = []

    def _flaky_sender(_event: str, **_kwargs: Any) -> None:
        attempts.append(clock.mono)
        if len(attempts) == 1:
            raise RuntimeError("alert sender down")

    monkeypatch.setattr(watchdog, "emit_runtime_alert", _flaky_sender)
    _arm(clock)
    _progress(clock, 1)

    _run(clock, int(THRESHOLD // CHECK) + 5)

    # The operator must hear about the stall within a few checks, not 30 minutes on.
    assert len(attempts) >= 2


class _UnlistedFailure(Exception):
    """An exception outside AI_TRADING_FALLBACK_EXCEPTIONS (for example a client library's own)."""


@pytest.mark.xfail(
    strict=True,
    reason=(
        "defect: _run only catches AI_TRADING_FALLBACK_EXCEPTIONS, so any other Exception "
        "(an alert-sender or calendar library error) ends the thread; stall alerts stop silently"
    ),
)
def test_check_loop_survives_an_exception_outside_the_fallback_family(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    calls = {"n": 0}

    def _evaluate(**_kwargs: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _UnlistedFailure("library error")

    monkeypatch.setattr(watchdog._WATCHDOG, "evaluate", _evaluate)

    ticks = _run(clock, 3)

    assert ticks.index == 3
    assert calls["n"] == 3


# --- market session edges -------------------------------------------------------


def _alerts_at(clock: _Clock, at: datetime) -> bool:
    """Armed two hours earlier, never progressed: does a check at ``at`` alert?"""

    watchdog._reset_decision_loop_watchdog_for_tests()
    clock.now = at - timedelta(hours=2)
    _arm(clock)
    clock.advance(2 * 3600)
    return watchdog.check_decision_loop_stall(now=clock.now, mono=clock.mono) is not None


@pytest.mark.parametrize(
    ("at", "expected"),
    [
        pytest.param(datetime(2026, 11, 25, 14, 29, 59, tzinfo=UTC), False, id="winter-1s-before-open"),
        pytest.param(datetime(2026, 11, 25, 14, 30, 0, tzinfo=UTC), True, id="winter-open"),
        pytest.param(datetime(2026, 11, 25, 20, 59, 59, tzinfo=UTC), True, id="winter-1s-before-close"),
        pytest.param(datetime(2026, 11, 25, 21, 0, 0, tzinfo=UTC), False, id="winter-close"),
        pytest.param(datetime(2026, 7, 15, 13, 29, 59, tzinfo=UTC), False, id="summer-1s-before-open"),
        pytest.param(datetime(2026, 7, 15, 13, 30, 0, tzinfo=UTC), True, id="summer-open"),
        pytest.param(datetime(2026, 7, 15, 19, 59, 59, tzinfo=UTC), True, id="summer-1s-before-close"),
        pytest.param(datetime(2026, 7, 15, 20, 0, 0, tzinfo=UTC), False, id="summer-close"),
        pytest.param(datetime(2026, 11, 27, 17, 59, 59, tzinfo=UTC), True, id="half-day-1s-before-close"),
        pytest.param(datetime(2026, 11, 27, 18, 0, 0, tzinfo=UTC), False, id="half-day-close"),
    ],
)
def test_session_edges_follow_the_new_york_session_through_dst(
    clock: _Clock, sent: list[dict[str, Any]], at: datetime, expected: bool
) -> None:
    assert _alerts_at(clock, at) is expected
    assert len(sent) == int(expected)


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        pytest.param(datetime(2026, 11, 25, 9, 31, tzinfo=ZoneInfo("America/New_York")), True, id="et-aware-open"),
        pytest.param(datetime(2026, 11, 25, 9, 29, tzinfo=ZoneInfo("America/New_York")), False, id="et-aware-pre-open"),
        pytest.param(datetime(2026, 11, 25, 15, 0), True, id="naive-is-utc-in-session"),
        pytest.param(datetime(2026, 11, 25, 9, 0), False, id="naive-is-utc-before-open"),
    ],
)
def test_timezone_aware_and_naive_checks_are_judged_in_utc_and_new_york(
    clock: _Clock, sent: list[dict[str, Any]], now: datetime, expected: bool
) -> None:
    watchdog._WATCHDOG.arm(mono=clock.mono - 2 * 3600)

    details = watchdog.check_decision_loop_stall(now=now, mono=clock.mono)

    assert (details is not None) is expected
    assert len(sent) == int(expected)


def test_stall_just_before_the_close_alerts_only_when_the_next_session_opens(
    clock: _Clock, sent: list[dict[str, Any]]
) -> None:
    _arm(clock)
    last_cycle = CLOSE - timedelta(minutes=10)
    watchdog.note_decision_loop_progress(cycle_index=9, now=last_cycle, mono=clock.mono)
    start_mono = clock.mono

    def _check_at(at: datetime) -> dict[str, Any] | None:
        return watchdog.check_decision_loop_stall(now=at, mono=start_mono + (at - last_cycle).total_seconds())

    assert _check_at(CLOSE - timedelta(seconds=1)) is None  # 599 s: not yet stalled
    assert _check_at(CLOSE + timedelta(minutes=30)) is None  # stalled, but the market is closed
    assert _check_at(datetime(2026, 11, 26, 15, 0, tzinfo=UTC)) is None  # Thanksgiving
    assert sent == []
    # Black Friday opens 14:30 UTC; the session cache must roll to the new day.
    details = _check_at(datetime(2026, 11, 27, 14, 31, tzinfo=UTC))

    assert details is not None
    assert details["last_cycle_index"] == 9
    assert details["seconds_since_progress"] > 24 * 3600
    assert len(sent) == 1


def test_recovery_is_logged_when_the_loop_resumes_after_the_close(
    clock: _Clock, sent: list[dict[str, Any]], warnings_logged: list[tuple[str, dict[str, Any]]]
) -> None:
    _arm(clock)
    _progress(clock, 1)
    _run(clock, int(THRESHOLD // CHECK) + 1)
    assert len(sent) == 1

    clock.now = CLOSE + timedelta(minutes=30)
    clock.advance(5 * 3600)
    _progress(clock, 2)
    _run(clock, 2)

    assert len(sent) == 1
    assert [msg for msg, _ in warnings_logged].count("DECISION_LOOP_RECOVERED") == 1
    assert watchdog.get_decision_loop_snapshot(mono=clock.mono)["stalled"] is False


def test_a_wall_clock_jump_during_a_stall_does_not_move_the_alert_timing(
    clock: _Clock, sent: list[dict[str, Any]]
) -> None:
    _arm(clock)
    _progress(clock, 1)
    _run(clock, 10)
    clock.jump_wall(-3 * 3600)  # NTP step back, out of the session
    _run(clock, 5)
    assert sent == []  # 450 s on the monotonic clock, and the wall clock says closed
    clock.jump_wall(3 * 3600)
    _run(clock, int(THRESHOLD // CHECK) - 14)

    assert len(sent) == 1
    assert sent[0]["details"]["seconds_since_progress"] == pytest.approx(THRESHOLD + CHECK)


def test_a_monotonic_reading_before_the_last_progress_is_not_a_stall(
    clock: _Clock, sent: list[dict[str, Any]]
) -> None:
    _arm(clock)
    _progress(clock, 1)

    assert watchdog.check_decision_loop_stall(now=clock.now, mono=clock.mono - 5.0) is None
    assert sent == []


# --- restart during market hours ------------------------------------------------


def test_restart_in_the_session_starts_a_fresh_baseline_and_never_reports_recovery(
    clock: _Clock, sent: list[dict[str, Any]], warnings_logged: list[tuple[str, dict[str, Any]]]
) -> None:
    first = watchdog.start_decision_loop_watchdog(check_seconds=3600.0, loop_interval_seconds=85.0)
    _progress(clock, 40)
    clock.advance(THRESHOLD + 1)
    assert watchdog.check_decision_loop_stall(now=clock.now, mono=clock.mono) is not None
    assert watchdog.get_decision_loop_snapshot(mono=clock.mono)["stalled"] is True

    # Operator restarts the service mid-session: stop, then a new process arms.
    watchdog.stop_decision_loop_watchdog()
    first.join(timeout=2.0)
    assert not first.is_alive()
    assert watchdog.check_decision_loop_stall(now=clock.now, mono=clock.mono + 10 * THRESHOLD) is None
    clock.advance(30.0)
    second = watchdog.start_decision_loop_watchdog(check_seconds=3600.0, loop_interval_seconds=85.0)
    try:
        assert second is not first
        snapshot = watchdog.get_decision_loop_snapshot(mono=clock.mono)
        assert (snapshot["monitored"], snapshot["stalled"], snapshot["alerts_sent"]) == (True, False, 0)
        assert snapshot["last_cycle_index"] == 40  # old note survives but is no baseline

        # The first cycle after the restart takes ten minutes: not a stall.
        clock.advance(600.0)
        assert watchdog.check_decision_loop_stall(now=clock.now, mono=clock.mono) is None
        assert len(sent) == 1

        # Its progress, then a long healthy run: no recovery line, no alert.
        _progress(clock, 1)
        clock.advance(95.0)
        assert watchdog.check_decision_loop_stall(now=clock.now, mono=clock.mono) is None
        assert len(sent) == 1
        assert "DECISION_LOOP_RECOVERED" not in [msg for msg, _ in warnings_logged]
    finally:
        watchdog.stop_decision_loop_watchdog()
        second.join(timeout=2.0)


def test_restart_whose_first_cycle_never_completes_alerts_from_the_restart_not_the_old_progress(
    clock: _Clock, sent: list[dict[str, Any]]
) -> None:
    _progress(clock, 40)  # a previous run's progress, before this process armed
    clock.advance(3 * 3600 - 7200)  # still inside the session
    thread = watchdog.start_decision_loop_watchdog(check_seconds=3600.0)
    try:
        clock.advance(THRESHOLD - 1.0)
        assert watchdog.check_decision_loop_stall(now=clock.now, mono=clock.mono) is None
        clock.advance(2.0)
        details = watchdog.check_decision_loop_stall(now=clock.now, mono=clock.mono)

        assert details is not None
        assert details["reason"] == "no_cycle_since_start"
        assert details["seconds_since_progress"] == pytest.approx(THRESHOLD + 1.0)
        assert details["last_progress_ts"] is None
    finally:
        watchdog.stop_decision_loop_watchdog()
        thread.join(timeout=2.0)


def test_stopped_watchdog_neither_alerts_nor_reports_stalled(
    clock: _Clock, sent: list[dict[str, Any]]
) -> None:
    _arm(clock)
    _progress(clock, 1)
    _run(clock, int(THRESHOLD // CHECK) + 1)
    assert len(sent) == 1

    watchdog.stop_decision_loop_watchdog()
    _run(clock, int(REPEAT // CHECK) + 5)

    assert len(sent) == 1
    snapshot = watchdog.get_decision_loop_snapshot(mono=clock.mono)
    assert (snapshot["armed"], snapshot["stalled"], snapshot["monitored"]) == (False, False, False)
