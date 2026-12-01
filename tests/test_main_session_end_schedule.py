"""Final-stretch loop schedule against the end-of-day exit's timing (fake clock).

The end-of-day exit runs in the trading run's finalizer, a cycle's duration
after the cycle start, so these tests model each cycle's exit CALL as
start + duration and apply the exit's rules to it: the 300 s window, the 60 s
attempt throttle, ``window_ending`` under 120 s left, and calls at or after the
close doing no attempt. Durations come from the journal (Nov 9-27, 2026):
start to finalizer min 5.85 s, median 8.8 s, p90 13.4 s, p99 26.6 s, max 54.7 s.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

import ai_trading.core.bot_engine as be
from ai_trading import main
from ai_trading.core import execution_flow

NY = ZoneInfo("America/New_York")
G = main._bar_aligned_min_spacing_seconds()
OFFSET = main._BAR_ALIGNED_WAKE_OFFSET_SECONDS
LEAD_S = 300.0  # AI_TRADING_EOD_FLATTEN_LEAD_SECONDS default and deployed value
THROTTLE_S = execution_flow._EOD_FLATTEN_ATTEMPT_SECONDS
FINAL_WINDOW_S = 2 * THROTTLE_S  # exit_all_positions: window_ending
MIN_CALL_S, P99_CALL_S, MAX_CALL_S = 5.85, 26.6, 54.7
LIGHT = (5.85, 8.8, 13.4, 26.6, 6.7, 9.0, 11.2)
PRELUDE = (0.25, 1.06, 6.1, 0.3)
CYCLE_TAIL_S = 0.2  # finalizer call to the loop's sleep decision


def _close(day: int) -> datetime:
    close = main._loop_session_close_utc(datetime(2026, 11, day, 12, tzinfo=NY))
    assert close is not None
    return close


def test_schedule_constants_fit_the_end_of_day_exit(monkeypatch) -> None:
    t1, t2, t3 = main._SESSION_END_START_LEADS_SECONDS
    window_open_start = LEAD_S - OFFSET  # the last bar-aligned cycle
    assert THROTTLE_S == 60.0
    # Gaps between starts keep the 60 s run guard (G) ...
    assert min(window_open_start - t1, t1 - t2, t2 - t3) >= G
    # ... and the exit calls 60 s apart for cycles up to the p99 duration.
    assert min(window_open_start - t1, t1 - t2, t2 - t3) - (P99_CALL_S - MIN_CALL_S) >= THROTTLE_S
    # The 124 s start's call is inside the final window even for the fastest cycle.
    assert t2 - MIN_CALL_S < FINAL_WINDOW_S
    # The 32 s start's call comes before the close up to the p99 duration.
    assert t3 > P99_CALL_S
    assert main._SESSION_END_LAST_START_LEAD_SECONDS < t3
    # A start 55 s after the sleep decision puts its call 60 s after the previous one.
    assert main._SESSION_END_ATTEMPT_GAP_SECONDS + math.floor(MIN_CALL_S) >= THROTTLE_S
    # At most four starts in the window: within the exit's numbered retries.
    assert 1 + len(main._SESSION_END_START_LEADS_SECONDS) <= math.ceil(LEAD_S / THROTTLE_S)
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_LEAD_SECONDS", str(int(LEAD_S)))
    close = _close(24)
    allowed, _ctx = execution_flow._should_trigger_eod_flatten(  # noqa: SLF001
        (close - timedelta(seconds=window_open_start)).astimezone(NY)
    )
    assert allowed is True


def _session_end(
    interval_s: int,
    close: datetime,
    duration_at: Callable[[int, int], float],
    *,
    aligned: bool,
    phase_s: float = 17.0,
) -> dict:
    """Simulate the last 30 minutes; return starts, runs and end-of-day attempts."""

    start = close - timedelta(seconds=1800 - phase_s)
    starts: list[datetime] = []
    stretch_starts: list[datetime] = []
    runs: list[datetime] = []
    attempts: list[datetime] = []
    durations: dict[datetime, float] = {}
    index = 0
    while start < close:
        in_stretch = start >= close - timedelta(seconds=LEAD_S)
        if in_stretch:
            stretch_starts.append(start)
        c = duration_at(index, len(stretch_starts) - 1 if in_stretch else -1)
        durations[start] = c
        starts.append(start)
        prelude = start + timedelta(seconds=PRELUDE[index % len(PRELUDE)])
        assert not runs or (prelude - runs[-1]).total_seconds() >= float(be.RUN_INTERVAL_SECONDS), start
        runs.append(prelude)
        call = start + timedelta(seconds=c)
        if close - timedelta(seconds=LEAD_S) <= call < close and (
            not attempts or (call - attempts[-1]).total_seconds() >= THROTTLE_S
        ):
            attempts.append(call)
        end = call + timedelta(seconds=CYCLE_TAIL_S)
        if aligned:
            sleep_s, _reason = main._bar_aligned_sleep_seconds(
                interval_s,
                now=end,
                cycle_started_at=start,
                min_spacing_s=G,
                session_close=close,
            )
        else:
            sleep_s = float(interval_s)
        start = end + timedelta(seconds=sleep_s)
        index += 1
    window_ending = [a for a in attempts if (close - a).total_seconds() < FINAL_WINDOW_S]
    return {
        "starts": starts,
        "stretch": stretch_starts,
        "attempts": attempts,
        "window_ending": window_ending,
        "durations": durations,
    }


def _light(index: int, _stretch_index: int) -> float:
    return LIGHT[index % len(LIGHT)]


def _heavy(position: int) -> Callable[[int, int], float]:
    def _duration(index: int, stretch_index: int) -> float:
        return MAX_CALL_S if stretch_index == position else LIGHT[index % len(LIGHT)]

    return _duration


MIXES = {"light": _light, **{f"heavy{k}": _heavy(k) for k in range(4)}}


@pytest.mark.parametrize("day", [24, 27])
@pytest.mark.parametrize("mix", sorted(MIXES))
def test_end_of_day_calls_for_every_autotune_interval(day: int, mix: str) -> None:
    close = _close(day)
    duration_at = MIXES[mix]
    for interval_s in range(85, 181, 5):
        new = _session_end(interval_s, close, duration_at, aligned=True)
        label = (day, mix, interval_s)
        # (i) the window-open cycle (close - 297 s) makes an attempt.
        first = new["stretch"][0]
        assert abs((close - first).total_seconds() - (LEAD_S - OFFSET)) < 1e-3, label
        assert new["attempts"][0] == first + timedelta(seconds=new["durations"][first]), label
        # (ii) at least one more attempt (60 s throttle applied).
        assert len(new["attempts"]) >= 2, label
        # (iii) an attempt whose CALL is inside the final 120 s, before the close.
        assert new["window_ending"], label
        # (iv) checked inside _session_end: runs >= 60 s apart at the prelude.
        # (v) never fewer window_ending attempts than plain interval sleeps.
        for phase_s in range(0, interval_s, 9):
            today = _session_end(interval_s, close, duration_at, aligned=False, phase_s=phase_s)
            if len(new["window_ending"]) < len(today["window_ending"]):
                # Only when this rule's last start is the 55 s cycle: its call
                # falls after the close, which no start time can avoid without
                # knowing the duration in advance.
                last = new["stretch"][-1]
                assert new["durations"][last] == MAX_CALL_S, (label, phase_s)
                assert (close - last).total_seconds() < MAX_CALL_S, (label, phase_s)


def test_final_stretch_targets_and_delays() -> None:
    close = _close(24)

    def sleep(now_before_close: float, started_before_close: float, interval_s: int = 135):
        now = close - timedelta(seconds=now_before_close)
        sleep_s, reason = main._bar_aligned_sleep_seconds(
            interval_s,
            now=now,
            cycle_started_at=close - timedelta(seconds=started_before_close),
            min_spacing_s=G,
            session_close=close,
        )
        return round((close - (now + timedelta(seconds=sleep_s))).total_seconds(), 3), reason

    # From the window-open cycle: close - 210 s, whatever the interval.
    assert sleep(288, 297, 85) == (210.0, "session_end_target")
    assert sleep(288, 297, 180) == (210.0, "session_end_target")
    # Then 124 s and 32 s.
    assert sleep(201, 210) == (124.0, "session_end_target")
    assert sleep(115, 124) == (32.0, "session_end_target")
    # A long cycle delays the next target to 55 s after the decision (not skipped).
    assert sleep(155, 210) == (100.0, "session_end_target")
    # The old interval rule's 135 s case: no start at 15:59:51 any more.
    assert sleep(23, 32) == (-38.0, "session_end_wait_close")
    # A delayed start later than close - 10 s: wait for the close instead.
    assert sleep(70, 124) == (15.0, "session_end_target")
    assert sleep(64, 124) == (-OFFSET, "session_end_wait_close")
