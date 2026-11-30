"""Open-session loop sleep aligned to five-minute bar closes (fake clock)."""

from __future__ import annotations

import logging
import types
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

import ai_trading.core.bot_engine as be
from ai_trading import main
from ai_trading.core import execution_flow

NY = ZoneInfo("America/New_York")
OFFSET = main._BAR_ALIGNED_WAKE_OFFSET_SECONDS
MIN_SLEEP = main._BAR_ALIGNED_MIN_SLEEP_SECONDS
G = main._bar_aligned_min_spacing_seconds()
BAR_REASONS = {"bar_close", "bar_close_min_spacing", "bar_close_skip_regular"}


def _et(hour: int, minute: int, second: float = 0.0, *, day: int = 24) -> datetime:
    whole = int(second)
    micro = int(round((second - whole) * 1_000_000))
    return datetime(2026, 11, day, hour, minute, whole, micro, tzinfo=NY)


def _gap(a: datetime, b: datetime) -> float:
    return abs((a - b).total_seconds())


def _sleep(interval: float, now: datetime, started: datetime | None = None) -> tuple[float, str]:
    return main._bar_aligned_sleep_seconds(
        interval,
        now=now,
        cycle_started_at=started if started is not None else now - timedelta(seconds=9),
        min_spacing_s=G,
        session_close=main._loop_session_close_utc(now),
    )


def _seconds_into_bar(at: datetime) -> float:
    return (at.minute % 5) * 60 + at.second + at.microsecond / 1e6


def test_constants_and_spacing_follow_the_run_guard() -> None:
    assert OFFSET >= 2.0 + 0.5
    assert 0.0 < MIN_SLEEP < OFFSET
    assert main._DECISION_BAR_SECONDS == 300
    # Derived from the guard itself, so the two cannot drift apart.
    assert G == float(be.RUN_INTERVAL_SECONDS) + main._BAR_ALIGNED_RUN_SPACING_MARGIN_SECONDS
    # Measured prelude clock-read spread after cycle start: 0.25-6.1 s.
    assert main._BAR_ALIGNED_RUN_SPACING_MARGIN_SECONDS > 6.1 - 0.25


def test_mid_bar_sleeps_the_interval_when_the_close_is_far() -> None:
    # 12:01:00 + 85 s = 12:02:25, before 12:05:03 - G.
    assert _sleep(85, _et(12, 1)) == (85.0, "interval")


def test_regular_wake_past_the_close_wakes_at_the_close() -> None:
    sleep_s, reason = _sleep(85, _et(12, 4))
    assert reason == "bar_close"
    assert sleep_s == pytest.approx(63.0)
    assert _gap(_et(12, 4) + timedelta(seconds=sleep_s), _et(12, 5, OFFSET)) < 1e-3


def test_interval_shorter_than_time_to_close_keeps_the_interval() -> None:
    assert _sleep(120, _et(12, 0, 10)) == (120.0, "interval")


def test_regular_wake_just_before_the_close_is_skipped() -> None:
    # 12:03:20 + 85 s = 12:04:45 would start a run 18 s before the 12:05:03 one,
    # which the 60 s guard would then skip: go straight to 12:05:03 instead.
    sleep_s, reason = _sleep(85, _et(12, 3, 20))
    assert reason == "bar_close_skip_regular"
    assert sleep_s == pytest.approx(103.0)
    assert 85.0 < sleep_s < 85.0 + G


def test_close_wake_keeps_min_spacing_from_the_previous_start() -> None:
    # The previous cycle started 33 s before the wake point (after a startup or
    # an error backoff): the close wake waits until start + G.
    started = _et(12, 4, 30)
    sleep_s, reason = _sleep(85, _et(12, 4, 40), started)
    assert reason == "bar_close_min_spacing"
    assert _gap(_et(12, 4, 40) + timedelta(seconds=sleep_s), started + timedelta(seconds=G)) < 1e-3


def test_wake_point_just_after_a_close_is_still_ahead() -> None:
    sleep_s, reason = _sleep(85, _et(12, 5, 1), _et(12, 3, 30))
    assert reason == "bar_close"
    assert sleep_s == pytest.approx(OFFSET - 1.0)


def test_wake_point_passed_targets_the_following_close() -> None:
    assert _sleep(85, _et(12, 5, 10), _et(12, 5, OFFSET)) == (85.0, "interval")


def test_very_near_wake_point_sleeps_the_minimum_not_zero() -> None:
    now = _et(12, 5, OFFSET - 0.2)
    sleep_s, reason = _sleep(85, now, _et(12, 3))
    assert reason == "bar_close"
    assert sleep_s == MIN_SLEEP


def test_interval_below_min_spacing_keeps_the_plain_interval() -> None:
    assert _sleep(20, _et(12, 4, 38)) == (20.0, "interval")
    assert _sleep(5, _et(12, 4, 59)) == (5.0, "interval")


def test_interval_of_a_bar_or_more_makes_every_sleep_a_close_sleep() -> None:
    for interval in (300, 400):
        for second in range(0, 300, 7):
            now = _et(12, 0) + timedelta(seconds=second)
            sleep_s, reason = _sleep(interval, now)
            assert reason in BAR_REASONS - {"bar_close_skip_regular"}
            assert sleep_s <= 300.0
            wake = now + timedelta(seconds=sleep_s)
            if reason == "bar_close" and sleep_s > MIN_SLEEP:
                assert abs(_seconds_into_bar(wake) - OFFSET) < 1e-3


@pytest.mark.parametrize("interval_s", [70, 85, 100, 120, 180, 299, 300, 400])
def test_sweep_spacing_bounds_and_wake_points(interval_s: int) -> None:
    start = _et(12, 0)
    for step in range(0, 300 * 2 * 2):
        now = start + timedelta(seconds=step / 2)
        for since_start in (1.0, 9.0, 40.0, 69.0, 80.0):
            started = now - timedelta(seconds=since_start)
            sleep_s, reason = _sleep(interval_s, now, started)
            wake = now + timedelta(seconds=sleep_s)
            assert sleep_s >= MIN_SLEEP
            # Never closer than G to the previous start: the run guard passes.
            assert (wake - started).total_seconds() >= G - 1e-6, (now, since_start, reason)
            if reason == "bar_close_skip_regular":
                assert interval_s < sleep_s < interval_s + G
            else:
                assert sleep_s <= interval_s
            if reason in {"bar_close", "bar_close_skip_regular"} and sleep_s > MIN_SLEEP:
                assert abs(_seconds_into_bar(wake) - OFFSET) < 1e-3, (now, wake)


def _simulate(interval_s: int, cycle_s: float) -> list[datetime]:
    now = _et(9, 30, 40)
    starts: list[datetime] = []
    while now < _et(16, 0):
        if starts:
            assert (now - starts[-1]).total_seconds() >= float(be.RUN_INTERVAL_SECONDS) + 1.0
            assert (now - starts[-1]).total_seconds() < interval_s + G + cycle_s
        starts.append(now)
        started = now
        now += timedelta(seconds=cycle_s)
        sleep_s, _reason = _sleep(interval_s, now, started)
        now += timedelta(seconds=sleep_s)
    return starts


def _close_delays(starts: list[datetime]) -> list[float]:
    delays = []
    close = _et(9, 40)
    while close < _et(15, 55, 1):
        first = min(s for s in starts if s >= close + timedelta(seconds=2))
        delays.append((first - close).total_seconds())
        close += timedelta(minutes=5)
    return delays


@pytest.mark.parametrize("interval_s", [85, 120, 180])
@pytest.mark.parametrize("cycle_s", [5.0, 9.0, 14.0, 25.0, 55.0, 69.0])
def test_simulated_session_starts_a_cycle_at_every_close(interval_s: int, cycle_s: float) -> None:
    """Spacing (the 60 s guard, on cycle starts) is checked inside ``_simulate``."""

    for delay in _close_delays(_simulate(interval_s, cycle_s)):
        assert delay == pytest.approx(OFFSET, abs=1e-3)


@pytest.mark.parametrize("interval_s", [85, 120, 180])
@pytest.mark.parametrize("cycle_s", [75.0, 95.0, 140.0])
def test_cycles_longer_than_min_spacing_keep_spacing_and_bound_the_delay(
    interval_s: int, cycle_s: float,
) -> None:
    # A regular cycle may then straddle a close; the bar is seen by the next
    # cycle, at most one interval plus one cycle after the close.
    for delay in _close_delays(_simulate(interval_s, cycle_s)):
        assert OFFSET - 1e-3 <= delay <= interval_s + cycle_s + OFFSET + 1e-3


def test_session_end_constants_follow_the_eod_exit() -> None:
    assert main._SESSION_END_FINAL_WINDOW_SECONDS == 2 * execution_flow._EOD_FLATTEN_ATTEMPT_SECONDS
    assert 0.0 < main._SESSION_END_LAST_START_LEAD_SECONDS < main._SESSION_END_FINAL_WINDOW_SECONDS


def test_session_close_comes_from_the_calendar_with_early_closes(monkeypatch) -> None:
    monkeypatch.setattr(main, "_SESSION_CLOSE_CACHE", {})
    assert main._loop_session_close_utc(_et(12, 0)) == _et(16, 0)
    assert main._loop_session_close_utc(_et(12, 0, day=27)) == _et(13, 0, day=27)


def test_unknown_session_close_falls_back_to_the_plain_interval(monkeypatch, caplog) -> None:
    import ai_trading.utils.market_calendar as market_calendar

    def _broken(_day):
        raise ValueError("calendar unavailable")

    monkeypatch.setattr(main, "_SESSION_CLOSE_CACHE", {})
    monkeypatch.setattr(market_calendar, "session_info", _broken)
    caplog.set_level(logging.WARNING, logger=main.logger.name)

    assert main._loop_session_close_utc(_et(12, 4)) is None
    assert main._loop_session_close_utc(_et(12, 4, 30)) is None
    assert [r.msg for r in caplog.records].count("LOOP_SESSION_CLOSE_UNAVAILABLE") == 1
    sleep_s, reason = main._bar_aligned_sleep_seconds(
        85, now=_et(12, 4), cycle_started_at=_et(12, 3, 51), min_spacing_s=G, session_close=None,
    )
    assert (sleep_s, reason) == (85.0, "interval_session_close_unknown")


def test_final_stretch_uses_the_plain_interval_not_the_post_close_wake_point() -> None:
    # After 15:55:03 the next wake point is 16:00:03, after the close: no skip
    # toward it. 15:55:12 + 150 s = 15:57:42 is still before the close.
    assert _sleep(150, _et(15, 55, 12), _et(15, 55, OFFSET)) == (150.0, "interval_session_end")
    # Under the old skip rule 15:57:00 + 85 s (15:58:25) would have been dropped.
    assert _sleep(85, _et(15, 57), _et(15, 56, 51)) == (85.0, "interval_session_end")


def test_final_stretch_starts_one_cycle_inside_the_last_120_s() -> None:
    # 15:57:51 + 150 s lands after the close and the last start (15:57:42) was
    # before the final 120 s: start at max(close - 110 s, previous start + G).
    sleep_s, reason = _sleep(150, _et(15, 57, 51), _et(15, 57, 42))
    assert reason == "session_end_last_start"
    assert _gap(_et(15, 57, 51) + timedelta(seconds=sleep_s), _et(15, 57, 42) + timedelta(seconds=G)) < 1e-3
    sleep_s, reason = _sleep(180, _et(15, 55, 12), _et(15, 55, OFFSET))
    assert reason == "interval_session_end"
    sleep_s, reason = _sleep(180, _et(15, 57, 0), _et(15, 56, 0))
    assert reason == "session_end_last_start"
    assert _gap(_et(15, 57) + timedelta(seconds=sleep_s), _et(16, 0) - timedelta(seconds=110)) < 1e-3
    # A start already inside the final 120 s: plain interval.
    assert _sleep(150, _et(15, 58, 30), _et(15, 58, 20)) == (150.0, "interval_session_end")


def _final_stretch_starts(interval_s: int, cycle_s: float, close: datetime, *, aligned: bool) -> list[datetime]:
    now = close - timedelta(seconds=1800 - 17)
    starts: list[datetime] = []
    while now < close:
        starts.append(now)
        started = now
        now += timedelta(seconds=cycle_s)
        if aligned:
            sleep_s, _reason = _sleep(interval_s, now, started)
        else:
            sleep_s = float(interval_s)
        now += timedelta(seconds=sleep_s)
    return starts


@pytest.mark.parametrize("day", [24, 27])
@pytest.mark.parametrize("cycle_s", [5.0, 9.0, 14.0, 25.0, 55.0])
def test_final_window_gets_a_cycle_for_every_autotune_interval(day: int, cycle_s: float) -> None:
    close = main._loop_session_close_utc(_et(12, 0, day=day))
    assert close is not None
    window_open = close - timedelta(seconds=300 - OFFSET)
    final_window = close - timedelta(seconds=main._SESSION_END_FINAL_WINDOW_SECONDS)
    for interval_s in range(85, 181, 5):
        starts = _final_stretch_starts(interval_s, cycle_s, close, aligned=True)
        today = _final_stretch_starts(interval_s, cycle_s, close, aligned=False)
        assert any(_gap(s, window_open) < 1e-3 for s in starts), interval_s
        new_in_final = [s for s in starts if final_window <= s < close]
        today_in_final = [s for s in today if final_window <= s < close]
        assert new_in_final, (interval_s, cycle_s)
        assert len(new_in_final) >= min(1, len(today_in_final))
        # Spacing for the trading run's 60 s guard holds inside the window too.
        for earlier, later in zip(starts, starts[1:]):
            assert (later - earlier).total_seconds() >= G - 1e-6, (interval_s, cycle_s, later)


def test_eod_flatten_window_is_reached_by_an_aligned_cycle(monkeypatch) -> None:
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_LEAD_SECONDS", "300")
    for interval, end_of_cycle in ((180, _et(15, 53, 40)), (85, _et(15, 53, 50)), (85, _et(15, 54, 0))):
        sleep_s, reason = _sleep(interval, end_of_cycle)
        wake = end_of_cycle + timedelta(seconds=sleep_s)
        assert reason in {"bar_close", "bar_close_skip_regular"}
        assert _gap(wake, _et(15, 55, OFFSET)) < 1e-3
        allowed, context = execution_flow._should_trigger_eod_flatten(wake)  # noqa: SLF001
        assert allowed is True
        assert context["reason"] == "session_close_window"


def test_eod_flatten_window_on_an_early_close_day(monkeypatch) -> None:
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_LEAD_SECONDS", "300")
    # November 27, 2026 closes at 13:00 ET; the window opens on a bar close.
    end_of_cycle = _et(12, 53, 50, day=27)
    sleep_s, _reason = _sleep(85, end_of_cycle)
    wake = end_of_cycle + timedelta(seconds=sleep_s)
    assert _gap(wake, _et(12, 55, OFFSET, day=27)) < 1e-3
    allowed, context = execution_flow._should_trigger_eod_flatten(wake)  # noqa: SLF001
    assert allowed is True
    assert context["session_close"].startswith("2026-11-27T13:00:00")


class _DummyMetric:
    def labels(self, *args, **kwargs):
        return self

    def observe(self, *args, **kwargs):
        return None

    def inc(self, *args, **kwargs):
        return None


class _InlineThread:
    def __init__(self, target, args=(), kwargs=None, daemon=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}
        self.daemon = daemon

    def start(self):
        self._target(*self._args, **self._kwargs)

    def is_alive(self):
        return False


def _run_loop(monkeypatch, *, market_open, clock, iterations: int, interval: int, run_cycle=None) -> list:
    monkeypatch.setenv("ALLOW_AFTER_HOURS", "1")
    monkeypatch.delenv("SCHEDULER_ITERATIONS", raising=False)
    settings = types.SimpleNamespace(
        alpaca_data_feed="iex",
        alpaca_adjustment="raw",
        iterations=None,
        scheduler_iterations=0,
        interval=interval,
        interval_when_closed=300,
        api_port=9001,
        api_port_wait_seconds=0,
        health_tick_seconds=60,
        max_position_mode="STATIC",
        max_position_size=1.0,
        http_connect_timeout=1.0,
        http_read_timeout=1.0,
        http_pool_maxsize=1,
        http_total_retries=1,
        http_backoff_factor=0.1,
        alpaca_base_url="https://paper-api.example.com",
        capital_cap=0.1,
        dollar_risk_limit=0.1,
        paper=True,
        trading_mode="balanced",
    )
    events: list = []
    open_check = market_open if callable(market_open) else (lambda: market_open)
    monkeypatch.setattr(main, "_check_alpaca_sdk", lambda: None)
    monkeypatch.setattr(main, "_fail_fast_env", lambda: None)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "_assert_singleton_api", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_init_http_session", lambda *_a, **_k: True)
    monkeypatch.setattr(main, "ensure_trade_log_path", lambda: None)
    monkeypatch.setattr(main, "preflight_import_health", lambda: None)
    monkeypatch.setattr(main, "ensure_dotenv_loaded", lambda: None)
    monkeypatch.setattr(main, "_is_market_open_base", open_check)
    monkeypatch.setattr(main, "optimize_memory", lambda: {})
    monkeypatch.setattr(main, "resolve_max_position_size", lambda *a, **k: (1.0, {}))
    monkeypatch.setattr(main, "get_histogram", lambda *a, **k: _DummyMetric())
    monkeypatch.setattr(main, "get_counter", lambda *a, **k: _DummyMetric())
    monkeypatch.setattr(main, "start_api_with_signal", lambda ready, _err: ready.set())
    monkeypatch.setattr(main, "Thread", _InlineThread)
    monkeypatch.setattr(main.time, "sleep", lambda *_a, **_k: None)

    def _cycle() -> None:
        events.append("cycle")
        if run_cycle is not None:
            run_cycle(events)

    monkeypatch.setattr(main, "run_cycle", _cycle)
    monkeypatch.setattr(main, "_loop_wall_clock", clock)
    monkeypatch.setattr(main, "_interruptible_sleep", lambda seconds: events.append(seconds))
    main.main(["--iterations", str(iterations), "--interval", str(interval)])
    # Startup runs one warm-up cycle before the loop; keep the loop's events.
    loop_start = [i for i, event in enumerate(events) if event == "cycle"][-iterations]
    return events[loop_start:]


def _cycle_timing_records(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.msg == "CYCLE_TIMING"]


def _utc(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, 24, hour, minute, second, tzinfo=UTC)


def test_open_loop_sleeps_to_the_bar_close_and_reports_it(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger=main.logger.name)
    # Clock reads per iteration: cycle start, then the time the sleep is chosen.
    times = iter([_utc(17, 3, 51), _utc(17, 4), _utc(17, 5, 3), _utc(17, 5, 12)])
    events = _run_loop(monkeypatch, market_open=True, clock=lambda: next(times), iterations=2, interval=85)

    assert events == ["cycle", pytest.approx(63.0), "cycle", 85.0]
    records = _cycle_timing_records(caplog)
    assert [r.prior_sleep_reason for r in records] == [None, "bar_close"]
    assert records[1].prior_sleep_s == pytest.approx(63.0)


def test_closed_loop_sleep_is_unchanged(monkeypatch) -> None:
    def _no_alignment(*_a, **_k):
        raise AssertionError("closed market must not use the bar-aligned sleep")

    monkeypatch.setattr(main, "_bar_aligned_sleep_seconds", _no_alignment)
    events = _run_loop(monkeypatch, market_open=False, clock=lambda: _utc(17, 4), iterations=1, interval=85)

    assert events == ["cycle", 300]
    assert isinstance(events[1], int)


def test_open_to_closed_transition_in_one_run(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger=main.logger.name)
    state = {"open": True}
    times = iter([_utc(17, 3, 51), _utc(17, 4), _utc(17, 5, 3), _utc(17, 5, 12)])

    def _close_after_first_loop_cycle(events: list) -> None:
        if events.count("cycle") >= 2:  # warm-up plus the first loop cycle
            state["open"] = False

    events = _run_loop(
        monkeypatch,
        market_open=lambda: state["open"],
        clock=lambda: next(times),
        iterations=2,
        interval=85,
        run_cycle=_close_after_first_loop_cycle,
    )

    assert events == ["cycle", pytest.approx(63.0), "cycle", 300]
    assert isinstance(events[3], int)


def test_error_backoff_is_reported_as_the_prior_sleep(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger=main.logger.name)
    times = iter([_utc(17, 3, 51), _utc(17, 4, 30), _utc(17, 5, 12)])

    def _fail_first_loop_cycle(events: list) -> None:
        if events.count("cycle") == 2:
            raise RuntimeError("cycle failed")

    events = _run_loop(
        monkeypatch,
        market_open=True,
        clock=lambda: next(times),
        iterations=2,
        interval=85,
        run_cycle=_fail_first_loop_cycle,
    )

    assert events[:3] == ["cycle", 30, "cycle"]
    records = _cycle_timing_records(caplog)
    assert records[-1].prior_sleep_reason == "error_backoff"
    assert records[-1].prior_sleep_s == pytest.approx(30.0)
