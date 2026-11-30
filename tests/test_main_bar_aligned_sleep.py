"""Open-session loop sleep aligned to five-minute bar closes (fake clock)."""

from __future__ import annotations

import logging
import types
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from ai_trading import main
from ai_trading.core import execution_flow

NY = ZoneInfo("America/New_York")
OFFSET = main._BAR_ALIGNED_WAKE_OFFSET_SECONDS
MIN_SLEEP = main._BAR_ALIGNED_MIN_SLEEP_SECONDS
LEAD = main._BAR_ALIGNED_PRE_CLOSE_LEAD_SECONDS


def _et(hour: int, minute: int, second: float = 0.0, *, day: int = 24) -> datetime:
    whole = int(second)
    micro = int(round((second - whole) * 1_000_000))
    return datetime(2026, 11, day, hour, minute, whole, micro, tzinfo=NY)


def _gap(a: datetime, b: datetime) -> float:
    return abs((a - b).total_seconds())


def test_offset_covers_finality_grace_and_minimum_is_positive() -> None:
    assert OFFSET >= 2.0 + 0.5
    assert 0.0 < MIN_SLEEP < OFFSET
    assert main._DECISION_BAR_SECONDS == 300


def test_mid_bar_sleeps_the_interval_when_the_close_is_far() -> None:
    # 12:01:00 -> wake point 12:05:03 is 243 s away; 85 s ends at 12:02:25.
    assert main._bar_aligned_sleep_seconds(85, now=_et(12, 1)) == (85.0, "interval")


def test_mid_bar_wakes_just_after_the_next_close() -> None:
    sleep_s, reason = main._bar_aligned_sleep_seconds(85, now=_et(12, 4))
    assert reason == "bar_close"
    assert sleep_s == pytest.approx(63.0)
    assert _gap(_et(12, 4) + timedelta(seconds=sleep_s), _et(12, 5, OFFSET)) < 1e-3


def test_interval_shorter_than_time_to_close_keeps_the_interval() -> None:
    # Close 293 s away, interval 60 s, regular wake well before the lead window.
    assert main._bar_aligned_sleep_seconds(60, now=_et(12, 0, 10)) == (60.0, "interval")


def test_wake_point_just_after_a_close_is_still_ahead() -> None:
    # 12:05:01: the 12:05 bar is not final until 12:05:02, so wake at 12:05:03.
    sleep_s, reason = main._bar_aligned_sleep_seconds(85, now=_et(12, 5, 1))
    assert reason == "bar_close"
    assert sleep_s == pytest.approx(OFFSET - 1.0)


def test_wake_point_passed_targets_the_following_close() -> None:
    # At or after 12:05:03 the next wake point is 12:10:03: plain interval.
    assert main._bar_aligned_sleep_seconds(85, now=_et(12, 5, OFFSET)) == (85.0, "interval")
    assert main._bar_aligned_sleep_seconds(85, now=_et(12, 5, 10)) == (85.0, "interval")


def test_very_near_wake_point_sleeps_the_minimum_not_zero() -> None:
    sleep_s, reason = main._bar_aligned_sleep_seconds(85, now=_et(12, 5, OFFSET - 0.2))
    assert reason == "bar_close"
    assert sleep_s == MIN_SLEEP
    wake = _et(12, 5, OFFSET - 0.2) + timedelta(seconds=sleep_s)
    assert _gap(wake, _et(12, 5, OFFSET + MIN_SLEEP - 0.2)) < 1e-3


def test_regular_wake_close_before_the_wake_point_is_brought_forward() -> None:
    # End at 12:03:20; an 85 s sleep would start a cycle at 12:04:45, 18 s before
    # 12:05:03, and straddle the close. Wake at the lead (12:04:33) instead.
    sleep_s, reason = main._bar_aligned_sleep_seconds(85, now=_et(12, 3, 20))
    assert reason == "pre_close_lead"
    assert sleep_s == pytest.approx(103.0 - LEAD)
    assert sleep_s < 85.0


def test_pre_close_lead_is_off_for_intervals_within_the_lead() -> None:
    # Interval 20 s, wake point 25 s away: plain interval, no repeated short sleeps.
    assert main._bar_aligned_sleep_seconds(20, now=_et(12, 4, 38)) == (20.0, "interval")


@pytest.mark.parametrize("interval_s", [1, 2, 5, 20, 30, 31, 60, 85, 120, 180, 300, 400])
def test_sleep_never_exceeds_interval_nor_drops_below_minimum(interval_s: int) -> None:
    start = _et(12, 0)
    for step in range(0, 2 * 300 * 4):
        now = start + timedelta(seconds=step / 4)
        sleep_s, reason = main._bar_aligned_sleep_seconds(interval_s, now=now)
        assert 0.0 < sleep_s <= float(interval_s), (now, sleep_s)
        assert sleep_s >= min(MIN_SLEEP, float(interval_s))
        if reason == "bar_close":
            wake = now + timedelta(seconds=sleep_s)
            seconds_into_bar = (wake.minute % 5) * 60 + wake.second + wake.microsecond / 1e6
            assert OFFSET - 1e-3 <= seconds_into_bar <= OFFSET + MIN_SLEEP + 1e-3, (now, wake)


@pytest.mark.parametrize("cycle_s", [5.0, 9.0, 12.0, 14.0, 25.0])
def test_simulated_session_starts_a_cycle_just_after_every_close(cycle_s: float) -> None:
    now = _et(9, 30, 40)
    starts: list[datetime] = []
    while now < _et(16, 0):
        starts.append(now)
        now += timedelta(seconds=cycle_s)
        sleep_s, _reason = main._bar_aligned_sleep_seconds(85, now=now)
        now += timedelta(seconds=sleep_s)
    close = _et(9, 35)
    while close < _et(16, 0):
        first = min(s for s in starts if s >= close + timedelta(seconds=2))
        assert (first - close).total_seconds() == pytest.approx(OFFSET, abs=1e-3), close
        close += timedelta(minutes=5)


def test_eod_flatten_window_is_reached_by_an_aligned_cycle(monkeypatch) -> None:
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_LEAD_SECONDS", "300")
    end_of_cycle = _et(15, 53, 40)
    sleep_s, reason = main._bar_aligned_sleep_seconds(180, now=end_of_cycle)
    wake = end_of_cycle + timedelta(seconds=sleep_s)
    assert reason == "bar_close"
    assert _gap(wake, _et(15, 55, OFFSET)) < 1e-3
    allowed, context = execution_flow._should_trigger_eod_flatten(wake)  # noqa: SLF001
    assert allowed is True
    assert context["reason"] == "session_close_window"


def test_eod_flatten_window_on_an_early_close_day(monkeypatch) -> None:
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_LEAD_SECONDS", "300")
    # November 27, 2026 closes at 13:00 ET; the window opens on a bar close.
    end_of_cycle = _et(12, 53, 50, day=27)
    sleep_s, _reason = main._bar_aligned_sleep_seconds(85, now=end_of_cycle)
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


def _run_loop(monkeypatch, *, market_open: bool, clock, iterations: int, interval: int) -> list:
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
    monkeypatch.setattr(main, "_check_alpaca_sdk", lambda: None)
    monkeypatch.setattr(main, "_fail_fast_env", lambda: None)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "_assert_singleton_api", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "_init_http_session", lambda *_a, **_k: True)
    monkeypatch.setattr(main, "ensure_trade_log_path", lambda: None)
    monkeypatch.setattr(main, "preflight_import_health", lambda: None)
    monkeypatch.setattr(main, "ensure_dotenv_loaded", lambda: None)
    monkeypatch.setattr(main, "_is_market_open_base", lambda: market_open)
    monkeypatch.setattr(main, "optimize_memory", lambda: {})
    monkeypatch.setattr(main, "resolve_max_position_size", lambda *a, **k: (1.0, {}))
    monkeypatch.setattr(main, "get_histogram", lambda *a, **k: _DummyMetric())
    monkeypatch.setattr(main, "get_counter", lambda *a, **k: _DummyMetric())
    monkeypatch.setattr(main, "start_api_with_signal", lambda ready, _err: ready.set())
    monkeypatch.setattr(main, "Thread", _InlineThread)
    monkeypatch.setattr(main.time, "sleep", lambda *_a, **_k: None)
    monkeypatch.setattr(main, "run_cycle", lambda: events.append("cycle"))
    monkeypatch.setattr(main, "_loop_wall_clock", clock)
    monkeypatch.setattr(main, "_interruptible_sleep", lambda seconds: events.append(seconds))
    main.main(["--iterations", str(iterations), "--interval", str(interval)])
    # Startup runs one warm-up cycle before the loop; keep the loop's events.
    loop_start = [i for i, event in enumerate(events) if event == "cycle"][-iterations]
    return events[loop_start:]


def _cycle_timing_records(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.msg == "CYCLE_TIMING"]


def test_open_loop_sleeps_to_the_bar_close_and_reports_it(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger=main.logger.name)
    times = iter([datetime(2026, 11, 24, 17, 4, tzinfo=UTC), datetime(2026, 11, 24, 17, 5, 12, tzinfo=UTC)])
    events = _run_loop(monkeypatch, market_open=True, clock=lambda: next(times), iterations=2, interval=85)

    assert events == ["cycle", pytest.approx(63.0), "cycle", 85.0]
    records = _cycle_timing_records(caplog)
    assert [r.prior_sleep_reason for r in records] == [None, "bar_close"]
    assert records[1].prior_sleep_s == pytest.approx(63.0)


def test_closed_loop_sleep_is_unchanged_and_ignores_the_clock(monkeypatch) -> None:
    def _clock() -> datetime:
        raise AssertionError("closed market must not consult the bar clock")

    events = _run_loop(monkeypatch, market_open=False, clock=_clock, iterations=1, interval=85)

    assert events == ["cycle", 300]
    assert isinstance(events[1], int)
