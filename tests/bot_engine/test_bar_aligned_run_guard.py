"""Bar-aligned loop sleeps against the real trading-run spacing guard.

Drives ``run_all_trades_worker`` (and its prelude's ``RUN_INTERVAL_SECONDS``
guard) with a fake clock over a simulated session: each loop cycle calls the
worker a measured prelude delay after the cycle start, the cycle lasts a
realistic time, and the next start comes from ``main._bar_aligned_sleep_seconds``.
"""

from __future__ import annotations

import types
from datetime import UTC, datetime, timedelta
from itertools import cycle
from zoneinfo import ZoneInfo

import pytest

import ai_trading.core.bot_engine as be
from ai_trading import main

NY = ZoneInfo("America/New_York")
# Cycle durations (s): median 8.9, p90 13.6, longest seen 54.8 (Nov 9-27, 2026).
CYCLE_SECONDS = (8.9, 7.5, 13.6, 9.5, 25.0, 8.0, 54.8, 11.0)
# Cycle start to the prelude's clock read (s): 0.25 to 6.1 seen.
PRELUDE_DELAYS = (0.25, 1.06, 6.1, 0.3, 2.0, 0.5, 6.1)


def _patch_minimal_runtime(monkeypatch) -> None:
    monkeypatch.setattr(be, "_ensure_alpaca_classes", lambda: None)
    monkeypatch.setattr(be, "_init_metrics", lambda: None)
    monkeypatch.setattr(be, "_ensure_execution_engine", lambda _rt: None)
    monkeypatch.setattr(be, "ensure_alpaca_attached", lambda _rt: None)
    monkeypatch.setattr(be, "ensure_data_fetcher", lambda _rt: None)
    monkeypatch.setattr(be, "get_trade_logger", lambda: None)
    monkeypatch.setattr(be, "is_market_open", lambda: True)
    monkeypatch.setattr(be, "get_verbose_logging", lambda: False)
    monkeypatch.setattr(be, "_validate_trading_api", lambda _api: True)
    monkeypatch.setattr(be.CFG, "log_market_fetch", False, raising=False)
    monkeypatch.setattr(be, "list_open_orders", lambda _api: [])
    monkeypatch.setattr(be, "_handle_pending_orders", lambda *_a, **_k: False)
    monkeypatch.setattr(be, "check_halt_flag", lambda _rt: False)
    monkeypatch.setattr(be, "_log_loop_heartbeat", lambda *_a, **_k: None)
    monkeypatch.setattr(be, "_check_runtime_stops", lambda _rt: None)
    monkeypatch.setattr(be, "monotonic_time", lambda: 0.0)
    monkeypatch.setattr(be.time, "sleep", lambda *_a, **_k: None)

    class _Lock:
        _locked = False

        def acquire(self, blocking: bool = False) -> bool:
            if self._locked:
                return False
            self._locked = True
            return True

        def release(self) -> None:
            self._locked = False

    monkeypatch.setattr(be, "run_lock", _Lock())


def _stub_runtime(monkeypatch):
    api = types.SimpleNamespace(
        get_account=lambda: types.SimpleNamespace(cash=0.0, equity=0.0, last_equity=0.0),
        list_positions=lambda: [],
        list_orders=lambda *a, **k: [],
        get_orders=lambda *a, **k: [],
    )
    monkeypatch.setattr(be, "safe_alpaca_get_account", lambda _rt: api.get_account())
    return types.SimpleNamespace(
        api=api,
        risk_engine=types.SimpleNamespace(
            wait_for_exposure_update=lambda _timeout: None,
            refresh_positions=lambda _api: None,
            _adaptive_global_cap=lambda: 0.0,
        ),
        execution_engine=None,
        drawdown_circuit_breaker=None,
        portfolio_weights={},
        data_fetcher=types.SimpleNamespace(_minute_timestamps={}),
        model=None,
    )


@pytest.mark.parametrize("interval_s", [85, 120, 180])
def test_simulated_session_never_skips_and_runs_at_every_close(monkeypatch, caplog, interval_s) -> None:
    _patch_minimal_runtime(monkeypatch)
    clock = {"now": datetime(2026, 11, 24, 9, 31, 10, tzinfo=NY).astimezone(UTC)}

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            value = clock["now"]
            return value.astimezone(tz) if tz is not None else value.replace(tzinfo=None)

    monkeypatch.setattr(be, "datetime", _Clock)
    runs: list[datetime] = []
    monkeypatch.setattr(be, "_run_netting_cycle", lambda *_a, **_k: runs.append(clock["now"]))
    runtime = _stub_runtime(monkeypatch)
    state = be.BotState()
    caplog.set_level("WARNING")
    min_spacing = main._bar_aligned_min_spacing_seconds()

    durations, delays = cycle(CYCLE_SECONDS), cycle(PRELUDE_DELAYS)
    end = datetime(2026, 11, 24, 11, 0, tzinfo=NY)
    starts: list[datetime] = []
    start = clock["now"]
    while start < end:
        starts.append(start)
        clock["now"] = start + timedelta(seconds=next(delays))
        be.run_all_trades_worker(state, runtime)
        clock["now"] = start + timedelta(seconds=next(durations))
        sleep_s, _reason = main._bar_aligned_sleep_seconds(
            interval_s,
            now=clock["now"],
            cycle_started_at=start,
            min_spacing_s=min_spacing,
            session_close=main._loop_session_close_utc(clock["now"]),
        )
        start = clock["now"] + timedelta(seconds=sleep_s)

    assert not [r for r in caplog.records if r.getMessage() == "RUN_ALL_TRADES_SKIPPED_RECENT"]
    assert len(runs) == len(starts)
    close = datetime(2026, 11, 24, 9, 35, tzinfo=NY)
    while close <= datetime(2026, 11, 24, 10, 55, tzinfo=NY):
        first_start = min(s for s in starts if s >= close + timedelta(seconds=2))
        offset = (first_start - close).total_seconds()
        assert offset == pytest.approx(main._BAR_ALIGNED_WAKE_OFFSET_SECONDS, abs=1e-3), close
        close += timedelta(minutes=5)


def test_guard_still_skips_a_run_started_too_soon(monkeypatch, caplog) -> None:
    """Control: the harness does see the guard fire (the old 33 s pre-close lead case)."""

    _patch_minimal_runtime(monkeypatch)
    clock = {"now": datetime(2026, 12, 1, 15, 4, 33, tzinfo=UTC)}

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            value = clock["now"]
            return value.astimezone(tz) if tz is not None else value.replace(tzinfo=None)

    monkeypatch.setattr(be, "datetime", _Clock)
    runs: list[datetime] = []
    monkeypatch.setattr(be, "_run_netting_cycle", lambda *_a, **_k: runs.append(clock["now"]))
    runtime = _stub_runtime(monkeypatch)
    state = be.BotState()
    caplog.set_level("WARNING")
    be.run_all_trades_worker(state, runtime)
    clock["now"] += timedelta(seconds=33)
    be.run_all_trades_worker(state, runtime)

    assert len(runs) == 1
    assert any(r.getMessage() == "RUN_ALL_TRADES_SKIPPED_RECENT" for r in caplog.records)
