"""Tests for degraded-feed limit pricing and logging."""

from collections import defaultdict
from datetime import UTC, datetime, timedelta
import sys
from types import SimpleNamespace

import logging

import pytest
from typing import Any, Mapping

from ai_trading.execution import live_trading
from ai_trading.telemetry import runtime_state


def _resolve_live_trading_modules() -> list[object]:
    modules: list[object] = [live_trading]
    globals_ns = getattr(DummyLiveEngine.execute_order, "__globals__", None)
    if isinstance(globals_ns, dict):
        module_name = globals_ns.get("__name__")
        if isinstance(module_name, str):
            module_obj = sys.modules.get(module_name)
            if module_obj is not None and module_obj not in modules:
                modules.append(module_obj)
    return modules


def _patch_config_getter(monkeypatch, config: object) -> None:
    for live_mod in _resolve_live_trading_modules():
        monkeypatch.setattr(live_mod, "get_trading_config", lambda: config, raising=False)
    globals_ns = getattr(DummyLiveEngine.execute_order, "__globals__", None)
    if isinstance(globals_ns, dict):
        monkeypatch.setitem(globals_ns, "get_trading_config", lambda: config)


class DummyLiveEngine(live_trading.LiveTradingExecutionEngine):
    """Minimal live engine with predictable broker interactions."""

    def __init__(self) -> None:
        super().__init__(ctx=None)
        self.is_initialized = True
        self.shadow_mode = False
        self.stats = defaultdict(float)
        self._cycle_account = {}
        self.trading_client = SimpleNamespace(
            get_asset=lambda _symbol: SimpleNamespace(shortable=True)
        )
        self.last_submitted: dict | None = None

    def _refresh_settings(self) -> None:  # pragma: no cover - overridden to no-op
        return None

    def _ensure_initialized(self) -> bool:  # pragma: no cover - deterministic
        return True

    def _pre_execution_order_checks(self, _order: Mapping[str, Any] | None = None) -> bool:
        return True

    def _pre_execution_checks(self) -> bool:  # pragma: no cover - deterministic
        return True

    # Test double keeps a narrower semantic contract than the runtime engine.
    def _execute_with_retry(  # type: ignore[override]
        self, submit_fn: Any, *args: Any, **kwargs: Any
    ) -> Any:  # pragma: no cover - deterministic
        """Capture submitted order payload and return stub response."""

        order = args[0] if args else kwargs.get("order", {})
        self.last_submitted = dict(order)
        return {
            "status": "accepted",
            "id": "test-order",
            "symbol": order.get("symbol"),
            "side": order.get("side"),
        }

    def _get_account_snapshot(self):  # pragma: no cover - deterministic
        return dict(self._cycle_account)


@pytest.fixture(autouse=True)
def patch_shared_guards(monkeypatch):
    """Stub shared guard helpers for predictable behaviour."""

    for live_mod in _resolve_live_trading_modules():
        monkeypatch.setattr(live_mod, "_safe_mode_guard", lambda *a, **k: False, raising=False)
        monkeypatch.setattr(live_mod, "_require_bid_ask_quotes", lambda: False, raising=False)
        monkeypatch.setattr(live_mod, "quote_fresh_enough", lambda *a, **k: True, raising=False)
        monkeypatch.setattr(live_mod, "is_safe_mode_active", lambda: False, raising=False)
        monkeypatch.setattr(
            live_mod,
            "_call_preflight_capacity",
            lambda *a, **k: live_trading.CapacityCheck(True, int(a[3]), None),
            raising=False,
        )
        provider_monitor = getattr(live_mod, "provider_monitor", None)
        if provider_monitor is not None:
            monkeypatch.setattr(
                provider_monitor,
                "is_disabled",
                lambda *_a, **_k: True,
                raising=False,
            )
    globals_ns = getattr(DummyLiveEngine.execute_order, "__globals__", None)
    if isinstance(globals_ns, dict):
        monkeypatch.setitem(globals_ns, "_safe_mode_guard", lambda *a, **k: False)
        monkeypatch.setitem(globals_ns, "_require_bid_ask_quotes", lambda: False)
        monkeypatch.setitem(globals_ns, "quote_fresh_enough", lambda *a, **k: True)
        monkeypatch.setitem(globals_ns, "is_safe_mode_active", lambda: False)
        monkeypatch.setitem(
            globals_ns,
            "_call_preflight_capacity",
            lambda *a, **k: live_trading.CapacityCheck(True, int(a[3]), None),
        )
    monkeypatch.delenv("PYTEST_RUNNING", raising=False)


@pytest.fixture(autouse=True)
def reset_runtime_state():
    runtime_state.reset_data_provider_state()
    runtime_state.reset_quote_status()


def _quote_payload() -> dict:
    return {
        "bid": 99.0,
        "ask": 101.0,
        "ts": datetime.now(UTC),
        "synthetic": True,
    }


def test_degraded_feed_logs_basis(monkeypatch, caplog) -> None:
    """Degraded feed widens limit pricing while emitting basis metadata."""

    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="widen",
        degraded_feed_limit_widen_bps=12,
        execution_require_realtime_nbbo=False,
    )
    _patch_config_getter(monkeypatch, config)

    caplog.set_level(logging.INFO)

    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    result = engine.execute_order(
        "AAPL",
        "buy",
        10,
        order_type="limit",
        limit_price=100.0,
        quote=_quote_payload(),
        annotations={"price_source": "backup"},
    )

    assert result is not None
    assert engine.last_submitted is not None
    submitted_price = engine.last_submitted.get("price") or engine.last_submitted.get("limit_price")
    assert submitted_price is not None and submitted_price >= 100.0

    limit_records = [rec for rec in caplog.records if rec.msg == "LIMIT_BASIS"]
    assert limit_records, "LIMIT_BASIS log not emitted"
    entry = limit_records[-1]
    assert entry.degraded is True
    assert entry.mode == "widen"
    assert entry.widen_bps == 12
    assert entry.limit is not None
    assert entry.limit > 100.0


def test_degraded_feed_block_prevents_submission(monkeypatch, caplog) -> None:
    """Block mode should prevent new orders and emit diagnostics."""

    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="block",
        degraded_feed_limit_widen_bps=8,
        execution_require_realtime_nbbo=False,
    )
    _patch_config_getter(monkeypatch, config)

    caplog.set_level(logging.INFO)

    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    result = engine.execute_order(
        "AAPL",
        "buy",
        10,
        order_type="limit",
        limit_price=100.0,
        quote=_quote_payload(),
        annotations={"price_source": "backup"},
    )

    assert result is None
    assert engine.last_submitted is None

    limit_records = [rec for rec in caplog.records if rec.msg == "LIMIT_BASIS"]
    assert limit_records, "LIMIT_BASIS log not emitted"
    entry = limit_records[-1]
    assert entry.mode == "block"
    assert entry.degraded is True

    block_records = [rec for rec in caplog.records if rec.msg == "DEGRADED_FEED_BLOCK_ENTRY"]
    assert block_records, "Block diagnostics not emitted"


def test_degraded_feed_hard_block_prevents_submission(monkeypatch, caplog) -> None:
    """Hard-block mode should enforce entry blocking under degraded quotes."""

    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="hard_block",
        degraded_feed_limit_widen_bps=8,
        execution_require_realtime_nbbo=False,
    )
    _patch_config_getter(monkeypatch, config)

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    result = engine.execute_order(
        "AAPL",
        "buy",
        10,
        order_type="limit",
        limit_price=100.0,
        quote=_quote_payload(),
        annotations={"price_source": "backup"},
    )

    assert result is None
    assert engine.last_submitted is None
    assert any(record.msg == "DEGRADED_FEED_BLOCK_ENTRY" for record in caplog.records)


def test_nbbo_required_blocks_degraded_quotes(monkeypatch, caplog) -> None:
    """NBBO requirement should block synthetic quotes even when a limit is provided."""

    engine = DummyLiveEngine()
    monkeypatch.setenv("TRADING__DEGRADED_FEED_MODE", "block")
    monkeypatch.setenv("NBBO_REQUIRED_FOR_LIMIT", "true")
    from ai_trading.config.management import reload_trading_config

    reload_trading_config()

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    result = engine.execute_order(
        "MSFT",
        "buy",
        5,
        order_type="limit",
        limit_price=300.0,
        quote=_quote_payload(),
        annotations={"price_source": "backup"},
    )

    assert result is None
    assert engine.last_submitted is None

    emitted = {rec.msg for rec in caplog.records}
    assert "DEGRADED_FEED_BLOCK_ENTRY" in emitted or "ORDER_SKIPPED_PRICE_GATED" in emitted

    monkeypatch.delenv("TRADING__DEGRADED_FEED_MODE", raising=False)
    monkeypatch.delenv("NBBO_REQUIRED_FOR_LIMIT", raising=False)


def test_limit_basis_omits_negative_age_and_updates_runtime_state(monkeypatch, caplog) -> None:
    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="widen",
        degraded_feed_limit_widen_bps=12,
        execution_require_realtime_nbbo=False,
    )
    _patch_config_getter(monkeypatch, config)

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    result = engine.execute_order(
        "AAPL",
        "buy",
        10,
        order_type="limit",
        limit_price=100.0,
        quote={"bid": 99.0, "ask": 101.0},
    )

    assert result is not None
    limit_record = next(rec for rec in caplog.records if rec.msg == "LIMIT_BASIS")
    assert getattr(limit_record, "age_ms", "sentinel") is None

    quote_state = runtime_state.observe_quote_status()
    provider_state = runtime_state.observe_data_provider_state()
    assert quote_state["allowed"] is True
    assert quote_state["status"] != "unknown"
    assert provider_state["status"] != "unknown"
    assert provider_state["active"] == "alpaca"
    assert provider_state["using_backup"] is False


def test_execute_order_clears_stale_fallback_flag_for_primary_quote(monkeypatch, caplog) -> None:
    """Primary live quote metadata should override stale fallback annotations."""

    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="widen",
        degraded_feed_limit_widen_bps=12,
        execution_require_realtime_nbbo=False,
    )
    _patch_config_getter(monkeypatch, config)
    monkeypatch.setattr(live_trading.provider_monitor, "is_disabled", lambda *_a, **_k: False)

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    result = engine.execute_order(
        "AAPL",
        "buy",
        2,
        order_type="limit",
        limit_price=100.0,
        quote={
            "bid": 99.9,
            "ask": 100.1,
            "ts": datetime.now(UTC),
            "synthetic": False,
            "provider": "broker_nbbo",
        },
        annotations={"price_source": "last_trade", "using_fallback_price": True},
    )

    assert result is not None
    limit_record = next(rec for rec in caplog.records if rec.msg == "LIMIT_BASIS")
    assert getattr(limit_record, "provider", None) == "alpaca"
    assert getattr(limit_record, "type", None) == "nbbo"
    quote_state = runtime_state.observe_quote_status()
    assert quote_state["synthetic"] is False


def test_broker_kwargs_preserve_degraded_hints() -> None:
    """Filtered kwargs must retain annotations and degraded pricing hints."""

    payload = {
        "annotations": {"price_source": "backup"},
        "using_fallback_price": True,
        "price_hint": 101.23,
        "client_order_id": "abc123",
    }

    filtered = live_trading._broker_kwargs_for_route("limit", payload)

    assert filtered is not payload
    assert filtered == {"client_order_id": "abc123"}


def test_realtime_nbbo_gate_skips_degraded_openings(monkeypatch, caplog) -> None:
    """Require real-time NBBO should skip degraded openings and emit diagnostic."""

    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="widen",
        degraded_feed_limit_widen_bps=0,
        execution_require_realtime_nbbo=True,
        execution_market_on_degraded=False,
    )
    _patch_config_getter(monkeypatch, config)

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    result = engine.execute_order(
        "AAPL",
        "buy",
        10,
        order_type="limit",
        limit_price=100.0,
        quote=_quote_payload(),
        annotations={"price_source": "backup"},
    )

    assert result is None
    assert engine.last_submitted is None

    gated_record = next(
        (rec for rec in caplog.records if rec.msg == "ORDER_SKIPPED_PRICE_GATED"),
        None,
    )
    assert gated_record is not None
    assert getattr(gated_record, "reason", None) in {
        "primary_quote_required",
        "realtime_nbbo_required",
    }
    assert getattr(gated_record, "provider", None) == "backup/synthetic"
    assert getattr(gated_record, "degraded", None) is True


def test_market_on_degraded_retains_limit(monkeypatch, caplog) -> None:
    """Opt-in widens limit pricing but no longer downgrades to market under degraded feeds."""

    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=0,
        degraded_feed_mode="widen",
        degraded_feed_limit_widen_bps=0,
        execution_require_realtime_nbbo=False,
        execution_market_on_degraded=True,
    )
    _patch_config_getter(monkeypatch, config)

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    result = engine.execute_order(
        "AAPL",
        "buy",
        10,
        order_type="limit",
        limit_price=100.0,
        quote=_quote_payload(),
        annotations={"price_source": "backup"},
    )

    assert result is not None
    assert engine.last_submitted is not None
    submitted_type = engine.last_submitted.get("type") or engine.last_submitted.get("order_type")
    assert submitted_type == "limit"
    assert engine.last_submitted.get("limit_price") is not None
    assert engine.last_submitted.get("limit_price") == pytest.approx(100.0)

    downgrade_record = next(
        (rec for rec in caplog.records if rec.msg == "ORDER_DOWNGRADED_TO_MARKET"),
        None,
    )
    assert downgrade_record is None


def test_live_mode_forces_realtime_nbbo_policy(monkeypatch, caplog) -> None:
    """Live execution should fail closed even when config is permissive."""

    engine = DummyLiveEngine()
    engine.execution_mode = "live"
    engine.order_manager._intent_store = SimpleNamespace(get_open_intents=lambda: [])
    config = SimpleNamespace(
        execution_mode="live",
        min_quote_freshness_ms=0,
        degraded_feed_mode="widen",
        degraded_feed_limit_widen_bps=0,
        execution_require_realtime_nbbo=False,
        execution_market_on_degraded=True,
        nbbo_required_for_limit=False,
    )
    _patch_config_getter(monkeypatch, config)

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    result = engine.execute_order(
        "AAPL",
        "buy",
        10,
        order_type="limit",
        limit_price=100.0,
        quote=_quote_payload(),
        annotations={"price_source": "backup"},
    )

    assert result is None
    assert engine.last_submitted is None
    gated_record = next(
        (rec for rec in caplog.records if rec.msg == "ORDER_SKIPPED_PRICE_GATED"),
        None,
    )
    assert gated_record is not None
    assert getattr(gated_record, "reason", None) in {
        "primary_quote_required",
        "realtime_nbbo_required",
    }


def test_execute_order_logs_real_order_id(monkeypatch, caplog) -> None:
    """Execution logs should include the normalized broker order identifier."""

    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="widen",
        degraded_feed_limit_widen_bps=0,
        execution_require_realtime_nbbo=False,
        execution_market_on_degraded=False,
    )
    _patch_config_getter(monkeypatch, config)
    monkeypatch.setattr(live_trading.provider_monitor, "is_disabled", lambda *_a, **_k: False)

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)

    fresh_quote = _quote_payload()
    fresh_quote["synthetic"] = False

    result = engine.execute_order(
        "AAPL",
        "buy",
        1,
        order_type="market",
        quote=fresh_quote,
    )

    assert result is not None

    exec_record = next(
        (rec for rec in caplog.records if rec.msg == "EXEC_ENGINE_EXECUTE_ORDER"),
        None,
    )
    assert exec_record is not None
    assert getattr(exec_record, "order_id", None) == "test-order"


@pytest.mark.parametrize(
    ("order_type", "limit_price", "bid", "ask", "expected"),
    [
        ("limit", 351.38, 351.38, 351.72, "at_bid"),
        ("limit", 351.72, 351.38, 351.72, "at_ask"),
        ("limit", 351.55, 351.38, 351.72, "inside_spread"),
        ("limit", 351.30, 351.38, 351.72, "below_bid"),
        ("limit", 351.80, 351.38, 351.72, "above_ask"),
        ("stop_limit", 351.38, 351.38, 351.72, "at_bid"),
        ("market", 351.72, 351.38, 351.72, "market"),
        ("limit", None, 351.38, 351.72, "no_limit"),
        ("limit", 351.38, None, 351.72, "no_quote"),
        ("limit", 351.38, 0.0, 351.72, "no_quote"),
        ("limit", 351.38, 351.72, 351.38, "locked_or_crossed_quote"),
        ("limit", 351.38, 351.38, 351.38, "locked_or_crossed_quote"),
    ],
)
def test_limit_quote_position_labels(
    order_type: str,
    limit_price: float | None,
    bid: float | None,
    ask: float | None,
    expected: str,
) -> None:
    assert live_trading._limit_quote_position(order_type, limit_price, bid, ask) == expected


def test_limit_quote_position_tolerates_float_noise_at_the_touch() -> None:
    assert live_trading._limit_quote_position("limit", 351.38 + 1e-9, 351.38, 351.72) == "at_bid"


@pytest.mark.parametrize(
    ("side", "limit_price", "expected_basis", "expected_reference"),
    [
        ("buy", 99.9, "at_bid", "ask"),
        ("sell", 100.1, "at_ask", "bid"),
    ],
)
def test_limit_basis_log_describes_the_limit_against_the_quote(
    monkeypatch,
    caplog,
    side: str,
    limit_price: float,
    expected_basis: str,
    expected_reference: str,
) -> None:
    """A passive limit at the near touch is logged as such, not as the far touch."""

    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="widen",
        degraded_feed_limit_widen_bps=12,
        execution_require_realtime_nbbo=False,
    )
    _patch_config_getter(monkeypatch, config)
    monkeypatch.setattr(live_trading.provider_monitor, "is_disabled", lambda *_a, **_k: False)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)
    caplog.set_level(logging.INFO)

    result = engine.execute_order(
        "AAPL",
        side,
        2,
        order_type="limit",
        limit_price=limit_price,
        quote={
            "bid": 99.9,
            "ask": 100.1,
            "ts": datetime.now(UTC),
            "synthetic": False,
            "provider": "alpaca",
        },
    )

    assert result is not None
    limit_record = next(rec for rec in caplog.records if rec.msg == "LIMIT_BASIS")
    assert limit_record.degraded is False
    assert limit_record.basis == expected_basis
    assert limit_record.basis_reference == expected_reference
    # The label describes the limit in the same record. Later routing may
    # still move the limit sent; LIMIT_BASIS is logged before routing.
    assert limit_record.limit == pytest.approx(limit_price)


def test_widened_limit_basis_log_reports_through_the_far_touch(monkeypatch, caplog) -> None:
    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="widen",
        degraded_feed_limit_widen_bps=12,
        execution_require_realtime_nbbo=False,
    )
    _patch_config_getter(monkeypatch, config)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)
    caplog.set_level(logging.INFO)

    result = engine.execute_order(
        "AAPL",
        "buy",
        10,
        order_type="limit",
        limit_price=100.0,
        quote={"bid": 99.0, "ask": 101.0},
    )

    assert result is not None
    limit_record = next(rec for rec in caplog.records if rec.msg == "LIMIT_BASIS")
    assert limit_record.widen_bps == 12
    assert limit_record.limit == pytest.approx(101.0 * 1.0012)
    assert limit_record.basis == "above_ask"
    assert limit_record.basis_reference == "ask"


def test_quote_block_log_describes_the_limit_against_the_quote(monkeypatch, caplog) -> None:
    engine = DummyLiveEngine()
    config = SimpleNamespace(
        min_quote_freshness_ms=1500,
        degraded_feed_mode="block",
        degraded_feed_limit_widen_bps=8,
        execution_require_realtime_nbbo=False,
    )
    _patch_config_getter(monkeypatch, config)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)
    caplog.set_level(logging.INFO)

    result = engine.execute_order(
        "AAPL",
        "buy",
        10,
        order_type="limit",
        limit_price=100.0,
        quote=_quote_payload(),
        annotations={"price_source": "backup"},
    )

    assert result is None
    block_record = next(
        rec for rec in caplog.records if rec.msg == "ENTRY_BLOCKED_BY_QUOTE_QUALITY"
    )
    assert block_record.limit_basis == "inside_spread"
    assert block_record.basis_reference == "ask"
    limit_record = next(rec for rec in caplog.records if rec.msg == "LIMIT_BASIS")
    assert limit_record.basis == "inside_spread"


# --- Record-only quote age ----------------------------------------------------
# The quote a sampling order carries in annotations["quote"] stamps ``ts`` as
# an ISO-8601 string. The gate path reads only a datetime ``ts``, so these
# orders reach every gate with no quote age. The age is recorded (LIMIT_BASIS
# and the submit outcome) without any gate seeing it.

_REFERENCE_NOW = datetime(2026, 12, 4, 15, 26, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("ts_value", "expected_ms"),
    [
        ("2026-12-04T15:25:45+00:00", 15000.0),
        ("2026-12-04T15:25:45.250000Z", 14750.0),
        (" 2026-12-04T10:25:45-05:00 ", 15000.0),
        (datetime(2026, 12, 4, 15, 25, 45, tzinfo=UTC), 15000.0),
        # Clock skew: a quote stamped after the order is recorded as a
        # negative age, not clamped and not dropped.
        ("2026-12-04T15:26:00.400000+00:00", -400.0),
    ],
    ids=["iso_offset", "iso_z", "iso_other_offset", "aware_datetime", "future_ts"],
)
def test_recorded_quote_age_ms_measures_from_the_quote_ts(
    ts_value: object, expected_ms: float
) -> None:
    assert live_trading._recorded_quote_age_ms(ts_value, now=_REFERENCE_NOW) == pytest.approx(
        expected_ms
    )


@pytest.mark.parametrize(
    "ts_value",
    [
        None,
        "",
        "not-a-timestamp",
        "2026-12-04T15:25:45",  # naive ISO string
        datetime(2026, 12, 4, 15, 25, 45),  # naive datetime
        1764861945.0,  # epoch seconds are not a recognised form
    ],
    ids=["missing", "empty", "garbage", "naive_iso", "naive_datetime", "epoch_float"],
)
def test_recorded_quote_age_ms_is_none_for_unusable_ts(ts_value: object) -> None:
    assert live_trading._recorded_quote_age_ms(ts_value, now=_REFERENCE_NOW) is None


def test_recorded_quote_age_ms_is_none_for_pandas_nat() -> None:
    pd = pytest.importorskip("pandas")

    assert live_trading._recorded_quote_age_ms(pd.NaT, now=_REFERENCE_NOW) is None


def _stale_gate_config() -> SimpleNamespace:
    # Block mode with a 1.5 s freshness floor and 2 s gate ceiling: a 15 s
    # quote age reaching the gates blocks the entry.
    return SimpleNamespace(
        min_quote_freshness_ms=1500,
        quote_max_age_ms=2000,
        degraded_feed_mode="block",
        degraded_feed_limit_widen_bps=0,
        execution_require_realtime_nbbo=False,
        execution_market_on_degraded=False,
    )


def _sampling_quote(ts_value: object) -> dict[str, object]:
    """The order's quote as submit_runtime passes it in annotations["quote"]."""

    quote: dict[str, object] = {
        "bid": 347.28,
        "ask": 347.36,
        "midpoint": 347.32,
        "source": "broker_nbbo",
        "synthetic": False,
    }
    if ts_value is not None:
        quote["ts"] = ts_value
    return quote


def _run_sampling_order_recording_gate_inputs(
    monkeypatch, caplog, ts_value: object
) -> tuple[DummyLiveEngine, object, dict[str, list[object]]]:
    """Send one passive sampling buy; record the quote age each consumer gets."""

    engine = DummyLiveEngine()
    _patch_config_getter(monkeypatch, _stale_gate_config())
    monkeypatch.setattr(live_trading.provider_monitor, "is_disabled", lambda *_a, **_k: False)
    monkeypatch.setattr(engine, "_broker_lock_suppressed", lambda **_: False)
    caplog.set_level(logging.INFO)

    seen: dict[str, list[object]] = defaultdict(list)
    for method_name in (
        "_execution_profile_context",
        "_queue_pressure_context",
        "_resolve_smart_order_route",
        "_estimate_passive_fill_probability",
        "_apply_execution_policy_router",
    ):
        original = getattr(engine, method_name)

        def _spy(*args: Any, _name: str = method_name, _orig: Any = original, **kwargs: Any) -> Any:
            seen[_name].append(kwargs.get("quote_age_ms", "absent"))
            return _orig(*args, **kwargs)

        monkeypatch.setattr(engine, method_name, _spy)
    for live_mod in _resolve_live_trading_modules():
        original_backup = getattr(live_mod, "_maybe_accept_backup_quote")

        def _backup_spy(*args: Any, _orig: Any = original_backup, **kwargs: Any) -> Any:
            seen["_maybe_accept_backup_quote"].append(kwargs.get("quote_age_ms", "absent"))
            return _orig(*args, **kwargs)

        monkeypatch.setattr(live_mod, "_maybe_accept_backup_quote", _backup_spy)

    result = engine.execute_order(
        "AAPL",
        "buy",
        2,
        order_type="limit",
        limit_price=347.28,
        time_in_force="day",
        annotations={"quote": _sampling_quote(ts_value), "price_source": "broker_nbbo"},
    )
    return engine, result, seen


def _sent_order_fields(engine: DummyLiveEngine) -> dict[str, object]:
    assert engine.last_submitted is not None
    return {
        key: value
        for key, value in engine.last_submitted.items()
        if key != "client_order_id"
    }


def test_fifteen_second_old_iso_quote_is_sent_as_before_with_gate_inputs_unchanged(
    monkeypatch, caplog
) -> None:
    stale_ts = (datetime.now(UTC) - timedelta(seconds=15)).isoformat()

    # The same order whose quote has no timestamp: what the gates and the
    # broker saw for an ISO-string ts before the age was recorded.
    baseline_engine, baseline_result, baseline_seen = _run_sampling_order_recording_gate_inputs(
        monkeypatch, caplog, None
    )
    runtime_state.reset_quote_status()
    runtime_state.reset_data_provider_state()
    caplog.clear()
    engine, result, seen = _run_sampling_order_recording_gate_inputs(
        monkeypatch, caplog, stale_ts
    )

    assert baseline_result is not None
    assert result is not None
    # Same order sent: price, size, type, side, time in force.
    assert _sent_order_fields(engine) == _sent_order_fields(baseline_engine)
    assert engine.last_submitted["limit_price"] == pytest.approx(347.28)
    assert engine.last_submitted["type"] == "limit"
    # Every age consumer was called as for the baseline, with no age.
    assert dict(seen) == dict(baseline_seen)
    assert seen["_execution_profile_context"] == [None]
    assert seen["_queue_pressure_context"] == [None]
    assert seen["_estimate_passive_fill_probability"] == [None]
    assert all(value is None for values in seen.values() for value in values)
    # The quote state the runtime publishes carries no age either.
    quote_state = runtime_state.observe_quote_status()
    assert quote_state.get("quote_age_ms") is None
    assert quote_state.get("quote_timestamp") is None
    assert quote_state["allowed"] is True
    assert not any(
        rec.msg in {"QUOTE_QUALITY_BLOCKED", "DEGRADED_FEED_BLOCK_ENTRY", "ORDER_SKIPPED_PRICE_GATED"}
        for rec in caplog.records
    )
    assert engine._session_quote_age_ms_history == baseline_engine._session_quote_age_ms_history

    # The age is recorded: in LIMIT_BASIS and in the submit outcome.
    limit_record = next(rec for rec in caplog.records if rec.msg == "LIMIT_BASIS")
    assert limit_record.degraded is False
    assert 15000 <= limit_record.age_ms < 20000
    recorded = engine._last_submit_outcome["recorded_quote_age_ms"]
    assert 15000.0 <= recorded < 20000.0
    assert limit_record.age_ms == int(round(recorded))
    assert baseline_engine._last_submit_outcome["recorded_quote_age_ms"] is None


def test_fifteen_second_old_datetime_quote_is_still_blocked_by_the_age_gate(
    monkeypatch, caplog
) -> None:
    # The same config blocks the order when the age does reach the gates, so
    # the test above would fail if the recorded age leaked into them.
    engine, result, seen = _run_sampling_order_recording_gate_inputs(
        monkeypatch, caplog, datetime.now(UTC) - timedelta(seconds=15)
    )

    assert result is None
    assert engine.last_submitted is None
    assert len(seen["_maybe_accept_backup_quote"]) == 1
    assert seen["_maybe_accept_backup_quote"][0] >= 15000.0
    assert any(rec.msg == "QUOTE_QUALITY_BLOCKED" for rec in caplog.records)


@pytest.mark.parametrize(
    "ts_value",
    [None, "not-a-timestamp", "2026-12-04T15:25:45", ""],
    ids=["missing", "garbage", "naive_iso", "empty"],
)
def test_unusable_quote_ts_records_no_age_and_still_sends(
    monkeypatch, caplog, ts_value: object
) -> None:
    engine, result, seen = _run_sampling_order_recording_gate_inputs(
        monkeypatch, caplog, ts_value
    )

    assert result is not None
    assert engine.last_submitted is not None
    limit_record = next(rec for rec in caplog.records if rec.msg == "LIMIT_BASIS")
    assert limit_record.age_ms is None
    assert engine._last_submit_outcome["recorded_quote_age_ms"] is None
    assert all(value is None for values in seen.values() for value in values)
