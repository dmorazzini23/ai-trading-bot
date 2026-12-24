from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from ai_trading.core import bot_engine
from ai_trading.core import submit_runtime
from ai_trading.runtime.artifacts import resolve_runtime_artifact_path
from ai_trading.runtime.paper_sampling import (
    PaperSamplingDecision,
    reserve_paper_sampling_order,
)


class _DummyExecEngine:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.skips: list[dict[str, object]] = []
        self._last_submit_outcome: dict[str, object] = {}

    def execute_order(
        self,
        symbol: str,
        side: object,
        qty: int,
        *,
        price: float | None = None,
        **kwargs: object,
    ) -> object:
        self.calls.append(
            {
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "price": price,
                "kwargs": dict(kwargs),
            }
        )
        return SimpleNamespace(id="broker-order-1")

    def _skip_submit(self, **kwargs: object) -> None:
        payload = dict(kwargs)
        self.skips.append(payload)
        self._last_submit_outcome = {
            "status": "skipped",
            "reason": payload.get("reason"),
            "detail": payload.get("detail"),
        }


def _reset_submit_state(monkeypatch) -> None:
    monkeypatch.setattr(bot_engine.state, "running", False, raising=False)
    monkeypatch.setattr(bot_engine.state, "cycle_submit_compaction", set(), raising=False)
    monkeypatch.setattr(bot_engine.state, "pretrade_rate_limiter", None, raising=False)
    monkeypatch.setattr(bot_engine.state, "dependency_breakers", None, raising=False)
    monkeypatch.setattr(bot_engine.state, "auth_forbidden_cooldowns", {}, raising=False)
    setattr(bot_engine.state, "_oms_ledger", None)


def _base_cfg(**overrides: object) -> SimpleNamespace:
    payload = {
        "seed": "phase2-seed",
        "rth_only": False,
        "allow_extended": True,
        "quote_max_age_ms": 0,
        "execution_require_realtime_nbbo": False,
        "ledger_enabled": False,
    }
    payload.update(overrides)
    return SimpleNamespace(**payload)


def test_submit_order_non_netting_path_uses_shared_pretrade_block(monkeypatch) -> None:
    engine = _DummyExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    stale_quote_ts = datetime.now(UTC) - timedelta(seconds=30)

    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(
        bot_engine,
        "_resolve_trading_config",
        lambda _ctx: _base_cfg(quote_max_age_ms=5),
    )
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.0,
            101.0,
            100.0,
            100.0,
            stale_quote_ts,
        ),
    )

    order = bot_engine.submit_order(ctx, "AAPL", 1, "buy", price=100.0)

    assert order is None
    assert engine.calls == []
    assert engine.skips
    assert engine.skips[-1]["reason"] == "STALE_QUOTE_BLOCK"


def test_submit_order_records_auth_forbidden_cooldown_on_none_result(monkeypatch) -> None:
    class _ForbiddenExecEngine(_DummyExecEngine):
        def execute_order(
            self,
            symbol: str,
            side: object,
            qty: int,
            *,
            price: float | None = None,
            **kwargs: object,
        ) -> object | None:
            self.calls.append(
                {
                    "symbol": symbol,
                    "side": side,
                    "qty": qty,
                    "price": price,
                    "kwargs": dict(kwargs),
                }
            )
            self._last_submit_outcome = {
                "status": "skipped",
                "reason": "AUTH_BROKER_HALT_FORBIDDEN_PROVIDER",
            }
            return None

    engine = _ForbiddenExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    fresh_quote_ts = datetime.now(UTC)

    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: _base_cfg())
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.99,
            100.01,
            100.0,
            100.0,
            fresh_quote_ts,
        ),
    )

    first = bot_engine.submit_order(ctx, "AAPL", 1, "buy", price=100.0)
    second = bot_engine.submit_order(ctx, "AAPL", 1, "buy", price=100.0)

    assert first is None
    assert second is None
    assert len(engine.calls) == 1
    assert engine.skips
    assert engine.skips[-1]["reason"] == "AUTH_BROKER_HALT_FORBIDDEN_COOLDOWN"
    cooldowns = getattr(bot_engine.state, "auth_forbidden_cooldowns", {})
    assert ("AAPL", "buy") in cooldowns


def test_submit_order_does_not_record_rejected_broker_object(monkeypatch) -> None:
    class _RejectedExecEngine(_DummyExecEngine):
        def execute_order(
            self,
            symbol: str,
            side: object,
            qty: int,
            *,
            price: float | None = None,
            **kwargs: object,
        ) -> object:
            self.calls.append(
                {
                    "symbol": symbol,
                    "side": side,
                    "qty": qty,
                    "price": price,
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(id="broker-order-rejected", status="rejected")

    recorded: list[object] = []

    class _Ledger:
        def record(self, entry: object) -> None:
            recorded.append(entry)

    engine = _RejectedExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))

    _reset_submit_state(monkeypatch)
    setattr(bot_engine.state, "_oms_ledger", _Ledger())
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: _base_cfg(ledger_enabled=True))
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.9,
            100.1,
            100.0,
            100.1,
            datetime.now(UTC),
        ),
    )

    order = bot_engine.submit_order(ctx, "AAPL", 1, "buy", price=100.0)

    assert order is None
    assert len(engine.calls) == 1
    assert recorded == []


def test_submit_order_releases_paper_sampling_slot_when_broker_rejects(
    monkeypatch,
    tmp_path,
) -> None:
    class _RejectedExecEngine(_DummyExecEngine):
        def execute_order(
            self,
            symbol: str,
            side: object,
            qty: int,
            *,
            price: float | None = None,
            **kwargs: object,
        ) -> object:
            self.calls.append(
                {
                    "symbol": symbol,
                    "side": side,
                    "qty": qty,
                    "price": price,
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(id="broker-order-rejected", status="rejected")

    cfg = _base_cfg(
        paper_sampling_enabled=True,
        paper_sampling_allowed_symbols=("AAPL", "AMZN"),
        paper_sampling_max_trades_per_day=1,
        paper_sampling_max_notional_per_order=350.0,
        execution_mode="paper",
        paper=True,
        alpaca_base_url="https://paper-api.alpaca.markets",
        launch_profile="paper_trade",
    )
    engine = _RejectedExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.9,
            100.1,
            100.0,
            100.1,
            datetime.now(UTC),
        ),
    )

    rejected = bot_engine.submit_order(ctx, "AAPL", 1, "buy", price=100.0)
    accepted = reserve_paper_sampling_order(
        cfg,
        symbol="AMZN",
        side="buy",
        qty=1,
        price=100.0,
        now=datetime.now(UTC),
    )

    assert rejected is None
    assert accepted.allowed is True
    state_path = resolve_runtime_artifact_path(
        "runtime/paper_sampling_state_latest.json",
        default_relative="runtime/paper_sampling_state_latest.json",
    )
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    assert payload["count"] == 1
    assert payload["by_symbol"] == {"AMZN": 1}


def test_submit_order_refuses_rule_sampler_order_without_paper_sampling(
    monkeypatch,
    tmp_path,
) -> None:
    engine = _DummyExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    cfg = _base_cfg(
        paper_sampling_enabled=False,
        execution_mode="paper",
        paper=True,
        alpaca_base_url="https://paper-api.alpaca.markets",
        launch_profile="paper_trade",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.9,
            100.1,
            100.0,
            100.1,
            datetime.now(UTC),
        ),
    )

    result = bot_engine.submit_order(
        ctx,
        "AAPL",
        1,
        "buy",
        price=100.0,
        metadata={"evidence_partition": "rule_paper_sampling"},
    )

    assert result is None
    assert engine.calls == []
    assert [skip.get("reason") for skip in engine.skips] == [
        "RULE_SAMPLER_REQUIRES_PAPER_SAMPLING"
    ]


def test_submit_order_releases_exact_sampling_reservation_token(monkeypatch) -> None:
    class _RejectedExecEngine(_DummyExecEngine):
        def execute_order(
            self,
            symbol: str,
            side: object,
            qty: int,
            *,
            price: float | None = None,
            **kwargs: object,
        ) -> object:
            self.calls.append(
                {
                    "symbol": symbol,
                    "side": side,
                    "qty": qty,
                    "price": price,
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(id="broker-rejected", status="rejected")

    engine = _RejectedExecEngine()
    released: list[dict[str, object]] = []
    quote_ts = datetime.now(UTC)
    cfg = _base_cfg(
        paper_sampling_enabled=True,
        paper_sampling_allowed_symbols=("AAPL", "AMZN", "MSFT"),
        paper_sampling_max_trades_per_day=12,
        paper_sampling_max_notional_per_order=750.0,
        execution_mode="paper",
        paper=True,
        alpaca_base_url="https://paper-api.alpaca.markets",
        launch_profile="paper_trade",
    )
    reservation = PaperSamplingDecision(
        enabled=True,
        allowed=True,
        qty=1,
        reason="OK",
        details={"reservation_token": "reservation-exact-1"},
    )

    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.9,
            100.1,
            100.0,
            100.0,
            quote_ts,
        ),
    )
    monkeypatch.setattr(
        submit_runtime,
        "reserve_paper_sampling_order",
        lambda *_args, **_kwargs: reservation,
    )
    monkeypatch.setattr(
        submit_runtime,
        "release_paper_sampling_order",
        lambda *_args, **kwargs: released.append(dict(kwargs)),
    )

    order = bot_engine.submit_order(
        SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: [])),
        "AAPL",
        1,
        "buy",
        price=100.0,
        correlation_id="opp-submit-aapl",
        source_timestamp=quote_ts - timedelta(minutes=1),
        decision_ts=quote_ts - timedelta(seconds=30),
        metadata={"session_regime": "opening", "market_regime": "sideways"},
    )

    assert order is None
    assert released == [
        {
            "symbol": "AAPL",
            "side": "buy",
            "consumes_daily_slot": True,
            "reservation_token": "reservation-exact-1",
        }
    ]
    engine_kwargs = engine.calls[0]["kwargs"]
    assert engine_kwargs["correlation_id"] == "opp-submit-aapl"
    assert engine_kwargs["paper_sampling_reservation_token"] == "reservation-exact-1"
    assert engine_kwargs["metadata"]["paper_sampling_reservation_token"] == (
        "reservation-exact-1"
    )
    assert engine_kwargs["metadata"]["session_regime"] == "opening"
    assert engine._last_submit_outcome["paper_sampling"] == {
        "evaluated": True,
        "enabled": True,
        "allowed": True,
        "evaluation_reason": "OK",
        "reserved": True,
        "admitted": False,
        "released": True,
        "consumes_daily_slot": True,
        "requested_qty": 1,
        "adjusted_qty": 1,
        "reservation_reason": "OK",
        "reservation_token": "reservation-exact-1",
        "release_reason": "broker_status:rejected",
    }


def test_submit_order_forces_opening_paper_sample_to_passive_day_limit(
    monkeypatch,
    tmp_path,
) -> None:
    engine = _DummyExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    cfg = _base_cfg(
        paper_sampling_enabled=True,
        paper_sampling_allowed_symbols=("AAPL", "AMZN", "MSFT"),
        paper_sampling_max_trades_per_day=12,
        paper_sampling_max_notional_per_order=750.0,
        paper_sampling_passive_only=True,
        execution_mode="paper",
        paper=True,
        alpaca_base_url="https://paper-api.alpaca.markets",
        launch_profile="paper_trade",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.9,
            100.1,
            100.0,
            100.0,
            datetime.now(UTC),
        ),
    )

    order = bot_engine.submit_order(ctx, "MSFT", 3, "buy", price=100.0)

    assert order is not None
    assert len(engine.calls) == 1
    call = engine.calls[0]
    assert call["qty"] == 1
    kwargs = call["kwargs"]
    assert kwargs["order_type"] == "limit"
    assert kwargs["limit_price"] == 99.9
    assert kwargs["time_in_force"] == "day"
    annotations = kwargs["annotations"]
    assert annotations["paper_sampling_policy"] == "passive_only"
    assert annotations["paper_sampling_order_type"] == "limit"
    assert annotations["paper_sampling_time_in_force"] == "day"
    assert annotations["paper_sampling_limit_price"] == 99.9


def test_submit_order_does_not_reserve_sampling_quota_before_hard_pretrade_acceptance(
    monkeypatch,
    tmp_path,
) -> None:
    engine = _DummyExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    cfg = _base_cfg(
        quote_max_age_ms=5,
        paper_sampling_enabled=True,
        paper_sampling_allowed_symbols=("AAPL", "AMZN", "MSFT"),
        paper_sampling_max_trades_per_day=12,
        paper_sampling_max_notional_per_order=750.0,
        paper_sampling_passive_only=True,
        execution_mode="paper",
        paper=True,
        alpaca_base_url="https://paper-api.alpaca.markets",
        launch_profile="paper_trade",
    )

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.9,
            100.1,
            100.0,
            100.0,
            datetime.now(UTC) - timedelta(seconds=30),
        ),
    )

    order = bot_engine.submit_order(ctx, "AAPL", 1, "buy", price=100.0)

    assert order is None
    assert engine.calls == []
    assert engine.skips[-1]["reason"] == "STALE_QUOTE_BLOCK"
    state_path = tmp_path / "runtime" / "paper_sampling_state_latest.json"
    assert not state_path.exists()


def test_submit_order_propagates_generated_identity_to_execution_engine(monkeypatch) -> None:
    engine = _DummyExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    fresh_quote_ts = datetime.now(UTC)

    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: _base_cfg())
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.99,
            100.01,
            100.0,
            100.0,
            fresh_quote_ts,
        ),
    )

    order = bot_engine.submit_order(
        ctx,
        "AAPL",
        2,
        "buy",
        price=100.0,
        annotations={"strategy_label": "non-netting-phase2"},
    )

    assert order is not None
    assert engine.calls
    kwargs = engine.calls[0]["kwargs"]
    assert isinstance(kwargs, dict)
    assert isinstance(kwargs.get("client_order_id"), str)
    assert kwargs["client_order_id"]
    assert isinstance(kwargs.get("decision_trace_id"), str)
    assert kwargs["decision_trace_id"]
    assert kwargs["metadata"]["decision_trace_id"] == kwargs["decision_trace_id"]
    assert kwargs["annotations"]["strategy_label"] == "non-netting-phase2"
    assert getattr(order, "client_order_id", None) == kwargs["client_order_id"]


def test_submit_order_ignores_stale_ledger_when_disabled(monkeypatch) -> None:
    engine = _DummyExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    fresh_quote_ts = datetime.now(UTC)

    _reset_submit_state(monkeypatch)
    setattr(bot_engine.state, "_oms_ledger", object())
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: _base_cfg())
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.99,
            100.01,
            100.0,
            100.0,
            fresh_quote_ts,
        ),
    )

    first = bot_engine.submit_order(ctx, "AAPL", 1, "buy", price=100.0)
    second = bot_engine.submit_order(ctx, "AAPL", 1, "buy", price=100.0)

    assert first is not None
    assert second is not None
    assert len(engine.calls) == 2
    assert getattr(bot_engine.state, "_oms_ledger", None) is None


def test_submit_order_paper_sampling_cap_does_not_block_reducing_sell(
    monkeypatch,
    tmp_path,
) -> None:
    engine = _DummyExecEngine()
    ctx = SimpleNamespace(
        market_data=None,
        api=SimpleNamespace(list_positions=lambda: []),
        position_map={"AMZN": SimpleNamespace(qty="1", side="long")},
    )
    fresh_quote_ts = datetime.now(UTC)

    cfg = _base_cfg(
        paper_sampling_enabled=True,
        paper_sampling_allowed_symbols=("AAPL", "AMZN"),
        paper_sampling_max_trades_per_day=1,
        paper_sampling_max_notional_per_order=350.0,
        execution_mode="paper",
        paper=True,
        alpaca_base_url="https://paper-api.alpaca.markets",
        launch_profile="paper_trade",
    )
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    _reset_submit_state(monkeypatch)
    reserve_paper_sampling_order(
        cfg,
        symbol="AMZN",
        side="buy",
        qty=1,
        price=100.0,
        now=datetime(2026, 5, 14, 13, 35, tzinfo=UTC),
    )
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            267.3,
            267.34,
            267.32,
            267.32,
            fresh_quote_ts,
        ),
    )

    order = bot_engine.submit_order(ctx, "AMZN", 1, "sell", price=267.32)

    assert order is not None
    assert engine.calls
    assert engine.skips == []
    kwargs = engine.calls[0]["kwargs"]
    assert kwargs["closing_position"] is True
    assert kwargs["reduce_only"] is True
    assert kwargs["annotations"]["paper_sampling_consumes_daily_slot"] is False
    assert "order_type" not in kwargs
    assert "limit_price" not in kwargs
    assert "time_in_force" not in kwargs
    state_path = resolve_runtime_artifact_path(
        "runtime/paper_sampling_state_latest.json",
        default_relative="runtime/paper_sampling_state_latest.json",
    )
    assert state_path.read_text(encoding="utf-8").count('"count":1') == 1


def test_submit_order_defaults_opening_nbbo_requirement_when_cfg_missing(monkeypatch) -> None:
    engine = _DummyExecEngine()
    ctx = SimpleNamespace(
        market_data=None,
        api=SimpleNamespace(list_positions=lambda: []),
        execution_mode="live",
    )
    fresh_quote_ts = datetime.now(UTC)

    _reset_submit_state(monkeypatch)
    monkeypatch.setenv("EXECUTION_MODE", "live")
    monkeypatch.setenv("AI_TRADING_ENABLE_NON_NETTING_LIVE_EXECUTION", "1")
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(
        bot_engine,
        "_resolve_trading_config",
        lambda _ctx: SimpleNamespace(
            seed="phase2-seed",
            rth_only=False,
            allow_extended=True,
            quote_max_age_ms=0,
            ledger_enabled=False,
        ),
    )
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "yahoo",
            99.99,
            100.01,
            100.0,
            100.0,
            fresh_quote_ts,
        ),
    )

    order = bot_engine.submit_order(
        ctx,
        "AAPL",
        1,
        "buy",
        price=100.0,
        opening_trade=True,
    )

    assert order is None
    assert engine.calls == []
    assert engine.skips
    assert engine.skips[-1]["reason"] == "NBBO_REQUIRED_OPENING_SKIP"


def test_account_risk_metrics_measure_loss_from_prior_close_and_intraday_peak():
    from datetime import UTC, datetime

    from ai_trading.core.execution_guards import account_risk_metrics

    account = SimpleNamespace(equity="10100", last_equity="10000")
    be = SimpleNamespace(
        state=SimpleNamespace(),
        safe_alpaca_get_account=lambda _ctx: account,
        logger=SimpleNamespace(warning=lambda *a, **k: None),
    )
    ctx = SimpleNamespace(api=SimpleNamespace(get_account=lambda: account))
    now = datetime(2026, 11, 9, 15, 0, tzinfo=UTC)

    first = account_risk_metrics(be, ctx, now=now)
    assert first["daily_loss_abs"] == 0.0
    assert first["intraday_drawdown"] == 0.0

    account.equity = "9595"
    later = account_risk_metrics(be, ctx, now=now)
    assert later["daily_loss_abs"] == pytest.approx(405.0)
    assert later["daily_loss_pct"] == pytest.approx(0.0405)
    assert later["intraday_drawdown"] == pytest.approx(505.0 / 10100.0)


def test_account_risk_metrics_are_empty_when_account_unavailable():
    from datetime import UTC, datetime

    from ai_trading.core.execution_guards import account_risk_metrics

    be = SimpleNamespace(state=SimpleNamespace(), safe_alpaca_get_account=lambda _ctx: None)
    ctx = SimpleNamespace(api=SimpleNamespace(get_account=lambda: None))

    metrics = account_risk_metrics(be, ctx, now=datetime(2026, 11, 9, 15, 0, tzinfo=UTC))

    assert metrics == {"daily_loss_pct": None, "daily_loss_abs": None, "intraday_drawdown": None}


class _WrappedBrokerOrderEngine(_DummyExecEngine):
    """Returns the broker order wrapped the way the live engine's result is."""

    def execute_order(
        self,
        symbol: str,
        side: object,
        qty: int,
        *,
        price: float | None = None,
        **kwargs: object,
    ) -> object:
        super().execute_order(symbol, side, qty, price=price, **kwargs)
        from ai_trading.execution.engine import ExecutionResult

        broker_order = SimpleNamespace(
            id="broker-order-9",
            client_order_id=kwargs.get("client_order_id"),
            status="pending_new",
            qty=str(qty),
            limit_price=str(kwargs.get("limit_price")),
        )
        return ExecutionResult(broker_order, "pending_new", 0.0, float(qty), None)


def _run_passive_limit_entry(
    monkeypatch, tmp_path, *, price_sources: dict[str, str] | None = None
) -> tuple[_WrappedBrokerOrderEngine, list[object]]:
    recorded: list[object] = []
    # The last recorded price source per symbol decides using_fallback_price;
    # pin it rather than inherit whatever an earlier test left behind.
    monkeypatch.setattr(bot_engine, "_PRICE_SOURCE", dict(price_sources or {}))

    class _Ledger:
        def seen_client_order_id(self, _client_order_id: str) -> bool:
            return False

        def record(self, entry: object) -> None:
            recorded.append(entry)

    engine = _WrappedBrokerOrderEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    cfg = _base_cfg(
        ledger_enabled=True,
        paper_sampling_enabled=True,
        paper_sampling_allowed_symbols=("AAPL", "AMZN", "MSFT"),
        paper_sampling_max_trades_per_day=12,
        paper_sampling_max_notional_per_order=750.0,
        paper_sampling_passive_only=True,
        execution_mode="paper",
        paper=True,
        alpaca_base_url="https://paper-api.alpaca.markets",
        launch_profile="paper_trade",
    )
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    _reset_submit_state(monkeypatch)
    setattr(bot_engine.state, "_oms_ledger", _Ledger())
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            99.9,
            100.1,
            100.0,
            100.0,
            datetime.now(UTC),
        ),
    )

    order = bot_engine.submit_order(
        ctx,
        "MSFT",
        3,
        "buy",
        price=100.0,
        source_timestamp="2026-11-20T15:00:00+00:00",
    )
    assert order is not None
    return engine, recorded


def test_passive_limit_entry_broker_call_is_unchanged_by_ledger_recording(
    monkeypatch, tmp_path
) -> None:
    # Pins every argument of the order handed to the execution engine for a
    # representative opening limit entry; the same assertions hold on the
    # commit before the recording fixes (5ab134e86).
    engine, _ = _run_passive_limit_entry(monkeypatch, tmp_path)

    assert len(engine.calls) == 1
    call = engine.calls[0]
    assert call["symbol"] == "MSFT"
    assert call["side"] == bot_engine.CoreOrderSide.BUY
    assert call["qty"] == 1
    assert call["price"] == 100.0
    kwargs = call["kwargs"]
    assert sorted(kwargs) == [
        "annotations",
        "client_order_id",
        "correlation_id",
        "decision_trace_id",
        "decision_ts",
        "limit_price",
        "metadata",
        "order_type",
        "paper_sampling_reservation_token",
        "price_hint",
        "quote_timestamp",
        "source_timestamp",
        "time_in_force",
    ]
    assert kwargs["order_type"] == "limit"
    assert kwargs["limit_price"] == 99.9
    assert kwargs["time_in_force"] == "day"
    assert kwargs["price_hint"] == 100.0
    assert kwargs["source_timestamp"] == "2026-11-20T15:00:00+00:00"
    assert kwargs["client_order_id"] == kwargs["decision_trace_id"]
    assert kwargs["client_order_id"] == "9aae8454127fee12"
    assert kwargs["annotations"]["price_source"] == "unknown"
    assert "using_fallback_price" not in kwargs["annotations"]


def test_passive_limit_entry_broker_call_with_fallback_price_source(
    monkeypatch, tmp_path
) -> None:
    # Same entry while the symbol's last price came from a non-primary
    # source: the engine call gains exactly using_fallback_price=True; the
    # same assertions hold on the commit before the recording fixes.
    engine, _ = _run_passive_limit_entry(
        monkeypatch, tmp_path, price_sources={"MSFT": "yahoo"}
    )

    assert len(engine.calls) == 1
    call = engine.calls[0]
    assert (call["symbol"], call["qty"], call["price"]) == ("MSFT", 1, 100.0)
    kwargs = call["kwargs"]
    assert sorted(kwargs) == [
        "annotations",
        "client_order_id",
        "correlation_id",
        "decision_trace_id",
        "decision_ts",
        "limit_price",
        "metadata",
        "order_type",
        "paper_sampling_reservation_token",
        "price_hint",
        "quote_timestamp",
        "source_timestamp",
        "time_in_force",
        "using_fallback_price",
    ]
    assert kwargs["using_fallback_price"] is True
    assert kwargs["annotations"]["using_fallback_price"] is True
    assert kwargs["annotations"]["price_source"] == "yahoo"
    assert kwargs["order_type"] == "limit"
    assert kwargs["limit_price"] == 99.9
    assert kwargs["time_in_force"] == "day"
    assert kwargs["client_order_id"] == "9aae8454127fee12"


def test_submit_runtime_ledger_row_records_the_sent_order(monkeypatch, tmp_path) -> None:
    engine, recorded = _run_passive_limit_entry(monkeypatch, tmp_path)

    assert len(recorded) == 1
    entry = recorded[0]
    assert entry.client_order_id == engine.calls[0]["kwargs"]["client_order_id"]
    assert entry.broker_order_id == "broker-order-9"
    assert entry.qty == 1.0
    assert entry.requested_qty == 3.0
    assert entry.limit_price == 99.9
    assert entry.limit_price_source == "broker_order"


def test_submit_runtime_ledger_limit_is_intent_or_null_never_reference_price() -> None:
    from ai_trading.core.execution_intent import ExecutionIntentContext

    recorded: list[object] = []

    class _Ledger:
        def record(self, entry: object) -> None:
            recorded.append(entry)

    intent = SimpleNamespace(
        symbol="AAPL",
        side="buy",
        bar_ts=datetime(2026, 11, 20, 15, 0, tzinfo=UTC),
        limit_price=348.985,
    )
    context = ExecutionIntentContext(
        client_order_id="cid-1",
        decision_trace_id="cid-1",
        correlation_id="opp-1",
        decision_timestamp=datetime(2026, 11, 20, 15, 5, tzinfo=UTC),
        source_timestamp=datetime(2026, 11, 20, 15, 0, tzinfo=UTC),
        quote_timestamp=None,
        pretrade_intent=intent,  # type: ignore[arg-type]
        order_lineage_metadata={},
        order_annotations={},
    )
    for intended, expected, source in ((349.0, 349.0, "intent"), (None, None, None)):
        submit_runtime._record_order_ledger_submission(
            _Ledger(),
            intent_context=context,
            order=SimpleNamespace(id="broker-1", status="new"),
            qty=1,
            requested_qty=2,
            intended_limit_price=intended,
            now=datetime(2026, 11, 20, 15, 5, 1, tzinfo=UTC),
        )
        entry = recorded[-1]
        assert entry.limit_price == expected
        assert entry.limit_price_source == source
        assert entry.qty == 1.0
        assert entry.requested_qty == 2.0


def _arrival_quote(bid: float, ask: float) -> dict[str, object]:
    """The netting prelude's arrival quote, as it reaches ``annotations``."""

    return {
        "bid": bid,
        "ask": ask,
        "midpoint": (bid + ask) / 2.0,
        "source": "broker_nbbo",
        "synthetic": False,
    }


def _run_sampling_buy_with_two_quotes(
    monkeypatch,
    tmp_path,
    *,
    arrival: dict[str, object] | None,
    pricing_bid: float,
    pricing_ask: float,
    price: float = 100.0,
    sampling: bool = True,
    engine: _DummyExecEngine | None = None,
) -> tuple[_DummyExecEngine, object, list[dict[str, object]]]:
    """Submit an opening buy whose caller quote and submit-time quote differ.

    ``arrival`` is the quote the caller (the netting prelude) recorded and
    passes in ``annotations["quote"]``; ``_resolve_order_quote_basis`` returns
    the submit-time quote the passive limit is priced from.
    """

    engine = engine if engine is not None else _DummyExecEngine()
    reservations: list[dict[str, object]] = []
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    sampling_cfg: dict[str, object] = {}
    if sampling:
        sampling_cfg = {
            "paper_sampling_enabled": True,
            "paper_sampling_allowed_symbols": ("AAPL", "AMZN", "MSFT"),
            "paper_sampling_max_trades_per_day": 12,
            "paper_sampling_max_notional_per_order": 750.0,
            "paper_sampling_passive_only": True,
        }
    cfg = _base_cfg(
        execution_mode="paper",
        paper=True,
        alpaca_base_url="https://paper-api.alpaca.markets",
        launch_profile="paper_trade",
        **sampling_cfg,
    )
    real_reserve = submit_runtime.reserve_paper_sampling_order

    def _recording_reserve(*args: object, **kwargs: object) -> object:
        reservations.append(dict(kwargs))
        return real_reserve(*args, **kwargs)

    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(submit_runtime, "reserve_paper_sampling_order", _recording_reserve)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            pricing_bid,
            pricing_ask,
            (pricing_bid + pricing_ask) / 2.0,
            pricing_ask,
            datetime.now(UTC),
        ),
    )
    annotations = {"quote": dict(arrival)} if arrival is not None else None
    order = bot_engine.submit_order(
        ctx,
        "AAPL",
        1,
        "buy",
        price=price,
        client_order_id="cid-two-quotes",
        annotations=annotations,
    )
    return engine, order, reservations


@pytest.mark.parametrize("sampling", [True, False])
def test_prepare_report_before_pricing_only_for_passive_paper(monkeypatch, tmp_path, sampling):
    events = []
    engine = _DummyExecEngine()
    monkeypatch.setattr(
        engine, "prepare_paper_entry_report", lambda symbol: events.append(symbol), raising=False,
    )
    original = submit_runtime._resolve_execution_intent_context

    def observe(*args, **kwargs):
        quote = bot_engine._resolve_order_quote_basis

        def pricing(*a, **k):
            events.append("quote")
            return quote(*a, **k)

        monkeypatch.setattr(bot_engine, "_resolve_order_quote_basis", pricing)
        return original(*args, **kwargs)

    monkeypatch.setattr(submit_runtime, "_resolve_execution_intent_context", observe)
    _run_sampling_buy_with_two_quotes(
        monkeypatch, tmp_path, arrival=_arrival_quote(99.99, 100.01),
        pricing_bid=99.99, pricing_ask=100.01, sampling=sampling, engine=engine,
    )
    assert events == (["AAPL", "quote"] if sampling else ["quote"])


def test_cooldown_during_history_preparation_blocks_entry(monkeypatch, tmp_path):
    engine = _DummyExecEngine()

    def prepare(symbol):
        monkeypatch.setattr(
            bot_engine, "_auth_forbidden_cooldown_remaining_seconds", lambda *a, **k: 60.0,
        )

    monkeypatch.setattr(engine, "prepare_paper_entry_report", prepare, raising=False)
    _, order, reservations = _run_sampling_buy_with_two_quotes(
        monkeypatch, tmp_path, arrival=_arrival_quote(99.99, 100.01),
        pricing_bid=99.99, pricing_ask=100.01, engine=engine,
    )
    assert order is None and not reservations and not engine.calls
    assert engine.skips[-1]["reason"] == "AUTH_BROKER_HALT_FORBIDDEN_COOLDOWN"


def _assert_sent_and_recorded_at(
    engine: _DummyExecEngine, *, bid: float, ask: float
) -> None:
    assert len(engine.calls) == 1
    kwargs = engine.calls[0]["kwargs"]
    assert kwargs["order_type"] == "limit"
    assert kwargs["limit_price"] == bid
    annotations = kwargs["annotations"]
    assert annotations["paper_sampling_limit_price"] == bid
    # The engine reads annotations["quote"] as the order's quote (LIMIT_BASIS
    # and its quote state); it is the quote the limit was priced from.
    assert annotations["quote"]["bid"] == bid
    assert annotations["quote"]["ask"] == ask
    assert engine._last_submit_outcome["paper_sampling_quote_at_submit"] == {
        "client_order_id": "cid-two-quotes",
        "bid": bid,
        "ask": ask,
    }


def _assert_quote_disagreement_skip(
    engine: _DummyExecEngine,
    order: object,
    reservations: list[dict[str, object]],
    tmp_path,
) -> dict[str, object]:
    assert order is None
    assert engine.calls == []
    # The skip returns before the sampling slot is reserved.
    assert reservations == []
    assert not (tmp_path / "runtime" / "paper_sampling_state_latest.json").exists()
    skip = engine.skips[-1]
    assert skip["reason"] == "PAPER_SAMPLING_PASSIVE_QUOTE_BLOCK"
    assert skip["detail"] == "quote_disagrees_with_arrival"
    context = skip["context"]
    assert isinstance(context, dict)
    assert context["quote_check"] == "quote_disagrees_with_arrival"
    assert context["paper_sampling"]["reserved"] is False
    return context


def test_passive_sample_priced_from_the_recorded_quote_when_both_agree(
    monkeypatch, tmp_path
) -> None:
    engine, order, reservations = _run_sampling_buy_with_two_quotes(
        monkeypatch,
        tmp_path,
        arrival=_arrival_quote(347.28, 347.36),
        pricing_bid=347.28,
        pricing_ask=347.36,
        price=347.30,
    )

    assert order is not None
    assert len(reservations) == 1
    _assert_sent_and_recorded_at(engine, bid=347.28, ask=347.36)


class _AgeRecordingExecEngine(_DummyExecEngine):
    """Ends a sent order as the live engine does, naming its quote's age."""

    def __init__(self, recorded_quote_age_ms: float | None) -> None:
        super().__init__()
        self._recorded_quote_age_ms = recorded_quote_age_ms

    def execute_order(self, *args: object, **kwargs: object) -> object:
        order = super().execute_order(*args, **kwargs)  # type: ignore[arg-type]
        self._last_submit_outcome = {
            "status": "submitted",
            "reason": None,
            "recorded_quote_age_ms": self._recorded_quote_age_ms,
        }
        return order


@pytest.mark.parametrize(
    ("recorded_quote_age_ms", "expected"),
    [(15234.5, 15234.5), (-120.0, -120.0), (None, None), (float("nan"), None)],
    ids=["stale", "clock_skew", "no_age", "nan"],
)
def test_passive_sample_records_the_engine_quote_age_without_changing_the_order(
    monkeypatch,
    tmp_path,
    recorded_quote_age_ms: float | None,
    expected: float | None,
) -> None:
    engine, order, _ = _run_sampling_buy_with_two_quotes(
        monkeypatch,
        tmp_path,
        arrival=_arrival_quote(347.28, 347.36),
        pricing_bid=347.28,
        pricing_ask=347.36,
        price=347.30,
        engine=_AgeRecordingExecEngine(recorded_quote_age_ms),
    )

    assert order is not None
    kwargs = engine.calls[0]["kwargs"]
    assert kwargs["order_type"] == "limit"
    assert kwargs["limit_price"] == 347.28
    assert kwargs["time_in_force"] == "day"
    assert engine.calls[0]["qty"] == 1
    quote = kwargs["annotations"]["quote"]
    # The engine's gates skip this string ts; only the recorded age reads it.
    assert isinstance(quote["ts"], str)
    assert "recorded_quote_age_ms" not in quote
    quote_at_submit = engine._last_submit_outcome["paper_sampling_quote_at_submit"]
    if expected is None:
        assert quote_at_submit == {
            "client_order_id": "cid-two-quotes",
            "bid": 347.28,
            "ask": 347.36,
        }
    else:
        assert quote_at_submit == {
            "client_order_id": "cid-two-quotes",
            "bid": 347.28,
            "ask": 347.36,
            "quote_age_ms": expected,
        }


def test_passive_sample_within_tolerance_records_the_quote_it_was_priced_from(
    monkeypatch, tmp_path
) -> None:
    # 347.10 is 5.2 bps under the recorded 347.28 bid: sent at 347.10, and
    # the order's recorded quote is 347.10 / 347.18, not 347.28 / 347.36.
    engine, order, reservations = _run_sampling_buy_with_two_quotes(
        monkeypatch,
        tmp_path,
        arrival=_arrival_quote(347.28, 347.36),
        pricing_bid=347.10,
        pricing_ask=347.18,
        price=347.30,
    )

    assert order is not None
    assert len(reservations) == 1
    _assert_sent_and_recorded_at(engine, bid=347.10, ask=347.18)


def test_passive_sample_skipped_when_pricing_bid_far_below_recorded_bid(
    monkeypatch, tmp_path
) -> None:
    # December 4 AAPL: priced at 344.99 against a recorded 347.28 / 347.36.
    engine, order, reservations = _run_sampling_buy_with_two_quotes(
        monkeypatch,
        tmp_path,
        arrival=_arrival_quote(347.28, 347.36),
        pricing_bid=344.99,
        pricing_ask=345.07,
        price=347.30,
    )

    context = _assert_quote_disagreement_skip(engine, order, reservations, tmp_path)
    assert context["pricing_bid"] == 344.99
    assert context["pricing_ask"] == 345.07
    assert context["arrival_bid"] == 347.28
    assert context["arrival_ask"] == 347.36
    assert context["pricing_bid_vs_arrival_bps"] == pytest.approx(-65.941027)
    assert context["tolerance_bps"] == 10.0


def test_passive_sample_skipped_when_pricing_bid_far_above_recorded_bid(
    monkeypatch, tmp_path
) -> None:
    # 100.11 is 11 bps over the recorded 100.00 bid but under its 100.50 ask.
    engine, order, reservations = _run_sampling_buy_with_two_quotes(
        monkeypatch,
        tmp_path,
        arrival=_arrival_quote(100.00, 100.50),
        pricing_bid=100.11,
        pricing_ask=100.21,
    )

    context = _assert_quote_disagreement_skip(engine, order, reservations, tmp_path)
    assert context["pricing_bid_vs_arrival_bps"] == pytest.approx(11.0)


def test_passive_sample_sent_when_pricing_bid_ticks_up_to_recorded_ask(
    monkeypatch, tmp_path
) -> None:
    # Sampled names quote a cent wide: a one-cent uptick (0.43 bps) puts the
    # pricing bid on the recorded ask. It is inside the band, so it is sent
    # like a flat or one-cent-down move, at the bid it was priced from.
    engine, order, reservations = _run_sampling_buy_with_two_quotes(
        monkeypatch,
        tmp_path,
        arrival=_arrival_quote(230.00, 230.01),
        pricing_bid=230.01,
        pricing_ask=230.02,
        price=230.0,
    )

    assert order is not None
    assert engine.skips == []
    assert len(reservations) == 1
    _assert_sent_and_recorded_at(engine, bid=230.01, ask=230.02)


def test_passive_sample_leaves_the_callers_annotations_unchanged(
    monkeypatch, tmp_path
) -> None:
    engine = _DummyExecEngine()
    ctx = SimpleNamespace(market_data=None, api=SimpleNamespace(list_positions=lambda: []))
    cfg = _base_cfg(
        execution_mode="paper",
        paper=True,
        alpaca_base_url="https://paper-api.alpaca.markets",
        launch_profile="paper_trade",
        paper_sampling_enabled=True,
        paper_sampling_allowed_symbols=("AAPL", "AMZN", "MSFT"),
        paper_sampling_max_trades_per_day=12,
        paper_sampling_max_notional_per_order=750.0,
        paper_sampling_passive_only=True,
    )
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    _reset_submit_state(monkeypatch)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(
        bot_engine,
        "_resolve_order_quote_basis",
        lambda *_args, **_kwargs: (
            "broker_nbbo",
            347.10,
            347.18,
            347.14,
            347.18,
            datetime.now(UTC),
        ),
    )
    caller_quote = _arrival_quote(347.28, 347.36)
    caller_annotations: dict[str, object] = {
        "quote": caller_quote,
        "strategy_label": "netting",
    }

    order = submit_runtime.submit_order_runtime(
        ctx,
        "AAPL",
        1,
        "buy",
        price=347.30,
        client_order_id="cid-two-quotes",
        annotations=caller_annotations,
    )

    assert order is not None
    assert engine.calls[0]["kwargs"]["annotations"]["quote"]["bid"] == 347.10
    # The caller's mapping and its nested quote still hold what it passed.
    assert caller_annotations == {
        "quote": _arrival_quote(347.28, 347.36),
        "strategy_label": "netting",
    }
    assert caller_annotations["quote"] is caller_quote
    assert caller_quote == _arrival_quote(347.28, 347.36)


@pytest.mark.parametrize(
    ("pricing_bid", "allowed"),
    [
        (100.10, True),
        (99.90, True),
        (100.1001, False),
        (99.8999, False),
    ],
    ids=["plus_10_bps", "minus_10_bps", "just_over_plus_10", "just_over_minus_10"],
)
def test_passive_sample_quote_tolerance_boundary_allows_exactly_10_bps(
    monkeypatch, tmp_path, pricing_bid: float, allowed: bool
) -> None:
    engine, order, reservations = _run_sampling_buy_with_two_quotes(
        monkeypatch,
        tmp_path,
        arrival=_arrival_quote(100.00, 100.50),
        pricing_bid=pricing_bid,
        pricing_ask=pricing_bid + 0.10,
    )

    if allowed:
        assert order is not None
        assert len(reservations) == 1
        _assert_sent_and_recorded_at(engine, bid=pricing_bid, ask=pricing_bid + 0.10)
    else:
        _assert_quote_disagreement_skip(engine, order, reservations, tmp_path)


def test_passive_sample_without_a_recorded_quote_prices_from_its_own_quote(
    monkeypatch, tmp_path
) -> None:
    # Only one usable quote: no comparison, priced and recorded as before.
    engine, order, reservations = _run_sampling_buy_with_two_quotes(
        monkeypatch,
        tmp_path,
        arrival=None,
        pricing_bid=344.99,
        pricing_ask=345.07,
        price=345.0,
    )

    assert order is not None
    assert len(reservations) == 1
    _assert_sent_and_recorded_at(engine, bid=344.99, ask=345.07)


def test_non_sampling_order_is_unaffected_by_the_passive_quote_check(
    monkeypatch, tmp_path
) -> None:
    engine, order, _ = _run_sampling_buy_with_two_quotes(
        monkeypatch,
        tmp_path,
        arrival=_arrival_quote(347.28, 347.36),
        pricing_bid=344.99,
        pricing_ask=345.07,
        price=347.30,
        sampling=False,
    )

    assert order is not None
    assert engine.skips == []
    assert len(engine.calls) == 1
    kwargs = engine.calls[0]["kwargs"]
    assert "limit_price" not in kwargs
    assert "order_type" not in kwargs
    # The caller's quote still wins the annotation merge, as before.
    assert kwargs["annotations"]["quote"] == _arrival_quote(347.28, 347.36)
    assert "paper_sampling_quote_at_submit" not in engine._last_submit_outcome
