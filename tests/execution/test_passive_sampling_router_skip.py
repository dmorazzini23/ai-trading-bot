"""The smart router leaves an explicit passive paper-sampling entry alone.

A passive sampling buy is built by the sampling submit path as a DAY limit at
the bid and annotated ``paper_sampling_policy=passive_only``. With a spread
above the router's IOC threshold the router used to turn it into an IOC at
its own limit; it now skips such an order, and other opening orders are
routed exactly as before. Each test drives the real ``execute_order`` down to
the fake broker client's ``submit_order`` call.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.trading.enums import OrderSide, TimeInForce

from ai_trading.core import submit_runtime
from tests.core.test_netting_pretrade_account_risk import (
    _cfg as _submit_cfg,
    _fresh_equity_peak,  # noqa: F401  (autouse fixture)
    _patch_bot_engine,
)
from tests.execution.test_limit_price_reaches_broker import _make_engine, _sent
from tests.runtime.test_paper_sampling import _cfg as _sampling_cfg

# A 14-cent spread on ~246 is ~5.7 bps, above the router's 5 bps IOC threshold.
_BID = 246.26
_ASK = 246.40


def _quote() -> dict[str, Any]:
    return {"bid": _BID, "ask": _ASK, "ts": datetime.now(UTC), "provider": "alpaca"}


def _passive_annotations() -> dict[str, Any]:
    return {
        "paper_sampling": True,
        "paper_sampling_policy": "passive_only",
        "paper_sampling_order_type": "limit",
        "paper_sampling_time_in_force": "day",
        "paper_sampling_limit_price": _BID,
    }


@pytest.fixture(autouse=True)
def _router_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    # Router and fill-probability defaults, independent of the developer's env.
    for name in (
        "AI_TRADING_EXECUTION_SMART_ROUTER_ENABLED",
        "AI_TRADING_EXECUTION_PROFILE_FORCE_IOC_ON_PROTECTIVE",
        "AI_TRADING_EXECUTION_PASSIVE_FILL_LOW_PROB_ACTION",
        "AI_TRADING_EXECUTION_POLICY_ROUTER_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)


def test_passive_sampling_buy_with_wide_spread_goes_out_as_day_limit_at_the_bid(
    monkeypatch, caplog
):
    engine = _make_engine(monkeypatch)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    engine.execute_order(
        "AMZN",
        "buy",
        1,
        order_type="limit",
        limit_price=_BID,
        price=246.31,
        price_hint=_ASK,
        time_in_force="day",
        client_order_id="sample-wide-1",
        quote=_quote(),
        annotations=_passive_annotations(),
    )

    request = _sent(engine)
    assert request.side == OrderSide.BUY
    assert float(request.limit_price) == pytest.approx(_BID)
    assert request.time_in_force == TimeInForce.DAY
    skips = [r for r in caplog.records if r.msg == "PAPER_SAMPLING_PASSIVE_ROUTER_SKIPPED"]
    assert len(skips) == 1
    assert skips[0].levelno == logging.INFO
    assert skips[0].symbol == "AMZN"
    assert skips[0].limit_price == pytest.approx(_BID)
    assert skips[0].time_in_force == "day"


def test_non_sampling_opening_buy_with_the_same_quote_is_still_routed_ioc(
    monkeypatch, caplog
):
    engine = _make_engine(monkeypatch)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    engine.execute_order(
        "AMZN",
        "buy",
        1,
        order_type="limit",
        limit_price=_BID,
        price=246.31,
        price_hint=_ASK,
        time_in_force="day",
        client_order_id="plain-wide-1",
        quote=_quote(),
    )

    request = _sent(engine)
    assert request.time_in_force == TimeInForce.IOC
    # The router's own limit (here its cap, the mid), not the caller's bid.
    assert float(request.limit_price) == pytest.approx(246.33)
    messages = [r.msg for r in caplog.records]
    assert "PAPER_SAMPLING_PASSIVE_ROUTER_SKIPPED" not in messages
    assert "SMART_ORDER_ROUTE_APPLIED" in messages


def test_closing_sell_annotated_passive_is_not_treated_as_a_sampling_entry(
    monkeypatch, caplog
):
    # The skip is for opening sampling entries only; a closing order never
    # reaches the router, annotated or not.
    engine = _make_engine(monkeypatch)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    engine.execute_order(
        "AMZN",
        "sell",
        1,
        price=_BID,
        price_hint=_BID,
        closing_position=True,
        reduce_only=True,
        client_order_id="close-annotated-1",
        quote=_quote(),
        annotations=_passive_annotations(),
    )

    assert float(_sent(engine).limit_price) == pytest.approx(_BID)
    messages = [r.msg for r in caplog.records]
    assert "PAPER_SAMPLING_PASSIVE_ROUTER_SKIPPED" not in messages


def _force_sample_formation_ioc(engine: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    # A low fill-probability estimate whose "skip" the sample-formation
    # override turns into an IOC.
    monkeypatch.setattr(
        engine,
        "_estimate_passive_fill_probability",
        lambda **_kwargs: (0.01, {"spread_bps": 5.7, "quote_age_ms": 0.0}),
    )
    monkeypatch.setattr(
        engine,
        "_maybe_override_passive_fill_low_prob_action_for_sample_formation",
        lambda **_kwargs: ("ioc", {"applied": True, "action_before": "skip", "action_after": "ioc"}),
    )


def test_sample_formation_ioc_does_not_touch_a_passive_sampling_entry(monkeypatch, caplog):
    engine = _make_engine(monkeypatch)
    _force_sample_formation_ioc(engine, monkeypatch)
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    engine.execute_order(
        "AMZN",
        "buy",
        1,
        order_type="limit",
        limit_price=_BID,
        price=246.31,
        price_hint=_ASK,
        time_in_force="day",
        client_order_id="sample-lowprob-1",
        quote=_quote(),
        annotations=_passive_annotations(),
    )

    request = _sent(engine)
    assert float(request.limit_price) == pytest.approx(_BID)
    assert request.time_in_force == TimeInForce.DAY
    skips = [r for r in caplog.records if r.msg == "PAPER_SAMPLING_PASSIVE_ROUTER_SKIPPED"]
    assert len(skips) == 1
    assert skips[0].suppressed_low_fill_action == "ioc"
    # The override line reports the action actually applied, not the ioc.
    overrides = [r for r in caplog.records if r.msg == "PASSIVE_FILL_SAMPLE_FORMATION_OVERRIDE"]
    assert [r.action_after for r in overrides] == ["none"]


def test_sample_formation_ioc_still_applies_to_a_non_sampling_entry(monkeypatch):
    engine = _make_engine(monkeypatch)
    _force_sample_formation_ioc(engine, monkeypatch)

    engine.execute_order(
        "AMZN",
        "buy",
        1,
        order_type="limit",
        limit_price=_BID,
        price=246.31,
        price_hint=_ASK,
        time_in_force="day",
        client_order_id="plain-lowprob-1",
        quote=_quote(),
    )

    assert _sent(engine).time_in_force == TimeInForce.IOC


# --- driven from submit_order_runtime ------------------------------------------


def _run_submit_order_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, *, sampling: bool
) -> Any:
    monkeypatch.setenv("AI_TRADING_DATA_DIR", str(tmp_path))
    engine = _make_engine(monkeypatch)
    cfg = SimpleNamespace(
        **{
            **vars(_submit_cfg()),
            **vars(_sampling_cfg(paper_sampling_max_trades_per_day=4)),
            "paper_sampling_enabled": sampling,
        }
    )
    quote = ("broker_nbbo", _BID, _ASK, 246.33, 246.33, datetime.now(UTC))
    _patch_bot_engine(monkeypatch, cfg=cfg, engine=engine, quote=quote)
    ctx = SimpleNamespace(
        market_data=None,
        api=SimpleNamespace(
            get_account=lambda: SimpleNamespace(id="acct", equity="10000", last_equity="10000"),
            list_positions=lambda: [],
        ),
        position_map={},
        execution_engine=engine,
    )
    submit_runtime.submit_order_runtime(
        ctx, "AMZN", 1, "buy", price=246.33, quote=_quote()
    )
    return engine


def test_submit_order_runtime_sends_a_passive_sampling_buy_as_a_day_limit_at_the_bid(
    monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    engine = _run_submit_order_runtime(monkeypatch, tmp_path, sampling=True)

    request = _sent(engine)
    assert request.side == OrderSide.BUY
    assert float(request.limit_price) == pytest.approx(_BID)
    assert request.time_in_force == TimeInForce.DAY
    skips = [r for r in caplog.records if r.msg == "PAPER_SAMPLING_PASSIVE_ROUTER_SKIPPED"]
    assert len(skips) == 1


def test_submit_order_runtime_routes_the_same_buy_ioc_without_paper_sampling(
    monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger="ai_trading.execution.live_trading")

    engine = _run_submit_order_runtime(monkeypatch, tmp_path, sampling=False)

    assert _sent(engine).time_in_force == TimeInForce.IOC
    messages = [r.msg for r in caplog.records]
    assert "PAPER_SAMPLING_PASSIVE_ROUTER_SKIPPED" not in messages
