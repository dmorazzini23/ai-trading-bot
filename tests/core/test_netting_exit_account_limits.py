"""Exits are never held back by the account loss and drawdown budgets.

With the intraday drawdown, daily loss percent and daily loss amount budgets
all breached, an order that only reduces a position (urgent exit, protective
backstop exit, full close of a long, buy-to-cover of a short) must pass the
prelude check and the submit check and reach the engine. An order that
increases a short is an entry and must be blocked by the first budget gate.

The harness is the one in ``test_netting_pretrade_account_risk``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from ai_trading.core import submit_runtime
from ai_trading.oms.pretrade import safe_validate_pretrade
from tests.core.test_netting_pretrade_account_risk import (
    _blocked_reason,
    _cfg,
    _Engine,
    _fresh_equity_peak,  # noqa: F401  (autouse fixture)
    _patch_bot_engine,
    _run_netting_order,
)

# Prior close 10,000, equity 9,000: drawdown 10% (limit 6%), daily loss 10%
# (limit 5%) and 1,000 (limit 150). Every budget is breached.
_BREACHED_ACCOUNT = {"id": "acct", "equity": "9000", "last_equity": "10000"}
_ALL_LIMITS = {
    "intraday_drawdown_limit": 0.06,
    "daily_loss_limit_pct": 0.05,
    "daily_loss_limit_abs": 150.0,
}


def _breached_account() -> SimpleNamespace:
    return SimpleNamespace(**_BREACHED_ACCOUNT)


class _Recorder:
    """Wraps ``safe_validate_pretrade`` and keeps each intent and verdict."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, bool, str]] = []

    def __call__(self, intent: Any, **kwargs: Any) -> tuple[bool, str, dict[str, Any]]:
        allowed, reason, details = safe_validate_pretrade(intent, **kwargs)
        self.calls.append((intent, allowed, reason))
        return allowed, reason, details


def _run(
    monkeypatch: pytest.MonkeyPatch,
    **kwargs: Any,
) -> tuple[Any, Any, _Engine, _Recorder, _Recorder]:
    prelude_checks = _Recorder()
    submit_checks = _Recorder()
    monkeypatch.setattr(submit_runtime, "safe_validate_pretrade", submit_checks)
    prelude, submission, engine = _run_netting_order(
        monkeypatch,
        cfg=_cfg(**_ALL_LIMITS),
        account=_breached_account(),
        prelude_validate_func=prelude_checks,
        **kwargs,
    )
    return prelude, submission, engine, prelude_checks, submit_checks


def _assert_budgets_were_breached(intent: Any) -> None:
    assert intent.intraday_drawdown == pytest.approx(0.10)
    assert intent.daily_loss_pct == pytest.approx(0.10)
    assert intent.daily_loss_abs == pytest.approx(1000.0)


_EXIT_CASES = [
    pytest.param(
        {"side": "sell", "delta_shares": -5, "current_shares": 10, "urgent_exit": True, "protective_exit": True},
        id="protective-backstop-exit-of-long",
    ),
    pytest.param(
        {"side": "buy", "delta_shares": 5, "current_shares": -10, "urgent_exit": True, "protective_exit": True},
        id="protective-backstop-exit-of-short",
    ),
    pytest.param(
        {"side": "sell", "delta_shares": -5, "current_shares": 10, "urgent_exit": True},
        id="urgent-exit-not-protective",
    ),
    pytest.param(
        {"side": "sell", "delta_shares": -10, "current_shares": 10, "urgent_exit": True},
        id="full-close-of-long-urgent",
    ),
    pytest.param(
        {"side": "sell", "delta_shares": -10, "current_shares": 10},
        id="full-close-of-long-no-exit-flags",
    ),
    pytest.param(
        {"side": "buy", "delta_shares": 10, "current_shares": -10, "urgent_exit": True},
        id="full-cover-of-short-urgent",
    ),
    pytest.param(
        {"side": "buy", "delta_shares": 4, "current_shares": -10},
        id="partial-buy-to-cover-of-short",
    ),
]


@pytest.mark.parametrize("order", _EXIT_CASES)
def test_exits_pass_both_checks_and_reach_the_engine_with_every_budget_breached(
    monkeypatch: pytest.MonkeyPatch, order: dict[str, Any]
) -> None:
    prelude, submission, engine, prelude_checks, submit_checks = _run(monkeypatch, **order)

    assert _blocked_reason(prelude, submission) is None
    assert len(engine.calls) == 1
    assert engine.calls[0]["qty"] == abs(order["delta_shares"])

    # Both real checks ran, saw the breached account, and both allowed the order.
    assert len(submit_checks.calls) == 1
    for checks in (prelude_checks, submit_checks):
        intent, allowed, reason = checks.calls[-1]
        assert allowed is True, reason
        assert intent.opening_trade is False
        _assert_budgets_were_breached(intent)
    # The cycle's exit decision reaches the submit-time check as well.
    submit_intent = submit_checks.calls[0][0]
    assert submit_intent.urgent_exit is bool(order.get("urgent_exit"))
    assert submit_intent.protective_exit is bool(order.get("protective_exit"))


@pytest.mark.parametrize(
    "order",
    [
        pytest.param({"side": "sell", "delta_shares": -5, "current_shares": -10}, id="add-to-short"),
        pytest.param(
            {"side": "sell", "delta_shares": -5, "current_shares": -10, "urgent_exit": True, "protective_exit": True},
            id="add-to-short-carrying-stale-exit-flags",
        ),
        pytest.param({"side": "sell", "delta_shares": -5, "current_shares": 0}, id="open-short-from-flat"),
        pytest.param({"side": "buy", "delta_shares": 5, "current_shares": 10}, id="add-to-long"),
    ],
)
def test_order_that_increases_a_short_or_a_long_is_an_entry_blocked_by_the_budgets(
    monkeypatch: pytest.MonkeyPatch, order: dict[str, Any]
) -> None:
    prelude, submission, engine, prelude_checks, submit_checks = _run(monkeypatch, **order)

    assert prelude.blocked_reason == "INTRADAY_DRAWDOWN_BLOCK"
    assert submission is None
    assert engine.calls == []
    intent, allowed, reason = prelude_checks.calls[-1]
    assert (allowed, reason) == (False, "INTRADAY_DRAWDOWN_BLOCK")
    assert intent.opening_trade is True
    assert submit_checks.calls == []


@pytest.mark.parametrize(
    ("limits", "gate"),
    [
        ({"intraday_drawdown_limit": 0.06}, "INTRADAY_DRAWDOWN_BLOCK"),
        ({"daily_loss_limit_pct": 0.05}, "DAILY_RISK_BUDGET_BLOCK"),
        ({"daily_loss_limit_abs": 150.0}, "DAILY_RISK_BUDGET_BLOCK"),
    ],
)
def test_each_budget_alone_blocks_an_entry_but_not_a_protective_cover(
    monkeypatch: pytest.MonkeyPatch, limits: dict[str, float], gate: str
) -> None:
    cover = {
        "side": "buy",
        "delta_shares": 10,
        "current_shares": -10,
        "urgent_exit": True,
        "protective_exit": True,
    }
    prelude, submission, engine = _run_netting_order(
        monkeypatch, cfg=_cfg(**limits), account=_breached_account(), **cover
    )
    assert _blocked_reason(prelude, submission) is None
    assert len(engine.calls) == 1

    prelude, _, entry_engine = _run_netting_order(
        monkeypatch, cfg=_cfg(**limits), account=_breached_account(), side="sell", delta_shares=-5, current_shares=-10
    )
    assert prelude.blocked_reason == gate
    assert entry_engine.calls == []


# --- the submit check on its own: the prelude is bypassed ---------------------


def _direct_submit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    side: str,
    qty: int,
    current_shares: int,
    account_risk: dict[str, float | None] | None,
    **flags: Any,
) -> tuple[Any, _Engine, _Recorder]:
    engine = _Engine()
    cfg = _cfg(**_ALL_LIMITS)
    now = datetime.now(UTC)
    quote = ("broker_nbbo", 99.99, 100.01, 100.0, 100.0, now)
    _patch_bot_engine(monkeypatch, cfg=cfg, engine=engine, quote=quote)
    positions: dict[str, Any] = {}
    if current_shares:
        positions["AAPL"] = SimpleNamespace(
            qty=str(abs(current_shares)), side="long" if current_shares > 0 else "short"
        )
    ctx = SimpleNamespace(
        market_data=None,
        # A healthy account: only the supplied reading can trip the submit check.
        api=SimpleNamespace(
            get_account=lambda: SimpleNamespace(id="acct", equity="10000", last_equity="10000"),
            list_positions=lambda: [],
        ),
        position_map=positions,
        execution_engine=engine,
    )
    checks = _Recorder()
    monkeypatch.setattr(submit_runtime, "safe_validate_pretrade", checks)
    kwargs: dict[str, Any] = dict(flags)
    if account_risk is not None:
        kwargs["account_risk"] = account_risk
    result = submit_runtime.submit_order_runtime(ctx, "AAPL", qty, side, price=100.0, **kwargs)
    return result, engine, checks


_BREACHED_RISK: dict[str, float | None] = {
    "daily_loss_pct": 0.10,
    "daily_loss_abs": 1000.0,
    "intraday_drawdown": 0.10,
}


def test_submit_check_blocks_an_entry_from_the_supplied_account_risk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, engine, checks = _direct_submit(
        monkeypatch, side="buy", qty=1, current_shares=0, account_risk=dict(_BREACHED_RISK)
    )

    assert result is None
    assert engine.calls == []
    intent, allowed, reason = checks.calls[0]
    assert (allowed, reason) == (False, "INTRADAY_DRAWDOWN_BLOCK")
    # The supplied reading was judged; the healthy account was not consulted.
    assert intent.intraday_drawdown == pytest.approx(0.10)
    assert intent.daily_loss_pct == pytest.approx(0.10)
    assert intent.daily_loss_abs == pytest.approx(1000.0)


@pytest.mark.parametrize(
    ("risk", "gate"),
    [
        ({"daily_loss_pct": 0.05, "daily_loss_abs": None, "intraday_drawdown": None}, "DAILY_RISK_BUDGET_BLOCK"),
        ({"daily_loss_pct": None, "daily_loss_abs": 150.0, "intraday_drawdown": None}, "DAILY_RISK_BUDGET_BLOCK"),
        ({"daily_loss_pct": None, "daily_loss_abs": None, "intraday_drawdown": 0.0601}, "INTRADAY_DRAWDOWN_BLOCK"),
    ],
)
def test_submit_check_blocks_on_each_supplied_metric_alone(
    monkeypatch: pytest.MonkeyPatch, risk: dict[str, float | None], gate: str
) -> None:
    result, engine, checks = _direct_submit(
        monkeypatch, side="buy", qty=1, current_shares=0, account_risk=risk
    )

    assert result is None
    assert engine.calls == []
    assert checks.calls[0][1:] == (False, gate)


def test_submit_check_judges_the_supplied_reading_not_a_fresh_account_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Supplied reading is within every budget while the broker account would breach.
    engine = _Engine()
    now = datetime.now(UTC)
    _patch_bot_engine(
        monkeypatch,
        cfg=_cfg(**_ALL_LIMITS),
        engine=engine,
        quote=("broker_nbbo", 99.99, 100.01, 100.0, 100.0, now),
    )
    reads: list[int] = []

    def _get_account() -> Any:
        reads.append(1)
        return _breached_account()

    ctx = SimpleNamespace(
        market_data=None,
        api=SimpleNamespace(get_account=_get_account, list_positions=lambda: []),
        position_map={},
        execution_engine=engine,
    )
    monkeypatch.setattr(submit_runtime, "safe_validate_pretrade", _Recorder())
    submit_runtime.submit_order_runtime(
        ctx,
        "AAPL",
        1,
        "buy",
        price=100.0,
        account_risk={"daily_loss_pct": 0.0, "daily_loss_abs": 0.0, "intraday_drawdown": 0.0},
    )

    assert reads == []
    assert len(engine.calls) == 1
    assert "account_risk" not in engine.calls[0]


@pytest.mark.parametrize(
    ("order", "flags"),
    [
        pytest.param(
            {"side": "sell", "qty": 5, "current_shares": 10},
            {"urgent_exit": True, "protective_exit": True},
            id="protective-sell-of-long",
        ),
        pytest.param({"side": "sell", "qty": 10, "current_shares": 10}, {"urgent_exit": True}, id="full-close"),
        pytest.param({"side": "sell", "qty": 5, "current_shares": 10}, {}, id="plain-partial-sell"),
        pytest.param(
            {"side": "buy", "qty": 10, "current_shares": -10},
            {"urgent_exit": True, "protective_exit": True},
            id="protective-cover-of-short",
        ),
        pytest.param({"side": "buy", "qty": 4, "current_shares": -10}, {}, id="plain-partial-cover"),
    ],
)
def test_submit_check_lets_a_reducing_order_through_a_supplied_breached_reading(
    monkeypatch: pytest.MonkeyPatch, order: dict[str, Any], flags: dict[str, Any]
) -> None:
    result, engine, checks = _direct_submit(
        monkeypatch, account_risk=dict(_BREACHED_RISK), **order, **flags
    )

    assert checks.calls[0][1] is True, checks.calls[0][2]
    assert len(engine.calls) == 1
    assert result is not None
    assert checks.calls[0][0].intraday_drawdown == pytest.approx(0.10)


@pytest.mark.parametrize(
    "flags",
    [
        pytest.param({}, id="plain-sell"),
        pytest.param({"urgent_exit": True, "protective_exit": True}, id="protective-flags-on-an-add"),
    ],
)
def test_submit_check_blocks_a_short_increase_from_a_supplied_breached_reading(
    monkeypatch: pytest.MonkeyPatch, flags: dict[str, Any]
) -> None:
    result, engine, checks = _direct_submit(
        monkeypatch,
        side="sell",
        qty=5,
        current_shares=-10,
        account_risk=dict(_BREACHED_RISK),
        **flags,
    )

    assert result is None
    assert engine.calls == []
    assert checks.calls[0][1:] == (False, "INTRADAY_DRAWDOWN_BLOCK")
    # The order added to the short, so the exit flags are not honoured.
    assert checks.calls[0][0].opening_trade is True
    assert checks.calls[0][0].urgent_exit is False
    assert checks.calls[0][0].protective_exit is False

