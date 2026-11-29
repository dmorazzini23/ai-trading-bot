"""The netting path enforces the account loss and drawdown budgets end to end.

One netting order runs through the real submit prelude, the real
``execute_netting_submission`` and the real ``submit_order_runtime``, each
with the real ``safe_validate_pretrade``. Only the broker account (equity and
prior-close equity), quotes and the execution engine are fakes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from zoneinfo import ZoneInfo

import pytest

from ai_trading.core import bot_engine
from ai_trading.core.errors import ErrorCategory
from ai_trading.core.netting_submit_execution import execute_netting_submission
from ai_trading.core.netting_submit_prelude import prepare_netting_submit_prelude
from ai_trading.oms.pretrade import safe_validate_pretrade
from ai_trading.risk.liquidity_regime import LiquidityFeatures, LiquidityRegime

_PEAK_ATTR = "_pretrade_equity_peak"


@pytest.fixture(autouse=True)
def _fresh_equity_peak() -> Iterator[None]:
    # bot_engine.state is a lazy proxy without __delattr__, so monkeypatch
    # cannot undo setting an attribute it did not have.
    previous = getattr(bot_engine.state, _PEAK_ATTR, None)
    setattr(bot_engine.state, _PEAK_ATTR, None)
    yield
    setattr(bot_engine.state, _PEAK_ATTR, previous)


class _Engine:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._last_submit_outcome: dict[str, Any] = {}

    def execute_order(self, symbol: str, side: object, qty: int, **kwargs: Any) -> Any:
        self.calls.append({"symbol": symbol, "side": side, "qty": qty, **kwargs})
        return SimpleNamespace(id="broker-order-1", status="accepted")

    def _skip_submit(self, **kwargs: Any) -> None:
        self._last_submit_outcome = {"status": "skipped", **kwargs}


class _Breakers:
    def allow(self, dep: str) -> bool:
        return True

    def open_reason(self, dep: str) -> str | None:
        return None

    def record_success(self, dep: str) -> None:
        return None

    def record_failure(self, dep: str, info: object) -> None:
        return None


def _cfg(**limits: float) -> SimpleNamespace:
    payload: dict[str, Any] = {
        "seed": "seed",
        "rth_only": False,
        "allow_extended": True,
        "quote_max_age_ms": 0,
        "execution_require_realtime_nbbo": False,
        "ledger_enabled": False,
        "execution_mode": "paper",
        # Every budget off unless the test turns it on.
        "intraday_drawdown_limit": 0.0,
        "daily_loss_limit_pct": 0.0,
        "daily_loss_limit": 0.0,
        "daily_loss_limit_abs": 0.0,
    }
    payload.update(limits)
    return SimpleNamespace(**payload)


def _patch_bot_engine(
    monkeypatch: pytest.MonkeyPatch, *, cfg: SimpleNamespace, engine: _Engine, quote: tuple[Any, ...]
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "paper")
    monkeypatch.setenv("AI_TRADING_DAILY_RISK_BUDGET_ENABLED", "1")
    monkeypatch.setattr(bot_engine.state, "running", False, raising=False)
    monkeypatch.setattr(bot_engine.state, "pretrade_rate_limiter", None, raising=False)
    monkeypatch.setattr(bot_engine.state, "auth_forbidden_cooldowns", {}, raising=False)
    setattr(bot_engine.state, "_oms_ledger", None)
    monkeypatch.setattr(bot_engine, "_exec_engine", engine)
    monkeypatch.setattr(bot_engine, "market_is_open", lambda: True)
    monkeypatch.setattr(bot_engine, "_kill_switch_active", lambda _cfg: (False, None))
    monkeypatch.setattr(bot_engine, "_resolve_trading_config", lambda _ctx: cfg)
    monkeypatch.setattr(bot_engine, "_resolve_order_quote_basis", lambda *_a, **_k: quote)


def _run_netting_order(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cfg: SimpleNamespace,
    account: Any,
    side: str = "buy",
    delta_shares: int = 1,
    current_shares: int = 0,
    get_account: Callable[[], Any] | None = None,
    urgent_exit: bool = False,
    protective_exit: bool = False,
    prelude_validate_func: Callable[..., Any] = safe_validate_pretrade,
) -> tuple[Any, Any, _Engine]:
    engine = _Engine()
    positions: dict[str, Any] = {}
    if current_shares:
        positions["AAPL"] = SimpleNamespace(
            qty=str(abs(current_shares)), side="long" if current_shares > 0 else "short"
        )
    runtime = SimpleNamespace(
        market_data=None,
        api=SimpleNamespace(
            get_account=get_account or (lambda: account),
            list_positions=lambda: [],
        ),
        position_map=positions,
        execution_engine=engine,
    )
    now = datetime.now(UTC)
    quote = ("broker_nbbo", 99.99, 100.01, 100.0, 100.0, now)

    _patch_bot_engine(monkeypatch, cfg=cfg, engine=engine, quote=quote)
    rate_limiter = bot_engine._pretrade_rate_limiter(bot_engine.state)
    # The live cycle's state is the service's own BotState, not bot_engine.state.
    cycle_state = SimpleNamespace(halt_trading=False, halt_reason="")
    opening_trade = abs(current_shares + delta_shares) > abs(current_shares)

    prelude = prepare_netting_submit_prelude(
        state=cycle_state,
        runtime=runtime,
        cfg=cfg,
        now=now,
        symbol="AAPL",
        side=side,
        price=100.0,
        delta_shares=delta_shares,
        current_shares=float(current_shares),
        bar_ts=now - timedelta(minutes=1),
        liq_features=LiquidityFeatures(rolling_volume=1_000_000.0, spread_bps=2.0, volatility_proxy=1.0),
        liq_regime=LiquidityRegime.NORMAL,
        net_target=SimpleNamespace(proposals=[]),
        slo_derisk_details={},
        symbol_snapshot={},
        execution_model_lineage={},
        correlation_id="opp-1",
        event_risk_near=False,
        opening_trade=opening_trade,
        portfolio_optimizer_enabled=False,
        portfolio_optimizer=None,
        portfolio_optimizer_openings_only=False,
        positions={},
        portfolio_optimizer_market_data={},
        portfolio_optimizer_context={},
        ledger=None,
        rate_limiter=rate_limiter,
        breakers=_Breakers(),
        kill_switch_active=False,
        urgent_exit=urgent_exit,
        protective_exit=protective_exit,
        gate_name_is_halt_noise_func=lambda gate: False,
        resolve_order_quote_basis_func=lambda *_a, **_k: quote,
        portfolio_optimizer_allows_trade_func=lambda **_k: (True, {}),
        auth_forbidden_cooldown_remaining_seconds_func=lambda *_a, **_k: 0.0,
        safe_validate_pretrade_func=prelude_validate_func,
        get_sector_func=lambda symbol: "TECH",
    )
    if prelude.blocked_reason:
        return prelude, None, engine
    context = prelude.execution_intent_context
    assert context is not None
    submission = execute_netting_submission(
        **cast(
            Any,
            {
                "runtime": runtime,
                "state": cycle_state,
                "symbol": "AAPL",
                "side": side,
                "price": 100.0,
                "delta_shares": delta_shares,
                "now": now,
                "net_target": SimpleNamespace(
                    bar_ts=now - timedelta(minutes=1),
                    proposals=[],
                    target_shares=current_shares + delta_shares,
                ),
                "approval": SimpleNamespace(expected_net_edge_bps=12.0),
                "intent": context.pretrade_intent,
                "client_order_id": context.client_order_id,
                "decision_trace_id_for_order": context.decision_trace_id,
                "model_id_for_order": "",
                "model_version_for_order": "",
                "config_snapshot_hash_for_order": "",
                "dataset_hash_for_order": "",
                "feature_version_for_order": "",
                "model_artifact_hash_for_order": "",
                "policy_hash_for_order": "",
                "order_annotations": dict(context.order_annotations),
                "order_lineage_metadata": dict(context.order_lineage_metadata),
                "submit_arrival_price": prelude.submit_arrival_price,
                "submit_bid_at_arrival": prelude.submit_bid_at_arrival,
                "submit_ask_at_arrival": prelude.submit_ask_at_arrival,
                "submit_mid_at_arrival": prelude.submit_mid_at_arrival,
                "submit_quote_source": prelude.submit_quote_source,
                "limit_price": prelude.exit_limit_price,
                "urgent_exit": urgent_exit,
                "protective_exit": protective_exit,
                "candidate_expected_net_edge": {},
                "candidate_expected_capture": {},
                "ledger": None,
                "quarantine_enabled": False,
                "quarantine_manager": None,
                "extract_order_value_func": lambda order, *keys: getattr(order, keys[0], None),
                "extract_order_fill_timestamp_func": lambda order: None,
                "normalize_order_status_token_func": lambda status: str(status or "").lower(),
                "safe_float": lambda value: float(value) if value is not None else None,
                "has_persistable_fill_func": lambda **_k: False,
                "normalize_submitted_order_func": lambda order, **_k: SimpleNamespace(
                    status_text="accepted", broker_order_id="broker-order-1"
                ),
                "record_successful_submission_func": lambda **_k: None,
                "build_order_metrics_and_tca_func": lambda **_k: ({}, None),
                "submit_order_func": bot_engine.submit_order,
                "classify_exception_func": lambda exc, **_k: SimpleNamespace(
                    reason_code="BROKER_SUBMIT_ERROR", category=ErrorCategory.ORDER_REJECTED
                ),
                "handle_error_func": lambda *_a, **_k: None,
                "trigger_quarantine_func": lambda **_k: None,
                "cancel_all_open_orders_oms_func": lambda _runtime: None,
                "resolve_submit_none_reason_func": bot_engine._resolve_submit_none_reason,
                "record_auth_forbidden_cooldown_func": lambda *_a, **_k: None,
                "get_regime_signal_profile_func": lambda: "normal",
                "normalize_quote_source_token_func": lambda token: token,
                "resolve_quote_proxy_source_func": lambda **_k: None,
                "resolved_tca_path_func": lambda: "runtime/tca.jsonl",
                "write_tca_record_func": lambda *_a, **_k: None,
                "session_bucket_from_ts_func": lambda ts: "rth",
                "compute_attribution_metrics_func": lambda **_k: {},
                "logger": SimpleNamespace(warning=lambda *_a, **_k: None, info=lambda *_a, **_k: None),
                "breakers": _Breakers(),
            },
        )
    )
    return prelude, submission, engine


def _blocked_reason(prelude: Any, submission: Any) -> str | None:
    if prelude.blocked_reason:
        return str(prelude.blocked_reason)
    if submission is not None and submission.status == "blocked":
        return str(submission.terminal_reason)
    return None


# (limits, equity, expected gate); prior close is 10,000 and the intraday peak
# starts there, so drawdown equals the daily loss unless a higher peak is seeded.
_BUDGET_CASES = [
    pytest.param({"intraday_drawdown_limit": 0.06}, "9399", "INTRADAY_DRAWDOWN_BLOCK", id="drawdown-over"),
    pytest.param({"intraday_drawdown_limit": 0.06}, "9401", None, id="drawdown-just-under"),
    pytest.param({"daily_loss_limit_pct": 0.05}, "9500", "DAILY_RISK_BUDGET_BLOCK", id="loss-pct-at-limit"),
    pytest.param({"daily_loss_limit_pct": 0.05}, "9501", None, id="loss-pct-just-under"),
    pytest.param({"daily_loss_limit_abs": 150.0}, "9850", "DAILY_RISK_BUDGET_BLOCK", id="loss-abs-at-limit"),
    pytest.param({"daily_loss_limit_abs": 150.0}, "9851", None, id="loss-abs-just-under"),
]


@pytest.mark.parametrize(("limits", "equity", "expected_gate"), _BUDGET_CASES)
def test_netting_entry_reaches_broker_only_inside_account_budgets(
    monkeypatch: pytest.MonkeyPatch,
    limits: dict[str, float],
    equity: str,
    expected_gate: str | None,
) -> None:
    account = SimpleNamespace(id="acct", equity=equity, last_equity="10000")

    prelude, submission, engine = _run_netting_order(monkeypatch, cfg=_cfg(**limits), account=account)

    assert _blocked_reason(prelude, submission) == expected_gate
    assert len(engine.calls) == (0 if expected_gate else 1)


def test_netting_entry_is_blocked_by_drawdown_from_an_intraday_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    account = SimpleNamespace(id="acct", equity="9860", last_equity="10000")
    session_day = datetime.now(UTC).astimezone(ZoneInfo("America/New_York")).date()
    setattr(bot_engine.state, _PEAK_ATTR, (session_day, 10_500.0))

    prelude, submission, engine = _run_netting_order(
        monkeypatch,
        cfg=_cfg(intraday_drawdown_limit=0.06, daily_loss_limit_pct=0.05),
        account=account,
    )

    assert _blocked_reason(prelude, submission) == "INTRADAY_DRAWDOWN_BLOCK"
    assert engine.calls == []


def test_netting_exit_reaches_broker_past_every_account_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    account = SimpleNamespace(id="acct", equity="9000", last_equity="10000")

    prelude, submission, engine = _run_netting_order(
        monkeypatch,
        cfg=_cfg(intraday_drawdown_limit=0.06, daily_loss_limit_pct=0.05, daily_loss_limit_abs=150.0),
        account=account,
        side="sell",
        delta_shares=-5,
        current_shares=10,
    )

    assert _blocked_reason(prelude, submission) is None
    assert len(engine.calls) == 1


@pytest.mark.parametrize(
    ("limits", "equity", "expected_gate"),
    [case for case in _BUDGET_CASES if case.values[2] is not None],
)
def test_netting_prelude_blocks_entry_outside_account_budgets(
    monkeypatch: pytest.MonkeyPatch,
    limits: dict[str, float],
    equity: str,
    expected_gate: str,
) -> None:
    account = SimpleNamespace(id="acct", equity=equity, last_equity="10000")

    prelude, _, engine = _run_netting_order(monkeypatch, cfg=_cfg(**limits), account=account)

    assert prelude.blocked_reason == expected_gate
    assert prelude.blocked_metrics is not None
    assert engine.calls == []


def _counting(account: Any) -> tuple[Callable[[], Any], list[int]]:
    reads: list[int] = []

    def _get_account() -> Any:
        reads.append(1)
        return account

    return _get_account, reads


def test_prelude_reading_reaches_the_submit_check_without_a_second_broker_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    account = SimpleNamespace(id="acct", equity="9900", last_equity="10000")
    get_account, reads = _counting(account)

    prelude, submission, engine = _run_netting_order(
        monkeypatch,
        cfg=_cfg(intraday_drawdown_limit=0.06, daily_loss_limit_pct=0.05, daily_loss_limit_abs=150.0),
        account=account,
        get_account=get_account,
    )

    context = prelude.execution_intent_context
    assert context is not None
    intent = context.pretrade_intent
    assert intent.daily_loss_abs == pytest.approx(100.0)
    assert intent.daily_loss_pct == pytest.approx(0.01)
    assert intent.intraday_drawdown == pytest.approx(0.01)
    assert _blocked_reason(prelude, submission) is None
    assert len(engine.calls) == 1
    # The account reading never reaches the broker call.
    assert "account_risk" not in engine.calls[0]
    assert len(reads) == 1


def test_account_read_failure_keeps_the_budgets_unenforced_and_the_order_flowing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from ai_trading.oms import pretrade

    monkeypatch.setattr(pretrade, "_UNAVAILABLE_RISK_METRICS_LOGGED", set())
    reads: list[int] = []

    def _failing_get_account() -> Any:
        reads.append(1)
        raise RuntimeError("account endpoint down")

    with caplog.at_level("WARNING"):
        prelude, submission, engine = _run_netting_order(
            monkeypatch,
            cfg=_cfg(intraday_drawdown_limit=0.06, daily_loss_limit_pct=0.05, daily_loss_limit_abs=150.0),
            account=None,
            get_account=_failing_get_account,
        )

    context = prelude.execution_intent_context
    assert context is not None
    intent = context.pretrade_intent
    assert (intent.daily_loss_pct, intent.daily_loss_abs, intent.intraday_drawdown) == (None, None, None)
    assert _blocked_reason(prelude, submission) is None
    assert len(engine.calls) == 1
    # Without a prelude reading the submit check tries the account itself.
    assert len(reads) == 2
    messages = [record.getMessage() for record in caplog.records]
    assert messages.count("PRETRADE_ACCOUNT_RISK_UNAVAILABLE") == 2
    assert {
        "PRETRADE_RISK_METRIC_UNAVAILABLE | metric=drawdown",
        "PRETRADE_RISK_METRIC_UNAVAILABLE | metric=daily_loss_pct",
        "PRETRADE_RISK_METRIC_UNAVAILABLE | metric=daily_loss_abs",
    } <= set(messages)
    assert getattr(bot_engine.state, _PEAK_ATTR) is None


def test_intraday_peak_follows_each_order_reading_once(monkeypatch: pytest.MonkeyPatch) -> None:
    account = SimpleNamespace(id="acct", equity="10200", last_equity="10000")
    get_account, reads = _counting(account)
    cfg = _cfg(intraday_drawdown_limit=0.06)
    session_day = datetime.now(UTC).astimezone(ZoneInfo("America/New_York")).date()

    _run_netting_order(monkeypatch, cfg=cfg, account=account, get_account=get_account)
    assert getattr(bot_engine.state, _PEAK_ATTR) == (session_day, 10_200.0)

    account.equity = "9580"
    prelude, submission, engine = _run_netting_order(
        monkeypatch, cfg=cfg, account=account, get_account=get_account
    )

    # 620 / 10,200 is past 6% from the intraday peak, though only 4.2% from the close.
    assert prelude.blocked_reason == "INTRADAY_DRAWDOWN_BLOCK"
    assert prelude.blocked_metrics is not None
    assert prelude.blocked_metrics["pretrade"]["intraday_drawdown"] == pytest.approx(620.0 / 10_200.0)
    assert getattr(bot_engine.state, _PEAK_ATTR) == (session_day, 10_200.0)
    assert len(reads) == 2


def test_repeated_reading_leaves_the_intraday_peak_unchanged() -> None:
    from ai_trading.core.execution_guards import account_risk_metrics

    account = SimpleNamespace(equity="9700", last_equity="10000")
    be = SimpleNamespace(
        state=SimpleNamespace(),
        safe_alpaca_get_account=lambda _ctx: account,
        logger=SimpleNamespace(warning=lambda *a, **k: None),
    )
    ctx = SimpleNamespace(api=SimpleNamespace(get_account=lambda: account))
    now = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)

    first = account_risk_metrics(be, ctx, now=now)
    second = account_risk_metrics(be, ctx, now=now)

    assert first == second
    assert be.state._pretrade_equity_peak == (now.astimezone(ZoneInfo("America/New_York")).date(), 10_000.0)
