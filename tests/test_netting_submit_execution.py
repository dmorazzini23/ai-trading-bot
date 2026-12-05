from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest

from ai_trading.core.errors import ErrorCategory
from ai_trading.core.netting_submit_execution import execute_netting_submission


class _BreakersStub:
    def __init__(self) -> None:
        self.successes: list[str] = []
        self.failures: list[tuple[str, object]] = []

    def record_success(self, dep: str) -> None:
        self.successes.append(dep)

    def record_failure(self, dep: str, info: object) -> None:
        self.failures.append((dep, info))

    def open_reason(self, dep: str) -> str | None:
        _ = dep
        return "BREAKER_OPEN"


def _base_kwargs() -> dict[str, Any]:
    return {
        "runtime": SimpleNamespace(),
        "state": SimpleNamespace(),
        "symbol": "AAPL",
        "side": "buy",
        "price": 100.0,
        "delta_shares": 10,
        "now": datetime(2026, 4, 19, 15, 30, tzinfo=UTC),
        "net_target": SimpleNamespace(
            bar_ts=datetime(2026, 4, 19, 15, 29, tzinfo=UTC),
            proposals=[SimpleNamespace(sleeve="alpha", target_dollars=1000.0)],
        ),
        "approval": SimpleNamespace(expected_net_edge_bps=12.5),
        "intent": SimpleNamespace(to_contract=lambda: {"symbol": "AAPL", "side": "buy"}),
        "client_order_id": "cid-1",
        "decision_trace_id_for_order": "trace-1",
        "model_id_for_order": "m1",
        "model_version_for_order": "v1",
        "config_snapshot_hash_for_order": "cfg",
        "dataset_hash_for_order": "data",
        "feature_version_for_order": "feat",
        "model_artifact_hash_for_order": "artifact",
        "policy_hash_for_order": "policy",
        "order_annotations": {"price_source": "nbbo"},
        "order_lineage_metadata": {
            "account_id": "broker-account-1",
            "account_id_source": "broker_get_account",
            "decision_trace_id": "trace-1",
            "correlation_id": "opp-netting-1",
            "source_timestamp": "2026-04-19T15:29:00+00:00",
            "session_regime": "midday",
        },
        "submit_arrival_price": 100.0,
        "submit_bid_at_arrival": 99.5,
        "submit_ask_at_arrival": 100.5,
        "submit_mid_at_arrival": 100.0,
        "submit_quote_source": "nbbo",
        "candidate_expected_net_edge": {"AAPL": 10.0},
        "candidate_expected_capture": {"AAPL": 8.0},
        "ledger": None,
        "quarantine_enabled": False,
        "quarantine_manager": None,
        "extract_order_value_func": lambda order, *keys: getattr(order, keys[0], None),
        "extract_order_fill_timestamp_func": lambda order: getattr(order, "filled_at", None),
        "normalize_order_status_token_func": lambda status: str(status or "").lower(),
        "safe_float": lambda value: float(value) if value is not None else None,
        "has_persistable_fill_func": lambda **kwargs: True,
        "normalize_submitted_order_func": lambda order, **kwargs: SimpleNamespace(status_text="filled"),
        "record_successful_submission_func": lambda **kwargs: None,
        "build_order_metrics_and_tca_func": lambda **kwargs: ({"pnl": 1.0}, {"tca": True}),
        "submit_order_func": lambda *args, **kwargs: SimpleNamespace(status="filled"),
        "classify_exception_func": lambda exc, **kwargs: SimpleNamespace(
            reason_code="BROKER_SUBMIT_ERROR",
            category=ErrorCategory.ORDER_REJECTED,
        ),
        "handle_error_func": lambda *args, **kwargs: None,
        "trigger_quarantine_func": lambda **kwargs: None,
        "cancel_all_open_orders_oms_func": lambda runtime: SimpleNamespace(cancelled=1, failed=0),
        "resolve_submit_none_reason_func": lambda runtime: "DUPLICATE_INTENT",
        "record_auth_forbidden_cooldown_func": lambda *args, **kwargs: None,
        "get_regime_signal_profile_func": lambda: "normal",
        "normalize_quote_source_token_func": lambda token: token,
        "resolve_quote_proxy_source_func": lambda **kwargs: None,
        "resolved_tca_path_func": lambda: "runtime/tca.jsonl",
        "write_tca_record_func": lambda *args, **kwargs: None,
        "session_bucket_from_ts_func": lambda ts: "rth",
        "compute_attribution_metrics_func": lambda **kwargs: {"edge": 1.0},
        "logger": SimpleNamespace(warning=lambda *args, **kwargs: None),
        "breakers": _BreakersStub(),
    }


def test_execute_netting_submission_returns_blocked_on_exception() -> None:
    kwargs = _base_kwargs()

    def _raise(*args: object, **kwargs: object) -> object:
        raise RuntimeError("boom")

    kwargs["submit_order_func"] = _raise
    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.status == "blocked"
    assert result.gates_added == ("BROKER_SUBMIT_ERROR",)
    assert result.attempted_increment == 1
    assert result.order_intent_contract == {"symbol": "AAPL", "side": "buy"}
    assert result.terminal_stage == "broker_submit"
    assert result.terminal_reason == "BROKER_SUBMIT_ERROR"


def test_sampled_receipt_preserves_requested_submitted_and_filled_quantities() -> None:
    kwargs = _base_kwargs()
    submitted: dict[str, Any] = {}

    def submit(*args: Any, **values: Any) -> Any:
        submitted.update(values)
        return SimpleNamespace(status="partially_filled")

    kwargs["submit_order_func"] = submit
    kwargs["normalize_submitted_order_func"] = lambda *args, **values: SimpleNamespace(
        status_text="partially_filled", submitted_qty=1.0, filled_qty=0.5,
    )
    result = execute_netting_submission(**kwargs)
    assert submitted["metadata"]["strategy_id"] == "alpha"
    assert submitted["metadata"]["account_id"] == "broker-account-1"
    assert submitted["metadata"]["account_id_source"] == "broker_get_account"
    assert result.order_payload["requested_qty"] == 10
    assert result.order_payload["submitted_qty"] == 1
    assert result.order_payload["qty"] == 1
    assert result.order_payload["filled_qty"] == 0.5


@pytest.mark.parametrize("submitted_qty", [None, 0.0, 1.0])
def test_journal_keeps_unknown_broker_quantity_distinct_from_intent(submitted_qty: float | None) -> None:
    from ai_trading.contracts.decisioning import OrderIntent, _derive_broker_result

    payload = {"requested_qty": 12, "submitted_qty": submitted_qty, "qty": submitted_qty,
               "side": "buy", "broker_order_id": "broker-1", "filled_qty": 0.0}
    intent = OrderIntent.from_mapping(payload, symbol="AMZN", bar_ts=None)
    record = SimpleNamespace(order=payload, gates=["OK_TRADE"], fills=[], tca={})
    result = _derive_broker_result(record, intent, provider="alpaca")
    assert intent.qty == 12
    assert result is not None
    assert result.broker_order.qty == submitted_qty


def test_execute_netting_submission_preserves_submit_outcome_detail() -> None:
    kwargs = _base_kwargs()
    kwargs["runtime"] = SimpleNamespace(
        execution_engine=SimpleNamespace(
            _last_submit_outcome={
                "status": "skipped",
                "reason": "PAPER_SAMPLING_SYMBOL_BLOCK",
                "detail": "symbol not governed",
                "context": {
                    "expected_edge_bps": 0.24,
                    "required_edge_bps": 5.05,
                    "paper_sampling": {
                        "evaluated": True,
                        "allowed": False,
                        "reserved": False,
                    }
                },
            }
        )
    )
    kwargs["submit_order_func"] = lambda *args, **call_kwargs: None
    kwargs["resolve_submit_none_reason_func"] = (
        lambda runtime: "PAPER_SAMPLING_SYMBOL_BLOCK"
    )

    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.terminal_stage == "submit_runtime"
    assert result.terminal_reason == "PAPER_SAMPLING_SYMBOL_BLOCK"
    assert result.terminal_detail == "symbol not governed"
    assert result.terminal_context["expected_edge_bps"] == 0.24
    assert result.terminal_context["required_edge_bps"] == 5.05
    assert result.terminal_context["paper_sampling"]["evaluated"] is True


def test_execute_netting_submission_returns_success_payload() -> None:
    kwargs = _base_kwargs()
    tca_kwargs: dict[str, Any] = {}
    kwargs["build_order_metrics_and_tca_func"] = lambda **call_kwargs: (
        tca_kwargs.update(call_kwargs) or ({"pnl": 1.0}, {"tca": True})
    )
    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.status == "submitted"
    assert result.gates_added == ("OK_TRADE",)
    assert result.attempted_increment == 1
    assert result.submitted_increment == 1
    assert result.order_payload is not None
    assert result.order_payload["client_order_id"] == "cid-1"
    assert result.order_payload["correlation_id"] == "opp-netting-1"
    assert result.order_payload["decision_trace_id"] == "trace-1"
    assert result.metrics == {"pnl": 1.0}
    assert result.tca_record == {"tca": True}
    assert tca_kwargs["order_lineage_metadata"]["decision_trace_id"] == "trace-1"
    assert tca_kwargs["order_lineage_metadata"]["correlation_id"] == "opp-netting-1"
    assert tca_kwargs["order_lineage_metadata"]["expected_net_edge_bps"] == pytest.approx(12.5)


def test_execute_netting_submission_gives_tca_the_order_submit_time() -> None:
    kwargs = _base_kwargs()
    tca_kwargs: dict[str, Any] = {}
    submit_window: dict[str, datetime] = {}

    def _submit_order(*args: Any, **call_kwargs: Any) -> SimpleNamespace:
        submit_window["during"] = datetime.now(UTC)
        return SimpleNamespace(status="filled")

    kwargs["submit_order_func"] = _submit_order
    kwargs["build_order_metrics_and_tca_func"] = lambda **call_kwargs: (
        tca_kwargs.update(call_kwargs) or ({}, None)
    )
    before = datetime.now(UTC)

    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.status == "submitted"
    # The cycle clock still reaches TCA as ``now``; the order's own submit
    # time is read immediately before the submit call.
    assert tca_kwargs["now"] == kwargs["now"]
    assert before <= tca_kwargs["submit_ts"] <= submit_window["during"]
    # The order carries no broker send time, so the submit path entry is used.
    assert tca_kwargs["submit_ts_source"] == "submit_path_entry"
    assert tca_kwargs["submit_attempt_ts"] == tca_kwargs["submit_ts"]


@pytest.mark.parametrize("status", ["filled", "rejected"])
def test_execute_netting_submission_gives_tca_the_engine_broker_send_time(status: str) -> None:
    kwargs = _base_kwargs()
    tca_kwargs: dict[str, Any] = {}
    broker_send: dict[str, datetime] = {}

    def _submit_order(*args: Any, **call_kwargs: Any) -> SimpleNamespace:
        # The engine runs its own checks first, then reads the clock just
        # before the broker call and carries it back on the result.
        broker_send["ts"] = datetime.now(UTC)
        return SimpleNamespace(status=status, broker_submit_ts=broker_send["ts"])

    kwargs["submit_order_func"] = _submit_order
    kwargs["normalize_submitted_order_func"] = lambda order, **_kw: SimpleNamespace(
        status_text=status, status_token=status
    )
    kwargs["build_order_metrics_and_tca_func"] = lambda **call_kwargs: (
        tca_kwargs.update(call_kwargs) or ({}, None)
    )
    before = datetime.now(UTC)

    execute_netting_submission(**cast(Any, kwargs))

    assert tca_kwargs["submit_ts"] == broker_send["ts"]
    assert tca_kwargs["submit_ts_source"] == "engine_broker_send"
    assert before <= tca_kwargs["submit_attempt_ts"] <= broker_send["ts"]
    assert tca_kwargs["now"] == kwargs["now"]


@pytest.mark.parametrize(
    "broker_submit_ts",
    [
        None,
        "2026-12-01T15:15:58.530000+00:00",
        datetime(2026, 12, 1, 15, 15, 58),
        datetime(2000, 1, 1, tzinfo=UTC),
    ],
    ids=["missing", "text", "naive", "before_submit_path"],
)
def test_execute_netting_submission_falls_back_without_usable_broker_send_time(
    broker_submit_ts: Any,
) -> None:
    kwargs = _base_kwargs()
    tca_kwargs: dict[str, Any] = {}
    kwargs["submit_order_func"] = lambda *args, **call_kwargs: SimpleNamespace(
        status="filled", broker_submit_ts=broker_submit_ts
    )
    kwargs["build_order_metrics_and_tca_func"] = lambda **call_kwargs: (
        tca_kwargs.update(call_kwargs) or ({}, None)
    )

    execute_netting_submission(**cast(Any, kwargs))

    assert tca_kwargs["submit_ts_source"] == "submit_path_entry"
    assert tca_kwargs["submit_ts"] == tca_kwargs["submit_attempt_ts"]
    assert isinstance(tca_kwargs["submit_ts"], datetime)


def test_execute_netting_submission_mirrors_expected_edge_evidence() -> None:
    kwargs = _base_kwargs()
    submitted: dict[str, Any] = {}

    def _submit_order(*args: Any, **call_kwargs: Any) -> SimpleNamespace:
        submitted.update(call_kwargs)
        return SimpleNamespace(status="filled")

    kwargs["submit_order_func"] = _submit_order

    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.status == "submitted"
    assert submitted["expected_net_edge_bps"] == pytest.approx(12.5)
    assert submitted["annotations"]["expected_net_edge_bps"] == pytest.approx(12.5)
    assert submitted["metadata"]["expected_net_edge_bps"] == pytest.approx(12.5)


def test_execute_netting_submission_marks_short_cover_reduce_only() -> None:
    kwargs = _base_kwargs()
    submitted: dict[str, Any] = {}
    kwargs["side"] = "buy"
    kwargs["delta_shares"] = 4
    kwargs["net_target"] = SimpleNamespace(
        bar_ts=datetime(2026, 4, 19, 15, 29, tzinfo=UTC),
        target_shares=0,
        proposals=[SimpleNamespace(sleeve="alpha", target_dollars=0.0)],
    )

    def _submit_order(*args: Any, **call_kwargs: Any) -> SimpleNamespace:
        submitted.update(call_kwargs)
        return SimpleNamespace(status="filled")

    kwargs["submit_order_func"] = _submit_order

    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.status == "submitted"
    assert submitted["closing_position"] is True
    assert submitted["reduce_only"] is True


def test_execute_netting_submission_marks_long_reducing_sell_reduce_only() -> None:
    kwargs = _base_kwargs()
    submitted: dict[str, Any] = {}
    kwargs["side"] = "sell"
    kwargs["delta_shares"] = -1
    kwargs["net_target"] = SimpleNamespace(
        bar_ts=datetime(2026, 4, 19, 15, 29, tzinfo=UTC),
        target_shares=0,
        proposals=[SimpleNamespace(sleeve="alpha", target_dollars=0.0)],
    )

    def _submit_order(*args: Any, **call_kwargs: Any) -> SimpleNamespace:
        submitted.update(call_kwargs)
        return SimpleNamespace(status="filled")

    kwargs["submit_order_func"] = _submit_order

    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.status == "submitted"
    assert submitted["closing_position"] is True
    assert submitted["reduce_only"] is True


def test_execute_netting_submission_does_not_count_rejected_order_as_submitted() -> None:
    kwargs = _base_kwargs()
    recorded_success: list[dict[str, Any]] = []
    tca_calls: list[dict[str, Any]] = []
    kwargs["normalize_submitted_order_func"] = lambda order, **kwargs: SimpleNamespace(
        status_text="rejected",
        status_token="rejected",
    )
    kwargs["record_successful_submission_func"] = lambda **record_kwargs: recorded_success.append(
        dict(record_kwargs)
    )
    def _build_order_metrics_and_tca(**call_kwargs: Any) -> tuple[dict[str, str], dict[str, str]]:
        tca_calls.append(dict(call_kwargs))
        return ({"tca_status": "rejected"}, {"status": "rejected"})

    kwargs["build_order_metrics_and_tca_func"] = _build_order_metrics_and_tca

    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.status == "rejected"
    assert result.gates_added == ("BROKER_ORDER_REJECTED",)
    assert result.attempted_increment == 1
    assert result.submitted_increment == 0
    assert result.metrics == {"tca_status": "rejected"}
    assert result.tca_record == {"status": "rejected"}
    assert recorded_success == []
    assert tca_calls
    assert tca_calls[0]["order_lineage_metadata"]["decision_trace_id"] == "trace-1"
    assert tca_calls[0]["order_lineage_metadata"]["expected_net_edge_bps"] == pytest.approx(12.5)


@pytest.mark.parametrize(
    ("status_token", "reason_code"),
    [
        ("failed", "BROKER_ORDER_FAILED"),
        ("error", "BROKER_ORDER_ERROR"),
    ],
)
def test_execute_netting_submission_does_not_count_failed_or_error_order_as_submitted(
    status_token: str,
    reason_code: str,
) -> None:
    kwargs = _base_kwargs()
    recorded_success: list[dict[str, Any]] = []
    cooldowns: list[dict[str, Any]] = []
    kwargs["normalize_submitted_order_func"] = lambda order, **kwargs: SimpleNamespace(
        status_text=status_token,
        status_token=status_token,
    )
    kwargs["record_successful_submission_func"] = lambda **record_kwargs: recorded_success.append(
        dict(record_kwargs)
    )
    kwargs["record_auth_forbidden_cooldown_func"] = (
        lambda *args, **call_kwargs: cooldowns.append(dict(call_kwargs))
    )

    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.status == status_token
    assert result.gates_added == (reason_code,)
    assert result.attempted_increment == 1
    assert result.submitted_increment == 0
    assert recorded_success == []
    assert cooldowns[0]["reason"] == reason_code


def test_pending_tca_row_and_ledger_agree_on_the_quantity_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # December 4 AAPL sample: the netting asked for 2 shares, the sampling
    # clamp sent 1. The ledger said qty 1 / requested 2; the pending TCA row
    # said qty 2.
    from ai_trading.core import execution_outcome

    env = {
        "AI_TRADING_TCA_ENABLED": True,
        "AI_TRADING_TCA_ALLOW_PROXY_QUOTES": True,
        "AI_TRADING_TCA_PENDING_WRITE_SEC": 60,
        "AI_TRADING_TCA_UPDATE_ON_FILL": True,
        "AI_TRADING_TCA_WRITE_PENDING_EVENTS": True,
    }
    monkeypatch.setattr(
        execution_outcome,
        "get_env",
        lambda key, default=None, *, cast=None: env.get(key, default),
    )
    ledger_rows: list[Any] = []
    tca_rows: list[dict[str, Any]] = []
    kwargs = _base_kwargs()
    kwargs["delta_shares"] = 2
    kwargs["state"] = SimpleNamespace(
        last_order_bar_ts={}, last_order_client_id={}, turnover_dollars={}
    )
    kwargs["ledger"] = SimpleNamespace(record=ledger_rows.append)
    kwargs["submit_order_func"] = lambda *args, **values: SimpleNamespace(
        id="broker-1", client_order_id="cid-1", status="pending_new", qty="1",
        limit_price="348.34", filled_qty="0",
    )
    kwargs["extract_order_value_func"] = lambda order, *keys: next(
        (getattr(order, key) for key in keys if getattr(order, key, None) is not None),
        None,
    )
    kwargs["has_persistable_fill_func"] = lambda **values: False
    kwargs["normalize_submitted_order_func"] = execution_outcome.normalize_submitted_order
    kwargs["record_successful_submission_func"] = execution_outcome.record_successful_submission
    kwargs["build_order_metrics_and_tca_func"] = execution_outcome.build_order_metrics_and_tca
    kwargs["write_tca_record_func"] = lambda _path, payload: tca_rows.append(dict(payload))

    result = execute_netting_submission(**cast(Any, kwargs))

    assert result.status == "submitted"
    assert [(row.qty, row.requested_qty) for row in ledger_rows] == [(1.0, 2.0)]
    assert len(tca_rows) == 1
    assert tca_rows[0]["pending_event"] is True
    assert tca_rows[0]["qty"] == 1.0
    assert tca_rows[0]["pre_clamp_requested_qty"] == 2.0


@pytest.mark.parametrize(
    ("outcome_client_order_id", "expected"),
    [("cid-1", (99.45, 99.55)), ("cid-earlier-order", None)],
    ids=["this_order", "another_order"],
)
def test_tca_lineage_names_the_quote_a_passive_sample_was_priced_from(
    outcome_client_order_id: str,
    expected: tuple[float, float] | None,
) -> None:
    kwargs = _base_kwargs()
    tca_kwargs: dict[str, Any] = {}
    engine = SimpleNamespace(_last_submit_outcome={})

    def _submit_order(*args: Any, **call_kwargs: Any) -> SimpleNamespace:
        # The submit path names the quote it priced the passive limit from.
        engine._last_submit_outcome = {
            "status": "submitted",
            "paper_sampling_quote_at_submit": {
                "client_order_id": outcome_client_order_id,
                "bid": 99.45,
                "ask": 99.55,
            },
        }
        return SimpleNamespace(status="new")

    kwargs["runtime"] = SimpleNamespace(execution_engine=engine)
    kwargs["submit_order_func"] = _submit_order
    kwargs["build_order_metrics_and_tca_func"] = lambda **call_kwargs: (
        tca_kwargs.update(call_kwargs) or ({}, None)
    )

    execute_netting_submission(**cast(Any, kwargs))

    lineage = tca_kwargs["order_lineage_metadata"]
    # The arrival quote still reaches TCA as the arrival benchmark.
    assert tca_kwargs["submit_bid_at_arrival"] == 99.5
    assert tca_kwargs["submit_ask_at_arrival"] == 100.5
    if expected is None:
        assert "paper_sampling_bid_at_submit" not in lineage
        assert "paper_sampling_ask_at_submit" not in lineage
    else:
        assert lineage["paper_sampling_bid_at_submit"] == expected[0]
        assert lineage["paper_sampling_ask_at_submit"] == expected[1]


@pytest.mark.parametrize(
    ("outcome_quote", "expected_age_ms"),
    [
        ({"client_order_id": "cid-1", "bid": 99.45, "ask": 99.55, "quote_age_ms": 15234.5}, 15234.5),
        ({"client_order_id": "cid-1", "bid": 99.45, "ask": 99.55, "quote_age_ms": -120.0}, -120.0),
        ({"client_order_id": "cid-1", "bid": 99.45, "ask": 99.55, "quote_age_ms": None}, None),
        ({"client_order_id": "cid-1", "bid": 99.45, "ask": 99.55}, None),
        (
            {
                "client_order_id": "cid-earlier-order",
                "bid": 99.45,
                "ask": 99.55,
                "quote_age_ms": 15234.5,
            },
            None,
        ),
    ],
    ids=["stale", "clock_skew", "no_age", "age_absent", "another_order"],
)
def test_tca_lineage_names_the_age_of_the_quote_a_passive_sample_was_priced_from(
    outcome_quote: dict[str, Any],
    expected_age_ms: float | None,
) -> None:
    kwargs = _base_kwargs()
    tca_kwargs: dict[str, Any] = {}
    engine = SimpleNamespace(_last_submit_outcome={})

    def _submit_order(*args: Any, **call_kwargs: Any) -> SimpleNamespace:
        engine._last_submit_outcome = {
            "status": "submitted",
            "paper_sampling_quote_at_submit": dict(outcome_quote),
        }
        return SimpleNamespace(status="new")

    kwargs["runtime"] = SimpleNamespace(execution_engine=engine)
    kwargs["submit_order_func"] = _submit_order
    kwargs["build_order_metrics_and_tca_func"] = lambda **call_kwargs: (
        tca_kwargs.update(call_kwargs) or ({}, None)
    )

    execute_netting_submission(**cast(Any, kwargs))

    lineage = tca_kwargs["order_lineage_metadata"]
    if expected_age_ms is None:
        assert "paper_sampling_quote_age_ms_at_submit" not in lineage
    else:
        assert lineage["paper_sampling_quote_age_ms_at_submit"] == expected_age_ms
