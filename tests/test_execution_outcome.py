from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from ai_trading.core.execution_outcome import (
    SubmittedOrderState,
    normalize_submitted_order,
    record_successful_submission,
)


def test_normalize_submitted_order_extracts_fill_and_status() -> None:
    order = SimpleNamespace(
        status=SimpleNamespace(value="filled"),
        id="broker-1",
        filled_quantity="2",
        requested_quantity="3",
        filled_avg_price="101.5",
        filled_at="2026-04-19T14:31:00Z",
        total_fees="1.25",
    )

    result = normalize_submitted_order(
        order,
        delta_shares=3,
        extract_order_value=lambda obj, *fields: next(
            (getattr(obj, field, None) for field in fields if getattr(obj, field, None) is not None),
            None,
        ),
        extract_order_fill_timestamp=lambda obj: datetime.fromisoformat(
            str(getattr(obj, "filled_at")).replace("Z", "+00:00")
        ),
        normalize_order_status_token=lambda value: str(getattr(value, "value", value)).strip().lower(),
        safe_float=lambda value: float(value) if value is not None else None,
        has_persistable_fill=lambda **kwargs: bool(kwargs["fill_price"]) and kwargs["filled_qty"] > 0,
    )

    assert result.status_text == "filled"
    assert result.status_token == "filled"
    assert result.broker_order_id == "broker-1"
    assert result.filled_qty == 2.0
    assert result.requested_qty == 3.0
    assert result.fill_price == 101.5
    assert result.fill_timestamp is not None
    assert result.fill_timestamp.tzinfo is not None
    assert result.fill_fees == 1.25
    assert result.persistable_fill is True


def test_record_successful_submission_updates_state_and_turnover() -> None:
    recorded = []

    class _Ledger:
        def record(self, entry) -> None:
            recorded.append(entry)

    state = SimpleNamespace(
        last_order_bar_ts={},
        last_order_client_id={},
        turnover_dollars={},
    )
    proposal_a = SimpleNamespace(sleeve="day", target_dollars=100.0)
    proposal_b = SimpleNamespace(sleeve="swing", target_dollars=300.0)

    record_successful_submission(
        ledger=_Ledger(),
        state=state,
        symbol="AAPL",
        client_order_id="coid-aapl-1",
        bar_ts=datetime(2026, 4, 19, 14, 30, tzinfo=UTC),
        delta_shares=4,
        side="buy",
        price=50.0,
        now=datetime(2026, 4, 19, 14, 31, tzinfo=UTC),
        order_state=SubmittedOrderState(
            status_text="submitted",
            status_token="submitted",
            broker_order_id="broker-1",
            filled_qty=0.0,
            requested_qty=4.0,
            fill_price=None,
            fill_timestamp=None,
            fill_fees=0.0,
            persistable_fill=False,
        ),
        proposals=[proposal_a, proposal_b],
    )

    assert len(recorded) == 1
    assert state.last_order_client_id["AAPL"] == "coid-aapl-1"
    assert len(state.turnover_dollars) == 2


def test_normalize_submitted_order_reads_sent_limit_from_wrapped_broker_order() -> None:
    from ai_trading.core.bot_engine import _extract_order_value

    broker_order = SimpleNamespace(
        id="broker-2", status="pending_new", qty="1", limit_price="484.47"
    )
    wrapper = SimpleNamespace(order=broker_order, status="pending_new")

    result = normalize_submitted_order(
        wrapper,
        delta_shares=32,
        extract_order_value=_extract_order_value,
        extract_order_fill_timestamp=lambda _obj: None,
        normalize_order_status_token=lambda value: str(value).strip().lower(),
        safe_float=lambda value: float(value) if value is not None else None,
        has_persistable_fill=lambda **_kwargs: False,
    )

    assert result.submitted_qty == 1.0
    assert result.submitted_limit_price == 484.47


def _ledger_order_state(**overrides: object) -> SubmittedOrderState:
    fields: dict[str, object] = {
        "status_text": "pending_new",
        "status_token": "pending_new",
        "broker_order_id": "broker-1",
        "filled_qty": 0.0,
        "requested_qty": 1.0,
        "fill_price": None,
        "fill_timestamp": None,
        "fill_fees": 0.0,
        "persistable_fill": False,
        "submitted_qty": 1.0,
        "submitted_limit_price": 484.47,
    }
    fields.update(overrides)
    return SubmittedOrderState(**fields)  # type: ignore[arg-type]


def _record_with(order_state: SubmittedOrderState) -> tuple[list[object], SimpleNamespace]:
    recorded: list[object] = []

    class _Ledger:
        def record(self, entry) -> None:
            recorded.append(entry)

    state = SimpleNamespace(last_order_bar_ts={}, last_order_client_id={}, turnover_dollars={})
    record_successful_submission(
        ledger=_Ledger(),
        state=state,
        symbol="MSFT",
        client_order_id="coid-msft-1",
        bar_ts=datetime(2026, 11, 20, 15, 0, tzinfo=UTC),
        delta_shares=32,
        side="buy",
        price=483.125,
        now=datetime(2026, 11, 20, 15, 5, tzinfo=UTC),
        order_state=order_state,
        proposals=[SimpleNamespace(sleeve="day", target_dollars=100.0)],
    )
    return recorded, state


def test_record_successful_submission_ledger_holds_sent_limit_and_qty() -> None:
    recorded, state = _record_with(_ledger_order_state())

    entry = recorded[0]
    assert entry.limit_price == 484.47
    assert entry.limit_price_source == "broker_order"
    assert entry.qty == 1.0
    assert entry.requested_qty == 32.0
    # Turnover bookkeeping still prices the requested delta at the decision price.
    assert sum(state.turnover_dollars.values()) == 32 * 483.125


def test_record_successful_submission_never_labels_bar_close_as_limit() -> None:
    recorded, _ = _record_with(
        _ledger_order_state(submitted_limit_price=None, submitted_qty=None)
    )

    entry = recorded[0]
    assert entry.limit_price is None
    assert entry.limit_price_source is None
    assert entry.qty is None
    assert entry.requested_qty == 32.0


def _state_from_dict_broker_reply() -> SubmittedOrderState:
    # A dict broker reply goes through live_trading._normalize_order_payload,
    # which keeps id/qty/status but drops limit_price.
    from ai_trading.core.bot_engine import _extract_order_value
    from ai_trading.execution import live_trading
    from ai_trading.execution.engine import ExecutionResult

    order_obj, status, filled, requested, _oid, _cid = live_trading._normalize_order_payload(
        {
            "id": "broker-dict-1",
            "client_order_id": "coid-msft-1",
            "status": "pending_new",
            "qty": "1",
            "limit_price": "484.47",
            "symbol": "MSFT",
            "side": "sell",
        },
        1,
    )
    assert not hasattr(order_obj, "limit_price")
    return normalize_submitted_order(
        ExecutionResult(order_obj, status, filled, requested, None),
        delta_shares=-1,
        extract_order_value=_extract_order_value,
        extract_order_fill_timestamp=lambda _obj: None,
        normalize_order_status_token=lambda value: str(value).strip().lower(),
        safe_float=lambda value: float(value) if value is not None else None,
        has_persistable_fill=lambda **_kwargs: False,
    )


def test_dict_broker_reply_ledger_limit_falls_back_to_intended_exit_limit() -> None:
    order_state = _state_from_dict_broker_reply()
    assert order_state.submitted_limit_price is None
    assert order_state.submitted_qty == 1.0
    recorded: list[object] = []

    class _Ledger:
        def record(self, entry) -> None:
            recorded.append(entry)

    for intended, expected, source in ((484.47, 484.47, "intent"), (None, None, None)):
        record_successful_submission(
            ledger=_Ledger(),
            state=SimpleNamespace(last_order_bar_ts={}, last_order_client_id={}, turnover_dollars={}),
            symbol="MSFT",
            client_order_id="coid-msft-1",
            bar_ts=datetime(2026, 11, 20, 15, 0, tzinfo=UTC),
            delta_shares=-1,
            side="sell",
            price=483.125,
            now=datetime(2026, 11, 20, 15, 5, tzinfo=UTC),
            order_state=order_state,
            proposals=[],
            intended_limit_price=intended,
        )
        entry = recorded[-1]
        assert entry.limit_price == expected
        assert entry.limit_price_source == source
        assert entry.qty == 1.0
