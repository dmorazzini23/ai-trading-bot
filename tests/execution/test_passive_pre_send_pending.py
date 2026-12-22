"""Regression coverage for locally blocked paper orders and OMS state."""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from sqlalchemy import text

from ai_trading.execution.engine import OrderManager
from ai_trading.execution import live_trading
from ai_trading.oms.intent_store import IntentStore
from tests.execution.test_limit_price_reaches_broker import _make_engine
from tests.execution.test_paper_quote_freshness import _quote, _send


@pytest.fixture
def durable_engine(monkeypatch, tmp_path):
    engine = _make_engine(monkeypatch)
    store = IntentStore(url=f"sqlite:///{tmp_path / 'orders.db'}")
    manager = OrderManager()
    manager._intent_store = store
    engine.order_manager = manager
    monkeypatch.setattr(engine, "_paper_sampling_reprice_entry_block", lambda **kwargs: None)
    try:
        yield engine, store
    finally:
        store.close()


def test_locally_expired_passive_order_clears_bootstrapped_intent(
    monkeypatch, durable_engine
):
    engine, store = durable_engine
    token = "freshness-order"
    preserved = {
        "order_id": "unrelated", "client_order_id": "unrelated", "status": "submitting"
    }

    def pause(func, payload):
        # Reconciliation can populate the cache after the intent is claimed but
        # before the broker-boundary quote gate records its final outcome.
        candidates = engine._load_pending_candidates_from_durable_intents(max_candidates=5)
        assert candidates[token]["status"] == "submitting"
        engine._pending_orders = {**candidates, "unrelated": preserved}
        check = payload["_passive_check"]
        check.refreshed = True
        check.timestamp -= timedelta(seconds=5)
        return func(payload)

    monkeypatch.setattr(engine, "_execute_with_retry", pause)
    refresh = Mock(side_effect=AssertionError("second refresh is forbidden"))
    monkeypatch.setattr(engine, "_refresh_passive_quote", refresh)

    assert _send(engine, _quote()) is None
    refresh.assert_not_called()
    assert not engine.trading_client.submitted
    intent = store.get_intent(token)
    assert intent is not None
    assert intent.status == "REJECTED"
    assert intent.broker_order_id is None
    assert intent.last_error == "refresh_expired"
    assert engine._pending_orders == {"unrelated": preserved}
    assert token not in engine._load_pending_candidates_from_durable_intents(max_candidates=5)


@pytest.mark.parametrize("prior", [
    "earlier_send", "broker_cache", "failed_terminal_write", "durable_broker_ack", "persisted_fill",
])
def test_local_block_preserves_unresolved_pending_evidence(monkeypatch, durable_engine, prior):
    engine, store = durable_engine
    token = "freshness-order"

    def pause(func, payload):
        engine._pending_orders = engine._load_pending_candidates_from_durable_intents(
            max_candidates=5
        )
        if prior == "earlier_send":
            engine._last_broker_send = (token, datetime.now(UTC))
        elif prior == "broker_cache":
            engine._pending_orders["broker-order"] = {
                "order_id": "broker-order",
                "client_order_id": token,
                "status": "accepted",
            }
        elif prior == "failed_terminal_write":
            monkeypatch.setattr(
                store, "reject_unsubmitted_intent", Mock(side_effect=RuntimeError("write failed"))
            )
        elif prior == "durable_broker_ack":
            store.mark_submitted(token, "broker-order")
        else:
            store.record_fill(token, fill_qty=1, fill_price=100)
            # A contradictory legacy/corrupt status must not make a filled
            # durable row eligible for local rejection.
            with store._session_factory.begin() as session:
                session.execute(
                    text("UPDATE intents SET status='SUBMITTING' WHERE intent_id=:token"),
                    {"token": token},
                )
        check = payload["_passive_check"]
        check.refreshed = True
        check.timestamp -= timedelta(seconds=5)
        return func(payload)

    monkeypatch.setattr(engine, "_execute_with_retry", pause)
    assert _send(engine, _quote()) is None
    assert not engine.trading_client.submitted
    intent = store.get_intent(token)
    assert intent is not None
    assert intent.status == ("SUBMITTED" if prior == "durable_broker_ack" else "SUBMITTING")
    assert token in engine._pending_orders
    if prior == "broker_cache":
        assert engine._pending_orders["broker-order"]["status"] == "accepted"


def test_local_block_preserves_previous_durable_claim(monkeypatch, durable_engine):
    engine, store = durable_engine
    token = "freshness-order"
    store.create_intent(
        intent_id=token,
        idempotency_key=token,
        symbol="AAPL",
        side="buy",
        quantity=1,
    )
    assert store.claim_for_submit(token)
    store.record_submit_error(token, "previous error")

    def pause(func, payload):
        engine._pending_orders = engine._load_pending_candidates_from_durable_intents(
            max_candidates=5
        )
        check = payload["_passive_check"]
        check.refreshed = True
        check.timestamp -= timedelta(seconds=5)
        return func(payload)

    monkeypatch.setattr(engine, "_execute_with_retry", pause)
    assert _send(engine, _quote()) is None
    assert not engine.trading_client.submitted
    intent = store.get_intent(token)
    assert intent is not None
    assert intent.submit_attempts == 2
    assert intent.status == "SUBMITTING"
    assert token in engine._pending_orders


def test_failover_quote_block_preserves_prior_primary_submission(monkeypatch, durable_engine):
    engine, store = durable_engine
    token = "freshness-order"
    adapter = Mock()
    monkeypatch.setenv("AI_TRADING_BROKER_FAILOVER_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_BROKER_FAILOVER_PROVIDER", "paper")
    monkeypatch.setattr(engine, "_record_broker_resilience_playbook", lambda **kwargs: None)

    def primary_then_failover(func, payload):
        engine._pending_orders = engine._load_pending_candidates_from_durable_intents(
            max_candidates=5
        )
        check = payload["_passive_check"]

        def primary(**kwargs):
            check.refreshed = True
            check.timestamp -= timedelta(seconds=5)
            raise live_trading.APIError('{"code":429,"message":"rate limit"}')

        monkeypatch.setattr(engine.trading_client, "submit_order", primary)
        monkeypatch.setattr(live_trading, "build_broker_adapter", lambda **kwargs: adapter)
        return func(payload)

    monkeypatch.setattr(engine, "_execute_with_retry", primary_then_failover)
    assert _send(engine, _quote()) is None
    adapter.submit_order.assert_not_called()
    assert engine._last_broker_send[0] == token
    assert engine._last_submit_outcome["reason"] == "refresh_expired"
    intent = store.get_intent(token)
    assert intent is not None and intent.status == "SUBMITTING"
    assert token in engine._pending_orders
