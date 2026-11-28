import os

from ai_trading.execution import ExecutionEngine
from ai_trading.core.enums import OrderSide, OrderType


def test_slippage_converts_market_to_limit(monkeypatch):
    os.environ["TESTING"] = "true"
    monkeypatch.setenv("MAX_SLIPPAGE_BPS", "10")
    monkeypatch.setenv("SLIPPAGE_LIMIT_TOLERANCE_BPS", "5")
    monkeypatch.setattr("ai_trading.execution.engine.hash", lambda x: 99, raising=False)
    engine = ExecutionEngine()
    monkeypatch.setattr(engine, "_guess_price", lambda symbol: 100.0)
    oid = engine.execute_order("AAPL", OrderSide.BUY, 10)
    order = engine.order_manager.orders[oid]
    assert order.order_type == OrderType.LIMIT
    assert round(float(order.price), 2) == 100.05


def test_slippage_reduces_order_size(monkeypatch):
    os.environ["TESTING"] = "true"
    monkeypatch.setenv("MAX_SLIPPAGE_BPS", "10")
    monkeypatch.setattr("ai_trading.execution.engine.hash", lambda x: 99, raising=False)
    engine = ExecutionEngine()
    oid = engine.execute_order("AAPL", OrderSide.BUY, 10)
    order = engine.order_manager.orders[oid]
    assert order.quantity < 10
