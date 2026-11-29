"""Offline replay of the end-of-day flatten through the real runtime path.

Driven code (real): ``bot_engine._check_runtime_stops`` (the post-cycle
finalizer hook) -> ``execution_flow.liquidate_positions_if_needed`` (window
from the real exchange calendar) -> ``exit_all_positions`` ->
``ExecutionEngine.execute_order`` -> ``_pre_execution_order_checks`` ->
durable OMS intent (sqlite) -> ``submit_market_order`` -> ``_execute_with_retry``
-> ``_submit_order_to_alpaca``. Fakes: the Alpaca trading client (positions,
orders, account), and the wall clock (freezegun).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from freezegun import freeze_time

from ai_trading.core import bot_engine
from ai_trading.execution import live_trading as lt
from ai_trading.execution.engine import OrderManager
from ai_trading.oms.intent_store import IntentStore

ET = ZoneInfo("America/New_York")
_ACTIVE = {"new", "accepted", "pending_new", "partially_filled", "held"}


class FakeAlpaca:
    """Alpaca TradingClient-shaped broker double: positions, orders, account."""

    def __init__(self, positions: dict[str, int], *, fill: str = "filled") -> None:
        self.positions = dict(positions)
        self.fill = fill
        self.orders: list[SimpleNamespace] = []
        self.submitted: list[Any] = []
        self.cancelled: list[str] = []
        # Fault injection: a lookup or submit that raises, and a hook run on
        # every order lookup (for state that changes between broker reads).
        self.lookup_error: Exception | None = None
        self.submit_error: Exception | None = None
        self.on_lookup: Any = None

    # positions -----------------------------------------------------------
    def _position(self, symbol: str) -> SimpleNamespace:
        qty = self.positions[symbol]
        return SimpleNamespace(
            symbol=symbol,
            qty=str(abs(qty)),
            qty_available=str(abs(qty) - self._open_qty(symbol)),
            side="long" if qty > 0 else "short",
            avg_entry_price="100.0",
            current_price="100.0",
            market_value=str(100.0 * qty),
            asset_class="us_equity",
        )

    def _open_qty(self, symbol: str) -> int:
        return sum(
            int(float(o.qty)) - int(float(o.filled_qty))
            for o in self.orders
            if o.symbol == symbol and o.status in _ACTIVE
        )

    def get_all_positions(self) -> list[SimpleNamespace]:
        return [self._position(s) for s, q in self.positions.items() if q]

    def get_open_position(self, symbol: str) -> SimpleNamespace:
        if not self.positions.get(symbol):
            raise lt.APIError('{"code":40410000,"message":"position does not exist"}')
        return self._position(symbol)

    # account -------------------------------------------------------------
    def get_account(self) -> SimpleNamespace:
        return SimpleNamespace(
            id="paper-account",
            account_number="PA-TEST",
            status="ACTIVE",
            equity="100000",
            last_equity="100000",
            cash="100000",
            buying_power="200000",
            daytrading_buying_power="400000",
            non_marginable_buying_power="100000",
            regt_buying_power="200000",
            maintenance_margin="0",
            initial_margin="0",
            multiplier="2",
            pattern_day_trader=False,
            trading_blocked=False,
            account_blocked=False,
            shorting_enabled=True,
            daytrade_count=0,
        )

    # orders --------------------------------------------------------------
    def get_orders(self, filter: Any = None) -> list[SimpleNamespace]:  # noqa: A002
        status = str(getattr(getattr(filter, "status", None), "value", getattr(filter, "status", "")) or "")
        if status.lower() == "open":
            return [o for o in self.orders if o.status in _ACTIVE]
        return list(self.orders)

    def list_orders(self, status: str = "open", **_kwargs: Any) -> list[SimpleNamespace]:
        if status == "open":
            return [o for o in self.orders if o.status in _ACTIVE]
        return list(self.orders)

    def submit_order(self, order_data: Any = None, **kwargs: Any) -> SimpleNamespace:
        request = order_data if order_data is not None else kwargs
        self.submitted.append(request)
        if self.submit_error is not None:
            raise self.submit_error
        client_order_id = request.get("client_order_id") if isinstance(request, dict) else getattr(
            request, "client_order_id", None
        )
        if client_order_id and any(o.client_order_id == client_order_id for o in self.orders):
            # Alpaca refuses a reused client_order_id (HTTP 422, code 40010001).
            raise lt.APIError(
                '{"code":40010001,"message":"client_order_id must be unique"}', status_code=422
            )

        def field(name: str) -> Any:
            if isinstance(request, dict):
                return request.get(name)
            return getattr(request, name, None)

        side = str(getattr(field("side"), "value", field("side"))).lower()
        qty = int(float(field("qty")))
        symbol = str(field("symbol"))
        order = SimpleNamespace(
            id=f"broker-{len(self.orders) + 1}",
            client_order_id=field("client_order_id"),
            symbol=symbol,
            side=side,
            qty=str(qty),
            filled_qty="0",
            filled_avg_price=None,
            type=str(getattr(field("type"), "value", field("type")) or "").lower(),
            order_type=str(getattr(field("type"), "value", field("type")) or "").lower(),
            limit_price=field("limit_price"),
            time_in_force=str(getattr(field("time_in_force"), "value", field("time_in_force"))),
            status="accepted",
            submitted_at=datetime.now(UTC),
            created_at=datetime.now(UTC),
        )
        if self.fill == "filled":
            order.status = "filled"
            order.filled_qty = str(qty)
            order.filled_avg_price = "100.0"
            self.positions[symbol] = self.positions.get(symbol, 0) + (qty if side == "buy" else -qty)
        elif self.fill == "rejected":
            order.status = "rejected"
        self.orders.append(order)
        return order

    def get_order_by_id(self, order_id: str) -> SimpleNamespace:
        for order in self.orders:
            if order.id == order_id:
                return order
        raise lt.APIError('{"code":40410000,"message":"order not found"}')

    def get_order_by_client_id(self, client_order_id: str) -> SimpleNamespace:
        if self.on_lookup is not None:
            self.on_lookup()
        if self.lookup_error is not None:
            raise self.lookup_error
        for order in self.orders:
            if order.client_order_id == client_order_id:
                return order
        raise lt.APIError('{"code":40410000,"message":"order not found"}')

    def cancel_order_by_id(self, order_id: str) -> None:
        self.cancelled.append(order_id)
        for order in self.orders:
            if order.id == order_id and order.status in _ACTIVE:
                order.status = "canceled"

    # test helpers --------------------------------------------------------
    def broker_cancels_working_orders(self) -> None:
        for order in self.orders:
            if order.status in _ACTIVE:
                order.status = "canceled"

    def add_open_order(self, symbol: str, side: str, qty: int, client_order_id: str) -> None:
        """A working order the EOD path did not send (for example an engine cover)."""

        self.orders.append(SimpleNamespace(
            id=f"broker-{len(self.orders) + 1}", client_order_id=client_order_id, symbol=symbol,
            side=side, qty=str(qty), filled_qty="0", filled_avg_price=None, type="market",
            order_type="market", limit_price=None, time_in_force="day", status="accepted",
            submitted_at=datetime.now(UTC), created_at=datetime.now(UTC),
        ))

    def broker_fills_working_orders(self) -> None:
        for order in self.orders:
            if order.status in _ACTIVE:
                remaining = int(float(order.qty)) - int(float(order.filled_qty))
                order.filled_qty, order.status = order.qty, "filled"
                sign = -1 if order.side == "sell" else 1
                self.positions[order.symbol] += sign * remaining

    def broker_partially_fills_then_cancels(self, filled: int) -> None:
        for order in self.orders:
            if order.status in _ACTIVE:
                order.filled_qty = str(filled)
                order.filled_avg_price = "100.0"
                order.status = "canceled"
                sign = -1 if order.side == "sell" else 1
                self.positions[order.symbol] += sign * filled


@pytest.fixture
def replay(monkeypatch, tmp_path):
    """Wire a real ExecutionEngine to the fake broker and a sqlite OMS store."""

    from ai_trading.oms.decision_events import reset_decision_event_store_cache

    database = tmp_path / "oms.db"
    monkeypatch.setenv("ALPACA_API_KEY", "key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
    monkeypatch.setenv("EXECUTION_MODE", "paper")
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_LEAD_SECONDS", "300")
    monkeypatch.setenv("AI_TRADING_EXECUTION_PHASE_GATE_ENABLED", "1")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database}")
    monkeypatch.setenv("AI_TRADING_DECISION_EVENT_STORE_ENABLED", "1")
    monkeypatch.setenv("AI_TRADING_OMS_EVENT_JSONL_ENABLED", "0")
    monkeypatch.setenv("AI_TRADING_TCA_PATH", str(tmp_path / "tca.jsonl"))
    monkeypatch.delenv("AI_TRADING_HALT", raising=False)
    # The clock is frozen, so the engine's broker-ack poll must not really sleep.
    monkeypatch.setattr(lt.time, "sleep", lambda _seconds: None)
    reset_decision_event_store_cache()
    stores: list[IntentStore] = []

    def build(
        positions: dict[str, int],
        *,
        fill: str = "filled",
        broker: FakeAlpaca | None = None,
        empty_store: bool = False,
    ) -> SimpleNamespace:
        """``broker`` reuses one broker (and the sqlite store) as a process restart.

        ``empty_store`` restarts with a new, empty intent store (a lost database).
        """

        broker = broker or FakeAlpaca(positions, fill=fill)
        engine = lt.ExecutionEngine(execution_mode="paper", shadow_mode=False)
        engine.is_initialized = True
        engine.trading_client = broker
        store_path = tmp_path / f"oms-reset-{len(stores)}.db" if empty_store else database
        store = IntentStore(url=f"sqlite:///{store_path}", event_dual_write_enabled=True)
        stores.append(store)
        manager = OrderManager()
        manager._intent_store = store
        engine.order_manager = manager
        runtime = SimpleNamespace(api=broker, execution_engine=engine, exec_engine=engine)
        return SimpleNamespace(
            broker=broker, engine=engine, runtime=runtime, store=store,
            database=database, tca_path=tmp_path / "tca.jsonl",
        )

    yield build
    for store in stores:
        store.close()
    reset_decision_event_store_cache()


@pytest.fixture
def alerts(monkeypatch) -> list[tuple[str, str, dict[str, Any]]]:
    """Record runtime alerts instead of emitting them; nothing is sent."""

    from ai_trading.monitoring import alerts as alerts_module

    recorded: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(
        alerts_module,
        "emit_runtime_alert",
        lambda event, *, severity="warning", details=None, **_kw: recorded.append(
            (event, severity, dict(details or {}))
        ),
    )
    return recorded


def _finalizer(runtime: Any) -> None:
    """The post-cycle hook ``run_all_trades_worker`` calls after every cycle."""

    bot_engine._check_runtime_stops(runtime)


def _at(year: int, month: int, day: int, hour: int, minute: int, second: int = 0):
    return freeze_time(datetime(year, month, day, hour, minute, second, tzinfo=ET))


def _side(request: Any) -> str:
    return str(getattr(request.side, "value", request.side)).lower()


def _messages(caplog: pytest.LogCaptureFixture, name: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.msg == name]


# A regular session (Tuesday) and the 2026 post-Thanksgiving half day.
REGULAR = (2026, 11, 24)
HALF_DAY = (2026, 11, 27)


def _opening_buy(engine: Any, symbol: str = "MSFT") -> Any:
    """A fully attributed opening order, as the netting submit path sends one."""

    return engine.execute_order(
        symbol,
        "buy",
        5,
        order_type="limit",
        limit_price=100.0,
        expected_net_edge_bps=12.0,
        model_id="rule-scorer",
        model_version="1",
        config_snapshot_hash="cfg",
        client_order_id=f"entry-{symbol}",
        metadata={"order_role": "entry"},
    )


# (a) ------------------------------------------------------------------------
@pytest.mark.parametrize(("signed_qty", "side"), [(37, "sell"), (-12, "buy")])
def test_a_open_day_position_is_sent_a_full_quantity_close_when_window_opens(
    replay, caplog, signed_qty, side
):
    rig = replay({"AAPL": signed_qty})
    caplog.set_level("INFO")
    with _at(*REGULAR, 15, 54, 59):
        _finalizer(rig.runtime)
    assert rig.broker.submitted == []  # one second before the window

    with _at(*REGULAR, 15, 55, 1):
        _finalizer(rig.runtime)

    assert len(rig.broker.submitted) == 1
    request = rig.broker.submitted[0]
    assert type(request).__name__ == "MarketOrderRequest"
    assert _side(request) == side
    assert int(float(request.qty)) == abs(signed_qty)
    assert str(getattr(request.time_in_force, "value", "")).lower() == "day"
    assert str(getattr(request.position_intent, "value", "")) == f"{side}_to_close"
    assert request.client_order_id == f"eod-2026-11-24-AAPL-{side}"
    assert rig.broker.positions["AAPL"] == 0
    (triggered,) = _messages(caplog, "EOD_FLATTEN_TRIGGERED")
    assert triggered.session_close == "2026-11-24T16:00:00-05:00"
    assert [r.symbol for r in _messages(caplog, "EOD_EXIT")] == ["AAPL"]


# (b) ------------------------------------------------------------------------
def test_b_no_new_entry_is_submitted_inside_the_window(replay):
    rig = replay({})
    with _at(*REGULAR, 15, 54, 59):
        assert rig.engine._execution_phase_allows_submits(closing_position=False) == (True, None)

    with _at(*REGULAR, 15, 55, 30):
        result = _opening_buy(rig.engine)
        assert rig.engine._execution_phase_allows_submits(closing_position=True) == (True, None)

    assert result is None
    assert rig.broker.submitted == []
    outcome = rig.engine._last_submit_outcome
    assert outcome["status"] == "skipped"
    assert outcome["reason"] == "execution_phase_gate"
    assert str(outcome["detail"]).startswith("eod_flatten_window lead_seconds=300")
    assert "session_close=2026-11-24T16:00:00-05:00" in str(outcome["detail"])


# (c) ------------------------------------------------------------------------
def test_c_entry_only_gates_that_block_openings_do_not_block_the_eod_close(replay, monkeypatch, caplog):
    """Arm the engine's entry gates, prove they refuse an opening, then flatten."""

    monkeypatch.setenv("EXECUTION_MAX_NEW_ORDERS_PER_CYCLE", "1")
    rig = replay({"AAPL": 20, "MSFT": 3})
    engine = rig.engine
    with _at(*REGULAR, 15, 55, 30):
        now_mono = lt.monotonic_time()
        # Rate/pacing: the per-cycle new-order cap is already used up.
        engine._cycle_new_orders_submitted = 50
        # Loss budget per symbol, broker-health and reconciliation freezes.
        engine._symbol_loss_cooldown_until = {"AAPL": now_mono + 3600, "MSFT": now_mono + 3600}
        engine._symbol_loss_cooldown_reason = {"AAPL": "loss_streak", "MSFT": "loss_streak"}
        engine._submit_no_result_broker_health_backoff_until_mono = now_mono + 3600
        engine._reconciliation_openings_block_until_mono = now_mono + 3600
        engine._reconciliation_openings_block_context = {"reason": "test_freeze"}

        _finalizer(rig.runtime)

    assert sorted((r.symbol, _side(r), int(float(r.qty))) for r in rig.broker.submitted) == [
        ("AAPL", "sell", 20),
        ("MSFT", "sell", 3),
    ]
    assert _messages(caplog, "EOD_EXIT_SKIPPED") == []

    # The same armed engine refuses openings outside the EOD window: disarm
    # one gate per refusal and record which gate refused, so every gate armed
    # above is shown to be live for entries.
    disarm = {
        "reconciliation_openings_freeze": lambda: setattr(engine, "_reconciliation_openings_block_until_mono", 0.0),
        "symbol_loss_cooldown": lambda: engine._symbol_loss_cooldown_until.clear(),
        "submit_no_result_broker_health_backoff": lambda: setattr(
            engine, "_submit_no_result_broker_health_backoff_until_mono", 0.0
        ),
    }
    refusals: list[str] = []
    with _at(*REGULAR, 14, 0, 0):
        for attempt in range(6):
            refused = engine.execute_order(
                "AAPL", "buy", 1, order_type="limit", limit_price=100.0,
                expected_net_edge_bps=12.0, model_id="m", model_version="1",
                config_snapshot_hash="cfg", client_order_id=f"entry-gated-{attempt}",
            )
            outcome = dict(engine._last_submit_outcome)
            refusals.append(str(outcome.get("detail") or outcome.get("reason")))
            if refused is not None or refusals[-1] not in disarm:
                break
            disarm[refusals[-1]]()
    assert refusals == [
        "reconciliation_openings_freeze",
        "symbol_loss_cooldown",
        "submit_no_result_broker_health_backoff",
        "max_new_orders_per_cycle reached source=configured",
    ]
    assert engine._last_submit_outcome["reason"] == "order_pacing_cap"
    assert len(rig.broker.submitted) == 2


# (d) ------------------------------------------------------------------------
def test_d_half_day_uses_the_calendar_early_close(replay, caplog):
    from ai_trading.utils.market_calendar import session_info

    session = session_info(datetime(*HALF_DAY).date())
    assert session.is_early_close is True
    assert session.end_utc.astimezone(ET).hour == 13

    rig = replay({"AAPL": 9})
    caplog.set_level("INFO")
    with _at(*HALF_DAY, 12, 54, 59):
        _finalizer(rig.runtime)
        assert rig.engine._execution_phase_allows_submits(closing_position=False) == (True, None)
    assert rig.broker.submitted == []

    with _at(*HALF_DAY, 12, 55, 1):
        blocked, detail = rig.engine._execution_phase_allows_submits(closing_position=False)
        _finalizer(rig.runtime)
    assert blocked is False and "session_close=2026-11-27T13:00:00-05:00" in str(detail)
    assert [(r.symbol, _side(r), int(float(r.qty))) for r in rig.broker.submitted] == [("AAPL", "sell", 9)]
    (triggered,) = _messages(caplog, "EOD_FLATTEN_TRIGGERED")
    assert triggered.session_close == "2026-11-27T13:00:00-05:00"

    # A 16:00-based window would fire at 15:55; on the half day that is after
    # the close, so nothing is attempted then.
    late = replay({"MSFT": 4})
    with _at(*HALF_DAY, 15, 55, 30):
        _finalizer(late.runtime)
    assert late.broker.submitted == []


# (e) ------------------------------------------------------------------------
def test_e1_working_unfilled_close_is_not_duplicated_on_the_next_attempt(replay, caplog):
    """A resting EOD market order still holds the shares: no second sell."""

    rig = replay({"AAPL": 30}, fill="accepted")
    caplog.set_level("INFO")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    with _at(*REGULAR, 15, 56, 10):
        _finalizer(rig.runtime)

    assert len(rig.broker.submitted) == 1
    assert rig.broker.orders[0].status == "accepted"
    assert len(_messages(caplog, "EOD_FLATTEN_TRIGGERED")) == 2
    # The second attempt is visible, not silent.
    assert [r.symbol for r in _messages(caplog, "EOD_EXIT_SKIPPED")] == ["AAPL"]


@pytest.mark.parametrize("first_outcome", ["broker_rejected", "broker_cancelled"])
def test_e2_close_that_ends_unfilled_is_attempted_again_before_the_close(
    replay, caplog, alerts, first_outcome
):
    """The first EOD close ends with no fill; the position is still open.

    Once the broker shows the first order ended unfilled, the next attempt sends
    the full broker quantity under the next attempt id, exactly once.
    """

    rig = replay({"AAPL": 30}, fill="rejected" if first_outcome == "broker_rejected" else "accepted")
    caplog.set_level("INFO")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    assert len(rig.broker.submitted) == 1
    rig.broker.broker_cancels_working_orders()
    assert rig.broker.positions["AAPL"] == 30
    assert rig.broker.get_orders(filter=SimpleNamespace(status="open")) == []

    rig.broker.fill = "filled"
    for minute in (56, 57, 58):
        with _at(*REGULAR, 15, minute, 10):
            _finalizer(rig.runtime)

    assert [(r.client_order_id, int(float(r.qty))) for r in rig.broker.submitted] == [
        ("eod-2026-11-24-AAPL-sell", 30),
        ("eod-2026-11-24-AAPL-sell-2", 30),
    ]
    assert rig.broker.positions["AAPL"] == 0
    (retry,) = _messages(caplog, "EOD_EXIT_RETRY")
    expected_status = "rejected" if first_outcome == "broker_rejected" else "canceled"
    assert (retry.previous_client_order_id, retry.last_order_status, retry.attempt) == (
        "eod-2026-11-24-AAPL-sell", expected_status, 2,
    )
    assert alerts == []


# (f) ------------------------------------------------------------------------
def test_f_flatten_is_account_wide_so_a_swing_sleeve_position_is_closed_too(replay):
    """No sleeve is held overnight: the flatten reads broker positions only.

    The production env disables the swing and longshort sleeves, and
    ``SwingTradingMode`` is not wired into the runtime. A position whose entry
    intent is attributed to the swing sleeve is flattened like a day position.
    """

    rig = replay({"AAPL": 10, "SPY": 4})
    for symbol, sleeve in (("AAPL", "day"), ("SPY", "swing")):
        rig.store.create_intent(
            intent_id=f"entry-{symbol}",
            idempotency_key=f"entry-{symbol}",
            symbol=symbol,
            side="buy",
            quantity=10.0,
            strategy_id=sleeve,
            metadata={"sleeve": sleeve},
        )
    with _at(*REGULAR, 15, 56, 0):
        _finalizer(rig.runtime)

    assert sorted((r.symbol, int(float(r.qty))) for r in rig.broker.submitted) == [("AAPL", 10), ("SPY", 4)]


# evidence partition -----------------------------------------------------------
def test_eod_exit_decision_record_carries_rule_paper_sampling_partition(replay, monkeypatch):
    from ai_trading.config.runtime import TradingConfig
    from ai_trading.runtime.paper_sampling import rule_paper_sampling_allowed

    monkeypatch.setenv("AI_TRADING_PAPER_SAMPLING_ENABLED", "1")
    monkeypatch.setenv("ALPACA_TRADING_BASE_URL", "https://paper-api.alpaca.markets")
    assert rule_paper_sampling_allowed(TradingConfig.from_env()) is True

    rig = replay({"AMZN": 6})
    with _at(*REGULAR, 15, 56, 0):
        _finalizer(rig.runtime)
    assert len(rig.broker.submitted) == 1

    with sqlite3.connect(rig.database) as connection:
        decisions = connection.execute(
            "SELECT idempotency_key, decision_action, context_json FROM decision_events"
        ).fetchall()
        (intent_metadata,) = connection.execute("SELECT metadata_json FROM intents").fetchone()
    assert [(key, action) for key, action, _ in decisions] == [
        ("eod-exit-decision:eod-2026-11-24-AMZN-sell", "EXIT")
    ]
    context = json.loads(decisions[0][2])
    assert context["gates"] == ["OPERATIONAL_EXIT_REQUESTED"]
    assert context["lineage"]["decision_ts_basis"] == "runtime_eod_flatten_trigger"
    receipt = json.loads(rig.tca_path.read_text().splitlines()[0])
    assert receipt["evidence_type"] == "operational_exit_request"
    labels = {
        "decision_event": context.get("evidence_partition")
        or context["lineage"].get("evidence_partition"),
        "intent_metadata": json.loads(intent_metadata).get("evidence_partition"),
        "tca_receipt": receipt.get("evidence_partition"),
    }
    assert labels == dict.fromkeys(labels, "rule_paper_sampling")


def test_eod_exit_records_carry_no_partition_outside_paper_rule_sampling(replay, monkeypatch):
    from ai_trading.config.runtime import TradingConfig
    from ai_trading.runtime.paper_sampling import rule_paper_sampling_allowed

    monkeypatch.setenv("AI_TRADING_PAPER_SAMPLING_ENABLED", "0")
    assert rule_paper_sampling_allowed(TradingConfig.from_env()) is False

    rig = replay({"AMZN": 6})
    with _at(*REGULAR, 15, 56, 0):
        _finalizer(rig.runtime)
    assert len(rig.broker.submitted) == 1
    with sqlite3.connect(rig.database) as connection:
        (context_json,) = connection.execute("SELECT context_json FROM decision_events").fetchone()
        (intent_metadata,) = connection.execute("SELECT metadata_json FROM intents").fetchone()
    context = json.loads(context_json)
    receipt = json.loads(rig.tca_path.read_text().splitlines()[0])
    for record in (context, context["lineage"], json.loads(intent_metadata), receipt):
        assert "evidence_partition" not in record
        assert "research_only" not in record


# (g) attempts after an EOD close that ended ------------------------------------
_BASE_ID = "eod-2026-11-24-AAPL-sell"
_WINDOW_ALERT = "ALERT_EOD_FLATTEN_INCOMPLETE | stage=window"
_AFTER_CLOSE_ALERT = "ALERT_EOD_FLATTEN_INCOMPLETE | stage=after_close"


def _ids(rig: Any) -> list[str]:
    return [str(r.client_order_id) for r in rig.broker.submitted]


def test_g1_partial_fill_then_cancel_sends_only_the_remainder(replay, alerts):
    rig = replay({"AAPL": 30}, fill="accepted")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    rig.broker.broker_partially_fills_then_cancels(12)
    assert rig.broker.positions["AAPL"] == 18

    rig.broker.fill = "filled"
    for minute in (56, 57):
        with _at(*REGULAR, 15, minute, 10):
            _finalizer(rig.runtime)

    assert [(r.client_order_id, int(float(r.qty))) for r in rig.broker.submitted] == [
        (_BASE_ID, 30),
        (f"{_BASE_ID}-2", 18),
    ]
    assert rig.broker.positions["AAPL"] == 0
    assert alerts == []


def test_g2_working_close_is_never_duplicated_and_alerts_once_at_window_end(replay, caplog, alerts):
    rig = replay({"AAPL": 30}, fill="accepted")
    caplog.set_level("INFO")
    for minute in (55, 56, 57):
        with _at(*REGULAR, 15, minute, 5):
            _finalizer(rig.runtime)
    assert alerts == []  # still working, window not ending: no alert yet
    for minute in (58, 59):
        with _at(*REGULAR, 15, minute, 5):
            _finalizer(rig.runtime)

    assert _ids(rig) == [_BASE_ID]
    assert len(_messages(caplog, "EOD_EXIT_SKIPPED")) == 4
    ((event, severity, details),) = alerts
    assert (event, severity) == (_WINDOW_ALERT, "error")
    (entry,) = details["positions"]
    assert entry["symbol"] == "AAPL" and entry["qty"] == 30
    assert entry["client_order_id"] == _BASE_ID
    assert entry["last_order_status"] == "accepted"
    assert entry["reason"] == "no_order_submitted"


@pytest.mark.parametrize(
    "lookup_error",
    [
        ConnectionError("broker unreachable"),
        lt.APIError('{"code":50010000,"message":"internal server error"}'),
    ],
)
def test_g3_failed_order_lookup_sends_no_second_order(replay, alerts, lookup_error):
    rig = replay({"AAPL": 30}, fill="rejected")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    rig.broker.fill = "filled"
    rig.broker.lookup_error = lookup_error  # the rejection cannot be confirmed
    for minute in (56, 57):
        with _at(*REGULAR, 15, minute, 10):
            _finalizer(rig.runtime)
    assert _ids(rig) == [_BASE_ID]
    assert alerts == []  # not yet at the end of the window

    with _at(*REGULAR, 15, 58, 10):
        _finalizer(rig.runtime)
    assert _ids(rig) == [_BASE_ID]
    ((_, severity, details),) = alerts
    assert severity == "error"
    assert details["positions"][0]["last_order_status"] == "broker_lookup_failed"

    # Once the broker answers again, the confirmed rejection is retried.
    rig.broker.lookup_error = None
    with _at(*REGULAR, 15, 59, 15):
        _finalizer(rig.runtime)
    assert _ids(rig) == [_BASE_ID, f"{_BASE_ID}-2"]
    assert rig.broker.positions["AAPL"] == 0
    assert len(alerts) == 1


def test_g4_submit_timeout_is_ambiguous_and_sends_no_second_order(replay, alerts):
    rig = replay({"AAPL": 30})
    rig.broker.submit_error = TimeoutError("submit timed out")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    first_calls = len(rig.broker.submitted)
    assert first_calls >= 1 and rig.broker.orders == []
    assert set(_ids(rig)) == {_BASE_ID}
    intent = rig.store.get_intent(_BASE_ID)
    assert intent is not None and intent.status not in {"REJECTED", "CANCELED", "FAILED", "PENDING_SUBMIT"}

    # The broker never shows that order, and the intent does not record an end.
    rig.broker.submit_error = None
    for minute in (56, 57, 58, 59):
        with _at(*REGULAR, 15, minute, 10):
            _finalizer(rig.runtime)
    assert len(rig.broker.submitted) == first_calls
    assert rig.broker.positions["AAPL"] == 30
    ((_, _, details),) = alerts
    assert details["positions"][0]["last_order_status"] == "submitting_not_found_at_broker"


def _restart_scenario(replay, *, restart: bool) -> list[str]:
    rig = replay({"AAPL": 30}, fill="rejected")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    rig.broker.fill = "accepted"  # the retry rests at the broker
    if restart:
        rig = replay({}, broker=rig.broker)
    with _at(*REGULAR, 15, 56, 10):
        _finalizer(rig.runtime)
    if restart:
        # A second restart 20 s later: the new process has no throttle state.
        rig = replay({}, broker=rig.broker)
    with _at(*REGULAR, 15, 56, 30 if restart else 10):
        _finalizer(rig.runtime)
    with _at(*REGULAR, 15, 57, 15):
        _finalizer(rig.runtime)
    return _ids(rig)


@pytest.mark.parametrize("restart", [False, True])
def test_g5_restart_mid_window_computes_the_same_next_id_and_retries_once(replay, restart):
    """Each run has its own sqlite store; both must send the same two ids."""

    assert _restart_scenario(replay, restart=restart) == [_BASE_ID, f"{_BASE_ID}-2"]


def test_g6_position_flat_by_the_next_attempt_sends_nothing(replay, caplog, alerts):
    rig = replay({"AAPL": 30}, fill="rejected")
    caplog.set_level("INFO")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)

    # The shares leave between the attempt's position read and its order lookup.
    def position_goes_flat() -> None:
        rig.broker.positions["AAPL"] = 0

    rig.broker.on_lookup = position_goes_flat
    rig.broker.fill = "filled"
    with _at(*REGULAR, 15, 58, 30):
        _finalizer(rig.runtime)
    assert _ids(rig) == [_BASE_ID]
    (not_needed,) = _messages(caplog, "EOD_EXIT_RETRY_NOT_NEEDED")
    assert not_needed.position_qty == 0
    assert alerts == []
    with _at(*REGULAR, 15, 59, 35):
        _finalizer(rig.runtime)  # flat: the flatten has nothing to do
    assert _ids(rig) == [_BASE_ID]
    assert alerts == []


def test_g7_repeated_rejections_alert_once_and_stop_at_the_window_bound(replay, monkeypatch, caplog, alerts):
    """lead 180 s: three throttled attempts fit, so at most three ids are used."""

    monkeypatch.setenv("AI_TRADING_EOD_FLATTEN_LEAD_SECONDS", "180")
    rig = replay({"AAPL": 30}, fill="rejected")
    caplog.set_level("INFO")
    for minute in (57, 58, 59):
        with _at(*REGULAR, 15, minute, 5):
            _finalizer(rig.runtime)
    assert _ids(rig) == [_BASE_ID, f"{_BASE_ID}-2", f"{_BASE_ID}-3"]
    ((_, severity, details),) = alerts  # first at 15:58:05, not again at 15:59
    (entry,) = details["positions"]
    assert severity == "error" and entry["last_order_status"] == "rejected"
    assert entry["client_order_id"] == f"{_BASE_ID}-2" and entry["qty"] == 30

    # A restarted process inside the window cannot exceed the bound.
    restarted = replay({}, broker=rig.broker)
    with _at(*REGULAR, 15, 59, 40):
        _finalizer(restarted.runtime)
    assert _ids(rig) == [_BASE_ID, f"{_BASE_ID}-2", f"{_BASE_ID}-3"]
    exhausted = [r for r in _messages(caplog, "EOD_EXIT_SKIPPED") if r.reason == "eod_attempts_exhausted"]
    assert len(exhausted) == 1
    assert alerts[-1][2]["positions"][0]["reason"] == "eod_attempts_exhausted"


# (h) review fixes -----------------------------------------------------------------
def test_h1_lost_intent_store_on_restart_never_duplicates_a_working_close(replay, alerts):
    """T1: the broker refuses the reused id; the working close then fills once."""

    rig = replay({"AAPL": 30}, fill="accepted")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    restarted = replay({}, broker=rig.broker, empty_store=True)
    with _at(*REGULAR, 15, 56, 10):
        _finalizer(restarted.runtime)
    assert set(_ids(rig)) == {_BASE_ID}
    assert len(rig.broker.orders) == 1  # the reuse was refused by the broker
    rig.broker.broker_fills_working_orders()
    assert rig.broker.positions["AAPL"] == 0
    with _at(*REGULAR, 16, 0, 30):
        _finalizer(restarted.runtime)
    assert alerts == []


def test_h1b_lost_intent_store_after_a_rejection_retries_once_on_broker_evidence(replay, alerts):
    """T1: the reused id is refused, then the broker's rejected order moves on to -2."""

    rig = replay({"AAPL": 30}, fill="rejected")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    restarted = replay({}, broker=rig.broker, empty_store=True)
    restarted.broker.fill = "filled"
    for minute in (56, 57, 58, 59):
        with _at(*REGULAR, 15, minute, 10):
            _finalizer(restarted.runtime)
    with _at(*REGULAR, 16, 0, 30):
        _finalizer(restarted.runtime)
    assert _ids(rig) == [_BASE_ID, _BASE_ID, f"{_BASE_ID}-2"]  # the second was refused
    assert [(o.client_order_id, o.status) for o in rig.broker.orders] == [
        (_BASE_ID, "rejected"),
        (f"{_BASE_ID}-2", "filled"),
    ]
    assert rig.broker.positions["AAPL"] == 0
    assert alerts == []


def test_h2_short_cover_retry_sends_only_the_remainder_and_never_syncs(replay, alerts):
    """T2: partial cover then cancel; an engine cover order is working meanwhile."""

    rig = replay({"AAPL": -30}, fill="accepted")
    engine_covers: list[Any] = []
    rig.engine._prioritize_losing_short_reduction = lambda **kwargs: engine_covers.append(kwargs) or 0
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    rig.broker.broker_partially_fills_then_cancels(10)
    assert rig.broker.positions["AAPL"] == -20

    def engine_cover_appears() -> None:
        rig.broker.on_lookup = None
        rig.broker.add_open_order("AAPL", "buy", 5, "engine-cover-1")

    rig.broker.on_lookup = engine_cover_appears
    rig.broker.fill = "filled"
    with _at(*REGULAR, 15, 56, 10):
        _finalizer(rig.runtime)

    base = "eod-2026-11-24-AAPL-buy"
    assert [(r.client_order_id, _side(r), int(float(r.qty))) for r in rig.broker.submitted] == [
        (base, "buy", 30),
        (f"{base}-2", "buy", 15),
    ]
    assert engine_covers == []  # the side-effecting broker sync was not run
    rig.broker.broker_fills_working_orders()  # the engine cover fills too
    assert rig.broker.positions["AAPL"] == 0


def test_h3_rejected_close_with_no_later_run_in_the_window_alerts_after_close(replay, alerts):
    """T3: one run at 295 s before the close, rejected; the next run is after it."""

    rig = replay({"AAPL": 30}, fill="rejected")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)
    assert alerts == []
    rig.broker.fill = "filled"
    with _at(*REGULAR, 16, 0, 30):
        _finalizer(rig.runtime)
    assert _ids(rig) == [_BASE_ID]  # nothing is sent after the close
    ((event, severity, details),) = alerts
    assert (event, severity) == (_AFTER_CLOSE_ALERT, "error")
    assert details["symbols"] == ["AAPL:30"]
    assert details["positions"][0]["reason"] == "open_after_close"
    # The journal alert poller forwards only scalar fields, and only the first
    # six; the operator must still see which symbols are open.
    from ai_trading.monitoring import journal_alerts

    forwarded = journal_alerts._error_event(
        "ERROR", "ai_trading.monitoring.alerts", event, details, datetime(2026, 11, 30, 21, 0, tzinfo=UTC)
    )["detail"]
    assert list(forwarded.items())[:2] == [
        ("open_positions", "AAPL:30"),
        ("reasons", "open_after_close"),
    ]


def test_h4_flipped_position_alerts_and_sends_nothing(replay, caplog, alerts):
    """T4: a long that became short is not reported as flat and is not guessed at."""

    rig = replay({"AAPL": 30}, fill="rejected")
    caplog.set_level("INFO")
    with _at(*REGULAR, 15, 55, 5):
        _finalizer(rig.runtime)

    def goes_short() -> None:
        rig.broker.on_lookup = None
        rig.broker.positions["AAPL"] = -5

    rig.broker.on_lookup = goes_short
    rig.broker.fill = "filled"
    with _at(*REGULAR, 15, 56, 10):
        _finalizer(rig.runtime)
    assert _ids(rig) == [_BASE_ID]
    assert _messages(caplog, "EOD_EXIT_RETRY_NOT_NEEDED") == []
    ((event, severity, details),) = alerts
    assert (event, severity) == (_WINDOW_ALERT, "error")
    (entry,) = details["positions"]
    assert entry["reason"] == "position_flipped"
    assert (entry["position_qty_before"], entry["position_qty"]) == (30, -5)


def _rejected_intent_without_broker_order(rig: Any) -> None:
    rig.store.create_intent(
        intent_id=_BASE_ID, idempotency_key=_BASE_ID, symbol="AAPL", side="sell", quantity=30.0,
    )
    rig.store.close_intent(_BASE_ID, final_status="REJECTED")


def test_h5_terminal_intent_and_definite_broker_not_found_is_an_ended_attempt(replay):
    rig = replay({"AAPL": 30})
    _rejected_intent_without_broker_order(rig)
    with _at(*REGULAR, 15, 56, 10):
        _finalizer(rig.runtime)
    assert [(r.client_order_id, int(float(r.qty))) for r in rig.broker.submitted] == [
        (f"{_BASE_ID}-2", 30)
    ]


@pytest.mark.parametrize(
    "lookup_error",
    [
        RuntimeError("order does not exist"),
        lt.APIError('{"code":50010000,"message":"order does not exist"}'),
    ],
)
def test_h5b_error_text_saying_not_found_is_not_evidence(replay, lookup_error):
    rig = replay({"AAPL": 30})
    _rejected_intent_without_broker_order(rig)
    rig.broker.lookup_error = lookup_error
    for minute in (56, 57):
        with _at(*REGULAR, 15, minute, 10):
            _finalizer(rig.runtime)
    assert rig.broker.submitted == []


def test_h6_post_close_check_alerts_once_and_only_when_open(replay, alerts):
    from ai_trading.core.execution_flow import check_eod_positions_after_close

    flat = replay({})
    with _at(*REGULAR, 16, 0, 30):
        check_eod_positions_after_close(flat.runtime)
    assert alerts == []

    rig = replay({"AAPL": 30, "MSFT": -4})
    with _at(*REGULAR, 15, 0, 0):
        check_eod_positions_after_close(rig.runtime)  # the session has not closed
    with _at(*REGULAR, 15, 57, 0):
        check_eod_positions_after_close(rig.runtime)  # inside the window
    assert alerts == []
    for hour, minute in ((16, 0), (16, 1), (17, 30), (20, 0), (23, 59)):
        with _at(*REGULAR, hour, minute, 30):
            check_eod_positions_after_close(rig.runtime)
            _finalizer(rig.runtime)
    ((event, severity, details),) = alerts
    assert (event, severity) == (_AFTER_CLOSE_ALERT, "error")
    assert sorted(details["symbols"]) == ["AAPL:30", "MSFT:-4"]
    assert rig.broker.submitted == []  # alert only, never an order after the close

    # A restart that evening checks once more (stated behaviour).
    restarted = replay({}, broker=rig.broker)
    with _at(*REGULAR, 21, 0, 0):
        check_eod_positions_after_close(restarted.runtime)
    assert len(alerts) == 2


@pytest.mark.parametrize("day", [(2026, 11, 26), (2026, 11, 28)])
def test_h6b_no_post_close_alert_on_a_day_the_market_was_closed(replay, alerts, day):
    """Thanksgiving 2026 (close falls back to 16:00) and a Saturday."""

    from ai_trading.core.execution_flow import check_eod_positions_after_close

    rig = replay({"AAPL": 30})
    with _at(*day, 16, 5, 0):
        check_eod_positions_after_close(rig.runtime)
        _finalizer(rig.runtime)
    assert alerts == []
    assert rig.broker.submitted == []
