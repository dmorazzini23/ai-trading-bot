from ai_trading.execution import live_trading


def test_position_correlation_tracks_only_unambiguous_entry_lineage() -> None:
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    engine._position_correlation_ids = {}

    engine._update_position_correlation_from_fill(
        symbol="AAPL",
        correlation_id="opp-entry-1",
        closing_position=False,
    )
    assert engine.position_correlation_id("aapl") == "opp-entry-1"

    engine._update_position_correlation_from_fill(
        symbol="AAPL",
        correlation_id="opp-entry-2",
        closing_position=False,
    )
    assert engine.position_correlation_id("AAPL") is None

    engine._update_position_correlation_from_fill(
        symbol="AAPL",
        correlation_id="opp-entry-1",
        closing_position=True,
    )
    assert engine.position_correlation_id("AAPL") is None


def test_mark_fill_reported_tracks_reported_quantity():
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)

    # Should be a no-op even when signal metadata is missing.
    engine.mark_fill_reported("order-1", 1)

    meta = live_trading._SignalMeta(signal=None, requested_qty=10, signal_weight=None)
    engine._order_signal_meta = {"order-1": meta}

    engine.mark_fill_reported("order-1", 4)
    assert engine._order_signal_meta["order-1"].reported_fill_qty == 4

    engine.mark_fill_reported("order-1", 10)
    assert "order-1" not in engine._order_signal_meta


def test_reconcile_pending_tca_from_fill_calls_reconciler(monkeypatch):
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)

    monkeypatch.setattr(
        live_trading,
        "_resolve_bool_env",
        lambda key: True if key in {"AI_TRADING_TCA_ENABLED", "AI_TRADING_TCA_UPDATE_ON_FILL"} else None,
    )
    monkeypatch.setattr(live_trading, "_runtime_env", lambda _key, default=None: default)
    monkeypatch.setattr(
        live_trading,
        "resolve_runtime_artifact_path",
        lambda configured_path, default_relative: live_trading.Path(configured_path),
    )

    captured: dict[str, object] = {}

    def _fake_reconcile(path: str, **kwargs):
        captured["path"] = path
        captured["kwargs"] = kwargs
        return True, "reconciled"

    monkeypatch.setattr(live_trading, "reconcile_pending_tca_with_fill", _fake_reconcile)

    engine._reconcile_pending_tca_from_fill(
        symbol="AAPL",
        side="buy",
        fill_qty=5.0,
        fill_price=100.5,
        timestamp=live_trading.datetime.now(live_trading.UTC),
        order_id="oid-1",
        client_order_id="cid-1",
        order_status="filled",
        fee_amount=0.25,
        source="unit_test",
    )

    assert captured["path"] == "runtime/tca_records.jsonl"
    kwargs_obj = captured["kwargs"]
    assert isinstance(kwargs_obj, dict)
    assert kwargs_obj["client_order_id"] == "cid-1"
    assert kwargs_obj["order_id"] == "oid-1"
    assert kwargs_obj["fill_qty"] == 5.0
    assert kwargs_obj["fill_price"] == 100.5


def test_reconcile_pending_tca_from_fill_forwards_reprice_chain_root(monkeypatch):
    from ai_trading.execution.passive_reprice import passive_reprice_root_client_order_id

    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    monkeypatch.setattr(
        live_trading,
        "_resolve_bool_env",
        lambda key: True if key in {"AI_TRADING_TCA_ENABLED", "AI_TRADING_TCA_UPDATE_ON_FILL"} else None,
    )
    monkeypatch.setattr(live_trading, "_runtime_env", lambda _key, default=None: default)
    monkeypatch.setattr(
        live_trading,
        "resolve_runtime_artifact_path",
        lambda configured_path, default_relative: live_trading.Path(configured_path),
    )
    captured: dict[str, object] = {}

    def _fake_reconcile(path: str, **kwargs):
        captured.update(kwargs)
        return True, "reconciled"

    monkeypatch.setattr(live_trading, "reconcile_pending_tca_with_fill", _fake_reconcile)

    engine._reconcile_pending_tca_from_fill(
        symbol="AAPL",
        side="buy",
        fill_qty=1.0,
        fill_price=346.9,
        timestamp=live_trading.datetime.now(live_trading.UTC),
        order_id="broker-child",
        client_order_id="f39b6cabe6f70842-pr1",
        order_status="filled",
        fee_amount=None,
        source="broker_reconcile",
        root_client_order_id="f39b6cabe6f70842",
    )

    assert captured["client_order_id"] == "f39b6cabe6f70842-pr1"
    assert captured["root_client_order_id"] == "f39b6cabe6f70842"
    assert captured["reprice_root_of"] is passive_reprice_root_client_order_id


def test_record_runtime_fill_event_backfills_canonical_fill_fields(monkeypatch):
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    monkeypatch.setattr(
        engine,
        "_runtime_exec_event_persistence_enabled",
        lambda: True,
    )
    captured: dict[str, object] = {}

    def _fake_append_runtime_jsonl(*, env_key, default_relative, payload, failure_log):
        captured["env_key"] = env_key
        captured["default_relative"] = default_relative
        captured["payload"] = dict(payload)
        captured["failure_log"] = failure_log

    monkeypatch.setattr(engine, "_append_runtime_jsonl", _fake_append_runtime_jsonl)

    engine._record_runtime_fill_event(
        {
            "event": "fill_recorded",
            "symbol": "AAPL",
            "entry_price": "101.25",
            "qty": "7",
        }
    )

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["fill_price"] == 101.25
    assert payload["fill_qty"] == 7.0
    assert payload["symbol"] == "AAPL"


def test_record_runtime_fill_event_preserves_existing_canonical_fill_fields(monkeypatch):
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    monkeypatch.setattr(
        engine,
        "_runtime_exec_event_persistence_enabled",
        lambda: True,
    )
    captured: dict[str, object] = {}

    def _fake_append_runtime_jsonl(*, env_key, default_relative, payload, failure_log):
        captured["payload"] = dict(payload)

    monkeypatch.setattr(engine, "_append_runtime_jsonl", _fake_append_runtime_jsonl)

    engine._record_runtime_fill_event(
        {
            "event": "fill_recorded",
            "symbol": "MSFT",
            "fill_price": 212.5,
            "fill_qty": 3,
            "entry_price": 199.0,
            "qty": 99,
        }
    )

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["fill_price"] == 212.5
    assert payload["fill_qty"] == 3.0


def test_record_runtime_fill_event_backfills_edge_fields(monkeypatch):
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    monkeypatch.setattr(
        engine,
        "_runtime_exec_event_persistence_enabled",
        lambda: True,
    )
    captured: dict[str, object] = {}

    def _fake_append_runtime_jsonl(*, env_key, default_relative, payload, failure_log):
        del env_key, default_relative, failure_log
        captured["payload"] = dict(payload)

    monkeypatch.setattr(engine, "_append_runtime_jsonl", _fake_append_runtime_jsonl)

    engine._record_runtime_fill_event(
        {
            "event": "fill_recorded",
            "symbol": "AAPL",
            "entry_price": 101.5,
            "qty": 2,
            "expected_edge_bps": "4.25",
            "realized_edge_bps": "1.5",
        }
    )

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["expected_net_edge_bps"] == 4.25
    assert payload["realized_net_edge_bps"] == 1.5


def test_persist_fill_derived_trade_record_includes_edge_telemetry(monkeypatch):
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    engine._cycle_account = {"id": "account-test"}
    engine.execution_mode = "paper"
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        engine,
        "_runtime_exec_event_persistence_enabled",
        lambda: True,
    )
    monkeypatch.setattr(live_trading, "record_trade_fill", lambda _payload: None)
    monkeypatch.setattr(
        engine,
        "_record_runtime_fill_event",
        lambda payload: captured.update({"payload": dict(payload)}),
    )
    monkeypatch.setattr(
        engine,
        "_update_symbol_loss_cooldown_from_fill",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        engine,
        "_arm_symbol_reentry_cooldown_from_fill",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        engine,
        "_reconcile_pending_tca_from_fill",
        lambda **_kwargs: None,
    )

    engine._persist_fill_derived_trade_record(
        symbol="AAPL",
        side="buy",
        filled_qty=5.0,
        fill_price=100.0,
        expected_price=100.2,
        order_id="oid-1",
        client_order_id="cid-1",
        order_status="filled",
        signal=None,
        timestamp=live_trading.datetime.now(live_trading.UTC),
        runtime_payload={"source": "live", "fee_amount": 0.25, "fee_currency": "USD", "fee_basis": "per_fill_total", "decision_id": "decision-test"},
        closing_position=False,
        expected_net_edge_bps=3.25,
        realized_net_edge_bps=1.75,
    )

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["event"] == "fill_recorded"
    assert payload["symbol"] == "AAPL"
    assert payload["expected_net_edge_bps"] == 3.25
    assert payload["realized_net_edge_bps"] == 1.75
    assert payload["fee_source"] == "broker_payload"
    assert payload["fee_amount"] == 0.25
    assert payload["fee_currency"] == "USD"
    assert payload["fee_basis"] == "per_fill_total"
    assert payload["decision_id"] == "decision-test"
    assert payload["account_id"] == "account-test"
    assert payload["trading_mode"] == "paper"
    assert payload["ts"] == payload["entry_time"]
    assert payload["fill_id_source"] == "derived_execution_fields"
    assert "decision_correlation_id" not in payload


def test_reprice_child_fill_reaches_tca_with_its_chain_root(monkeypatch):
    # Broker-reconcile path: the child's pending entry (written by the passive
    # reprice) carries the root; the fill event and the TCA reconcile get it.
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    engine._cycle_account = {"id": "account-test"}
    engine.execution_mode = "paper"
    engine._pending_orders = {
        "broker-child": {
            "client_order_id": "f39b6cabe6f70842-pr1",
            "root_client_order_id": "f39b6cabe6f70842",
            "paper_sampling_reservation_root": "f39b6cabe6f70842",
            "paper_sampling_generation": 1,
        }
    }
    captured: dict[str, object] = {}
    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(live_trading, "record_trade_fill", lambda _payload: None)
    monkeypatch.setattr(
        engine, "_record_runtime_fill_event", lambda payload: captured.update({"event": dict(payload)})
    )
    monkeypatch.setattr(engine, "_update_symbol_loss_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_arm_symbol_reentry_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(
        engine,
        "_reconcile_pending_tca_from_fill",
        lambda **kwargs: captured.update({"tca": dict(kwargs)}),
    )

    engine._persist_fill_derived_trade_record(
        symbol="AAPL",
        side="buy",
        filled_qty=1.0,
        fill_price=346.9,
        expected_price=347.0,
        order_id="broker-child",
        client_order_id="f39b6cabe6f70842-pr1",
        order_status="filled",
        signal=None,
        timestamp=live_trading.datetime.now(live_trading.UTC),
        runtime_payload={"source": "broker_reconcile"},
        closing_position=False,
    )

    event = captured["event"]
    tca = captured["tca"]
    assert isinstance(event, dict) and isinstance(tca, dict)
    assert event["paper_sampling_reservation_root"] == "f39b6cabe6f70842"
    assert tca["client_order_id"] == "f39b6cabe6f70842-pr1"
    assert tca["root_client_order_id"] == "f39b6cabe6f70842"


def test_broker_boundary_records_empty_positions_but_not_missing_response(monkeypatch):
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    engine._cycle_account = {"id": "account-test"}
    engine.execution_mode = "paper"
    captured = []
    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(engine, "_append_runtime_jsonl", lambda **kwargs: captured.append(kwargs["payload"]))
    monkeypatch.setattr(engine, "_update_position_tracker_snapshot", lambda *_: None)
    monkeypatch.setattr(engine, "_emit_runtime_snapshots_from_broker_sync", lambda **_: None)
    engine._update_broker_snapshot([], None)
    assert not captured
    engine._update_broker_snapshot([], [])
    assert captured[0]["positions"] == {}
    assert captured[0]["identity_verified"] is True
    assert captured[0]["positions_complete"] is True
    engine._update_broker_snapshot([], [{"symbol": "MSFT", "qty": "bad"}])
    assert captured[-1]["positions_complete"] is False


def test_persist_fill_derived_trade_record_includes_execution_attribution(monkeypatch):
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        engine,
        "_runtime_exec_event_persistence_enabled",
        lambda: True,
    )
    monkeypatch.setattr(live_trading, "record_trade_fill", lambda _payload: None)
    monkeypatch.setattr(
        engine,
        "_record_runtime_fill_event",
        lambda payload: captured.update({"payload": dict(payload)}),
    )
    monkeypatch.setattr(
        engine,
        "_update_symbol_loss_cooldown_from_fill",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        engine,
        "_arm_symbol_reentry_cooldown_from_fill",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        engine,
        "_reconcile_pending_tca_from_fill",
        lambda **_kwargs: None,
    )

    engine._persist_fill_derived_trade_record(
        symbol="AMZN",
        side="buy",
        filled_qty=1.0,
        fill_price=262.46,
        expected_price=262.50,
        order_id="oid-attr",
        client_order_id="cid-attr",
        order_status="filled",
        signal=None,
        timestamp=live_trading.datetime.now(live_trading.UTC),
        runtime_payload={
            "source": "live",
            "order_type": "limit",
            "time_in_force": "day",
            "submitted_limit_price": 262.55,
            "bid": 262.45,
            "ask": 262.55,
            "quote_age_ms": 425,
            "session_regime": "opening",
            "execution_profile": "balanced",
            "market_regime": "sideways",
            "volatility_regime": "low",
            "trend_regime": "flat",
        },
        closing_position=False,
        expected_net_edge_bps=8.0,
        realized_net_edge_bps=1.5,
    )

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["event"] == "fill_recorded"
    assert payload["order_type"] == "limit"
    assert payload["time_in_force"] == "day"
    assert payload["submitted_limit_price"] == 262.55
    assert payload["quote_age_ms"] == 425.0
    assert payload["session_regime"] == "opening"
    assert payload["session"] == "opening"
    assert payload["execution_profile"] == "balanced"
    assert payload["market_regime"] == "sideways"
    assert payload["volatility_regime"] == "low"
    assert payload["trend_regime"] == "flat"
    assert payload["order_id"] == "oid-attr"
    assert payload["broker_order_id"] == "oid-attr"
    assert payload["client_order_id"] == "cid-attr"
    assert payload["spread_bps"] > 0.0


def test_closing_fill_inherits_open_position_correlation_id(monkeypatch) -> None:
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    engine._position_correlation_ids = {"AMZN": "opp-entry-amzn"}
    captured: dict[str, object] = {}
    monkeypatch.setattr(engine, "_runtime_exec_event_persistence_enabled", lambda: True)
    monkeypatch.setattr(live_trading, "record_trade_fill", lambda _payload: None)
    monkeypatch.setattr(
        engine,
        "_record_runtime_fill_event",
        lambda payload: captured.update({"payload": dict(payload)}),
    )
    monkeypatch.setattr(engine, "_update_symbol_loss_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_arm_symbol_reentry_cooldown_from_fill", lambda **_kwargs: None)
    monkeypatch.setattr(engine, "_reconcile_pending_tca_from_fill", lambda **_kwargs: None)

    engine._persist_fill_derived_trade_record(
        symbol="AMZN",
        side="sell",
        filled_qty=1.0,
        fill_price=225.0,
        expected_price=225.0,
        order_id="exit-order",
        client_order_id="exit-client",
        order_status="filled",
        signal=None,
        timestamp=live_trading.datetime.now(live_trading.UTC),
        runtime_payload={"source": "session_close"},
        closing_position=True,
    )

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["correlation_id"] == "opp-entry-amzn"
    assert payload["position_entry_correlation_id"] == "opp-entry-amzn"
    assert engine.position_correlation_id("AMZN") is None


def test_persist_fill_derived_trade_record_includes_lineage_fields(monkeypatch):
    engine = live_trading.ExecutionEngine.__new__(live_trading.ExecutionEngine)
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        engine,
        "_runtime_exec_event_persistence_enabled",
        lambda: True,
    )
    monkeypatch.setattr(live_trading, "record_trade_fill", lambda _payload: None)
    monkeypatch.setattr(
        engine,
        "_record_runtime_fill_event",
        lambda payload: captured.update({"payload": dict(payload)}),
    )
    monkeypatch.setattr(
        engine,
        "_update_symbol_loss_cooldown_from_fill",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        engine,
        "_arm_symbol_reentry_cooldown_from_fill",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        engine,
        "_reconcile_pending_tca_from_fill",
        lambda **_kwargs: None,
    )
    engine._order_signal_meta = {
        "oid-2": live_trading._SignalMeta(
            signal=None,
            requested_qty=5,
            signal_weight=None,
            model_id="meta-model",
            model_version="meta-v2",
            config_snapshot_hash="cfg-meta",
        )
    }

    engine._persist_fill_derived_trade_record(
        symbol="MSFT",
        side="buy",
        filled_qty=5.0,
        fill_price=201.0,
        expected_price=201.2,
        order_id="oid-2",
        client_order_id="cid-2",
        order_status="filled",
        signal=None,
        timestamp=live_trading.datetime.now(live_trading.UTC),
        runtime_payload={
            "source": "live",
            "metadata": {
                "model_id": "runtime-model",
                "model_version": "runtime-v3",
                "config_snapshot_hash": "cfg-runtime",
            },
        },
        closing_position=False,
        expected_net_edge_bps=2.0,
        realized_net_edge_bps=1.0,
    )

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["event"] == "fill_recorded"
    assert payload["model_id"] == "runtime-model"
    assert payload["model_version"] == "runtime-v3"
    assert payload["config_snapshot_hash"] == "cfg-runtime"
