"""Tests for contextual empty DataFrame logging."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from ai_trading import meta_learning
from ai_trading.core import bot_engine


def _write_empty_csv(path: Path, header: list[str]) -> None:
    path.write_text(",".join(header) + "\n")


def test_parse_local_positions_logs_info_on_empty(caplog, tmp_path, monkeypatch):
    """_parse_local_positions should log info when the log is empty."""

    trade_log = tmp_path / "trades.csv"
    _write_empty_csv(trade_log, ["symbol", "qty", "side", "exit_time"])
    monkeypatch.setattr(bot_engine, "TRADE_LOG_FILE", str(trade_log))
    monkeypatch.setattr(bot_engine, "_PARSE_LOCAL_POSITIONS_EMPTY_EMITTED", False)
    monkeypatch.setattr(bot_engine, "_PARSE_LOCAL_POSITIONS_MISSING_EMITTED", False)

    with caplog.at_level(logging.INFO):
        bot_engine._parse_local_positions()
        bot_engine._parse_local_positions()

    records = [
        r
        for r in caplog.records
        if r.levelno == logging.INFO and trade_log.name in r.getMessage()
    ]
    assert len(records) == 1
    assert "PARSE_LOCAL_POSITIONS_EMPTY" in records[0].getMessage()


def test_parse_local_positions_warns_when_missing(caplog, tmp_path, monkeypatch):
    """_parse_local_positions should warn when the log file is missing."""

    trade_log = tmp_path / "trades.csv"
    # Intentionally do not create the file
    monkeypatch.setattr(bot_engine, "TRADE_LOG_FILE", str(trade_log))
    monkeypatch.setattr(bot_engine, "_PARSE_LOCAL_POSITIONS_EMPTY_EMITTED", False)
    monkeypatch.setattr(bot_engine, "_PARSE_LOCAL_POSITIONS_MISSING_EMITTED", False)

    with caplog.at_level(logging.WARNING):
        bot_engine._parse_local_positions()

    assert any(
        r.levelno == logging.WARNING
        and "PARSE_LOCAL_POSITIONS_MISSING" in r.getMessage()
        and trade_log.name in r.getMessage()
        for r in caplog.records
    )
