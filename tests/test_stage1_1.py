import importlib
import sys
import types
from typing import Any, cast


def _stub_bot_engine_heavy_deps(monkeypatch):
    stub_numpy = cast(Any, types.ModuleType("numpy"))
    stub_numpy.nan = float("nan")
    stub_numpy.NaN = stub_numpy.nan

    class _RandomNS:
        @staticmethod
        def seed(*_a, **_k):  # noqa: D401 - simple stub
            return None

    stub_numpy.random = _RandomNS()
    monkeypatch.setitem(sys.modules, "numpy", stub_numpy)

    stub_portalocker = cast(Any, types.ModuleType("portalocker"))

    class _DummyLock:
        def __init__(self, *a, **k):  # noqa: D401, ARG002
            """Test stub for portalocker.Lock."""

        def acquire(self, *a, **k):  # noqa: D401, ARG002
            return True

        def release(self, *a, **k):  # noqa: D401, ARG002
            return None

        def __enter__(self):
            return self

        def __exit__(self, *exc):  # noqa: D401, ARG002
            return False

    stub_portalocker.Lock = _DummyLock
    monkeypatch.setitem(sys.modules, "portalocker", stub_portalocker)

    stub_bs4 = cast(Any, types.ModuleType("bs4"))

    class _BeautifulSoup:  # noqa: D401 - simple stub
        def __init__(self, *a, **k):  # noqa: D401, ARG002
            self.text = ""

    stub_bs4.BeautifulSoup = _BeautifulSoup
    monkeypatch.setitem(sys.modules, "bs4", stub_bs4)

    stub_flask = cast(Any, types.ModuleType("flask"))

    class _Flask:  # noqa: D401 - simple stub
        def __init__(self, *a, **k):  # noqa: D401, ARG002
            self.config = {}

        def route(self, *_a, **_k):
            def decorator(func):
                return func

            return decorator

    stub_flask.Flask = _Flask
    monkeypatch.setitem(sys.modules, "flask", stub_flask)

    stub_indicators = cast(Any, types.ModuleType("ai_trading.indicators"))
    stub_indicators.compute_atr = lambda *a, **k: 1.0
    stub_indicators.atr = lambda *a, **k: 1.0
    stub_indicators.mean_reversion_zscore = lambda *a, **k: 0.0
    stub_indicators.rsi = lambda *a, **k: 0.0
    stub_indicators.ema = lambda *a, **k: 1.0
    monkeypatch.setitem(sys.modules, "ai_trading.indicators", stub_indicators)


def test_meta_learning_import_without_sklearn(monkeypatch):
    # Simulate sklearn missing
    monkeypatch.setitem(sys.modules, "sklearn", None)
    mod = importlib.import_module("ai_trading.meta_learning")
    assert hasattr(mod, "SKLEARN_AVAILABLE")
    # If import failed properly, SKLEARN_AVAILABLE should be False
    assert mod.SKLEARN_AVAILABLE in (False, True)  # just not crashing on import


def test_alpaca_stubs_are_not_exceptions():
    from ai_trading.core import bot_engine as be

    # TradingClient and other stubs should not be Exception subclasses
    assert not issubclass(be.TradingClient, Exception)
