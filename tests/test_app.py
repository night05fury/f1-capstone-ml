"""Lightweight Streamlit AppTest smoke test for app.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import f1_engine.live as live_mod

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_app_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_mod, "_fetch_json", lambda url, timeout=8.0: None)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert len(at.tabs) == 4
