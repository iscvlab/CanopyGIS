"""Pytest wrapper for the legacy dependency-light Canopy V2 unit suite."""

from __future__ import annotations

import pathlib
import runpy


def test_legacy_canopy_v2_script():
    script_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "test_canopy_v2.py"
    runpy.run_path(str(script_path), run_name="__main__")
