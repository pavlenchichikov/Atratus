"""Every Atratus process opts out of Windows power throttling: a process whose window is not
in front is moved to the efficiency cores after a few seconds and runs about 4x slower."""
import os

import pytest

from core import win_qos


def test_it_is_a_quiet_no_op_off_windows(monkeypatch):
    monkeypatch.setattr(win_qos.os, "name", "posix")
    assert win_qos.full_speed() is False


def test_a_failing_system_call_never_stops_the_process(monkeypatch):
    monkeypatch.setattr(win_qos.os, "name", "nt")

    def boom(*a, **k):
        raise OSError("no such dll")
    monkeypatch.setattr(win_qos.ctypes, "WinDLL", boom, raising=False)
    assert win_qos.full_speed() is False


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_on_windows_the_process_is_set_to_never_throttle():
    assert win_qos.full_speed() is True
    assert win_qos.throttling_off() is True


def test_importing_the_package_applies_it():
    import core
    assert core.FULL_SPEED == (os.name == "nt")
