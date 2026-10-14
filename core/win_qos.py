"""Run at full speed on Windows 11 hybrid CPUs.

A process whose window is not in front (a server, a scan left running, a worker) is marked
for power throttling: after about three seconds of work its threads go to the efficiency
cores. Measured 2026-10-14 on an i5-12450H: the same pure-Python loop 0.09 s, then 0.40 s,
with the load moving from cores 0-7 to 8-11. Opting out keeps it on the performance cores.
"""
import ctypes
import os

_POWER_THROTTLING = 4            # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_EXECUTION_SPEED = 0x1           # PROCESS_POWER_THROTTLING_EXECUTION_SPEED


class _State(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]


def _kernel():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    k.GetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    return k


def full_speed():
    """Tell Windows never to throttle this process. True when it took; never raises."""
    if os.name != "nt":
        return False
    try:
        k = _kernel()
        s = _State(1, _EXECUTION_SPEED, 0)      # we decide the speed bit, and it is off
        return bool(k.SetProcessInformation(k.GetCurrentProcess(), _POWER_THROTTLING,
                                            ctypes.byref(s), ctypes.sizeof(s)))
    except Exception:
        return False


def throttling_off():
    """True when this process is set to never throttle (what full_speed asks for)."""
    if os.name != "nt":
        return False
    try:
        k = _kernel()
        s = _State(1, 0, 0)
        ok = k.GetProcessInformation(k.GetCurrentProcess(), _POWER_THROTTLING, ctypes.byref(s), ctypes.sizeof(s))
        return bool(ok) and bool(s.ControlMask & _EXECUTION_SPEED) and not s.StateMask & _EXECUTION_SPEED
    except Exception:
        return False
