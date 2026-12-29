"""Lightweight native desktop window shell for the Atratus WebUI.

Runs the local FastAPI dashboard inside a dedicated OS WebView window
(WebView2 on Windows, WebKit on macOS) via pywebview to avoid the memory
overhead of a full browser with extensions and background tabs.

Can run in parallel with the browser WebUI: if port 8000 is already serving,
the desktop window attaches directly to the running server without starting
a second instance.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def _candidate_pythons() -> list[Path]:
    """Return likely Python executables for Atratus (venv, Anaconda, Miniconda, conda envs)."""
    candidates: list[Path] = []
    env_py = os.environ.get("ATRATUS_PYTHON")
    if env_py:
        candidates.append(Path(env_py))

    home = Path.home()
    if sys.platform == "win32":
        rel_py = Path("python.exe")
        candidates.extend([
            ROOT_DIR / ".venv" / "Scripts" / "python.exe",
            ROOT_DIR / "venv" / "Scripts" / "python.exe",
        ])
        roots = [
            home / "anaconda3",
            home / "miniconda3",
            home / "AppData" / "Local" / "anaconda3",
            home / "AppData" / "Local" / "miniconda3",
            Path(r"C:\ProgramData\anaconda3"),
            Path(r"C:\ProgramData\miniconda3"),
            Path(r"C:\anaconda3"),
            Path(r"C:\miniconda3"),
        ]
        for r in roots:
            candidates.append(r / rel_py)
            for env_name in ("jackpot_gpu", "torch_gpu", "atratus"):
                candidates.append(r / "envs" / env_name / rel_py)
    else:
        candidates.extend([
            ROOT_DIR / ".venv" / "bin" / "python",
            ROOT_DIR / "venv" / "bin" / "python",
            home / "anaconda3" / "bin" / "python",
            home / "miniconda3" / "bin" / "python",
            home / "miniforge3" / "bin" / "python",
            Path("/opt/homebrew/anaconda3/bin/python"),
            Path("/opt/anaconda3/bin/python"),
        ])

    seen: set[str] = set()
    out: list[Path] = []
    cur = str(Path(sys.executable).resolve()).lower()
    for p in candidates:
        try:
            if not p.exists():
                continue
            key = str(p.resolve()).lower()
        except OSError:
            continue
        if key == cur or key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def _clean_env_for_python(py_exe: Path) -> dict[str, str]:
    """Build a clean environment for `py_exe`, stripping Store Python vars and adding conda DLL paths."""
    env = os.environ.copy()
    for var in ("PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE"):
        env.pop(var, None)
    if sys.platform == "win32":
        py_dir = py_exe.parent
        extra = [
            str(py_dir),
            str(py_dir / "Library" / "mingw-w64" / "bin"),
            str(py_dir / "Library" / "usr" / "bin"),
            str(py_dir / "Library" / "bin"),
            str(py_dir / "Scripts"),
            str(py_dir / "DLLs"),
        ]
        existing = [p for p in extra if os.path.isdir(p)]
        if existing:
            env["PATH"] = os.pathsep.join(existing) + os.pathsep + env.get("PATH", "")
    return env


def _probe_python(py_exe: Path) -> tuple[bool, bool]:
    """Check whether `py_exe` can import (uvicorn+fastapi+numpy, webview)."""
    try:
        r = subprocess.run(
            [
                str(py_exe),
                "-c",
                "import importlib.util as u, fastapi, numpy, uvicorn; print(1, int(bool(u.find_spec('webview'))))",
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=8,
            env=_clean_env_for_python(py_exe),
        )
        if r.returncode == 0:
            parts = r.stdout.strip().split()
            if len(parts) == 2:
                return (parts[0] == "1", parts[1] == "1")
    except Exception:
        pass
    return (False, False)


def _ensure_project_python(argv: list[str] | None) -> int | None:
    """If the active Python lacks uvicorn/numpy/webview, transparently re-exec in the project env."""
    if os.environ.get("ATRATUS_DESKTOP_REEXEC") == "1":
        return None
    has_core = (
        importlib.util.find_spec("uvicorn") is not None
        and importlib.util.find_spec("fastapi") is not None
        and importlib.util.find_spec("numpy") is not None
    )
    has_webview = importlib.util.find_spec("webview") is not None
    if has_core and has_webview:
        return None

    best_uv_only: Path | None = None
    for cand in _candidate_pythons():
        ok_uv, ok_wv = _probe_python(cand)
        if ok_uv and ok_wv:
            env = _clean_env_for_python(cand)
            env["ATRATUS_DESKTOP_REEXEC"] = "1"
            print(f"[Atratus Desktop] Switching to project Python: {cand}")
            args = list(sys.argv[1:] if argv is None else argv)
            return subprocess.call([str(cand), str(Path(__file__).resolve()), *args], env=env)
        if ok_uv and best_uv_only is None:
            best_uv_only = cand

    if not has_core and best_uv_only is not None:
        env = _clean_env_for_python(best_uv_only)
        env["ATRATUS_DESKTOP_REEXEC"] = "1"
        print(f"[Atratus Desktop] Switching to project Python: {best_uv_only}")
        args = list(sys.argv[1:] if argv is None else argv)
        return subprocess.call([str(best_uv_only), str(Path(__file__).resolve()), *args], env=env)
    return None


def is_port_listening(host: str = "127.0.0.1", port: int = 8000, timeout: float = 0.25) -> bool:
    """Return True if a TCP service is accepting connections on host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_for_port(host: str, port: int, timeout_s: float = 20.0) -> bool:
    """Wait until host:port begins accepting TCP connections."""
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    while time.monotonic() < deadline:
        if is_port_listening(host, port, timeout=0.25):
            return True
        time.sleep(0.15)
    return False


class EmbeddedWebServer:
    """Runs uvicorn in a background daemon thread with clean shutdown."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        self.host = host
        self.port = int(port)
        self._server = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import uvicorn

        config = uvicorn.Config(
            "webapp:app",
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        # Do not install signal handlers from a worker thread
        self._server.install_signal_handlers = lambda: None
        self._thread = threading.Thread(target=self._server.run, daemon=True, name="atratus-webui")
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)


def _find_app_mode_browser() -> str | None:
    """Locate Edge or Chrome executable for standalone --app window fallback."""
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
            / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
            / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
            / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
            / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
        for p in candidates:
            if p.exists():
                return str(p)
    elif sys.platform == "darwin":
        for p in (
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ):
            if os.path.exists(p):
                return p
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _launch_app_mode_fallback(url: str, width: int, height: int, keep_alive: bool) -> int:
    """Open a minimal isolated --app window without extensions or tabs."""
    exe = _find_app_mode_browser()
    if not exe:
        import webbrowser

        print("[Atratus Desktop] pywebview and app-mode browser not found; opening default browser.")
        webbrowser.open(url)
        return 0

    profile_dir = Path(tempfile.gettempdir()) / "atratus_desktop_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        exe,
        f"--app={url}",
        f"--user-data-dir={profile_dir}",
        f"--window-size={width},{height}",
        "--disable-extensions",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-sync",
        "--disable-gpu",
        "--disable-gpu-compositing",
        "--disable-background-networking",
        "--disable-component-update",
        "--js-flags=--max-old-space-size=64",
        "--disk-cache-size=8388608",
        "--media-cache-size=524288",
        "--renderer-process-limit=1",
        "--process-per-site",
    ]
    print(f"[Atratus Desktop] Launching lightweight app window via {Path(exe).name} -> {url}")
    proc = subprocess.Popen(cmd)
    if keep_alive:
        proc.wait()
    return 0


def launch_desktop(
    host: str = "127.0.0.1",
    port: int = 8000,
    path: str = "/",
    width: int = 1440,
    height: int = 920,
    start_server: bool = True,
    force_fallback: bool = False,
    low_ram: bool = True,
) -> int:
    """Start the local WebUI if needed and open the native desktop window."""
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    if low_ram:
        # WebUI serving uses pure NumPy for DPG/IQL; skipping PyTorch/CUDA DLLs saves ~450 MB RAM,
        # skipping 23-page eager prewarming & heavy SWR saves ~600+ MB, and disabling Chromium GPU
        # compositing + capping V8 heap to 64 MB eliminates the separate GPU process (~60-100 MB).
        os.environ.setdefault("ATRATUS_NO_TORCH", "1")
        os.environ.setdefault("ATRATUS_LOW_RAM", "1")
        os.environ.setdefault(
            "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",
            "--js-flags=--max-old-space-size=64 --renderer-process-limit=1 --process-per-site "
            "--disable-gpu --disable-gpu-compositing --disable-gpu-shader-disk-cache "
            "--disable-background-networking --disable-component-update --disable-default-apps "
            "--disable-domain-reliability --no-pings --disable-extensions --disable-sync "
            "--disable-features=BackForwardCache,Prerender2,Translate,msSmartScreenProtection "
            "--disk-cache-size=8388608 --media-cache-size=524288",
        )

    norm_path = path if path.startswith("/") else f"/{path}"
    url = f"http://{host}:{port}{norm_path}"

    embedded: EmbeddedWebServer | None = None
    if start_server and not is_port_listening(host, port):
        print(f"[Atratus Desktop] Starting local server on {host}:{port} ...")
        embedded = EmbeddedWebServer(host=host, port=port)
        embedded.start()
        if not wait_for_port(host, port, timeout_s=25.0):
            print(f"[Atratus Desktop] Timed out waiting for {host}:{port}", file=sys.stderr)
            embedded.stop()
            return 1
    else:
        print(f"[Atratus Desktop] Attaching to running server at {url}")

    try:
        if not force_fallback:
            try:
                import webview  # type: ignore[import-not-found]
            except ImportError:
                webview = None
        else:
            webview = None

        if webview is not None:
            storage_dir = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "AtratusDesktop"
            storage_dir.mkdir(parents=True, exist_ok=True)
            webview.create_window(
                title="Atratus",
                url=url,
                width=width,
                height=height,
                min_size=(960, 620),
                resizable=True,
                text_select=True,
            )
            start_kwargs: dict[str, object] = {
                "private_mode": False,
                "storage_path": str(storage_dir),
            }
            if sys.platform == "win32":
                start_kwargs["gui"] = "edgechromium"
            print(f"[Atratus Desktop] Opening native WebView window -> {url}")
            webview.start(**start_kwargs)
            return 0

        return _launch_app_mode_fallback(url, width=width, height=height, keep_alive=embedded is not None)
    finally:
        if embedded is not None:
            print("[Atratus Desktop] Window closed; stopping embedded server.")
            embedded.stop()


def main(argv: list[str] | None = None) -> int:
    reexec_rc = _ensure_project_python(argv)
    if reexec_rc is not None:
        return reexec_rc
    parser = argparse.ArgumentParser(description="Atratus lightweight desktop window shell")
    parser.add_argument("--host", default="127.0.0.1", help="WebUI bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="WebUI port (default: 8000)")
    parser.add_argument("--path", default="/", help="Initial route, e.g. / or /live (default: /)")
    parser.add_argument("--width", type=int, default=1440, help="Initial window width")
    parser.add_argument("--height", type=int, default=920, help="Initial window height")
    parser.add_argument("--no-server", action="store_true", help="Attach only; do not start local server")
    parser.add_argument("--fallback-app", action="store_true", help="Use minimal browser --app window instead of pywebview")
    parser.add_argument("--no-low-ram", action="store_true", help="Disable low-RAM mode (preload all 23 pages & PyTorch)")
    args = parser.parse_args(argv)
    return launch_desktop(
        host=args.host,
        port=args.port,
        path=args.path,
        width=args.width,
        height=args.height,
        start_server=not args.no_server,
        force_fallback=args.fallback_app,
        low_ram=not args.no_low_ram,
    )


if __name__ == "__main__":
    raise SystemExit(main())
