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
) -> int:
    """Start the local WebUI if needed and open the native desktop window."""
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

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
    parser = argparse.ArgumentParser(description="Atratus lightweight desktop window shell")
    parser.add_argument("--host", default="127.0.0.1", help="WebUI bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="WebUI port (default: 8000)")
    parser.add_argument("--path", default="/", help="Initial route, e.g. / or /live (default: /)")
    parser.add_argument("--width", type=int, default=1440, help="Initial window width")
    parser.add_argument("--height", type=int, default=920, help="Initial window height")
    parser.add_argument("--no-server", action="store_true", help="Attach only; do not start local server")
    parser.add_argument("--fallback-app", action="store_true", help="Use minimal browser --app window instead of pywebview")
    args = parser.parse_args(argv)
    return launch_desktop(
        host=args.host,
        port=args.port,
        path=args.path,
        width=args.width,
        height=args.height,
        start_server=not args.no_server,
        force_fallback=args.fallback_app,
    )


if __name__ == "__main__":
    raise SystemExit(main())
