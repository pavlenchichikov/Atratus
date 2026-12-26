"""Self-update engine for Atratus (Windows & macOS, standard library only).

Supports both git-cloned workspaces (`.git` present) and standalone installer
installations (ZIP release download). Strictly preserves user secrets, local
databases, and trained models (`.env`, `*.db`, `models/`, `data/`, `logs/`).

CLI usage:
    python -m core.updater --check
    python -m core.updater --apply [--rebuild-exe] [--yes]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO_SLUG = os.environ.get("ATRATUS_UPDATE_REPO", "pavlenchichikov/Atratus").strip() or "pavlenchichikov/Atratus"
RELEASES_API_URL = f"https://api.github.com/repos/{REPO_SLUG}/releases/latest"
ROOT_DIR = Path(__file__).resolve().parent.parent
VERSION_FILE = ROOT_DIR / "VERSION"
DEFAULT_VERSION = "1.8.0"

# Top-level paths and file suffixes that must NEVER be overwritten during archive updates.
PRESERVED_TOP_LEVEL = {
    ".env",
    ".git",
    ".venv",
    "venv",
    "models",
    "logs",
    "data",
    "__pycache__",
    "AtratusHub.exe",
    "AtratusCli.exe",
}
PRESERVED_SUFFIXES = (".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".log")


def parse_version(raw: str) -> tuple[int, ...]:
    """Parse a semantic version string like 'v1.8.0' or '1.8.0-rc1' into an int tuple."""
    if not raw:
        return (0, 0, 0)
    m = re.search(r"(\d+(?:\.\d+)*)", str(raw).strip())
    if not m:
        return (0, 0, 0)
    parts = [int(p) for p in m.group(1).split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if `latest` is strictly newer than `current`."""
    return parse_version(latest) > parse_version(current)


def get_local_version(root_dir: Path | None = None) -> str:
    """Resolve current local version from git tags, VERSION file, or default."""
    root = Path(root_dir) if root_dir is not None else ROOT_DIR
    ver_file = root / "VERSION"
    if (root / ".git").exists():
        try:
            res = subprocess.run(
                ["git", "describe", "--tags", "--abbrev=0"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip().lstrip("v")
        except Exception:
            pass
    if ver_file.exists():
        try:
            txt = ver_file.read_text(encoding="utf-8").strip()
            if txt:
                return txt.lstrip("v")
        except Exception:
            pass
    return DEFAULT_VERSION


def _fetch_release_via_web_redirect(repo_slug: str = REPO_SLUG, timeout: int = 8) -> dict:
    """Fallback release lookup via github.com/releases/latest redirect (no API rate limit)."""
    url = f"https://github.com/{repo_slug}/releases/latest"
    req = urllib.request.Request(url, headers={"User-Agent": "Atratus-Updater/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        final_url = str(resp.geturl() or url)
    m = re.search(r"/releases/tag/([^/?#]+)", final_url)
    if not m:
        raise ValueError(f"Could not parse release tag from {final_url}")
    tag = m.group(1).strip()
    version = tag.lstrip("v")
    return {
        "tag": tag,
        "version": version,
        "name": tag,
        "body": "",
        "html_url": final_url,
        "zipball_url": f"https://github.com/{repo_slug}/archive/refs/tags/{tag}.zip",
        "assets": [],
    }


def _fetch_release_via_git_tags(root: Path) -> dict | None:
    """Fallback release lookup via `git ls-remote --tags --refs origin`."""
    if not (root / ".git").exists():
        return None
    res = subprocess.run(
        ["git", "ls-remote", "--tags", "--refs", "origin"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None
    tags = []
    for line in res.stdout.splitlines():
        m = re.search(r"refs/tags/([^\s]+)$", line.strip())
        if m:
            t = m.group(1).strip()
            if parse_version(t) > (0, 0, 0):
                tags.append(t)
    if not tags:
        return None
    best = max(tags, key=parse_version)
    version = best.lstrip("v")
    return {
        "tag": best,
        "version": version,
        "name": best,
        "body": "",
        "html_url": f"https://github.com/{REPO_SLUG}/releases/tag/{best}",
        "zipball_url": f"https://github.com/{REPO_SLUG}/archive/refs/tags/{best}.zip",
        "assets": [],
    }


def fetch_latest_release(
    api_url: str = RELEASES_API_URL,
    timeout: int = 8,
    root_dir: Path | None = None,
) -> dict:
    """Fetch latest release metadata from GitHub (API -> web redirect -> git ls-remote)."""
    last_err: Exception | None = None
    try:
        req = urllib.request.Request(
            api_url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "Atratus-Updater/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        tag = str(data.get("tag_name") or "").strip()
        version = tag.lstrip("v")
        body = str(data.get("body") or "").strip()
        html_url = str(data.get("html_url") or f"https://github.com/{REPO_SLUG}/releases/latest")
        zipball_url = str(
            data.get("zipball_url")
            or (f"https://github.com/{REPO_SLUG}/archive/refs/tags/{tag}.zip" if tag else "")
        )
        assets = []
        for a in data.get("assets") or []:
            if isinstance(a, dict):
                assets.append({
                    "name": str(a.get("name") or ""),
                    "url": str(a.get("browser_download_url") or ""),
                    "size": int(a.get("size") or 0),
                })
        return {
            "tag": tag,
            "version": version,
            "name": str(data.get("name") or tag),
            "body": body,
            "html_url": html_url,
            "zipball_url": zipball_url,
            "assets": assets,
        }
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        last_err = exc

    try:
        return _fetch_release_via_web_redirect(REPO_SLUG, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        last_err = exc

    git_rel = _fetch_release_via_git_tags(Path(root_dir) if root_dir is not None else ROOT_DIR)
    if git_rel is not None:
        return git_rel

    if last_err is not None:
        raise last_err
    raise RuntimeError("Unable to determine latest release.")


def check_for_update(root_dir: Path | None = None, api_url: str = RELEASES_API_URL, timeout: int = 8) -> dict:
    """Compare local version against latest GitHub release."""
    root = Path(root_dir) if root_dir is not None else ROOT_DIR
    local_ver = get_local_version(root)
    result = {
        "current_version": local_ver,
        "latest_version": local_ver,
        "tag": f"v{local_ver}",
        "update_available": False,
        "is_git": (root / ".git").exists(),
        "html_url": f"https://github.com/{REPO_SLUG}/releases/latest",
        "zipball_url": "",
        "notes": "",
        "error": "",
    }
    try:
        rel = fetch_latest_release(api_url=api_url, timeout=timeout, root_dir=root)
        latest_ver = rel["version"] or local_ver
        result["latest_version"] = latest_ver
        result["tag"] = rel["tag"] or f"v{latest_ver}"
        result["html_url"] = rel["html_url"]
        result["zipball_url"] = rel["zipball_url"]
        result["notes"] = rel["body"]
        result["update_available"] = is_newer_version(latest_ver, local_ver)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        result["error"] = str(exc)
    return result


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _log(msg: str, pct: int | None = None) -> None:
    if pct is not None:
        print(f"[PROGRESS {pct}%] {msg}", flush=True)
    else:
        print(msg, flush=True)


def _should_preserve(rel_path: Path) -> bool:
    parts = rel_path.parts
    if not parts:
        return True
    if parts[0] in PRESERVED_TOP_LEVEL:
        return True
    name_low = rel_path.name.lower()
    return any(name_low.endswith(suf) for suf in PRESERVED_SUFFIXES)


def _apply_git_update(root: Path) -> tuple[bool, str]:
    """Update a git-cloned workspace via fast-forward pull."""
    _log("Fetching latest commits and tags from origin...", pct=25)
    fetch = subprocess.run(
        ["git", "fetch", "--tags", "origin"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if fetch.returncode != 0:
        return False, f"git fetch failed: {fetch.stderr.strip() or fetch.stdout.strip()}"

    _log("Applying fast-forward update (git pull --ff-only)...", pct=50)
    pull = subprocess.run(
        ["git", "pull", "--ff-only", "origin", "main"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if pull.returncode != 0:
        err = pull.stderr.strip() or pull.stdout.strip()
        return False, f"git pull --ff-only failed (local changes may conflict): {err}"

    out = pull.stdout.strip() or "Repository updated."
    return True, out


def _apply_archive_update(root: Path, zipball_url: str, target_version: str) -> tuple[bool, str]:
    """Download GitHub release zipball and copy updated source files safely."""
    if not zipball_url:
        return False, "Release archive URL is missing."

    tmp_dir = Path(tempfile.mkdtemp(prefix="atratus_update_"))
    try:
        zip_path = tmp_dir / "release.zip"
        _log(f"Downloading release archive ({target_version})...", pct=25)
        req = urllib.request.Request(
            zipball_url,
            headers={"User-Agent": "Atratus-Updater/1.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f)

        _log("Extracting archive...", pct=45)
        extract_dir = tmp_dir / "src"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                dest = (extract_dir / member.filename).resolve()
                if not str(dest).startswith(str(extract_dir.resolve())):
                    return False, f"Unsafe archive path detected: {member.filename}"
            zf.extractall(extract_dir)

        top_entries = [p for p in extract_dir.iterdir() if p.is_dir()]
        src_root = top_entries[0] if len(top_entries) == 1 else extract_dir

        _log("Updating project files (preserving .env, databases, and models)...", pct=65)
        updated_count = 0
        for src_file in src_root.rglob("*"):
            if src_file.is_dir():
                continue
            rel = src_file.relative_to(src_root)
            if _should_preserve(rel):
                continue
            dst_file = root / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            updated_count += 1

        if target_version:
            (root / "VERSION").write_text(f"{target_version.lstrip('v')}\n", encoding="utf-8")

        return True, f"Updated {updated_count} files to v{target_version.lstrip('v')}."
    except Exception as exc:
        return False, f"Archive update failed: {exc}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _install_requirements_if_changed(root: Path, old_req_hash: str) -> None:
    req_path = root / "requirements.txt"
    new_req_hash = _file_sha256(req_path)
    if new_req_hash and new_req_hash != old_req_hash:
        _log("requirements.txt changed — installing updated Python packages...", pct=78)
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(req_path), "--quiet"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if res.returncode != 0:
            _log(f"[WARN] pip install returned {res.returncode}: {res.stderr.strip()[:300]}")
        else:
            _log("Python dependencies updated.", pct=85)


def rebuild_windows_launchers_staged(root: Path) -> tuple[bool, str]:
    """Compile updated AtratusHub.exe.new and AtratusCli.exe.new on Windows without locking running EXEs."""
    if sys.platform != "win32":
        return False, "Not Windows"
    csc = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
    if not csc.exists():
        return False, f"csc.exe not found at {csc}"

    icon = root / "launcher" / "app.ico"
    icon_flag = [f"/win32icon:{icon}"] if icon.exists() else []

    hub_out = root / "AtratusHub.exe.new"
    cli_out = root / "AtratusCli.exe.new"
    src = root / "launcher" / "src"
    if not (src / "HubForm.cs").exists():
        return False, "launcher/src/HubForm.cs not found"

    _log("Compiling updated AtratusHub.exe.new...", pct=90)
    hub_cmd = [
        str(csc),
        "/nologo",
        "/target:winexe",
        f"/out:{hub_out}",
        *icon_flag,
        "/optimize+",
        "/r:System.Windows.Forms.dll,System.Drawing.dll,System.Web.Extensions.dll",
        str(src / "Localization.cs"),
        str(src / "CommandDefinition.cs"),
        str(src / "CommandOptions.cs"),
        str(src / "OptionsDialog.cs"),
        str(src / "ResultDialog.cs"),
        str(src / "AdvancedSettingsPanel.cs"),
        str(src / "HubForm.cs"),
        str(src / "HubProgram.cs"),
    ]
    res_hub = subprocess.run(hub_cmd, cwd=str(root), capture_output=True, text=True, timeout=60, check=False)
    if res_hub.returncode != 0:
        return False, f"AtratusHub.exe build failed: {res_hub.stdout.strip()} {res_hub.stderr.strip()}"

    cli_cmd = [
        str(csc),
        "/nologo",
        "/target:exe",
        f"/out:{cli_out}",
        *icon_flag,
        "/optimize+",
        str(src / "Localization.cs"),
        str(src / "CommandDefinition.cs"),
        str(src / "CommandOptions.cs"),
        str(src / "CliProgram.cs"),
    ]
    subprocess.run(cli_cmd, cwd=str(root), capture_output=True, text=True, timeout=60, check=False)
    return True, str(hub_out)


def apply_update(root_dir: Path | None = None, rebuild_exe: bool = False, api_url: str = RELEASES_API_URL) -> int:
    """Run full update workflow and return process exit code (0 = success)."""
    root = Path(root_dir) if root_dir is not None else ROOT_DIR
    _log("Checking latest Atratus release...", pct=10)
    info = check_for_update(root_dir=root, api_url=api_url)
    if info["error"]:
        _log(f"[ERROR] Failed to reach GitHub Releases: {info['error']}")
        return 2

    old_req_hash = _file_sha256(root / "requirements.txt")

    if info["is_git"]:
        ok, msg = _apply_git_update(root)
    else:
        ok, msg = _apply_archive_update(root, info["zipball_url"], info["latest_version"])

    if not ok:
        _log(f"[ERROR] {msg}")
        return 1

    _log(msg, pct=72)
    _install_requirements_if_changed(root, old_req_hash)

    if rebuild_exe and sys.platform == "win32":
        ok_b, msg_b = rebuild_windows_launchers_staged(root)
        if ok_b:
            _log(f"Staged launcher binary ready: {msg_b}", pct=96)
        else:
            _log(f"[WARN] Could not stage new AtratusHub.exe: {msg_b}")

    new_ver = get_local_version(root)
    _log(f"Update complete. Current version: v{new_ver}", pct=100)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Atratus self-updater")
    parser.add_argument("--check", action="store_true", help="Check latest release and print JSON")
    parser.add_argument("--apply", action="store_true", help="Apply update to workspace")
    parser.add_argument("--rebuild-exe", action="store_true", help="On Windows, compile AtratusHub.exe.new")
    args = parser.parse_args(argv)

    if args.check:
        info = check_for_update()
        print(json.dumps(info, ensure_ascii=False))
        return 0 if not info["error"] else 2

    if args.apply:
        return apply_update(rebuild_exe=args.rebuild_exe)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
