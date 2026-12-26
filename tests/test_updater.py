"""Unit tests for core.updater self-update engine."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from core import updater


def test_parse_and_compare_versions():
    assert updater.parse_version("v1.8.0") == (1, 8, 0)
    assert updater.parse_version("1.10.2") == (1, 10, 2)
    assert updater.is_newer_version("v1.8.1", "1.8.0") is True
    assert updater.is_newer_version("1.10.0", "1.9.9") is True
    assert updater.is_newer_version("v1.8.0", "1.8.0") is False
    assert updater.is_newer_version("1.7.9", "1.8.0") is False


def test_get_local_version_from_version_file(tmp_path: Path):
    (tmp_path / "VERSION").write_text("v1.9.2\n", encoding="utf-8")
    assert updater.get_local_version(tmp_path) == "1.9.2"


def test_archive_update_preserves_user_data_and_updates_code(tmp_path: Path, monkeypatch):
    # Prepare existing workspace with user secrets, db, models, and old code
    (tmp_path / ".env").write_text("FINAM_API_SECRET=keep_me\n", encoding="utf-8")
    (tmp_path / "market.db").write_bytes(b"SQLITE_USER_DATA")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "custom.json").write_text('{"keep": true}', encoding="utf-8")
    (tmp_path / "app.py").write_text("VERSION = 'old'\n", encoding="utf-8")

    # Build a fake GitHub release zipball with a top-level folder
    zip_path = tmp_path / "fake_release.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("repo-v1.9.0/app.py", "VERSION = 'new'\n")
        zf.writestr("repo-v1.9.0/core/new_mod.py", "X = 42\n")
        zf.writestr("repo-v1.9.0/.env", "FINAM_API_SECRET=OVERWRITTEN\n")
        zf.writestr("repo-v1.9.0/market.db", "WIPED")
        zf.writestr("repo-v1.9.0/models/custom.json", '{"keep": false}')

    class _FakeResp:
        def __init__(self, p: Path):
            self._fh = p.open("rb")

        def read(self, n=-1):
            return self._fh.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self._fh.close()

    monkeypatch.setattr(updater.urllib.request, "urlopen", lambda req, timeout=120: _FakeResp(zip_path))

    ok, msg = updater._apply_archive_update(tmp_path, "https://example.invalid/release.zip", "1.9.0")
    assert ok is True, msg
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "VERSION = 'new'\n"
    assert (tmp_path / "core" / "new_mod.py").read_text(encoding="utf-8") == "X = 42\n"
    assert (tmp_path / "VERSION").read_text(encoding="utf-8").strip() == "1.9.0"
    # User files must remain untouched
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "FINAM_API_SECRET=keep_me\n"
    assert (tmp_path / "market.db").read_bytes() == b"SQLITE_USER_DATA"
    assert json.loads((tmp_path / "models" / "custom.json").read_text(encoding="utf-8")) == {"keep": True}


def test_check_for_update_mocked(tmp_path: Path, monkeypatch):
    (tmp_path / "VERSION").write_text("1.8.0\n", encoding="utf-8")
    monkeypatch.setattr(
        updater,
        "fetch_latest_release",
        lambda api_url=updater.RELEASES_API_URL, timeout=8, root_dir=None: {
            "tag": "v1.8.1",
            "version": "1.8.1",
            "name": "v1.8.1",
            "body": "Bug fixes and improvements",
            "html_url": "https://github.com/pavlenchichikov/Atratus/releases/tag/v1.8.1",
            "zipball_url": "https://example.invalid/v1.8.1.zip",
            "assets": [],
        },
    )
    info = updater.check_for_update(tmp_path)
    assert info["current_version"] == "1.8.0"
    assert info["latest_version"] == "1.8.1"
    assert info["update_available"] is True
    assert info["error"] == ""
