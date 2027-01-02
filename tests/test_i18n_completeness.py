"""Regression tests for WebUI EN/RU localization purity and completeness."""

from __future__ import annotations

import re
import sqlite3
from html.parser import HTMLParser
from pathlib import Path

from fastapi.testclient import TestClient

import config
import webapp
from core import asset_names

REPO = Path(__file__).resolve().parent.parent
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")


class _VisibleCyrillicScanner(HTMLParser):
    """Collect Cyrillic text/attributes visible in default EN HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.skip = 0
        self.hits: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "svg", "noscript"):
            self.skip += 1
            return
        if not self.skip:
            for key, val in attrs:
                if key in ("data-i18n-ru", "data-label"):
                    continue
                if val and CYRILLIC_RE.search(val):
                    self.hits.append(f"attr:{key}={val[:60]}")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "svg", "noscript") and self.skip > 0:
            self.skip -= 1

    def handle_data(self, data: str) -> None:
        if not self.skip and CYRILLIC_RE.search(data):
            self.hits.append(f"text:{data.strip()[:60]}")


def test_asset_labels_en_contain_zero_cyrillic():
    leaks = {k: v for k, v in asset_names.ASSET_LABELS_EN.items() if CYRILLIC_RE.search(v)}
    assert leaks == {}, f"Russian text leaked into ASSET_LABELS_EN: {leaks}"
    assert asset_names.asset_label("SBER", "en") == "Sberbank"
    assert asset_names.asset_label("SBER", "ru") == "Сбербанк"
    assert asset_names.asset_label("USDRUB", "en") == "US Dollar / Russian Ruble"
    assert asset_names.asset_label("USDRUB", "ru") == "Доллар / Рубль"


def test_templates_have_zero_visible_cyrillic_in_english_source():
    leaks: dict[str, list[str]] = {}
    for tmpl in sorted((REPO / "templates").glob("*.html")):
        scanner = _VisibleCyrillicScanner()
        scanner.feed(tmpl.read_text(encoding="utf-8"))
        if scanner.hits:
            leaks[tmpl.name] = scanner.hits[:5]
    assert leaks == {}, f"Templates contain visible Cyrillic in EN HTML: {leaks}"


def test_i18n_js_covers_radar_groups_nav_and_has_clean_en_switcher():
    src = (REPO / "static" / "js" / "i18n.js").read_text(encoding="utf-8")
    m_dict = re.search(r"var DICT\s*=\s*\{(.*?)\n  \};", src, re.DOTALL)
    assert m_dict is not None
    keys = {
        km.group(1).replace('\\"', '"').replace("\\\\", "\\")
        for km in re.finditer(r'^\s*"((?:[^"\\]|\\.)+)"\s*:', m_dict.group(1), re.MULTILINE)
    }

    missing_groups = [g for g in config.RADAR_GROUPS if g not in keys]
    assert missing_groups == [], f"RADAR_GROUPS missing from i18n DICT: {missing_groups}"

    required_ui = [
        "Derivatives & Options",
        "Performance",
        "Analytics",
        "Display settings",
        "Setup Wizard →",
        "Model Training & Selective Retraining",
        "First-Time Setup Wizard",
        "Active Trades & Exit Monitor",
        "TAKE PROFIT",
        "STOP HIT",
        "PULLBACK HIT",
    ]
    missing_ui = [k for k in required_ui if k not in keys]
    assert missing_ui == [], f"Core UI keys missing from i18n DICT: {missing_ui}"

    assert "click to switch to Russian" in src
    assert "click to switch to Русский" not in src
    assert "applyDataI18nPairs" in src


def test_rendered_en_pages_have_zero_cyrillic(tmp_path, monkeypatch):
    import performance_tracker
    from core import dashboard, experience, signal_noise, track_record

    db = str(tmp_path / "market.db")
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE prediction_log ("
        "date TEXT, asset TEXT, signal TEXT, probability REAL, "
        "actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL)"
    )
    con.execute(
        "INSERT INTO prediction_log VALUES "
        "('2026-06-10','SBER','BUY',0.64,NULL,NULL,0.64,NULL)"
    )
    con.execute(
        "INSERT INTO prediction_log VALUES "
        "('2026-06-10','BTC','BUY',0.62,NULL,NULL,0.62,NULL)"
    )
    con.commit()
    con.close()

    monkeypatch.setattr(track_record, "DB_PATH", db)
    monkeypatch.setattr(performance_tracker, "DB_PATH", db)
    monkeypatch.setattr(performance_tracker, "_ENGINE", None)
    monkeypatch.setattr(experience, "DB_PATH", db)
    monkeypatch.setattr(signal_noise, "DB_PATH", db)
    dashboard.cache_clear()

    client = TestClient(webapp.app)
    for route in ("/", "/radar", "/today", "/derivatives", "/setup", "/models", "/asset/SBER"):
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"
        scanner = _VisibleCyrillicScanner()
        scanner.feed(resp.text)
        assert scanner.hits == [], f"EN route {route} leaked Cyrillic: {scanner.hits[:5]}"
