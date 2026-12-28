"""Tests for Analyst domain playbooks (core/analyst/skills.py + CLI + WebUI)."""

from __future__ import annotations

import json

from core.analyst import agent, skills


def test_builtin_skills_discovered(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "STATE_PATH", str(tmp_path / "state.json"))
    items = skills.list_skills()
    names = {item["name"] for item in items}
    assert {"moex-equities", "us-earnings", "crypto-perps", "macro-rate-day", "tail-risk-veto"} <= names
    assert all(item["enabled"] for item in items)
    assert all(item["body"] for item in items)


def test_select_skills_by_market_and_triggers(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.delenv("GTRADE_ANALYST_SKILLS", raising=False)

    # RUS equity -> moex-equities
    rus = skills.select_skills({"asset": "SBER", "market": "RUS"})
    assert [s["name"] for s in rus] == ["moex-equities"]

    # US equity near earnings -> us-earnings
    us_earn = skills.select_skills({
        "asset": "NVDA",
        "market": "US",
        "calendar": {"days_to_earnings": 2},
    })
    assert "us-earnings" in [s["name"] for s in us_earn]

    # Crypto with elevated VIX -> crypto-perps + tail-risk-veto (capped at 2)
    crypto_stress = skills.select_skills({
        "asset": "BTC",
        "market": "CRYPTO",
        "macro": {"vix_level": 31.5},
    })
    names = [s["name"] for s in crypto_stress]
    assert len(names) <= skills.MAX_SKILLS_PER_CALL
    assert "tail-risk-veto" in names
    assert "crypto-perps" in names


def test_kill_switch_disables_all_skills(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setenv("GTRADE_ANALYST_SKILLS", "0")

    block, used = skills.build_prompt_block({"asset": "SBER", "market": "RUS"})
    assert block == ""
    assert used == []


def test_toggle_skill_persists_and_blocks_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.delenv("GTRADE_ANALYST_SKILLS", raising=False)

    toggled = skills.set_skill_enabled("moex-equities", False)
    assert toggled["enabled"] is False
    assert skills.select_skills({"asset": "SBER", "market": "RUS"}) == []

    toggled = skills.set_skill_enabled("moex-equities", True)
    assert toggled["enabled"] is True
    assert [s["name"] for s in skills.select_skills({"asset": "SBER", "market": "RUS"})] == ["moex-equities"]

    assert skills.set_skill_enabled("does-not-exist", False) is None


def test_create_skill_and_explicit_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setattr(skills, "STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.delenv("GTRADE_ANALYST_SKILLS", raising=False)

    created_path = skills.create_skill(
        name="custom-oil",
        title="Oil Regime",
        description="Brent inventory checklist",
        markets=["COMMODITIES"],
        triggers=["macro"],
        body="Check weekly inventory surprise and backwardation.",
    )
    assert created_path.is_file()
    block, used = skills.build_prompt_block({"asset": "BRENT"}, explicit=["custom-oil"])
    assert used == ["custom-oil"]
    assert "Oil Regime" in block
    assert "backwardation" in block


def test_judge_injects_skill_block_and_records_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.delenv("GTRADE_ANALYST_SKILLS", raising=False)

    captured = []

    def fake_call(prompt_text):
        captured.append(prompt_text)
        return json.dumps({
            "direction": "flat",
            "conviction": 1,
            "vol_regime": "normal",
            "key_risk": "dividend gap",
            "thesis": "Waiting for clarity.",
            "evidence": ["close"],
        })

    dossier = {
        "asset": "SBER",
        "market": "RUS",
        "date": "2026-12-28",
        "close": 280.0,
        "atr": 4.2,
    }
    notes = {}
    res = agent.judge(dossier, call=fake_call, depth="brief", horizon=1, notes=notes)
    assert res is not None
    assert captured
    assert "Domain playbooks" in captured[0]
    assert "moex-equities" in captured[0]
    assert notes.get("skills") == ["moex-equities"]


def test_cli_skills_list_and_toggle(tmp_path, monkeypatch, capsys):
    import analyst

    monkeypatch.setattr(skills, "STATE_PATH", str(tmp_path / "state.json"))

    assert analyst.main(["skills"]) == 0
    out = capsys.readouterr().out
    assert "moex-equities" in out

    assert analyst.main(["skills", "--disable", "moex-equities"]) == 0
    assert "disabled" in capsys.readouterr().out

    assert analyst.main(["skills", "--enable", "moex-equities"]) == 0
    assert "enabled" in capsys.readouterr().out


def test_webapp_analyst_skills_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import webapp

    monkeypatch.setattr(skills, "STATE_PATH", str(tmp_path / "state.json"))
    client = TestClient(webapp.app)

    r = client.get("/api/analyst/skills")
    assert r.status_code == 200
    data = r.json()
    assert any(s["name"] == "moex-equities" for s in data["skills"])

    r2 = client.post("/api/analyst/skills/toggle", json={"name": "moex-equities", "enabled": False})
    assert r2.status_code == 200
    assert r2.json()["ok"] is True
    assert r2.json()["skill"]["enabled"] is False

    r3 = client.post("/api/analyst/skills/toggle", json={"name": "moex-equities", "enabled": True})
    assert r3.status_code == 200
    assert r3.json()["skill"]["enabled"] is True

    r4 = client.post("/api/analyst/skills/toggle", json={"name": "missing-skill", "enabled": False})
    assert r4.status_code == 404
