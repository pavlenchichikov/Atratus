"""Lightweight domain-playbook (skills) loader for the Analyst agent.

Each skill lives in ``analyst_skills/<slug>/SKILL.md`` with simple YAML-like
frontmatter (``name``, ``title``, ``description``, ``markets``, ``triggers``,
``priority``, ``enabled``) followed by concise Markdown analysis instructions.

Skills are pure text playbooks (zero arbitrary code execution) and strictly
bounded (at most 2 skills and 2200 chars per skill) so local and cloud models
stay focused on the JSON judgment schema.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SKILLS_DIR = BASE_DIR / "analyst_skills"
STATE_PATH = BASE_DIR / "_analyst_skills_state.json"

MAX_SKILLS_PER_CALL = 2
MAX_CHARS_PER_SKILL = 2200

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parse lightweight YAML-style frontmatter without external dependencies."""
    stripped = text.lstrip("\ufeff")
    if not stripped.startswith("---"):
        return {}, stripped.strip()
    lines = stripped.splitlines()
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, stripped.strip()

    meta: dict = {}
    for raw in lines[1:end_idx]:
        ln = raw.strip()
        if not ln or ln.startswith("#") or ":" not in ln:
            continue
        key, val = ln.split(":", 1)
        key = key.strip().lower()
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            items = [x.strip().strip("\"'") for x in val[1:-1].split(",") if x.strip()]
            meta[key] = items
        elif val.lower() in ("true", "yes", "1"):
            meta[key] = True
        elif val.lower() in ("false", "no", "0"):
            meta[key] = False
        else:
            v_clean = val.strip("\"'")
            try:
                meta[key] = int(v_clean)
            except ValueError:
                meta[key] = v_clean
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _load_state(state_path: Path | str | None = None) -> dict[str, bool]:
    path = Path(state_path if state_path is not None else STATE_PATH)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): bool(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def _save_state(state: dict[str, bool], state_path: Path | str | None = None) -> None:
    path = Path(state_path if state_path is not None else STATE_PATH)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def list_skills(
    skills_dir: Path | str | None = None,
    state_path: Path | str | None = None,
) -> list[dict]:
    """Return all discovered skills with metadata, effective enabled flag, and body."""
    sdir = Path(skills_dir if skills_dir is not None else SKILLS_DIR)
    if not sdir.is_dir():
        return []
    overrides = _load_state(state_path)
    out: list[dict] = []
    for child in sorted(sdir.iterdir()):
        if not child.is_dir():
            continue
        md_file = child / "SKILL.md"
        if not md_file.is_file():
            continue
        try:
            raw = md_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        meta, body = _parse_frontmatter(raw)
        name = str(meta.get("name") or child.name).strip().lower()
        markets_raw = meta.get("markets") or ["ALL"]
        if isinstance(markets_raw, str):
            markets_raw = [markets_raw]
        markets = [str(m).strip().upper() for m in markets_raw if str(m).strip()]
        triggers_raw = meta.get("triggers") or []
        if isinstance(triggers_raw, str):
            triggers_raw = [triggers_raw]
        triggers = [str(t).strip().lower() for t in triggers_raw if str(t).strip()]
        default_enabled = bool(meta.get("enabled", True))
        enabled = overrides.get(name, default_enabled)
        priority = int(meta.get("priority", 10)) if isinstance(meta.get("priority"), int) else 10
        out.append({
            "name": name,
            "title": str(meta.get("title") or name.replace("-", " ").title()),
            "description": str(meta.get("description") or ""),
            "markets": markets or ["ALL"],
            "triggers": triggers,
            "priority": priority,
            "enabled": enabled,
            "path": str(md_file),
            "body": body[:MAX_CHARS_PER_SKILL],
        })
    out.sort(key=lambda s: (-s["priority"], s["name"]))
    return out


def set_skill_enabled(
    name: str,
    enabled: bool,
    *,
    skills_dir: Path | str | None = None,
    state_path: Path | str | None = None,
) -> dict | None:
    """Enable or disable a skill by name in local state overrides."""
    target = str(name or "").strip().lower()
    available = {s["name"]: s for s in list_skills(skills_dir=skills_dir, state_path=state_path)}
    if target not in available:
        return None
    state = _load_state(state_path)
    state[target] = bool(enabled)
    _save_state(state, state_path)
    updated = dict(available[target])
    updated["enabled"] = bool(enabled)
    return updated


def create_skill(
    name: str,
    title: str,
    description: str,
    markets: list[str],
    body: str,
    *,
    triggers: list[str] | None = None,
    priority: int = 10,
    skills_dir: Path | str | None = None,
) -> Path:
    """Create or update a user Markdown skill safely inside ``analyst_skills/``."""
    slug = str(name or "").strip().lower()
    if not _SLUG_RE.match(slug):
        raise ValueError(f"Invalid skill slug {name!r}: use lowercase letters, digits, '-' or '_'")
    sdir = Path(skills_dir if skills_dir is not None else SKILLS_DIR)
    target_dir = sdir / slug
    target_dir.mkdir(parents=True, exist_ok=True)
    mkts = ", ".join(m.strip().upper() for m in (markets or ["ALL"]) if m.strip()) or "ALL"
    trgs = ", ".join(t.strip().lower() for t in (triggers or []) if t.strip())
    content = (
        "---\n"
        f"name: {slug}\n"
        f"title: {title.strip()}\n"
        f"description: {description.strip()}\n"
        f"markets: [{mkts}]\n"
        f"triggers: [{trgs}]\n"
        f"priority: {int(priority)}\n"
        "enabled: true\n"
        "---\n\n"
        f"{body.strip()}\n"
    )
    md_path = target_dir / "SKILL.md"
    md_path.write_text(content, encoding="utf-8")
    return md_path


def _infer_market(dossier: dict) -> str:
    mkt = str(dossier.get("market") or dossier.get("asset_class") or "").strip().upper()
    if mkt in ("RUS", "MOEX", "RU"):
        return "RUS"
    if mkt in ("CRYPTO", "US", "EU", "FOREX", "COMMOD", "ETFS", "INDICES"):
        return mkt
    asset = str(dossier.get("asset") or "").strip().upper()
    if asset:
        try:
            from config import radar_category

            cat = radar_category(asset)
            mapping = {
                "ru": "RUS",
                "us": "US",
                "eu": "EU",
                "crypto": "CRYPTO",
                "forex": "FOREX",
                "commodity": "COMMOD",
                "etf": "ETFS",
                "index": "INDICES",
            }
            return mapping.get(cat, "ALL")
        except Exception:
            pass
    return "ALL"


def _active_triggers(dossier: dict, session: bool = False) -> set[str]:
    found: set[str] = set()
    if session:
        found.add("session")

    cal = dossier.get("calendar") if isinstance(dossier.get("calendar"), dict) else {}
    macro = dossier.get("macro") if isinstance(dossier.get("macro"), dict) else {}

    # Earnings / dividend proximity
    for key in ("days_to_earnings", "earnings_days"):
        val = dossier.get(key) if dossier.get(key) is not None else cal.get(key)
        if isinstance(val, (int, float)) and abs(float(val)) <= 7:
            found.add("earnings")
    if dossier.get("earnings_recent") or dossier.get("upcoming_earnings") or cal.get("upcoming_earnings"):
        found.add("earnings")
    if dossier.get("dividend_ex_date") or dossier.get("dividend_yield") or cal.get("dividend_ex_date"):
        found.add("dividend")

    # Macro / central bank events
    if (
        dossier.get("macro_events")
        or dossier.get("cb_meeting_soon")
        or dossier.get("fomc_soon")
        or cal.get("macro_events")
        or macro.get("cb_meeting_soon")
    ):
        found.add("macro_event")

    # High volatility / tail-risk stress
    vix = dossier.get("vix_level") if dossier.get("vix_level") is not None else macro.get("vix_level")
    corr = dossier.get("cross_asset_corr") if dossier.get("cross_asset_corr") is not None else macro.get("cross_asset_corr")
    vol_ratio = dossier.get("vol_20_vs_60") if dossier.get("vol_20_vs_60") is not None else macro.get("vol_20_vs_60")
    if (
        (isinstance(vix, (int, float)) and float(vix) >= 25.0)
        or (isinstance(corr, (int, float)) and float(corr) >= 0.65)
        or (isinstance(vol_ratio, (int, float)) and float(vol_ratio) >= 1.50)
    ):
        found.add("high_vol")
    return found


def select_skills(
    dossier: dict,
    *,
    session: bool = False,
    max_skills: int = MAX_SKILLS_PER_CALL,
    explicit: list[str] | None = None,
    skills_dir: Path | str | None = None,
    state_path: Path | str | None = None,
) -> list[dict]:
    """Select up to ``max_skills`` enabled skills relevant to ``dossier``."""
    if (os.getenv("GTRADE_ANALYST_SKILLS") or "1").strip() == "0":
        return []
    all_skills = list_skills(skills_dir=skills_dir, state_path=state_path)
    if not all_skills:
        return []

    by_name = {s["name"]: s for s in all_skills}
    if explicit:
        picked = []
        for nm in explicit:
            s = by_name.get(str(nm).strip().lower())
            if s and s not in picked:
                picked.append(s)
        return picked[:max_skills]

    mkt = _infer_market(dossier)
    triggers = _active_triggers(dossier, session=session)

    scored: list[tuple[int, int, str, dict]] = []
    for sk in all_skills:
        if not sk["enabled"]:
            continue
        sk_mkts = sk["markets"]
        mkt_match = (mkt in sk_mkts) or ("ALL" in sk_mkts)
        if not mkt_match:
            continue
        sk_trgs = sk["triggers"]
        if sk_trgs and not (set(sk_trgs) & triggers):
            continue
        # Rank market-specific & trigger-matched playbooks ahead of generic ALL ones
        specificity = (2 if mkt in sk_mkts else 0) + (3 if (sk_trgs and (set(sk_trgs) & triggers)) else 0)
        scored.append((specificity, sk["priority"], sk["name"], sk))

    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [x[3] for x in scored[:max_skills]]


def build_prompt_block(
    dossier: dict,
    *,
    session: bool = False,
    explicit: list[str] | None = None,
    skills_dir: Path | str | None = None,
    state_path: Path | str | None = None,
) -> tuple[str, list[str]]:
    """Build a bounded prompt section for matched skills and return ``(text, names)``."""
    chosen = select_skills(
        dossier,
        session=session,
        explicit=explicit,
        skills_dir=skills_dir,
        state_path=state_path,
    )
    if not chosen:
        return "", []
    parts = ["\n\nDomain playbooks (apply these checklists strictly to the facts above):"]
    names: list[str] = []
    for sk in chosen:
        names.append(sk["name"])
        parts.append(f"\n### Playbook: {sk['title']} ({sk['name']})\n{sk['body']}")
    return "\n".join(parts) + "\n", names
