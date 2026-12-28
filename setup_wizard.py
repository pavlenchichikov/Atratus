"""Guided first-time setup and readiness orchestrator for Atratus.

Provides:
- Pre-flight environment diagnostics (Python, packages, GPU/CPU, disk space, configs).
- Safe creation of default configuration files from ``*.example.*`` templates.
- Disk-artifact readiness detection across databases, models, policies, and logs.
- Resumable multi-step pipeline execution with ``lite``, ``full``, and ``live`` profiles
  and checkpoint persistence in ``_setup_state.json``.

Usage:
    python setup_wizard.py --check
    python setup_wizard.py --profile lite
    python setup_wizard.py --profile full
    python setup_wizard.py --profile live
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = "_setup_state.json"
LOG_FILE = "_setup_wizard.log"

EXAMPLE_CONFIG_PAIRS: tuple[tuple[str, str], ...] = (
    (".env.example", ".env"),
    ("auto_trader_config.example.json", "auto_trader_config.json"),
    ("macro_calendar.example.json", "macro_calendar.json"),
    ("scheduler_config.example.json", "scheduler_config.json"),
    ("watchlist.example.json", "watchlist.json"),
    ("adopted_genome.example.json", "adopted_genome.json"),
)

REQUIRED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "lightgbm",
    "catboost",
    "torch",
    "fastapi",
    "uvicorn",
)

MIN_DISK_GB = 4.0


STEP_CATALOG: dict[str, dict] = {
    "configs": {
        "id": "configs",
        "title_en": "Initialize default configuration files",
        "title_ru": "Создание базовых конфигов (.env и JSON)",
        "desc_en": "Copy missing .env and *.json configs from *.example templates without overwriting user files.",
        "desc_ru": "Копирование .env и *.json из шаблонов *.example без перезаписи существующих настроек.",
        "cmd": None,
        "est_min_gpu": 0.1,
        "est_min_cpu": 0.1,
    },
    "market_db": {
        "id": "market_db",
        "title_en": "Download daily & weekly market history",
        "title_ru": "Загрузка дневной и недельной истории котировок",
        "desc_en": "Fetch multi-year OHLCV bars (Yahoo, MOEX, Binance) and macro/micro feeds into market.db.",
        "desc_ru": "Загрузка многолетних баров (Yahoo, MOEX, Binance) и макро/микро данных в market.db.",
        "cmd": ["data_engine.py"],
        "est_min_gpu": 6.0,
        "est_min_cpu": 6.0,
    },
    "intraday_db": {
        "id": "intraday_db",
        "title_en": "Download 1-hour intraday bars",
        "title_ru": "Загрузка часовых (1H) баров",
        "desc_en": "Populate intraday.db with 1H history for intraday reach probabilities and 1H Universal RL.",
        "desc_ru": "Заполнение intraday.db часовыми свечами для внутридневных уровней и 1H Universal RL.",
        "cmd": ["intraday_fetch.py", "--new"],
        "est_min_gpu": 5.0,
        "est_min_cpu": 5.0,
    },
    "session_split": {
        "id": "session_split",
        "title_en": "Train Session Split v4 directional models",
        "title_ru": "Обучение базовых моделей Session Split v4",
        "desc_en": "Train cross-sectional directional ensembles across all 8 markets.",
        "desc_ru": "Обучение кросс-секционных ансамблей направления по всем 8 рынкам.",
        "cmd": ["-m", "core.session_split", "--train"],
        "est_min_gpu": 6.0,
        "est_min_cpu": 18.0,
    },
    "session_oof": {
        "id": "session_oof",
        "title_en": "Build Session Split out-of-sample (OOF) predictions",
        "title_ru": "Расчёт OOS-калибровки Session Split",
        "desc_en": "Generate out-of-sample session scores used by timing policy and audit dashboards.",
        "desc_ru": "Генерация отложенных (OOS) оценок для политики тайминга и аудита моделей.",
        "cmd": ["-m", "core.session_split", "--oof"],
        "est_min_gpu": 8.0,
        "est_min_cpu": 24.0,
    },
    "vol_regime": {
        "id": "vol_regime",
        "title_en": "Train Volatility Regime v4 models",
        "title_ru": "Обучение моделей режима волатильности v4",
        "desc_en": "Train global and per-group HAR-CJ volatility regime ensembles.",
        "desc_ru": "Обучение глобального и групповых ансамблей HAR-CJ режима волатильности.",
        "cmd": ["-m", "core.vol_regime", "--train"],
        "est_min_gpu": 2.0,
        "est_min_cpu": 4.0,
    },
    "hybrid_rank": {
        "id": "hybrid_rank",
        "title_en": "Train Hybrid Rank v2 (5-day ranking)",
        "title_ru": "Обучение Hybrid Rank v2 (5-дневный ранг)",
        "desc_en": "Train 5-day within-group cross-sectional ranking stack.",
        "desc_ru": "Обучение 5-дневного внутригруппового стека ранжирования.",
        "cmd": ["-m", "core.hybrid_rank", "--train"],
        "est_min_gpu": 6.0,
        "est_min_cpu": 18.0,
    },
    "levels": {
        "id": "levels",
        "title_en": "Calibrate Sniper price levels policy",
        "title_ru": "Калибровка торговых уровней (Sniper Levels)",
        "desc_en": "Optimize ATR entry zones, trailing stops, and take-profit targets (levels_policy.json).",
        "desc_ru": "Подбор ATR-зон входа, трейлинг-стопов и целей тейк-профита (levels_policy.json).",
        "cmd": ["train_levels.py"],
        "est_min_gpu": 1.5,
        "est_min_cpu": 2.0,
    },
    "timing": {
        "id": "timing",
        "title_en": "Train Session Timing policy (ENTER/HOLD/EXIT)",
        "title_ru": "Обучение политики тайминга (ENTER/HOLD/EXIT)",
        "desc_en": "Optimize per-market entry/hold/exit thresholds (timing_policy_session.json).",
        "desc_ru": "Оптимизация порогов входа, удержания и выхода по рынкам (timing_policy_session.json).",
        "cmd": ["train_timing.py", "--signal", "session", "--by-market"],
        "est_min_gpu": 2.0,
        "est_min_cpu": 3.0,
    },
    "rl": {
        "id": "rl",
        "title_en": "Train 1H Universal RL policies (DPG / IQL / Snell)",
        "title_ru": "Обучение 1H Universal RL (DPG / IQL / Snell)",
        "desc_en": "Train cross-market continuous sizing and intraday execution RL policies.",
        "desc_ru": "Обучение кросс-рыночных RL-политик сайзинга и оптимального входа.",
        "cmd": ["train_rl.py"],
        "est_min_gpu": 6.0,
        "est_min_cpu": 15.0,
    },
    "first_predict": {
        "id": "first_predict",
        "title_en": "Run initial Radar predictions",
        "title_ru": "Первый расчёт сигналов радара (Predict)",
        "desc_en": "Score all assets, populate prediction_log, and initialize WebUI radar caches.",
        "desc_ru": "Расчёт сигналов по всем активам, заполнение журнала и подготовка WebUI радара.",
        "cmd": ["predict.py"],
        "est_min_gpu": 1.0,
        "est_min_cpu": 1.5,
    },
    "live_bootstrap": {
        "id": "live_bootstrap",
        "title_en": "Bootstrap Live RL (1m/1s feeds & Online RL)",
        "title_ru": "Инициализация Live RL (1m/1s бары и Online RL)",
        "desc_en": "Fetch live 1m/1s bars and train the Online RL execution model for /live.",
        "desc_ru": "Загрузка живых 1m/1s баров и первичное обучение Online RL для экрана /live.",
        "cmd": ["live_intraday.py", "--bootstrap-rl", "--target-precision", "85", "--limit", "50"],
        "est_min_gpu": 3.0,
        "est_min_cpu": 4.0,
    },
}

PROFILES: dict[str, dict] = {
    "lite": {
        "id": "lite",
        "name_en": "Quick Start (Lite)",
        "name_ru": "Быстрый старт (Lite)",
        "desc_en": "Minimum required steps to get live daily Radar signals & Sniper price levels working fast.",
        "desc_ru": "Минимальный набор шагов, чтобы быстро запустить радар сигналов и торговые уровни.",
        "steps": ["configs", "market_db", "session_split", "vol_regime", "levels", "first_predict"],
    },
    "full": {
        "id": "full",
        "name_en": "Full Setup (All Models + 1H RL)",
        "name_ru": "Полная установка (все модели + 1H RL)",
        "desc_en": "Complete pipeline: daily & 1H history, Session Split + OOF, Hybrid Rank, Vol Regime, Timing, Levels & 1H RL.",
        "desc_ru": "Полный конвейер: дневная и 1H история, Session Split + OOF, Hybrid Rank, Vol Regime, Timing, Levels и 1H RL.",
        "steps": [
            "configs",
            "market_db",
            "intraday_db",
            "session_split",
            "session_oof",
            "vol_regime",
            "hybrid_rank",
            "levels",
            "timing",
            "rl",
            "first_predict",
        ],
    },
    "live": {
        "id": "live",
        "name_en": "Live Intraday RL Only",
        "name_ru": "Только Live RL (1m/1s интрадей)",
        "desc_en": "Fast setup for the 24/7 /live 1m/1s monitor and Online RL without waiting for daily models.",
        "desc_ru": "Быстрый старт для 24/7 монитора /live (1m/1s) и Online RL без ожидания дневных моделей.",
        "steps": ["configs", "live_bootstrap"],
    },
}


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _state_path(base_dir: Path | str | None = None) -> Path:
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    return root / STATE_FILE


def load_state(base_dir: Path | str | None = None) -> dict:
    path = _state_path(base_dir)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "status": "idle",
        "profile": "lite",
        "current_step": None,
        "started_at": None,
        "updated_at": None,
        "steps": {},
    }


def save_state(state: dict, base_dir: Path | str | None = None) -> None:
    path = _state_path(base_dir)
    state["updated_at"] = _now_iso()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def ensure_default_configs(base_dir: Path | str | None = None) -> list[str]:
    """Copy missing default config files from ``*.example.*`` templates."""
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    created: list[str] = []
    for src_name, dst_name in EXAMPLE_CONFIG_PAIRS:
        src = root / src_name
        dst = root / dst_name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            created.append(dst_name)
    return created


def _sqlite_table_count(db_path: Path) -> int:
    if not db_path.exists() or db_path.stat().st_size < 4096:
        return 0
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0) as con:
            row = con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()
            return int(row[0]) if row else 0
    except Exception:
        return 0


def _sqlite_row_count(db_path: Path, table: str, cap: int = 500) -> int:
    if not db_path.exists() or db_path.stat().st_size < 4096:
        return 0
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0) as con:
            row = con.execute(
                f'SELECT COUNT(*) FROM (SELECT 1 FROM "{table}" LIMIT ?)',
                (int(cap),),
            ).fetchone()
            return int(row[0]) if row else 0
    except Exception:
        return 0


def _count_files(directory: Path, pattern: str = "*") -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.glob(pattern) if p.is_file())


def inspect_readiness(base_dir: Path | str | None = None) -> dict:
    """Inspect real on-disk artifacts to determine which setup steps are already complete."""
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    market_db = root / "market.db"
    intraday_db = root / "intraday.db"
    models_dir = root / "models"

    market_tables = _sqlite_table_count(market_db)
    pred_rows = _sqlite_row_count(market_db, "prediction_log") if market_tables > 0 else 0
    bars_1h_rows = _sqlite_row_count(intraday_db, "bars_1h")
    bars_1m_rows = _sqlite_row_count(intraday_db, "bars_1m")

    ss_dir = models_dir / "session_split"
    vr_dir = models_dir / "vol_regime"
    hr_dir = models_dir / "hybrid_rank"
    rl_dir = models_dir / "rl"

    ss_files = _count_files(ss_dir)
    ss_oof_files = _count_files(ss_dir, "oof_*.pkl")
    vr_files = _count_files(vr_dir)
    hr_files = _count_files(hr_dir)

    rl_ready = (
        (rl_dir / "dpg_universal.pt").exists()
        and (rl_dir / "iql_universal.cbm").exists()
        and (rl_dir / "intraday_universal.cbm").exists()
    )
    live_rl_ready = (root / "live_rl_online.json").exists() or (
        (rl_dir / "live_rl_online.json").exists()
    ) or bars_1m_rows >= 500

    steps_ready: dict[str, bool] = {
        "configs": (root / ".env").exists(),
        "market_db": market_tables >= 20,
        "intraday_db": bars_1h_rows >= 500,
        "session_split": (ss_dir / "meta.json").exists() and ss_files >= 10,
        "session_oof": ss_oof_files >= 4,
        "vol_regime": (vr_dir / "cb.pkl").exists() and vr_files >= 5,
        "hybrid_rank": hr_files >= 5,
        "levels": (root / "levels_policy.json").exists(),
        "timing": (root / "timing_policy_session.json").exists(),
        "rl": rl_ready,
        "first_predict": pred_rows >= 1,
        "live_bootstrap": live_rl_ready,
    }

    lite_steps = PROFILES["lite"]["steps"]
    full_steps = PROFILES["full"]["steps"]
    lite_done = sum(1 for sid in lite_steps if steps_ready.get(sid))
    full_done = sum(1 for sid in full_steps if steps_ready.get(sid))

    is_initialized = (
        steps_ready["market_db"]
        and steps_ready["session_split"]
        and steps_ready["first_predict"]
    )

    return {
        "is_initialized": is_initialized,
        "steps_ready": steps_ready,
        "lite_done": lite_done,
        "lite_total": len(lite_steps),
        "lite_pct": round(100.0 * lite_done / len(lite_steps), 1),
        "full_done": full_done,
        "full_total": len(full_steps),
        "full_pct": round(100.0 * full_done / len(full_steps), 1),
        "details": {
            "market_tables": market_tables,
            "prediction_rows": pred_rows,
            "bars_1h_rows": bars_1h_rows,
            "bars_1m_rows": bars_1m_rows,
            "session_split_files": ss_files,
            "session_oof_files": ss_oof_files,
            "vol_regime_files": vr_files,
            "hybrid_rank_files": hr_files,
        },
    }


_PREFLIGHT_CACHE: dict[str, dict] = {}


def _detect_cuda_gpu_fast(has_torch: bool) -> tuple[bool, str | None]:
    """Detect CUDA GPU without importing PyTorch (saves ~10s and ~450 MB RAM in WebUI)."""
    if not has_torch:
        return False, None
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [nvsmi, "--query-gpu=name", "--format=csv,noheader"],
                check=False,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if proc.returncode == 0:
                names = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                if names:
                    return True, names[0]
        except Exception:
            pass
    if os.environ.get("ATRATUS_NO_TORCH") == "1":
        return False, None
    try:
        import torch

        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
    except Exception:
        pass
    return False, None


def preflight_check(base_dir: Path | str | None = None, *, use_cache: bool = True) -> dict:
    """Inspect runtime environment (Python, packages, GPU/CPU, disk space)."""
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    cache_key = str(root.resolve())
    cached = _PREFLIGHT_CACHE.get(cache_key) if use_cache else None

    if cached is not None:
        disk_free_gb = cached["disk_free_gb"]
        try:
            disk_free_gb = round(shutil.disk_usage(root).free / (1024 ** 3), 2)
        except Exception:
            pass
        missing_configs = [
            dst for src, dst in EXAMPLE_CONFIG_PAIRS
            if (root / src).exists() and not (root / dst).exists()
        ]
        disk_ok = disk_free_gb >= MIN_DISK_GB
        return {
            **cached,
            "disk_free_gb": disk_free_gb,
            "disk_ok": disk_ok,
            "ok": cached["python_ok"] and not cached["missing_packages"] and disk_ok,
            "missing_configs": missing_configs,
        }

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 10)

    missing_pkgs = [
        pkg for pkg in REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None
    ]

    gpu_available, gpu_name = _detect_cuda_gpu_fast("torch" not in missing_pkgs)

    disk_free_gb = 0.0
    try:
        usage = shutil.disk_usage(root)
        disk_free_gb = round(usage.free / (1024 ** 3), 2)
    except Exception:
        pass
    disk_ok = disk_free_gb >= MIN_DISK_GB

    missing_configs = [
        dst for src, dst in EXAMPLE_CONFIG_PAIRS
        if (root / src).exists() and not (root / dst).exists()
    ]

    result = {
        "ok": py_ok and not missing_pkgs and disk_ok,
        "python_version": py_ver,
        "python_ok": py_ok,
        "python_executable": sys.executable,
        "missing_packages": missing_pkgs,
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
        "disk_free_gb": disk_free_gb,
        "disk_min_gb": MIN_DISK_GB,
        "disk_ok": disk_ok,
        "missing_configs": missing_configs,
    }
    if use_cache:
        _PREFLIGHT_CACHE[cache_key] = result
    return result


def estimate_profile_minutes(
    profile_id: str,
    readiness: dict,
    gpu_available: bool,
    force: bool = False,
) -> float:
    """Estimate remaining setup time in minutes for a profile."""
    profile = PROFILES.get(profile_id, PROFILES["lite"])
    key = "est_min_gpu" if gpu_available else "est_min_cpu"
    steps_ready = readiness.get("steps_ready") or {}
    total = 0.0
    for sid in profile["steps"]:
        if not force and steps_ready.get(sid):
            continue
        total += float(STEP_CATALOG[sid][key])
    return round(total, 1)


def build_status_payload(base_dir: Path | str | None = None) -> dict:
    """Unified JSON payload consumed by WebUI /setup and CLI --check --json."""
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    preflight = preflight_check(root)
    readiness = inspect_readiness(root)
    state = load_state(root)

    profiles_out = {}
    for pid, pinfo in PROFILES.items():
        steps_list = []
        for sid in pinfo["steps"]:
            sdef = STEP_CATALOG[sid]
            sstate = (state.get("steps") or {}).get(sid) or {}
            ready = bool(readiness["steps_ready"].get(sid))
            steps_list.append({
                "id": sid,
                "title_en": sdef["title_en"],
                "title_ru": sdef["title_ru"],
                "desc_en": sdef["desc_en"],
                "desc_ru": sdef["desc_ru"],
                "ready": ready,
                "run_status": sstate.get("status") or ("done" if ready else "pending"),
                "duration_s": sstate.get("duration_s"),
                "error": sstate.get("error"),
                "est_min": sdef["est_min_gpu" if preflight["gpu_available"] else "est_min_cpu"],
            })
        profiles_out[pid] = {
            "id": pid,
            "name_en": pinfo["name_en"],
            "name_ru": pinfo["name_ru"],
            "desc_en": pinfo["desc_en"],
            "desc_ru": pinfo["desc_ru"],
            "est_remaining_min": estimate_profile_minutes(
                pid, readiness, preflight["gpu_available"]
            ),
            "steps": steps_list,
        }

    return {
        "preflight": preflight,
        "readiness": readiness,
        "state": state,
        "profiles": profiles_out,
    }


def _print_banner(lang: str, preflight: dict, readiness: dict, profile_id: str) -> None:
    ru = lang == "ru"
    profile = PROFILES[profile_id]
    title = "МАСТЕР ПЕРВИЧНОЙ НАСТРОЙКИ ATRATUS" if ru else "ATRATUS FIRST-TIME SETUP WIZARD"
    print("=" * 72, flush=True)
    print(f"  {title}", flush=True)
    print("=" * 72, flush=True)
    hw = (
        f"CUDA GPU ({preflight['gpu_name']})"
        if preflight["gpu_available"]
        else ("CPU (без CUDA — обучение займёт дольше)" if ru else "CPU (no CUDA — training will take longer)")
    )
    print(f"  Python:   {preflight['python_version']} ({preflight['python_executable']})", flush=True)
    print(f"  Hardware: {hw}", flush=True)
    print(
        f"  Disk:     {preflight['disk_free_gb']:.1f} GB free"
        + ("" if preflight["disk_ok"] else f"  [!] < {MIN_DISK_GB:.0f} GB recommended"),
        flush=True,
    )
    if preflight["missing_packages"]:
        lbl = "Отсутствуют пакеты" if ru else "Missing packages"
        print(f"  [!] {lbl}: {', '.join(preflight['missing_packages'])}", flush=True)
        print("      Run: pip install -r requirements.txt", flush=True)
    pname = profile["name_ru"] if ru else profile["name_en"]
    eta = estimate_profile_minutes(profile_id, readiness, preflight["gpu_available"])
    print(
        f"  Profile:  {pname} | Ready: {readiness['lite_done']}/{readiness['lite_total']} (Lite), "
        f"{readiness['full_done']}/{readiness['full_total']} (Full) | ETA: ~{eta:.0f} min",
        flush=True,
    )
    print("-" * 72, flush=True)


def run_setup(
    profile_id: str = "lite",
    *,
    force: bool = False,
    resume: bool = True,
    lang: str = "ru",
    base_dir: Path | str | None = None,
) -> int:
    """Execute the guided setup pipeline for the selected profile."""
    if profile_id not in PROFILES:
        print(f"[ERROR] Unknown profile: {profile_id}. Choose from: {', '.join(PROFILES)}", flush=True)
        return 2

    root = Path(base_dir) if base_dir is not None else BASE_DIR
    preflight = preflight_check(root)
    readiness = inspect_readiness(root)
    _print_banner(lang, preflight, readiness, profile_id)

    if not preflight["python_ok"] or preflight["missing_packages"]:
        msg = (
            "Установите зависимости перед продолжением: pip install -r requirements.txt"
            if lang == "ru"
            else "Install missing dependencies before continuing: pip install -r requirements.txt"
        )
        print(f"[ERROR] {msg}", flush=True)
        return 1

    state = load_state(root) if resume else {"steps": {}}
    state.setdefault("steps", {})
    state["profile"] = profile_id
    state["status"] = "running"
    state["started_at"] = state.get("started_at") or _now_iso()
    state["current_step"] = None
    save_state(state, root)

    step_ids = PROFILES[profile_id]["steps"]
    total = len(step_ids)
    ru = lang == "ru"

    try:
        for idx, sid in enumerate(step_ids, 1):
            sdef = STEP_CATALOG[sid]
            stitle = sdef["title_ru"] if ru else sdef["title_en"]
            already_ready = bool(inspect_readiness(root)["steps_ready"].get(sid))
            prev_done = (state["steps"].get(sid) or {}).get("status") == "done"

            if not force and (already_ready or (resume and prev_done and sid != "first_predict")):
                skip_lbl = "уже готово — пропуск" if ru else "already ready — skipping"
                print(f"[{idx}/{total}] [OK] {stitle} ({skip_lbl})", flush=True)
                state["steps"][sid] = {
                    "status": "done",
                    "duration_s": (state["steps"].get(sid) or {}).get("duration_s", 0.0),
                    "error": None,
                    "updated_at": _now_iso(),
                }
                save_state(state, root)
                continue

            est = sdef["est_min_gpu" if preflight["gpu_available"] else "est_min_cpu"]
            print(f"\n[{idx}/{total}] >>> {stitle} (~{est:.1f} min)...", flush=True)
            state["current_step"] = sid
            state["steps"][sid] = {
                "status": "running",
                "duration_s": None,
                "error": None,
                "updated_at": _now_iso(),
            }
            save_state(state, root)

            t0 = time.monotonic()
            if sid == "configs":
                created = ensure_default_configs(root)
                dur = round(time.monotonic() - t0, 2)
                if created:
                    print(f"    Created: {', '.join(created)}", flush=True)
                else:
                    print("    All default config files already exist.", flush=True)
                rc = 0
            else:
                cmd = [sys.executable, *sdef["cmd"]]
                env = os.environ.copy()
                env.setdefault("PYTHONUNBUFFERED", "1")
                env.setdefault("PYTHONIOENCODING", "utf-8")
                proc = subprocess.run(cmd, check=False, cwd=str(root), env=env)
                rc = int(proc.returncode)
                dur = round(time.monotonic() - t0, 2)

            if rc != 0:
                err_msg = f"Step '{sid}' exited with code {rc}"
                state["status"] = "failed"
                state["steps"][sid] = {
                    "status": "failed",
                    "duration_s": dur,
                    "error": err_msg,
                    "updated_at": _now_iso(),
                }
                save_state(state, root)
                hint = (
                    "Исправьте причину ошибки и перезапустите мастер — он продолжит с этого шага."
                    if ru
                    else "Fix the issue and re-run setup_wizard.py — it will resume from this step."
                )
                print(f"\n[ERROR] {err_msg} ({dur:.1f}s). {hint}", flush=True)
                return rc

            state["steps"][sid] = {
                "status": "done",
                "duration_s": dur,
                "error": None,
                "updated_at": _now_iso(),
            }
            save_state(state, root)
            done_lbl = "завершён" if ru else "done"
            print(f"[{idx}/{total}] [OK] {stitle} — {done_lbl} ({dur:.1f}s)", flush=True)

    except KeyboardInterrupt:
        state["status"] = "stopped"
        if state.get("current_step"):
            state["steps"][state["current_step"]] = {
                "status": "stopped",
                "duration_s": None,
                "error": "Interrupted by user",
                "updated_at": _now_iso(),
            }
        save_state(state, root)
        msg = (
            "\n[STOPPED] Настройка приостановлена. Повторный запуск продолжит с незавершённого шага."
            if ru
            else "\n[STOPPED] Setup paused. Re-run setup_wizard.py to resume from the last step."
        )
        print(msg, flush=True)
        return 130

    state["status"] = "completed"
    state["current_step"] = None
    save_state(state, root)
    done_banner = (
        "НАСТРОЙКА ЗАВЕРШЕНА! Можно открывать WebUI (http://127.0.0.1:8000) или desktop_app.py."
        if ru
        else "SETUP COMPLETE! Launch WebUI (http://127.0.0.1:8000) or desktop_app.py."
    )
    print("\n" + "=" * 72, flush=True)
    print(f"  {done_banner}", flush=True)
    print("=" * 72, flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Atratus guided first-time setup and readiness wizard."
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="lite",
        help="Setup profile: lite (Quick Start), full (All Models + 1H RL), or live (Live RL only).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only run pre-flight & readiness check without modifying or training anything.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="With --check, output structured JSON status.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run all steps in the chosen profile even if artifacts already exist.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore previous _setup_state.json checkpoints.",
    )
    parser.add_argument(
        "--lang",
        choices=["ru", "en"],
        default="ru",
        help="Output language (ru or en).",
    )
    args = parser.parse_args(argv)

    if args.check:
        payload = build_status_payload()
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0
        _print_banner(args.lang, payload["preflight"], payload["readiness"], args.profile)
        ru = args.lang == "ru"
        for st in payload["profiles"][args.profile]["steps"]:
            mark = "[OK]" if st["ready"] else "[  ]"
            title = st["title_ru"] if ru else st["title_en"]
            print(f"  {mark} {title}", flush=True)
        return 0

    return run_setup(
        profile_id=args.profile,
        force=args.force,
        resume=not args.no_resume,
        lang=args.lang,
    )


if __name__ == "__main__":
    raise SystemExit(main())
