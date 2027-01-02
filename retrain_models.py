"""Selective model training and retraining orchestrator for Atratus.

Supports fast incremental updates for newly added or selected instruments,
single-market Session Split retraining, and full-universe rebuilds via
``setup_wizard.py``.

Important: Both initial training and subsequent periodic retraining are
compute-intensive and take noticeable time (typically minutes on CUDA GPU
and significantly longer on CPU). Prefer ``--scope new``, ``--scope assets``,
or ``--scope market`` when you only need to refresh a subset of instruments.

Usage:
    python retrain_models.py --status
    python retrain_models.py --status --json
    python retrain_models.py --scope new
    python retrain_models.py --scope assets --assets SBER,NVDA,BTC
    python retrain_models.py --scope market --market RUS
    python retrain_models.py --scope core
    python retrain_models.py --scope full
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VALID_SCOPES = ("new", "assets", "market", "core", "full")
VALID_MARKETS = ("RUS", "US", "EU", "CRYPTO", "COMMOD", "FOREX", "INDICES", "ETFS")
CHUNK_SIZE = 150


def _table_name(asset: str) -> str:
    return asset.lower().replace("^", "").replace(".", "").replace("-", "")


def _detect_gpu() -> tuple[bool, str]:
    try:
        import torch

        if torch.cuda.is_available():
            name = str(torch.cuda.get_device_name(0) or "CUDA GPU")
            return True, name
    except Exception:
        pass
    return False, "CPU"


def _asset_markets() -> dict[str, str]:
    try:
        from core import hybrid_rank as hr

        return dict(hr.members())
    except Exception:
        import config

        out: dict[str, str] = {}
        moex = set(getattr(config, "MOEX_ASSETS", ()))
        crypto = set(config.ASSET_TYPES.get("CRYPTO", ()))
        for a in config.FULL_ASSET_MAP:
            if a in moex:
                out[a] = "RUS"
            elif a in crypto:
                out[a] = "CRYPTO"
            else:
                out[a] = "US"
        return out


def _estimate_eta_minutes(
    n_new: int, gpu_available: bool
) -> dict[str, dict[str, int]]:
    """Rough duration estimates (low/high minutes) for each retraining scope."""
    if gpu_available:
        new_lo = max(1, (max(1, n_new) // 120) + 1)
        new_hi = max(3, (max(1, n_new) // 45) + 3)
        return {
            "new": {"min": new_lo, "max": new_hi},
            "assets": {"min": 1, "max": 4},
            "market": {"min": 3, "max": 10},
            "core": {"min": 15, "max": 30},
            "full": {"min": 45, "max": 120},
        }
    new_lo = max(2, (max(1, n_new) // 60) + 2)
    new_hi = max(6, (max(1, n_new) // 25) + 6)
    return {
        "new": {"min": new_lo, "max": new_hi},
        "assets": {"min": 2, "max": 8},
        "market": {"min": 10, "max": 30},
        "core": {"min": 40, "max": 90},
        "full": {"min": 120, "max": 240},
    }


def inspect_asset_training_coverage(base_dir: str | Path | None = None) -> dict:
    """Inspect market.db and prediction_log coverage against config.FULL_ASSET_MAP."""
    import config

    root = Path(base_dir) if base_dir is not None else BASE_DIR
    db_path = root / "market.db"
    all_assets = list(config.FULL_ASSET_MAP.keys())
    mkt_map = _asset_markets()

    initialized: set[str] = set()
    scored_recently: set[str] = set()
    if db_path.exists():
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15.0)
            try:
                tables = {
                    r[0]
                    for r in con.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                for a in all_assets:
                    t = _table_name(a)
                    if t in tables:
                        cnt = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                        if int(cnt or 0) >= 10:
                            initialized.add(a)
                if "prediction_log" in tables:
                    rows = con.execute(
                        "SELECT DISTINCT UPPER(asset) FROM prediction_log"
                    ).fetchall()
                    scored_recently = {str(r[0]) for r in rows if r and r[0]}
            finally:
                con.close()
        except sqlite3.Error:
            pass

    new_assets = sorted(a for a in all_assets if a not in initialized)
    unscored_assets = sorted(a for a in all_assets if a not in scored_recently)
    by_market_counts: dict[str, dict[str, int]] = {}
    for a in all_assets:
        m = str(mkt_map.get(a, "OTHER")).upper()
        slot = by_market_counts.setdefault(m, {"total": 0, "initialized": 0, "new": 0})
        slot["total"] += 1
        if a in initialized:
            slot["initialized"] += 1
        else:
            slot["new"] += 1

    gpu_ok, gpu_name = _detect_gpu()
    eta = _estimate_eta_minutes(len(new_assets), gpu_ok)

    return {
        "total_assets": len(all_assets),
        "initialized_daily": len(initialized),
        "new_count": len(new_assets),
        "new_assets": new_assets,
        "unscored_count": len(unscored_assets),
        "unscored_assets": unscored_assets[:200],
        "by_market_counts": dict(sorted(by_market_counts.items())),
        "gpu_available": gpu_ok,
        "gpu_name": gpu_name,
        "eta_minutes": eta,
        "markets": list(VALID_MARKETS),
        "scopes": list(VALID_SCOPES),
    }


def _normalize_assets_csv(raw: str) -> list[str]:
    import config

    known = {k.upper(): k for k in config.FULL_ASSET_MAP}
    out: list[str] = []
    seen: set[str] = set()
    for tok in (raw or "").replace(";", ",").replace(" ", ",").split(","):
        key = tok.strip().upper()
        if not key:
            continue
        if key in known and key not in seen:
            seen.add(key)
            out.append(known[key])
    return out


def _assets_with_min_bars(targets: list[str], base_dir: str | Path | None = None, min_bars: int = 260) -> list[str]:
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    db_path = root / "market.db"
    if not db_path.exists():
        return list(targets)
    keep: list[str] = []
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15.0)
        try:
            tables = {
                r[0]
                for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            for a in targets:
                t = _table_name(a)
                if t in tables:
                    cnt = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                    if int(cnt or 0) >= min_bars:
                        keep.append(a)
        finally:
            con.close()
    except sqlite3.Error:
        return list(targets)
    return keep


def _chunked(items: list[str], size: int = CHUNK_SIZE) -> list[list[str]]:
    if not items:
        return []
    return [items[i : i + size] for i in range(0, len(items), size)]


def build_command_plan(
    scope: str = "new",
    assets: str = "",
    market: str = "RUS",
    lang: str = "ru",
    base_dir: str | Path | None = None,
) -> list[tuple[str, list[str]]]:
    """Return ordered list of `(label, argv)` steps for the selected retraining scope."""
    sc = (scope or "new").strip().lower()
    if sc not in VALID_SCOPES:
        raise ValueError(f"Unsupported scope '{sc}'. Expected one of: {', '.join(VALID_SCOPES)}")

    if sc == "core":
        return [
            (
                "Core setup & retraining (setup_wizard.py --profile lite --force)",
                ["setup_wizard.py", "--profile", "lite", "--force", "--lang", lang],
            )
        ]

    if sc == "full":
        return [
            (
                "Full universe retraining (setup_wizard.py --profile full --force)",
                ["setup_wizard.py", "--profile", "full", "--force", "--lang", lang],
            )
        ]

    if sc == "market":
        mkt = (market or "RUS").strip().upper()
        if mkt not in VALID_MARKETS:
            raise ValueError(f"Unsupported market '{mkt}'. Expected one of: {', '.join(VALID_MARKETS)}")
        mkt_map = _asset_markets()
        mkt_assets = sorted(a for a, m in mkt_map.items() if str(m).upper() == mkt)
        steps: list[tuple[str, list[str]]] = []
        if mkt_assets:
            for idx, chunk in enumerate(_chunked(mkt_assets), 1):
                csv = ",".join(chunk)
                tag = f" ({idx})" if len(mkt_assets) > CHUNK_SIZE else ""
                steps.append(
                    (
                        f"Refresh daily/weekly bars for {mkt}{tag} [{len(chunk)} assets]",
                        ["data_engine.py", "--assets", csv, "--fast"],
                    )
                )
        steps.extend(
            [
                (
                    f"Train Session Split v4 for market {mkt}",
                    ["-m", "core.session_split", "--train", "--market", mkt],
                ),
                (
                    f"Build Session Split OOF history for market {mkt}",
                    ["-m", "core.session_split", "--oof", "--market", mkt],
                ),
                (
                    "Refit 8-market session timing policy",
                    ["train_timing.py", "--signal", "session", "--by-market"],
                ),
                (
                    "Refresh full Radar predictions",
                    ["predict.py"],
                ),
            ]
        )
        return steps

    # Per-asset or new-only incremental path
    if sc == "new":
        cov = inspect_asset_training_coverage(base_dir)
        targets = list(cov["new_assets"])
        if not targets:
            return []
        steps = [
            (
                f"Download daily/weekly history for {len(targets)} new asset(s)",
                ["data_engine.py", "--new-only", "--fast"],
            )
        ]
    else:
        targets = _normalize_assets_csv(assets)
        if not targets:
            raise ValueError("No valid asset tickers supplied for --scope assets.")
        steps = []
        for idx, chunk in enumerate(_chunked(targets), 1):
            csv = ",".join(chunk)
            tag = f" (batch {idx})" if len(targets) > CHUNK_SIZE else ""
            steps.append(
                (
                    f"Download daily/weekly bars{tag} [{len(chunk)} assets]",
                    ["data_engine.py", "--assets", csv, "--fast"],
                )
            )

    level_targets = _assets_with_min_bars(targets, base_dir=base_dir, min_bars=260)
    for idx, chunk in enumerate(_chunked(targets), 1):
        csv = ",".join(chunk)
        tag = f" (batch {idx})" if len(targets) > CHUNK_SIZE else ""
        steps.append(
            (
                f"Download 1H intraday bars{tag} [{len(chunk)} assets]",
                ["intraday_fetch.py", "--top-up" if sc == "assets" else "--new", "--assets", csv],
            )
        )
        steps.append(
            (
                f"Run daily TA scan{tag} [{len(chunk)} assets]",
                ["ta_scan.py", "--assets", csv],
            )
        )
        if sc == "assets":
            steps.append(
                (
                    f"Run hourly TA scan{tag} [{len(chunk)} assets]",
                    ["ta_scan_hourly.py", "--assets", csv],
                )
            )
    for idx, chunk in enumerate(_chunked(level_targets), 1):
        csv = ",".join(chunk)
        tag = f" (batch {idx})" if len(level_targets) > CHUNK_SIZE else ""
        steps.append(
            (
                f"Calibrate Sniper ATR levels{tag} [{len(chunk)} assets]",
                ["train_levels.py", "--assets", csv],
            )
        )
    if sc == "assets" and len(targets) <= CHUNK_SIZE:
        steps.append(
            (
                f"Score and log forecasts [{len(targets)} assets]",
                ["predict.py", "--assets", ",".join(targets)],
            )
        )
    else:
        steps.append(
            (
                "Score and log full Radar forecasts",
                ["predict.py"],
            )
        )
    return steps


def run_retrain(
    scope: str = "new",
    assets: str = "",
    market: str = "RUS",
    lang: str = "ru",
    base_dir: str | Path | None = None,
    dry_run: bool = False,
) -> int:
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    ru = str(lang or "ru").lower().startswith("ru")
    cov = inspect_asset_training_coverage(root)
    eta = cov["eta_minutes"].get(scope, {"min": 5, "max": 30})
    hw = f"CUDA ({cov['gpu_name']})" if cov["gpu_available"] else "CPU"

    print("=" * 64)
    print("  ATRATUS MODEL TRAINING & SELECTIVE RETRAINING")
    print("=" * 64)
    if ru:
        print(f"  Режим        : {scope}" + (f" ({market})" if scope == "market" else ""))
        print(f"  Оборудование : {hw}")
        print(f"  Покрытие БД  : {cov['initialized_daily']}/{cov['total_assets']} активов (новых: {cov['new_count']})")
        print(f"  Оценка время : ~{eta['min']}–{eta['max']} мин")
        print(
            "  [ВНИМАНИЕ] Обучение моделей (как первичное, так и последующее\n"
            "  переобучение) занимает значительное время. Не закрывайте окно\n"
            "  до завершения всех шагов."
        )
    else:
        print(f"  Scope        : {scope}" + (f" ({market})" if scope == "market" else ""))
        print(f"  Hardware     : {hw}")
        print(f"  DB Coverage  : {cov['initialized_daily']}/{cov['total_assets']} assets (new: {cov['new_count']})")
        print(f"  Est. time    : ~{eta['min']}–{eta['max']} min")
        print(
            "  [NOTE] Model training (both initial setup and subsequent periodic\n"
            "  retraining) takes significant time. Please keep this window open\n"
            "  until all steps finish."
        )
    print("=" * 64, flush=True)

    steps = build_command_plan(scope=scope, assets=assets, market=market, lang=lang, base_dir=root)
    if not steps:
        msg = (
            "  Новых неинициализированных активов нет — всё уже загружено."
            if ru
            else "  No uninitialized assets found — database coverage is complete."
        )
        print(msg, flush=True)
        return 0

    total = len(steps)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    for idx, (label, argv) in enumerate(steps, 1):
        print(f"\n[{idx}/{total}] {label}", flush=True)
        full_cmd = [sys.executable, *argv]
        if dry_run:
            print(f"  DRY-RUN: {' '.join(full_cmd)}", flush=True)
            continue
        t_step = time.time()
        rc = subprocess.call(full_cmd, cwd=str(root), env=env)
        elapsed_step = time.time() - t_step
        if rc != 0:
            print(f"  [WARN] Step {idx}/{total} exited with code {rc} ({elapsed_step:.1f}s)", flush=True)
            # Fail fast only on core/full or data fetch failure of single-asset mode
            if scope in ("core", "full"):
                return rc
        else:
            print(f"  [OK] Step {idx}/{total} finished in {elapsed_step:.1f}s", flush=True)

    total_min = (time.time() - t0) / 60.0
    print("\n" + "=" * 64)
    if ru:
        print(f"  Готово за {total_min:.1f} мин ({total}/{total} шагов).")
    else:
        print(f"  Completed in {total_min:.1f} min ({total}/{total} steps).")
    print("=" * 64, flush=True)
    return 0


def _print_status(cov: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(cov, ensure_ascii=False, indent=2))
        return
    hw = f"CUDA ({cov['gpu_name']})" if cov["gpu_available"] else "CPU"
    print("=" * 60)
    print("  ATRATUS MODEL TRAINING COVERAGE")
    print("=" * 60)
    print(f"  Hardware          : {hw}")
    print(f"  Assets in config  : {cov['total_assets']}")
    print(f"  Initialized daily : {cov['initialized_daily']}")
    print(f"  New / missing     : {cov['new_count']}")
    print(f"  Unscored in log   : {cov['unscored_count']}")
    print("-" * 60)
    print("  By market:")
    for m, d in cov["by_market_counts"].items():
        print(f"    {m:<10} total={d['total']:>4}  init={d['initialized']:>4}  new={d['new']:>4}")
    print("-" * 60)
    print("  Estimated duration (initial and subsequent retraining take time):")
    for sc in VALID_SCOPES:
        e = cov["eta_minutes"][sc]
        print(f"    {sc:<8} ~{e['min']}–{e['max']} min")
    print("=" * 60)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Atratus selective model training & retraining runner")
    ap.add_argument("--status", action="store_true", help="show asset coverage and ETA estimates")
    ap.add_argument("--json", action="store_true", help="output --status as JSON")
    ap.add_argument("--scope", choices=VALID_SCOPES, default="new", help="retraining scope")
    ap.add_argument("--assets", default="", help="comma-separated asset tickers (for --scope assets)")
    ap.add_argument("--market", default="RUS", help="market code (for --scope market)")
    ap.add_argument("--lang", default="ru", help="output language (ru or en)")
    ap.add_argument("--dry-run", action="store_true", help="print commands without executing")
    args = ap.parse_args(argv)

    if args.status:
        cov = inspect_asset_training_coverage()
        _print_status(cov, as_json=args.json)
        return 0

    return run_retrain(
        scope=args.scope,
        assets=args.assets,
        market=args.market,
        lang=args.lang,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
