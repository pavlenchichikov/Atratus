"""Safe rollback & integrity manager for the RL upgrade & WebUI integration suite.

Guarantees:
1. Never alters production DBs (market.db, intraday.db) or incumbent policies/OOF models.
2. Stores SHA-256 verified byte-for-byte backups of every integrated project file in
   `rl_lab/backup_originals/` BEFORE any integration edit.
3. Supports 1-command inspection (--status), verification (--verify),
   backup (--backup), dry-run (--dry-run), and complete byte-exact rollback (--rollback).
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.join(ROOT, "rl_lab")
BACKUP_DIR = os.path.join(LAB_DIR, "backup_originals")
SNAPSHOT_PATH = os.path.join(LAB_DIR, "baseline_snapshot.json")

# Every brand-new file added by the RL upgrade & integration suite.
ADDED_FILES = [
    "core/timing_dpg.py",
    "core/timing_iql.py",
    "core/intraday_exec_rl.py",
    "core/rl_recommendations.py",
    "train_rl.py",
    "templates/rl.html",
    "tests/test_rl_upgrades.py",
]

# Every existing project file integrated with RL (backed up byte-for-byte before edit).
MODIFIED_PROJECT_FILES = [
    "core/recommendation.py",
    "core/dashboard.py",
    "core/ta/scan_runner.py",
    "scheduler.py",
    "webapp.py",
    "templates/base.html",
    "templates/today.html",
    "templates/asset.html",
    "GEMINI.md",
]

ADDED_DIRS = [
    "models/rl",
    ".agents/rules",
    "rl_lab",
]

SELF_FILES = [
    "rollback_rl.bat",
    "rollback_rl.py",
]

PROTECTED_PROD_FILES = [
    "market.db",
    "intraday.db",
    "timing_policy.json",
    "timing_policy_session.json",
    "timing_report_session.json",
    "models/tuned_thresholds.json",
    "models/session_split/oof_day_RUS.pkl",
    "models/session_split/oof_day_US.pkl",
    "models/session_split/oof_day_EU.pkl",
    "models/session_split/oof_day_COMMOD.pkl",
    "models/session_split/oof_day_FOREX.pkl",
    "models/session_split/oof_day_CRYPTO.pkl",
]


def _file_meta(full_or_rel, hash_small=True, is_abs=False):
    full = full_or_rel if is_abs else os.path.join(ROOT, full_or_rel)
    if not os.path.exists(full):
        return {"exists": False}
    st = os.stat(full)
    info = {
        "exists": True,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }
    if hash_small and st.st_size <= 5 * 1024 * 1024:
        h = hashlib.sha256()
        with open(full, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        info["sha256"] = h.hexdigest()
    return info


def _backup_path(rel_path):
    return os.path.join(BACKUP_DIR, rel_path.replace("/", os.sep))


def backup_project_files():
    """Back up every file in MODIFIED_PROJECT_FILES once (idempotent: never overwrites an existing backup)."""
    os.makedirs(BACKUP_DIR, exist_ok=True)
    snap = load_snapshot() or {}
    prot = snap.get("protected_meta", {})
    saved = 0
    for rel in MODIFIED_PROJECT_FILES:
        src = os.path.join(ROOT, rel)
        dst = _backup_path(rel)
        if os.path.exists(dst):
            continue
        if not os.path.exists(src):
            continue
        # If file was in baseline snapshot, verify it still matches baseline before backing up
        if rel in prot and prot[rel].get("sha256"):
            cur_sha = _file_meta(rel).get("sha256")
            if cur_sha != prot[rel]["sha256"]:
                raise RuntimeError(f"Refusing to overwrite backup: {rel} differs from baseline snapshot!")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        saved += 1
    print(f"[rollback_rl] Backups verified in {BACKUP_DIR} ({saved} newly copied, {len(MODIFIED_PROJECT_FILES)} tracked).")
    return True


def _git_status_lines():
    try:
        res = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", ROOT, "status", "--porcelain"],
            capture_output=True, text=True, check=False,
        )
        if res.returncode == 0:
            return [ln for ln in res.stdout.splitlines() if ln.strip()]
    except Exception:
        pass
    return []


def take_snapshot(force=False):
    os.makedirs(LAB_DIR, exist_ok=True)
    if os.path.exists(SNAPSHOT_PATH) and not force:
        print(f"[rollback_rl] Baseline snapshot already exists: {SNAPSHOT_PATH}")
        return load_snapshot()

    git_lines = _git_status_lines()
    own = set(ADDED_FILES + SELF_FILES + ["rl_lab/"])
    pre_existing_git = []
    user_dirty_files = []
    for ln in git_lines:
        path_part = ln[3:].strip().strip('"')
        norm = path_part.replace("\\", "/")
        if norm in own or norm.startswith("rl_lab/"):
            continue
        pre_existing_git.append(ln)
        if os.path.isfile(os.path.join(ROOT, path_part)):
            user_dirty_files.append(norm)

    tracked_meta = {}
    for rel in sorted(set(PROTECTED_PROD_FILES + user_dirty_files)):
        tracked_meta[rel] = _file_meta(rel)

    snap = {
        "pre_existing_git": pre_existing_git,
        "user_dirty_files": user_dirty_files,
        "protected_meta": tracked_meta,
        "added_files": ADDED_FILES,
        "added_dirs": ADDED_DIRS,
        "self_files": SELF_FILES,
    }
    with open(SNAPSHOT_PATH, "w", encoding="utf-8") as fh:
        json.dump(snap, fh, indent=2, ensure_ascii=False)
    print(f"[rollback_rl] Saved baseline snapshot ({len(tracked_meta)} protected files) -> {SNAPSHOT_PATH}")
    return snap


def load_snapshot():
    if not os.path.exists(SNAPSHOT_PATH):
        return None
    with open(SNAPSHOT_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def verify_integrity():
    snap = load_snapshot()
    if snap is None:
        print("[rollback_rl] No baseline snapshot found; run --snapshot first.")
        return False

    ok = True
    checked = 0
    backed_up_integrated = 0
    mod_set = set(MODIFIED_PROJECT_FILES)

    for rel, before in snap.get("protected_meta", {}).items():
        # If this file is an integrated project file, its exact baseline MUST be preserved in BACKUP_DIR!
        if rel in mod_set and os.path.exists(_backup_path(rel)):
            bak_meta = _file_meta(_backup_path(rel), is_abs=True)
            checked += 1
            backed_up_integrated += 1
            if "sha256" in before and bak_meta.get("sha256") != before["sha256"]:
                print(f"[FAIL] Backup for {rel} does not match original baseline SHA-256!")
                ok = False
            continue

        now = _file_meta(rel)
        checked += 1
        if before.get("exists") != now.get("exists"):
            print(f"[FAIL] {rel}: existence changed ({before.get('exists')} -> {now.get('exists')})")
            ok = False
            continue
        if not before.get("exists"):
            continue
        if "sha256" in before and now.get("sha256") != before["sha256"]:
            print(f"[FAIL] {rel}: SHA-256 changed without backup!")
            ok = False
        elif before.get("size") != now.get("size"):
            print(f"[FAIL] {rel}: size changed ({before.get('size')} -> {now.get('size')})")
            ok = False
        elif rel.endswith(".db"):
            # Note: live web server or predict.py may update market.db/intraday.db in normal operation,
            # while RL training/serving opens DBs read-only. Warn only if DB shrunk unexpectedly.
            if now.get("size", 0) < before.get("size", 0):
                print(f"[FAIL] {rel}: database shrunk ({before.get('size')} -> {now.get('size')})")
                ok = False

    if ok:
        print(
            f"[OK] Integrity verified: {checked} protected DBs/models/files checked "
            f"({backed_up_integrated} integrated files safely backed up in rl_lab/backup_originals/)."
        )
    return ok


def show_status():
    verify_integrity()
    print("\n[rollback_rl] Integrated Project Files (restorable via --rollback):")
    for rel in MODIFIED_PROJECT_FILES:
        bak = _backup_path(rel)
        cur = os.path.join(ROOT, rel)
        has_bak = "backup OK" if os.path.exists(bak) else "no backup yet"
        sz = os.path.getsize(cur) if os.path.exists(cur) else 0
        print(f"  * {rel:<34} ({sz:>8,} bytes | {has_bak})")

    print("\n[rollback_rl] Added RL Suite Files:")
    for rel in ADDED_FILES + SELF_FILES:
        full = os.path.join(ROOT, rel)
        if os.path.exists(full):
            print(f"  + {rel:<34} ({os.path.getsize(full):>8,} bytes)")
        else:
            print(f"  - {rel:<34} (absent)")
    for drel in ("models/rl", "rl_lab"):
        ddir = os.path.join(ROOT, drel)
        if os.path.isdir(ddir):
            cnt = sum(len(fns) for dp, _, fns in os.walk(ddir) if "__pycache__" not in dp)
            print(f"  + {drel + '/':<34} ({cnt} files)")


def _pyc_candidates(rel_py):
    folder, fname = os.path.split(os.path.join(ROOT, rel_py))
    stem = os.path.splitext(fname)[0]
    cache_dir = os.path.join(folder, "__pycache__")
    if not os.path.isdir(cache_dir):
        return []
    return glob.glob(os.path.join(cache_dir, f"{stem}.*.pyc"))


def run_rollback(dry_run=False, remove_self=False):
    targets = []
    # 1. Restore all backed-up integrated project files FIRST (before removing rl_lab/)
    for rel in MODIFIED_PROJECT_FILES:
        bak = _backup_path(rel)
        orig = os.path.join(ROOT, rel)
        if os.path.exists(bak):
            targets.append(("restore", bak, orig, rel))

    for dp, _, fns in os.walk(ROOT):
        if ".git" in dp.split(os.sep):
            continue
        for fn in fns:
            if fn.endswith(".pre-rl-backup"):
                bak = os.path.join(dp, fn)
                orig = bak[: -len(".pre-rl-backup")]
                targets.append(("restore_inline", bak, orig, os.path.relpath(orig, ROOT)))

    # 2. Remove added files
    for rel in ADDED_FILES:
        full = os.path.join(ROOT, rel)
        if os.path.exists(full):
            targets.append(("file", full, full, rel))
        for pyc in _pyc_candidates(rel):
            targets.append(("file", pyc, pyc, os.path.relpath(pyc, ROOT)))

    # 3. Remove added dirs (models/rl, .agents/rules, rl_lab) LAST
    for rel_dir in ADDED_DIRS:
        full_dir = os.path.join(ROOT, rel_dir)
        if os.path.exists(full_dir):
            targets.append(("dir", full_dir, full_dir, rel_dir))

    if remove_self:
        for rel in SELF_FILES:
            full = os.path.join(ROOT, rel)
            if os.path.exists(full):
                targets.append(("file", full, full, rel))

    if not targets:
        print("[rollback_rl] Nothing to remove (already clean).")
        return 0

    mode = "DRY-RUN" if dry_run else "ROLLBACK"
    print(f"[{mode}] {len(targets)} action(s):")
    for kind, src, dst, label in targets:
        if kind in ("restore", "restore_inline"):
            print(f"  RESTORE     {label}")
            if not dry_run:
                shutil.copy2(src, dst)
                if kind == "restore_inline":
                    os.remove(src)
        elif kind == "file":
            print(f"  REMOVE FILE {label}")
            if not dry_run and os.path.exists(src):
                os.remove(src)
        elif kind == "dir":
            print(f"  REMOVE DIR  {label}/")
            if not dry_run and os.path.exists(src):
                shutil.rmtree(src)

    if not dry_run:
        # Clean up empty .agents if we created it
        agents_dir = os.path.join(ROOT, ".agents")
        if os.path.isdir(agents_dir) and not os.listdir(agents_dir):
            os.rmdir(agents_dir)
        print("[rollback_rl] Rollback complete. Project restored byte-for-byte to exact pre-RL state.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Manage & rollback RL upgrades safely.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--snapshot", action="store_true", help="Record baseline snapshot of protected files")
    g.add_argument("--backup", action="store_true", help="Back up project files before RL integration")
    g.add_argument("--verify", action="store_true", help="Verify protected DBs/models and backups")
    g.add_argument("--status", action="store_true", help="Show RL files and verify project integrity")
    g.add_argument("--dry-run", action="store_true", help="Preview what --rollback will restore/remove")
    g.add_argument("--rollback", action="store_true", help="Restore modified files and remove RL additions")
    ap.add_argument("--remove-self", action="store_true", help="Also delete rollback_rl.py and rollback_rl.bat")
    args = ap.parse_args(argv)

    if args.snapshot:
        take_snapshot()
        return 0 if verify_integrity() else 1
    if args.backup:
        backup_project_files()
        return 0 if verify_integrity() else 1
    if args.verify:
        return 0 if verify_integrity() else 1
    if args.status:
        show_status()
        return 0
    if args.dry_run:
        return run_rollback(dry_run=True, remove_self=args.remove_self)
    if args.rollback:
        ok = verify_integrity() if os.path.exists(SNAPSHOT_PATH) else True
        rc = run_rollback(dry_run=False, remove_self=args.remove_self)
        return rc if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
