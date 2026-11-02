import os
import sys

# -- GPU: add the conda environment's Library\bin to PATH before importing TF -
# Needed when launching python.exe directly without `conda activate`
_env_lib_bin = os.path.join(os.path.dirname(sys.executable), "Library", "bin")
if os.path.isdir(_env_lib_bin) and _env_lib_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _env_lib_bin + os.pathsep + os.environ.get("PATH", "")
# -----------------------------------------------------------------------------

# -- GPU: a local LLM leaves the card before TF takes it ----------------------
# An LLM loaded onto the card while it was idle must not be there when training
# starts: a card shared that way hung the driver (BSOD 0x116, 2026-09-27/28).
# A model resident on the CPU stays, unless free RAM is short (0x10E, 10-02).
try:
    from core.llm_proposer import release_card

    if release_card():
        print("  [GPU] unloaded the local LLM before training (card, or RAM short)")
except Exception:
    pass
# -----------------------------------------------------------------------------

import json
import shutil
import signal
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from catboost import CatBoostClassifier
from sqlalchemy import create_engine

from core import meta_sizer, net_hygiene
from core.logger import get_logger

logger = get_logger("train_hybrid")
import time

import joblib
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import Callback, EarlyStopping
from tensorflow.keras.models import Model

# --- GPU CONFIG ---
# Detect VRAM and size the TF memory pool to it. No GPU - run on CPU.
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Detect available VRAM and reserve ~60% for TF (rest for cuDNN workspaces + OS)
        _vram_mb = None
        try:
            import subprocess as _sp_vram
            _smi_r = _sp_vram.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if _smi_r.returncode == 0:
                _vram_mb = int(_smi_r.stdout.strip().split("\n")[0].strip())
        except Exception as _e:
            logger.debug("VRAM detection failed: %s", _e)

        if _vram_mb and _vram_mb > 0:
            # FREE vram, not total: another process on the card (a local
            # LLM server, a second training process) already holds part of
            # it, and sizing the pool against the total is how a card that
            # looks like it has 4 GB hands out 2 GB it does not have.
            # Reserve a share of it for TF, leave the rest for cuDNN + OS.
            # GTRADE_TF_POOL_PCT trades pool for headroom: cuDNN allocates its
            # workspaces OUTSIDE this pool, which is why GTRADE_NEURAL_SLOTS>1
            # OOMs at the default on a 4GB card. Shrink the pool first, then
            # raise the slots, and watch nvidia-smi - not the other way round.
            try:
                _pool_pct = float((os.getenv("GTRADE_TF_POOL_PCT") or "0.60").strip())
            except ValueError:
                _pool_pct = 0.60
            _pool_pct = min(max(_pool_pct, 0.20), 0.90)
            _tf_pool_mb = int(_vram_mb * _pool_pct)
            # The floor used to be 1024 MiB, which quietly made the pool
            # UNSHRINKABLE: two training processes each take pool_pct/2,
            # and at any pct below 0.5 on a 4 GB card the floor put both
            # back to 1024 anyway. That is why the two-process run peaked
            # at 3956 of 4096 and stalled on 140 MiB of headroom, and why
            # the advice to lower GTRADE_TF_POOL_PCT could not work.
            _tf_pool_mb = max(640, min(_tf_pool_mb, _vram_mb - 640))
            tf.config.set_logical_device_configuration(
                gpus[0],
                [tf.config.LogicalDeviceConfiguration(memory_limit=_tf_pool_mb)]
            )
            print(f"  [GPU] {gpus[0].name}  |  VRAM: {_vram_mb}MB  |  TF pool: {_tf_pool_mb}MB")
        else:
            # VRAM unknown - use memory_growth (safe for any GPU)
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"  [GPU] {gpus[0].name}  |  memory_growth=True")
    except (RuntimeError, AttributeError):
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"  [GPU] {gpus[0].name}  |  memory_growth=True (fallback)")
else:
    print("  [CPU] No GPU detected - running on CPU")

tf.get_logger().setLevel('ERROR')

_HAS_GPU = bool(gpus)


def _env_int(name: str, default: int) -> int:
    """Read a positive int env override, falling back to `default`."""
    try:
        v = int((os.getenv(name) or "").strip())
        return v if v >= 1 else default
    except (TypeError, ValueError):
        return default


# --- PARALLEL LOCKS ---
# Neural block (LSTM+TF+TCN) is gated by a semaphore. GPU: 1 slot (concurrent
# cuDNN fits OOM outside the TF pool). CPU: small batches don't saturate 12 cores,
# so run several models at once, each capped to a few intra-op threads - total
# threads ~= cores. Same models/epochs, scheduling only. Env-tunable below.
_cores = os.cpu_count() or 8
# GTRADE_LIGHT=1 is the research profile: leave the machine usable during the
# long auto-research runs. It must be applied HERE, not by the caller, because
# only this module knows whether a GPU was found - the old caller-side clamp set
# CB_THREADS=1 and NEURAL_SLOTS=4 unconditionally, which on a GPU box starves
# CatBoost of every core while risking four concurrent cuDNN contexts.
_LIGHT = (os.getenv("GTRADE_LIGHT") or "").strip() in ("1", "true", "True")
if _HAS_GPU:
    _GPU_SLOTS = _env_int("GTRADE_NEURAL_SLOTS", 1)
    _CB_THREADS = _env_int("GTRADE_CB_THREADS",
                           max(4, _cores // 2) if _LIGHT else max(4, _cores))
    _N_WORKERS = _env_int("GTRADE_WORKERS", 6 if _LIGHT else 10)
else:
    _TF_THREADS = _env_int("GTRADE_TF_THREADS", 2 if _LIGHT else 3)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(_TF_THREADS)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except (RuntimeError, ValueError):
        pass
    _GPU_SLOTS = _env_int("GTRADE_NEURAL_SLOTS",
                          4 if _LIGHT else max(1, _cores // _TF_THREADS))
    _CB_THREADS = _env_int("GTRADE_CB_THREADS",
                           1 if _LIGHT else max(2, _TF_THREADS))  # CB runs alongside nets
    _N_WORKERS = _env_int("GTRADE_WORKERS", 4 if _LIGHT else _GPU_SLOTS + 2)

_gpu_lock = threading.Semaphore(_GPU_SLOTS)
_print_lock = threading.Lock()

# --- Determinism -------------------------------------------------------------
# Every stochastic learner here derives its seed from GTRADE_SEED (see
# core.net_hygiene.seed_base). Before this the nets were trained with NO seed at
# all unless seed-averaging was on, so re-running the same config gave a
# different model - which made the research agent's neural_lift unmeasurable:
# it read the reseed, not the genome. This process-wide call covers whatever
# numpy/python randomness runs outside the explicitly seeded sites below.
tf.keras.utils.set_random_seed(net_hygiene.seed_base())

# GTRADE_TF_DETERMINISM=1 additionally pins the GPU KERNELS. A seed fixes the
# initial weights and the batch order; it does not fix which cuDNN algorithm the
# autotuner picks, and that choice is made by timing a few candidates, so it
# follows whatever else the machine is doing. Measured 2026-09-02 on SP500: four
# runs of one asset, same seed and same bars, gave Score +1.0241 / +0.2288 /
# +0.2288 / +0.4109 - a spread of 0.80 against an adoption floor of 0.5. Off by
# default because determinism costs speed and nothing measured that cost yet.
if (os.getenv("GTRADE_TF_DETERMINISM") or "").strip() in ("1", "true", "True"):
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception as _e:  # older TF, or an op with no deterministic kernel
        logger.warning("op determinism unavailable: %s", _e)

# Keras 3 draws a new layer's weights from PROCESS-GLOBAL RNG state, so the
# set-seed and the build that consumes it must be atomic: several asset threads
# building at once would interleave their draws and every run would differ again
# despite the fixed seed. Only the build is serialized (milliseconds); the fits
# stay parallel, because a Keras 3 layer's fit-time randomness (dropout) comes
# from a SeedGenerator created during the build.
_seed_lock = threading.Lock()


def _seeded_build(seed, build):
    """Build one net with `seed` in effect, atomically against other threads."""
    with _seed_lock:
        tf.keras.utils.set_random_seed(seed)
        return build()

# CatBoost device. CatBoost bundles its own CUDA and runs on native Windows
# (unlike TF, whose Windows wheel is CPU-only), so this is independent of TF's
# _HAS_GPU. Default CPU: on the small per-asset datasets here the host-device
# transfer overhead can make GPU SLOWER than CPU, so benchmark before keeping it
# on. Set GTRADE_CB_DEVICE=GPU to enable. Only the heavy champion fit (700 iters)
# moves to GPU; the tiny helper fits (adversarial validation, feature selection)
# stay on CPU. _cb_gpu_lock serializes GPU fits so a 4GB card doesn't OOM when
# several assets train at once (CPU CatBoost stays fully parallel, no lock).
_CB_TASK_TYPE = "GPU" if (os.getenv("GTRADE_CB_DEVICE") or "").strip().upper() == "GPU" else "CPU"
_cb_gpu_lock = threading.Semaphore(_env_int("GTRADE_CB_GPU_SLOTS", 1))

# Data-adaptive net right-sizing (see docs/.../adaptive-net-rightsizing-design.md).
# OFF by default: the builders use their original flat 192/128/64 sizes, exactly
# reproducing the current models. ON: nets are sized once per asset to its data
# volume (less overfit on small assets, fewer params so faster). Warm-start reuses
# the previous fold's weights (shapes are constant per asset); it defaults to
# following the adaptive flag but can be toggled on its own.
_ADAPTIVE_NETS = (os.getenv("GTRADE_ADAPTIVE_NETS") or "").strip() in ("1", "true", "True")
_warmstart_env = (os.getenv("GTRADE_NET_WARMSTART") or "").strip()
_NET_WARMSTART = (_warmstart_env in ("1", "true", "True")) if _warmstart_env else _ADAPTIVE_NETS

# Capacity / epoch knobs (defaults reproduce the historical config exactly, so
# behaviour is unchanged unless these are set). Lowering GTRADE_NET_CAP shrinks
# the LSTM on data-rich assets, the main speed/RAM lever for the heavy tickers.
_NET_CAP = _env_int("GTRADE_NET_CAP", 128)
_EP_LSTM = _env_int("GTRADE_EPOCHS_LSTM", 160)
_EP_TF = _env_int("GTRADE_EPOCHS_TF", 100)
_EP_TCN = _env_int("GTRADE_EPOCHS_TCN", 80)


def _ws_load(model, key, store):
    """Warm-start: load the previous fold's weights when shapes match (best effort).

    Returns True when the weights were actually applied, False when there was
    nothing to load or the shapes did not match (fresh init). Existing call
    sites that don't need the result may ignore the return value.
    """
    if _NET_WARMSTART and store.get(key) is not None:
        try:
            model.set_weights(store[key])
            return True
        except Exception:
            return False  # shape changed - fall back to fresh init
    return False


def _ws_save(model, key, store):
    if _NET_WARMSTART:
        store[key] = model.get_weights()

# --- SHARED EPOCH STATE (callback - ticker thread) ---
_progress_state = {'label': '-', 'epoch': 0, 'total_ep': 0, 'loss': float('nan')}
_state_lock = threading.Lock()

# fp16 speeds things up on cards with Tensor Cores; older cards stay on fp32
if _HAS_GPU:
    try:
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
    except Exception:
        logger.warning("mixed_float16 not supported on this GPU, using float32")
        print("  [WARN] mixed_float16 not supported on this GPU, using float32")

# -- Imports from core/ modules ------------------------------------------------
from core.architectures import (
    adaptive_units,
    build_lstm_multitask,
    build_tcn,
    build_transformer_encoder,
)
from core.backtesting import (
    COMMISSION,
    FOREX_COMMISSION,
    FOREX_SLIPPAGE,
    SLIPPAGE,
    UNRELIABLE_SCORE,
    adaptive_split_params,
    apply_regime_filter,
    evaluate_signals,
    evaluate_signals_v2,
    make_signals,
    make_walk_forward_splits,
    objective_v2_on,
    pooled_t,
    price_resolution_ok,
    score_strategy,
    trade_returns,
)
from core.calibration import fit_calibrator, save_calibrator
from core.ensemble import (  # noqa: F401 (re-exported for signal_engine.py)
    build_stacking_features,
    combine_fold,
    ensemble_with_gating,
    tune_ensemble_weights,
)
from core.features import active_candidate_features, build_features, label_footprint
from core.profiles import (
    FOREX,
    get_profile,
)
from core.scaling import save_scaler, scaler_path


def _env_flag(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in ("1", "true", "yes", "on")


def _screen_only() -> bool:
    """CatBoost-only screening mode: skip the neural fits, substitute neutral 0.5
    predictions, so a fold scores on a CatBoost-and-trend driven proxy. Default off."""
    return (os.getenv("GTRADE_SCREEN_ONLY") or "").strip() in ("1", "true", "True")


# Retraining policy (env flags):
#   GTRADE_FORCE_PROMOTE=1   accept newly trained champions regardless of score.
#   GTRADE_RETRAIN_FROZEN=1  train only assets that lack a saved scaler (the ones
#                            that previously froze) AND force-promote them, so a
#                            single run migrates every frozen asset to the new
#                            pipeline (saved scaler + calibrator + live features).
_FORCE_PROMOTE = _env_flag("GTRADE_FORCE_PROMOTE") or _env_flag("GTRADE_RETRAIN_FROZEN")

# Bars at the END of history that training is not allowed to see, so an
# out-of-sample window always exists to measure on. Default 0 = byte-identical
# to every run before this existed.
#
# Why it is needed: on 2026-08-22, after a retrain of 165 assets, 163 of 317
# champions had ZERO bars dated after their own updated_at. There was no ground
# left anywhere in the book on which a champion had not been fitted, so the only
# honest number was the live log and every offline accuracy was in-sample. The
# same measurement put the reconstructed champion at 66.8% over its own history
# and 49.1% on days it had not seen. A blanket retrain buys accuracy on paper by
# spending the ability to check it.
_TRAIN_EMBARGO_BARS = _env_int("GTRADE_TRAIN_EMBARGO_BARS", 0)
_ONLY_FROZEN = _env_flag("GTRADE_RETRAIN_FROZEN")


def _asset_table(asset: str) -> str:
    return asset.lower().replace("^", "").replace(".", "").replace("-", "")


class EpochStateCallback(Callback):
    """Callback: only writes state to _progress_state, never prints."""
    def __init__(self, asset: str, fold: int, total_epochs: int,
                 label: str = "LSTM", val_metric: str = "val_loss"):
        super().__init__()
        self._val_metric = val_metric
        self._label = f"{label} {asset} f{fold}/{total_epochs}"
        self._total = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        val_loss = (logs or {}).get(self._val_metric, float('nan'))
        with _state_lock:
            _progress_state['label'] = self._label
            _progress_state['epoch'] = epoch + 1
            _progress_state['total_ep'] = self._total
            _progress_state['loss'] = val_loss

    def on_train_end(self, logs=None):
        pass

# --- PATH SETTINGS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

try:
    from config import FULL_ASSET_MAP
except ImportError:
    sys.exit(f"ERROR: config.py not found in {BASE_DIR}!")

DB_PATH = os.path.join(BASE_DIR, "market.db")
engine = create_engine(f'sqlite:///{DB_PATH}')
# GTRADE_MODEL_DIR redirects all training output (champions, registry, quality
# report, thresholds) to an isolated dir - used by ab_validate.py so an A/B run
# never touches the production models/. Default = the real models/ dir.
MODEL_DIR = os.getenv("GTRADE_MODEL_DIR") or os.path.join(BASE_DIR, "models")
EXPERIMENTS_DIR = os.path.join(MODEL_DIR, "experiments")
THRESHOLDS_PATH = os.path.join(MODEL_DIR, "tuned_thresholds.json")
REGISTRY_PATH = os.path.join(MODEL_DIR, "champion_registry.json")
OPTUNA_PARAMS_PATH = os.path.join(MODEL_DIR, "optuna_params.json")

# --- ASSET PROFILES --- (imported from core.profiles above)

# Trading constants imported from core.backtesting above
INDICATOR_ONLY_ASSETS = set()

# --- ARCHITECTURES --- (imported from core.architectures above)


def adversarial_fold_weight(X_train, X_test):
    """Detect distribution shift between train and test via adversarial validation.
    Returns weight in [0.3, 1.0]: 1.0 = same distribution, 0.3 = heavy shift.
    Used to penalize fold scores when train/test distributions diverge."""
    n_tr, n_te = len(X_train), len(X_test)
    if n_tr < 30 or n_te < 20:
        return 1.0
    max_n = 400
    rng = np.random.RandomState(42)
    X_tr_sub = X_train[rng.choice(n_tr, min(n_tr, max_n), replace=False)]
    X_te_sub = X_test[rng.choice(n_te, min(n_te, max_n), replace=False)]
    X = np.vstack([X_tr_sub, X_te_sub])
    y = np.concatenate([np.zeros(len(X_tr_sub)), np.ones(len(X_te_sub))])
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    split = len(X) // 2
    try:
        cb = CatBoostClassifier(iterations=50, depth=3, verbose=0,
                                task_type='CPU', thread_count=_CB_THREADS,
                                random_seed=net_hygiene.seed_base())
        cb.fit(X[:split], y[:split])
        probs = cb.predict_proba(X[split:])[:, 1]
        auc = roc_auc_score(y[split:], probs)
    except Exception:
        return 1.0
    weight = max(0.3, 2.0 - 2.0 * auc)
    return float(min(1.0, weight))


def weighted_score(score, adv_weight):
    """`score` penalised for distribution shift, with the sentinel left alone.

    score_strategy returns UNRELIABLE_SCORE for a fold that made too few trades
    to be judged, and core/backtesting.py states the contract for it: missing
    data wearing a number, which a gate must DROP rather than average.

    Multiplying it by adv_weight broke that contract silently. The weight floors
    at 0.3, so -999 was stored as -299.7: an ordinary-looking value that passes
    every `> -999` guard in this repository (choose_champion_fold,
    ab_basis_noise._valid, ab_objective_v2) and that
    auto_research._objective_delta averages with no guard at all. Measured on
    the 2026-09-12 retrain, 3132 of 4052 folds and 345 of 842 assets carried
    exactly -299.7, which is the whole of the reported mean Score of -123.96
    against a median of -5.40. On the raw basis a candidate that merely moved
    one asset across the trade-count threshold gained +299.7 on it, against an
    adoption floor of 0.5.

    A real score is never below the sentinel in practice, but the comparison is
    <= rather than == so that a float that arrived by any other route still
    cannot be scaled into the live range.
    """
    if score <= UNRELIABLE_SCORE:
        return float(score)
    return float(score * adv_weight)


# -- Functions moved to core/ modules (imported above) ------------------------
# build_stacking_features - core.ensemble
# get_profile - core.profiles
# engineer_features, add_weekly_features, add_crossasset_features - core.features
# adaptive_split_params, make_walk_forward_splits - core.backtesting
# pnl_from_signals, max_drawdown_from_returns, score_strategy - core.backtesting

def build_sequences(X, y, lookback):
    """Sequence windows for the neural members: one row per source row from
    `lookback` onward, window k covering rows [i-lookback+1 .. i] for label y[i].

    The window ENDS ON the labelled row. `target[i]` is `close[i+1] > close[i]`,
    decided by information available at bar i, and CatBoost is trained on exactly
    X[i] -> target[i]; serving likewise feeds `X_all[-lookback:]`, a window ending
    on the latest bar. Until 2026-08-14 this built X[i-lookback:i], which STOPS at
    i-1: the nets had to predict a move starting from a bar they never saw, and at
    serve the window they got was one bar ahead of the one they were trained on.
    Measured on a synthetic label that is literally a column of the input, the old
    windowing scored AUC 0.487 against 0.999 for the same label shifted back a bar.

    The index mapping (row k <-> source row k+lookback) is unchanged, so the
    caller's train/val/test sequence slicing and the y_mag / span arrays built
    through this same function stay aligned.
    """
    Xs, ys = [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i - lookback + 1:i + 1])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def filter_noisy_samples(X_seq, y_seq, y_mag, noise_threshold=0.3):
    """Filter out noisy samples where |next_ret| is too small (random noise).
    Keeps only samples where magnitude > noise_threshold (after normalization).
    Returns filtered arrays + original indices mask."""
    mag_abs = np.abs(y_mag)
    mask = mag_abs > noise_threshold  # ~0.3 of normalized magnitude = ~1.5% real move
    if mask.sum() < max(50, len(mask) * 0.3):
        # If too few samples survive, relax threshold
        sorted_mag = np.sort(mag_abs)
        cutoff_idx = max(50, int(len(sorted_mag) * 0.3))
        adaptive_thr = sorted_mag[-cutoff_idx] if cutoff_idx < len(sorted_mag) else 0.0
        mask = mag_abs > adaptive_thr
    return X_seq[mask], y_seq[mask], y_mag[mask], mask

def _safe_auc(y, p):
    """ROC AUC of one member on one fold, or None when the fold cannot support
    it (single class, too few rows, ragged arrays). Never raises: a missing AUC
    must skip that fold, not kill the training."""
    try:
        y = np.asarray(y).astype(int)
        p = np.asarray(p, dtype=float)
        n = min(len(y), len(p))
        if n < 10 or len(np.unique(y[:n])) < 2:
            return None
        return float(roc_auc_score(y[:n], p[:n]))
    except Exception:
        return None


def _mean_auc(y, probs):
    """Mean AUC over the members that produced one, or None if none did."""
    vals = [a for a in (_safe_auc(y, p) for p in probs) if a is not None]
    return float(np.mean(vals)) if vals else None


def _safe_acc(y, p, thr=0.5):
    """Accuracy of one member on one fold, or None when the fold cannot support it.

    Mirrors _safe_auc, including the "never raises" contract: a missing accuracy
    has to skip that fold, not score it zero, which would read as a catastrophe
    instead of a gap. No single-class guard, unlike AUC - accuracy is defined on
    a one-class fold, it is just uninformative there, and _fold_mean averaging it
    is the same trade every other member column already makes."""
    try:
        y = np.asarray(y).astype(int)
        p = np.asarray(p, dtype=float)
        n = min(len(y), len(p))
        if n < 10:
            return None
        return float(((p[:n] >= thr).astype(int) == y[:n]).mean())
    except Exception:
        return None


def _baseline_acc(y_train, y_test, y_prev, footprint):
    """Best accuracy of two rules that need no model, on the fold's own label.

    "Always the training majority" and, when the label resolves in one bar so
    yesterday's label is known today, "same as yesterday". Ens_Acc is read on
    the same y_test, so a model below this number has learned less than the
    label's own base rate or persistence. None when the fold is too short.
    """
    try:
        y = np.asarray(y_test, dtype=float)
        if len(y) < 10:
            return None
        maj = 1.0 if float(np.mean(np.asarray(y_train, dtype=float))) >= 0.5 else 0.0
        best = float(np.mean(y == maj))
        if footprint == 1 and y_prev is not None:
            prev = np.asarray(y_prev, dtype=float)[:len(y)]
            ok = ~np.isnan(prev)
            if ok.sum() >= 10:
                best = max(best, float(np.mean(prev[ok] == y[:len(prev)][ok])))
        return best
    except Exception:
        return None


def _print_quality_table(rep_sorted):
    """The QUALITY REPORT rows, with the honest pair beside the members."""
    # Ens_Acc and Base_Acc are the honest pair: both averaged over every
    # fold on the same label, Base_Acc being the no-model rule
    # (_baseline_acc). The member accuracies are the best fold's, a
    # selected maximum, so 0.60 there can sit below "always the majority"
    # (2026-10-03: SP500 at CB_Acc 0.55-0.67 on a label up ~70% of the time).
    cols = ['Asset', 'Score', 'CB_Acc', 'LSTM_Acc', 'TF_Acc', 'TCN_Acc',
            'Ens_Acc', 'Base_Acc', 'Net_AUC', 'Status']
    cols_present = [c for c in cols if c in rep_sorted.columns]
    if cols_present:
        def _w(c):
            return 12 if c == 'Asset' else 9
        header = "  " + " ".join(f"{c:<{_w(c)}}" for c in cols_present)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for _, row in rep_sorted.iterrows():
            # Rounded, not str(): a float prints all 17 digits, which was
            # merely ugly with two accuracy columns and unreadable with six
            # - every cell overran the column and the table lost its
            # alignment entirely.
            line = "  " + " ".join(
                f"{(f'{v:.4f}' if isinstance(v, float) and not np.isnan(v) else '-' if isinstance(v, float) or v is None else str(v)):<{_w(c)}}"
                for c in cols_present for v in [row.get(c, '')])
            beat = row.get('Ens_Acc'), row.get('Base_Acc')
            if all(isinstance(x, float) and not np.isnan(x) for x in beat):
                line += "  %+.1f pts vs base" % (100 * (beat[0] - beat[1]))
            print(line)
        print("  Member _Acc: the best fold (a selected maximum). Ens_Acc, Base_Acc:")
        print("  every fold, same label; Base_Acc = always the majority (or same as")
        print("  yesterday on a one-bar label). Below Base_Acc, the model adds nothing.")
    else:
        print(rep_sorted.to_string(index=False))


def _combiner():
    """GTRADE_COMBINER: "fixed" (default) or "stack"; anything else is fixed."""
    return "stack" if (os.getenv("GTRADE_COMBINER") or "").strip().lower() == "stack" else "fixed"


def _label_sig():
    """The label this run trains on: every GTRADE_LABEL_* setting, sorted.

    ens_acc is accuracy AGAINST the label, so two champions trained on different
    labels have accuracies that do not compare (2026-09-26: two rel_median
    elites differing only in threshold genes read +0.0097 apart)."""
    return ";".join("%s=%s" % (k, v) for k, v in sorted(os.environ.items())
                    if k.startswith("GTRADE_LABEL_"))


def _champion_accs(prev, fold, label_sig):
    """(previous champion's accuracy, this fold's, note) for champion-challenger.

    Next-bar direction (dir_acc) when both carry it: comparable whatever either
    model trained on. Otherwise ens_acc, which is accuracy on the model's OWN
    label, so a label change makes the stored one a different quantity - the
    same as having none: (None, ..) promotes, and the note says so. An entry
    from before label_sig was recorded is compared as before; voiding every
    stored accuracy at once would promote the book blind.
    """
    prev = prev or {}
    if prev.get('dir_acc') is not None and fold.get('dir_acc') is not None:
        return prev['dir_acc'], fold['dir_acc'], None
    prev_sig = prev.get('label_sig')
    if prev_sig is not None and prev_sig != label_sig:
        return None, fold.get('ens_acc'), (
            f"label changed ({prev_sig or 'defaults'} -> {label_sig or 'defaults'}), "
            f"ens_acc not comparable: promoting")
    return prev.get('ens_acc'), fold.get('ens_acc'), None


def _dir_metrics(test_prob, test_ret, val_ret, vol_ratio=None):
    """Accuracy on the NEXT BAR'S DIRECTION, whatever the training label was.

    Ens_Acc is accuracy on the model's own label, and on 2026-09-28 a change
    read +1.1 pts there and 0.0 on direction: candidates trained on different
    labels cannot be compared on it. This is the one yardstick every candidate
    shares. dir_base is "always the validation slice's majority direction";
    the *_clean pair counts only bars that moved at least half the validation
    slice's median move (the signal-vs-noise rule). None under 10 bars.
    """
    try:
        p = np.asarray(test_prob, dtype=float)
        r = np.asarray(test_ret, dtype=float)
        v = np.asarray(val_ret, dtype=float)
        n = min(len(p), len(r))
        p, r = p[:n], r[:n]
        ok = ~(np.isnan(p) | np.isnan(r))
        p, r = p[ok], r[ok]
        v = v[~np.isnan(v)]
        if len(r) < 10 or len(v) < 10:
            return None
        up = r > 0
        call = p >= 0.5
        maj = (v > 0).mean() >= 0.5
        clean = np.abs(r) >= 0.5 * np.median(np.abs(v))
        out = {"dir_acc": float((call == up).mean()), "dir_base": float((up == maj).mean()),
               "dir_n": len(r), "dir_n_clean": int(clean.sum()),
               "dir_acc_clean": None, "dir_base_clean": None,
               "dir_acc_vol": None, "dir_base_vol": None, "dir_n_vol": None}
        if clean.sum() >= 5:
            out["dir_acc_clean"] = float((call[clean] == up[clean]).mean())
            out["dir_base_clean"] = float((up[clean] == maj).mean())
        if vol_ratio is not None:
            # Bars where HAR, at the previous close, expected a bigger than
            # usual day (ratio > 1): known in advance, so tradeable. Its own
            # try: a bad ratio must not blank the direction edges above.
            try:
                q = np.asarray(vol_ratio, dtype=float)[:n][ok]
                big = q > 1.0
                if big.sum() >= 5:
                    out["dir_acc_vol"] = float((call[big] == up[big]).mean())
                    out["dir_base_vol"] = float((up[big] == maj).mean())
                    out["dir_n_vol"] = int(big.sum())
            except Exception:
                pass
        return out
    except Exception:
        return None


def _dir_fold_keys(test_prob, test_ret, val_ret, vol_ratio=None):
    """The fold-dict keys for _dir_metrics, with the per-fold edges."""
    m = _dir_metrics(test_prob, test_ret, val_ret, vol_ratio=vol_ratio) or {}
    acc, base = m.get("dir_acc"), m.get("dir_base")
    acc_c, base_c = m.get("dir_acc_clean"), m.get("dir_base_clean")
    acc_v, base_v = m.get("dir_acc_vol"), m.get("dir_base_vol")
    return {"dir_acc": acc, "dir_base": base, "dir_n": m.get("dir_n"),
            "dir_n_clean": m.get("dir_n_clean"),
            "dir_edge": (acc - base) if acc is not None and base is not None else None,
            "dir_edge_clean": (acc_c - base_c) if acc_c is not None and base_c is not None else None,
            "dir_n_vol": m.get("dir_n_vol"),
            "dir_edge_vol": (acc_v - base_v) if acc_v is not None and base_v is not None else None}


def _vol_fold_keys(test_prob, y_test, vol_ratio):
    """On a big_move run: the ensemble's AUC on "tomorrow wider than usual",
    HAR's own AUC on the same bars (the forecast ratio HAR / usual day), and the
    difference. HAR needs no training, so the model has to beat it."""
    none = {"vol_auc": None, "har_auc": None, "vol_edge": None}
    try:
        from sklearn.metrics import roc_auc_score
        p = np.asarray(test_prob, dtype=float)
        y = np.asarray(y_test, dtype=float)
        q = np.asarray(vol_ratio, dtype=float)
        n = min(len(p), len(y), len(q))
        p, y, q = p[:n], y[:n], q[:n]
        ok = ~(np.isnan(p) | np.isnan(y) | np.isnan(q))
        p, y, q = p[ok], y[ok], q[ok]
        if len(y) < 10 or len(set(y.tolist())) < 2:
            return none
        va, ha = float(roc_auc_score(y, p)), float(roc_auc_score(y, q))
        return {"vol_auc": va, "har_auc": ha, "vol_edge": va - ha}
    except Exception:
        return none


def _fold_mean(folds, key):
    """Mean of `key` over EVERY fold that has one.

    Deliberately over all folds, not the `valid_folds` subset: that subset is
    gated on `test_trades >= floor`, a discrete threshold on a discrete count,
    and it is the main reason the reported Score jumps by whole points when the
    nets drift in the 4th decimal. An average with no admission step does not
    inherit that."""
    vals = [f[key] for f in folds if f.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def top_k_features(profile_k):
    """How many features to keep. GTRADE_TOP_K_FEATURES=0 keeps ALL of them.

    Measured 2026-09-10, and the default is the worse option. The selection ranks
    features by CatBoost importance on ONE window and freezes the top 12 of 34
    for every fold and for serving. That ranking is not stable: two windows from
    the SAME era agree on only 7-8 of the 12, which is the same disagreement as
    between windows a decade apart. So the ranking is noise, not drift, and a
    third of every model's inputs is arbitrary - the nets inherit the same
    subset, since _net_feat_dim is len(selected).

    Dropping the selection entirely, on 20 assets over a 70/30 split:

        mean AUC delta +0.0088, median +0.0088, 14 of 20 assets better,
        wilcoxon p = 0.036

    CatBoost does not need the help: it handles irrelevant features natively at
    this row count. The default stays 12 only because changing it invalidates
    every champion on disk and costs a full retrain; flip it with the next one.
    """
    raw = (os.getenv("GTRADE_TOP_K_FEATURES") or "").strip()
    if not raw:
        return None if not profile_k or profile_k <= 0 else profile_k
    try:
        k = int(raw)
    except ValueError:
        return profile_k
    return None if k <= 0 else k


def derive_feature_set(df, train_idx, candidate_features, top_k):
    if top_k is None:
        return list(candidate_features)
    X = df.loc[train_idx, candidate_features].values
    y = df.loc[train_idx, 'target'].values
    # Seeded because this one picks WHICH features the asset trains on: an
    # unseeded importance ranking reshuffles the feature set between runs, so
    # every downstream model differed even with identical inputs.
    cb = CatBoostClassifier(iterations=150, depth=6, learning_rate=0.05, verbose=0,
                            task_type='CPU', thread_count=_CB_THREADS,
                            random_seed=net_hygiene.seed_base())
    cb.fit(X, y)
    imps = cb.get_feature_importance()
    ranked = [f for _, f in sorted(zip(imps, candidate_features), reverse=True)]
    return ranked[:min(top_k, len(ranked))]


def pick_features(df, train_idx, available, opt, top_k):
    """Optuna's stored list is a top-k selection too, so it only applies while a
    cap is in force. Without this guard it outranked the cap: the 2026-09-11
    uncapped retrain still gave 68 assets (VIX, SP500...) the 10-12 features
    optuna_params.json picked in March on the leaky weekly chain."""
    if top_k is not None and opt.get('selected_features'):
        selected = [f for f in opt['selected_features'] if f in available]
        if len(selected) >= 4:  # fewer means the features changed under it
            return selected
    return derive_feature_set(df, train_idx, available, top_k)

# ensemble_with_gating, tune_ensemble_weights - core.ensemble (imported above)
# make_signals, apply_regime_filter - core.backtesting (imported above)

def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)

def load_registry():
    if os.path.exists(REGISTRY_PATH):
        with open(REGISTRY_PATH, encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_registry(reg):
    _merged_map_write(REGISTRY_PATH, reg)


# --- shared output files ----------------------------------------------------
# MODEL_DIR holds three files that describe ALL assets while one run only knows
# about the assets it trained: the champion registry, the tuned thresholds and
# the quality report. Writing them whole is wrong in two ways that both happen
# in practice.
#
#   Sequentially. train_chunked runs one process per chunk, so a whole-file
#   write leaves tuned_thresholds.json holding the LAST chunk's assets alone;
#   after a 208-asset retrain in chunks of 15, 193 assets quietly fall back to
#   the default threshold.
#
#   Concurrently. Two chunk processes finish minutes apart and the second one's
#   write erases the first one's champions.
#
# Assets are the keys and chunks are disjoint, so re-reading and updating is the
# whole merge: nothing here ever has to reconcile two versions of one asset. The
# lock only covers that read-modify-write, which takes milliseconds at the end
# of a run measured in hours.
SAVE_LOCK_WAIT = 120.0


def _hold_save_lock(path, fn, *args):
    """Run fn while holding the lock for `path`, waiting for another process.

    One lock per file, next to the file: separate outputs never queue behind each
    other, and a caller writing somewhere else (a test, an isolated research
    MODEL_DIR) locks there too instead of in the production models directory.

    Proceeds anyway after SAVE_LOCK_WAIT rather than losing a run's results to a
    lock nobody will ever drop; runlock already forgives a lock whose owner died,
    so this only fires when a live process is genuinely stuck.
    """
    from core import runlock

    lock = path + ".lock"
    deadline = time.time() + SAVE_LOCK_WAIT
    held, _why = runlock.acquire(lock, "train_hybrid")
    while not held and time.time() < deadline:
        time.sleep(0.5)
        held, _why = runlock.acquire(lock, "train_hybrid")
    if not held:
        print(f"  [save] {os.path.basename(lock)} held elsewhere for "
              f"{SAVE_LOCK_WAIT:.0f}s; writing anyway")
    try:
        return fn(*args)
    finally:
        if held:
            runlock.release(lock)


def _read_json_or(path, default):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _merged_map_write(path, updates):
    """Fold {asset: value} into a mapping file without dropping other assets."""
    def _write():
        cur = _read_json_or(path, {})
        if not isinstance(cur, dict):
            cur = {}
        cur.update(updates)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(cur, f, ensure_ascii=False, indent=2)
    return _hold_save_lock(path, _write)


def _merged_rows_write(path, rows, key='Asset'):
    """Fold a list of report rows into a list file, one row per key."""
    def _write():
        cur = _read_json_or(path, [])
        merged = {r[key]: r for r in cur
                  if isinstance(r, dict) and key in r}
        for r in rows:
            merged[r[key]] = r
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(list(merged.values()), f, ensure_ascii=False, indent=2)
    return _hold_save_lock(path, _write)

_stop_requested = False

def _signal_handler(sig, frame):
    global _stop_requested
    if _stop_requested:
        print("\n\n  [FORCE] Second Ctrl+C - force quit.")
        sys.exit(1)
    _stop_requested = True
    print("\n\n" + "=" * 60)
    print("  [STOP] Ctrl+C received. Finishing current assets...")
    print("         Press Ctrl+C again to force quit.")
    print("=" * 60)


def _safe_print(*args, flush=True):
    with _print_lock:
        print(*args, flush=flush)


def _load_optuna_params():
    if os.path.exists(OPTUNA_PARAMS_PATH):
        with open(OPTUNA_PARAMS_PATH, encoding='utf-8') as f:
            return json.load(f)
    return {}

_optuna_params_cache = None
_optuna_params_lock  = threading.Lock()

def _get_optuna_params(asset):
    """Return Optuna-tuned params for asset, or {} if not found."""
    global _optuna_params_cache
    with _optuna_params_lock:
        if _optuna_params_cache is None:
            _optuna_params_cache = _load_optuna_params()
    return _optuna_params_cache.get(asset, {})


# --- Relative hyperparameter overrides (auto-research model-hyperparameter axis) --
# A search candidate must compose with 181 DIFFERENT per-asset baselines, so it is
# expressed relatively (a delta or multiplier applied to each asset's tuned value),
# never as one absolute number for all assets. Defaults = no change, so a run
# without these env knobs is byte-identical to before.

def _env_signed_int(name: str, default: int = 0) -> int:
    """Read a signed int env override (deltas may be negative)."""
    try:
        return int((os.getenv(name) or "").strip())
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float((os.getenv(name) or "").strip())
    except (TypeError, ValueError):
        return default


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def cb_params_for(opt):
    """Per-asset CatBoost champion params: the optuna baseline (700/8/0.03 default)
    with the relative overrides applied, clamped to sane training ranges.
    Knobs: GTRADE_CB_ITER_MULT, GTRADE_CB_DEPTH_DELTA, GTRADE_CB_LR_MULT."""
    iters = int(opt.get('cb_iterations', 700))
    depth = int(opt.get('cb_depth', 8))
    lr = float(opt.get('cb_lr', 0.03))
    iters = _clamp(round(iters * _env_float("GTRADE_CB_ITER_MULT", 1.0)), 100, 3000)
    depth = _clamp(depth + _env_signed_int("GTRADE_CB_DEPTH_DELTA", 0), 3, 10)
    lr = _clamp(lr * _env_float("GTRADE_CB_LR_MULT", 1.0), 0.005, 0.3)
    return iters, depth, lr


def trained_nothing(total_assets, ok_count, stopped):
    """Whether a run must NOT report success, because it trained nothing at all.

    A unit where every asset failed used to exit 0, and callers read that as a
    result: auto_research banked the genome as tried, auto_loop recorded a
    completed phase, and the search moved on with no rows and nothing said.
    Measured 2026-08-17, when concurrent net training began handing models the
    wrong sequence length: 27 genomes, six hours of GPU, and a search archive
    that never grew.

    A deliberate Ctrl+C is not this. There the partial results are the point,
    and the caller asked for the stop.
    """
    return bool(total_assets) and not ok_count and not stopped


def lookback_for(opt, profile):
    """Per-asset sequence lookback: the optuna/profile baseline plus the
    GTRADE_LOOKBACK_DELTA override, clamped to [5, 90] bars."""
    base = int(opt.get('lookback', profile['lookback']))
    return _clamp(base + _env_signed_int("GTRADE_LOOKBACK_DELTA", 0), 5, 90)


def apply_train_embargo(df, asset="", bars=None, say=None):
    """Drop the last `bars` rows so nothing downstream can fit on them.

    Cut here, before the splits, the scaler and the folds: an embargo applied
    any later still lets something see the bars. Returns the frame unchanged
    when the embargo is off, which is the default and is byte-identical to
    every run before this existed.

    Refuses to cut a frame down to nothing: an asset with barely more history
    than the embargo keeps all of it and is caught by the row-count guard
    instead, which says something useful.
    """
    n = _TRAIN_EMBARGO_BARS if bars is None else int(bars)
    if n <= 0 or len(df) <= n:
        return df
    kept = len(df) - n
    if say:
        say(f"  [EMBARGO] {asset:<12} training stops {n} bars short of today "
            f"({kept} of {len(df)} rows used)")
    return df.iloc[:kept]


def _fold_train_end(df, tr):
    """The date of the last bar a fold trained on, or None when unknowable."""
    try:
        stop = tr.stop if isinstance(tr, slice) else int(tr[-1]) + 1
        return str(df["Date"].iloc[int(stop) - 1])[:10]
    except Exception:
        return None


def embargo_for(opt, profile):
    """Walk-forward embargo in bars: the larger of the sequence lookback and the
    label's forward footprint, capped at the same 90 bars lookback_for enforces.

    The lookback part purges overlap between train/val/test so sequence models
    cannot peek at neighbouring windows. The label part stops a training row's
    label from resolving inside the validation window, which a multi-bar barrier
    label does whenever its horizon exceeds the lookback. The cap keeps an absurd
    GTRADE_LABEL_HORIZON from starving short-history assets of folds, because the
    embargo enters the window condition twice (see make_walk_forward_splits)."""
    return min(90, max(lookback_for(opt, profile), label_footprint()))


def apply_thr_margin(buy_thr, sell_thr):
    """Shift the tuned thresholds OUTWARD by GTRADE_THR_MARGIN (auto-research
    threshold axis): buy up (capped 0.95), sell down (floored 0.05). An
    outward shift can never invert the pair, so it always applies; the margin
    itself is capped at 0.10 to absorb absurd env values. Default 0 =
    byte-identical."""
    m = min(_env_float("GTRADE_THR_MARGIN", 0.0), 0.10)
    if m <= 0:
        return buy_thr, sell_thr
    return min(0.95, buy_thr + m), max(0.05, sell_thr - m)


def band_for(profile):
    """profile['no_trade_band'] plus GTRADE_BAND_DELTA, clamped at >= 0
    (auto-research threshold axis; default delta 0 = byte-identical)."""
    return max(0.0, float(profile['no_trade_band'])
               + _env_float("GTRADE_BAND_DELTA", 0.0))


import gc as _gc


def champion_basis():
    """What decides WHICH fold becomes the champion, and whether it is promoted.

    acc    (default) the fold's ensemble ACCURACY on its own test window: how
           often it called the next bar correctly. Trade counts play no part.
    score  the historical behaviour: argmax over the trading Score, among folds
           that cleared the trade floor.

    The default is `acc` since 2026-09-12, by design: accuracy of
    the next-bar prediction is what this system is for, and profitability is the
    backtest's question, asked of a model that was already chosen. Set
    GTRADE_CHAMPION_BASIS=score to restore the previous selection exactly.
    """
    b = (os.getenv("GTRADE_CHAMPION_BASIS") or "acc").strip().lower()
    if b not in ("acc", "score"):
        logger.warning("unknown GTRADE_CHAMPION_BASIS %r, using acc", b)
        return "acc"
    return b


def choose_champion_fold(fold_metrics, fold_floor, force, basis=None):
    """(champion fold as a COPY, admitted folds).

    Under basis `score` a fold is admitted when its trading Score can be
    trusted: at least `fold_floor` test trades. The best admitted fold is the
    champion, which is what every champion before 2026-09-12 was.

    Under basis `acc` a fold is admitted when its ACCURACY is measurable, and
    the trade floor plays no part at all. The count of trades says whether a
    trading Score can be trusted; it has never said anything about whether a
    model predicts the next bar. It is also why 383 assets carried no champion:
    an honest model near 0.5 rarely crosses its threshold ten times in 121 bars.

    The `acc` champion is the LATEST admitted fold, deliberately NOT the most
    accurate one. Picking the best fold is an argmax over folds, the same
    selection that makes CB_Acc unusable: measured 2026-09-12, the top quartile
    of assets by champion-fold accuracy averaged 0.6356 offline and 0.4820 live,
    WORSE than the rest. The latest fold is the only choice carrying no
    selection, it has trained on the most history (which fixes a median
    train_end of 2024-05-03 on champions serving in September), and it is the
    one fold besides the running-best whose Keras models are still in memory to
    be saved.

    With none admitted, force-promote takes the LATEST fold. Returning nothing
    there kept the old champion, fitted on inputs that no longer exist: after
    the 2026-09-08 weekly-leak fix 369 of 847 assets stayed on leak-trained
    models. Without force the old behaviour stands.

    A copy, because the caller writes the median into it and fold_metrics
    must keep that fold's own score for Fold_Scores and the journal.
    """
    if (basis or champion_basis()) == "acc":
        usable = [f for f in fold_metrics if f.get('ens_acc') is not None]
        if usable:
            return dict(usable[-1]), usable
        if force and fold_metrics:
            return dict(fold_metrics[-1]), []
        return None, []
    valid = [f for f in fold_metrics if f['score'] > -999 and f['test_trades'] >= fold_floor]
    if valid:
        return dict(max(valid, key=lambda x: x['score'])), valid
    if force and fold_metrics:
        return dict(fold_metrics[-1]), []
    return None, []


def _free_keras_from_fold(fold_info):
    """Drop the heavy Keras models from fold_info['models'] to free GPU/RAM.
    Keeps CatBoost (small) and the scaler for stats. Call right after scoring."""
    models = fold_info.get('models')
    if models is None:
        return
    for key in ('lstm', 'tf_enc', 'tcn'):
        m = models.pop(key, None)
        if m is not None:
            try:
                del m
            except Exception as _e:
                logger.debug("Model cleanup failed: %s", _e)
    # meta (LogisticRegression) is small too - keep it
    _gc.collect()


def _train_one_asset(asset, candidate_features, prev_registry_entry):
    """Train a single asset. Runs inside a ThreadPoolExecutor."""
    from core import ar_progress as _prog
    _prog.unit_asset_start(asset)
    profile = get_profile(asset)
    table = asset.lower().replace("^", "").replace(".", "").replace("-", "")
    # -- Load Optuna-tuned hyperparams if available ----------------------
    opt = _get_optuna_params(asset)

    # progress shown by live ticker
    try:
        df_raw = pd.read_sql(f"SELECT * FROM {table}", engine, index_col="Date", parse_dates=["Date"])
        df_raw.index = pd.to_datetime(df_raw.index).normalize()
        df_raw = df_raw[~df_raw.index.duplicated(keep='last')].sort_index()
        df, _skipped = build_features(df_raw, table, engine)
        df = apply_train_embargo(df, asset, say=_safe_print)
        if _skipped:
            _safe_print("  [DSL] {}: could not compute {}".format(asset, ", ".join(_skipped)))
        # A quoted price too coarse for a 1-bar sign has no label to learn from,
        # whatever the row count says. Named like every other refusal here: an
        # asset that vanishes without a reason is a silently smaller book.
        _res_ok, _ties = price_resolution_ok(df["close"]) if "close" in df else (True, 0.0)
        if not _res_ok:
            _safe_print(f"  [SKIP] {asset:<12} price too coarsely quoted: "
                        f"{_ties:.0%} of bars repeat the previous close, so most "
                        f"labels are ties")
            return None

        sp = adaptive_split_params(len(df))
        if sp is None:
            _safe_print(f"  [SKIP] {asset:<12} insufficient rows ({len(df)})")
            return None

        # Purged walk-forward: see embargo_for for why both terms and the cap.
        _embargo = embargo_for(opt, profile)
        splits = make_walk_forward_splits(
            len(df),
            min_train=sp['min_train'],
            val_size=sp['val_size'],
            test_size=sp['test_size'],
            step=sp['step'],
            embargo=_embargo,
        )
        if not splits:
            _safe_print(f"  [SKIP] {asset:<12} no walk-forward windows ({len(df)} rows)")
            return None

        # Long histories yield 12-18 folds, each retraining all 3 nets. Champion is
        # the median of folds (stable past ~8-10) and recent windows match live best,
        # so keep only the newest GTRADE_MAX_FOLDS.
        _max_folds = _env_int("GTRADE_MAX_FOLDS", 10)
        if _max_folds and len(splits) > _max_folds:
            _dropped = len(splits) - _max_folds
            splits = splits[-_max_folds:]
            _safe_print(f"  [FOLDS] {asset:<12} {_max_folds + _dropped} - {_max_folds} (recent)")

        # Filter candidate_features to those present in df
        available_features = [f for f in candidate_features if f in df.columns]

        # Feature selection: Optuna's list under a cap, else CatBoost importance
        selected = pick_features(df, slice(0, sp['min_train']), available_features,
                                 opt, top_k_features(profile['top_k_features']))
        # Optuna lookback overrides profile default (plus the relative delta knob)
        lookback = lookback_for(opt, profile)

        _net_feat_dim = len(selected)

        # --- PRE-COMPUTE: all fold data computed up front ---
        precomputed = []
        for tr, va, te in splits:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(df.loc[tr, selected].values)
            y_tr = df.loc[tr, 'target'].values
            X_va = scaler.transform(df.loc[va, selected].values)
            y_va = df.loc[va, 'target'].values
            X_te = scaler.transform(df.loc[te, selected].values)
            y_te = df.loc[te, 'target'].values

            # Label lifetime per row (core.features writes it next to 'target').
            # Frames built by an older path have no such column: fall back to 1.0,
            # which makes the uniqueness weights all-ones, i.e. today's behaviour.
            if 'label_span' in df.columns:
                span_tr = df.loc[tr, 'label_span'].values.astype('float64')
                span_va = df.loc[va, 'label_span'].values.astype('float64')
                span_te = df.loc[te, 'label_span'].values.astype('float64')
            else:
                span_tr = np.ones(len(X_tr), dtype='float64')
                span_va = np.ones(len(X_va), dtype='float64')
                span_te = np.ones(len(X_te), dtype='float64')
            span_all = np.concatenate([span_tr, span_va, span_te])

            X_all_seq = np.vstack([X_tr, X_va, X_te])
            y_all_seq = np.concatenate([y_tr, y_va, y_te])
            X_seq, y_seq = build_sequences(X_all_seq, y_all_seq, lookback)

            seq_tr_end = max(0, len(X_tr) - lookback)
            seq_va_end = seq_tr_end + len(X_va)
            seq_te_end = seq_va_end + len(X_te)

            # Magnitude targets for multi-task LSTM
            y_next_all = np.concatenate([
                df.loc[tr, 'next_ret'].values,
                df.loc[va, 'next_ret'].values,
                df.loc[te, 'next_ret'].values,
            ])
            _, y_mag_all_seq = build_sequences(X_all_seq, y_next_all, lookback)

            # Same alignment rule as y_mag: build_sequences returns one row per
            # source row from index `lookback` onward, so the span array lines up
            # with X_seq without any extra offset arithmetic.
            _, span_all_seq = build_sequences(X_all_seq, span_all, lookback)

            precomputed.append({
                'scaler': scaler,
                'X_train': X_tr, 'y_train': y_tr,
                'X_val': X_va, 'y_val': y_va,
                'X_test': X_te, 'y_test': y_te,
                'X_seq_train': X_seq[:seq_tr_end], 'y_seq_train': y_seq[:seq_tr_end],
                'X_seq_val': X_seq[seq_tr_end:seq_va_end], 'y_seq_val': y_seq[seq_tr_end:seq_va_end],
                'X_seq_test': X_seq[seq_va_end:seq_te_end], 'y_seq_test': y_seq[seq_va_end:seq_te_end],
                'tr': tr, 'va': va, 'te': te,
                'y_mag_seq_train': y_mag_all_seq[:seq_tr_end],
                'y_mag_seq_val':   y_mag_all_seq[seq_tr_end:seq_va_end],
                'span_train': span_tr,
                'span_seq_train': span_all_seq[:seq_tr_end],
            })

        fold_metrics = []
        best_fold = None
        best_fold_score = -1e9

        # Right-size the nets to this asset's data ONCE (from the largest fold),
        # so the architecture is constant across folds and warm-start can reuse
        # weights. Flag off means empty kwargs, so builders keep their flat defaults.
        _max_seq = max((len(p['X_seq_train']) for p in precomputed), default=0)
        if _ADAPTIVE_NETS and _max_seq > 0:
            _u1 = adaptive_units(_max_seq, lo=32, hi=_NET_CAP, divisor=16)
            # No recurrent_dropout: it forces Keras off the fused LSTM kernel and
            # is ~1.4x slower on CPU. L2 + the data-adaptive (smaller) size carry
            # the regularization instead.
            _lstm_kw = {"units1": _u1, "units2": max(16, _u1 // 2),
                            "head_dim": max(16, _u1 // 2), "l2_reg": 1e-5}
            _tf_kw = {"num_heads": 2,
                          "ff_dim": adaptive_units(_max_seq, lo=32, hi=96, divisor=24),
                          "dropout": 0.15}
            _tcn_kw = {"n_filters": adaptive_units(_max_seq, lo=24, hi=64, divisor=24),
                           "dropout": 0.20}
        else:
            _lstm_kw, _tf_kw, _tcn_kw = {}, {}, {}
        _warm = {}  # per-asset weight carry across folds (warm-start)

        for k, fold_data in enumerate(precomputed, 1):
            if _stop_requested:
                _safe_print(f"  [STOP] {asset:<12} interrupted on fold {k}/{len(splits)}")
                break

            X_train = fold_data['X_train']; y_train = fold_data['y_train']
            X_val = fold_data['X_val'];     y_val = fold_data['y_val']
            X_test = fold_data['X_test'];   y_test = fold_data['y_test']
            X_seq_train = fold_data['X_seq_train']; y_seq_train = fold_data['y_seq_train']
            X_seq_val = fold_data['X_seq_val'];     y_seq_val = fold_data['y_seq_val']
            X_seq_test = fold_data['X_seq_test'];   y_seq_test = fold_data['y_seq_test']
            va = fold_data['va']; te = fold_data['te']
            scaler = fold_data['scaler']
            span_train = fold_data['span_train']
            span_seq_train = fold_data['span_seq_train']

            # --- CatBoost (CPU, half cores) in a background thread ---
            cb_result = {}

            # Overlapping labels inflate CatBoost's effective sample count exactly
            # as they do the nets'. Off by default: no flag means _cb_w is None and
            # the fit call is the original one.
            _cb_w = None
            if net_hygiene.cb_uniqueness_on():
                _cb_w = net_hygiene.uniqueness_weights_spans(span_train)

            def _train_catboost(_X_train=X_train, _y_train=y_train,
                                _X_val=X_val, _y_val=y_val,
                                _X_test=X_test, _y_test=y_test,
                                _opt=opt, _cb_w=_cb_w, _fold=k):
                _cb_iters, _cb_depth, _cb_lr = cb_params_for(_opt)
                _cb_kwargs = {
                    "iterations": _cb_iters,
                    "depth": _cb_depth,
                    "learning_rate": _cb_lr,
                    "verbose": 0,
                    "task_type": _CB_TASK_TYPE,
                    "thread_count": _CB_THREADS,
                    "early_stopping_rounds": 50,
                    "random_seed": net_hygiene.asset_seed(asset, _fold),
                }
                if _CB_TASK_TYPE == 'GPU':
                    _cb_kwargs['devices'] = '0'
                cb = CatBoostClassifier(**_cb_kwargs)
                if _CB_TASK_TYPE == 'GPU':
                    # 4GB VRAM: only one champion fit on the card at a time.
                    with _cb_gpu_lock:
                        cb.fit(_X_train, _y_train, sample_weight=_cb_w,
                               eval_set=(_X_val, _y_val))
                else:
                    cb.fit(_X_train, _y_train, sample_weight=_cb_w,
                           eval_set=(_X_val, _y_val))
                cb_result['cb'] = cb
                cb_result['cb_val'] = cb.predict_proba(_X_val)[:, 1]
                cb_result['cb_test'] = cb.predict_proba(_X_test)[:, 1]
                cb_result['cb_acc'] = float(((cb.predict_proba(_X_test)[:, 1] >= 0.5).astype(int) == _y_test).mean())

            cb_thread = threading.Thread(target=_train_catboost)
            cb_thread.start()

            # --- LSTM (GPU: build + fit + predict under gpu_lock, one at a time) ---
            BATCH = 256  # default batch size; works well on 4GB+ VRAM GPUs with fp16
            y_mag_train = np.clip(fold_data['y_mag_seq_train'] / 0.05, -1.0, 1.0).astype('float32')
            y_mag_val_d  = np.clip(fold_data['y_mag_seq_val']   / 0.05, -1.0, 1.0).astype('float32')

            # GPU models use ALL training data - noise filter discards ~70% of samples,
            # leaving 150 samples - batch shrinks to 64-75 - GPU busy 5ms/step, idle 50ms - 0% util.
            # LSTM/TF/TCN have Dropout(0.15-0.20) which handles noise natively.
            # CatBoost uses X_train (flat, non-sequential) - unaffected by this change.
            _batch = min(BATCH, max(64, len(X_seq_train) // 4))

            if _screen_only():
                lstm_val_prob = np.full(len(X_seq_val), 0.5)
                lstm_test_prob = np.full(len(X_seq_test), 0.5)
                tf_val_prob = np.full(len(X_seq_val), 0.5)
                tf_test_prob = np.full(len(X_seq_test), 0.5)
                tcn_val_prob = np.full(len(X_seq_val), 0.5)
                tcn_test_prob = np.full(len(X_seq_test), 0.5)
                lstm = tf_enc = tcn_model = None
                lstm_acc = tf_acc = tcn_acc = 0.5
            else:
                # Net hygiene: uniqueness sample-weights (Lopez de Prado).  Off by default;
                # set GTRADE_NET_UNIQUENESS=1 to enable.  When unset, _uniq_w is None and
                # every dataset construction below falls through to the else-branch which is
                # byte-identical to the original code.
                _uniq_w = None
                if net_hygiene.uniqueness_on():
                    # Weights come from the REAL per-sample label lifetime carried in
                    # 'label_span', not from a scalar horizon. A scalar horizon makes
                    # concurrency constant in the interior, and the mean-1.0
                    # normalization then erases it, so the old form was a no-op.
                    _uniq_w = net_hygiene.uniqueness_weights_spans(
                        span_seq_train
                    ).astype("float32")

                # Net hygiene: seed-averaging closure.  When GTRADE_NET_SEEDS is
                # unset (default), net_seeds()==1 and this runs once as member 0.
                # Every run is seeded, single-member included - see _seeded_build.
                def _fit_all_nets(multi_seed=False, member=0):
                    _seed = net_hygiene.asset_seed(asset, k, member)
                    if k == 1:
                        _placed = tf.constant(1.0).device
                        try:
                            _mem = tf.config.experimental.get_memory_info('GPU:0')
                            _vram = f"  VRAM={_mem['current']//1024//1024}MB"
                        except Exception:
                            _vram = ""
                        _safe_print(
                            f"  [Device] {asset:<10} - {_placed}"
                            f"  train={len(X_seq_train)} seq  batch={_batch}{_vram}"
                        )
                    # -- Multi-task LSTM --------------------------------------------
                    lstm_mt = _seeded_build(_seed, lambda: build_lstm_multitask(
                        (lookback, _net_feat_dim),
                        n_train_samples=len(X_seq_train),
                        **_lstm_kw))
                    if not multi_seed:
                        _lstm_loaded = _ws_load(lstm_mt, 'lstm', _warm)
                    if _uniq_w is not None:
                        # A single sample_weight array applies to all outputs. A dict
                        # sample_weight (even keyed by output name) is rejected by this
                        # Keras/tf.data version with KeyError, so weight both heads by
                        # uniqueness (harmless for the auxiliary magnitude task).
                        train_ds = tf.data.Dataset.from_tensor_slices((
                            X_seq_train.astype('float32'),
                            {'direction': y_seq_train.astype('float32'),
                             'magnitude': y_mag_train},
                            _uniq_w,
                        )).shuffle(len(X_seq_train), seed=_seed).batch(_batch).prefetch(tf.data.AUTOTUNE)
                    else:
                        train_ds = tf.data.Dataset.from_tensor_slices((
                            X_seq_train.astype('float32'),
                            {'direction': y_seq_train.astype('float32'),
                             'magnitude': y_mag_train}
                        )).shuffle(len(X_seq_train), seed=_seed).batch(_batch).prefetch(tf.data.AUTOTUNE)
                    val_ds = tf.data.Dataset.from_tensor_slices((
                        X_seq_val.astype('float32'),
                        {'direction': y_seq_val.astype('float32'),
                         'magnitude': y_mag_val_d}
                    )).batch(BATCH).prefetch(tf.data.AUTOTUNE)
                    # mode='min' is required on Keras 3 / TF 2.20+: it cannot infer
                    # the direction for a multi-output loss name like
                    # 'val_direction_loss' and raises without an explicit mode.
                    es_lstm = EarlyStopping(monitor='val_direction_loss', patience=10,
                                            mode='min', restore_best_weights=True)
                    _lstm_cb = EpochStateCallback(asset, k, _EP_LSTM,
                                                 label="LSTM", val_metric="val_direction_loss")
                    lstm_mt.fit(train_ds, validation_data=val_ds, epochs=_EP_LSTM,
                                callbacks=[es_lstm, _lstm_cb], verbose=0)
                    if not multi_seed:
                        _ws_save(lstm_mt, 'lstm', _warm)
                    lstm_test_prob = lstm_mt.predict(
                        X_seq_test.astype('float32'), batch_size=BATCH, verbose=0)[0].flatten()
                    lstm_val_prob  = lstm_mt.predict(
                        X_seq_val.astype('float32'),  batch_size=BATCH, verbose=0)[0].flatten()
                    # Extract direction-only model - compatible with predict.py / backtest.py
                    lstm = Model(inputs=lstm_mt.input,
                                 outputs=lstm_mt.get_layer('direction').output)
                    del lstm_mt  # Python obj freed; shared layers still in lstm - OK

                    # -- Transformer encoder ------------------------------------------
                    tf_enc = _seeded_build(_seed, lambda: build_transformer_encoder(
                        (lookback, _net_feat_dim),
                        n_train_samples=len(X_seq_train),
                        **_tf_kw))
                    if not multi_seed:
                        _tf_loaded = _ws_load(tf_enc, 'tf', _warm)
                    if _uniq_w is not None:
                        train_ds_tf = tf.data.Dataset.from_tensor_slices(
                            (X_seq_train.astype('float32'),
                             y_seq_train.astype('float32'),
                             _uniq_w)
                        ).shuffle(len(X_seq_train), seed=_seed).batch(_batch).prefetch(tf.data.AUTOTUNE)
                    else:
                        train_ds_tf = tf.data.Dataset.from_tensor_slices(
                            (X_seq_train.astype('float32'), y_seq_train.astype('float32'))
                        ).shuffle(len(X_seq_train), seed=_seed).batch(_batch).prefetch(tf.data.AUTOTUNE)
                    val_ds_tf = tf.data.Dataset.from_tensor_slices(
                        (X_seq_val.astype('float32'), y_seq_val.astype('float32'))
                    ).batch(BATCH).prefetch(tf.data.AUTOTUNE)
                    es_tf = EarlyStopping(monitor='val_loss', patience=8,
                                          mode='min', restore_best_weights=True)
                    _tf_cb = EpochStateCallback(asset, k, _EP_TF,
                                               label="TF", val_metric="val_loss")
                    tf_enc.fit(train_ds_tf, validation_data=val_ds_tf, epochs=_EP_TF,
                               callbacks=[es_tf, _tf_cb], verbose=0)
                    if not multi_seed:
                        _ws_save(tf_enc, 'tf', _warm)
                    tf_test_prob = tf_enc.predict(
                        X_seq_test.astype('float32'), batch_size=BATCH, verbose=0).flatten()
                    tf_val_prob  = tf_enc.predict(
                        X_seq_val.astype('float32'),  batch_size=BATCH, verbose=0).flatten()

                    # -- TCN (4th ensemble member) ------------------------------------
                    tcn_model = _seeded_build(_seed, lambda: build_tcn(
                        (lookback, _net_feat_dim),
                        n_train_samples=len(X_seq_train),
                        **_tcn_kw))
                    if not multi_seed:
                        _tcn_loaded = _ws_load(tcn_model, 'tcn', _warm)
                    if _uniq_w is not None:
                        train_ds_tcn = tf.data.Dataset.from_tensor_slices(
                            (X_seq_train.astype('float32'),
                             y_seq_train.astype('float32'),
                             _uniq_w)
                        ).shuffle(len(X_seq_train), seed=_seed).batch(_batch).prefetch(tf.data.AUTOTUNE)
                    else:
                        train_ds_tcn = tf.data.Dataset.from_tensor_slices(
                            (X_seq_train.astype('float32'), y_seq_train.astype('float32'))
                        ).shuffle(len(X_seq_train), seed=_seed).batch(_batch).prefetch(tf.data.AUTOTUNE)
                    val_ds_tcn = tf.data.Dataset.from_tensor_slices(
                        (X_seq_val.astype('float32'), y_seq_val.astype('float32'))
                    ).batch(BATCH).prefetch(tf.data.AUTOTUNE)
                    es_tcn = EarlyStopping(monitor='val_loss', patience=7,
                                           mode='min', restore_best_weights=True)
                    _tcn_cb = EpochStateCallback(asset, k, _EP_TCN,
                                                 label="TCN", val_metric="val_loss")
                    tcn_model.fit(train_ds_tcn, validation_data=val_ds_tcn, epochs=_EP_TCN,
                                  callbacks=[es_tcn, _tcn_cb], verbose=0)
                    if not multi_seed:
                        _ws_save(tcn_model, 'tcn', _warm)
                    tcn_test_prob = tcn_model.predict(
                        X_seq_test.astype('float32'), batch_size=BATCH, verbose=0).flatten()
                    tcn_val_prob = tcn_model.predict(
                        X_seq_val.astype('float32'), batch_size=BATCH, verbose=0).flatten()
                    return {
                        "lstm_test": lstm_test_prob, "lstm_val": lstm_val_prob,
                        "tf_test":   tf_test_prob,   "tf_val":   tf_val_prob,
                        "tcn_test":  tcn_test_prob,  "tcn_val":  tcn_val_prob,
                        "lstm": lstm, "tf_enc": tf_enc, "tcn_model": tcn_model,
                    }

                with _gpu_lock:
                    _dev = '/GPU:0' if _HAS_GPU else '/CPU:0'
                    with tf.device(_dev):
                        n_seeds = net_hygiene.net_seeds()
                        # multi_seed also gates warm-start, so it must stay
                        # False in the single-member default.
                        runs = [_fit_all_nets(multi_seed=n_seeds > 1, member=_s)
                                for _s in range(n_seeds)]
                    if len(runs) == 1:
                        r0 = runs[0]
                        lstm_test_prob, lstm_val_prob = r0["lstm_test"], r0["lstm_val"]
                        tf_test_prob, tf_val_prob = r0["tf_test"], r0["tf_val"]
                        tcn_test_prob, tcn_val_prob = r0["tcn_test"], r0["tcn_val"]
                    else:
                        lstm_test_prob = net_hygiene.average_probs([r["lstm_test"] for r in runs])
                        lstm_val_prob  = net_hygiene.average_probs([r["lstm_val"]  for r in runs])
                        tf_test_prob   = net_hygiene.average_probs([r["tf_test"]   for r in runs])
                        tf_val_prob    = net_hygiene.average_probs([r["tf_val"]    for r in runs])
                        tcn_test_prob  = net_hygiene.average_probs([r["tcn_test"]  for r in runs])
                        tcn_val_prob   = net_hygiene.average_probs([r["tcn_val"]   for r in runs])
                    lstm      = runs[-1]["lstm"]
                    tf_enc    = runs[-1]["tf_enc"]
                    tcn_model = runs[-1]["tcn_model"]
                # Transformer and TCN train, feed the stacker and are saved as
                # champions, and until now nothing measured them: cb_acc and
                # lstm_acc were the only two accuracies in this file, so the
                # quality report showed two of the four ensemble members and
                # LSTM_Acc read as "the state of the neural half" when it is one
                # net of three. No new arrays and no new randomness: the same
                # comparison the line above already does.
                lstm_acc = float(((lstm_test_prob >= 0.5).astype(int) == y_seq_test).mean())
                tf_acc = float(((tf_test_prob >= 0.5).astype(int) == y_seq_test).mean())
                tcn_acc = float(((tcn_test_prob >= 0.5).astype(int) == y_seq_test).mean())

            # Wait for CatBoost
            cb_thread.join()
            cb = cb_result['cb']
            cb_val = cb_result['cb_val']
            cb_test = cb_result['cb_test']
            cb_acc = cb_result['cb_acc']

            # align arrays
            val_close = df.loc[va, 'close'].values
            val_sma200 = df.loc[va, 'sma_200'].values
            val_taleb = df.loc[va, 'taleb_risk'].values
            val_ret = df.loc[va, 'next_ret'].values
            val_trend = df.loc[va, 'trend_strength'].values
            cb_val_aligned = cb_val

            test_close = df.loc[te, 'close'].values
            test_sma200 = df.loc[te, 'sma_200'].values
            test_taleb = df.loc[te, 'taleb_risk'].values
            test_ret = df.loc[te, 'next_ret'].values
            test_trend = df.loc[te, 'trend_strength'].values
            test_har = df.loc[te, 'har_range'].values if 'har_range' in df.columns else None
            test_med = df.loc[te, 'tr_rel_med60'].values if 'tr_rel_med60' in df.columns else None
            cb_test_aligned = cb_test

            n_val = min(len(cb_val_aligned), len(lstm_val_prob), len(val_trend), len(val_close), len(val_sma200), len(val_taleb), len(val_ret))
            cb_val_aligned = cb_val_aligned[:n_val]
            lstm_val_prob = lstm_val_prob[:n_val]
            val_trend = val_trend[:n_val]
            val_close = val_close[:n_val]
            val_sma200 = val_sma200[:n_val]
            val_taleb = val_taleb[:n_val]
            val_ret = val_ret[:n_val]

            n_test = min(len(cb_test_aligned), len(lstm_test_prob), len(test_trend), len(test_close), len(test_sma200), len(test_taleb), len(test_ret))
            cb_test_aligned = cb_test_aligned[:n_test]
            lstm_test_prob = lstm_test_prob[:n_test]
            test_trend = test_trend[:n_test]
            test_close = test_close[:n_test]
            test_sma200 = test_sma200[:n_test]
            test_taleb = test_taleb[:n_test]
            test_ret = test_ret[:n_test]
            # HAR's forecast over the asset's usual day, per test bar (Dir_Edge_Vol,
            # Vol_Edge). NaN where the usual day is not known yet.
            test_vol_ratio = None
            if test_har is not None and test_med is not None:
                with np.errstate(divide='ignore', invalid='ignore'):
                    test_vol_ratio = np.where(test_med[:n_test] > 0,
                                              test_har[:n_test] / test_med[:n_test], np.nan)

            # -- Adversarial validation: detect distribution shift ------
            adv_weight = adversarial_fold_weight(X_train, X_test)

            # -- Align all 4 model probs ---------------------------------
            val_target_aligned = df.loc[va, 'target'].values[:n_val]
            tf_val_al   = tf_val_prob[:n_val]
            tf_test_al  = tf_test_prob[:n_test]
            tcn_val_al  = tcn_val_prob[:n_val]
            tcn_test_al = tcn_test_prob[:n_test]

            # Net hygiene: per-net calibration + abstention (off by default). When
            # GTRADE_NET_CALIBRATE is set, calibrate each NET's probs (not CatBoost)
            # on validation and abstain near 0.5, so the meta-learner sees honest,
            # decisive net inputs. When unset, lstm_val_cal/lstm_test_cal are the raw
            # slices and tf/tcn stay unchanged (byte-identical to before).
            if net_hygiene.calibrate_nets_on():
                _cal_eps = net_hygiene.abstain_eps()
                lstm_val_cal, lstm_test_cal = net_hygiene.calibrate_and_abstain(
                    lstm_val_prob[:n_val], val_target_aligned, lstm_test_prob[:n_test], _cal_eps)
                tf_val_al, tf_test_al = net_hygiene.calibrate_and_abstain(
                    tf_val_al, val_target_aligned, tf_test_al, _cal_eps)
                tcn_val_al, tcn_test_al = net_hygiene.calibrate_and_abstain(
                    tcn_val_al, val_target_aligned, tcn_test_al, _cal_eps)
            else:
                lstm_val_cal, lstm_test_cal = lstm_val_prob[:n_val], lstm_test_prob[:n_test]

            # -- Member quality on the RAW probabilities ------------------
            # The Score is a backtest of discrete BUY/SELL/HOLD signals taken
            # from a fold that had to clear a trade-count threshold, so a 1e-4
            # probability drift moves it by whole points (measured 2026-08-14:
            # same seed, same config, 0.45 to 1.52 Score apart on GPU). AUC is a
            # rank statistic: at this n a 1e-4 drift reorders almost no pairs,
            # and one reordered pair is worth ~1e-5 of AUC. This is the read-out
            # a neural A/B can actually be run on.
            test_target_aligned = df.loc[te, 'target'].values[:n_test]
            cb_auc = _safe_auc(test_target_aligned, cb_test_aligned)
            net_auc = _mean_auc(test_target_aligned,
                                [lstm_test_cal, tf_test_al, tcn_test_al])

            # -- Combine the members (core.ensemble.combine_fold) ----------
            # "fixed" (default) fits nothing: the per-fold stacker fitted on
            # the validation slice lost 1.1 pts of accuracy to the fixed mix
            # on 20 assets / 150 folds (2026-09-28). GTRADE_COMBINER=stack
            # brings the stacker back.
            try:
                val_prob, test_prob, meta_clf = combine_fold(
                    _combiner(),
                    [cb_val_aligned, lstm_val_cal, tf_val_al, tcn_val_al],
                    val_trend, val_target_aligned,
                    [cb_test_aligned[:n_test], lstm_test_cal, tf_test_al, tcn_test_al],
                    test_trend)
            except Exception:
                # Fallback: equal-weight average. Use the calibrated LSTM arrays
                # (lstm_*_cal) so this stays consistent with tf/tcn when calibration
                # is on; when off they are the raw slices, so this is byte-identical.
                meta_clf = None
                val_prob = 0.25 * (cb_val_aligned + lstm_val_cal
                                   + tf_val_al + tcn_val_al)
                test_prob = 0.25 * (cb_test_aligned[:n_test]
                                    + lstm_test_cal
                                    + tf_test_al + tcn_test_al)

            # The ensemble's own rank quality. `ens_auc - cb_auc` is the honest
            # replacement for neural_lift: the same question - what do the nets
            # ADD - asked on a rank statistic instead of a backtest Score, so it
            # survives the discrete amplifier that made neural_lift unreadable
            # here (measured 2026-08-14). It also stays meaningful if the nets
            # are ever given a target other than direction, where net_auc
            # against the direction label stops measuring anything.
            ens_auc = _safe_auc(test_target_aligned, test_prob)
            # The same ensemble read as ACCURACY rather than rank. Every _Acc
            # column in the quality report is the CHAMPION fold's, i.e. an argmax
            # over folds, so the project had no fold-averaged accuracy at all -
            # only fold-averaged AUCs. This is the per-fold number _fold_mean can
            # average into one, and the column an accuracy basis is keyed on.
            ens_acc = _safe_acc(test_target_aligned, test_prob)
            from core.features import label_footprint as _footprint
            base_acc = _baseline_acc(
                y_train, test_target_aligned,
                df['target'].shift(1).loc[te].values[:n_test], _footprint())

            # threshold tuning on validation (top-3 averaging for stability)
            comm = FOREX_COMMISSION if asset in FOREX else COMMISSION
            slip = FOREX_SLIPPAGE if asset in FOREX else SLIPPAGE
            _regime_mode = (os.getenv("GTRADE_REGIME_MODE") or "both").strip() or "both"
            _min_trades = 5 if objective_v2_on() else 10
            all_configs = []
            for b in profile['thr_buy_grid']:
                for s in profile['thr_sell_grid']:
                    if s >= b:
                        continue
                    sig = make_signals(val_prob, b, s, band_for(profile))
                    sig = apply_regime_filter(sig, val_close, val_sma200, val_taleb, profile['regime_risk_cap'], mode=_regime_mode)
                    p, t, w, mdd, sh = evaluate_signals(sig, val_ret, comm, slip)
                    score = score_strategy(p, mdd, w, t, sharpe=sh, min_trades=_min_trades)
                    all_configs.append((b, s, p, t, w, mdd, score))

            # Average top-3 thresholds for stability (reduces overfitting)
            top3 = sorted(all_configs, key=lambda x: x[6], reverse=True)[:3]
            buy_thr = float(np.mean([c[0] for c in top3]))
            sell_thr = float(np.mean([c[1] for c in top3]))
            buy_thr, sell_thr = apply_thr_margin(buy_thr, sell_thr)
            val_profit = top3[0][2]
            top3[0][3]
            top3[0][4]
            val_mdd = top3[0][5]

            sig_test = make_signals(test_prob, buy_thr, sell_thr, band_for(profile))
            sig_test = apply_regime_filter(sig_test, test_close, test_sma200, test_taleb, profile['regime_risk_cap'], mode=_regime_mode)
            test_profit, test_trades, test_win, test_mdd, _test_sh = \
                evaluate_signals(sig_test, test_ret, comm, slip)
            test_score = score_strategy(test_profit, test_mdd, test_win, test_trades,
                                        sharpe=_test_sh, min_trades=_min_trades)
            # dual emission: the v2 yardstick is always recorded so A/B arms
            # (selection under v1 vs v2) can be compared on one scale
            _p2, _t2, _w2, _mdd2, _sh2 = evaluate_signals_v2(sig_test, test_ret, comm, slip)
            test_score_v2 = score_strategy(_p2, _mdd2, _w2, _t2, sharpe=_sh2, min_trades=5)

            # Penalize distribution-shifted folds, leaving the sentinel intact.
            test_score_weighted = weighted_score(test_score, adv_weight)

            fold_info = {
                'fold': k,
                # The fold's own trade returns, kept so the asset's folds can be
                # POOLED instead of summarised one by one. Cheap (about 80
                # floats a fold) and it is the input the Trade_T column needs.
                'trade_returns': trade_returns(sig_test, test_ret, comm, slip),
                # The last bar this fold trained on. Without it nothing can say
                # which of a champion's history it had already seen, and every
                # offline accuracy is quietly in-sample.
                'train_end': _fold_train_end(df, fold_data.get('tr')),
                'features': selected,
                'cb_acc': cb_acc,
                'lstm_acc': lstm_acc,
                'tf_acc': tf_acc,
                'tcn_acc': tcn_acc,
                'cb_auc': cb_auc,
                'net_auc': net_auc,
                'ens_auc': ens_auc,
                'ens_acc': ens_acc,
                'base_acc': base_acc,
                **_dir_fold_keys(test_prob, test_ret, val_ret, vol_ratio=test_vol_ratio),
                **(_vol_fold_keys(test_prob, df.loc[te, 'target'].values[:n_test],
                                  test_vol_ratio)
                   if os.getenv("GTRADE_LABEL_MODE") == "big_move"
                   and test_vol_ratio is not None else {}),
                'buy_thr': buy_thr,
                'sell_thr': sell_thr,
                'val_profit': val_profit,
                'val_mdd': val_mdd,
                'test_profit': test_profit,
                'test_score_v2': test_score_v2,
                'test_mdd': test_mdd,
                'test_trades': int(test_trades),
                'test_winrate': test_win,
                'score': test_score_weighted,
                'adv_weight': adv_weight,
                'models': {'cb': cb, 'lstm': lstm, 'tf_enc': tf_enc,
                           'tcn': tcn_model, 'meta': meta_clf, 'scaler': scaler},
                'ensemble_mode': ('stacking' if meta_clf is not None
                                  else 'fixed' if _combiner() == 'fixed' else 'avg'),
                # Kept for probability calibration at champion-save time.
                'val_prob': np.asarray(val_prob, dtype=float),
                'val_target': np.asarray(val_target_aligned, dtype=int),
            }
            # GTRADE_FOLD_DUMP=<dir>: the arrays this fold was SCORED from, so
            # the same trained model can be re-scored under a different
            # measurement without training it again. That is the only honest way
            # to compare scoring pipelines - a second training moves the model as
            # well as the yardstick, and a re-seed alone moves a per-asset Score
            # by about 2.9 on this box.
            _dump_dir = (os.getenv("GTRADE_FOLD_DUMP") or "").strip()
            if _dump_dir:
                try:
                    os.makedirs(_dump_dir, exist_ok=True)
                    np.savez(os.path.join(
                        _dump_dir, "%s_f%d_s%d.npz" % (table, k, net_hygiene.seed_base())),
                        test_prob=np.asarray(test_prob, dtype=float),
                        test_ret=np.asarray(test_ret, dtype=float),
                        test_close=np.asarray(test_close, dtype=float),
                        test_sma200=np.asarray(test_sma200, dtype=float),
                        test_taleb=np.asarray(test_taleb, dtype=float),
                        buy_thr=float(buy_thr), sell_thr=float(sell_thr),
                        band=float(band_for(profile)),
                        regime_cap=float(profile['regime_risk_cap']),
                        regime_mode=str(_regime_mode), comm=float(comm),
                        slip=float(slip), adv_weight=float(adv_weight),
                        min_trades=int(_min_trades),
                        score=float(test_score_weighted),
                        # The stacker's own inputs and targets, so another way of
                        # combining the SAME members can be scored without training.
                        cb_val=np.asarray(cb_val_aligned, dtype=float),
                        cb_test=np.asarray(cb_test_aligned[:n_test], dtype=float),
                        lstm_val=np.asarray(lstm_val_cal, dtype=float),
                        lstm_test=np.asarray(lstm_test_cal, dtype=float),
                        tf_val=np.asarray(tf_val_al, dtype=float),
                        tf_test=np.asarray(tf_test_al, dtype=float),
                        tcn_val=np.asarray(tcn_val_al, dtype=float),
                        tcn_test=np.asarray(tcn_test_al, dtype=float),
                        val_trend=np.asarray(val_trend, dtype=float),
                        test_trend=np.asarray(test_trend, dtype=float),
                        val_target=np.asarray(val_target_aligned, dtype=float),
                        test_target=np.asarray(test_target_aligned, dtype=float),
                        cb_acc=float(cb_acc), ens_acc=float(ens_acc or 0))
                except Exception as _exc:
                    logger.warning("fold dump failed for %s fold %d: %s", asset, k, _exc)

            fold_metrics.append(fold_info)

            # -- EAGER MEMORY MANAGEMENT -------------------------------------
            # Keep Keras models ONLY for the running-best fold (by weighted score).
            # All other folds: strip lstm/tf_enc/tcn immediately to prevent VRAM accumulation.
            # Root cause of OOM crash: 60 folds x 4 workers x 3 models = hundreds of objects.
            # The LAST fold's models are kept too: choose_champion_fold promotes
            # it when no fold is admitted under force-promote, and a freed fold
            # cannot be saved. One extra set of three nets per asset.
            is_last = k == len(precomputed)
            if test_score_weighted > best_fold_score:
                # This fold is new best - free previous best's Keras models
                if best_fold is not None:
                    _free_keras_from_fold(best_fold)
                best_fold_score = test_score_weighted
                best_fold = fold_info          # keep this fold's models intact
            elif not is_last:
                # Not best - free Keras models immediately
                _free_keras_from_fold(fold_info)

        # --- Post-processing ---
        # Positional trade counts (objective v2) run about half the per-bar
        # counts, so the fold-admission and TRUSTED floors scale down with the
        # flag - otherwise v2 would spuriously drop folds/assets and bias any
        # objective A/B toward HOLD.
        _fold_floor, _trusted_floor = (5, 10) if objective_v2_on() else (10, 20)
        _champ_basis = champion_basis()
        best_fold, valid_folds = choose_champion_fold(fold_metrics, _fold_floor,
                                                      _FORCE_PROMOTE, _champ_basis)
        if best_fold is None:
            _safe_print(f"  [WARN] {asset:<12} no fold could be measured")
            return None

        if valid_folds:
            # Only folds that actually traded can say anything about profit. On
            # the accuracy basis most admitted folds trade little or not at all,
            # and counting their zero profit as "not positive" printed the
            # instability warning for nearly every asset.
            _traded = [f for f in valid_folds if f['test_trades'] > 0]
            if _traded:
                pos_ratio = sum(1 for f in _traded if f['test_profit'] > 0) / len(_traded)
                if pos_ratio < 0.45:
                    _safe_print(f"  [WARN] {asset:<12} unstable folds (pos_ratio={pos_ratio:.2f})")
            # The median travels on, into the registry and the quality row;
            # best_fold is a copy, so the fold's own score stays in fold_metrics
            # for Fold_Scores and the experiments journal.
            #
            # Sentinels are excluded from it. Under the accuracy basis a fold is
            # admitted without clearing the trade floor, so UNRELIABLE_SCORE can
            # now reach this list, and a median taken over it would be the same
            # missing-data-as-a-number that weighted_score exists to stop. With
            # every admitted fold unscorable the champion keeps its own sentinel,
            # which is the honest reading: no trustworthy Score here.
            _real = [f['score'] for f in valid_folds if f['score'] > UNRELIABLE_SCORE]
            if _real:
                best_fold['score'] = float(np.median(_real))
            _profits = [f['test_profit'] for f in _traded] if _traded else []
            if _profits:
                best_fold['test_profit'] = float(np.median(_profits))
        else:
            _safe_print(f"  [WARN] {asset:<12} nothing admitted - latest fold "
                        f"force-promoted, Score unreliable")

        # Save models
        cb_out = os.path.join(MODEL_DIR, f"{table}_cb.cbm")
        lstm_out = os.path.join(MODEL_DIR, f"{table}_lstm.keras")

        if _champ_basis == "acc":
            # Champion-challenger on the quantity the champion was chosen by.
            # Leaving this on Score would have refused a MORE accurate model for
            # backtesting worse, which is the whole reason the basis moved.
            #
            # A previous entry with no recorded accuracy promotes unconditionally:
            # every champion stored before 2026-09-12 was selected by Score, so
            # there is no accuracy of its to compare against, and pretending one
            # exists would freeze the old selection in place forever.
            _prev_acc, _this_acc, _note = _champion_accs(
                prev_registry_entry, best_fold, _label_sig())
            if _note:
                _safe_print(f"  [champion] {asset:<12} {_note}")
            promote = (_FORCE_PROMOTE
                       or prev_registry_entry is None
                       or _prev_acc is None
                       or (_this_acc is not None
                           and _this_acc > _prev_acc
                           + _env_float("GTRADE_CHAMPION_ACC_MARGIN", 0.005)))
        else:
            promote = (_FORCE_PROMOTE
                       or prev_registry_entry is None
                       or best_fold['score'] > (prev_registry_entry.get('score', -1e9) + 0.2))

        # If final best_fold differs from running best (edge case: adv_weight divergence),
        # its Keras models may have already been freed - fall back to FROZEN_CHAMPION.
        _bm = best_fold.get('models', {})
        if not _bm.get('lstm') or not _bm.get('tf_enc') or not _bm.get('tcn'):
            promote = False  # models unavailable - keep existing champion

        registry_update = None
        policy_status = "SCREEN_SKIPPED"
        if not _screen_only():
            if promote:
                best_fold['models']['cb'].save_model(cb_out)
                with _gpu_lock, tf.device('/CPU:0'):
                    best_fold['models']['lstm'].save(lstm_out)
                tf_out = os.path.join(MODEL_DIR, f"{table}_transformer.keras")
                with _gpu_lock, tf.device('/CPU:0'):
                    best_fold['models']['tf_enc'].save(tf_out)
                tcn_out = os.path.join(MODEL_DIR, f"{table}_tcn.keras")
                with _gpu_lock, tf.device('/CPU:0'):
                    best_fold['models']['tcn'].save(tcn_out)
                meta_out = os.path.join(MODEL_DIR, f"{table}_meta.pkl")
                if best_fold['models']['meta'] is not None:
                    joblib.dump(best_fold['models']['meta'], meta_out)
                # Persist the train-fold scaler so inference reuses identical stats
                # (prevents train/serve skew) and an isotonic calibrator fitted on the
                # champion fold's validation probabilities.
                save_scaler(best_fold['models']['scaler'], MODEL_DIR, table)
                _calib = fit_calibrator(best_fold.get('val_prob'), best_fold.get('val_target'))
                save_calibrator(_calib, MODEL_DIR, table)
                # Meta-sizing: optionally train + persist a per-asset model
                # (P(CB correct)). Env-gated (GTRADE_META_SIZING); default off = skipped.
                # Never allowed to break champion training.
                if meta_sizer.meta_enabled() != "off" and meta_sizer.train_and_save(asset, df):
                    logger.info("[meta] saved sizing model for %s", asset)
                registry_update = {
                    'score': best_fold['score'],
                    # The champion's own fold accuracy. Without it the next run
                    # has nothing to run champion-challenger against on the
                    # accuracy basis, and every retrain would promote blindly.
                    'ens_acc': best_fold.get('ens_acc'),
                    # The same fold on the next bar's direction: what the next
                    # run's champion-challenger compares across a label change.
                    'dir_acc': best_fold.get('dir_acc'),
                    'champion_basis': _champ_basis,
                    'label_sig': _label_sig(),
                    # How predict must combine the members: the calibrator and
                    # the BUY/SELL thresholds below were fitted on this mix.
                    'combiner': 'fixed' if best_fold.get('ensemble_mode') == 'fixed' else 'stack',
                    'updated_at': datetime.now().isoformat(),
                    'buy_thr': best_fold['buy_thr'],
                    'sell_thr': best_fold['sell_thr'],
                    'features': best_fold['features'],
                    'profile': get_profile(asset),
                    'lookback': lookback,
                    'train_end': best_fold.get('train_end'),
                    'ensemble_mode': best_fold.get('ensemble_mode', 'stacking'),
                    'policy': 'champion'
                }
                policy_status = "PROMOTED"
            else:
                ch_dir = os.path.join(EXPERIMENTS_DIR, "challengers")
                os.makedirs(ch_dir, exist_ok=True)
                _ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                best_fold['models']['cb'].save_model(os.path.join(ch_dir, f"{table}_cb_{_ts}.cbm"))
                with _gpu_lock, tf.device('/CPU:0'):
                    best_fold['models']['lstm'].save(os.path.join(ch_dir, f"{table}_lstm_{_ts}.keras"))
                with _gpu_lock, tf.device('/CPU:0'):
                    best_fold['models']['tf_enc'].save(os.path.join(ch_dir, f"{table}_transformer_{_ts}.keras"))
                with _gpu_lock, tf.device('/CPU:0'):
                    best_fold['models']['tcn'].save(os.path.join(ch_dir, f"{table}_tcn_{_ts}.keras"))
                if best_fold['models']['meta'] is not None:
                    joblib.dump(best_fold['models']['meta'], os.path.join(ch_dir, f"{table}_meta_{_ts}.pkl"))
                registry_update = None
                policy_status = "FROZEN_CHAMPION"

        # A champion is TRUSTED if its trading Score is positive with sufficient trades and >= 50% accuracy,
        # or if it demonstrates high legacy score (> 1.5).
        is_trusted = (
            (best_fold['score'] > 0.0 and best_fold['test_trades'] >= _fold_floor and best_fold.get('ens_acc', 0) >= 0.50)
            or (best_fold['score'] > 1.5 and best_fold['test_trades'] >= _trusted_floor)
        )
        status = "TRUSTED" if is_trusted else "UNSTABLE"
        # Averaged over EVERY fold, not the champion one. Under the `score`
        # basis the champion is an argmax and inherits the Score's instability;
        # under `acc` it is simply the latest fold, so these still answer a
        # different question than its own numbers do.
        _net_auc = _fold_mean(fold_metrics, 'net_auc')
        _cb_auc = _fold_mean(fold_metrics, 'cb_auc')
        _ens_auc = _fold_mean(fold_metrics, 'ens_auc')
        # Accuracy averaged over EVERY fold, beside the champion-fold ones below.
        # CB_Acc and the three member _Acc columns are best_fold's, so they are a
        # selected maximum reported as an estimate - measured 2026-09-12, the
        # top quartile by CB_Acc averages 0.6356 offline and 0.4820 live. These
        # two carry no argmax. CB_Acc_Mean sits next to CB_Acc on purpose: the
        # gap between them IS the selection, readable per asset without a rerun.
        _ens_acc = _fold_mean(fold_metrics, 'ens_acc')
        _cb_acc_mean = _fold_mean(fold_metrics, 'cb_acc')
        quality_row = {
            'Asset': asset,
            'CB_Acc': float(best_fold['cb_acc']),
            'LSTM_Acc': float(best_fold['lstm_acc']),
            'TF_Acc': float(best_fold['tf_acc']),
            'TCN_Acc': float(best_fold['tcn_acc']),
            'Ens_Acc': None if _ens_acc is None else float(_ens_acc),
            # The no-model barrier on the same folds and label (_baseline_acc).
            'Base_Acc': _fold_mean(fold_metrics, 'base_acc'),
            # The shared yardstick (_dir_metrics): the next bar's direction, and
            # the edge over the validation majority, all days and noise days out.
            'Dir_Acc': _fold_mean(fold_metrics, 'dir_acc'),
            'Dir_Base': _fold_mean(fold_metrics, 'dir_base'),
            'Dir_Edge': _fold_mean(fold_metrics, 'dir_edge'),
            'Dir_Edge_Clean': _fold_mean(fold_metrics, 'dir_edge_clean'),
            # The same edge on the days HAR expected a bigger than usual move.
            'Dir_Edge_Vol': _fold_mean(fold_metrics, 'dir_edge_vol'),
            'Dir_N_Vol': int(sum(f.get('dir_n_vol') or 0 for f in fold_metrics)),
            # big_move runs only: the volatility model against HAR.
            'Vol_AUC': _fold_mean(fold_metrics, 'vol_auc'),
            'Har_AUC': _fold_mean(fold_metrics, 'har_auc'),
            'Vol_Edge': _fold_mean(fold_metrics, 'vol_edge'),
            'Dir_N': int(sum(f.get('dir_n') or 0 for f in fold_metrics)),
            'Dir_N_Clean': int(sum(f.get('dir_n_clean') or 0 for f in fold_metrics)),
            'CB_Acc_Mean': None if _cb_acc_mean is None else float(_cb_acc_mean),
            'Net_AUC': None if _net_auc is None else float(_net_auc),
            'CB_AUC': None if _cb_auc is None else float(_cb_auc),
            'Ens_AUC': None if _ens_auc is None else float(_ens_auc),
            'Score': float(best_fold['score']),
            # Every fold's score, not only the champion's. Score is an argmax
            # over folds, so its noise cannot be measured from the row itself,
            # and an A/B verdict is read off exactly this row: without the folds
            # the only way to ask how noisy an arm is was a separate experiments
            # log the A/B never writes. Measured 2026-08-21 over 92 historical
            # runs / 1506 paired assets: most of the retraining noise is COMMON
            # to all folds (2.55 across retrainings vs 1.22 expected from fold
            # sampling), so averaging folds does NOT rescue the Score - which is
            # why this is a column to measure with, not a new basis.
            'Fold_Scores': [float(x['score']) for x in fold_metrics
                            if isinstance(x.get('score'), (int, float))],
            # The same trades the Score is built from, pooled over folds and
            # read as a t statistic instead of a median of composites. Measured
            # 2026-09-03: over four seeds on ASML the composite moved 42% and
            # this moved 11.5%; on a quiet asset the two are the same, because
            # there is nothing there to stabilise. None when too few trades -
            # a missing measurement, not a zero.
            'Trade_T': pooled_t([f.get('trade_returns') for f in valid_folds],
                                 min_trades=_fold_floor),
            'Score_v2': float(best_fold.get('test_score_v2', 0.0)),
            'Profit': float(best_fold['test_profit']),
            'Trades': int(best_fold['test_trades']),
            'Status': status,
            'Policy': policy_status,
            'Mode': 'TRADEABLE_ROBUST'
        }

        exp_row = {
            'asset': asset,
            'time': datetime.now().isoformat(),
            'policy': policy_status,
            'best_score': best_fold['score'],
            'folds': [
                {
                    'fold': x['fold'],
                    'cb_acc': x['cb_acc'],
                    'lstm_acc': x['lstm_acc'],
                    # Continuous, unlike the accuracies: a rerun that flips no
                    # prediction past 0.5 leaves every accuracy identical and
                    # still moved the probabilities, and that is exactly the
                    # difference the fold scores amplify. Without it a fold that
                    # is merely COARSELY reproducible reads as bit-identical.
                    'net_auc': x.get('net_auc'),
                    'buy_thr': x['buy_thr'],
                    'sell_thr': x['sell_thr'],
                    'test_profit': x['test_profit'],
                    'test_mdd': x['test_mdd'],
                    'test_trades': x['test_trades'],
                    'score': x['score']
                } for x in fold_metrics
            ]
        }

        tuned_threshold = {
            'buy': float(best_fold['buy_thr']),
            'sell': float(best_fold['sell_thr']),
            'no_trade_band': float(get_profile(asset)['no_trade_band'])
        }

        return {
            'asset': asset,
            'quality_row': quality_row,
            'exp_row': exp_row,
            'tuned_threshold': tuned_threshold,
            'registry_update': registry_update,
        }

    except Exception as e:
        _safe_print(f"  [ ERR] {asset:<12} {e}")
        return None


def train_system():
    signal.signal(signal.SIGINT, _signal_handler)

    ensure_dirs()
    registry = load_registry()

    # Asset selection: by default everything; in RETRAIN_FROZEN mode only assets
    # that lack a saved scaler (i.e. never promoted under the new pipeline).
    asset_list = list(FULL_ASSET_MAP.keys())
    if _ONLY_FROZEN:
        asset_list = [a for a in asset_list
                      if not os.path.exists(scaler_path(MODEL_DIR, _asset_table(a)))]
        if not asset_list:
            print("\n  RETRAIN FROZEN: every asset already has a saved scaler - nothing to do.\n")
            return
    # Subset filter for A/B validation: GTRADE_ASSETS=AAPL,SP500,BTC trains only
    # those (comma-separated keys, case-insensitive). Empty means all.
    _subset = [a.strip().upper() for a in (os.getenv("GTRADE_ASSETS") or "").split(",") if a.strip()]
    if _subset:
        asset_list = [a for a in asset_list if a.upper() in _subset]
        if not asset_list:
            print(f"\n  GTRADE_ASSETS={_subset} matched no assets - nothing to do.\n")
            return

    W = 72
    _dev_label = f"GPU: {gpus[0].name}" if _HAS_GPU else "CPU only"
    total_assets = len(asset_list)
    print()
    print("=" * W)
    print("  ATRATUS TRAINER  |  Ensemble (CB+LSTM+TF+TCN)")
    print(f"  {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
    _nets_label = ("adaptive" + (" + warm-start" if _NET_WARMSTART else "")) if _ADAPTIVE_NETS else "flat (default)"
    print(f"  Device : {_dev_label}  |  CatBoost: {_CB_TASK_TYPE}  |  Nets: {_nets_label}")
    print(f"  Workers: {_N_WORKERS} parallel  |  GPU slots: {_GPU_SLOTS}  |  CB threads: {_CB_THREADS}  |  Assets: {total_assets}")
    if _ONLY_FROZEN:
        print(f"  Mode   : RETRAIN FROZEN (only assets without a saved scaler, force-promote) | {total_assets} selected")
    elif _FORCE_PROMOTE:
        print("  Mode   : FORCE-PROMOTE (accept new champions regardless of score)")
    print("  Ctrl+C = safe stop (saves results)")
    print("=" * W)

    # -- GPU DIAGNOSTICS ------------------------------------------------------
    if _HAS_GPU:
        print()
        print("  GPU DIAGNOSTICS")
        print("  " + "-" * 50)

        # 1. Logical devices
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"  Logical GPUs visible to TF : {len(logical_gpus)}")

        # 2. Default tensor placement
        default_dev = tf.constant(1.0).device
        print(f"  Default tensor device      : {default_dev}")

        # 3. Mixed precision policy
        policy = tf.keras.mixed_precision.global_policy()
        print(f"  Precision policy           : {policy.name}  "
              f"(compute={policy.compute_dtype}, var={policy.variable_dtype})")

        # 4. Quick GPU benchmark - 1024x1024 fp16 matmul
        try:
            import time as _btime
            with tf.device('/GPU:0'):
                _w = tf.cast(tf.random.normal((1024, 1024)), tf.float16)
                _ = tf.matmul(_w, _w).numpy()          # warmup
                _t0 = _btime.perf_counter()
                for _ in range(10):
                    tf.matmul(_w, _w).numpy()
                _dt_ms = (_btime.perf_counter() - _t0) / 10 * 1000
            _verdict = "GPU ACTIVE" if _dt_ms < 5.0 else "SLOW - may be CPU !"
            print(f"  fp16 matmul 1024x1024 x10 : {_dt_ms:.2f} ms/call  - {_verdict}")
        except Exception as _be:
            print(f"  Benchmark error            : {_be}")

        # 5. VRAM pool status
        try:
            _mem = tf.config.experimental.get_memory_info('GPU:0')
            print(f"  VRAM current / peak        : "
                  f"{_mem['current']//1024//1024} MB  /  {_mem['peak']//1024//1024} MB")
        except Exception:
            pass

        # 6. nvidia-smi snapshot (if available)
        try:
            import subprocess as _sp
            _smi = _sp.run(
                ["nvidia-smi",
                 ("--query-gpu=name,driver_version,temperature.gpu,"
                  "utilization.gpu,utilization.memory,memory.used,memory.free"),
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if _smi.returncode == 0:
                _fields = [v.strip() for v in _smi.stdout.strip().split(",")]
                _labels = ["Name", "Driver", "TempC", "GPU%", "Mem%", "UsedMB", "FreeMB"]
                for _lbl, _val in zip(_labels, _fields):
                    print(f"  {_lbl:<28}: {_val}")
        except Exception:
            pass

        print("  " + "-" * 50)
    print(flush=True)
    sys.stdout.flush()

    tuned_thresholds = {}
    # What THIS run promoted, kept apart from the registry it started from. Only
    # these entries are written back: the rest of `registry` is a snapshot taken
    # at startup, and writing that whole snapshot would undo a champion another
    # chunk process promoted while this one was training.
    registry_updates = {}
    quality_rows = []
    exp_rows = []
    completed_assets = 0
    _results_lock = threading.Lock()

    candidate_features = active_candidate_features()

    # --- LIVE PROGRESS BAR (direct \r for Tkinter launcher) ---
    t_train = time.time()
    ok_count = 0
    skip_count = 0
    _bar_stop = threading.Event()

    def _make_bar(done, total, elapsed, postfix=""):
        pct = int(done / total * 30) if total else 0
        bar = '#' * pct + '-' * (30 - pct)
        if 0 < done < total:
            eta = elapsed / done * (total - done)
            time_str = f"{elapsed:.0f}s<{eta:.0f}s"
        else:
            time_str = f"{elapsed:.0f}s"
        return f"  [{bar}] {done}/{total}  {time_str}  {postfix}"

    def _bar_width():
        """Room for exactly one line, so \\r rewrites it instead of adding one."""
        return max(40, shutil.get_terminal_size((100, 24)).columns - 1)

    def _bar_visible():
        # GTRADE_NO_TICKER is for a parent that draws its own status line: the
        # chunked runner starts two of these processes on one inherited console,
        # so without it they and the parent all rewrite the same row.
        if (os.getenv("GTRADE_NO_TICKER") or "").strip() in ("1", "true", "True"):
            return False
        try:
            return sys.stdout.isatty()
        except Exception:
            return False

    def _write_bar(line):
        # One line has to STAY one line. The ticker fires every second and the
        # postfix runs past 150 chars, so on a narrower console the terminal
        # wrapped it and \r returned only to the start of the LAST visual row:
        # every tick left its predecessor behind and the log grew a row a
        # second, hours of them in one training run. Truncated to the window,
        # it overwrites itself; padded, a shorter line leaves no tail behind.
        #
        # Off entirely when stdout is not a terminal (pipe, GUI, log file):
        # there \r is not a carriage return at all, so the bar was pure noise,
        # and the per-asset _write_result lines already carry the progress.
        if not _bar_visible():
            return
        w = _bar_width()
        sys.stdout.write("\r" + line[:w].ljust(w))
        sys.stdout.flush()

    def _write_result(msg):
        if _bar_visible():
            sys.stdout.write("\r" + " " * _bar_width() + "\r")
            sys.stdout.flush()
        print(msg, flush=True)

    # nvidia-smi stats cached every 3 sec (subprocess in background thread)
    _smi_cache = {
        "gpu_pct": "?", "mem_pct": "?",
        "mem_used": "?", "mem_free": "?", "mem_total": "?",
        "temp": "?", "pwr": "?", "pwr_limit": "?",
        "fan": "?", "clk_gpu": "?", "clk_mem": "?", "procs": "?",
        "ts": 0.0,
    }

    def _refresh_smi():
        import subprocess as _sp
        try:
            _r = _sp.run(
                ["nvidia-smi",
                 ("--query-gpu="
                  "utilization.gpu,utilization.memory,"
                  "memory.used,memory.free,memory.total,"
                  "temperature.gpu,power.draw,power.limit,"
                  "fan.speed,clocks.gr,clocks.mem"),
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=4, check=False,
            )
            if _r.returncode == 0:
                p = [v.strip() for v in _r.stdout.strip().split(",")]
                def _g(i): return p[i] if i < len(p) else "?"
                _smi_cache["gpu_pct"]   = _g(0)
                _smi_cache["mem_pct"]   = _g(1)
                _smi_cache["mem_used"]  = _g(2)
                _smi_cache["mem_free"]  = _g(3)
                _smi_cache["mem_total"] = _g(4)
                _smi_cache["temp"]      = _g(5)
                _smi_cache["pwr"]       = _g(6).split(".")[0]
                _smi_cache["pwr_limit"] = _g(7).split(".")[0]
                _smi_cache["fan"]       = _g(8)
                _smi_cache["clk_gpu"]   = _g(9)
                _smi_cache["clk_mem"]   = _g(10)
            # How many processes actually hold GPU memory. The one number that
            # says the card is being used at all: this trainer configures the
            # GPU or falls back to the CPU on its own, printing that decision in
            # a line at startup which scrolls away within minutes, and a run
            # that shows 0 here is that fallback or a neighbour that died.
            _p = _sp.run(["nvidia-smi", "--query-compute-apps=pid",
                          "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=4, check=False)
            if _p.returncode == 0:
                _smi_cache["procs"] = str(len(
                    [ln for ln in _p.stdout.splitlines() if ln.strip()]))
        except Exception:
            pass
        _smi_cache["ts"] = time.time()

    # Prime the cache before first tick
    _refresh_smi()

    def _ticker():
        """Redraws the progress bar once a second."""
        # Nothing to draw into a pipe, and the tick is not free: it spawns an
        # nvidia-smi every 3 seconds, and every run the agent starts is piped.
        # The thread is still created so the join below stays unconditional.
        if not _bar_visible():
            return
        while not _bar_stop.wait(1.0):
            elapsed = time.time() - t_train
            with _state_lock:
                s = dict(_progress_state)

            # -- Training state -----------------------------------------------
            model_line = f"{s['label']}  ep {s['epoch']}  loss={s['loss']:.4f}" if s['total_ep'] > 0 else "preparing..."

            # -- GPU stats (nvidia-smi, refreshed every 3 sec) ----------------
            if _HAS_GPU:
                if time.time() - _smi_cache["ts"] >= 3.0:
                    threading.Thread(target=_refresh_smi, daemon=True).start()

                # TF allocator VRAM (precise, every tick)
                try:
                    _m = tf.config.experimental.get_memory_info('GPU:0')
                    tf_vram = f"{_m['current']//1024//1024}MB"
                except Exception:
                    tf_vram = "?MB"

                c = _smi_cache
                gpu_line = (
                    f"GPU {c['gpu_pct']}% | "
                    f"MEM {c['mem_pct']}% {c['mem_used']}/{c['mem_total']}MB "
                    f"(TF={tf_vram}) | "
                    f"{c['procs']}proc | "
                    f"TEMP {c['temp']}C | "
                    f"PWR {c['pwr']}/{c['pwr_limit']}W | "
                    f"FAN {c['fan']}% | "
                    f"CLK {c['clk_gpu']}MHz/{c['clk_mem']}MHz"
                )
            else:
                gpu_line = "CPU only"

            postfix = f"{model_line}  |  {gpu_line}"
            with _print_lock:
                _write_bar(_make_bar(completed_assets, total_assets, elapsed, postfix))

    _ticker_thread = threading.Thread(target=_ticker, daemon=True)
    _ticker_thread.start()

    from core import ar_progress as _prog
    _prog.unit_begin(list(asset_list), _N_WORKERS)
    _prog.start_heartbeat("unit")

    # --- N ASSETS SIMULTANEOUSLY ---
    with ThreadPoolExecutor(max_workers=_N_WORKERS) as executor:
        futures = {}
        for asset in asset_list:
            if _stop_requested:
                break
            future = executor.submit(
                _train_one_asset, asset, candidate_features, registry.get(asset)
            )
            futures[future] = asset

        for future in as_completed(futures):
            asset = futures[future]
            completed_assets += 1
            _prog.unit_asset_done(asset)
            try:
                result = future.result()
                if result is not None:
                    with _results_lock:
                        quality_rows.append(result['quality_row'])
                        exp_rows.append(result['exp_row'])
                        # The threshold follows the CHAMPION, so it moves only
                        # when the champion does. registry_update is non-None on
                        # exactly the promoted assets. Recording it for every
                        # asset that trained served a kept champion with the
                        # challenger's buy/sell levels, which is a live-signal
                        # change nobody decided - and it bites hardest right
                        # after a genome adoption, when most assets keep their
                        # champion and every challenger is a different model.
                        if result['registry_update']:
                            registry[asset] = result['registry_update']
                            registry_updates[asset] = result['registry_update']
                            tuned_thresholds[asset] = result['tuned_threshold']
                            # Written NOW, next to the model files this asset just
                            # wrote, not in a single save at the end of the run.
                            # The champion files land per asset while the registry
                            # used to land once, so any interruption left assets
                            # whose .cbm on disk was newer than the entry that
                            # describes it - and serving then hands a 10-feature
                            # pool to a 12-feature model and drops the asset with
                            # "Feature 10 is present in model but not in pool".
                            # Ten assets were in that state on 2026-08-18. A
                            # merged write costs one lock per promotion and makes
                            # a kill at any instant leave the two agreeing.
                            _merged_map_write(REGISTRY_PATH,
                                              {asset: result['registry_update']})
                            _merged_map_write(THRESHOLDS_PATH,
                                              {asset: result['tuned_threshold']})
                    ok_count += 1
                    score = result['quality_row'].get('Score', 0)
                    policy = result['quality_row'].get('Policy', '')
                    with _print_lock:
                        _write_result(f"  [{completed_assets:>3}/{total_assets}]  {asset:<12} score={score:+.2f}  {policy}")
                else:
                    skip_count += 1
                    with _print_lock:
                        _write_result(f"  [{completed_assets:>3}/{total_assets}]  {asset:<12} SKIP")
            except Exception as e:
                skip_count += 1
                err_short = str(e).split('\n')[0][:60]
                with _print_lock:
                    _write_result(f"  [{completed_assets:>3}/{total_assets}]  {asset:<12} ERR: {err_short}")

    _prog.unit_end()
    _prog.stop_heartbeat()

    _bar_stop.set()
    _ticker_thread.join(timeout=2)
    sys.stdout.write("\r" + " " * 100 + "\r")
    sys.stdout.flush()

    elapsed_train = time.time() - t_train
    print()
    print(f"  Trained {ok_count} assets, skipped {skip_count} in {elapsed_train:.0f}s")
    print()

    # --- SAVE RESULTS ---
    print(f"\n  Saving results ({completed_assets}/{total_assets} assets)...")
    if quality_rows:
        rep_df = pd.DataFrame(quality_rows)
        # Serialized through pandas, not json.dump(quality_rows): the rows carry
        # numpy scalars and NaN, which pandas renders and the stdlib encoder
        # either refuses or writes as invalid JSON.
        _merged_rows_write(os.path.join(MODEL_DIR, 'quality_report.json'),
                           json.loads(rep_df.to_json(orient='records')))
        rep_sorted = rep_df.sort_values(by='Score', ascending=False)
        W2 = 72
        print()
        print("=" * W2)
        print("  QUALITY REPORT")
        print("=" * W2)
        # Print top assets
        # All four members, not two. Net_AUC rides along because it is what the
        # research campaign is actually judged on and it was visible only inside
        # the agent. The two kinds read differently: the accuracies are the
        # CHAMPION fold's, Net_AUC is averaged over every fold (see _fold_mean),
        # so a wide gap between them is the champion's argmax noise rather than
        # a disagreement between the members.
        _print_quality_table(rep_sorted)
        print("=" * W2)

    # Both are already on disk, written per asset as each champion was promoted.
    # Repeated here so a run that ends normally still ends with one consistent
    # write, and so nothing depends on the incremental path having happened.
    _merged_map_write(THRESHOLDS_PATH, tuned_thresholds)

    save_registry(registry_updates)

    if exp_rows:
        # A cosmetic log must never crash the end of a run: the isolated model dirs
        # auto_research spins up can lack the experiments subdir at this point
        # (FileNotFoundError observed 2026-07-13 during a re-gate).
        try:
            os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            with open(os.path.join(EXPERIMENTS_DIR, f'experiment_{stamp}.json'), 'w', encoding='utf-8') as f:
                json.dump(exp_rows, f, ensure_ascii=False, indent=2)
        except OSError as e:
            print(f"  WARNING: experiment log not written: {e}")

    # elapsed = time.time() - _t_start  # removed: _t_start not defined
    print()
    print("=" * 72)
    print("  DONE")
    print(f"  Trained : {completed_assets}/{total_assets} assets")
    print("  Saved   : thresholds + champion registry")
    if _stop_requested:
        print("  Stopped : Ctrl+C (results saved)")
    print("=" * 72)
    print()

    if trained_nothing(total_assets, ok_count, _stop_requested):
        print("  ERROR: every one of the %d assets failed or was skipped, so "
              "nothing was trained and there is no quality report to compare. "
              "See the [ERR] lines above." % total_assets)
        print()
        sys.exit(1)


if __name__ == "__main__":
    train_system()
