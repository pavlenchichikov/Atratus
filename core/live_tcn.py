"""Compact causal dilated `1D-TCN` sequence head (`core/live_tcn.py`).

Trains on PyTorch CUDA/CPU lazily (only during `fit_live_tcn_model`) and exports
UTF-8-safe `.npz` weights for zero-PyTorch, pure-NumPy vectorized serving
(`NumpyCausalLiveTCN`) at `< 2 ms` per 220-asset batch.

Input tensor shape: `(N, 8, 32)` float32, direction-oriented and volatility-scaled:
  0: signed 1m log-return / sigma_1m
  1: bar range / (close * sigma_1m)
  2: signed Close Location Value (CLV)
  3: signed 1m OFI (taker-buy flow or bar-body fallback)
  4: centered log relative volume
  5: signed VWAP z-discount
  6: signed rejection-wick balance
  7: linear sequence position clock [0..1]
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

import numpy as np

TCN_CHANNELS = 8
TCN_SEQ_LEN = 32
TCN_HIDDEN = 24
TCN_DILATIONS = (1, 2, 4)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE_TCN_PATH = os.path.join(BASE_DIR, "models", "rl", "live_exec_tcn.npz")

_TCN_CACHE: dict[str, object] = {"sig": None, "model": None}


def _causal_conv1d_np(X: np.ndarray, W: np.ndarray, b: np.ndarray, dilation: int = 1) -> np.ndarray:
    """Exact causal 1D convolution `(N, C_in, L) * (C_out, C_in, K) -> (N, C_out, L)` via BLAS matmul."""
    n, c_in, length = X.shape
    c_out, _ci, k_sz = W.shape
    if k_sz == 1:
        # (C_out, C_in) @ (N, C_in, L) -> (N, C_out, L) without einsum_path overhead
        w0 = W[:, :, 0]
        if n == 1:
            return (w0 @ X[0])[None, :, :] + b[None, :, None]
        return np.matmul(w0, X) + b[None, :, None]
    pad = (k_sz - 1) * int(dilation)
    X_pad = np.zeros((n, c_in, length + pad), dtype=np.float32)
    X_pad[:, :, pad:] = X
    out = np.broadcast_to(b[None, :, None], (n, c_out, length)).astype(np.float32, copy=True)
    if n == 1:
        xp0 = X_pad[0]
        o0 = out[0]
        for k in range(k_sz):
            start = k * int(dilation)
            o0 += W[:, :, k] @ xp0[:, start : start + length]
        return out
    for k in range(k_sz):
        start = k * int(dilation)
        out += np.matmul(W[:, :, k], X_pad[:, :, start : start + length])
    return out


class NumpyCausalLiveTCN:
    """Zero-PyTorch pure-NumPy inference runtime for the 3-block causal `1D-TCN`."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.dilations = tuple(int(d) for d in self.w.get("dilations", np.array(TCN_DILATIONS)))

    @classmethod
    def load(cls, path: str = LIVE_TCN_PATH) -> NumpyCausalLiveTCN:
        # Open via Python file object so non-ASCII Windows paths work reliably.
        with open(path, "rb") as fh:
            data = np.load(fh, allow_pickle=False)
            weights = {k: np.array(data[k], dtype=np.float32) for k in data.files}
        return cls(weights)

    def predict_proba(self, X_seq: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X_seq, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if X.ndim == 2:
            X = X[None, :, :]
        h = np.maximum(0.0, _causal_conv1d_np(X, self.w["in_w"], self.w["in_b"], dilation=1))
        for idx, dil in enumerate(self.dilations):
            res = h
            z = np.maximum(0.0, _causal_conv1d_np(h, self.w[f"b{idx}_c1_w"], self.w[f"b{idx}_c1_b"], dilation=dil))
            z = _causal_conv1d_np(z, self.w[f"b{idx}_c2_w"], self.w[f"b{idx}_c2_b"], dilation=1)
            h = np.maximum(0.0, res + z)
        feat = np.concatenate([h[:, :, -1], np.mean(h, axis=2)], axis=1)
        logits = feat @ self.w["head_w"] + self.w["head_b"]
        logits = np.clip(logits.ravel(), -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float64)


def load_tcn_numpy(path: str = LIVE_TCN_PATH) -> NumpyCausalLiveTCN | None:
    """Return mtime-cached `NumpyCausalLiveTCN`, or None if weights file is absent."""
    if not os.path.exists(path):
        return None
    sig = (path, os.path.getmtime(path))
    if _TCN_CACHE["sig"] == sig and _TCN_CACHE["model"] is not None:
        return _TCN_CACHE["model"]  # type: ignore[return-value]
    try:
        mod = NumpyCausalLiveTCN.load(path)
        _TCN_CACHE["sig"] = sig
        _TCN_CACHE["model"] = mod
        return mod
    except Exception:
        return None


def _build_single_window_channels(
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    vol: np.ndarray,
    bvol: np.ndarray,
    vwap: np.ndarray,
    vwap_std: np.ndarray,
    side: int,
) -> np.ndarray:
    """Convert aligned 1D arrays of length `TCN_SEQ_LEN` into `(8, 32)` float32 tensor."""
    q = 1.0 if int(side) >= 0 else -1.0
    length = len(cl)
    prev_cl = np.r_[cl[0], cl[:-1]]
    rets = np.log(np.maximum(cl, 1e-12) / np.maximum(prev_cl, 1e-12))
    sig = max(float(np.std(rets[1:])) if length > 2 else 0.001, 0.00025)
    rng = np.maximum(hi - lo, 1e-12)
    clv = (2.0 * cl - hi - lo) / rng
    pa_flow = np.clip((cl - op) / rng, -1.0, 1.0)
    ofi = np.where((vol > 0.0) & (bvol >= 0.0), (2.0 * bvol - vol) / np.maximum(vol, 1e-12), pa_flow)
    mean_v = float(np.mean(vol))
    rel_v = np.log1p(np.maximum(vol, 0.0) / max(mean_v, 1e-9)) - 0.7 if mean_v > 0.0 else np.zeros(length)
    vz = -q * (cl - vwap) / np.maximum(vwap_std, np.maximum(cl, 1e-12) * 0.0006)
    lower_wick = np.maximum(0.0, np.minimum(op, cl) - lo)
    upper_wick = np.maximum(0.0, hi - np.maximum(op, cl))
    wick_bal = (lower_wick - upper_wick) / rng
    clock = np.linspace(0.0, 1.0, length, dtype=np.float32)

    out = np.empty((TCN_CHANNELS, length), dtype=np.float32)
    out[0] = np.clip(q * rets / sig, -5.0, 5.0)
    out[1] = np.clip(rng / (np.maximum(cl, 1e-12) * sig), 0.0, 6.0)
    out[2] = np.clip(q * clv, -1.0, 1.0)
    out[3] = np.clip(q * ofi, -1.0, 1.0)
    out[4] = np.clip(rel_v, -2.0, 3.5)
    out[5] = np.clip(vz, -4.0, 4.0)
    out[6] = np.clip(q * wick_bal, -1.0, 1.0)
    out[7] = clock
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_tcn_sequence(bars_1m: list[dict], side: int) -> np.ndarray | None:
    """Build `(8, 32)` float32 causal sequence from trailing 1m bar dicts."""
    if not bars_1m or len(bars_1m) < 20:
        return None
    tail = bars_1m[-TCN_SEQ_LEN:]
    if len(tail) < TCN_SEQ_LEN:
        pad_n = TCN_SEQ_LEN - len(tail)
        tail = [tail[0]] * pad_n + list(tail)

    cl = np.array([max(1e-12, float(b["close"])) for b in tail], dtype=np.float64)
    op = np.array([float(b.get("open") or b["close"]) for b in tail], dtype=np.float64)
    hi = np.array([float(b.get("high") or b["close"]) for b in tail], dtype=np.float64)
    lo = np.array([float(b.get("low") or b["close"]) for b in tail], dtype=np.float64)
    vol = np.array([max(0.0, float(b.get("volume") or 0.0)) for b in tail], dtype=np.float64)
    bvol = np.array([float(b["buy_volume"]) if b.get("buy_volume") is not None else -1.0 for b in tail], dtype=np.float64)

    tp = (hi + lo + cl) / 3.0
    cv = np.cumsum(vol)
    cpv = np.cumsum(tp * vol)
    cp2v = np.cumsum((tp * tp) * vol)
    cnt = np.arange(1, len(tail) + 1, dtype=np.float64)
    tw = np.cumsum(tp) / cnt
    tvar = np.maximum(0.0, np.cumsum(tp * tp) / cnt - tw * tw)
    vw = np.where(cv > 0.0, cpv / np.maximum(cv, 1e-12), tw)
    var_v = np.maximum(0.0, np.where(cv > 0.0, cp2v / np.maximum(cv, 1e-12) - vw * vw, tvar))
    vw_std = np.maximum(np.sqrt(var_v), cl * 0.0012)
    return _build_single_window_channels(op, hi, lo, cl, vol, bvol, vw, vw_std, side)


def extract_tcn_sequences_from_arrays(
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    vol: np.ndarray,
    bvol: np.ndarray,
    vwap_arr: np.ndarray,
    vwap_std: np.ndarray,
    indices: list[int] | np.ndarray,
    sides: list[int] | np.ndarray,
) -> np.ndarray:
    """Batch-extract `(N, 8, 32)` causal windows ending inclusively at each `idx`."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    s_arr = np.asarray(sides, dtype=np.int64)
    n = len(idx_arr)
    out = np.zeros((n, TCN_CHANNELS, TCN_SEQ_LEN), dtype=np.float32)
    if n == 0:
        return out
    for k in range(n):
        i = int(idx_arr[k])
        s0 = max(0, i - TCN_SEQ_LEN + 1)
        s1 = i + 1
        seg_len = s1 - s0
        if seg_len < TCN_SEQ_LEN:
            pad = TCN_SEQ_LEN - seg_len
            op_w = np.r_[np.full(pad, op[s0]), op[s0:s1]]
            hi_w = np.r_[np.full(pad, hi[s0]), hi[s0:s1]]
            lo_w = np.r_[np.full(pad, lo[s0]), lo[s0:s1]]
            cl_w = np.r_[np.full(pad, cl[s0]), cl[s0:s1]]
            vl_w = np.r_[np.full(pad, vol[s0]), vol[s0:s1]]
            bv_w = np.r_[np.full(pad, bvol[s0]), bvol[s0:s1]]
            vw_w = np.r_[np.full(pad, vwap_arr[s0]), vwap_arr[s0:s1]]
            vs_w = np.r_[np.full(pad, vwap_std[s0]), vwap_std[s0:s1]]
        else:
            op_w = op[s0:s1]
            hi_w = hi[s0:s1]
            lo_w = lo[s0:s1]
            cl_w = cl[s0:s1]
            vl_w = vol[s0:s1]
            bv_w = bvol[s0:s1]
            vw_w = vwap_arr[s0:s1]
            vs_w = vwap_std[s0:s1]
        out[k] = _build_single_window_channels(op_w, hi_w, lo_w, cl_w, vl_w, bv_w, vw_w, vs_w, int(s_arr[k]))
    return out


def score_tcn_batch(X_seq: np.ndarray, path: str = LIVE_TCN_PATH) -> np.ndarray | None:
    mod = load_tcn_numpy(path)
    if mod is None or X_seq is None or len(X_seq) == 0:
        return None
    try:
        return mod.predict_proba(X_seq)
    except Exception:
        return None


def score_tcn_bars(bars_1m: list[dict], side: int, path: str = LIVE_TCN_PATH) -> float | None:
    mod = load_tcn_numpy(path)
    if mod is None:
        return None
    seq = extract_tcn_sequence(bars_1m, side)
    if seq is None:
        return None
    try:
        return float(mod.predict_proba(seq[None, :, :])[0])
    except Exception:
        return None


def _build_torch_tcn_cls():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class CausalLiveTCN(nn.Module):
        def __init__(
            self,
            in_ch: int = TCN_CHANNELS,
            hidden: int = TCN_HIDDEN,
            dilations: tuple[int, ...] = TCN_DILATIONS,
        ) -> None:
            super().__init__()
            self.dilations = dilations
            self.in_proj = nn.Conv1d(in_ch, hidden, kernel_size=1)
            self.c1 = nn.ModuleList([nn.Conv1d(hidden, hidden, kernel_size=3, dilation=d) for d in dilations])
            self.c2 = nn.ModuleList([nn.Conv1d(hidden, hidden, kernel_size=1) for _ in dilations])
            self.drop = nn.Dropout(0.12)
            self.head = nn.Linear(hidden * 2, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.in_proj(x))
            for conv1, conv2, dil in zip(self.c1, self.c2, self.dilations):
                pad = 2 * dil
                z = F.relu(conv1(F.pad(h, (pad, 0))))
                z = self.drop(z)
                z = conv2(z)
                h = F.relu(h + z)
            feat = torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1)
            return self.head(feat).squeeze(-1)

    return CausalLiveTCN


def export_tcn_npz(model, path: str) -> None:
    """Export PyTorch `CausalLiveTCN` state dict to UTF-8-path-safe `.npz` archive."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    arrays: dict[str, np.ndarray] = {
        "dilations": np.array(model.dilations, dtype=np.int32),
        "in_w": sd["in_proj.weight"],
        "in_b": sd["in_proj.bias"],
        "head_w": sd["head.weight"].T,
        "head_b": sd["head.bias"],
    }
    for idx in range(len(model.dilations)):
        arrays[f"b{idx}_c1_w"] = sd[f"c1.{idx}.weight"]
        arrays[f"b{idx}_c1_b"] = sd[f"c1.{idx}.bias"]
        arrays[f"b{idx}_c2_w"] = sd[f"c2.{idx}.weight"]
        arrays[f"b{idx}_c2_b"] = sd[f"c2.{idx}.bias"]

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)
    if _TCN_CACHE.get("sig") is not None and _TCN_CACHE["sig"][0] == path:  # type: ignore[index]
        _TCN_CACHE["sig"] = None


def _train_one_tcn(X_seq: np.ndarray, y_hit: np.ndarray, *, epochs: int, batch_size: int, lr: float, seed: int, device):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    cls_tcn = _build_torch_tcn_cls()
    model = cls_tcn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    X_t = torch.from_numpy(np.nan_to_num(X_seq, nan=0.0).astype(np.float32)).to(device)
    y_t = torch.from_numpy(np.asarray(y_hit, dtype=np.float32)).to(device)
    n = len(X_t)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(n, generator=gen).to(device)
        for s0 in range(0, n, int(batch_size)):
            idx = perm[s0 : s0 + int(batch_size)]
            opt.zero_grad(set_to_none=True)
            logits = model(X_t[idx])
            loss = loss_fn(logits, y_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    return model


def fit_live_tcn_model(
    X_seq: np.ndarray,
    y_hit: np.ndarray,
    split_idx: int,
    *,
    save: bool = True,
    save_path: str = LIVE_TCN_PATH,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Chronologically validate and train causal `1D-TCN` on CUDA GPU (or CPU fallback)."""
    import torch

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(y_hit)
    split = max(32, min(n - 16, int(split_idx))) if n >= 64 else max(1, n // 2)

    val_model = _train_one_tcn(X_seq[:split], y_hit[:split], epochs=epochs, batch_size=batch_size, lr=lr, seed=seed, device=device)
    with torch.no_grad():
        X_all_t = torch.from_numpy(np.nan_to_num(X_seq, nan=0.0).astype(np.float32)).to(device)
        preds = []
        for s0 in range(0, n, 1024):
            logits = val_model(X_all_t[s0 : s0 + 1024])
            preds.append(torch.sigmoid(logits).detach().cpu().numpy())
    p_walk = np.concatenate(preds, axis=0).astype(np.float64)

    oos_y = np.asarray(y_hit[split:], dtype=np.float64)
    oos_p = p_walk[split:]
    oos_brier = float(np.mean((oos_p - oos_y) ** 2)) if len(oos_y) else 0.25

    full_model = _train_one_tcn(X_seq, y_hit, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed + 1, device=device)
    if save:
        export_tcn_npz(full_model, save_path)

    meta = {
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "n_samples": int(n),
        "n_train": int(split),
        "n_oos": int(n - split),
        "epochs": int(epochs),
        "oos_brier": round(oos_brier, 4),
    }
    return p_walk, meta
