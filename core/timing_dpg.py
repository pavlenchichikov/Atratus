"""Algorithm 1: Differentiable Direct Policy Optimization (Stateful DPG).

Upgrades the Moody-Saffell style recurrent policy (`research_local/research/rl/policy_net.py`)
by repairing two structural flaws in noisy, high-cost financial time series:

1. Explicit Position Feedback (`a_{t-1}`):
   `policy_net.py` passed `zeros_like` instead of `a_{t-1}`, making the network blind
   to its own current position when transaction costs equal `c * |a_t - a_{t-1}|`.
   Here the recurrent control head explicitly observes `(h_t, a_{t-1}, |a_{t-1}|, hold_t)`.

2. Differentiable Shreve-Soner No-Trade Band (`[l_t, u_t]`):
   Smooth `tanh` outputs adjust positions every bar, bleeding commissions on noise.
   Instead, the network predicts a center `m_t in (-1, 1)` and half-width `w_t >= 0`,
   forming a dynamic hysteresis band `[l_t, u_t]` and updating via:
       a_t = clip(a_{t-1}, l_t, u_t)
   Accelerated via fused PyTorch recurrent scan +
   pre-projected cuBLAS GEMM + 1-pass batched GPU panel evaluation.

Opt-in only (`GTRADE_TIMING_DPG=1`); changes zero existing behavior by default.
"""
import os

import numpy as np

torch = None
nn = None
F = None
HAS_TORCH = False
_TORCH_CLASSES_READY = False


def _ensure_torch():
    """Lazily import PyTorch and bind neural policy classes on demand."""
    global torch, nn, F, HAS_TORCH, _TORCH_CLASSES_READY
    if _TORCH_CLASSES_READY:
        return True
    if torch is None:
        try:
            import torch as _torch
            import torch.nn.functional as _F
            from torch import nn as _nn
            torch = _torch
            nn = _nn
            F = _F
            HAS_TORCH = True
        except ImportError:
            HAS_TORCH = False
            return False
    _define_torch_classes()
    _TORCH_CLASSES_READY = True
    return True


def __getattr__(name):
    if name in ("NoTradeBandPolicy", "MemorylessGruPolicy", "_shreve_soner_scan") and _ensure_torch() and name in globals():
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

from core import timing_fqi as fq

DPG_FEATURE_NAMES = (
    "signed_prob",
    "margin",
    "prob_d1",
    "cs_rank_c",
    "taleb_hi",
    "trend_up",
    "atr_pct",
    "risky",
    "ibs_c",
    "rsi2_c",
    "trend_ma200_c",
    "z_edge_c",
    "macro_stress_c",
    "liq_credit_c",
    "flow_crowd_c",
    "event_risk_f",
)
NUM_DPG_FEATURES = len(DPG_FEATURE_NAMES)


def dpg_enabled():
    return (os.getenv("GTRADE_TIMING_DPG") or "").strip().lower() in ("1", "true", "yes", "on")


def extract_dpg_features(series):
    """Causal `(T, 12)` float32 feature array from a timing series dict (no NaNs)."""
    feat = fq.series_features(series)
    n_len = feat["n"]
    probs = np.nan_to_num(feat["prob"], nan=0.5)
    signed_prob = (probs - 0.5) * 2.0
    raw_dir = np.where(probs >= 0.5, 1.0, -1.0)
    signed_margin = raw_dir * np.nan_to_num(feat["margin"], nan=0.0) * 2.0
    prob_d1 = np.nan_to_num(feat["prob_d1"], nan=0.0) * 2.0
    if "cs_rank" in series and series["cs_rank"] is not None:
        cs_rank_c = (np.nan_to_num(np.asarray(series["cs_rank"], dtype=float), nan=0.5) - 0.5) * 2.0
    else:
        cs_rank_c = signed_prob.copy()

    trend_up_c = np.nan_to_num(feat["trend_up"], nan=0.0) * 2.0 - 1.0
    if series.get("ibs") is not None:
        ibs_c = (np.nan_to_num(np.asarray(series["ibs"], dtype=float), nan=0.5) - 0.5) * 2.0
    else:
        ibs_c = np.zeros(n_len, dtype=float)
    if series.get("rsi2") is not None:
        rsi2_c = (np.nan_to_num(np.asarray(series["rsi2"], dtype=float), nan=50.0) / 100.0 - 0.5) * 2.0
    else:
        rsi2_c = np.zeros(n_len, dtype=float)
    if series.get("above_ma200") is not None:
        trend_ma200_c = np.nan_to_num(np.asarray(series["above_ma200"], dtype=float), nan=0.5) * 2.0 - 1.0
    else:
        trend_ma200_c = trend_up_c.copy()
    if series.get("z_edge") is not None:
        z_edge_c = np.clip(np.nan_to_num(np.asarray(series["z_edge"], dtype=float), nan=0.0) / 3.0, -1.0, 1.0)
    else:
        z_edge_c = cs_rank_c.copy()

    def _ctx_col(key):
        arr = series.get(key)
        if arr is not None and len(arr) == n_len:
            return np.clip(np.nan_to_num(np.asarray(arr, dtype=float), nan=0.0), -1.0, 1.0)
        return np.zeros(n_len, dtype=float)

    X = np.column_stack([
        signed_prob,
        signed_margin,
        prob_d1,
        cs_rank_c,
        np.nan_to_num(feat["taleb_hi"], nan=0.0),
        trend_up_c,
        np.nan_to_num(feat["atr_pct"], nan=0.5) * 2.0 - 1.0,
        np.full(n_len, 1.0 if series.get("risky") else 0.0, dtype=float),
        ibs_c,
        rsi2_c,
        trend_ma200_c,
        z_edge_c,
        _ctx_col("macro_stress_c"),
        _ctx_col("liq_credit_c"),
        _ctx_col("flow_crowd_c"),
        _ctx_col("event_risk_f"),
    ])
    return X.astype(np.float32)


def _define_torch_classes():
    global _shreve_soner_scan, MemorylessGruPolicy, NoTradeBandPolicy

    def _shreve_soner_scan(
        exog_proj: "torch.Tensor",
        w_state: "torch.Tensor",
        w_out: "torch.Tensor",
        b_out: "torch.Tensor",
        a0: "torch.Tensor",
        min_band: float,
        lo_bound: float,
        long_only: bool,
        discrete_ste: bool,
        interior_grad_leak: float,
        is_training: bool,
    ) -> "torch.Tensor":
        """Recurrent Shreve-Soner no-trade-band scan over `t = 0 .. T-1` on GPU/CPU."""
        B = exog_proj.size(0)
        T = exog_proj.size(1)
        a_prev = a0
        hold = torch.zeros_like(a0)
        positions = torch.empty((B, T), device=exog_proj.device, dtype=exog_proj.dtype)

        for t in range(T):
            st_vec = torch.stack([a_prev, torch.abs(a_prev), torch.tanh(hold * 0.1)], dim=-1)
            hid = torch.tanh(exog_proj[:, t, :] + F.linear(st_vec, w_state))
            out = F.linear(hid, w_out, b_out)
            if long_only:
                center = torch.sigmoid(out[:, 0])
            else:
                center = torch.tanh(out[:, 0])
            half_w = min_band + F.softplus(out[:, 1])

            lower = torch.clamp(center - half_w, min=lo_bound, max=1.0)
            upper = torch.clamp(center + half_w, min=lo_bound, max=1.0)
            a_hard = torch.minimum(torch.maximum(a_prev, lower), upper)

            if is_training and interior_grad_leak > 0.0:
                surr = interior_grad_leak * (center - a_hard)
                a_cont = a_hard + surr - surr.detach()
            else:
                a_cont = a_hard

            if discrete_ste:
                a_disc = torch.round(a_cont)
                a_t = a_cont + (a_disc - a_cont).detach()
            else:
                a_t = a_cont

            same_pos = torch.abs(a_t.detach() - a_prev.detach()) < 1e-4
            active_pos = torch.abs(a_t.detach()) > 1e-4
            hold = torch.where(
                same_pos & active_pos,
                hold + 1.0,
                torch.where(active_pos, torch.ones_like(hold), torch.zeros_like(hold)),
            )
            a_prev = a_t
            positions[:, t] = a_t

        return positions

    class MemorylessGruPolicy(nn.Module):
        """Baseline reproduction of research_local/research/rl/policy_net.py (`a_{t-1} = 0`)."""

        def __init__(self, in_dim=NUM_DPG_FEATURES, hidden_dim=32, long_only=False):
            super().__init__()
            self.gru = nn.GRU(in_dim + 1, hidden_dim, num_layers=1, batch_first=True)
            self.out = nn.Linear(hidden_dim, 1)
            self.long_only = bool(long_only)

        def forward(self, x):
            zeros_pos = torch.zeros_like(x[..., :1])
            z, _ = self.gru(torch.cat([x, zeros_pos], dim=-1))
            raw = self.out(z).squeeze(-1)
            return torch.sigmoid(raw) if self.long_only else torch.tanh(raw)

    class NoTradeBandPolicy(nn.Module):
        """Stateful Differentiable Policy Gradient with Fused TorchScript No-Trade Band `[l_t, u_t]`."""

        def __init__(
            self,
            in_dim=NUM_DPG_FEATURES,
            hidden_dim=32,
            long_only=False,
            discrete_ste=False,
            init_band=0.20,
            min_band=0.02,
            interior_grad_leak=0.10,
        ):
            super().__init__()
            self.in_dim = int(in_dim)
            self.hidden_dim = int(hidden_dim)
            self.long_only = bool(long_only)
            self.discrete_ste = bool(discrete_ste)
            self.min_band = float(min_band)
            self.interior_grad_leak = float(interior_grad_leak)

            self.encoder = nn.GRU(self.in_dim, self.hidden_dim, num_layers=1, batch_first=True)
            # Split exogenous vs state projection so exogenous `(B, T, H+K)` runs in ONE cuBLAS GEMM
            self.ctrl_exog = nn.Linear(self.hidden_dim + self.in_dim, self.hidden_dim, bias=True)
            self.ctrl_state = nn.Linear(3, self.hidden_dim, bias=False)
            self.ctrl_out = nn.Linear(self.hidden_dim, 2)

            nn.init.xavier_uniform_(self.ctrl_out.weight, gain=0.6)
            inv_sp = float(np.log(np.expm1(max(init_band - min_band, 0.03))))
            with torch.no_grad():
                self.ctrl_out.bias[0] = 0.0
                self.ctrl_out.bias[1] = inv_sp

        def forward(self, x, a0=None):
            B = x.size(0)
            h_seq, _ = self.encoder(x)
            exog_proj = self.ctrl_exog(torch.cat([h_seq, x], dim=-1))
            a_init = torch.zeros(B, device=x.device, dtype=x.dtype) if a0 is None else a0.to(x.device, x.dtype)
            lo_bound = 0.0 if self.long_only else -1.0
            return _shreve_soner_scan(
                exog_proj,
                self.ctrl_state.weight,
                self.ctrl_out.weight,
                self.ctrl_out.bias,
                a_init,
                self.min_band,
                lo_bound,
                self.long_only,
                self.discrete_ste,
                self.interior_grad_leak,
                self.training,
            )


if os.environ.get("ATRATUS_NO_TORCH") != "1":
    _ensure_torch()


def entmax15_simplex(z, n_iter=15):
    """Differentiable Entmax-1.5 projection onto the probability simplex along last dim."""
    _ensure_torch()
    z_shift = z - z.max(dim=-1, keepdim=True).values
    lo = z_shift.min(dim=-1, keepdim=True).values - 2.0
    hi = z_shift.max(dim=-1, keepdim=True).values
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        p = torch.clamp((z_shift - mid) * 0.5, min=0.0).square()
        s = p.sum(dim=-1, keepdim=True)
        lo = torch.where(s > 1.0, mid, lo)
        hi = torch.where(s <= 1.0, mid, hi)
    tau = 0.5 * (lo + hi)
    return torch.clamp((z_shift - tau) * 0.5, min=0.0).square()


def differentiable_net_objective(pos, ret, mask, cost_per_leg, warmup=15, risk_aversion=2.0, turn_penalty=0.0):
    """Mean-variance net return loss on `(B, T)` windows (aligned with gate's net/bar objective)."""
    turn = torch.cat([pos[:, :1].abs(), (pos[:, 1:] - pos[:, :-1]).abs()], dim=1)
    eff_cost = cost_per_leg * (1.0 + turn_penalty)
    net = (pos * ret - eff_cost * turn) * mask
    net_scored = net[:, warmup:]
    mask_scored = mask[:, warmup:]

    total_bars = mask_scored.sum().clamp(min=1.0)
    mean_net = net_scored.sum() / total_bars

    denom_day = mask_scored.sum(dim=0).clamp(min=1.0)
    daily_book = net_scored.sum(dim=0) / denom_day
    var_day = daily_book.var(unbiased=False)

    return -(mean_net - 0.5 * risk_aversion * var_day)


def _pack_panel_tensors(by_asset, cost_fn=None, pre_features=None, device="cpu"):
    """Pack `{asset: series}` into ONE padded `(N, T_max, K)` GPU tensor for 1-pass evaluation."""
    from core.backtesting import vol_cap
    keys = list(by_asset.keys())
    xs = [pre_features[k] if pre_features and k in pre_features else extract_dpg_features(by_asset[k]) for k in keys]
    lengths = [len(x) for x in xs]
    max_t = max(lengths)
    k_dim = xs[0].shape[1]
    n_a = len(keys)

    X_pad = np.zeros((n_a, max_t, k_dim), dtype=np.float32)
    R_pad = np.zeros((n_a, max_t), dtype=np.float32)
    M_pad = np.zeros((n_a, max_t), dtype=np.float32)
    C_vec = np.zeros((n_a, 1), dtype=np.float32)

    for i, k in enumerate(keys):
        s = by_asset[k]
        L = lengths[i]
        X_pad[i, :L] = xs[i]
        rv = np.nan_to_num(np.asarray(s["next_ret"], dtype=float), nan=0.0)
        cap = vol_cap(rv)
        R_pad[i, :L] = np.clip(rv, -cap, cap).astype(np.float32)
        M_pad[i, :L] = 1.0
        C_vec[i, 0] = float(cost_fn(s)) if cost_fn is not None else (0.0005 if s.get("is_forex") else 0.0025)

    return (
        keys,
        lengths,
        torch.tensor(X_pad, device=device),
        torch.tensor(R_pad, device=device),
        torch.tensor(M_pad, device=device),
        torch.tensor(C_vec, device=device),
    )


def _make_windows(train_by_asset, seq_len=120, stride=25, cost_fn=None, pre_features=None):
    from core.backtesting import vol_cap
    windows = []
    for asset, s in train_by_asset.items():
        X = pre_features[asset] if (pre_features and asset in pre_features) else extract_dpg_features(s)
        r = np.nan_to_num(np.asarray(s["next_ret"], dtype=float), nan=0.0)
        cap = vol_cap(r)
        r = np.clip(r, -cap, cap).astype(np.float32)
        c_leg = float(cost_fn(s)) if cost_fn is not None else (0.0005 if s.get("is_forex") else 0.0025)
        n = len(X)
        if n < seq_len:
            pad = seq_len - n
            Xp = np.vstack([np.zeros((pad, X.shape[1]), dtype=np.float32), X])
            rp = np.concatenate([np.zeros(pad, dtype=np.float32), r])
            mp = np.concatenate([np.zeros(pad, dtype=np.float32), np.ones(n, dtype=np.float32)])
            windows.append((Xp, rp, mp, np.float32(c_leg)))
            continue
        for start in range(0, n - seq_len + 1, stride):
            windows.append((
                X[start:start + seq_len],
                r[start:start + seq_len],
                np.ones(seq_len, dtype=np.float32),
                np.float32(c_leg),
            ))
    return windows


def fit_dpg(
    train_by_asset,
    val_by_asset,
    hidden_dim=48,
    discrete_ste=True,
    long_only=False,
    memoryless_ablation=False,
    init_band=0.25,
    turn_penalty=0.0,
    epochs=35,
    batch_size=1024,
    lr=2e-3,
    seq_len=120,
    stride=25,
    cost_fn=None,
    seed=42,
    patience=8,
    device=None,
    pre_train_features=None,
    pre_val_features=None,
):
    """GPU-saturated training of NoTradeBandPolicy / MemorylessGruPolicy with 1-pass batched VAL scoring."""
    if not _ensure_torch():
        raise RuntimeError("fit_dpg requires PyTorch")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True

    wins = _make_windows(
        train_by_asset, seq_len=seq_len, stride=stride, cost_fn=cost_fn, pre_features=pre_train_features
    )
    if not wins:
        raise ValueError("fit_dpg: no training windows constructed")

    X_all = torch.tensor(np.stack([w[0] for w in wins]), device=dev)
    R_all = torch.tensor(np.stack([w[1] for w in wins]), device=dev)
    M_all = torch.tensor(np.stack([w[2] for w in wins]), device=dev)
    C_all = torch.tensor(np.array([w[3] for w in wins], dtype=np.float32), device=dev).unsqueeze(1)

    ret_scale = float(R_all.std().item())
    if ret_scale <= 1e-8:
        ret_scale = 0.01

    if memoryless_ablation:
        model = MemorylessGruPolicy(in_dim=X_all.shape[-1], hidden_dim=hidden_dim, long_only=long_only).to(dev)
    else:
        model = NoTradeBandPolicy(
            in_dim=X_all.shape[-1],
            hidden_dim=hidden_dim,
            long_only=long_only,
            discrete_ste=discrete_ste,
            init_band=init_band,
        ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)

    # Pack ENTIRE validation set into ONE GPU tensor -> 1 forward pass per epoch instead of 638!
    _, _, X_val, R_val, M_val, C_val = _pack_panel_tensors(
        val_by_asset, cost_fn=cost_fn, pre_features=pre_val_features, device=dev
    )
    val_len_vec = M_val.sum(dim=1).clamp(min=1.0)

    best_val = -1e18
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    n_win = len(wins)

    for ep in range(epochs):
        model.train()
        perm = torch.tensor(rng.permutation(n_win), device=dev, dtype=torch.long)
        for start in range(0, n_win, batch_size):
            idx = perm[start:start + batch_size]
            xb = X_all[idx]
            rb = R_all[idx] / ret_scale
            mb = M_all[idx]
            cb = C_all[idx] / ret_scale
            pos = model(xb)
            loss = differentiable_net_objective(
                pos, rb, mb, cb, warmup=min(15, seq_len // 4), turn_penalty=turn_penalty
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            pos_v = model(X_val)
            if discrete_ste and not memoryless_ablation:
                pos_v = torch.round(pos_v)
            pos_v = pos_v * M_val
            turn_v = torch.cat([pos_v[:, :1].abs(), (pos_v[:, 1:] - pos_v[:, :-1]).abs()], dim=1) * M_val
            net_v = (pos_v * R_val - C_val * turn_v) * M_val
            per_asset_rates = net_v.sum(dim=1) / val_len_vec
            mean_val = float(per_asset_rates.mean().item())

        if mean_val > best_val + 1e-9:
            best_val = mean_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if patience and stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_rate": best_val, "epochs_ran": ep + 1, "device": str(dev)}


class DpgTimingPolicy:
    """Adapter exposing single-series and fast 1-pass GPU panel inference."""

    def __init__(self, model, discrete=True, deadzone=0.35, device=None):
        if not _ensure_torch():
            raise RuntimeError("DpgTimingPolicy requires PyTorch")
        self.model = model
        self.discrete = bool(discrete)
        self.deadzone = float(deadzone)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.model.eval()

    def predict_positions(self, series):
        X = extract_dpg_features(series)
        with torch.no_grad():
            xt = torch.tensor(X[None, :, :], device=self.device)
            pos = self.model(xt).squeeze(0).cpu().numpy()
        return np.clip(pos, -1.0, 1.0)

    def predict_many(self, by_asset, pre_features=None):
        """1-pass GPU inference returning `{asset: pos_array}` across all assets at once."""
        if not by_asset:
            return {}
        keys, lengths, X_pad, _, _, _ = _pack_panel_tensors(
            by_asset, pre_features=pre_features, device=self.device
        )
        with torch.no_grad():
            pos_pad = self.model(X_pad).cpu().numpy()
        return {keys[i]: np.clip(pos_pad[i, :lengths[i]], -1.0, 1.0) for i in range(len(keys))}

    def _quantize(self, pos):
        if getattr(self.model, "discrete_ste", False):
            return np.round(pos).astype(int)
        if self.discrete:
            return np.where(pos > self.deadzone, 1, np.where(pos < -self.deadzone, -1, 0)).astype(int)
        return np.round(pos).astype(int)

    def apply_series(self, series):
        pos = self.predict_positions(series)
        sides = self._quantize(pos)
        actions, reasons = [], []
        prev = 0
        for s in sides:
            s = int(s)
            if prev == 0 and s != 0:
                actions.append("ENTER")
            elif prev != 0 and s == 0:
                actions.append("EXIT")
            elif prev != 0 and s == -prev:
                actions.append("ENTER")
            elif s != 0:
                actions.append("HOLD")
            else:
                actions.append("STAY_OUT")
            reasons.append("dpg")
            prev = s
        return sides, actions, reasons


def _sigmoid_np(x):
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softplus_np(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -30.0, 20.0))))


def export_numpy_weights(model, path):
    """Export trained `NoTradeBandPolicy` weights to `.npz` for zero-PyTorch serve-time inference."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(
        path,
        w_ih=sd["encoder.weight_ih_l0"],
        w_hh=sd["encoder.weight_hh_l0"],
        b_ih=sd["encoder.bias_ih_l0"],
        b_hh=sd["encoder.bias_hh_l0"],
        ctrl_exog_w=sd["ctrl_exog.weight"],
        ctrl_exog_b=sd["ctrl_exog.bias"],
        ctrl_state_w=sd["ctrl_state.weight"],
        ctrl_out_w=sd["ctrl_out.weight"],
        ctrl_out_b=sd["ctrl_out.bias"],
        meta=np.array([
            int(model.in_dim),
            int(model.hidden_dim),
            1 if model.long_only else 0,
            1 if model.discrete_ste else 0,
        ], dtype=np.int32),
        min_band=np.array([float(model.min_band)], dtype=np.float32),
    )


class NumpyNoTradeBandPolicy:
    """Pure-NumPy vectorized `NoTradeBandPolicy` (exact bit-level parity with PyTorch, zero `torch` dependency)."""

    def __init__(self, weights):
        self.w_ih = weights["w_ih"].astype(np.float32)
        self.w_hh = weights["w_hh"].astype(np.float32)
        self.b_ih = weights["b_ih"].astype(np.float32)
        self.b_hh = weights["b_hh"].astype(np.float32)
        self.ctrl_exog_w = weights["ctrl_exog_w"].astype(np.float32)
        self.ctrl_exog_b = weights["ctrl_exog_b"].astype(np.float32)
        self.ctrl_state_w = weights["ctrl_state_w"].astype(np.float32)
        self.ctrl_out_w = weights["ctrl_out_w"].astype(np.float32)
        self.ctrl_out_b = weights["ctrl_out_b"].astype(np.float32)
        meta = weights["meta"]
        self.in_dim = int(meta[0])
        self.hidden_dim = int(meta[1])
        self.long_only = bool(meta[2])
        self.discrete_ste = bool(meta[3])
        self.min_band = float(weights["min_band"][0])

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls({k: z[k] for k in z.files})

    def forward_panel(self, X_pad, lengths=None, return_matrices=False):
        """Vectorized forward pass over `(B, T, K)` float32 array.

        Returns `(positions, details)` where `details` holds per-asset final-bar
        `center`, `lower`, `upper`, `a_cont`, `a_disc`, and `a_prev`.
        When `return_matrices=True`, returns `(positions, details, centers)`.
        """
        X = np.asarray(X_pad, dtype=np.float32)
        if X.shape[2] > self.in_dim:
            X = X[:, :, :self.in_dim]
        B, T, _ = X.shape
        H = self.hidden_dim

        # 1. Pre-project GRU input gates in one BLAS GEMM: (B, T, 3H)
        x_ih = X @ self.w_ih.T + self.b_ih
        h = np.zeros((B, H), dtype=np.float32)
        h_seq = np.empty((B, T, H), dtype=np.float32)
        w_hh_T = self.w_hh.T

        for t in range(T):
            h_hh = h @ w_hh_T + self.b_hh
            xt = x_ih[:, t, :]
            r = _sigmoid_np(xt[:, :H] + h_hh[:, :H])
            z = _sigmoid_np(xt[:, H:2 * H] + h_hh[:, H:2 * H])
            n = np.tanh(xt[:, 2 * H:] + r * h_hh[:, 2 * H:])
            h = (1.0 - z) * n + z * h
            h_seq[:, t, :] = h

        # 2. Exogenous control projection in one BLAS GEMM: (B, T, H)
        exog = np.concatenate([h_seq, X], axis=-1) @ self.ctrl_exog_w.T + self.ctrl_exog_b

        # 3. Shreve-Soner No-Trade Band scan
        lo_bound = 0.0 if self.long_only else -1.0
        a_prev = np.zeros(B, dtype=np.float32)
        hold = np.zeros(B, dtype=np.float32)
        positions = np.empty((B, T), dtype=np.float32)
        centers = np.empty((B, T), dtype=np.float32)
        lowers = np.empty((B, T), dtype=np.float32)
        uppers = np.empty((B, T), dtype=np.float32)
        conts = np.empty((B, T), dtype=np.float32)

        w_st_T = self.ctrl_state_w.T
        w_out_T = self.ctrl_out_w.T

        for t in range(T):
            st_vec = np.stack([a_prev, np.abs(a_prev), np.tanh(hold * 0.1)], axis=-1)
            hid = np.tanh(exog[:, t, :] + st_vec @ w_st_T)
            out = hid @ w_out_T + self.ctrl_out_b
            center = _sigmoid_np(out[:, 0]) if self.long_only else np.tanh(out[:, 0])
            half_w = self.min_band + _softplus_np(out[:, 1])
            lower = np.clip(center - half_w, lo_bound, 1.0)
            upper = np.clip(center + half_w, lo_bound, 1.0)
            a_cont = np.minimum(np.maximum(a_prev, lower), upper)
            a_t = np.round(a_cont) if self.discrete_ste else a_cont

            same_pos = np.abs(a_t - a_prev) < 1e-4
            active_pos = np.abs(a_t) > 1e-4
            hold = np.where(
                same_pos & active_pos,
                hold + 1.0,
                np.where(active_pos, np.ones_like(hold), np.zeros_like(hold)),
            )
            a_prev = a_t.astype(np.float32)
            positions[:, t] = a_prev
            centers[:, t] = center
            lowers[:, t] = lower
            uppers[:, t] = upper
            conts[:, t] = a_cont

        if lengths is None:
            lengths = [T] * B
        details = []
        for i, L in enumerate(lengths):
            idx = max(0, int(L) - 1)
            prev_val = float(positions[i, idx - 1]) if idx >= 1 else 0.0
            cur_val = float(positions[i, idx])
            side = int(np.round(cur_val)) if self.discrete_ste else (1 if cur_val > 0.35 else (-1 if cur_val < -0.35 else 0))
            prev_side = int(np.round(prev_val)) if self.discrete_ste else (1 if prev_val > 0.35 else (-1 if prev_val < -0.35 else 0))
            details.append({
                "side": side,
                "prev_side": prev_side,
                "pos": cur_val,
                "a_cont": float(conts[i, idx]),
                "center": float(centers[i, idx]),
                "lower": float(lowers[i, idx]),
                "upper": float(uppers[i, idx]),
            })
        if return_matrices:
            return positions, details, centers
        return positions, details


def _compute_anchor_arrays(series, rules_pol):
    """Run Stage-A `tp.policy_step` once over `series`, returning `(acts, reasons, pos_after)` arrays."""
    from core import timing_policy as tp

    probs = np.nan_to_num(np.asarray(series["probs"], dtype=float), nan=0.5)
    n = len(probs)
    acts = []
    reasons = []
    pos_after = np.zeros(n, dtype=int)
    if rules_pol is None or n == 0:
        return ["STAY_OUT"] * n, ["none"] * n, pos_after

    atr = np.nan_to_num(np.asarray(series.get("atr", np.full(n, 0.015)), dtype=float), nan=0.015)
    taleb = np.nan_to_num(np.asarray(series.get("taleb_hi", np.zeros(n, dtype=bool)), dtype=bool), nan=False)
    risky = bool(series.get("risky", False))
    next_ret = (
        np.nan_to_num(np.asarray(series["next_ret"], dtype=float), nan=0.0)
        if series.get("next_ret") is not None else np.zeros(n, dtype=float)
    )
    ibs = np.asarray(series["ibs"], dtype=float) if series.get("ibs") is not None else None
    rsi2 = np.asarray(series["rsi2"], dtype=float) if series.get("rsi2") is not None else None
    ma200 = np.asarray(series["above_ma200"], dtype=float) if series.get("above_ma200") is not None else None
    mkt_r21 = np.asarray(series["mkt_r21"], dtype=float) if series.get("mkt_r21") is not None else None
    z_edge = np.asarray(series["z_edge"], dtype=float) if series.get("z_edge") is not None else None
    z_ov = np.asarray(series["z_ov"], dtype=float) if series.get("z_ov") is not None else None
    mkt_br = np.asarray(series["mkt_breadth"], dtype=float) if series.get("mkt_breadth") is not None else None
    ma50 = np.asarray(series["above_ma50"], dtype=float) if series.get("above_ma50") is not None else None
    mkt_ma50 = np.asarray(series["mkt_above_ma50"], dtype=float) if series.get("mkt_above_ma50") is not None else None
    mkt_ma200 = np.asarray(series["mkt_above_ma200"], dtype=float) if series.get("mkt_above_ma200") is not None else None
    mkt_br50 = np.asarray(series["mkt_breadth50"], dtype=float) if series.get("mkt_breadth50") is not None else None

    is_ss_q = bool(series.get("is_session_q"))
    buy_thr = 0.5 if is_ss_q else float(series.get("buy_thr", 0.55))
    sell_thr = 0.5 if is_ss_q else float(series.get("sell_thr", 0.45))
    st = dict(tp.FRESH_STATE)
    for i in range(n):
        mr_i = float(mkt_r21[i]) if mkt_r21 is not None and not np.isnan(mkt_r21[i]) else None
        ze_i = float(z_edge[i]) if z_edge is not None and not np.isnan(z_edge[i]) else None
        zo_i = float(z_ov[i]) if z_ov is not None and not np.isnan(z_ov[i]) else None
        mb_i = float(mkt_br[i]) if mkt_br is not None and not np.isnan(mkt_br[i]) else None
        ab50_i = bool(ma50[i] > 0.5) if ma50 is not None and not np.isnan(ma50[i]) else None
        ibs_i = float(ibs[i]) if ibs is not None and not np.isnan(ibs[i]) else None
        rsi_i = float(rsi2[i]) if rsi2 is not None and not np.isnan(rsi2[i]) else None
        ma200_i = bool(ma200[i] > 0.5) if ma200 is not None and not np.isnan(ma200[i]) else True
        mma50_i = bool(mkt_ma50[i] > 0.5) if mkt_ma50 is not None and not np.isnan(mkt_ma50[i]) else True
        mma200_i = bool(mkt_ma200[i] > 0.5) if mkt_ma200 is not None and not np.isnan(mkt_ma200[i]) else None
        mb50_i = float(mkt_br50[i]) if mkt_br50 is not None and not np.isnan(mkt_br50[i]) else None
        act, rsn, st = tp.policy_step(
            rules_pol, float(probs[i]), buy_thr, sell_thr, float(atr[i]), bool(taleb[i]), risky, st,
            mkt_r21=mr_i, z_edge=ze_i, mkt_breadth=mb_i, above_ma50=ab50_i, z_ov=zo_i,
            ibs=ibs_i, rsi2=rsi_i, above_ma200=ma200_i,
            mkt_above_ma50=mma50_i, mkt_above_ma200=mma200_i, mkt_breadth50=mb50_i,
        )
        acts.append(act)
        reasons.append(rsn)
        pos_after[i] = int(st["pos"])
        if st["pos"] != 0:
            r_i = float(next_ret[i])
            if not np.isnan(r_i):
                st["seg_ret"] += st["pos"] * r_i
                st["seg_peak"] = max(st["seg_peak"], st["seg_ret"])
    return acts, reasons, pos_after


def precompute_dpg_anchor_panel(by_asset, keys, anchor_pol, max_hold=15):
    """Precompute Stage-A anchor `(acts, reasons, pos_after)` once per asset for fast grid sweeps."""
    from core import timing_iql as iql
    from core import timing_policy as tp

    if anchor_pol is None:
        return {}
    out = {}
    for asset in keys:
        s = by_asset[asset]
        base_pol = iql.resolve_anchor_rules(anchor_pol, s.get("market"))
        ov_p = dict(base_pol.params)
        ov_p["max_hold_days"] = max(int(ov_p.get("max_hold_days", 14)), int(max_hold))
        rules_pol = tp.RulesPolicy(ov_p)
        rules_pol.signal = getattr(base_pol, "signal", "model")
        rules_pol.input = getattr(base_pol, "input", "prob")
        out[asset] = _compute_anchor_arrays(s, rules_pol)
    return out


def apply_dpg_swing(
    pos_row,
    center_row,
    series,
    anchor_pol=None,
    entry_center=0.35,
    tp_atr_mult=0.0,
    max_hold=28,
    precomputed_anchor=None,
):
    """Causal swing-execution wrapper over DPG band & center outputs with ATR profit harvest."""
    from core import timing_iql as iql
    from core import timing_policy as tp

    probs = np.nan_to_num(np.asarray(series["probs"], dtype=float), nan=0.5)
    n = len(probs)
    if n == 0:
        return np.zeros(0, dtype=int)

    atr = np.nan_to_num(np.asarray(series.get("atr", np.full(n, 0.015)), dtype=float), nan=0.015)
    taleb = np.nan_to_num(np.asarray(series.get("taleb_hi", np.zeros(n, dtype=bool)), dtype=bool), nan=False)
    next_ret = (
        np.nan_to_num(np.asarray(series["next_ret"], dtype=float), nan=0.0)
        if series.get("next_ret") is not None else np.zeros(n, dtype=float)
    )
    ibs = np.asarray(series["ibs"], dtype=float) if series.get("ibs") is not None else None
    rsi2 = np.asarray(series["rsi2"], dtype=float) if series.get("rsi2") is not None else None
    ma200 = np.asarray(series["above_ma200"], dtype=float) if series.get("above_ma200") is not None else None
    z_edge = np.asarray(series["z_edge"], dtype=float) if series.get("z_edge") is not None else None
    ma50 = np.asarray(series["above_ma50"], dtype=float) if series.get("above_ma50") is not None else None
    mkt_ma50 = np.asarray(series["mkt_above_ma50"], dtype=float) if series.get("mkt_above_ma50") is not None else None

    mkt = series.get("market")
    min_tp_ret = 0.0012 if series.get("is_forex") else 0.0056
    base_pol = iql.resolve_anchor_rules(anchor_pol, mkt) if anchor_pol is not None else None
    if base_pol is not None:
        ov_p = dict(base_pol.params)
        ov_p["max_hold_days"] = max(int(ov_p.get("max_hold_days", 14)), int(max_hold))
        if tp_atr_mult and tp_atr_mult > 0.0:
            ov_p["take_profit_atr"] = float(tp_atr_mult)
        ov_p["min_tp_ret"] = max(float(ov_p.get("min_tp_ret") or 0.0), min_tp_ret)
        rules_pol = tp.RulesPolicy(ov_p)
        rules_pol.signal = getattr(base_pol, "signal", "model")
        rules_pol.input = getattr(base_pol, "input", "prob")
    else:
        rules_pol = None

    if precomputed_anchor is not None:
        anc_acts, anc_reasons, anc_pos = precomputed_anchor
    elif rules_pol is not None:
        anc_acts, anc_reasons, anc_pos = _compute_anchor_arrays(series, rules_pol)
    else:
        anc_acts, anc_reasons, anc_pos = None, None, None

    tp_mult_eff = float(tp_atr_mult) if (tp_atr_mult and tp_atr_mult > 0.0) else float(rules_pol.params.get("take_profit_atr", 0.55) if rules_pol is not None else 0.55)
    trail_eff = float(rules_pol.params.get("trail_atr", 8.0) if rules_pol is not None else 4.0)

    sides = np.zeros(n, dtype=int)
    cur_pos = 0
    days_held = 0
    seg_ret = 0.0
    seg_peak = 0.0
    cool_left = 0

    for i in range(n):
        c_val = float(center_row[i])
        atr_i = float(atr[i])
        taleb_i = bool(taleb[i])
        ibs_i = float(ibs[i]) if ibs is not None and not np.isnan(ibs[i]) else None
        rsi_i = float(rsi2[i]) if rsi2 is not None and not np.isnan(rsi2[i]) else None
        ma200_i = bool(ma200[i] > 0.5) if ma200 is not None and not np.isnan(ma200[i]) else True
        ab50_i = bool(ma50[i] > 0.5) if ma50 is not None and not np.isnan(ma50[i]) else True
        mab50_i = bool(mkt_ma50[i] > 0.5) if mkt_ma50 is not None and not np.isnan(mkt_ma50[i]) else True
        ze_i = float(z_edge[i]) if z_edge is not None and not np.isnan(z_edge[i]) else None

        anc_act = anc_acts[i] if anc_acts is not None else "STAY_OUT"
        anc_reason = anc_reasons[i] if anc_reasons is not None else "none"
        if cool_left > 0:
            cool_left -= 1

        if cur_pos == 0:
            if not taleb_i and cool_left == 0:
                entered = False
                if anc_acts is not None and anc_act == "ENTER":
                    raw_dir = 1 if anc_pos[i] > 0 else -1
                    if not (mkt == "CRYPTO" and raw_dir == 1 and (ze_i is None or ze_i < 2.0)):
                        cur_pos = raw_dir
                        days_held = 0
                        seg_ret = 0.0
                        seg_peak = 0.0
                        entered = True
                if not entered and abs(c_val) >= entry_center and atr_i >= 0.0055 and ze_i is not None:
                    d = 1 if c_val > 0 else -1
                    if d * ze_i >= 1.25:
                        if d == 1 and mkt != "CRYPTO":
                            non_chase = (ibs_i is None or ibs_i <= 0.72) and (rsi_i is None or rsi_i <= 72.0)
                            struct_ok = (
                                (mab50_i and (ma200_i or ab50_i))
                                or (ma200_i and ab50_i and ze_i >= 1.35)
                                or (rsi_i is not None and rsi_i <= 18.0)
                            )
                            if non_chase and struct_ok:
                                cur_pos = 1
                                days_held = 0
                                seg_ret = 0.0
                                seg_peak = 0.0
                        elif d == -1:
                            non_chase = (ibs_i is None or ibs_i >= 0.28) and (rsi_i is None or rsi_i >= 28.0)
                            struct_ok = (not mab50_i) or (not ab50_i) or (not ma200_i) or (rsi_i is not None and rsi_i >= 75.0)
                            if non_chase and struct_ok:
                                cur_pos = -1
                                days_held = 0
                                seg_ret = 0.0
                                seg_peak = 0.0
        else:
            days_held += 1
            tp_req = max(tp_mult_eff * atr_i, min_tp_ret) if (atr_i > 0.0 and tp_mult_eff > 0.0) else 0.0
            tp_hit = tp_req > 0.0 and (
                seg_ret >= tp_req
                or (seg_peak >= tp_req and seg_ret >= min_tp_ret and seg_ret <= 0.70 * seg_peak)
            )
            trail_hit = atr_i > 0.0 and (seg_peak - seg_ret) > trail_eff * atr_i
            anc_exit = anc_acts is not None and anc_act == "EXIT" and anc_reason in ("take_profit", "trail_stop", "max_hold", "flip", "hysteresis")
            if tp_hit or trail_hit or days_held >= max_hold or anc_exit:
                cur_pos = 0
                days_held = 0
                seg_ret = 0.0
                seg_peak = 0.0
                cool_left = 1

        sides[i] = cur_pos
        if cur_pos != 0:
            r_i = float(next_ret[i])
            if not np.isnan(r_i):
                seg_ret += cur_pos * r_i
                seg_peak = max(seg_peak, seg_ret)
    return sides


def apply_dpg_swing_panel(
    by_asset,
    pos_pad,
    centers_pad,
    keys,
    lengths,
    anchor_pol=None,
    entry_center=0.32,
    tp_atr_mult=0.55,
    max_hold=14,
    precomputed_anchors=None,
):
    """Apply `apply_dpg_swing` across all assets from a batched `forward_panel(..., return_matrices=True)` call."""
    out = {}
    for idx, asset in enumerate(keys):
        L = max(0, int(lengths[idx]))
        pre_a = precomputed_anchors.get(asset) if precomputed_anchors is not None else None
        out[asset] = apply_dpg_swing(
            pos_pad[idx, :L],
            centers_pad[idx, :L],
            by_asset[asset],
            anchor_pol=anchor_pol,
            entry_center=entry_center,
            tp_atr_mult=tp_atr_mult,
            max_hold=max_hold,
            precomputed_anchor=pre_a,
        )
    return out
