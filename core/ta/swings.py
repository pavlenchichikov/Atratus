"""Swing points from a causal zigzag: a high counts once price has fallen
k x ATR from it, and is dated both by its own bar and by the confirming bar."""
import numpy as np

from core.ta.indicators import atr


def zigzag(h, lo, c, k=2.0, n=14):
    a = atr(h, lo, c, n).to_numpy()
    H, L = h.to_numpy(dtype=float), lo.to_numpy(dtype=float)
    out = []
    hi_i = lo_i = None
    mode = 0                     # 0 unknown, 1 tracking a high, -1 tracking a low
    for i in range(len(H)):
        if np.isnan(a[i]):
            continue
        if hi_i is None:
            hi_i = lo_i = i
            continue
        if H[i] > H[hi_i]:
            hi_i = i
        if L[i] < L[lo_i]:
            lo_i = i
        if mode >= 0 and hi_i < i and H[hi_i] - L[i] >= k * a[i]:
            out.append({"i": hi_i, "price": H[hi_i], "kind": "H", "confirmed": i})
            mode = -1
            lo_i = hi_i + 1 + int(np.argmin(L[hi_i + 1:i + 1]))    # never the swing's own bar
        elif mode <= 0 and lo_i < i and H[i] - L[lo_i] >= k * a[i]:
            out.append({"i": lo_i, "price": L[lo_i], "kind": "L", "confirmed": i})
            mode = 1
            hi_i = lo_i + 1 + int(np.argmax(H[lo_i + 1:i + 1]))
    return out
