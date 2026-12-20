"""Market breadth builder for market.db (`market_breadth` table).

Computes strictly causal daily market breadth across all tracked assets:
- `above_sma50_pct`: fraction of assets closing above their 50-bar SMA
- `positive_20d_pct`: fraction of assets with positive 20-bar return
- `n_assets`: number of assets with valid 50-bar SMA on that date

Each asset's rolling(50) SMA and 20-bar return are computed on its own
trading calendar before forward-filling up to 5 calendar days to align
across global markets (US/EU/MOEX/Crypto/FX), matching the causal contract
in `core.features.add_breadth_features`.

    python build_breadth.py
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "market.db")
TABLE = "market_breadth"

DDL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    Date TEXT PRIMARY KEY,
    above_sma50_pct REAL,
    positive_20d_pct REAL,
    n_assets REAL
)
"""


def _daily_table(name: str) -> str:
    return name.lower().replace("^", "").replace(".", "").replace("-", "")


def close_panel(db_path: str | None = None) -> pd.DataFrame:
    """Load daily close series for all configured assets into a Date x Asset DataFrame."""
    from config import FULL_ASSET_MAP

    target_db = db_path or DB_PATH
    if not os.path.exists(target_db):
        return pd.DataFrame()

    series_map: dict[str, pd.Series] = {}
    with closing(sqlite3.connect(target_db, timeout=30.0)) as con:
        con.execute("PRAGMA cache_size = -64000")
        con.execute("PRAGMA temp_store = MEMORY")
        existing = {
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        for name in FULL_ASSET_MAP:
            tbl = _daily_table(name)
            if tbl not in existing:
                continue
            try:
                rows = con.execute(
                    f'SELECT substr(Date, 1, 10), close FROM "{tbl}" '
                    "WHERE close IS NOT NULL AND close > 0 ORDER BY Date"
                ).fetchall()
            except sqlite3.Error:
                continue
            if len(rows) < 50:
                continue
            dates = [r[0] for r in rows]
            vals = np.fromiter((float(r[1]) for r in rows), dtype=np.float64, count=len(rows))
            s = pd.Series(vals, index=pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce"))
            s = s[s.index.notna()]
            s = s[~s.index.duplicated(keep="last")]
            if len(s) >= 50:
                series_map[name] = s

    if not series_map:
        return pd.DataFrame()

    panel = pd.DataFrame(series_map).sort_index()
    return panel


def breadth(panel: pd.DataFrame, min_assets: int = 30) -> pd.DataFrame:
    """Compute causal market breadth from a Date x Asset close panel.

    Computes per-asset indicators on each asset's native trading calendar first,
    then aligns across markets with `ffill(limit=5)` so holidays do not cause
    spurious drops in `n_assets` or breadth percentages.
    """
    if panel is None or panel.empty:
        return pd.DataFrame(columns=["above_sma50_pct", "positive_20d_pct", "n_assets"])

    panel = panel.sort_index()
    idx = panel.index
    n_dates = len(idx)
    n_cols = panel.shape[1]

    above_mat = np.full((n_dates, n_cols), np.nan, dtype=np.float32)
    pos20_mat = np.full((n_dates, n_cols), np.nan, dtype=np.float32)

    vals_all = panel.to_numpy(dtype=np.float64, copy=False)
    for j in range(n_cols):
        col = vals_all[:, j]
        valid = np.isfinite(col) & (col > 0.0)
        v_idx = np.flatnonzero(valid)
        m = len(v_idx)
        if m < 50:
            continue
        c = col[v_idx]

        # Strictly causal 50-bar SMA via cumulative sum
        csum = np.empty(m + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(c, out=csum[1:])
        sma50 = (csum[50:] - csum[:-50]) / 50.0
        above_mat[v_idx[49:], j] = (c[49:] > sma50).astype(np.float32)

        # Strictly causal 20-bar return > 0
        pos20_mat[v_idx[20:], j] = (c[20:] > c[:-20]).astype(np.float32)

    # Align across calendars with 5-day forward fill (matches core.features contract)
    above_df = pd.DataFrame(above_mat, index=idx).ffill(limit=5)
    pos20_df = pd.DataFrame(pos20_mat, index=idx).ffill(limit=5)

    a_arr = above_df.to_numpy(dtype=np.float32, copy=False)
    p_arr = pos20_df.to_numpy(dtype=np.float32, copy=False)

    n_valid_sma = np.sum(np.isfinite(a_arr), axis=1).astype(np.float64)
    n_valid_p20 = np.sum(np.isfinite(p_arr), axis=1).astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        above_pct = np.nansum(a_arr, axis=1) / n_valid_sma
        pos20_pct = np.nansum(p_arr, axis=1) / n_valid_p20

    out = pd.DataFrame(
        {
            "above_sma50_pct": above_pct,
            "positive_20d_pct": pos20_pct,
            "n_assets": n_valid_sma,
        },
        index=idx,
    )
    out.index.name = "Date"
    out = out[out["n_assets"] >= float(min_assets)].dropna(
        subset=["above_sma50_pct", "positive_20d_pct"]
    )
    return out


def store(frame: pd.DataFrame, db_path: str | None = None) -> int:
    """Persist breadth DataFrame to `market_breadth` in market.db."""
    if frame is None or frame.empty:
        return 0
    target_db = db_path or DB_PATH
    rows = [
        (
            pd.Timestamp(dt_val).strftime("%Y-%m-%d"),
            float(r.above_sma50_pct),
            float(r.positive_20d_pct),
            float(r.n_assets),
        )
        for dt_val, r in zip(frame.index, frame.itertuples(index=False))
    ]
    with closing(sqlite3.connect(target_db, timeout=30.0)) as con:
        con.execute(DDL)
        con.executemany(
            f"INSERT OR REPLACE INTO {TABLE} "
            "(Date, above_sma50_pct, positive_20d_pct, n_assets) VALUES (?, ?, ?, ?)",
            rows,
        )
        con.commit()
    return len(rows)


def main() -> None:
    panel = close_panel()
    frame = breadth(panel)
    if frame.empty:
        print("Breadth: nothing to store")
        return
    n = store(frame)
    print(f"Breadth: stored {n} rows through {frame.index.max().date()}")


if __name__ == "__main__":
    main()
