"""Universal Causal Macro, Flow & Event Context Builder for ML & RL.

Provides a compact, market-aware 4-channel causal state vector shared identically by
RL training (`train_rl.py`) and live RL serving (`core/rl_recommendations.py`):
  1. `macro_stress_c` in [-1, +1]: leading volatility/fear stress
       - RUS: MOEX RVI z20 (causal local close)
       - CRYPTO: inverted Crypto Fear & Greed (50 - FNG) / 50
       - Global (US/EU/ETFS/INDICES/FOREX/COMMOD): VIX9D/VIX3M curve stress (shifted 1d for EU/RUS)
  2. `liq_credit_c` in [-1, +1]: liquidity & credit impulse
       - RUS: RGBI 5d return - RUSFAR 20d tightening
       - CRYPTO: DeFiLlama Stablecoin 30d circulating supply flow
       - Global: HYG/IEF 20d credit impulse + 10Y-3M yield curve change
  3. `flow_crowd_c` in [-1, +1]: positioning & crowding z-score
       - US/ETFS: FINRA short-volume z60 / 3
       - COMMOD/FOREX/INDICES: CFTC COT net z52 / 3
       - CRYPTO: Perpetual funding z30 / 3 (fallback: FNG 14d momentum)
  4. `event_risk_f` in [0, 1]: scheduled binary event proximity (Earnings, Ex-Div, FOMC, CPI, CBR)

All database reads are strictly read-only (`mode=ro`) and gracefully return 0.0 when a table
is absent so unit tests and fresh installs never fail.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "market.db")

CONTEXT_NAMES = ("macro_stress_c", "liq_credit_c", "flow_crowd_c", "event_risk_f")


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


class MacroContextStore:
    """In-memory cached daily context store for fast vectorized lookup across 846 assets."""

    def __init__(self, db_path: str | None = None, lookback_days: int | None = None):
        self.db_path = db_path or DB_PATH
        low_ram = (lookback_days is not None) or (
            os.environ.get("ATRATUS_LOW_RAM") == "1" and "PYTEST_CURRENT_TEST" not in os.environ
        )
        self._lookback_days: int | None = (
            int(lookback_days) if lookback_days is not None else (160 if low_ram else None)
        )
        self._macro = pd.DataFrame()
        self._moex = pd.DataFrame()
        self._finra: dict[str, pd.Series] = {}
        self._cot: dict[str, pd.Series] = {}
        self._perp: dict[str, pd.Series] = {}
        self._moex_micro: dict[str, pd.Series] = {}
        self._crypto_ofi: dict[str, pd.Series] = {}
        self._events_by_key: dict[str, np.ndarray] = {}
        self._load()

    def _load(self) -> None:
        cut_daily: str | None = None
        cut_cot: str | None = None
        if self._lookback_days is not None:
            now_d = datetime.now(UTC)
            cut_daily = (now_d - timedelta(days=int(self._lookback_days))).strftime("%Y-%m-%d")
            cut_cot = (now_d - timedelta(days=max(int(self._lookback_days), 420))).strftime("%Y-%m-%d")

        try:
            import macro_stress_fetch
            self._macro = macro_stress_fetch.macro_stress_frame(self.db_path, since_date=cut_daily)
        except Exception:
            self._macro = pd.DataFrame()

        if not os.path.exists(self.db_path):
            return

        try:
            with closing(sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=10.0)) as con:
                if _table_exists(con, "moex_macro"):
                    if cut_daily:
                        raw = pd.read_sql(
                            "SELECT date, series, close FROM moex_macro "
                            "WHERE series IN ('RVI', 'RGBI') AND date >= ?",
                            con,
                            params=(cut_daily,),
                        )
                    else:
                        raw = pd.read_sql(
                            "SELECT date, series, close FROM moex_macro WHERE series IN ('RVI', 'RGBI')",
                            con,
                        )
                    if not raw.empty:
                        w = raw.pivot_table(index="date", columns="series", values="close", aggfunc="last").sort_index()
                        w.index = pd.to_datetime(w.index)
                        w = w.ffill(limit=5)
                        df_m = pd.DataFrame(index=w.index)
                        if "RVI" in w.columns:
                            rvi = w["RVI"]
                            df_m["rvi_z20"] = (rvi - rvi.rolling(20, min_periods=10).mean()) / (
                                rvi.rolling(20, min_periods=10).std() + 1e-6
                            )
                        if "RGBI" in w.columns:
                            df_m["rgbi_r5"] = np.log(w["RGBI"] / w["RGBI"].shift(5).replace(0, np.nan))
                        self._moex = df_m

                if _table_exists(con, "finra_shvol"):
                    if cut_daily:
                        raw = pd.read_sql(
                            "SELECT date, asset, short, total FROM finra_shvol "
                            "WHERE date >= ? ORDER BY asset, date",
                            con,
                            params=(cut_daily,),
                        )
                    else:
                        raw = pd.read_sql("SELECT date, asset, short, total FROM finra_shvol ORDER BY asset, date", con)
                    if not raw.empty:
                        raw["sr"] = pd.to_numeric(raw["short"], errors="coerce") / pd.to_numeric(
                            raw["total"], errors="coerce"
                        ).replace(0, np.nan)
                        raw["date"] = pd.to_datetime(raw["date"])
                        for asset, g in raw.groupby("asset"):
                            s = g.drop_duplicates("date", keep="last").set_index("date")["sr"].sort_index()
                            if len(s) >= 20:
                                mu = s.rolling(60, min_periods=20).mean()
                                sd = s.rolling(60, min_periods=20).std().replace(0, np.nan)
                                self._finra[str(asset).upper()] = ((s - mu) / sd).clip(-3.0, 3.0) / 3.0

                if _table_exists(con, "cot"):
                    if cut_cot:
                        raw = pd.read_sql(
                            "SELECT asset, available_date, open_interest, noncomm_long, noncomm_short "
                            "FROM cot WHERE available_date >= ?",
                            con,
                            params=(cut_cot,),
                        )
                    else:
                        raw = pd.read_sql(
                            "SELECT asset, available_date, open_interest, noncomm_long, noncomm_short FROM cot",
                            con,
                        )
                    if not raw.empty:
                        raw["avail"] = pd.to_datetime(raw["available_date"]) + pd.Timedelta(days=1)
                        for asset, g in raw.groupby("asset"):
                            g = g.sort_values("avail").drop_duplicates("avail", keep="last").set_index("avail")
                            oi = pd.to_numeric(g["open_interest"], errors="coerce").replace(0, np.nan)
                            net = (
                                pd.to_numeric(g["noncomm_long"], errors="coerce")
                                - pd.to_numeric(g["noncomm_short"], errors="coerce")
                            ) / oi
                            mu = net.rolling(52, min_periods=12).mean()
                            sd = net.rolling(52, min_periods=12).std().replace(0, np.nan)
                            self._cot[str(asset).upper()] = ((net - mu) / sd).clip(-3.0, 3.0) / 3.0

                if _table_exists(con, "cot_pro"):
                    if cut_cot:
                        raw = pd.read_sql(
                            "SELECT asset, available_date, smart_net, fast_net FROM cot_pro "
                            "WHERE available_date >= ?",
                            con,
                            params=(cut_cot,),
                        )
                    else:
                        raw = pd.read_sql("SELECT asset, available_date, smart_net, fast_net FROM cot_pro", con)
                    if not raw.empty:
                        raw["avail"] = pd.to_datetime(raw["available_date"]) + pd.Timedelta(days=1)
                        for asset, g in raw.groupby("asset"):
                            g = g.sort_values("avail").drop_duplicates("avail", keep="last").set_index("avail")
                            div = pd.to_numeric(g["smart_net"], errors="coerce") - pd.to_numeric(g["fast_net"], errors="coerce")
                            mu = div.rolling(52, min_periods=12).mean()
                            sd = div.rolling(52, min_periods=12).std().replace(0, np.nan)
                            self._cot[str(asset).upper()] = ((div - mu) / sd).clip(-3.0, 3.0) / 3.0

                if _table_exists(con, "moex_micro"):
                    if cut_daily:
                        raw = pd.read_sql(
                            "SELECT date, asset, numtrades, value FROM moex_micro "
                            "WHERE date >= ? ORDER BY asset, date",
                            con,
                            params=(cut_daily,),
                        )
                    else:
                        raw = pd.read_sql("SELECT date, asset, numtrades, value FROM moex_micro ORDER BY asset, date", con)
                    if not raw.empty:
                        nt = pd.to_numeric(raw["numtrades"], errors="coerce").where(lambda x: x > 0)
                        val = pd.to_numeric(raw["value"], errors="coerce").where(lambda x: x > 0)
                        raw["ats"] = np.log(val / nt)
                        raw["date"] = pd.to_datetime(raw["date"])
                        for asset, g in raw.groupby("asset"):
                            s = g.drop_duplicates("date", keep="last").set_index("date")["ats"].sort_index()
                            if len(s) >= 20:
                                mu = s.rolling(20, min_periods=10).mean()
                                sd = s.rolling(20, min_periods=10).std().replace(0, np.nan)
                                self._moex_micro[str(asset).upper()] = ((s - mu) / sd).clip(-3.0, 3.0) / 3.0

                if _table_exists(con, "crypto_ofi"):
                    if cut_daily:
                        raw = pd.read_sql(
                            "SELECT date, asset, total_vol, taker_buy_vol FROM crypto_ofi "
                            "WHERE date >= ? ORDER BY asset, date",
                            con,
                            params=(cut_daily,),
                        )
                    else:
                        raw = pd.read_sql("SELECT date, asset, total_vol, taker_buy_vol FROM crypto_ofi ORDER BY asset, date", con)
                    if not raw.empty:
                        tv = pd.to_numeric(raw["total_vol"], errors="coerce").replace(0, np.nan)
                        tb = pd.to_numeric(raw["taker_buy_vol"], errors="coerce")
                        raw["ofi"] = (2.0 * (tb / tv) - 1.0).clip(-1.0, 1.0)
                        raw["date"] = pd.to_datetime(raw["date"])
                        for asset, g in raw.groupby("asset"):
                            s = g.drop_duplicates("date", keep="last").set_index("date")["ofi"].sort_index()
                            if len(s) >= 5:
                                self._crypto_ofi[str(asset).upper()] = s.rolling(5, min_periods=2).mean().clip(-1.0, 1.0)

                if _table_exists(con, "crypto_perp"):
                    pcols = {r[1] for r in con.execute("PRAGMA table_info(crypto_perp)").fetchall()}
                    has_ls = {"top_ls_ratio", "global_ls_ratio"} <= pcols
                    sel = "date, asset, funding_8h_sum" + (", top_ls_ratio, global_ls_ratio" if has_ls else "")
                    if cut_daily:
                        raw = pd.read_sql(
                            f"SELECT {sel} FROM crypto_perp WHERE date >= ? ORDER BY asset, date",
                            con,
                            params=(cut_daily,),
                        )
                    else:
                        raw = pd.read_sql(f"SELECT {sel} FROM crypto_perp ORDER BY asset, date", con)
                    if not raw.empty:
                        raw["date"] = pd.to_datetime(raw["date"])
                        for asset, g in raw.groupby("asset"):
                            g = g.drop_duplicates("date", keep="last").set_index("date").sort_index()
                            s = pd.to_numeric(g["funding_8h_sum"], errors="coerce")
                            if len(s) >= 10:
                                mu = s.rolling(30, min_periods=7).mean()
                                sd = s.rolling(30, min_periods=7).std().replace(0, np.nan)
                                fz = ((s - mu) / sd).clip(-3.0, 3.0) / 3.0
                                if has_ls:
                                    top = pd.to_numeric(g["top_ls_ratio"], errors="coerce")
                                    glob = pd.to_numeric(g["global_ls_ratio"], errors="coerce")
                                    ls_div = np.log((top + 1e-6) / (glob + 1e-6)).clip(-1.0, 1.0)
                                    fz = np.where(ls_div.notna(), 0.70 * fz.fillna(0.0) + 0.30 * ls_div.fillna(0.0), fz)
                                    fz = pd.Series(fz, index=g.index)
                                self._perp[str(asset).upper()] = fz

                ev_rows = []
                if _table_exists(con, "event_calendar"):
                    ev_rows = con.execute("SELECT date, asset, event_type FROM event_calendar").fetchall()
                try:
                    import event_calendar_fetch
                    seen = {(r[0], r[1], r[2]) for r in ev_rows}
                    for d_str, scope, etype, _ in event_calendar_fetch.MACRO_SCHEDULE:
                        if (d_str, scope, etype) not in seen:
                            ev_rows.append((d_str, scope, etype))
                except Exception:
                    pass
                by_k: dict[str, list[int]] = {}
                for d_str, asset, _etype in ev_rows:
                    try:
                        ord_d = pd.Timestamp(str(d_str)[:10]).toordinal()
                        by_k.setdefault(str(asset).upper(), []).append(ord_d)
                    except Exception:
                        continue
                self._events_by_key = {k: np.array(sorted(set(v)), dtype=np.int64) for k, v in by_k.items()}

            # Retain only the trailing window in low-RAM serving mode after rolling z-scores are built
            if self._lookback_days is not None:
                import gc

                if not self._macro.empty:
                    self._macro = self._macro.tail(30).copy()
                if not self._moex.empty:
                    self._moex = self._moex.tail(30).copy()
                for mapping in (self._finra, self._cot, self._perp, self._moex_micro, self._crypto_ofi):
                    for k in list(mapping.keys()):
                        mapping[k] = mapping[k].tail(30).copy()
                gc.collect()
        except Exception:
            pass

    def _align_series(self, s: pd.Series | None, idx: pd.DatetimeIndex, shift_days: int = 0, limit: int = 12) -> np.ndarray:
        if s is None or s.empty:
            return np.zeros(len(idx), dtype=np.float32)
        src = s.shift(shift_days) if shift_days > 0 else s
        aligned = src.reindex(idx, method="ffill", limit=limit).to_numpy(dtype=np.float64)
        return np.nan_to_num(aligned, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _event_prox(self, asset: str, market: str, idx: pd.DatetimeIndex) -> np.ndarray:
        out = np.zeros(len(idx), dtype=np.float32)
        if not self._events_by_key or len(idx) == 0:
            return out
        ords = np.array([ts.toordinal() for ts in idx], dtype=np.int64)
        keys = [str(asset).upper(), str(market).upper(), "GLOBAL"]
        for k in keys:
            ev = self._events_by_key.get(k)
            if ev is None or len(ev) == 0:
                continue
            pos = np.searchsorted(ev, ords)
            valid = pos < len(ev)
            dist = np.full(len(ords), 999, dtype=np.int64)
            dist[valid] = ev[pos[valid]] - ords[valid]
            risk = np.where(dist <= 1, 1.0, np.where(dist <= 2, 0.5, 0.0)).astype(np.float32)
            out = np.maximum(out, risk)
        return out

    def features_for_dates(self, asset: str, market: str, dates) -> dict[str, np.ndarray]:
        """Return dict of 4 float32 causal arrays aligned to `dates`."""
        idx = pd.to_datetime(dates)
        n = len(idx)
        if n == 0:
            return {k: np.zeros(0, dtype=np.float32) for k in CONTEXT_NAMES}

        mkt = str(market or "US").upper()
        a_up = str(asset or "").upper()
        a_tbl = a_up.replace("^", "").replace(".", "").replace("-", "")
        # Shift US-close global series by 1 bar for EU/RUS to guarantee zero look-ahead
        g_shift = 1 if mkt in ("RUS", "EU") else 0

        # 1. macro_stress_c in [-1, +1]
        if mkt == "RUS" and not self._moex.empty and "rvi_z20" in self._moex.columns:
            stress = np.clip(self._align_series(self._moex["rvi_z20"], idx) / 2.5, -1.0, 1.0)
        elif mkt == "CRYPTO" and not self._macro.empty and (
            "crypto_fng" in self._macro.columns or "deribit_dvol_btc_z20" in self._macro.columns
        ):
            fng = self._align_series(self._macro["crypto_fng"], idx) if "crypto_fng" in self._macro.columns else np.zeros(n, dtype=np.float32)
            fng_s = np.where(fng > 0, np.clip((50.0 - fng) / 50.0, -1.0, 1.0), 0.0).astype(np.float32)
            if "deribit_dvol_btc_z20" in self._macro.columns:
                dvol_z = self._align_series(self._macro["deribit_dvol_btc_z20"], idx)
                dvol_s = np.clip(dvol_z / 2.5, -1.0, 1.0).astype(np.float32)
                stress = np.where(dvol_z != 0.0, 0.55 * fng_s + 0.45 * dvol_s, fng_s).astype(np.float32)
            else:
                stress = fng_s
        elif not self._macro.empty and "stress_score" in self._macro.columns:
            sc = self._align_series(self._macro["stress_score"], idx, shift_days=g_shift)
            stress = np.clip((sc - 0.5) * 2.0, -1.0, 1.0).astype(np.float32)
        else:
            stress = np.zeros(n, dtype=np.float32)

        # 2. liq_credit_c in [-1, +1]
        if mkt == "RUS":
            rgbi = self._align_series(self._moex["rgbi_r5"], idx) if "rgbi_r5" in self._moex.columns else np.zeros(n, dtype=np.float32)
            rf_d = self._align_series(self._macro["moex_rusfar_d20"], idx) if "moex_rusfar_d20" in self._macro.columns else np.zeros(n, dtype=np.float32)
            liq = np.clip(rgbi / 0.03 - rf_d / 2.5, -1.0, 1.0).astype(np.float32)
        elif mkt == "CRYPTO" and "stablecoin_r30" in self._macro.columns:
            st30 = self._align_series(self._macro["stablecoin_r30"], idx)
            fed_liq = (
                self._align_series(self._macro["fred_net_liq_r20"], idx, shift_days=1)
                if "fred_net_liq_r20" in self._macro.columns
                else np.zeros(n, dtype=np.float32)
            )
            liq = np.clip(st30 / 0.05 + 0.25 * (fed_liq / 0.03), -1.0, 1.0).astype(np.float32)
        elif not self._macro.empty and "credit_spread_20d" in self._macro.columns:
            cr = self._align_series(self._macro["credit_spread_20d"], idx, shift_days=g_shift)
            yc = self._align_series(self._macro["yc_10y3m_d20"], idx, shift_days=g_shift) if "yc_10y3m_d20" in self._macro.columns else np.zeros(n, dtype=np.float32)
            hy_z = self._align_series(self._macro["fred_hy_oas_z60"], idx, shift_days=g_shift) if "fred_hy_oas_z60" in self._macro.columns else np.zeros(n, dtype=np.float32)
            fed_liq = self._align_series(self._macro["fred_net_liq_r20"], idx, shift_days=g_shift) if "fred_net_liq_r20" in self._macro.columns else np.zeros(n, dtype=np.float32)
            liq = np.clip(cr / 0.025 + 0.3 * yc / 0.5 - 0.25 * (hy_z / 2.5) + 0.25 * (fed_liq / 0.03), -1.0, 1.0).astype(np.float32)
        else:
            liq = np.zeros(n, dtype=np.float32)

        # 3. flow_crowd_c in [-1, +1]
        flow = np.zeros(n, dtype=np.float32)
        if mkt in ("US", "ETFS"):
            s = self._finra.get(a_tbl) or self._finra.get(a_up)
            if s is not None:
                flow = self._align_series(s, idx, limit=5)
        elif mkt == "RUS":
            s = self._moex_micro.get(a_up)
            if s is not None:
                flow = self._align_series(s, idx, limit=5)
        elif mkt == "CRYPTO":
            s = self._crypto_ofi.get(a_up)
            if s is None:
                s = self._perp.get(a_up)
            if s is not None:
                flow = self._align_series(s, idx, limit=5)
            elif "crypto_fng_d14" in self._macro.columns:
                flow = np.clip(self._align_series(self._macro["crypto_fng_d14"], idx) / 35.0, -1.0, 1.0).astype(np.float32)
        else:
            s = self._cot.get(a_up)
            if s is None and len(a_up) == 6:
                inv = a_up[3:] + a_up[:3]
                if inv in self._cot:
                    s = -self._cot[inv]
            if s is not None:
                flow = self._align_series(s, idx, limit=15)

        # 4. event_risk_f in [0, 1]
        ev = self._event_prox(a_up, mkt, idx)

        return {
            "macro_stress_c": stress.astype(np.float32),
            "liq_credit_c": liq.astype(np.float32),
            "flow_crowd_c": flow.astype(np.float32),
            "event_risk_f": ev.astype(np.float32),
        }


_DEFAULT_STORE: dict[tuple[str, bool], MacroContextStore] = {}


def get_store(db_path: str | None = None) -> MacroContextStore:
    low_ram = os.environ.get("ATRATUS_LOW_RAM") == "1" and "PYTEST_CURRENT_TEST" not in os.environ
    key = (os.path.abspath(db_path or DB_PATH), low_ram)
    st = _DEFAULT_STORE.get(key)
    if st is None:
        st = MacroContextStore(key[0])
        _DEFAULT_STORE[key] = st
    return st


def clear_store() -> None:
    _DEFAULT_STORE.clear()
