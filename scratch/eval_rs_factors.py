import sys
sys.path.insert(0, ".")
import sqlite3
import pandas as pd
import numpy as np
from core import rel_strength as rs

con = sqlite3.connect(rs.DB_PATH)
members = rs.groups()

# Collect monthly closes for all assets
since = "2018-01-01"
closes = {}
print("Loading closes...")
for a, g in members.items():
    s = rs._month_closes(con, a, since)
    if len(s) > 14:
        closes[a] = s

print(f"Loaded {len(closes)} assets with history")

months = pd.period_range("2020-01", "2026-09", freq="M")

# Benchmark: Baseline (raw mom12_1)
results_base = []
results_enhanced = []

for m in months:
    nxt = m + 1
    # Build candidate table
    rows = []
    for a, s in closes.items():
        g = members[a]
        p0 = s.get(m)
        p1 = s.get(m - 1)
        p3 = s.get(m - 3)
        p6 = s.get(m - 6)
        p12 = s.get(m - 12)
        pnxt = s.get(nxt)
        if any(x is None or x <= 0 for x in (p0, p1, p12, pnxt)):
            continue
        
        # 12-1 momentum
        mom12 = p1 / p12 - 1.0
        # 6-1 momentum
        mom6 = p1 / (p6 if p6 else p12) - 1.0
        # 1M short term return (skip month)
        r_skip = p0 / p1 - 1.0
        # 3M momentum
        mom3 = p0 / (p3 if p3 else p1) - 1.0
        
        # Next month forward return
        r_fwd = pnxt / p0 - 1.0
        
        rows.append({
            "asset": a,
            "grp": g,
            "mom12": mom12,
            "mom6": mom6,
            "r_skip": r_skip,
            "mom3": mom3,
            "r_fwd": r_fwd
        })
        
    df = pd.DataFrame(rows)
    if df.empty:
        continue
        
    # Group-wise evaluation
    for g, grp_df in df.groupby("grp"):
        if len(grp_df) < rs.MIN_GROUP:
            continue
            
        n = len(grp_df)
        k = max(2, n // 3)
        
        # 1. Baseline: rank purely by mom12
        b_sorted = grp_df.sort_values("mom12", ascending=False).reset_index(drop=True)
        top_b = b_sorted.iloc[:k]["r_fwd"].mean()
        avg = grp_df["r_fwd"].mean()
        excess_b = top_b - avg
        results_base.append({"month": str(nxt), "grp": g, "excess": excess_b})
        
        # 2. Enhanced Quality Momentum:
        # High mom12 & mom6, but penalize excessive last-month blowoff (r_skip > 0.15)
        # Composite score = rank(mom12) * 0.45 + rank(mom6) * 0.35 - rank(r_skip) * 0.20
        r_m12 = grp_df["mom12"].rank(pct=True)
        r_m6 = grp_df["mom6"].rank(pct=True)
        r_rev = grp_df["r_skip"].rank(pct=True)
        
        composite = 0.50 * r_m12 + 0.35 * r_m6 - 0.25 * r_rev
        grp_enh = grp_df.assign(score=composite).sort_values("score", ascending=False).reset_index(drop=True)
        top_e = grp_enh.iloc[:k]["r_fwd"].mean()
        excess_e = top_e - avg
        results_enhanced.append({"month": str(nxt), "grp": g, "excess": excess_e})

df_b = pd.DataFrame(results_base)
df_e = pd.DataFrame(results_enhanced)

print("\n--- BASELINE (12-1 raw momentum) ---")
print("Mean monthly excess:", round(df_b["excess"].mean() * 100, 2), "%")
print("Positive months %:", round((df_b.groupby("month")["excess"].mean() > 0).mean() * 100, 1), "%")
print("By group excess:")
for g, x in df_b.groupby("grp"):
    print(f"  {g:12s}: {x['excess'].mean()*100:+.2f}%")

print("\n--- ENHANCED QUALITY MOMENTUM (12-1 + 6-1 - 1M reversal penalty) ---")
print("Mean monthly excess:", round(df_e["excess"].mean() * 100, 2), "%")
print("Positive months %:", round((df_e.groupby("month")["excess"].mean() > 0).mean() * 100, 1), "%")
print("By group excess:")
for g, x in df_e.groupby("grp"):
    print(f"  {g:12s}: {x['excess'].mean()*100:+.2f}%")
