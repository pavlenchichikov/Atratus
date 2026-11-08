import sys
sys.path.insert(0, ".")
import sqlite3
import pandas as pd
import numpy as np
from core import rel_strength as rs

con = sqlite3.connect(rs.DB_PATH)
members = rs.groups()

# Test across 2022-2026
months = pd.period_range("2022-01", "2026-09", freq="M")
since = "2020-01-01"

# Load closes
closes = {}
for a, g in members.items():
    s = rs._month_closes(con, a, since)
    if len(s) > 14:
        closes[a] = s

print(f"Loaded {len(closes)} assets")

# Compare:
# 1. Baseline: score = p1/p12 - 1
# 2. Vol-Adjusted: score = (p1/p12 - 1) / (std_12 + 1e-4)
# 3. Quality: 0.7 * rank(mom12) + 0.3 * rank(mom6) - 0.15 * rank(jump_1m)

b_results = []
v_results = []
q_results = []

for m in months:
    nxt = m + 1
    rows = []
    for a, s in closes.items():
        g = members[a]
        p0 = s.get(m)
        p1 = s.get(m - 1)
        p6 = s.get(m - 6)
        p12 = s.get(m - 12)
        pnxt = s.get(nxt)
        if any(x is None or x <= 0 for x in (p0, p1, p12, pnxt)):
            continue
        
        # Returns history over past 12 months
        sub_s = s.loc[(s.index >= m - 12) & (s.index <= m - 1)]
        pcts = sub_s.pct_change().dropna()
        vol12 = pcts.std() if len(pcts) >= 6 else 0.05
        
        mom12 = p1 / p12 - 1.0
        mom6 = (p1 / p6 - 1.0) if p6 else mom12
        r_skip = p0 / p1 - 1.0
        r_fwd = pnxt / p0 - 1.0
        
        rows.append({
            "asset": a, "grp": g, "mom12": mom12, "mom6": mom6,
            "r_skip": r_skip, "vol12": vol12, "r_fwd": r_fwd
        })
        
    df = pd.DataFrame(rows)
    for g, part in df.groupby("grp"):
        if len(part) < rs.MIN_GROUP:
            continue
        k = max(2, len(part) // 3)
        avg = part.r_fwd.mean()
        
        # 1. Baseline
        top_b = part.sort_values("mom12", ascending=False).iloc[:k].r_fwd.mean()
        b_results.append(top_b - avg)
        
        # 2. Vol-Adjusted Sharpe
        part = part.assign(sharpe = part.mom12 / (part.vol12 + 0.02))
        top_v = part.sort_values("sharpe", ascending=False).iloc[:k].r_fwd.mean()
        v_results.append(top_v - avg)
        
        # 3. Quality composite
        key = 0.65 * part.mom12.rank(pct=True) + 0.35 * part.mom6.rank(pct=True) - 0.20 * (part.r_skip > 0.15).astype(float)
        top_q = part.assign(k=key).sort_values("k", ascending=False).iloc[:k].r_fwd.mean()
        q_results.append(top_q - avg)

print(f"Tested {len(months)} months (2022-2026):")
print("1. Baseline (Raw 12-1):     mean = %+.2f%%, win_rate = %.1f%%" % 
      (np.mean(b_results)*100, np.mean([x>0 for x in b_results])*100))
print("2. Vol-Adjusted Sharpe:     mean = %+.2f%%, win_rate = %.1f%%" % 
      (np.mean(v_results)*100, np.mean([x>0 for x in v_results])*100))
print("3. Quality Composite (M+Q): mean = %+.2f%%, win_rate = %.1f%%" % 
      (np.mean(q_results)*100, np.mean([x>0 for x in q_results])*100))
