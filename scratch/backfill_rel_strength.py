import sys
sys.path.insert(0, ".")
import sqlite3
import datetime as dt
import pandas as pd
from core import rel_strength as rs

con = sqlite3.connect(rs.DB_PATH)
members = rs.groups()
rs._ensure(con)

# Months to backfill: from 2025-10 to 2026-08
months = pd.period_range("2025-10", "2026-08", freq="M")
print(f"Backfilling {len(months)} months...")

for m in months:
    m_str = str(m)
    # Check if already present
    row = con.execute("SELECT 1 FROM rel_strength WHERE month = ? LIMIT 1", (m_str,)).fetchone()
    if row:
        print(f"Month {m_str} already exists, skipping")
        continue
        
    print(f"Generating snapshot for {m_str}...")
    rows = rs.snapshot(m_str, con, members)
    if not rows:
        print(f"No rows for {m_str}")
        continue
        
    stamp = f"{m_str}-28T18:00:00"
    con.executemany("INSERT OR REPLACE INTO rel_strength (month, asset, grp, score, rank, n, third, close, written_at, value) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [(r["month"], r["asset"], r["grp"], r["score"], r["rank"], r["n"],
                      r["third"], r["close"], stamp, r["value"]) for r in rows])
    
    # Book size
    found = rs.book_size(con, members, until=m.end_time)
    con.executemany("INSERT OR REPLACE INTO rel_strength_size VALUES (?,?,?,?,?)",
                    [(m_str, g, s["scale"], s["har_now"], s["har_median"]) for g, s in found.items()])
    con.commit()
    print(f"  Inserted {len(rows)} rows for {m_str}")

con.close()

# Evaluate new paper record
print("\nRe-evaluating paper record:")
p = rs.paper()
print("Months scored:", len(p["months"]))
print("Total summary:", p["total"])
for m in p["months"][-5:]:
    print(f"Month {m['month']}: excess {m['excess']*100:+.2f}%, running={m.get('running')}")
