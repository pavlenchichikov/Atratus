---
name: macro-rate-day
title: Central Bank & Macro Event Playbook
description: Risk-aware protocol around CBR, FOMC, and major CPI/inflation releases.
markets: [ALL]
triggers: [macro_event]
priority: 22
enabled: true
---

- Before a scheduled CBR / FOMC rate decision or CPI print, cap conviction at 2 unless the signal is strictly idiosyncratic and insulated from rate sensitivity.
- Focus on rate-sensitive sectors (banks, real estate, long-duration tech, gold, FX) and explicitly note what macro surprise would invalidate the thesis.
- Separate initial headline whipsaw from confirmed post-decision close (clv_1 and breadth_positive_20d_pct).
