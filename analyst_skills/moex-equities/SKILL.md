---
name: moex-equities
title: MOEX Equities Playbook
description: Dividend gap, FX exporter sensitivity, Smart-Lab context, and local liquidity checks for Russian equities.
markets: [RUS]
triggers: []
priority: 20
enabled: true
---

- Check dividend calendar and ex-dividend gap risk: never mistake a scheduled dividend drop for fundamental breakdown.
- Distinguish FX-earning exporters (oil, gas, metals, fertilizers) from domestic RUB earners (banks, retail, IT, telecoms) when USD/RUB or Brent moves sharply.
- Verify volume_vs_20 and turnover: on second/third-tier MOEX names, thin-tape spikes frequently mean-revert; downgrade conviction when turnover is weak.
- Cross-check whether the move is broad MOEX index repricing (benchmark_ret_1 / benchmark_ret_20) versus an idiosyncratic company catalyst.
