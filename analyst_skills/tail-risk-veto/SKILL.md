---
name: tail-risk-veto
title: Taleb Tail-Risk & Stress Veto
description: Defensive conviction throttle during elevated VIX, correlation spikes, or volatility regime expansion.
markets: [ALL]
triggers: [high_vol]
priority: 30
enabled: true
---

- Elevated stress detected (high VIX, cross-asset correlation spike, or expanding 20d/60d volatility): correlations converge toward 1 and idiosyncratic fundamentals temporarily lose predictive power.
- Downgrade directional conviction by at least 1 level (never emit conviction 5) unless at least 3 independent evidence blocks agree with zero contradicting risk flags.
- Explicitly name the invalidation level and prefer flat when price is extended far from mean on low path efficiency.
