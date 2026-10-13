"""The index an asset's relative strength is measured against."""

GROUP_BENCH = {"MOEX": "IMOEX", "EUROPE": "DAX", "CRYPTO": "BTC"}
# Markets that close hours before the benchmark on the same date: the benchmark's
# bar for day d would carry news from after the asset's own close (async close).
EARLY_CLOSE = {"NIKKEI", "HANGSENG", "KOSPI", "ASX200", "NIFTY", "SHANGHAI"}
EARLY_SUFFIXES = (".KS", ".KQ", ".T", ".HK", ".SS", ".SZ", ".NS", ".BO", ".AX", ".TW")


def benchmark_of(asset):
    from config import FULL_ASSET_MAP, RADAR_GROUPS
    if asset in EARLY_CLOSE or str(FULL_ASSET_MAP.get(asset, "")).upper().endswith(EARLY_SUFFIXES):
        return None
    for group, members in RADAR_GROUPS.items():
        if asset in members:
            if group in GROUP_BENCH:
                b = GROUP_BENCH[group]
            elif group.startswith("US ") or group == "INDICES & MACRO":
                b = "SP500"
            else:
                return None
            return None if b == asset else b
    return None


def with_bench(df, bench_df):
    out = df.copy()
    close = bench_df["close"]
    out["bench"] = close.reindex(out.index).ffill(limit=5)
    return out
