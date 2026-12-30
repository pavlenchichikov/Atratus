import sqlite3

import numpy as np
import pandas as pd

from core import session_split as ss


def _today(market, target, n=20, calm=True):
    q = (np.arange(n) + 1) / n
    return pd.DataFrame({"date": pd.Timestamp("2026-10-23"), "market": market, "target": target,
                         "asset": [f"S{k}" for k in range(n)], "prob": q, "q": q,
                         "size_q": np.r_[np.full(n - 1, 0.5), 0.1], "calm": calm})


def test_rules_pick_the_right_tail_and_filter():
    t = pd.concat([_today("EU", "overnight"), _today("RUS", "day"), _today("RUS", "overnight"),
                   _today("RUS", "intraday"), _today("US", "overnight", calm=False)])
    calls = ss.apply_rules(t)
    by = {(c[1], c[2]): sorted(x[3] for x in calls if (x[1], x[2]) == (c[1], c[2])) for c in calls}
    assert by[("EU", "overnight")] == ["S18", "S19"]               # BUY the top 10% (q > 0.9)
    assert by[("RUS", "day")] == ["S0", "S1"]                       # SELL the bottom 10%
    assert by[("RUS", "overnight")] == ["S19"]                      # top 10% AND smallest predicted move
    assert ("RUS", "intraday") not in by                            # no bottom name has a big predicted move
    assert ("US", "overnight") not in by                            # not a calm-market day
    assert all(c[4] == "SELL" for c in calls if c[1] == "RUS" and c[2] == "day")


def _panel():
    idx = pd.bdate_range("2026-10-19", periods=3)
    C = pd.DataFrame({"A": [100.0, 102.0, 101.0], "B": [100.0, 99.0, 98.0], "C": [100.0, 100.0, 103.0]}, index=idx)
    O = pd.DataFrame({"A": [100.0, 101.0, 103.0], "B": [100.0, 99.5, 99.0], "C": [100.0, 100.0, 100.0]}, index=idx)
    lr = lambda x: np.log(x)
    return {"C": C, "O": O, "on": lr(O / C.shift(1)), "id": lr(C / O), "r": lr(C / C.shift(1)),
            "M": C.notna() & O.notna()}


def test_score_rows_uses_the_next_bar_and_the_same_side_baseline():
    log = pd.DataFrame({"date": ["2026-10-20"] * 3 + ["2026-10-21"], "market": "EU",
                        "target": ["overnight", "intraday", "day", "day"], "asset": ["A", "A", "B", "A"],
                        "side": ["BUY", "SELL", "SELL", "BUY"], "prob": 0.9, "q": 0.95})
    s = ss.score_rows(log, {"EU": _panel()}).set_index("target")
    # overnight 10-20 -> 10-21: A opens 103 over the 102 close (BUY right); B and C open flat: not scored
    assert s.loc["overnight", "right"] == 1 and abs(s.loc["overnight", "ret"] - np.log(103 / 102)) < 1e-12
    assert s.loc["overnight", "base"] == 1.0
    assert s.loc["intraday", "right"] == 1                          # A: 103 -> 101 in the session, SELL right
    assert s.loc["day", "right"] == 1 and abs(s.loc["day", "base"] - 2 / 3) < 1e-12   # A and B fell, C rose
    assert len(s) == 3                                              # 10-21 has no next bar yet


def test_record_logs_each_market_once_a_day(tmp_path, monkeypatch):
    path = str(tmp_path / "m.db")
    monkeypatch.setattr(ss, "_meta", lambda: {"trained": "2026-10-24"})
    monkeypatch.setattr(ss, "stale", lambda meta=None: False)
    monkeypatch.setattr(ss, "score_today", lambda db_path=None: _today("EU", "overnight"))
    monkeypatch.setattr(ss, "refresh_hourly", lambda log=None: None)
    monkeypatch.setattr(ss, "refresh_rates", lambda db_path=None, log=None: None)
    monkeypatch.setattr(ss, "refresh_cot", lambda db_path=None, log=None: None)
    day, n = ss.record(path, log=None)
    assert day == "2026-10-23" and n == 2
    assert ss.record(path, log=None)[1] == 0
    calls = ss.latest(path)
    assert calls[0]["market"] == "EU" and calls[0]["assets"] == ["S19", "S18"]
    with sqlite3.connect(path) as con:
        every = con.execute(f"SELECT count(*), sum(strong), min(side) FROM {ss.TABLE_ALL}").fetchone()
    assert every == (20, 2, "BUY")                                  # every scored name, the 2 rule calls strong


def _db(tmp_path, opens):
    path = str(tmp_path / "f.db")
    days = pd.bdate_range("2025-01-01", periods=40)
    with sqlite3.connect(path) as con:
        for a, op in opens.items():
            closes = 100 + np.arange(40.0)
            o = op(closes)
            con.execute(f'CREATE TABLE "{a.lower()}" (Date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)')
            con.executemany(f'INSERT INTO "{a.lower()}" VALUES (?,?,?,?,?,?)',
                            [(str(d.date()), oo, c, c, c, 1.0) for d, oo, c in zip(days, o, closes)])
    return path


def test_frames_drop_stale_eu_opens_and_blank_ru_gaps(tmp_path, monkeypatch):
    stale = lambda c: np.r_[c[0], c[:-1]]                            # open == previous close every day
    fresh = lambda c: c - 0.5
    path = _db(tmp_path, {"STALE": stale, "FRESH": fresh})
    monkeypatch.setattr(ss.hr, "members", lambda: {"STALE": "EU", "FRESH": "EU"})
    monkeypatch.setattr(ss.hr, "_bars", lambda con, a: pd.read_sql(
        f'SELECT * FROM "{a.lower()}"', con, parse_dates=["Date"]).set_index("Date"))
    assert list(ss.frames(path, "EU")["C"].columns) == ["FRESH"]
    gap = lambda c: np.r_[c[:20] - 0.5, c[20] * 0.85, c[21:] - 0.5]   # a 15% overnight drop on day 20
    path = _db(tmp_path / "..", {"GAP": gap}) if False else _db(tmp_path.parent / (tmp_path.name + "r"), {"GAP": gap}) \
        if (tmp_path.parent / (tmp_path.name + "r")).mkdir() is None else None
    monkeypatch.setattr(ss.hr, "members", lambda: {"GAP": "RUS"})
    p = ss.frames(path, "RUS")
    assert np.isnan(p["on"]["GAP"].iloc[20]) and not p["M"]["GAP"].iloc[20]
    assert p["M"]["GAP"].iloc[21]


def test_by_asset_covers_every_logged_name_with_its_record(tmp_path):
    path = str(tmp_path / "m.db")
    with sqlite3.connect(path) as con:
        ss._ensure(con)
        con.executemany(f"INSERT INTO {ss.TABLE_ALL} VALUES (?,?,?,?,?,?,?,?,?)", [
            ("2026-10-21", "EU", "overnight", "A", "BUY", 0.9, 0.95, 1, "x"),
            ("2026-10-22", "EU", "overnight", "A", "BUY", 0.6, 0.55, 0, "x"),
            ("2026-10-22", "EU", "overnight", "B", "BUY", 0.4, 0.30, 0, "x"),
            ("2026-10-22", "RUS", "day", "C", "SELL", 0.1, 0.05, 1, "x")])
    s = pd.DataFrame({"date": ["2026-10-21"], "market": "EU", "target": "overnight", "asset": ["A"], "side": "BUY",
                      "strong": [1], "ret": [0.01], "right": [1]})
    out = ss.by_asset(path, scored_df=s)
    assert list(out) == ["A", "B", "C"]                              # by market, then confidence
    assert out["A"]["today"][0]["date"] == "2026-10-22" and abs(out["A"]["today"][0]["conf"] - 0.55) < 1e-9
    assert (out["A"]["correct"], out["A"]["missed"], out["A"]["strong_calls"], out["A"]["strong_correct"]) == (1, 0, 1, 1)
    assert out["B"]["calls"] == 0 and out["B"]["acc"] is None
    assert out["C"]["today"][0]["strong"] == 1 and abs(out["C"]["today"][0]["conf"] - 0.95) < 1e-9   # SELL: 1 - q


def test_hourly_inputs_from_moex_bars(tmp_path):
    path = str(tmp_path / "i.db")
    # 2026-10-23 MSK: main session 07..15 UTC, evening 16..17 UTC; closes 100, 101, ..., 110
    bars = [("SBER", "2026-10-23T%02d:00:00+00:00" % hh, 100.0 + k - 0.5, 100.0 + k + 1, 100.0 + k - 1, 100.0 + k, 10.0)
            for k, hh in enumerate(range(7, 18))]
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE bars_1h (asset TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        con.executemany("INSERT INTO bars_1h VALUES (?,?,?,?,?,?,?)", bars)
    idx = pd.DatetimeIndex(["2026-10-22", "2026-10-23"])
    H = ss.hourly(["SBER", "GAZP"], idx, path)
    d = pd.Timestamp("2026-10-23")
    assert abs(H["h_last1"].loc[d, "SBER"] - np.log(110 / 109)) < 1e-12
    assert abs(H["h_last3"].loc[d, "SBER"] - np.log(110 / 107)) < 1e-12
    assert abs(H["eve"].loc[d, "SBER"] - np.log(110 / 108)) < 1e-12          # close vs the 15:00 UTC bar's close
    assert abs(H["aft"].loc[d, "SBER"] - np.log(108 / 105)) < 1e-12
    assert abs(H["vwap"].loc[d, "SBER"] - np.log(110 / 105)) < 1e-12         # equal volumes: VWAP = mean close
    assert H["hi_pos"].loc[d, "SBER"] == 1.0 and H["lo_pos"].loc[d, "SBER"] == 0.0
    assert np.isnan(H["h_last1"].loc[pd.Timestamp("2026-10-22"), "SBER"]) and H["h_last1"]["GAZP"].isna().all()


def test_columns_per_market_and_target():
    assert ss.VERSION == 4 and abs(ss.W_TREE - 0.75) < 1e-9
    ru, us, fx, cr = ss.columns("RUS"), ss.columns("US"), ss.columns("FOREX"), ss.columns("CRYPTO")
    assert fx == ss.FEATS and cr == ss.FEATS
    assert ru[:18] == ss.FEATS[:18] and ru[-6:] == ss.FEATS[18:]
    assert us[:18] == ss.FEATS[:18] and us[-6:] == ss.FEATS[18:]
    assert set(ss.HOURLY) <= set(ru) and "clv1" in ru and "clv1" in us
    on = [ru[k] for k in ss.target_cols("RUS", "overnight")]
    intra = [ru[k] for k in ss.target_cols("RUS", "intraday")]
    day = [ru[k] for k in ss.target_cols("RUS", "day")]
    assert "liqz1" in on and "liqz1" in day and "liqz1" not in intra
    assert "idio1" in intra and "ibs_r1" in day and "h_last1" in day
    us_on = [us[k] for k in ss.target_cols("US", "overnight")]
    us_day = [us[k] for k in ss.target_cols("US", "day")]
    assert "clv1" in us_on and "clv1" not in us_day and "on250" in us_day
    eu_day = [ss.columns("EU")[k] for k in ss.target_cols("EU", "day")]
    assert "clv1" in eu_day and "liqz1" in eu_day and "idio1" in eu_day and "on250" not in eu_day
    cm_on = [ss.columns("COMMOD")[k] for k in ss.target_cols("COMMOD", "overnight")]
    cm_day = [ss.columns("COMMOD")[k] for k in ss.target_cols("COMMOD", "day")]
    assert "cot_net" in cm_day and "cot_net" not in cm_on and "idio1" in cm_on


def test_tree_inputs_preserve_native_nan_for_lgb_and_median_for_et():
    row = np.array([[np.nan, 0.8, np.nan, 0.01, -0.02, 0.03, np.nan, -0.05, 4.0]], dtype=np.float32)
    x_lgb, x_et = ss._tree_inputs(row, "US")
    assert np.isnan(x_lgb[0, 0]) and np.isnan(x_lgb[0, 2])
    assert x_lgb[0, -3] == 0.0                                       # state NaN zeroed
    assert np.allclose(x_et[0, :3], [0.5, 0.8, 0.5])                 # missing ranks imputed to neutral 0.5
    assert x_et[0, -3] == 0.0
    fx_lgb, fx_et = ss._tree_inputs(row, "FOREX")
    assert fx_lgb[0, 0] == 0.0 and fx_et[0, 0] == 0.0


def test_cot_frames_enforce_post_friday_causal_lag(tmp_path):
    path = str(tmp_path / "cot.db")
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE cot (asset TEXT, report_date TEXT, available_date TEXT, "
                    "open_interest REAL, noncomm_long REAL, noncomm_short REAL)")
        # Report dated Tuesday 2026-10-13, released Friday 2026-10-16 15:30 ET -> available on Monday 2026-10-19
        con.execute("INSERT INTO cot VALUES ('GOLD', '2026-10-13', '2026-10-16', 1000, 700, 300)")
    idx = pd.bdate_range("2026-10-15", periods=4)                    # Thu 15, Fri 16, Mon 19, Tue 20
    C = pd.DataFrame({"GOLD": [2600.0, 2610.0, 2620.0, 2630.0], "SILVER": [30.0] * 4}, index=idx)
    cf = ss.cot_frames(C, path)
    assert np.isnan(cf["cot_net"].loc["2026-10-16", "GOLD"])         # Friday bar cannot peek at 15:30 ET release
    assert abs(cf["cot_net"].loc["2026-10-19", "GOLD"] - 0.4) < 1e-12
    assert cf["cot_net"]["SILVER"].isna().all()


def test_two_sided_groups_call_both_tails_and_every_name_by_rank():
    calls = ss.apply_rules(pd.concat([_today("CRYPTO", "day"), _today("COMMOD", "overnight"), _today("FOREX", "day")]))
    by = {(c[1], c[4]): sorted(x[3] for x in calls if (x[1], x[4]) == (c[1], c[4])) for c in calls}
    assert by[("CRYPTO", "BUY")] == ["S18", "S19"] and by[("CRYPTO", "SELL")] == ["S0", "S1"]
    assert by[("COMMOD", "BUY")] == ["S19"]                         # top 10% AND the smallest predicted move
    assert by[("COMMOD", "SELL")] == ["S0"]                          # bottom 5% on a calm-market day
    assert by[("FOREX", "BUY")] == ["S19"] and by[("FOREX", "SELL")] == ["S0", "S1"]   # top 5% + small move / bottom 10%
    assert ss.call_side("CRYPTO", "day", 0.7) == "BUY" and ss.call_side("FOREX", "day", 0.3) == "SELL"
    assert ss.call_side("EU", "day", 0.8) == "BUY" and ss.call_side("EU", "day", 0.2) == "SELL"
    assert ss.call_side("RUS", "overnight", 0.1) == "BUY"           # a part with a side keeps it at any rank
    z = ss._cs_z([0.40, 0.50, 0.60])
    assert z.shape == (3,) and z[2] > 1.0 and z[0] < -1.0 and abs(z[1]) < 1e-6


def test_currency_model_pieces(tmp_path, monkeypatch):
    idx = pd.bdate_range("2026-01-01", periods=6)
    C = pd.DataFrame({"EURUSD": [1.10, 1.11, 1.12, 1.13, 1.14, 1.15], "USDJPY": [150.0, 151, 152, 153, 154, 155],
                      "EURJPY": [165.0] * 6}, index=idx)
    X = ss.currencies(C)
    assert list(X.columns) == ["EUR", "JPY"] and abs(X["JPY"].iloc[0] - 1 / 150) < 1e-15   # crosses are not currencies
    assert np.allclose(ss.pair_scores(["EURJPY", "USDJPY", "EURCHF"], {"EUR": 0.7, "JPY": 0.4, "USD": 0.5}),
                       [0.3, 0.1, np.nan], equal_nan=True)
    path = str(tmp_path / "r.db")

    class R:                                                         # a BIS csv reply
        text = "REF_AREA,TIME_PERIOD,OBS_VALUE\nUS,2025-12-01,4.0\nXM,2025-12-01,2.0\nJP,2025-12-01,0.5\nZZ,2025-12-01,9\n" + "".join("%s,2025-12-0%d,%s\n" % (a, d, v) for d in (2, 3) for a, v in (("US", 4.0), ("XM", 2.0), ("JP", 0.5)))
    import net
    monkeypatch.setattr(net, "http_get", lambda url, **kw: R())
    ss.refresh_rates(path, log=None)
    rt = ss.rates(path)
    assert rt.loc["2025-12-01"].to_dict() == {"EUR": 2.0, "JPY": 0.5, "USD": 4.0}
    ranks, _ = ss.currency_frames({"C": C}, path)
    assert ranks["carry"].iloc[-1].to_dict() == {"EUR": 1.0, "JPY": 0.5}         # EUR -2.0 vs JPY -3.5 over the Fed


def test_refresh_rates_logs_clear_fallback_on_bis_503_html(tmp_path, monkeypatch):
    import net

    path = str(tmp_path / "r503.db")

    class GoodReply:
        status_code = 200
        text = "REF_AREA,TIME_PERIOD,OBS_VALUE\nUS,2025-12-01,4.0\nUS,2025-12-02,4.0\nUS,2025-12-03,4.0\n"

    class DownReply:
        status_code = 503
        text = "<html><body>503 Service Unavailable</body></html>"

    monkeypatch.setattr(net, "http_get", lambda url, **kw: GoodReply())
    ss.refresh_rates(path, log=None)

    logs = []
    monkeypatch.setattr(net, "http_get", lambda url, **kw: DownReply())
    ss.refresh_rates(path, log=logs.append)
    assert len(logs) == 1
    assert "HTTP 503" in logs[0]
    assert "keeping stored cb_rates through 2025-12-03" in logs[0]
    rt = ss.rates(path)
    assert list(rt.index.strftime("%Y-%m-%d")) == ["2025-12-01", "2025-12-02", "2025-12-03"]


def test_vs_old_compares_both_on_the_same_names_and_days(tmp_path):
    db = str(tmp_path / "m.db")
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, sig_shown TEXT, actual_next_ret REAL)")
        con.executemany("INSERT INTO prediction_log VALUES (?,?,?,?)",
                        [("d1", "A", "BUY", 0.01), ("d1", "B", "SELL", 0.02), ("d1", "C", "WAIT", -0.01),
                         ("d1", "Z", "BUY", 0.01)])
    new = pd.DataFrame({"date": "d1", "market": "RUS", "target": "day", "asset": ["A", "B", "C"],
                        "side": "SELL", "strong": [1, 0, 0], "ret": [0.01, 0.02, -0.01], "right": [0, 0, 1],
                        "base": 1 / 3})
    allm, rus = ss.vs_old(db, scored_df=new)
    assert allm["market"] == "All markets" and rus["market"] == "RUS"
    assert rus["old"]["calls"] == 2 and rus["old"]["acc"] == 0.5          # WAIT skipped, Z not on the page
    assert abs(rus["old"]["base"] - 0.5) < 1e-9                           # 2 of 3 up: BUY 2/3, SELL 1/3
    assert rus["new"]["calls"] == 2 and rus["new"]["acc"] == 0            # C dropped: the old one waited
    assert rus["strong"]["calls"] == 1


def test_blend_trees_weights_boosted_heads_higher_than_extratrees():
    p_l = np.array([0.8, 0.2])
    p_e = np.array([0.2, 0.8])
    p_h = np.array([0.7, 0.3])
    p_cbh = np.array([0.75, 0.25])
    p_cbc = np.array([0.85, 0.15])
    b5 = ss._blend_trees(p_l, p_e, p_h, p_cbh, p_cbc)
    expected5 = 0.30 * p_l + 0.05 * p_e + 0.25 * p_h + 0.20 * p_cbh + 0.20 * p_cbc
    assert np.allclose(b5, expected5)
    assert np.allclose(ss._blend_trees(p_l, p_e, p_h), 0.45 * p_l + 0.10 * p_e + 0.45 * p_h)
    assert np.allclose(ss._blend_trees(p_l, p_e), 0.80 * p_l + 0.20 * p_e)


def test_high_conviction_side_gates_noisy_middle_and_flips_rus_top_tail():
    assert ss.high_conviction_side("RUS", "day", 0.95) == "BUY"
    assert ss.high_conviction_side("RUS", "day", 0.05) == "SELL"
    assert ss.high_conviction_side("RUS", "day", 0.50) == "WAIT"
    assert ss.high_conviction_side("EU", "day", 0.91) == "BUY"
    assert ss.high_conviction_side("EU", "day", 0.50) == "WAIT"
    assert ss.high_conviction_side("CRYPTO", "day", 0.08) == "SELL"
    assert ss.high_conviction_side("US", "day", 0.60) == "WAIT"
    assert ss.high_conviction_side("US", "day", 0.60, strong=1, side="BUY") == "BUY"


def test_research_config_overrides_cutoffs_rules_and_blend(tmp_path, monkeypatch):
    import json

    cfg = {
        "w_tree_by_target": {"EU:day": 0.90},
        "tree_weights_by_target": {"EU:day": [0.40, 0.00, 0.20, 0.20, 0.20]},
        "rank_cutoffs": {"EU:day": 0.25},
        "rule_overrides": {
            "EU:overnight:BUY": {"top": 0.05, "filter": "not_calm", "min_z": 1.3},
            "US:overnight:BUY": {"top": 0.10, "filter": "calm_small"},
        },
    }
    monkeypatch.setattr(ss, "MODEL_DIR", str(tmp_path))
    (tmp_path / "research_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert ss._effective_w_tree("EU", "day") == 0.90
    assert ss._effective_w_tree("RUS", "day") == ss.W_TREE
    assert ss.call_side("EU", "day", 0.30) == "BUY"
    assert ss.call_side("EU", "day", 0.20) == "SELL"
    p_l, p_e, p_h, p_cbh, p_cbc = (np.array([v]) for v in (0.8, 0.1, 0.6, 0.7, 0.9))
    b = ss._blend_trees(p_l, p_e, p_h, p_cbh, p_cbc, market="EU", target="day")
    assert abs(float(b[0]) - (0.4 * 0.8 + 0.2 * 0.6 + 0.2 * 0.7 + 0.2 * 0.9)) < 1e-12

    eu = _today("EU", "overnight", calm=False)
    eu["z"] = np.linspace(-1.5, 1.5, len(eu))
    us = _today("US", "overnight", calm=True)
    us["size_q"] = np.r_[np.full(len(us) - 1, 0.8), 0.2]
    calls = ss.apply_rules(pd.concat([eu, us]))
    assert [(c[1], c[3]) for c in calls] == [("EU", "S19"), ("US", "S19")]


def test_apply_rules_supports_causal_bar_filters_and_extra_rules(tmp_path, monkeypatch):
    import json

    cfg = {
        "extra_rules": [["US", "day", "SELL", "small_r1_neg"]],
        "rule_overrides": {
            "EU:day:BUY": {"top": 0.10, "filter": "clv_hi"},
            "EU:overnight:BUY": {"top": 0.10, "filter": "mk5_neg"},
            "RUS:intraday:SELL": {"top": 0.10, "filter": "r1_neg"},
            "US:overnight:BUY": {"top": 0.10, "filter": "small_on1_pos"},
            "COMMOD:overnight:BUY": {"top": 0.10, "filter": "mk1_neg"},
            "US:day:SELL": {"top": 0.10, "filter": "small_r1_neg"},
        },
    }
    monkeypatch.setattr(ss, "MODEL_DIR", str(tmp_path))
    (tmp_path / "research_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    eu_day = _today("EU", "day")
    eu_day["clv1"] = np.r_[np.full(18, 0.5), 0.2, 0.85]
    eu_on = _today("EU", "overnight")
    eu_on["mk5"] = -0.02
    rus_id = _today("RUS", "intraday")
    rus_id["r1"] = np.r_[-0.02, 0.01, np.zeros(18)]
    us_on = _today("US", "overnight")
    us_on["size_q"] = np.r_[np.full(18, 0.5), 0.1, 0.1]
    us_on["on1"] = np.r_[np.zeros(18), -0.01, 0.02]
    com_on = _today("COMMOD", "overnight")
    com_on["mk1"] = -0.01
    com_on["size_q"] = 0.5
    us_day = _today("US", "day")
    us_day["size_q"] = np.r_[0.2, 0.2, np.full(18, 0.5)]
    us_day["r1"] = np.r_[-0.01, 0.02, np.zeros(18)]

    calls = ss.apply_rules(pd.concat([eu_day, eu_on, rus_id, us_on, com_on, us_day]))
    picked = {(c[1], c[2], c[3]) for c in calls}
    assert ("EU", "day", "S19") in picked and ("EU", "day", "S18") not in picked
    assert ("EU", "overnight", "S18") in picked and ("EU", "overnight", "S19") in picked
    assert ("RUS", "intraday", "S0") in picked and ("RUS", "intraday", "S1") not in picked
    assert ("US", "overnight", "S19") in picked and ("US", "overnight", "S18") not in picked
    assert ("COMMOD", "overnight", "S18") in picked and ("COMMOD", "overnight", "S19") in picked
    assert ("US", "day", "S0") in picked and ("US", "day", "S1") not in picked


def test_hitrate_group_and_calibrated_sides_are_causal_and_every_name(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(ss, "MODEL_DIR", str(tmp_path))
    (tmp_path / "research_config.json").write_text(
        json.dumps({"extra_groups": {"EU:day": ["RANGE", "HITRATE"]}, "rank_cutoffs": {"EU:day": 0.50}}),
        encoding="utf-8",
    )
    eu_cols = [ss.columns("EU")[k] for k in ss.target_cols("EU", "day")]
    assert set(ss.HITRATE) <= set(eu_cols)

    idx = pd.bdate_range("2026-06-01", periods=70)
    rng = np.random.default_rng(42)
    rets = rng.normal(0.002, 0.01, size=(len(idx), 4))
    C = pd.DataFrame(100.0 * np.exp(rets.cumsum(axis=0)), index=idx, columns=["A", "B", "C", "D"])
    O = C.shift(1).bfill() * 0.999
    H = np.maximum(C, O) * 1.005
    L = np.minimum(C, O) * 0.995
    V = pd.DataFrame(1e6, index=idx, columns=C.columns)
    lr = lambda x: np.log(x)
    panel = {"C": C, "O": O, "H": H, "L": L, "V": V, "on": lr(O / C.shift(1)), "id": lr(C / O),
             "r": lr(C / C.shift(1)), "M": C.notna() & O.notna().shift(-1, fill_value=True), "market": "EU"}
    ef = ss.extra_frames(panel)
    assert "rup60" in ef and ef["rup60"].iloc[-1].notna().all()

    cal = {"trained_before": "2026-08-01", "targets": {"EU:day": {"dn_mom": {"weight": 0.35, "band": 0.10}}}}
    (tmp_path / "calibrator.json").write_text(json.dumps(cal), encoding="utf-8")
    db = str(tmp_path / "empty_mac.db")
    sqlite3.connect(db).close()

    frame = pd.DataFrame({
        "date": [str(idx[-1].date())] * 4,
        "market": ["EU"] * 4,
        "target": ["day"] * 4,
        "asset": ["A", "B", "C", "D"],
        "q": [0.10, 0.48, 0.52, 0.90],
    })
    sides = ss.calibrated_sides(frame, db_path=db, panels_map={"EU": panel})
    assert len(sides) == 4 and set(sides) <= {"BUY", "SELL"}
    assert sides[0] == "SELL" and sides[3] == "BUY"


def test_ordinary_rules_gate_neutral_zone_to_wait_and_score_only_active_calls(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(ss, "MODEL_DIR", str(tmp_path))
    (tmp_path / "research_config.json").write_text(
        json.dumps({
            "ordinary_rules": [
                {"market": "RUS", "target": "overnight", "side": "BUY", "top": 0.30, "filter": "mkt_bull_52"},
                {"market": "RUS", "target": "day", "side": "SELL", "top": 0.25, "filter": "mk1_neg"},
            ]
        }),
        encoding="utf-8",
    )
    idx = pd.bdate_range("2026-06-01", periods=65)
    # Positive overnight drift (>=52% up) and negative last day return (mk1 < 0)
    C = pd.DataFrame({"A": np.linspace(100, 120, 65), "B": np.linspace(100, 118, 65),
                      "C": np.linspace(100, 115, 65), "D": np.linspace(100, 125, 65)}, index=idx)
    C.iloc[-1] = C.iloc[-2] * 0.98
    O = C.shift(1).bfill() * 1.004
    O.iloc[-1] = C.iloc[-2] * 1.002
    H = np.maximum(C, O) * 1.005
    L = np.minimum(C, O) * 0.995
    V = pd.DataFrame(1e6, index=idx, columns=C.columns)
    lr = lambda x: np.log(x)
    panel = {"C": C, "O": O, "H": H, "L": L, "V": V, "on": lr(O / C.shift(1)), "id": lr(C / O),
             "r": lr(C / C.shift(1)), "M": C.notna() & O.notna(), "market": "RUS"}
    d_last = str(idx[-1].date())
    frame = pd.DataFrame({
        "date": [d_last] * 5,
        "market": ["RUS"] * 5,
        "target": ["overnight", "overnight", "day", "day", "day"],
        "asset": ["A", "D", "A", "B", "C"],
        "q": [0.50, 0.85, 0.10, 0.50, 0.60],
    })
    sides = ss.calibrated_sides(
        frame,
        panels_map={"RUS": panel},
        strong_map={(d_last, "day", "C"): "BUY"},
    )
    assert sides == ["WAIT", "BUY", "SELL", "WAIT", "BUY"]

    # score_rows skips WAIT abstentions and scores only directional BUY/SELL calls
    log_df = pd.DataFrame({
        "date": ["2026-10-20", "2026-10-20"],
        "market": ["EU", "EU"],
        "target": ["day", "day"],
        "asset": ["A", "B"],
        "side": ["WAIT", "SELL"],
        "prob": [0.5, 0.1],
        "q": [0.5, 0.1],
    })
    scored_df = ss.score_rows(log_df, {"EU": _panel()})
    assert len(scored_df) == 1 and scored_df.iloc[0]["asset"] == "B" and scored_df.iloc[0]["right"] == 1


def test_ordinary_rules_support_vol_and_z_filters(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(ss, "MODEL_DIR", str(tmp_path))
    (tmp_path / "research_config.json").write_text(
        json.dumps({
            "ordinary_rules": [
                {"market": "RUS", "target": "overnight", "side": "BUY", "top": 0.30, "filter": "lowvol35"},
                {"market": "RUS", "target": "overnight", "side": "SELL", "top": 0.30, "filter": "up60_le_42"},
                {"market": "RUS", "target": "intraday", "side": "SELL", "top": 0.30, "filter": "r1_neg", "min_z": 1.2},
                {"market": "RUS", "target": "day", "side": "BUY", "top": 0.30, "filter": "calm_lowvol50"},
                {"market": "RUS", "target": "day", "side": "SELL", "top": 0.30, "filter": "highvol65"},
            ]
        }),
        encoding="utf-8",
    )
    idx = pd.bdate_range("2025-01-01", periods=280)
    rng = np.random.default_rng(7)
    rets = pd.DataFrame({
        "LOWV": rng.normal(0.0005, 0.004, len(idx)),
        "MID": rng.normal(0.0000, 0.015, len(idx)),
        "HIV": rng.normal(-0.0020, 0.035, len(idx)),
        "FLAT": rng.normal(0.0002, 0.012, len(idx)),
    }, index=idx)
    # Calm tail over last 20 bars relative to 250d market history
    rets.iloc[-25:] *= 0.25
    C = 100.0 * np.exp(rets.cumsum())
    O = C.shift(1).bfill() * np.exp(rng.normal(0.0, 0.002, C.shape))
    # Force HIV down-fraction >= 58% over last 60 overnight legs and FLAT negative on last bar
    O.iloc[-65:, 2] = C.shift(1).iloc[-65:, 2] * 0.992
    C.iloc[-1, 1] = O.iloc[-1, 1] * 0.97
    C.iloc[-1, 2] = C.iloc[-2, 2] * 0.96
    H = np.maximum(C, O) * 1.005
    L = np.minimum(C, O) * 0.995
    V = pd.DataFrame(1e6, index=idx, columns=C.columns)
    lr = lambda x: np.log(x)
    panel = {"C": C, "O": O, "H": H, "L": L, "V": V, "on": lr(O / C.shift(1)), "id": lr(C / O),
             "r": lr(C / C.shift(1)), "M": C.notna() & O.notna(), "market": "RUS"}
    d_last = str(idx[-1].date())
    frame = pd.DataFrame({
        "date": [d_last] * 11,
        "market": ["RUS"] * 11,
        "target": ["overnight"] * 3 + ["intraday"] * 4 + ["day"] * 4,
        "asset": ["LOWV", "MID", "HIV", "MID", "HIV", "LOWV", "FLAT", "LOWV", "MID", "HIV", "FLAT"],
        "prob": [0.95, 0.50, 0.05, 0.10, 0.55, 0.60, 0.55, 0.92, 0.55, 0.05, 0.45],
        "q": [0.95, 0.50, 0.05, 0.05, 0.20, 0.80, 0.50, 0.92, 0.55, 0.05, 0.45],
    })
    sides = ss.calibrated_sides(frame, panels_map={"RUS": panel})
    # overnight: LOWV hits lowvol35 BUY, MID WAIT, HIV hits up60_le_42 SELL
    assert sides[:3] == ["BUY", "WAIT", "SELL"]
    # intraday: MID has r1 < 0 and |z| >= 1.2 (outlier vs cluster) while HIV fails q/z
    assert sides[3] == "SELL" and sides[4] == "WAIT"
    # day: LOWV hits calm_lowvol50 BUY, HIV hits highvol65 SELL, FLAT stays WAIT
    assert sides[7] == "BUY" and sides[9] == "SELL" and sides[10] == "WAIT"


def test_rebuild_log_since_date_preserves_frozen_history(tmp_path, monkeypatch):
    import json

    db = str(tmp_path / "m.db")
    monkeypatch.setattr(ss, "MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(ss, "_meta", lambda: None)
    (tmp_path / "research_config.json").write_text(
        json.dumps({"rule_overrides": {"EU:day:BUY": {"enabled": False}}}),
        encoding="utf-8",
    )
    with sqlite3.connect(db) as con:
        ss._ensure(con)
        con.executemany(
            f"INSERT INTO {ss.TABLE} VALUES (?,?,?,?,?,?,?,?)",
            [
                ("2026-10-20", "EU", "day", "A", "BUY", 0.9, 0.95, "old"),
                ("2026-12-05", "EU", "day", "A", "BUY", 0.9, 0.95, "new"),
            ],
        )
        con.executemany(
            f"INSERT INTO {ss.TABLE_ALL} VALUES (?,?,?,?,?,?,?,?,?)",
            [
                ("2026-10-20", "EU", "day", "A", "BUY", 0.9, 0.95, 1, "old"),
                ("2026-12-05", "EU", "day", "A", "BUY", 0.9, 0.95, 1, "new"),
            ],
        )
        con.commit()

    ss.rebuild_log(db_path=db, log=None, since_date="2026-12-01")

    with sqlite3.connect(db) as con:
        log_rows = con.execute(f"SELECT date, asset FROM {ss.TABLE} ORDER BY date").fetchall()
        all_rows = con.execute(f"SELECT date, strong FROM {ss.TABLE_ALL} ORDER BY date").fetchall()
    assert log_rows == [("2026-10-20", "A")]
    assert all_rows == [("2026-10-20", 1), ("2026-12-05", 0)]


def test_ordinary_rules_support_clv_hi_and_clv_lo(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(ss, "MODEL_DIR", str(tmp_path))
    (tmp_path / "research_config.json").write_text(
        json.dumps({
            "ordinary_rules": [
                {"market": "INDICES", "target": "day", "side": "BUY", "top": 0.30, "filter": "clv_hi"},
                {"market": "INDICES", "target": "day", "side": "SELL", "top": 0.30, "filter": "clv_lo"},
            ]
        }),
        encoding="utf-8",
    )
    idx = pd.bdate_range("2026-06-01", periods=30)
    C = pd.DataFrame({"HI": np.full(len(idx), 109.0), "LO": np.full(len(idx), 101.0), "MID": np.full(len(idx), 105.0)}, index=idx)
    O = pd.DataFrame(105.0, index=idx, columns=C.columns)
    H = pd.DataFrame(110.0, index=idx, columns=C.columns)
    L = pd.DataFrame(100.0, index=idx, columns=C.columns)
    lr = lambda x: np.log(x)
    panel = {"C": C, "O": O, "H": H, "L": L, "on": lr(O / C.shift(1)), "id": lr(C / O), "r": lr(C / C.shift(1)), "M": C.notna(), "market": "INDICES"}
    d_last = str(idx[-1].date())
    frame = pd.DataFrame({
        "date": [d_last] * 3, "market": ["INDICES"] * 3, "target": ["day"] * 3,
        "asset": ["HI", "LO", "MID"], "prob": [0.9, 0.1, 0.9], "q": [0.95, 0.05, 0.95],
    })
    assert ss.calibrated_sides(frame, panels_map={"INDICES": panel}) == ["BUY", "SELL", "WAIT"]


def test_gap_up_fade_filter_in_apply_rules_and_ordinary_rules(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(ss, "MODEL_DIR", str(tmp_path))
    (tmp_path / "research_config.json").write_text(
        json.dumps({
            "rule_overrides": {"ETFS:day:SELL": {"top": 0.25, "filter": "gap_up_fade"}},
            "ordinary_rules": [{"market": "ETFS", "target": "day", "side": "SELL", "top": 0.30, "filter": "gap_up_fade"}],
        }),
        encoding="utf-8",
    )
    etfs = _today("ETFS", "day")
    # S0: gap up +1%, intraday fade -0.4%, high close location -> selected
    # S1: low-vol cash ETF (on1 +0.01%) -> rejected
    # S2: gap up +1%, intraday rally +0.5% (non-fading) -> rejected
    etfs["on1"] = np.r_[0.010, 0.0001, 0.010, np.zeros(17)]
    etfs["id1"] = np.r_[-0.004, 0.0001, 0.005, np.zeros(17)]
    etfs["clv1"] = np.r_[0.85, 0.90, 0.85, np.full(17, 0.5)]
    calls = ss.apply_rules(etfs)
    assert [(c[1], c[3], c[4]) for c in calls if c[1] == "ETFS" and c[4] == "SELL"] == [("ETFS", "S0", "SELL")]

    idx = pd.bdate_range("2026-06-01", periods=30)
    C = pd.DataFrame({
        "FADE": np.full(len(idx), 100.6),
        "CASH": np.full(len(idx), 100.02),
        "RUN": np.full(len(idx), 101.5),
    }, index=idx)
    O = pd.DataFrame({"FADE": 101.0, "CASH": 100.01, "RUN": 101.0}, index=idx)
    H = pd.DataFrame({"FADE": 100.7, "CASH": 100.02, "RUN": 101.6}, index=idx)
    L = pd.DataFrame({"FADE": 100.0, "CASH": 100.00, "RUN": 100.5}, index=idx)
    C.iloc[-2] = [100.0, 100.0, 100.0]
    lr = lambda x: np.log(x)
    panel = {"C": C, "O": O, "H": H, "L": L, "on": lr(O / C.shift(1)), "id": lr(C / O), "r": lr(C / C.shift(1)), "M": C.notna(), "market": "ETFS"}
    d_last = str(idx[-1].date())
    frame = pd.DataFrame({
        "date": [d_last] * 3, "market": ["ETFS"] * 3, "target": ["day"] * 3,
        "asset": ["FADE", "CASH", "RUN"], "prob": [0.1, 0.1, 0.1], "q": [0.05, 0.08, 0.10],
    })
    assert ss.calibrated_sides(frame, panels_map={"ETFS": panel}) == ["SELL", "WAIT", "WAIT"]






