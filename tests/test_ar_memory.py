import inspect

from core import ar_memory as am


def test_tried_roundtrip_and_count():
    assert am.tried_seen("spec", "sigA") is False
    am.tried_add("spec", "sigA")
    am.tried_add("spec", "sigA")          # idempotent
    am.tried_add("genome", "sigB")
    assert am.tried_seen("spec", "sigA") is True
    assert am.tried_seen("genome", "sigB") is True
    assert am.tried_seen("genome", "sigA") is False   # kinds are separate
    assert am.tried_count() == 2


def test_tried_corrupt_file_treated_as_empty():
    with open(am.TRIED_PATH, "w", encoding="utf-8") as f:
        f.write("{not json")
    assert am.tried_seen("spec", "x") is False
    am.tried_add("spec", "x")             # recovers by rewriting
    assert am.tried_seen("spec", "x") is True


def test_findings_append_and_summary():
    am.tried_add("spec", "s1")
    am.tried_add("spec", "s2")
    am.findings_append({"ts": "t1", "mode": "axes",
                        "winners": [{"axis": "features", "adoptable": True},
                                    {"axis": "labeling", "adoptable": False}]})
    am.findings_append({"ts": "t2", "mode": "qd", "winners": []})
    s = am.findings_summary()
    assert s == {"experiments": 2, "adoptable": 1, "replicated": 0}


def test_base_key_sensitivity(monkeypatch):
    monkeypatch.setattr(am, "data_fingerprint", lambda subset: "fp1")
    k1 = am.base_key("SP500,NVDA", {})
    assert am.base_key("SP500,NVDA", {}) == k1                       # deterministic
    assert am.base_key("SP500,NVDA", {"GTRADE_SCREEN_ONLY": "1"}) != k1  # env matters
    assert am.base_key("MSFT", {}) != k1                             # subset matters
    monkeypatch.setattr(am, "data_fingerprint", lambda subset: "fp2")
    assert am.base_key("SP500,NVDA", {}) != k1                       # new data invalidates


def test_base_key_feature_version(monkeypatch):
    import core.features
    monkeypatch.setattr(am, "data_fingerprint", lambda subset: "fp")
    k1 = am.base_key("SP500", {})
    monkeypatch.setattr(core.features, "feature_version", lambda: "other-version")
    assert am.base_key("SP500", {}) != k1


def test_cache_roundtrip_and_cap(monkeypatch):
    rows = [{"Asset": "SP500", "Score": 1.5}]
    assert am.cache_get("k1") is None
    am.cache_put("k1", rows)
    assert am.cache_get("k1") == rows
    monkeypatch.setattr(am, "CACHE_CAP", 2)
    am.cache_put("k2", rows)
    am.cache_put("k3", rows)
    assert am.cache_get("k1") is None      # oldest evicted
    assert am.cache_get("k3") == rows


def test_data_fingerprint_reads_max_dates(tmp_path, monkeypatch):
    import sqlite3
    db = str(tmp_path / "fp.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE sp500 (Date TEXT, Close REAL)")
    con.execute("INSERT INTO sp500 VALUES ('2026-06-30', 1.0)")
    con.execute("INSERT INTO sp500 VALUES ('2026-07-01', 2.0)")
    con.commit()
    con.close()
    monkeypatch.setattr(am, "DB_PATH", db)
    fp1 = am.data_fingerprint("SP500")
    assert "2026-07-01" in fp1
    con = sqlite3.connect(db)
    con.execute("INSERT INTO sp500 VALUES ('2026-07-02', 3.0)")
    con.commit()
    con.close()
    assert am.data_fingerprint("SP500") != fp1     # new bar changes the fingerprint
    # a missing table is a deterministic marker, not an error
    assert am.data_fingerprint("NOPE") == am.data_fingerprint("NOPE")


def test_replication_seen_and_add():
    assert am.replication_seen("sigX") is False
    n1 = am.replication_add("sigX", "2026-07-03T10:00:00")
    assert n1 == 1
    assert am.replication_seen("sigX") is True          # a prior clear now exists
    n2 = am.replication_add("sigX", "2026-07-03T10:00:00")   # same ts, idempotent
    assert n2 == 1
    n3 = am.replication_add("sigX", "2026-07-04T10:00:00")   # a distinct run
    assert n3 == 2
    assert am.replication_seen("other") is False


def test_replication_corrupt_file_is_empty():
    with open(am.REPLICATION_PATH, "w", encoding="utf-8") as f:
        f.write("{bad")
    assert am.replication_seen("s") is False
    assert am.replication_add("s", "t") == 1


def test_findings_summary_counts_replicated():
    am.tried_add("spec", "s1")
    am.findings_append({"ts": "t1", "winners": [
        {"adoptable": True, "replicated": True},
        {"adoptable": True, "replicated": False},
        {"adoptable": False, "replicated": False}]})
    s = am.findings_summary()
    assert s["adoptable"] == 2
    assert s["replicated"] == 1
    assert s["experiments"] == 1


def test_findings_recent_newest_first_and_cap():
    assert am.findings_recent() == []
    for i in range(3):
        am.findings_append({"ts": "t%d" % i, "winners": []})
    rec = am.findings_recent(2)
    assert [r["ts"] for r in rec] == ["t2", "t1"]      # newest first, capped at 2
    assert len(am.findings_recent()) == 3


def test_tried_recent_returns_last_n():
    for i in range(5):
        am.tried_add("genome", "sig-%d" % i)
    assert am.tried_recent("genome", 2) == ["sig-3", "sig-4"]   # last n, in-order
    assert am.tried_recent("genome", 10) == ["sig-0", "sig-1", "sig-2", "sig-3", "sig-4"]
    assert am.tried_recent("spec", 5) == []                     # empty / unknown kind


def test_findings_all_returns_full_journal(tmp_path, monkeypatch):
    import core.ar_memory as am
    monkeypatch.setattr(am, "FINDINGS_PATH", str(tmp_path / "f.json"))
    am.findings_append({"ts": "t1", "mode": "qd", "winners": []})
    am.findings_append({"ts": "t2", "mode": "regate", "winners": []})
    allf = am.findings_all()
    assert [r["ts"] for r in allf] == ["t1", "t2"]


def test_cache_keys_carry_objective_marker(monkeypatch):
    from core import ar_memory
    monkeypatch.setattr(ar_memory, "data_fingerprint", lambda subset: "frozen")
    monkeypatch.delenv("GTRADE_OBJECTIVE_V2", raising=False)
    b1 = am.base_key("SP500", {})
    g1 = am.genome_key("SP500", "sig", "full")
    monkeypatch.setenv("GTRADE_OBJECTIVE_V2", "1")
    assert am.base_key("SP500", {}) != b1
    assert am.genome_key("SP500", "sig", "full") != g1
    monkeypatch.setenv("GTRADE_OBJECTIVE_V2", "0")
    assert am.base_key("SP500", {}) == b1


def test_tried_registry_is_scoped_to_the_basis(monkeypatch, tmp_path):
    """A signature "tried" under one basis is UNMEASURED under another: the value
    that made it 'tried' only exists inside the basis that produced it."""
    monkeypatch.setattr(am, "TRIED_PATH", str(tmp_path / "_tried.json"))

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    am.tried_add("genome", "sig1")
    assert am.tried_seen("genome", "sig1")

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "net_auc")
    assert not am.tried_seen("genome", "sig1"), (
        "a CatBoost-screened genome must be proposable again once the nets decide")
    am.tried_add("genome", "sig1")
    assert am.tried_seen("genome", "sig1")
    assert am.tried_recent("genome", 5) == ["sig1"]

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    assert am.tried_recent("genome", 5) == ["sig1"], "raw bucket untouched"

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "nonsense")
    assert am.tried_scope() == "raw", "an unknown basis falls back to raw"


def test_score_bases_match_auto_research():
    """The mirrored list must not drift from the one auto_research validates."""
    import auto_research as ar
    src = inspect.getsource(ar._score_basis)
    for b in am.SCORE_BASES:
        assert '"%s"' % b in src, "%s is missing from auto_research._score_basis" % b


def test_the_pooled_trade_basis_is_accepted_everywhere_it_has_to_be():
    """A basis the launcher offers but auto_research rejects would silently run
    the whole campaign on raw while the log said otherwise."""
    import auto_research as ar

    assert "trade_t" in am.SCORE_BASES
    rows = [{"Asset": "A", "Trade_T": 2.5, "Score": 9.9},
            {"Asset": "B", "Score": 1.0}]
    keyed = ar.rekey_rows(rows, basis="trade_t")
    assert keyed == [{"Asset": "A", "Score": 2.5}]
    # An asset with too few trades is DROPPED, not scored 0: a zero reads as
    # "no edge" where the truth is "nothing was measured".
    assert [r["Asset"] for r in keyed] == ["A"]


def test_the_pooled_trade_basis_has_its_own_floor(monkeypatch):
    """It is a t, not a Score. Inheriting the Score floor would be the same
    units error the AUC bases already have a separate floor for."""
    import auto_research as ar

    monkeypatch.delenv("GTRADE_AR_ADOPT_TRADE_T", raising=False)
    assert ar._adopt_floor("mean", basis="trade_t") == 0.5
    monkeypatch.setenv("GTRADE_AR_ADOPT_TRADE_T", "1.5")
    assert ar._adopt_floor("mean", basis="trade_t") == 1.5
    # and it did not disturb the two floors that already existed
    assert ar._adopt_floor("mean", basis="net_auc") == 0.005
    assert ar._adopt_floor("mean", basis="raw") == 0.5


def test_the_accuracy_basis_is_accepted_everywhere_it_has_to_be():
    """Accuracy is the quantity this system is actually asked for, so the search
    has to be able to run on it. A basis the launcher offers but auto_research
    rejects would silently run the campaign on raw while the log said otherwise."""
    import auto_research as ar

    assert "ens_acc" in am.SCORE_BASES
    rows = [{"Asset": "A", "Dir_Acc": 0.54, "Ens_Acc": 0.60, "Score": 9.9},
            {"Asset": "B", "Score": 1.0, "Ens_AUC": 0.61}]
    keyed = ar.rekey_rows(rows, basis="ens_acc")
    # Dir_Acc, not the own-label Ens_Acc: a rel_median genome must be scored
    # on the same direction question as a direction base.
    assert keyed == [{"Asset": "A", "Score": 0.54}]
    # B carries an AUC but no accuracy: DROPPED, never quietly scored off the
    # neighbouring column, which would compare two different statistics.
    assert [r["Asset"] for r in keyed] == ["A"]


def test_the_accuracy_basis_shares_the_auc_floor(monkeypatch):
    """Same near-0.5 scale, so the same practical-effect floor. Inheriting the
    Score floor of 0.5 would demand an accuracy gain of fifty points."""
    import auto_research as ar

    monkeypatch.delenv("GTRADE_AR_ADOPT_AUC", raising=False)
    assert ar._adopt_floor("mean", basis="ens_acc") == 0.005
    monkeypatch.setenv("GTRADE_AR_ADOPT_AUC", "0.01")
    assert ar._adopt_floor("mean", basis="ens_acc") == 0.01


def test_the_accuracy_basis_is_a_decision_basis_too(monkeypatch):
    """Searching on accuracy and adopting on something else is the proxy trap of
    2026-08-18, so accuracy has to be selectable on both sides of the run."""
    import auto_research as ar

    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_acc")
    monkeypatch.setenv("GTRADE_AR_DECISION_BASIS", "ens_acc")
    assert ar._score_basis() == "ens_acc"
    assert ar.decision_basis() == "ens_acc"


def test_the_accuracy_basis_turns_the_catboost_screen_off():
    """It scores the whole ENSEMBLE, so a CatBoost-only screen would stub every
    neural member to a constant 0.5 and the campaign would throw away exactly
    the levers it was started to find."""
    import auto_loop

    assert auto_loop.default_screen("ens_acc") == "0"
    assert auto_loop.default_illum("ens_acc") == "full"


def test_every_finding_records_its_proposer(tmp_path, monkeypatch):
    from core import ar_memory as m
    monkeypatch.setattr(m, "FINDINGS_PATH", str(tmp_path / "f.json"))
    monkeypatch.setenv("GTRADE_AR_PROPOSER", "llm")
    m.findings_append({"ts": "t", "winners": []})
    monkeypatch.delenv("GTRADE_AR_PROPOSER")
    m.findings_append({"ts": "u", "winners": []})
    assert [r["proposer"] for r in m._load(m.FINDINGS_PATH, [])] == ["llm", "evolutionary"]


def test_proposer_edges_compares_best_edges_only_with_ten_cycles_each():
    from core import ar_memory as m

    def rec(prop, vals, basis="dir_edge_clean"):
        return {"proposer": prop, "basis": basis,
                "winners": [{"value": v} for v in vals]}

    journal = ([rec("llm", [0.01, 0.03])] * 10 + [rec("evolutionary", [0.02])] * 9
               + [rec("llm", [0.9], basis="auc")])
    got = m.proposer_edges(journal)
    assert got["llm"] == {"cycles": 10, "mean_best": 0.03}
    assert got["evolutionary"] == {"cycles": 9, "mean_best": None}
    assert m.proposer_line(got) is None          # one side under 10 cycles
    journal.append(rec("evolutionary", [0.02]))
    line = m.proposer_line(m.proposer_edges(journal))
    assert "llm" in line and "+0.0300" in line and "+0.0200" in line


def test_cache_keys_separate_labels(monkeypatch):
    """A base trained on one label must not be served to a run on another
    (2026-10-03: a direction base answered a big_move run the same day)."""
    monkeypatch.setattr(am, "data_fingerprint", lambda subset: "fp")
    monkeypatch.setenv("GTRADE_LABEL_MODE", "direction")
    b1, g1 = am.base_key("A,B", {}), am.genome_key("A,B", "sig", "cb")
    monkeypatch.setenv("GTRADE_LABEL_MODE", "big_move")
    assert am.base_key("A,B", {}) != b1
    assert am.genome_key("A,B", "sig", "cb") != g1
    monkeypatch.setenv("GTRADE_LABEL_MODE", "direction")
    assert am.base_key("A,B", {}) == b1, "same label, same key"


def test_ens_acc_clears_and_tries_do_not_mix_with_the_old_own_label_ones(monkeypatch):
    """ens_acc read the own-label Ens_Acc before 2026-10-16. A clear earned that
    way must not make a genome look replicated on Dir_Acc, and a genome tried
    that way must be measurable again."""
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "raw")
    am.replication_add("g", "2026-10-11T00:00")
    monkeypatch.setenv("GTRADE_AR_SCORE_BASIS", "ens_acc")
    assert am.replication_seen("g") is False
    assert am.replication_add("g", "2026-10-17T00:00") == 1
    assert am.replication_add("g", "2026-10-18T00:00") == 2
    assert "g" in am.replicated_sigs()          # suffix stripped for callers

    reg = am._load(am.TRIED_PATH, {})
    reg["genome@ens_acc"] = ["old"]             # tried under the old meaning
    am._save(am.TRIED_PATH, reg)
    assert am.tried_seen("genome", "old") is False
