"""Web UI tests via TestClient (no TensorFlow, no real DB)."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

import webapp
from core import track_record


@pytest.fixture(autouse=True)
def _no_real_payoff_stats(tmp_path, monkeypatch):
    """payoff_stats.json is gitignored: it exists on some machines and not
    others (never in CI), and webapp._payoff_context reads it straight off
    disk whenever a caller doesn't pass table= explicitly. Point every test
    at a path that provably does not exist so the suite's outcome cannot
    depend on which machine it runs on. The tests that need a specific table
    override this afterward with their own monkeypatch.setattr."""
    monkeypatch.setattr(webapp, "PAYOFF_STATS_PATH",
                        str(tmp_path / "no_such_payoff_stats.json"))


@pytest.fixture
def client(tmp_path, monkeypatch):
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    con.execute("""
        CREATE TABLE prediction_log (
            date TEXT, asset TEXT, signal TEXT, probability REAL,
            actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL
        )
    """)
    con.execute("INSERT INTO prediction_log VALUES "
                "('2026-06-10','BTC','BUY',0.62,NULL,NULL,0.62,NULL)")
    con.execute("INSERT INTO prediction_log VALUES "
                "('2026-06-09','BTC','SELL',0.58,0.004,0,0.58,NULL)")
    con.commit()
    con.close()
    monkeypatch.setattr(track_record, "DB_PATH", path)
    # performance_tracker and core.experience read the same market.db in
    # production; without this a /performance request reads the real 133 MB
    # file for calibration, accuracy-by-asset, level outcomes and
    # generations, and the trade-levels panel besides.
    import performance_tracker
    from core import experience
    monkeypatch.setattr(performance_tracker, "DB_PATH", path)
    monkeypatch.setattr(performance_tracker, "_ENGINE", None)
    monkeypatch.setattr(experience, "DB_PATH", path)
    from core import signal_noise
    monkeypatch.setattr(signal_noise, "DB_PATH", path)
    # cached pages (the levels sheet among them) must not carry one test's
    # database into the next
    from core import dashboard
    dashboard.cache_clear()
    return TestClient(webapp.app)


def test_radar_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "BTC" in r.text


def test_asset_page(client):
    r = client.get("/asset/BTC")
    assert r.status_code == 200
    assert "2026-06-10" in r.text


def test_asset_page_unknown_404(client):
    assert client.get("/asset/NOPE").status_code == 404


def test_asset_page_shows_guru_verdict(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "guru_for_asset", lambda asset: {
        "asset": "BTC", "date": "2026-06-12", "verdict": "AVOID", "pct": 37.5,
        "lynch": 1, "buffett": 1, "graham": 0, "munger": 1,
        "source": "yfinance_live", "correct_5d": 0})
    r = client.get("/asset/BTC")
    assert r.status_code == 200
    assert "Guru Council" in r.text
    assert "AVOID" in r.text


def test_asset_page_guru_empty_state(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "guru_for_asset", lambda asset: None)
    r = client.get("/asset/BTC")
    assert r.status_code == 200
    assert "No verdict yet" in r.text


def test_risk_page(client):
    r = client.get("/risk")
    assert r.status_code == 200


def test_market_page(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "global_regime", lambda: {
        "status": "RISK-ON", "vix_level": "CALM", "vix_value": 13.2,
        "sp500_trend": "BULLISH", "sp500_detail": "Above SMA50, Above SMA200",
        "dxy_trend": "FALLING", "dxy_label": "WEAK DOLLAR",
        "description": "favorable"})
    r = client.get("/market")
    assert r.status_code == 200
    assert "RISK-ON" in r.text          # bull/bear regime status
    assert "Sentiment" in r.text        # fear/greed sentiment panel


def test_api_regime(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "global_regime", lambda: {
        "status": "CRISIS", "vix_level": "PANIC", "vix_value": 40.0,
        "sp500_trend": "BEARISH", "sp500_detail": "", "dxy_trend": "RISING",
        "dxy_label": "STRONG DOLLAR", "description": "caution"})
    r = client.get("/api/regime")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "CRISIS"
    assert body["score"] < 25


def test_api_ohlc(client):
    r = client.get("/api/ohlc/BTC")
    assert r.status_code == 200
    body = r.json()
    assert body["asset"] == "BTC" and "series" in body


def test_api_ohlc_unknown_404(client):
    assert client.get("/api/ohlc/NOPE").status_code == 404


def test_guru_page(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "guru_latest", lambda: [
        {"asset": "BTC", "date": "2026-06-12", "verdict": "AVOID", "pct": 37.5,
         "lynch": 1, "buffett": 1, "graham": 0, "munger": 1,
         "source": "yfinance", "correct_5d": 0}])
    monkeypatch.setattr(dash, "guru_accuracy", lambda: {
        "council": {"accuracy": 0.6, "total": 10, "correct": 6, "avg_return": 0.3,
                    "by_verdict": {}, "horizon": "5d"},
        "individual": {"Lynch": {"accuracy": 0.7, "bullish_calls": 5,
                                 "bullish_correct": 4, "avg_ret_when_bullish": 1.2}}})
    r = client.get("/guru")
    assert r.status_code == 200
    assert "BTC" in r.text and "Lynch" in r.text


def test_models_page_health(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "models_health", lambda: {
        "avg_age_days": 11.2, "oldest_asset": "ASTR", "oldest_age_days": 91.7})
    monkeypatch.setattr(dash, "models_stale", lambda: [
        {"asset": "ASTR", "cb_age_days": 91.7, "score": 1.4, "status": "RETRAIN"}])
    r = client.get("/models")
    assert r.status_code == 200
    assert "Retrain due" in r.text and "ASTR" in r.text


def test_sectors_page(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "sector_momentum", lambda: [
        {"Sector": "Crypto", "Momentum_Score": -3.8, "Trend": "RISING",
         "Best_Asset": "UNI", "Worst_Asset": "ADA"}])
    monkeypatch.setattr(dash, "sector_heatmap", lambda: {
        "xLabels": ["W1"], "yLabels": ["Crypto"], "data": [[0, 0, 2.0]],
        "min": -2, "max": 2})
    r = client.get("/sectors")
    assert r.status_code == 200
    assert "Crypto" in r.text and "sector-heatmap" in r.text


def test_correlations_page(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "correlation_stress", lambda: {
        "avg_corr": 0.8, "label": "HIGH", "min_corr": -0.5, "max_corr": 0.95,
        "score": 80, "zone": "g-bad"})
    monkeypatch.setattr(dash, "correlation_heatmap", lambda: {
        "xLabels": ["BTC"], "yLabels": ["BTC"], "data": [[0, 0, 1.0]],
        "min": -1, "max": 1})
    r = client.get("/correlations")
    assert r.status_code == 200
    assert "corr-heatmap" in r.text and "HIGH" in r.text


def test_performance_page(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "accuracy_timeseries", lambda: {
        "current": [{"date": "2026-06-18", "rolling_acc": 0.6, "predictions_count": 5}],
        "all": []})
    monkeypatch.setattr(dash, "top_leaderboard", lambda limit=20: [
        {"Asset": "BTC", "Accuracy": 0.6, "Predictions": 10, "Correct": 6}])
    r = client.get("/performance")
    assert r.status_code == 200
    assert "perf-chart" in r.text and "BTC" in r.text


def test_news_page(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "news_digest", lambda lang="all", category="all": [
        {"title": "Fed holds rates", "link": "http://x", "source": "Reuters",
         "credibility": 0.9, "sentiment_label": "Neutral", "weighted_score": 0.1,
         "category": "macro", "published": "2026-06-18", "description": "body"}])
    r = client.get("/news")
    assert r.status_code == 200
    assert "Fed holds rates" in r.text
    assert "Reuters" in r.text


def test_home_has_command_center(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "global_regime", lambda: {
        "status": "RISK-ON", "vix_level": "CALM", "vix_value": 12.0,
        "sp500_trend": "BULLISH", "sp500_detail": "", "dxy_trend": "FALLING",
        "dxy_label": "WEAK DOLLAR", "description": "ok"})
    monkeypatch.setattr(dash, "market_breadth", lambda: {
        "BUY": 3, "SELL": 1, "WAIT": 2, "total": 6, "actionable": 4})
    monkeypatch.setattr(dash, "top_leaderboard", lambda days=30, limit=8: [])
    r = client.get("/")
    assert r.status_code == 200
    assert "Market" in r.text           # nav link to /market
    assert "command-center" in r.text   # command-center section
    assert "Sentiment" in r.text        # sentiment card


def test_api_signals(client):
    data = client.get("/api/signals").json()
    assert data[0]["asset"] == "BTC"
    assert data[0]["signal"] == "BUY"


def test_api_track(client):
    data = client.get("/api/track/BTC").json()
    assert data["asset"] == "BTC"
    assert len(data["track"]) == 2


def test_api_risk(client):
    data = client.get("/api/risk").json()
    assert "config" in data


def test_radar_page_has_the_tail_column(client):
    import core.dashboard as dash
    dash.cache_clear()
    r = client.get("/")
    assert r.status_code == 200
    assert ">Taleb</th>" in r.text


def test_risk_page_has_tail_risk_panel(client):
    import core.dashboard as dash
    dash.cache_clear()
    r = client.get("/risk")
    assert r.status_code == 200
    assert "<h2>Taleb risk</h2>" in r.text
    assert 'data-key="tail_hard_rank"' in r.text, "the new cut is editable"


def test_risk_page_has_risk_alerts_panel(client):
    """The Risk Alerts panel (surfacing the HTML report's alert logic) is present
    on /risk and loads lazily (no heavy asset scan on page render)."""
    r = client.get("/risk")
    assert r.status_code == 200
    assert "<h2>Risk Alerts</h2>" in r.text
    assert 'id="risk-alerts-list"' in r.text


def test_api_risk_alerts_returns_report_alerts(client, monkeypatch):
    """/api/risk/alerts serves the same structured records performance_report builds,
    without recomputing on every request (heavy asset scan is done in the report)."""
    import performance_report
    import webapp

    fake = [
        {"level": "overbought", "message": "BTC: RSI=80 (OVERBOUGHT)"},
        {"level": "regime", "message": "VIX: 34 (FEAR)"},
    ]
    monkeypatch.setattr(performance_report, "collect_risk_alerts", lambda **kw: fake)
    webapp._ALERTS_CACHE.update(ts=0.0, alerts=None)  # start from a cold cache

    data = client.get("/api/risk/alerts?force=1").json()
    assert data["alerts"] == fake
    assert data["cached"] is False
    # a second (non-forced) call is served from cache, not a fresh scan
    assert client.get("/api/risk/alerts").json()["cached"] is True


def test_asset_page_shows_the_tail_rank(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "tail_for_asset", lambda asset: 0.93)
    r = client.get("/asset/BTC")
    assert r.status_code == 200
    assert "Taleb risk" in r.text
    assert ">93<" in r.text and "no new entry" in r.text


def test_api_risk_open_and_close_position(client, monkeypatch, tmp_path):
    import risk_manager
    monkeypatch.setattr(risk_manager, "RISK_STATE_PATH", str(tmp_path / "risk_state.json"))

    r = client.post("/api/risk/position",
                     json={"asset": "BTC", "direction": "BUY",
                           "size_usd": 500, "entry_price": 100.0})
    assert r.status_code == 200
    assert "BTC" in r.json()["state"]["open_positions"]

    r2 = client.post("/api/risk/position/BTC/close", json={"exit_price": 110.0})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["pnl"] > 0
    assert "BTC" not in body2["state"]["open_positions"]


def test_api_risk_open_position_unknown_asset_404(client, monkeypatch, tmp_path):
    import risk_manager
    monkeypatch.setattr(risk_manager, "RISK_STATE_PATH", str(tmp_path / "risk_state.json"))
    r = client.post("/api/risk/position",
                     json={"asset": "NOPE", "direction": "BUY",
                           "size_usd": 500, "entry_price": 100.0})
    assert r.status_code == 404


def test_api_risk_open_position_bad_direction_400(client, monkeypatch, tmp_path):
    import risk_manager
    monkeypatch.setattr(risk_manager, "RISK_STATE_PATH", str(tmp_path / "risk_state.json"))
    r = client.post("/api/risk/position",
                     json={"asset": "BTC", "direction": "HOLD",
                           "size_usd": 500, "entry_price": 100.0})
    assert r.status_code == 400


def test_api_risk_close_nonexistent_position_404(client, monkeypatch, tmp_path):
    import risk_manager
    monkeypatch.setattr(risk_manager, "RISK_STATE_PATH", str(tmp_path / "risk_state.json"))
    r = client.post("/api/risk/position/BTC/close", json={"exit_price": 100.0})
    assert r.status_code == 404


def test_api_risk_config_update(client, monkeypatch, tmp_path):
    import risk_manager
    monkeypatch.setattr(risk_manager, "RISK_CONFIG_OVERRIDE_PATH",
                         str(tmp_path / "risk_config_override.json"))
    original = dict(risk_manager.RISK_CONFIG)
    try:
        r = client.post("/api/risk/config", json={"max_single_position": 0.2})
        assert r.status_code == 200
        assert r.json()["config"]["max_single_position"] == 0.2
    finally:
        risk_manager.RISK_CONFIG.clear()
        risk_manager.RISK_CONFIG.update(original)


def test_api_risk_config_unknown_key_400(client, monkeypatch, tmp_path):
    import risk_manager
    monkeypatch.setattr(risk_manager, "RISK_CONFIG_OVERRIDE_PATH",
                         str(tmp_path / "risk_config_override.json"))
    r = client.post("/api/risk/config", json={"not_a_key": 1})
    assert r.status_code == 400


def test_api_risk_config_out_of_range_400(client, monkeypatch, tmp_path):
    import risk_manager
    monkeypatch.setattr(risk_manager, "RISK_CONFIG_OVERRIDE_PATH",
                         str(tmp_path / "risk_config_override.json"))
    r = client.post("/api/risk/config", json={"max_portfolio_exposure": 1.5})
    assert r.status_code == 400


def test_api_risk_halt_and_resume(client, monkeypatch, tmp_path):
    import risk_manager
    monkeypatch.setattr(risk_manager, "RISK_STATE_PATH", str(tmp_path / "risk_state.json"))

    r = client.post("/api/risk/halt")
    assert r.status_code == 200
    assert r.json()["manual_halt"] is True

    r2 = client.get("/api/risk")
    assert r2.json()["manual_halt"] is True

    r3 = client.post("/api/risk/resume")
    assert r3.json()["manual_halt"] is False


def test_api_guru_recalculate_no_fundamentals_na(client, monkeypatch):
    """No real fundamentals: honest N/A, and nothing enters the track record."""
    import guru_report
    import guru_tracker
    monkeypatch.setattr(guru_report, "fetch_smartlab_data", dict)
    monkeypatch.setattr(guru_report, "fetch_yf_deep", lambda symbol: None)
    monkeypatch.setattr(guru_report, "get_technical", lambda name: None)
    calls = {}
    monkeypatch.setattr(guru_tracker, "log_guru_verdict",
                        lambda *a, **k: calls.setdefault("logged", True))

    r = client.post("/api/guru/BTC/recalculate")
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "N/A"
    assert body["no_fundamentals"] is True
    assert "logged" not in calls  # not logged to the accuracy track record


def test_api_guru_recalculate_with_fundamentals_logs(client, monkeypatch):
    """Real fundamentals: a value verdict that IS logged."""
    import core.guru as cg
    import guru_report
    import guru_tracker
    monkeypatch.setattr(guru_report, "fetch_smartlab_data", dict)
    monkeypatch.setattr(guru_report, "resolve_fundamentals",
                        lambda *a: {"_source": "yfinance_live", "price": 100.0})
    monkeypatch.setattr(guru_report, "get_technical", lambda name: None)
    fake = {"data_source": "yfinance_live",
            "council": {"pct": 75.0, "verdict": "BUY"},
            "lynch": {"_score": 2, "status": "x", "desc": "y"},
            "buffett": {"_score": 1, "status": "x", "desc": "y"},
            "graham": {"_score": 2, "status": "x", "desc": "y"},
            "munger": {"_score": 1, "status": "x", "desc": "y"}}
    monkeypatch.setattr(cg, "get_guru_analysis", lambda fund, tech: fake)
    calls = {}
    monkeypatch.setattr(guru_tracker, "log_guru_verdict",
                        lambda *a, **k: calls.setdefault("logged", True))

    r = client.post("/api/guru/AAPL/recalculate")
    assert r.status_code == 200
    assert r.json()["verdict"] == "BUY"
    assert calls.get("logged") is True


def test_guru_page_value_overlay(client):
    """Guru page renders the 60d value-horizon labels (overlay redesign)."""
    r = client.get("/guru")
    assert r.status_code == 200
    assert "Council accuracy (60d)" in r.text
    assert "ML signal" in r.text or "value overlay" in r.text


def test_api_guru_recalculate_unknown_404(client):
    assert client.post("/api/guru/NOPE/recalculate").status_code == 404


def test_api_prices(client):
    data = client.get("/api/prices/BTC?days=30").json()
    assert data["asset"] == "BTC"
    assert isinstance(data["series"], list)


def test_api_prices_unknown_404(client):
    assert client.get("/api/prices/NOPE").status_code == 404


def test_models_page(client):
    r = client.get("/models")
    assert r.status_code == 200


def test_portfolio_page_empty(client, monkeypatch, tmp_path):
    """No positions: page renders with empty analytics (pm unavailable too)."""
    import core.dashboard as dash
    import risk_manager
    monkeypatch.setattr(risk_manager, "RISK_STATE_PATH", str(tmp_path / "risk_state.json"))
    monkeypatch.setattr(dash, "portfolio_manager", lambda: None)
    r = client.get("/portfolio")
    assert r.status_code == 200
    assert "Diversification" in r.text and "Sector exposure" in r.text
    d = client.get("/api/portfolio").json()
    assert d["holdings"] == [] and d["diversification"] == 100.0


def test_portfolio_analytics_with_positions(client, monkeypatch, tmp_path):
    """Positions + a stub manager: holdings, sector heat, diversification,
    and correlated-open warnings are all surfaced."""
    import json

    import pandas as pd

    import core.dashboard as dash
    import risk_manager
    rs = tmp_path / "risk_state.json"
    rs.write_text(json.dumps({"current_capital": 10000, "open_positions": {
        "BTC": {"size_usd": 1000, "direction": "BUY", "entry_price": 50000},
        "ETH": {"size_usd": 500, "direction": "BUY", "entry_price": 3000}}}))
    monkeypatch.setattr(risk_manager, "RISK_STATE_PATH", str(rs))

    class StubPM:
        def get_sector(self, a):
            return "CRYPTO"

        def get_correlated_assets(self, a, open_only=None):
            return ["ETH"] if a == "BTC" else ["BTC"]

        def get_diversification_score(self, fractions):
            return 42.0

        def get_portfolio_heat(self, fractions):
            return {"CRYPTO": sum(fractions.values())}

        def get_correlation_matrix(self):
            return pd.DataFrame([[1.0, 0.8], [0.8, 1.0]],
                                index=["BTC", "ETH"], columns=["BTC", "ETH"])

    monkeypatch.setattr(dash, "portfolio_manager", lambda: StubPM())

    d = client.get("/api/portfolio").json()
    assert len(d["holdings"]) == 2
    assert d["diversification"] == 42.0
    # 1500 / 10000 = 0.15 CRYPTO exposure, under the 0.35 limit
    crypto = next(h for h in d["heat"] if h["sector"] == "CRYPTO")
    assert round(crypto["exposure"], 3) == 0.15 and crypto["over"] is False
    btc = next(h for h in d["holdings"] if h["asset"] == "BTC")
    assert "ETH" in btc["correlated_open"]

    # render the HTML too - exercises the sector-heat bar + correlation heatmap
    # template paths (not just the JSON snapshot)
    html = client.get("/portfolio")
    assert html.status_code == 200
    assert "CRYPTO" in html.text and "BTC" in html.text


def test_whatif_page_renders(client):
    r = client.get("/whatif")
    assert r.status_code == 200
    assert "What-If Simulator" in r.text


def test_api_whatif_assets_mode(client, monkeypatch):
    """Assets mode forwards only known tickers and the chosen strategy."""
    import whatif_simulator
    captured = {}

    def fake_simulate(assets, capital=10000.0, days_back=90, strategy="equal"):
        captured["assets"] = list(assets)
        captured["strategy"] = strategy
        return {"initial": 1000, "final": 1100, "return_pct": 10.0, "max_drawdown": 2.0,
                "sharpe": 1.2, "trades": 3,
                "equity_curve": [["2026-01-01", 1000], ["2026-01-02", 1100]],
                "per_asset": {"BTC": {"return_pct": 10.0, "trades": 3, "max_dd": 2.0}}}

    monkeypatch.setattr(whatif_simulator, "simulate", fake_simulate)
    r = client.post("/api/whatif", json={
        "mode": "assets", "assets": ["BTC", "NOPE"], "capital": 1000,
        "days_back": 90, "strategy": "kelly"})
    assert r.status_code == 200
    d = r.json()
    assert d["final"] == 1100
    assert captured["assets"] == ["BTC"]      # NOPE filtered out
    assert captured["strategy"] == "kelly"


def test_api_whatif_top_mode(client, monkeypatch):
    import whatif_simulator

    def fake_top(n=5, capital=10000.0, days_back=90):
        return {"initial": 5000, "final": 5500, "return_pct": 10.0, "max_drawdown": 1.0,
                "sharpe": 1.0, "trades": 5, "equity_curve": [["d", 5000], ["e", 5500]],
                "per_asset": {}}

    monkeypatch.setattr(whatif_simulator, "simulate_top_n", fake_top)
    r = client.post("/api/whatif", json={"mode": "top", "top_n": 3, "capital": 5000, "days_back": 60})
    assert r.status_code == 200 and r.json()["final"] == 5500


def test_api_whatif_no_valid_assets(client):
    r = client.post("/api/whatif", json={"mode": "assets", "assets": ["NOPE"], "capital": 1000})
    assert r.status_code == 200 and "error" in r.json()


def test_api_reconcile(client, monkeypatch):
    import performance_tracker
    monkeypatch.setattr(performance_tracker, "update_actuals",
                        lambda: {"pending": 5, "reconciled": 3})
    r = client.post("/api/reconcile")
    assert r.status_code == 200
    assert r.json() == {"pending": 5, "reconciled": 3}


def test_api_reconcile_error(client, monkeypatch):
    import performance_tracker

    def boom():
        raise RuntimeError("db locked")

    monkeypatch.setattr(performance_tracker, "update_actuals", boom)
    r = client.post("/api/reconcile")
    assert r.status_code == 200
    assert "error" in r.json()


def test_performance_page_has_reconcile_button(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "accuracy_timeseries", lambda: {"current": [], "all": []})
    monkeypatch.setattr(dash, "top_leaderboard", lambda limit=20: [])
    r = client.get("/performance")
    assert r.status_code == 200
    assert "reconcile-btn" in r.text


def test_performance_page_has_meta_shadow_panel(client):
    r = client.get("/performance")
    assert r.status_code == 200
    assert "Meta-sizing shadow" in r.text


def test_performance_page_renders_meta_shadow_sweep(client, monkeypatch):
    import performance_tracker
    monkeypatch.setattr(performance_tracker, "meta_shadow_report", lambda **k: {
        "rows": 40, "baseline_accuracy": 0.52,
        "sweep": [{"thr": 0.55, "kept": 10, "coverage": 0.25, "accuracy": 0.70, "lift": 0.18}],
        "discrimination": {"high_meta_acc": 0.64, "high_meta_n": 22,
                           "low_meta_acc": 0.38, "low_meta_n": 18},
    })
    r = client.get("/performance")
    assert r.status_code == 200
    assert "70.0%" in r.text and "+18.0%" in r.text


def test_research_page_empty(client):
    r = client.get("/research")
    assert r.status_code == 200
    assert "Research" in r.text
    assert "No research runs yet" in r.text        # empty-state


def test_research_page_with_findings(client):
    from core import ar_memory
    ar_memory.findings_append({"ts": "2026-07-03T21:00:00", "mode": "qd",
        "winners": [{"axis": "qd", "adoptable": True, "replicated": True,
                     "clears": 2, "neural_lift": 0.31, "tag": "min dScore 1.20"}]})
    r = client.get("/research")
    assert r.status_code == 200
    assert "REPLICATED" in r.text and "min dScore 1.20" in r.text


def test_api_research(client):
    from core import ar_memory
    ar_memory.findings_append({"ts": "t1", "mode": "axes",
        "winners": [{"axis": "features", "adoptable": False, "tag": "x"}]})
    d = client.get("/api/research").json()
    assert "summary" in d and "rows" in d
    assert any(row["axis"] == "features" for row in d["rows"])


def test_palette_has_research(client):
    d = client.get("/api/palette").json()
    assert any(p[0] == "Research" for p in d["pages"])


def test_radar_shows_live_gate_badge(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    sig = {"asset": "EURUSD", "date": "2026-07-16", "signal": "WAIT",
           "signal_raw": "BUY", "gate_reason": "live-gate: FOREX MAJORS 34% (n=126)",
           "probability": 0.9, "acc": {"n": 20, "correct": 6, "acc": 0.3}}
    monkeypatch.setattr(track_record, "latest_signals", lambda *a, **k: [sig])
    html = client.get("/").text
    assert "gated" in html and "live-gate" in html


def test_radar_tags_a_low_q_call_without_calling_it_gated(client, monkeypatch):
    """A negative walk-forward Score is shown as the call plus a low-q chip;
    "gated" would claim a suppression that did not happen."""
    import core.dashboard as dash
    dash.cache_clear()
    sig = {"asset": "GOOGL", "date": "2026-09-10", "signal": "BUY", "signal_raw": "BUY",
           "gate_reason": "low-q: walk-forward Score -2.40 < 0.0, shown, not suppressed",
           "probability": 0.61, "acc": {"n": 0, "correct": 0, "acc": None}}
    monkeypatch.setattr(track_record, "latest_signals", lambda *a, **k: [sig])
    html = client.get("/").text
    assert ">low-q</span>" in html and ">gated</span>" not in html


def test_api_guru_recalculate_all_starts_and_reports(client, monkeypatch):
    """One POST kicks off the batch in a real (daemon) thread; polling status
    reflects the finished counts. The stub returns instantly - no threading
    internals are patched (that would clobber the global module TestClient uses)."""
    import time

    import guru_report
    import webapp

    with webapp._guru_recalc_lock:
        webapp._guru_recalc["running"] = False  # isolate from other tests

    def _stub(progress=None):
        if progress:
            progress(0, 3, None)
        return {"total": 3, "updated": 2, "skipped": 1, "errors": 0}

    monkeypatch.setattr(guru_report, "recalc_all_stocks", _stub)

    assert client.post("/api/guru/recalculate-all").status_code == 200
    st = {}
    for _ in range(60):
        st = client.get("/api/guru/recalculate-all/status").json()
        if not st["running"]:
            break
        time.sleep(0.05)
    assert st["running"] is False
    assert st["total"] == 3 and st["updated"] == 2 and st["skipped"] == 1


def test_api_guru_recalculate_all_no_double_start(client, monkeypatch):
    """A POST while a batch is running is a no-op: it returns the live status
    and does NOT launch a second batch."""
    import guru_report
    import webapp

    ran = {"n": 0}
    monkeypatch.setattr(guru_report, "recalc_all_stocks",
                        lambda progress=None: ran.__setitem__("n", ran["n"] + 1) or {
                            "total": 0, "updated": 0, "skipped": 0, "errors": 0})
    with webapp._guru_recalc_lock:
        webapp._guru_recalc["running"] = True
    try:
        r = client.post("/api/guru/recalculate-all")
        assert r.status_code == 200
        assert r.json()["running"] is True
        assert ran["n"] == 0  # no second batch spawned
    finally:
        with webapp._guru_recalc_lock:
            webapp._guru_recalc["running"] = False


def _client_with_timing(tmp_path, monkeypatch, action, reason):
    path = str(tmp_path / "market.db")
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT, "
        "probability REAL, actual_next_ret REAL, correct INTEGER, cb_prob REAL, "
        "lstm_prob REAL, sig_shown TEXT, gate_reason TEXT, timing_action TEXT, "
        "timing_reason TEXT)")
    con.execute("INSERT INTO prediction_log VALUES "
                "('2026-06-10','BTC','BUY',0.62,NULL,NULL,0.62,NULL,'BUY',NULL,?,?)",
                (action, reason))
    con.commit()
    con.close()
    con2 = sqlite3.connect(path)
    con2.execute("CREATE TABLE btc (Date TEXT, Close REAL)")
    con2.execute("INSERT INTO btc VALUES ('2026-06-10', 100.0)")
    con2.commit()
    con2.close()
    monkeypatch.setattr(track_record, "DB_PATH", path)
    from core import timing_policy
    monkeypatch.setattr(timing_policy, "timing_on", lambda: True)
    monkeypatch.setattr(timing_policy, "load_policy", lambda path=None: object())
    return TestClient(webapp.app)


def test_radar_shows_timing_badge_on_divergence(tmp_path, monkeypatch):
    client = _client_with_timing(tmp_path, monkeypatch, "STAY_OUT", "confirm")
    r = client.get("/")
    assert "waiting for confirmation" in r.text


def test_radar_no_badge_when_aligned(tmp_path, monkeypatch):
    client = _client_with_timing(tmp_path, monkeypatch, "HOLD", "ok")
    r = client.get("/")
    assert "policy:" not in r.text


def test_radar_no_badge_when_flag_off(tmp_path, monkeypatch):
    client = _client_with_timing(tmp_path, monkeypatch, "STAY_OUT", "confirm")
    from core import timing_policy
    monkeypatch.setattr(timing_policy, "timing_on", lambda: False)
    r = client.get("/")
    assert "policy:" not in r.text


def test_asset_page_shows_full_timing_state(tmp_path, monkeypatch):
    client = _client_with_timing(tmp_path, monkeypatch, "HOLD", "ok")
    r = client.get("/asset/BTC")
    assert "policy: holding" in r.text  # shown even though not a divergence


def test_asset_page_no_timing_when_flag_off(tmp_path, monkeypatch):
    client = _client_with_timing(tmp_path, monkeypatch, "HOLD", "ok")
    from core import timing_policy
    monkeypatch.setattr(timing_policy, "timing_on", lambda: False)
    r = client.get("/asset/BTC")
    assert "policy:" not in r.text


def test_risk_page_can_declare_the_real_account(client):
    # Without these three editable rows the level sheet can never be told what
    # the real account is, and it would keep sizing off a paper balance.
    r = client.get("/risk")
    assert r.status_code == 200
    for key in ("equity", "risk_per_trade", "fee_rate"):
        assert f'data-key="{key}"' in r.text


def test_levels_page_renders_with_a_reason_when_there_are_no_bars(client):
    # The fixture DB has a prediction_log row for BTC but no price table, so the
    # sheet must still render and must say why the row has no levels.
    r = client.get("/levels")
    assert r.status_code == 200
    assert "BTC" in r.text
    assert "no_bars" in r.text


class _FakeProc:
    """A process that is alive until told otherwise, so no scan is ever spawned."""

    def __init__(self, alive=True):
        self.pid = 4321
        self._alive = alive

    def poll(self):
        return None if self._alive else 0


def test_the_levels_sheet_can_be_searched_by_ticker(client):
    """847 assets make an unfiltered sheet unreadable, and the row needs the
    ticker as data for the filter to have anything to match on."""
    r = client.get("/levels")
    assert 'id="q"' in r.text
    assert 'data-asset="BTC"' in r.text


def test_the_scan_button_starts_a_radar_pass_not_a_page_refresh(client, monkeypatch):
    """The sheet is rebuilt on every request, so refreshing can never add a
    setup. Only a scan writing a new signal can."""
    import webapp
    seen = {}

    def _popen(cmd, **kw):
        seen["cmd"] = cmd
        return _FakeProc()

    monkeypatch.setattr(webapp, "_SCAN_PROC", None)
    monkeypatch.setattr(webapp.subprocess, "Popen", _popen)
    body = client.post("/api/levels/scan").json()
    assert body["started"] is True
    assert seen["cmd"][1].endswith("predict.py")
    assert client.get("/api/levels/scan/status").json()["running"] is True


def test_a_second_scan_is_refused_while_one_is_running(client, monkeypatch):
    """Two radar passes writing the same journal at once is not a faster scan."""
    import webapp
    monkeypatch.setattr(webapp, "_SCAN_PROC", _FakeProc())
    body = client.post("/api/levels/scan").json()
    assert body["started"] is False
    assert "already running" in body["reason"]


def test_a_finished_scan_stops_being_reported_as_running(client, monkeypatch):
    """The page polls this to know when to reload; a guard that never clears
    would leave the button dead until uvicorn restarts."""
    import webapp
    monkeypatch.setattr(webapp, "_SCAN_PROC", _FakeProc(alive=False))
    assert client.get("/api/levels/scan/status").json()["running"] is False


class _Done:
    """subprocess.run's result for a per-asset scan that finished."""

    def __init__(self, stdout, returncode=0):
        self.stdout = stdout
        self.returncode = returncode


def test_asset_scan_fetches_then_scores_only_that_asset(client, monkeypatch):
    """The card's button is the radar for one asset: fresh bars first, or it
    would re-score the bar the morning scan already journalled."""
    import webapp
    seen = {}

    def _run(cmd, **kw):
        seen["cmd"] = cmd
        return _Done("noise\n[fetch] BTC: +1 daily bar(s)\nmore noise\n")

    monkeypatch.setattr(webapp, "_SCAN_PROC", None)
    monkeypatch.setattr(webapp.subprocess, "run", _run)
    body = client.post("/api/radar/scan/btc").json()
    assert seen["cmd"][1].endswith("predict.py")
    assert seen["cmd"][2:] == ["--assets", "BTC", "--fetch"]
    assert body == {"started": True, "ok": True, "fetch": "BTC: +1 daily bar(s)"}


def test_asset_scan_is_refused_while_the_full_radar_runs(client, monkeypatch):
    import webapp
    monkeypatch.setattr(webapp, "_SCAN_PROC", _FakeProc())
    monkeypatch.setattr(webapp.subprocess, "run",
                        lambda *a, **k: pytest.fail("must not start a second writer"))
    body = client.post("/api/radar/scan/BTC").json()
    assert body["started"] is False


def test_asset_scan_rejects_an_unknown_asset(client):
    assert client.post("/api/radar/scan/NOPE123").status_code == 404


def test_asset_page_has_the_scan_button(client):
    r = client.get("/asset/BTC")
    assert 'id="asset-scan-btn"' in r.text


def test_asset_page_shows_the_trade_levels(client, monkeypatch):
    """The card answers "where do I enter and where do I bail", beside the
    signal. Sizing is not here on purpose: it needs an equity figure and lives
    on the trade-levels sheet."""
    import webapp
    monkeypatch.setattr(webapp.levels_mod, "levels", lambda bars, signal, segment=None, **kw: {
        "close": 100.0, "atr": 2.0, "entry_low": 99.0, "entry_high": 101.0,
        "stop": 96.0, "trailing": False, "status": "ok"})
    r = client.get("/asset/BTC")
    assert r.status_code == 200
    assert "Entry zone" in r.text
    assert "96" in r.text and "99" in r.text and "101" in r.text
    assert "Stop" in r.text


def test_the_card_shows_the_fill_share_and_the_usual_moves(client, monkeypatch):
    import webapp
    monkeypatch.setattr(webapp.levels_mod, "levels", lambda bars, signal, segment=None, **kw: {
        "side": 1, "close": 100.0, "atr": 2.0, "entry_low": 99.0, "entry_high": 101.0,
        "stop": 96.0, "trailing": False, "status": "ok"})
    monkeypatch.setattr(webapp.levels_mod, "fill_chance", lambda *a, **k: 0.42)
    monkeypatch.setattr(webapp.levels_mod, "range_forecast",
                        lambda *a, **k: {"typical": 0.02, "q90": 0.035, "atr": 0.02})
    monkeypatch.setattr(webapp.levels_mod, "move_band", lambda bars, h, **k:
                        {"typical": 0.01 * h, "q90": 0.02 * h, "n": 100})
    r = client.get("/asset/BTC")
    assert r.status_code == 200
    assert "a limit at 99 filled next day on 42% of past days" in r.text
    assert "Usual move, 20 days" in r.text and "&plusmn;20.00" in r.text


def test_the_card_says_why_there_are_no_levels_on_wait(client, monkeypatch):
    """A blank panel reads as a bug. WAIT has no side, so it has no levels."""
    import webapp
    monkeypatch.setattr(webapp.levels_mod, "levels", lambda bars, signal, segment=None, **kw: {
        "close": None, "atr": None, "entry_low": None, "entry_high": None,
        "stop": None, "trailing": False, "status": "no_signal"})
    r = client.get("/asset/BTC")
    assert r.status_code == 200
    assert "no side while the signal is WAIT" in r.text


def test_a_trailing_stop_says_so(client, monkeypatch):
    import webapp
    monkeypatch.setattr(webapp.levels_mod, "levels", lambda bars, signal, segment=None, **kw: {
        "close": 100.0, "atr": 2.0, "entry_low": 99.0, "entry_high": 101.0,
        "stop": 97.5, "trailing": True, "status": "ok"})
    r = client.get("/asset/BTC")
    assert "Trailing stop" in r.text


def test_the_card_says_where_its_levels_came_from(client, monkeypatch):
    """A fitted policy moves every entry zone and stop in the product. Silent is
    the one thing it must not be."""
    import webapp
    monkeypatch.setattr(webapp.levels_mod, "levels", lambda bars, signal, segment=None, **kw: {
        "close": 100.0, "atr": 2.0, "entry_low": 99.0, "entry_high": 101.0,
        "stop": 96.0, "trailing": False, "status": "ok"})
    monkeypatch.setattr(webapp.levels_mod, "policy_evidence", lambda path=None: None)
    r = client.get("/asset/BTC")
    assert "shipped constants" in r.text

    monkeypatch.setattr(webapp.levels_mod, "policy_evidence", lambda path=None: {
        "adopted": "2026-08-19T10:00:00", "p": 0.0007, "n": 194, "mean_d": 0.0005})
    r = client.get("/asset/BTC")
    assert "fitted" in r.text and "2026-08-19" in r.text and "194 assets" in r.text


def test_the_card_labels_quote_the_multipliers_actually_used(client, monkeypatch):
    """They used to say "half an ATR" and "two ATR" in fixed text, which a fitted
    policy would turn into a lie."""
    import webapp
    monkeypatch.setattr(webapp.levels_mod, "levels", lambda bars, signal, segment=None, **kw: {
        "close": 100.0, "atr": 2.0, "entry_low": 98.4, "entry_high": 101.6,
        "stop": 93.0, "trailing": False, "status": "ok"})
    r = client.get("/asset/BTC")
    assert "0.8 ATR either side" in r.text     # (101.6 - 100) / 2
    assert "3.5 ATR against" in r.text         # (100 - 93) / 2


def test_market_page_shows_the_market_wide_tail_risk(client, monkeypatch):
    """Per asset this was always visible; across the market it was nowhere, and
    it is the only reading on the page that actually gates trading."""
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "tail_index", lambda: {
        "BTC": 0.99, "ETH": 0.91, "NVDA": 0.75, "SP500": 0.30, "GOLD": None})
    r = client.get("/market")
    assert r.status_code == 200
    assert "Taleb risk across the market" in r.text
    assert "cannot be entered" in r.text         # something is over the hard cap
    assert "/asset/BTC" in r.text                # the worst names are reachable


def test_market_page_counts_every_band_and_says_when_nothing_is_gated(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "tail_index", lambda: {"SP500": 0.5, "GOLD": 0.4})
    r = client.get("/market")
    assert "no asset is under a tail-risk gate" in r.text


def test_market_page_shows_breadth_and_correlation_stress(client, monkeypatch):
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "market_breadth", lambda: {
        "BUY": 7, "SELL": 3, "WAIT": 190, "total": 200, "actionable": 10})
    monkeypatch.setattr(dash, "correlation_stress", lambda: {
        "avg_corr": 0.72, "label": "everything moving together",
        "score": 72, "zone": "g-bad"})
    r = client.get("/market")
    assert "Breadth and correlation" in r.text
    assert "10 of 200 actionable" in r.text
    assert "everything moving together" in r.text
    assert "0.72" in r.text


def test_market_page_survives_a_correlation_read_with_no_data(client, monkeypatch):
    """correlation_stress degrades to a null average; the panel must still render."""
    import core.dashboard as dash
    dash.cache_clear()
    monkeypatch.setattr(dash, "correlation_stress", lambda: {
        "avg_corr": None, "label": "no data", "score": 0, "zone": ""})
    r = client.get("/market")
    assert r.status_code == 200
    assert "no data" in r.text


def test_the_research_page_says_who_chose_each_cycle():
    from fastapi.testclient import TestClient

    import webapp
    snap = webapp._research_snapshot()
    assert "director" in snap
    assert snap["director"]["mode"] in ("llm", "rl", "alternate")
    r = TestClient(webapp.app).get("/research")
    assert r.status_code == 200
    assert "Campaign director" in r.text


def _patch_experience_base(monkeypatch, funnel=None, levers=None, genomes=None,
                           generations=None):
    from core import experience
    monkeypatch.setattr(experience, "funnel", lambda base=None: funnel or {
        "tried": 0, "journalled": 0, "cleared_once": 0,
        "cleared_twice": 0, "adopted": 0})
    monkeypatch.setattr(experience, "levers", lambda base=None: levers or [])
    monkeypatch.setattr(experience, "genomes", lambda base=None: genomes or [])
    monkeypatch.setattr(experience, "generations",
                        lambda db_path=None: generations or [])


def test_experience_page_renders_the_funnel(client, monkeypatch):
    _patch_experience_base(monkeypatch, funnel={
        "tried": 1955, "journalled": 49, "cleared_once": 18,
        "cleared_twice": 11, "adopted": 1})
    r = client.get("/experience")
    assert r.status_code == 200
    assert "1955" in r.text and "49" in r.text


def test_experience_page_lists_levers(client, monkeypatch):
    _patch_experience_base(monkeypatch, levers=[
        {"lever": "drop:vol_z", "genomes": 7, "flagged": 2, "replicated": 1,
         "adopted": 0, "neural_lift": -0.5}])
    r = client.get("/experience")
    assert "drop:vol_z" in r.text


def test_experience_page_lists_genomes_with_a_link_to_each(client, monkeypatch):
    _patch_experience_base(monkeypatch, genomes=[
        {"sig": "abc123def456", "levers": ["drop:vol_z"]}])
    r = client.get("/experience")
    assert r.status_code == 200
    assert "abc123def456"[:12] in r.text
    assert '/experience?sig=abc123def456"' in r.text


def test_experience_page_survives_a_broken_source(client, monkeypatch):
    from core import experience

    def boom(base=None):
        raise ValueError("unreadable")

    _patch_experience_base(monkeypatch)
    monkeypatch.setattr(experience, "levers", boom)
    r = client.get("/experience")
    assert r.status_code == 200
    assert "levers" in r.text.lower()


def test_experience_api_returns_json(client, monkeypatch):
    _patch_experience_base(monkeypatch, funnel={
        "tried": 3, "journalled": 2, "cleared_once": 1,
        "cleared_twice": 0, "adopted": 0})
    assert client.get("/api/experience").json()["funnel"]["tried"] == 3


def test_experience_is_in_the_palette(client):
    assert ["Experience", "/experience"] in client.get("/api/palette").json()["pages"]


def test_experience_page_lists_neighbours(client, monkeypatch):
    from core import experience
    _patch_experience_base(monkeypatch)
    monkeypatch.setattr(experience, "genome", lambda sig, base=None: {
        "sig": sig, "genome": {}, "levers": [], "findings": [],
        "verdicts": [], "clears": 0})
    monkeypatch.setattr(experience, "similar", lambda sig, k=10, base=None: [
        {"sig": "def456", "shared": ["drop:vol_z"], "overlap": 0.5}])
    r = client.get("/experience?sig=abc")
    assert r.status_code == 200
    assert "drop:vol_z" in r.text


def test_experience_page_renders_verdicts_for_the_selected_genome(client, monkeypatch):
    from core import experience
    _patch_experience_base(monkeypatch)
    monkeypatch.setattr(experience, "genome", lambda sig, base=None: {
        "sig": sig, "genome": {}, "levers": [], "findings": [],
        "verdicts": [{"file": "_ab_genomes_20260801-0000.json",
                      "value_raw": 1.2, "p_raw": 0.02, "n_raw": 14,
                      "sd_raw": 3.0, "mde": 2.4, "powered": False,
                      "promoted": 3, "demoted": 10}],
        "clears": 0})
    monkeypatch.setattr(experience, "similar", lambda sig, k=10, base=None: [])
    r = client.get("/experience?sig=abc")
    assert r.status_code == 200
    assert "_ab_genomes_20260801-0000.json" in r.text
    assert "2.4" in r.text  # mde
    assert "no" in r.text.lower()  # powered False


def test_experience_page_renames_findings_verdict_column_to_tag(client, monkeypatch):
    from core import experience
    _patch_experience_base(monkeypatch)
    monkeypatch.setattr(experience, "genome", lambda sig, base=None: {
        "sig": sig, "genome": {}, "levers": [],
        "findings": [{"ts": "2026-08-01T00:00:00", "axis": "pruning",
                      "p": 0.01, "value": 1.5, "tag": "ok"}],
        "verdicts": [], "clears": 0})
    monkeypatch.setattr(experience, "similar", lambda sig, k=10, base=None: [])
    r = client.get("/experience?sig=abc")
    assert r.status_code == 200
    assert "<th>Tag</th>" in r.text
    assert "<th>Verdict</th>" not in r.text


def test_experience_page_findings_table_has_an_empty_state(client, monkeypatch):
    from core import experience
    _patch_experience_base(monkeypatch)
    monkeypatch.setattr(experience, "genome", lambda sig, base=None: {
        "sig": sig, "genome": {}, "levers": [], "findings": [],
        "verdicts": [], "clears": 0})
    monkeypatch.setattr(experience, "similar", lambda sig, k=10, base=None: [])
    r = client.get("/experience?sig=abc")
    assert r.status_code == 200
    assert "No findings recorded" in r.text


def test_experience_page_names_similar_when_similar_fails(client, monkeypatch):
    from core import experience
    _patch_experience_base(monkeypatch)
    monkeypatch.setattr(experience, "genome", lambda sig, base=None: {
        "sig": sig, "genome": {}, "levers": [], "findings": [],
        "verdicts": [], "clears": 0})

    def boom(sig, k=10, base=None):
        raise ValueError("unreadable")

    monkeypatch.setattr(experience, "similar", boom)
    r = client.get("/api/experience?sig=abc")
    assert r.status_code == 200
    assert r.json()["errors"] == ["similar"]


def test_experience_page_names_genome_when_genome_fails(client, monkeypatch):
    from core import experience
    _patch_experience_base(monkeypatch)

    def boom(sig, base=None):
        raise ValueError("unreadable")

    monkeypatch.setattr(experience, "genome", boom)
    monkeypatch.setattr(experience, "similar", lambda sig, k=10, base=None: [])
    r = client.get("/api/experience?sig=abc")
    assert r.status_code == 200
    assert r.json()["errors"] == ["genome"]


def _patch_accuracy_panels(monkeypatch, calibration=None, by_asset=None,
                           level_outcomes=None, generations=None):
    import performance_tracker as pt
    from core import experience
    monkeypatch.setattr(pt, "calibration", lambda **k: calibration or [])
    monkeypatch.setattr(pt, "accuracy_by_asset", lambda **k: by_asset or [])
    monkeypatch.setattr(pt, "level_outcomes", lambda **k: level_outcomes or {"rows": []})
    monkeypatch.setattr(experience, "generations", lambda **k: generations or [])


def test_performance_page_renders_calibration_panel(client, monkeypatch):
    _patch_accuracy_panels(monkeypatch, calibration=[
        {"lo": 0.55, "hi": 0.60, "n": 2, "accuracy": 0.5},
        {"lo": 0.70, "hi": 1.01, "n": 1, "accuracy": 0.0},
    ])
    r = client.get("/performance")
    assert r.status_code == 200
    assert "Calibration" in r.text and "0.55 to 0.60" in r.text


def test_performance_page_renders_accuracy_by_asset_panel(client, monkeypatch):
    _patch_accuracy_panels(monkeypatch, by_asset=[
        {"asset": "ETH", "n": 2, "accuracy": 0.0},
        {"asset": "BTC", "n": 2, "accuracy": 1.0},
    ])
    r = client.get("/performance")
    assert r.status_code == 200
    assert "Accuracy by asset" in r.text and "ETH" in r.text


def test_performance_page_folds_resolved_level_rows_into_trade_levels(client, monkeypatch):
    import performance_tracker as pt
    monkeypatch.setattr(pt, "level_summary", lambda **k: {
        "issued": 5, "resolved": 2, "entered": 2, "pending": 3,
        "stopped": 1, "flipped": 1, "no_entry": 0, "avg_ret": 0.01,
        "win_pct": 50.0, "first": "2026-06-01", "last": "2026-06-02"})
    _patch_accuracy_panels(monkeypatch, level_outcomes={
        "rows": [{"date": "2026-06-02", "asset": "ETH", "signal": "SELL",
                  "exit_reason": "signal", "bars_held": 5, "ret_net": 0.04}]})
    r = client.get("/performance")
    assert r.status_code == 200
    assert "Trade levels" in r.text and "+4.00" in r.text
    # only one panel, and one definition of "resolved", is on the page
    assert "Issued levels" not in r.text


def test_performance_page_renders_generations_panel(client, monkeypatch):
    _patch_accuracy_panels(monkeypatch, generations=[
        {"model_version": "v3", "n": 10, "reconciled": 8, "accuracy": 0.6,
         "first": "2026-06-01", "last": "2026-06-10"}])
    r = client.get("/performance")
    assert r.status_code == 200
    assert "Generations" in r.text and "v3" in r.text


def test_performance_page_survives_a_broken_accuracy_panel(client, monkeypatch):
    import performance_tracker as pt
    from core import experience

    def boom(**k):
        raise ValueError("unreadable")

    monkeypatch.setattr(pt, "calibration", boom)
    monkeypatch.setattr(pt, "accuracy_by_asset", lambda **k: [])
    monkeypatch.setattr(pt, "level_outcomes", lambda **k: {"rows": []})
    monkeypatch.setattr(experience, "generations", lambda **k: [])
    r = client.get("/performance")
    assert r.status_code == 200
    assert "Calibration" in r.text
    # the broken panel names itself, rather than reading as no data
    assert "calibration" in r.text.lower()
    assert "Could not read" in r.text


def test_asset_card_falls_back_to_no_table_message_when_stats_file_absent(client, monkeypatch, tmp_path):
    # Same pattern as test_asset_page_shows_the_trade_levels: force the levels
    # panel to status "ok" so the statgrid (and the payoff stat inside it)
    # renders. PAYOFF_STATS_PATH points at a file that doesn't exist, so this
    # exercises the {% else %} (no-table) branch specifically, and is
    # identical on any machine regardless of whether the real (gitignored)
    # payoff_stats.json happens to exist there.
    import webapp
    monkeypatch.setattr(webapp.levels_mod, "levels", lambda bars, signal, segment=None, **kw: {
        "close": 100.0, "atr": 2.0, "entry_low": 99.0, "entry_high": 101.0,
        "stop": 96.0, "trailing": False, "status": "ok"})
    monkeypatch.setattr(webapp, "PAYOFF_STATS_PATH",
                        str(tmp_path / "no_such_payoff_stats.json"))
    body = client.get("/asset/SBER").text
    assert "Expected payoff" in body
    assert "no payoff table fitted yet" in body
    # The slot used to read "none on purpose". Filling it is the whole point.
    assert "none on purpose" not in body


def test_asset_card_renders_a_negative_long_and_positive_short_payoff_through_jinja(client, monkeypatch, tmp_path):
    # test_a_negative_expectation_is_not_softened below proves the arithmetic
    # in isolation, but never touches the template. This test writes the same
    # shape of fixture table to a real file on disk (never the repo's real
    # payoff_stats.json) and renders the actual asset page through Jinja, so a
    # typo in the populated branch - wrong field name, a broken %+.2f filter
    # argument, a missing payoff.short reference, or the t-buy/t-sell colour
    # conditions swapped - would fail this test.
    monkeypatch.setattr(webapp.levels_mod, "levels", lambda bars, signal, segment=None, **kw: {
        "close": 100.0, "atr": 2.0, "entry_low": 99.0, "entry_high": 101.0,
        "stop": 96.0, "trailing": False, "status": "ok"})
    stats_path = tmp_path / "fixture_payoff_stats.json"
    stats_path.write_text(json.dumps({"asset": {}, "class": {"ru": {
        "BUY": {"n": 900, "mean": -0.5, "q10": -2.0, "q90": 1.0},
        "SELL": {"n": 900, "mean": 0.2, "q10": -1.5, "q90": 1.6}}}}))
    monkeypatch.setattr(webapp, "PAYOFF_STATS_PATH", str(stats_path))

    body = client.get("/asset/SBER").text

    # long: BUY prior mean -0.5 ATR * (atr/close 0.02) = -1.00%, in t-sell.
    assert '<b class="t-sell">-1.00%</b>' in body
    # short: SELL prior mean +0.2 ATR * 0.02 = +0.40%, in t-buy.
    assert '<b class="t-buy">+0.40%</b>' in body
    assert "80% band -4.0% to +2.0%" in body
    assert "&middot; prior" in body
    # No asset-level cell in the fixture table, so the evidence line falls
    # back to the class cell's own n - the reader can tell a 900-observation
    # number from a thin one.
    assert "900 on class ru" in body
    assert "none on purpose" not in body


def test_a_negative_expectation_is_not_softened():
    # BUY class-level mean is negative for ru in the real fitted table. A panel
    # that rounds that to a dash, or hides it, defeats its own purpose.
    ctx = webapp._payoff_context(
        "SBER", atr=2.0, close=100.0,
        table={"asset": {}, "class": {"ru": {
            "BUY": {"n": 900, "mean": -0.5, "q10": -2.0, "q90": 1.0},
            "SELL": {"n": 900, "mean": 0.2, "q10": -1.5, "q90": 1.6}}}})
    assert ctx["long"]["pct"] < 0
    assert ctx["short"]["pct"] > 0


def test_a_missing_payoff_table_degrades_rather_than_raises():
    ctx = webapp._payoff_context("SBER", atr=2.0, close=100.0, table=None)
    assert ctx["long"] is None and ctx["short"] is None


def test_analyst_page_renders_with_an_empty_log(client, monkeypatch, tmp_path):
    # Points the store at a tmp database on purpose. Reading the real
    # market.db made this test pass only while nobody had run the agent, and
    # it started failing the moment real judgments appeared - a test about the
    # empty branch has to create the empty branch, not hope for it.
    from core.analyst import store
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "empty.db"))
    body = client.get("/analyst").text
    assert "Analyst Agent" in body
    assert "No scored judgments yet" in body


def test_analyst_run_refuses_when_the_kill_switch_is_on(client, monkeypatch):
    # Parity with the CLI: GTRADE_ANALYST=0 must mean the same thing on the web
    # as it does in the terminal, or the switch is not a switch.
    monkeypatch.setenv("GTRADE_ANALYST", "0")
    called = []
    monkeypatch.setattr(webapp.subprocess, "Popen",
                        lambda *a, **k: called.append(a) or None)
    d = client.post("/api/analyst/run").json()
    assert d["started"] is False
    assert "GTRADE_ANALYST=0" in d["reason"]
    assert called == []


def test_analyst_run_starts_a_pass_and_reports_the_pid(client, monkeypatch):
    monkeypatch.setenv("GTRADE_ANALYST", "1")

    class _Proc:
        pid = 4321

        def poll(self):
            return None          # still running

    monkeypatch.setattr(webapp, "_ANALYST_PROC", None)
    monkeypatch.setattr(webapp.subprocess, "Popen", lambda *a, **k: _Proc())
    d = client.post("/api/analyst/run").json()
    assert d == {"started": True, "pid": 4321}


def test_analyst_run_refuses_a_second_pass_while_one_is_running(client, monkeypatch):
    # The expensive mistake this guard exists for: a double click paying for
    # every eligible asset twice.
    monkeypatch.setenv("GTRADE_ANALYST", "1")

    class _Proc:
        pid = 99

        def poll(self):
            return None

    monkeypatch.setattr(webapp, "_ANALYST_PROC", _Proc())
    spawned = []
    monkeypatch.setattr(webapp.subprocess, "Popen",
                        lambda *a, **k: spawned.append(a))
    d = client.post("/api/analyst/run").json()
    assert d["started"] is False and d["pid"] == 99
    assert spawned == [], "a second pass was spawned while one was running"


def test_analyst_run_starts_again_once_the_previous_pass_exited(client, monkeypatch):
    monkeypatch.setenv("GTRADE_ANALYST", "1")

    class _Done:
        pid = 1

        def poll(self):
            return 0             # exited

    class _New:
        pid = 2

        def poll(self):
            return None

    monkeypatch.setattr(webapp, "_ANALYST_PROC", _Done())
    monkeypatch.setattr(webapp.subprocess, "Popen", lambda *a, **k: _New())
    assert client.post("/api/analyst/run").json() == {"started": True, "pid": 2}


def test_every_page_carries_the_analyst_link_in_the_nav(client):
    # The nav is hardcoded in base.html; the /api/palette list is a separate
    # thing. Adding a page to one and not the other is how /analyst shipped
    # reachable by URL but invisible on every page.
    for path in ("/", "/analyst"):
        assert 'href="/analyst"' in client.get(path).text, path


def test_the_command_palette_also_offers_the_analyst_page(client):
    pages = client.get("/api/palette").json()["pages"]
    assert ["Analyst", "/analyst"] in pages


def test_experience_is_reachable_but_not_in_the_nav(client):
    # Kept off the nav bar the way Research is, so the top row stays the pages
    # looked at daily. Both are still one Ctrl+K away, which is why the palette
    # assertion below sits next to this one: dropping a page from the nav
    # without leaving it in the palette makes it unreachable, not tidy.
    assert 'href="/experience"' not in client.get("/").text
    assert client.get("/experience").status_code == 200
    assert ["Experience", "/experience"] in client.get("/api/palette").json()["pages"]


def test_research_stays_off_the_nav_too(client):
    assert 'href="/research"' not in client.get("/").text
    assert ["Research", "/research"] in client.get("/api/palette").json()["pages"]


def test_an_asset_with_a_champion_and_a_bar_but_no_row_is_named_not_filed(client, monkeypatch, tmp_path):
    """The category that did not exist, and the reason BRK-B was invisible.

    "no bar today" used to be computed as `absent - no_champion`, so anything
    absent with a champion was reported that way without the bar being looked
    at once. BRK-B had current bars and a working champion the whole time, and
    the panel filed it under a reason that was false. A count obtained by
    subtraction can only ever describe the cases someone already thought of.
    """
    import performance_tracker as pt
    con = sqlite3.connect(pt.DB_PATH)
    con.execute("CREATE TABLE btc (Date TEXT, close REAL)")
    con.execute("INSERT INTO btc VALUES ('2026-06-10', 100.0)")
    con.commit()
    con.close()
    # a champion for BTC, so it cannot fall into "untrained", and BTC's newest
    # journal row is 2026-06-10 - the snapshot date - so it IS covered; the
    # asset the panel must explain is any OTHER map entry, which has neither.
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({a: {"score": 1.0} for a in webapp.FULL_ASSET_MAP}),
                   encoding="utf-8")
    monkeypatch.setattr(webapp, "REGISTRY_PATH", str(reg))

    body = client.get("/").text
    # every absent asset now has a champion, and none of them has a bar in this
    # fixture database, so they must be reported as missing a bar rather than
    # as untrained - and nothing may be attributed by subtraction
    assert "untrained" not in body
    assert "with no bar today" in body


def test_the_radar_says_how_much_of_the_universe_it_covers(client):
    # The radar showed 824 of 849 assets and said nothing about the other 25,
    # so the only way to learn why was to query the database by hand. Both
    # reasons are legitimate - no champion means no prediction is possible, no
    # bar dated today means log_prediction deliberately writes no row - but a
    # page that omits assets silently is indistinguishable from one that lost
    # them. The fixture database covers almost none of the map, so the line
    # must appear.
    from config import FULL_ASSET_MAP
    body = client.get("/").text
    assert "of %d absent" % len(FULL_ASSET_MAP) in body
    assert "untrained" in body or "no bar today" in body
    # the three reasons must add up to the total: a leftover that belongs to
    # none of them is the bug this panel exists to surface, not a rounding
    s = webapp._summary(track_record.latest_signals(), [])
    assert (s["absent_no_champion"] + s["absent_no_bar_today"]
            + s.get("absent_macro_indicators", 0)
            + s["absent_unexplained"]) == s["absent"]


def test_the_summary_splits_absences_by_cause(monkeypatch):
    import webapp as w
    monkeypatch.setattr(w, "_load_json", lambda p, d: {"HASMODEL": {}})
    monkeypatch.setattr(w, "FULL_ASSET_MAP",
                        {"SHOWN": "S", "HASMODEL": "H", "NOMODEL": "N"})
    signals = [{"asset": "SHOWN", "signal": "BUY", "date": "2026-08-27",
                "acc": {"n": 0, "correct": 0}}]
    s = w._summary(signals, [])
    assert s["universe"] == 3
    assert s["absent"] == 2
    # HASMODEL is in the registry, so its absence is a missing bar, not a
    # missing model; NOMODEL is the other way round.
    assert s["absent_no_champion"] == 1
    assert s["absent_no_bar_today"] == 1


def _fake_standings():
    """The shape score.standings returns, with the live log's own numbers."""
    return {
        "agent": {"mae": 0.4667, "beats": ["zero", "ensemble"]},
        "baselines": {"zero": {"mae": 0.4864}, "empirical": {"mae": 0.4664},
                      "ensemble": {"mae": 0.5559}},
        "coverage": {"n": 32, "inside": 26, "rate": 0.8125},
        "disagreement": {"n": 18, "agent_mae": 0.5492, "ensemble_mae": 0.6244},
        "conviction": {"n": 26, "rho": -0.125, "p": 0.543,
                       "informative": "unknown",
                       "by_conviction": {2: {"hits": 3, "n": 5, "rate": 0.6},
                                         4: {"hits": 3, "n": 7, "rate": 0.4286}}},
        "payoff_agreement": {"n": 32, "agree": 16, "agree_rate": 0.5,
                             "agree_mae": 0.4164, "disagree_mae": 0.5171},
        "control": {"mae": 0.4667, "mae_shuffled": 0.4990, "n": 32,
                    "survives_shuffle": True},
    }


def test_the_analyst_page_shows_what_decides_the_verdict(client, monkeypatch):
    """The page asks "is it worth believing yet" and used to answer with the
    sample size alone: not one comparison, not the control, not the verdict.
    Each panel below is a question a person came to the page with."""
    import analyst as analyst_cli
    from core.analyst import score as sc

    monkeypatch.setattr(analyst_cli, "_load_table", lambda: {"asset": {}, "class": {}})
    monkeypatch.setattr(analyst_cli, "_score_baselines",
                        lambda t: ([{}] * 32, {}, 0, 0))
    monkeypatch.setattr(sc, "standings", lambda rows, base: _fake_standings())

    body = client.get("/analyst").text
    assert "HOLD" in body
    # the failing conditions have to be named, not just the word
    assert "beats empirical" in body and "sample" in body
    # the baselines, and the one number that says the measurement worked
    for token in ("0.4864", "0.5559", "0.4990"):
        assert token in body, token
    assert "yes, so it measured nothing" in body
    # the two diagnostics that carry the strongest signal in the log
    assert "0.4164" in body and "0.5171" in body
    assert "cannot tell yet" in body


def test_a_broken_standings_does_not_take_the_page_down(client, monkeypatch):
    """The log is the point and the comparison is the bonus. A missing payoff
    table must cost the panels, never the page."""
    import analyst as analyst_cli

    def _boom(_t):
        raise RuntimeError("payoff_stats.json is gone")

    monkeypatch.setattr(analyst_cli, "_load_table", lambda: {"asset": {}, "class": {}})
    monkeypatch.setattr(analyst_cli, "_score_baselines", _boom)
    r = client.get("/analyst")
    assert r.status_code == 200
    assert "Analyst Agent" in r.text
    assert "Against the baselines" not in r.text


def test_the_page_and_the_command_line_share_one_verdict():
    """Two definitions of SHIP would drift the first time either moved."""
    from core.analyst import score as sc

    st = _fake_standings()
    v = sc.verdict(st, 32)
    assert v["verdict"] == "HOLD"
    assert {c["name"] for c in v["checks"] if not c["ok"]} == {
        "control", "beats empirical", "sample"}

    st["control"]["survives_shuffle"] = False
    st["agent"]["beats"] = ["zero", "empirical", "ensemble"]
    assert sc.verdict(st, 500)["verdict"] == "SHIP"


def test_the_analyst_page_can_show_one_asset_at_a_time(client, monkeypatch):
    """The card says SHORT on SBER; the question that follows is what this agent
    said about SBER before and how it ended. The all-assets table cannot answer
    that, and the log has 32 judgments over 31 names."""
    from core.analyst import store

    rows = [
        {"date": "2026-08-26", "asset": "SBER", "horizon": 1, "direction": "up",
         # up, and the price fell: a MISS, so the rate below is 1 of 2 rather
         # than 2 of 2 and the hit logic has to actually discriminate.
         "conviction": 4, "forecast_pct": -0.003, "realized_ret": -0.01,
         "abs_err_atr": 0.4, "thesis": "near the floor", "key_risk": "gap",
         "inside_interval": 1, "vol_regime": "calm", "evidence_json": "[]"},
        {"date": "2026-08-29", "asset": "SBER", "horizon": 1, "direction": "down",
         "conviction": 2, "forecast_pct": 0.004, "realized_ret": -0.002,
         "abs_err_atr": 0.2, "thesis": "grinding lower", "key_risk": "dividend",
         "inside_interval": 1, "vol_regime": "calm", "evidence_json": "[]"},
        {"date": "2026-08-29", "asset": "BTC", "horizon": 1, "direction": "up",
         "conviction": 3, "forecast_pct": 0.01, "realized_ret": 0.02,
         "abs_err_atr": 0.1, "thesis": "n/a", "key_risk": "",
         "inside_interval": 1, "vol_regime": "calm", "evidence_json": "[]"},
    ]
    monkeypatch.setattr(store, "scored_rows", lambda *a, **k: rows)
    monkeypatch.setattr(store, "pending_count", lambda *a, **k: 0)

    body = client.get("/analyst?asset=SBER").text
    # both SBER calls, newest first, and the hit rate over the directional ones
    assert "grinding lower" in body and "near the floor" in body
    assert "1 of 2" in body, "the per-asset hit rate is missing"
    # and not the other asset's row
    assert body.count(">BTC<") <= 2, "BTC leaked into the SBER slice"

    empty = client.get("/analyst?asset=NOSUCH").text
    assert "Nothing scored for" in empty

    plain = client.get("/analyst").text
    assert "One asset at a time" in plain
    assert 'href="/analyst?asset=SBER"' in plain, "no way to reach the slice"


def test_confidence_bands_can_tell_an_ordering_from_a_flat_one(tmp_path):
    """The panel exists because the live number orders nothing: 7929 verified
    signals, spearman +0.013 at p=0.25. A panel that cannot distinguish that
    from a real ordering would just be a second decoration.

    Both halves matter. The flat half is the live case; the ordered half is the
    positive control, without which "unknown" everywhere would pass."""
    import sqlite3

    from core import track_record as tr

    def build(name, pairs):
        db = str(tmp_path / name)
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, "
                    "signal TEXT, probability REAL, actual_next_ret REAL, "
                    "correct INTEGER)")
        con.executemany(
            "INSERT INTO prediction_log VALUES ('2026-01-01','A','BUY',?,?,?)",
            [(p, 0.01 if c else -0.01, c) for p, c in pairs])
        con.commit(); con.close()
        return db

    # genuinely flat: each confidence level is right half the time. The
    # first draft tied correctness TO the level and was perfectly
    # inverted, which the panel duly reported.
    flat = ([(0.52, i % 2) for i in range(200)]
            + [(0.95, i % 2) for i in range(200)])
    d = tr.confidence_bands(db_path=build("flat.db", flat))
    assert d["n"] == 400 and d["informative"] == "unknown", d

    ordered = [(0.95, 1) for _ in range(200)] + [(0.52, 0) for _ in range(200)]
    d = tr.confidence_bands(db_path=build("ord.db", ordered))
    assert d["informative"] == "yes" and d["rho"] > 0.5, d

    inverted = [(0.95, 0) for _ in range(200)] + [(0.52, 1) for _ in range(200)]
    d = tr.confidence_bands(db_path=build("inv.db", inverted))
    assert d["informative"] == "INVERTED", d


def test_confidence_bands_report_payoff_not_only_hits(tmp_path):
    """Being right and making money are different questions. On the live log
    the side answers the second (BUY -0.146%, SELL +0.092%) and confidence
    answers neither, so a hit-rate-only panel would hide half the answer."""
    import sqlite3

    from core import track_record as tr

    db = str(tmp_path / "pay.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, "
                "signal TEXT, probability REAL, actual_next_ret REAL, "
                "correct INTEGER)")
    # a SELL that was right earns the NEGATIVE of the raw return
    con.executemany("INSERT INTO prediction_log VALUES ('2026-01-01','A',?,?,?,?)",
                    [("SELL", 0.05, -0.02, 1)] * 60)
    con.commit(); con.close()
    d = tr.confidence_bands(db_path=db)
    assert d["hit"] == 1.0
    assert d["payoff"] > 0, "a winning short was scored as a loss"


def test_a_database_without_the_column_returns_an_empty_panel(tmp_path):
    import sqlite3

    from core import track_record as tr

    db = str(tmp_path / "old.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, "
                "signal TEXT, probability REAL, correct INTEGER)")
    con.commit(); con.close()
    assert tr.confidence_bands(db_path=db, source="meta_prob")["n"] == 0


def _plog_db(tmp_path, name, rows):
    """A prediction_log with (asset, probability, correct, signal, ret) rows."""
    import sqlite3
    db = str(tmp_path / name)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE prediction_log (date TEXT, asset TEXT, "
                "signal TEXT, probability REAL, actual_next_ret REAL, "
                "correct INTEGER)")
    con.executemany("INSERT INTO prediction_log VALUES ('2026-01-01',?,?,?,?,?)",
                    [(a, s, p, r, c) for a, p, c, s, r in rows])
    con.commit(); con.close()
    return db


def test_confidence_evidence_states_the_record_not_the_claim(tmp_path):
    """The card printed |p - 0.5| as a confidence and the live log says that
    number orders nothing. This replaces the claim with what the band was
    actually worth here, and carries n so a rate can never appear without its
    sample size."""
    from core import track_record as tr

    rows = ([("SBER", 0.62, 1, "BUY", 0.01) for _ in range(80)]
            + [("SBER", 0.62, 0, "BUY", -0.01) for _ in range(20)]
            + [("BTC", 0.62, 0, "BUY", -0.01) for _ in range(100)])
    db = _plog_db(tmp_path, "ev.db", rows)

    d = tr.confidence_evidence("SBER", 0.62, db_path=db)
    assert d["band"] == (0.10, 0.15)
    assert d["n"] == 100 and d["n_all"] == 200
    # SBER's own 0.80 pulled toward the 0.40 both assets share, not equal to it
    assert 0.40 < d["hit"] < 0.80, d
    assert d["payoff"] > 0, "a winning band came back negative"


def test_a_thin_asset_leans_on_the_band_and_says_so(tmp_path):
    """Nine observations must not print a confident number. The all-asset rate
    is the honest fallback, and n is what lets the page say which it is."""
    from core import track_record as tr

    rows = ([("NEW", 0.62, 1, "BUY", 0.01) for _ in range(3)]
            + [("OLD", 0.62, 0, "BUY", -0.01) for _ in range(400)])
    db = _plog_db(tmp_path, "thin.db", rows)
    d = tr.confidence_evidence("NEW", 0.62, db_path=db)
    assert d["n"] == 3
    assert d["hit"] < 0.10, "three wins outvoted four hundred losses"

    # and an asset with no history at all falls all the way back
    d = tr.confidence_evidence("UNSEEN", 0.62, db_path=db)
    assert d["n"] == 0 and d["hit"] == d["hit_all"]


def test_member_spread_refuses_to_score_a_half_filled_row():
    """Every row written before 2026-09-01 has two of the four members. A
    missing member is not an agreeing one, and this number is about to be
    scored against outcomes."""
    from core import track_record as tr

    assert tr.member_spread({"cb_prob": 0.7, "lstm_prob": 0.6}) is None
    assert tr.member_spread(
        {"cb_prob": 0.7, "lstm_prob": 0.6, "tf_prob": None,
         "tcn_prob": None}) is None
    full = {"cb_prob": 0.70, "lstm_prob": 0.60, "tf_prob": 0.55, "tcn_prob": 0.62}
    assert abs(tr.member_spread(full) - 0.15) < 1e-9
    agree = dict.fromkeys(("cb_prob", "lstm_prob", "tf_prob", "tcn_prob"), 0.6)
    assert tr.member_spread(agree) == 0.0


def test_agreement_is_measured_the_same_way_and_says_when_it_cannot_be(tmp_path):
    """The candidate definition rides the same panel, so the two are read off
    one table. Until the radar writes four members it returns n=0, which is a
    different answer from a flat result and has to look different."""
    import sqlite3

    from core import track_record as tr

    def build(name, rows, four=True):
        db = str(tmp_path / name)
        con = sqlite3.connect(db)
        cols = ("date TEXT, asset TEXT, signal TEXT, probability REAL, "
                "actual_next_ret REAL, correct INTEGER, cb_prob REAL, "
                "lstm_prob REAL")
        if four:
            cols += ", tf_prob REAL, tcn_prob REAL"
        con.execute("CREATE TABLE prediction_log (%s)" % cols)
        n = 10 if four else 8
        con.executemany(
            "INSERT INTO prediction_log VALUES (%s)" % ",".join("?" * n), rows)
        con.commit(); con.close()
        return db

    # a log from before the columns existed: nothing to measure, and it says so
    legacy = [("2026-01-01", "A", "BUY", 0.6, 0.01, 1, 0.6, 0.6)] * 50
    d = tr.confidence_bands(db_path=build("legacy.db", legacy, four=False),
                            source="agreement")
    assert d["n"] == 0 and d["informative"] == "unknown"

    # four members present and agreement genuinely ordering the outcome
    tight = [("2026-01-01", "A", "BUY", 0.6, 0.01, 1, 0.60, 0.60, 0.60, 0.60)] * 150
    wide = [("2026-01-01", "B", "BUY", 0.6, -0.01, 0, 0.95, 0.05, 0.90, 0.10)] * 150
    d = tr.confidence_bands(db_path=build("four.db", tight + wide),
                            source="agreement")
    assert d["n"] == 300, d
    assert d["informative"] == "yes" and d["rho"] > 0.5, d
    assert len(d["bands"]) >= 2, "agreement collapsed into a single band"


def test_the_bands_account_for_every_row_they_were_given(tmp_path):
    """The half-open loop this replaced dropped every row at exactly p=0 or
    p=1: 682 of the live log's 7929, silently, so the panel reported a smaller
    n than it had measured and no band said which rows were gone."""
    from core import track_record as tr

    rows = ([("A", 0.0, 1, "SELL", -0.01) for _ in range(40)]
            + [("A", 1.0, 0, "BUY", -0.01) for _ in range(40)]
            + [("A", 0.62, 1, "BUY", 0.01) for _ in range(20)])
    d = tr.confidence_bands(db_path=_plog_db(tmp_path, "edges.db", rows))
    assert d["n"] == 100
    assert sum(b["n"] for b in d["bands"]) == d["n"], d["bands"]
    top = [b for b in d["bands"] if b["hi"] == 0.50]
    assert top and top[0]["n"] == 80, "the certain rows fell off the top band"


def test_api_intraday_refresh_tops_up_one_asset(client, monkeypatch):
    """The asset page button: one asset, top_up mode, and the cached card dropped."""
    import intraday_fetch
    from core import dashboard as dash
    seen = {}
    monkeypatch.setattr(intraday_fetch, "fetch_all",
                        lambda assets, mode=None, log=None: seen.update(a=assets, m=mode)
                        or {assets[0]: "12 rows"})
    monkeypatch.setattr(intraday_fetch, "last_ts", lambda a: "2026-09-16T15:00:00+00:00")
    monkeypatch.setattr(dash, "cache_clear", lambda *a, **k: seen.update(cleared=True))

    r = client.post("/api/intraday/btc/refresh")
    assert r.status_code == 200
    assert r.json() == {"asset": "BTC", "result": "12 rows",
                        "last_bar": "2026-09-16T15:00:00+00:00"}
    assert seen == {"a": ["BTC"], "m": "top_up", "cleared": True}
    assert client.post("/api/intraday/NOPE/refresh").status_code == 404


def _intraday_row(**over):
    row = {"date": "2026-09-18", "asset": "NIKKEI", "direction": "up",
           "gap": "down", "conviction": 3, "vol_regime": "elevated",
           "stand_aside": 1, "stand_aside_reason": "BoJ decision inside it.",
           "thesis": "Wide day ahead.", "key_risk": "a quiet BoJ",
           "close_at_signal": 100.0, "session_date": None, "session_open": None,
           "session_close": None}
    row.update(over)
    return row


def test_the_analyst_page_shows_the_intraday_questions(client, monkeypatch, tmp_path):
    from core.analyst import intraday, store
    db = str(tmp_path / "m.db")
    monkeypatch.setattr(store, "DB_PATH", db)
    monkeypatch.setattr("core.track_record.DB_PATH", db)
    intraday.write(_intraday_row(), db)
    body = client.get("/analyst").text
    assert "Intraday: the next session" in body
    assert "US-close rule" in body and "always normal" in body
    assert "NIKKEI" in body and "BoJ decision inside it." in body
    assert "100 scored sessions" in body, "each HOLD says what it still needs"


def test_the_asset_card_shows_the_session_call_only_when_there_is_one(
        client, monkeypatch):
    monkeypatch.setattr(webapp, "_analyst_intraday_for_asset",
                        lambda name: _intraday_row(asset=name))
    body = client.get("/asset/BTC").text
    assert "Analyst: the next session" in body
    assert "stand aside" in body and "BoJ decision inside it." in body
    monkeypatch.setattr(webapp, "_analyst_intraday_for_asset", lambda name: None)
    assert "Analyst: the next session" not in client.get("/asset/BTC").text


_NOISE = {"raw": {"n": 10, "acc": 0.5, "lo": 0.18, "hi": 0.82},
          "clean": {"n": 6, "acc": 0.667, "lo": 0.28, "hi": 1.0}, "noise_share": 0.4,
          "grades": [{"key": "agree", "title": "Members on the call's side",
                      "rows": [{"label": "4 of 4", "n": 6, "acc": 0.667, "lo": 0.28, "hi": 1.0}]}],
          "per_asset": {"BTC": {"n": 6, "acc": 0.667, "lo": 0.28, "hi": 1.0}}}


def test_accuracy_page_shows_accuracy_without_noise_and_the_grades(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "signal_noise", lambda: _NOISE)
    r = client.get("/performance")
    assert "Accuracy without noise" in r.text
    assert "40% of outcomes were noise" in r.text
    assert "Members on the call&#39;s side" in r.text or "Members on the call's side" in r.text


def test_asset_card_shows_its_own_accuracy_without_noise(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "signal_noise", lambda: _NOISE)
    assert "Without noise (6)" in client.get("/asset/BTC").text


def test_pages_render_when_the_noise_report_is_unavailable(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "signal_noise", lambda: None)
    assert client.get("/performance").status_code == 200
    assert "Without noise" not in client.get("/asset/BTC").text


def test_asset_card_shows_tomorrows_range(client, monkeypatch):
    import webapp
    monkeypatch.setattr(webapp.levels_mod, "range_forecast",
                        lambda bars, **kw: {"typical": 0.02, "q90": 0.036, "atr": 0.022})
    r = client.get("/asset/BTC")
    assert "Range tomorrow" in r.text and "3.60" in r.text


def _btc_prices(path, n=80):
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE "btc" (Date TEXT, open REAL, high REAL, low REAL, close REAL)')  # real schema
    import datetime as _d
    day = _d.date(2026, 3, 1)
    for i in range(n):              # every daily move is 1%: band = 0.5 x 1% = 0.5%
        c = 100.0 * (1.01 if i % 2 else 1.0)
        con.execute('INSERT INTO "btc" VALUES (?,?,?,?,?)',
                    ((day + _d.timedelta(days=i)).isoformat(), c, c, c, c))
    con.commit()
    con.close()


def test_the_card_says_which_session_the_forecast_is_for(client):
    r = client.get("/asset/BTC")
    assert "forecast for 2026-06-11" in r.text and "from the 2026-06-10 close" in r.text


def test_the_radar_says_which_session_each_signal_is_for(client):
    sigs = client.get("/api/signals").json()
    btc = next(s for s in sigs if s["asset"] == "BTC")
    assert btc["for_date"] == "2026-06-11"
    assert "2026-06-11" in client.get("/").text


def test_every_journal_outcome_is_marked_signal_or_noise(client, monkeypatch):
    from core import track_record as tr
    _btc_prices(tr.DB_PATH)
    r = client.get("/asset/BTC")
    # 2026-06-09 moved +0.4%, inside the 0.5% band: noise, so not a real miss
    assert "noise" in r.text and "band &plusmn;0.50%" in r.text


def test_every_number_on_the_card_has_a_how_to_read_line(client):
    r = client.get("/asset/BTC")
    assert r.text.count('class="stat-label"') <= r.text.count('class="help"')
    assert 'id="help-toggle"' in r.text


def test_every_block_on_the_card_can_be_folded(client):
    r = client.get("/asset/BTC")
    # the top-level number groups sit in <details> with a named summary
    assert r.text.count('<details class="fold"') >= 3
    assert "<summary>Track record</summary>" in r.text
    # every titled panel gets a fold key for its head
    assert r.text.count('data-fold="') >= r.text.count('class="panel-head"')


def test_positions_are_recorded_closed_and_shown_on_the_levels_page(client, monkeypatch, tmp_path):
    from core import dashboard, fills
    monkeypatch.setattr(fills, "DB_PATH", str(tmp_path / "market.db"))
    assert client.post("/api/fills", json={"asset": "NOPE1", "side": "BUY", "qty": 1,
                                           "price": 1}).status_code == 404
    assert client.post("/api/fills", json={"asset": "SBER", "side": "HOLD", "qty": 1,
                                           "price": 1}).status_code == 400
    r = client.post("/api/fills", json={"asset": "sber", "side": "BUY", "qty": 100,
                                        "price": 275.5, "date": "2026-10-01"})
    assert r.status_code == 200 and r.json()["asset"] == "SBER"
    assert client.post("/api/fills", json={"asset": "SBER", "side": "BUY", "qty": 1,
                                           "price": 1}).status_code == 400, "one open per asset"
    monkeypatch.setattr(dashboard, "my_positions", lambda equity=0.0, today=None: [{
        "asset": "SBER", "side": 1, "qty": 100.0, "entry": 275.5, "entry_date": "2026-10-01",
        "held_days": 2, "close": 280.0, "stop": 270.0, "trailing": False, "status": "ok",
        "pnl": 450.0, "pnl_pct": 0.0163, "risk_to_stop": 1000.0,
        "risk_pct_equity": 0.02, "stop_in_days": 2.2, "typical": 4.5, "fit_qty": 50.0}])
    page = client.get("/levels").text
    assert "My positions" in page and "+450.00" in page and "2.2 typical days" in page
    assert "over by 50" in page and "2.00% of equity" in page
    assert client.post("/api/fills/SBER/close", json={"price": "x"}).status_code == 400
    assert client.post("/api/fills/SBER/close", json={"price": 281}).status_code == 200
    assert client.post("/api/fills/SBER/close", json={"price": 281}).status_code == 404
    assert fills.open_fills() == {}


def test_intraday_refresh_journals_the_price_state(client, monkeypatch):
    import intraday_fetch
    import performance_tracker
    calls = []
    monkeypatch.setattr(intraday_fetch, "fetch_all",
                        lambda assets, mode, log: {assets[0]: {"status": "ok"}})
    monkeypatch.setattr(intraday_fetch, "last_ts", lambda a: "2026-06-10 10:00:00")
    monkeypatch.setattr(intraday_fetch, "load",
                        lambda a: [{"ts": "2026-06-10 10:00:00", "close": 1.0}])
    monkeypatch.setattr(performance_tracker, "log_rec_intraday",
                        lambda asset, state, date=None: calls.append((asset, state["state"])))
    r = client.post("/api/intraday/BTC/refresh")
    assert r.status_code == 200 and calls and calls[0][0] == "BTC"


def _today_ticket():
    return {"asset": "BTC", "date": "2026-06-10", "headline": "FLAT",
            "reason": "no proven edge: entry hit 51% (n=212), needs 56% for a 5-bar hold",
            "side": 0, "raw": {"signal": "BUY", "probability": 0.62,
                               "timing_action": "ENTER:+1"},
            "record": {"hit": 0.51, "n": 212, "lower": 0.44, "pooled": False,
                       "source": "replay"},
            "hold": 5, "move": 0.041, "acc_needed": 0.561, "close": 100.0,
            "entry_low": 99.0, "entry_high": 100.0, "stop": 97.0, "target": None,
            "position": {"state": "FLAT"}}


def test_today_renders_with_tickets_and_with_none(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "recommendations", lambda: {"BTC": _today_ticket()})
    r = client.get("/today")
    assert r.status_code == 200 and "no proven edge" in r.text and "BTC" in r.text
    monkeypatch.setattr(dashboard, "recommendations", dict)
    assert client.get("/today").status_code == 200


def test_today_actionable_filter_drops_flat_rows(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "recommendations", lambda: {"BTC": _today_ticket()})
    r = client.get("/today?actionable=1")
    assert r.status_code == 200 and "no proven edge" not in r.text


def test_today_is_in_the_menu(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "recommendations", dict)
    assert 'href="/today"' in client.get("/today").text


def test_card_shows_the_recommendation_and_its_journal(client, monkeypatch):
    import performance_tracker
    from core import dashboard
    monkeypatch.setattr(dashboard, "recommendations", lambda: {"BTC": _today_ticket()})
    monkeypatch.setattr(performance_tracker, "recommendation_rows",
                        lambda asset=None, limit=60: [{"date": "2026-06-09", "headline": "EXIT",
                                                       "correct": 1, "actual_ret": -0.01,
                                                       "hit_first": "neither"}])
    r = client.get("/asset/BTC")
    assert r.status_code == 200
    assert "no proven edge" in r.text and "All model outputs" in r.text
    assert "Recommendation journal" in r.text and "correct" in r.text


def test_card_renders_without_a_ticket_or_hourly_bars(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "recommendations", dict)
    r = client.get("/asset/BTC")
    assert r.status_code == 200 and "All model outputs" not in r.text


def test_accuracy_page_has_the_recommendations_panel(client):
    r = client.get("/performance")
    assert r.status_code == 200 and "Recommendations vs fact" in r.text


def test_intraday_refresh_keeps_the_cached_tickets(client, monkeypatch):
    import intraday_fetch
    from core import dashboard
    kept = []
    monkeypatch.setattr(intraday_fetch, "fetch_all",
                        lambda assets, mode, log: {assets[0]: {"status": "ok"}})
    monkeypatch.setattr(intraday_fetch, "last_ts", lambda a: None)
    monkeypatch.setattr(intraday_fetch, "load", lambda a: [])
    monkeypatch.setattr(dashboard, "cache_clear", lambda *n, keep=(): kept.append(keep))
    client.post("/api/intraday/BTC/refresh")
    assert kept and "recommendations" in kept[0]


def test_card_shows_the_ta_panel_and_today_the_ta_column(client, monkeypatch):
    from core import dashboard
    from core.ta import live
    monkeypatch.setattr(dashboard, "recommendations", lambda: {"BTC": _today_ticket()})
    monkeypatch.setattr(live, "asset_panel", lambda a, db_path=None: {
        "events": [{"signal": "rsi_14", "label": "RSI(14) back out of 30 / 70", "side": 1,
                    "proven": False, "suspended": False}],
        "stats": [], "levels": [], "nearest": {"support": None, "resistance": None}})
    monkeypatch.setattr(live, "today_counts",
                        lambda db_path=None, dates=None: {"BTC": {"up": 3, "down": 1, "proven": 0}})
    r = client.get("/asset/BTC")
    assert r.status_code == 200 and "Technical analysis" in r.text and "RSI(14) back out" in r.text
    t = client.get("/today")
    assert t.status_code == 200 and "3 up 1 down" in t.text


def test_card_and_today_render_before_any_scan(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "recommendations", lambda: {"BTC": _today_ticket()})
    assert client.get("/asset/BTC").status_code == 200
    assert client.get("/today?proven_ta=1").status_code == 200


def test_card_embeds_the_ta_overlay_json(client, monkeypatch):
    from core.ta import live
    monkeypatch.setattr(live, "asset_panel", lambda a, db_path=None: {
        "events": [], "stats": [], "levels": [], "nearest": {"support": None, "resistance": None},
        "overlay": {"levels": [{"price": 1.0, "label": "Donchian 20 bounds", "proven": True}],
                    "events": [{"date": "2026-06-09", "side": 1, "label": "RSI(14)"}]}})
    r = client.get("/asset/BTC")
    assert r.status_code == 200 and 'id="ta-overlay-data"' in r.text and "Donchian 20 bounds" in r.text


def test_card_without_ta_has_an_empty_overlay(client, monkeypatch):
    from core.ta import live
    monkeypatch.setattr(live, "asset_panel", lambda a, db_path=None: None)
    r = client.get("/asset/BTC")
    assert r.status_code == 200 and 'id="ta-overlay-data"' in r.text


def test_ta_tab_renders_with_and_without_data(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "ta_summary", lambda: {"signals": [], "levels": [], "scanned_at": None})
    r = client.get("/ta")
    assert r.status_code == 200 and "No scan yet" in r.text and 'href="/ta"' in r.text
    assert 'id="found-asset"' in r.text and 'list="found-assets"' in r.text      # the asset search
    monkeypatch.setattr(dashboard, "ta_summary", lambda: {
        "signals": [{"name": "rsi_2", "label": "Connors RSI(2)", "family": "oscillator", "assets": 845,
                     "tested": 3299, "proven": 2, "edge": -0.12, "best": ["COIN:2"]}],
        "levels": [], "scanned_at": "2026-10-13 09:00"})
    r = client.get("/ta")
    assert "Connors RSI(2)" in r.text and "COIN:2" in r.text


def test_accuracy_page_has_the_ta_panel(client):
    r = client.get("/performance")
    assert r.status_code == 200 and "Technical analysis vs fact" in r.text


def test_the_card_renders_the_trend_systems(client, monkeypatch):
    panel = {"events": [], "stats": [], "levels": [], "nearest": {"support": None, "resistance": None},
             "overlay": {"levels": [], "events": []},
             "trend": [{"system": "donchian_55_20", "label": "Donchian 55/20 breakout", "kind": "edge",
                        "side": 1, "since": "2026-09-01", "exit": 123.4, "scope": "CRYPTO",
                        "sharpe": 0.83, "bench": 0.70, "maxdd": -0.1, "bench_maxdd": -0.2,
                        "sharpe_low_cost": 0.9, "proven": True}]}
    from core.ta import live
    monkeypatch.setattr(live, "asset_panel", lambda a, db_path=None: panel)
    r = client.get("/asset/BTC")
    assert r.status_code == 200 and "Trend systems" in r.text
    assert "Donchian 55/20 breakout" in r.text and "2026-09-01" in r.text and "0.83" in r.text


def test_the_ta_tab_renders_the_pooled_tables(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "ta_summary", lambda: {
        "signals": [], "levels": [], "scanned_at": "2026-10-13 09:00",
        "trend": [{"scope": "RUS EXTRA", "system": "donchian_55_20", "kind": "edge",
                   "label": "Donchian 55/20 breakout", "n_assets": 124, "sharpe": 0.89, "sharpe0": 0.8,
                   "sharpe1": 0.9, "bench": 0.65, "bench0": 0.6, "bench1": 0.7, "maxdd": -0.2,
                   "bench_maxdd": -0.3, "sharpe_low_cost": 1.0, "q": 0.001, "proven": 1}],
        "patterns": [{"signal": "double_top_bottom_trend_short", "label": "Double top / bottom, short with the trend",
                      "n": 9579, "edge": 0.144, "edge0": 0.1, "edge1": 0.2, "hit": 0.34, "placebo_hit": 0.32,
                      "q": 0.001, "proven": 1}]})
    r = client.get("/ta")
    assert "Trend systems by asset class" in r.text and "RUS EXTRA" in r.text
    assert "Patterns with and against the trend" in r.text and "Double top / bottom, short with the trend" in r.text


def test_the_ta_tab_has_found_now_and_the_scan_button_and_flags_an_old_scan(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "ta_summary", lambda: {
        "signals": [{"name": "rsi_2", "label": "Connors RSI(2)", "family": "oscillator", "assets": 1,
                     "tested": 1, "proven": 0, "edge": None, "best": []}],
        "levels": [], "scanned_at": "2020-01-01 09:00"})
    r = client.get("/ta")
    assert r.status_code == 200 and "Found now" in r.text and 'id="ta-scan-btn"' in r.text
    assert "older than 7 days" in r.text and "/static/js/ta_found.js" in r.text


def test_the_found_api_passes_the_window_and_readiness(client, monkeypatch):
    from core.ta import found
    seen = []
    monkeypatch.setattr(found, "found_universe", lambda days=None, db_path=None, wait=False, timeframe="d": (
        seen.append((days, timeframe)) or ([{"asset": "BTC", "proven": True}], False)))
    monkeypatch.setattr(found, "last_error", lambda timeframe="d": None)
    assert client.get("/api/ta/found?days=20").json() == {
        "rows": [{"asset": "BTC", "proven": True}], "ready": False, "error": None}
    client.get("/api/ta/found?days=7")
    client.get("/api/ta/found?days=8&timeframe=1h")
    client.get("/api/ta/found?days=5&timeframe=1h")
    # an unknown window falls back to the timeframe's default
    assert seen == [(20, "d"), (None, "d"), (8, "1h"), (None, "1h")]


def test_the_chart_api_knows_only_listed_assets(client, monkeypatch):
    from core.ta import found
    monkeypatch.setattr(found, "chart", lambda a, days=None, db_path=None, timeframe="d": {
        "bars": [], "found": [], "asset": a, "tf": timeframe})
    assert client.get("/api/ta/chart/nope").status_code == 404
    assert client.get("/api/ta/chart/btc").json()["asset"] == "BTC"
    assert client.get("/api/ta/chart/btc?timeframe=1h").json()["tf"] == "1h"
    assert client.get("/api/ta/chart/btc?timeframe=5m").json()["tf"] == "d"


def test_the_scan_api_starts_through_the_runner(client, monkeypatch):
    from core.ta import scan_runner
    kinds = []
    monkeypatch.setattr(scan_runner, "start", lambda kind="ta": kinds.append(kind) or (False, "it is already running"))
    monkeypatch.setattr(scan_runner, "status", lambda kind="ta": {"running": True, "done": 3, "total": 9})
    r = client.post("/api/ta/scan").json()
    assert r["started"] is False and r["why"] == "it is already running" and r["done"] == 3
    client.post("/api/ta/scan?timeframe=1h")
    client.post("/api/intraday/topup")
    assert kinds == ["ta", "ta1h", "topup"]
    assert client.get("/api/intraday/topup").json()["total"] == 9


def test_the_card_carries_the_ta_chart(client, monkeypatch):
    from core.ta import live
    monkeypatch.setattr(live, "asset_panel", lambda a, db_path=None: {
        "events": [], "stats": [], "levels": [], "nearest": {"support": None, "resistance": None}})
    r = client.get("/asset/BTC")
    assert r.status_code == 200 and 'id="ta-chart"' in r.text and 'taChart("ta-chart", "ta-found-list", "BTC")' in r.text


def test_the_intraday_tab_renders_without_a_scan_and_with_one(client, monkeypatch):
    import intraday_fetch
    from core.ta import hourly
    monkeypatch.setattr(intraday_fetch, "last_bars", lambda db_path=None: {})
    monkeypatch.setattr(hourly, "meta", lambda db_path=None: {})
    r = client.get("/intraday")
    assert r.status_code == 200 and "no hourly scan yet" in r.text
    r_live = client.get("/live")
    assert r_live.status_code == 200 and 'id="live-1h-drawer"' in r_live.text and 'href="/intraday"' in r_live.text
    assert 'id="ta-scan-btn"' in r.text and 'id="topup-btn"' in r.text and "Found now" in r.text
    assert 'id="found-asset"' in r.text and 'list="found-assets"' in r.text      # the asset search
    monkeypatch.setattr(intraday_fetch, "last_bars", lambda db_path=None: {"BTC": {"ts": "2026-10-13T22:00:00+00:00"}})
    monkeypatch.setattr(hourly, "meta", lambda db_path=None: {
        "scanned_at": "2026-10-13 20:00", "assets": 840, "bars_through": "2026-10-13T19:00:00+00:00"})
    r = client.get("/intraday")
    assert "2026-10-13 20:00" in r.text and "newest hourly bar 2026-10-13 22:00 UTC" in r.text
    assert "bars through 2026-10-13 19:00" in r.text


def test_big_pages_are_sent_compressed(client):
    r = client.get("/", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip"


def test_the_found_now_tables_open_a_chart_under_them(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "ta_summary", lambda: {"signals": [], "levels": [], "scanned_at": None})
    for page in ("/ta", "/intraday"):
        r = client.get(page)
        assert 'id="found-preview-chart"' in r.text and "/static/js/ta_chart.js" in r.text, page
        assert r.text.index("ta_chart.js") < r.text.index("ta_found.js"), page


def test_sessions_page_empty_and_with_a_record(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "session_split", lambda: {"calls": [], "record": {}, "recent": [], "meta": None,
                                                             "assets": {}})
    r = client.get("/sessions")
    assert r.status_code == 200 and "Nothing scored yet" in r.text
    rec = {"calls": 10, "correct": 7, "missed": 3, "acc": 0.7, "base": 0.6, "days": 4}
    monkeypatch.setattr(dashboard, "session_split", lambda: {
        "calls": [{"market": "RUS", "target": "overnight", "side": "BUY", "date": "2026-10-23", "assets": ["SBER"]}],
        "record": {"rules": [dict(market="RUS", target="overnight", side="BUY", **rec)], "total": rec},
        "recent": [{"date": "2026-10-22", "asset": "SBER", "market": "RUS", "target": "overnight", "side": "BUY",
                    "ret": 0.004, "right": 1}],
        "meta": {"trained": "2026-10-25"},
        "assets": {"SBER": {"market": "RUS", "today": [{"date": "2026-10-23", "target": "overnight", "side": "BUY",
                                                       "conf": 0.93, "strong": 1}],
                            "calls": 4, "correct": 3, "missed": 1, "acc": 0.75, "strong_calls": 2, "strong_correct": 2,
                            "recent": [{"date": "2026-10-22", "target": "overnight", "side": "BUY", "ret": 0.004, "right": 1}]}}})
    r = client.get("/sessions")
    assert r.status_code == 200 and "SBER" in r.text and "70.0%" in r.text and "+10.0 pp" in r.text
    assert "By asset" in r.text and "3/4" in r.text and "93%" in r.text and "2/2" in r.text
    assert 'id="q"' in r.text and 'data-asset="SBER"' in r.text and 'data-strong="1"' in r.text and 'data-m="RUS"' in r.text


def test_hybrid_page_empty_and_with_a_record(client, monkeypatch):
    from core import dashboard
    monkeypatch.setattr(dashboard, "hybrid_rank", lambda: {"groups": {}, "record": {}, "recent": [], "meta": None})
    r = client.get("/hybrid")
    assert r.status_code == 200 and "Nothing scored yet" in r.text
    rec = {"rows": 12, "dates": 2, "correct": 8, "missed": 4, "acc": 8 / 12, "spread": 0.012, "t": None,
           "pick_hit": 0.75, "pick_excess": 0.004}
    monkeypatch.setattr(dashboard, "hybrid_rank", lambda: {
        "groups": {"RUS": [{"date": "2026-10-23", "asset": "SBER", "grp": "RUS", "score": 3.1, "rank": 1, "n": 9,
                            "third": "top", "pick": 1, "liq_half": "high"}]},
        "record": {"groups": [dict(grp="RUS", **rec)], "total": rec},
        "recent": [{"date": "2026-10-16", "asset": "SBER", "grp": "RUS", "third": "top", "fwd": 0.02,
                    "excess": 0.01, "correct": 1}],
        "meta": {"trained": "2026-10-24"}})
    r = client.get("/hybrid")
    assert r.status_code == 200 and "SBER" in r.text and "66.7%" in r.text and "ALL" in r.text


def test_asset_signal_journal_shows_session_ranks_and_timing(client, monkeypatch, tmp_path):
    import sqlite3

    from core import dashboard
    from core import track_record as tr

    db = str(tmp_path / "journal.db")
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE prediction_log (date TEXT, asset TEXT, signal TEXT, probability REAL, "
        "actual_next_ret REAL, correct INTEGER, cb_prob REAL, lstm_prob REAL, "
        "tf_prob REAL, tcn_prob REAL, timing_action TEXT, shadow_action TEXT, sig_shown TEXT)"
    )
    con.execute(
        "INSERT INTO prediction_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("2026-11-13", "SBER", "BUY", 0.68, 0.012, 1, None, None, None, None, "HOLD", "HOLD", "BUY"),
    )
    con.execute(
        "CREATE TABLE session_split_all (date TEXT, market TEXT, target TEXT, asset TEXT, "
        "side TEXT, prob REAL, q REAL, strong INTEGER, written_at TEXT)"
    )
    con.executemany(
        "INSERT INTO session_split_all VALUES (?,?,?,?,?,?,?,?,?)",
        [
            ("2026-11-13", "RUS", "day", "SBER", "BUY", 0.61, 0.91, 1, "2026-11-13T18:50:00"),
            ("2026-11-13", "RUS", "overnight", "SBER", "BUY", 0.59, 0.77, 0, "2026-11-13T18:50:00"),
            ("2026-11-13", "RUS", "intraday", "SBER", "SELL", 0.42, 0.14, 1, "2026-11-13T18:50:00"),
        ],
    )
    con.execute(
        "CREATE TABLE session_timing_log (date TEXT, market TEXT, asset TEXT, prob REAL, "
        "action TEXT, reason TEXT, pos INTEGER, state TEXT, written_at TEXT)"
    )
    con.execute(
        "INSERT INTO session_timing_log VALUES (?,?,?,?,?,?,?,?,?)",
        ("2026-11-13", "RUS", "SBER", 0.64, "ENTER:+1", "entry", 1, "LONG", "2026-11-13T18:50:00"),
    )
    con.commit()
    con.close()

    monkeypatch.setattr(tr, "DB_PATH", db)
    monkeypatch.setattr(dashboard, "session_split", lambda *a, **kw: {})
    r = client.get("/asset/SBER")
    assert r.status_code == 200
    journal = r.text.split("<h2>Signal journal</h2>", 1)[1].split("</section>", 1)[0]
    for expected in ("Day q", "Night q", "Intra q", "Timing", "0.91", "0.77", "0.14", "ENTER:+1"):
        assert expected in journal, f"missing {expected} in signal journal"
    for obsolete in ("<th>CB</th>", "<th>LSTM</th>", "<th>TF</th>", "<th>TCN</th>"):
        assert obsolete not in journal, f"obsolete {obsolete} still in signal journal"


def test_html_page_cache_never_stores_gzipped_bytes(client, monkeypatch):
    """GZipMiddleware must wrap _html_page_cache_middleware (outer), never sit
    inside it — otherwise cached gzip bytes get served without Content-Encoding."""
    import webapp

    webapp._HTML_CACHE.clear()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    try:
        r1 = client.get("/", headers={"Accept-Encoding": "gzip"})
        r2 = client.get("/", headers={"Accept-Encoding": "gzip"})
        r3 = client.get("/", headers={"Accept-Encoding": "identity"})
    finally:
        webapp._HTML_CACHE.clear()

    for r in (r1, r2, r3):
        assert r.status_code == 200
        assert not r.content.startswith(b"\x1f\x8b")
        assert "<!doctype html>" in r.text.lower() or "<html" in r.text.lower()
    assert r1.headers.get("content-encoding") == "gzip"
    assert r2.headers.get("content-encoding") == "gzip"
    assert "content-encoding" not in r3.headers


def test_radar_shows_ordinary_session_split_accuracy_alongside_strong(client, monkeypatch):
    from core import dashboard

    dashboard.cache_clear()
    rec_strong = {"calls": 20, "correct": 19, "missed": 1, "acc": 0.95, "base": 0.55, "days": 10}
    monkeypatch.setattr(dashboard, "session_split", lambda db_path=None: {
        "calls": [],
        "record": {
            "rules": [dict(market="CRYPTO", target="day", side="SELL", **rec_strong)],
            "total": rec_strong,
            "all_calls": 1000,
            "all_correct": 612,
            "all_missed": 388,
            "all_acc": 0.612,
            "all_base": 0.520,
            "all_edge": 0.092,
            "all_days": 20,
            "all_buy_calls": 450,
            "all_buy_acc": 0.600,
            "all_sell_calls": 550,
            "all_sell_acc": 0.622,
        },
        "recent": [],
        "meta": {"trained": "2026-11-15"},
        "assets": {
            "BTC": {
                "market": "CRYPTO",
                "today": [{"date": "2026-06-10", "target": "day", "side": "BUY", "q": 0.96, "conf": 0.96, "strong": 1}],
                "calls": 40,
                "correct": 26,
                "missed": 14,
                "acc": 0.65,
                "strong_calls": 4,
                "strong_correct": 4,
                "recent": [],
            }
        },
        "timing": {},
        "split": {},
        "vs_old": [],
        "confluence": {"signals": [], "high_conviction": [], "market_storm": False, "total": 0},
    })
    r = client.get("/")
    assert r.status_code == 200
    assert "Session Strong Accuracy" in r.text
    assert "Session Accuracy (All)" in r.text
    assert "61.2" in r.text and "612/1000 ordinary" in r.text
    assert "B 60.0% / S 62.2%" in r.text
    assert "26/40" in r.text and "4/4" in r.text


def test_api_intraday_reconcile_reuses_cached_rl_recommendations(client, monkeypatch):
    """POST /api/intraday/reconcile passes cached RL recommendations to avoid full recomputation."""
    from core import dashboard, hourly_tracker

    sentinel_recs = {"BTC": {"intraday": {"decision": "WAIT PULLBACK", "last_ts": "2026-12-09T05:00:00+00:00"}}}
    seen = {}

    monkeypatch.setattr(dashboard, "rl_recommendations", lambda db_path=None: sentinel_recs)
    monkeypatch.setattr(hourly_tracker, "reconcile_hourly_outcomes", lambda **kw: 3)

    def _fake_record(recs=None, db_path=None):
        seen["recs"] = recs
        return 2

    monkeypatch.setattr(hourly_tracker, "record_live_hourly_recommendations", _fake_record)
    monkeypatch.setattr(dashboard, "hourly_performance", lambda **kw: {"hit_rate": 75.0, "evaluated": 20})

    r = client.post("/api/intraday/reconcile")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["reconciled"] == 3
    assert body["recorded"] == 2
    assert seen["recs"] is sentinel_recs


def test_palette_includes_human_readable_labels(client):
    d = client.get("/api/palette").json()
    assert "pages" in d and "assets" in d and "labels" in d
    assert "BTC" in d["labels"]
    assert "SBER" in d["labels"]


def test_ux_shell_and_no_dev_leaks(client):
    for path in ("/", "/today", "/asset/BTC", "/portfolio", "/sessions", "/intraday", "/live", "/ta"):
        r = client.get(path)
        assert r.status_code == 200, f"{path} returned {r.status_code}"
        assert 'id="search-trigger"' in r.text
        assert 'id="mode-toggle"' in r.text
        assert 'id="view-settings-pop"' in r.text
        assert "ui_ux.js" in r.text
        assert "menu [SB]" not in r.text
        assert "menu [TP], signal 2" not in r.text
        assert "Run <code>python predict.py</code>" not in r.text
    asset_html = client.get("/asset/BTC").text
    assert "decision-hero" in asset_html
    assert "<summary>How to read the header</summary>" in asset_html



