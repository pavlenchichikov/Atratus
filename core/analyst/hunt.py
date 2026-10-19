"""The source hunter: any brain proposes raw data endpoints, code verifies them.

A brain (claude-code, cloud or local Ollama) is asked for free, machine-
readable, RAW endpoints for one market: statistics, exchange data, filings,
prices. Nothing it says is trusted. Each candidate is fetched with a real asset
substituted and kept only if the reply parses as rows (JSON, CSV or MOEX ISS),
has a date field and a numeric field, is fresh for its frequency, and is not
on an opinion site. Kept ones go to `analyst_sources`; the `raw_source` tool
hands them to every brain. Only GET, nothing fetched is ever executed.
"""

import csv
import datetime
import io
import json
import re
import sqlite3
from xml.etree import ElementTree

from core.analyst import evidence, tools
from core.analyst.store import DB_PATH

MARKETS = ("us", "ru", "eu", "crypto", "commodity", "fx", "macro")
EXAMPLE = {"us": "AAPL", "ru": "SBER", "eu": "SAP", "crypto": "BTC",
           "commodity": "GOLD", "fx": "EURUSD", "macro": None}
FRESH_DAYS = {"daily": 10, "weekly": 17, "monthly": 35, "quarterly": 100}
PLACEHOLDERS = ("ticker", "secid", "pair", "date")
MIN_ROWS = 3
# eight digits, dashed or not, and no digit after them: "260804043602F" (a CFTC id) and
# "7690878701.5" (an amount) once read as the years 2608 and 7690, and passed as fresh
_DATE = re.compile(r"^(\d{4})-?(\d{2})-?(\d{2})(?!\d)")
_DMY = re.compile(r"^(\d{2})[./](\d{2})[./](\d{4})(?!\d)")     # 28.09.2026 (CBR)
_EPOCH = re.compile(r"^\d{10}(\d{3})?$")      # unix seconds or milliseconds
FROM_DAYS = 90      # {from}: the start of a range an endpoint insists on (CBR's dynamics)
RETRIES = 2         # rounds that send the failed candidates back for replacements
_TIMEY = re.compile(r"date|time|period|day", re.IGNORECASE)

DDL = """
CREATE TABLE IF NOT EXISTS analyst_sources (
    name TEXT PRIMARY KEY, market TEXT, url_template TEXT, format TEXT,
    symbol_kind TEXT, frequency TEXT, fields TEXT, status TEXT, found_by TEXT,
    verified_at TEXT, sample TEXT
)
"""

PROMPT = (
    "You are building a data desk for a professional analyst covering the %s "
    "market. Find FREE, machine-readable endpoints (JSON, CSV or XML, no login, "
    "no paid key) that return RAW material: official statistics, exchange data, "
    "volumes, positioning, rates, filings, prices. Never a rating, a price "
    "target, a forecast, a consensus or anybody's opinion.\n\n"
    "Search with web_search, then web_fetch each URL and propose it ONLY if "
    "the reply you saw holds rows of dates with numbers. Do not write a URL "
    "from memory: every one is fetched and checked by code, and remembered "
    "API paths are usually wrong.\n\n"
    "The URL may contain only these placeholders: {ticker} (Yahoo symbol, e.g. "
    "AAPL), {secid} (MOEX code, e.g. SBER), {pair} (Binance pair, e.g. BTCUSDT), "
    "{date} (today, YYYY-MM-DD), {from} (90 days ago, YYYY-MM-DD), {date_dmy} "
    "and {from_dmy} (the same as DD/MM/YYYY). Example asset for this market: %s.\n\n"
    "Return STRICT JSON: {\"sources\": [{\"name\": \"short_snake_case\", "
    "\"url_template\": \"https://...\", \"format\": \"json|csv|xml\", \"fields\": "
    "\"what the columns are\", \"frequency\": \"daily|weekly|monthly|quarterly\", "
    "\"symbol_kind\": \"ticker|secid|pair|none\", \"why\": \"what it measures\"}]}. "
    "At most 8, the most useful first.")

RETRY = (
    "\n\nThese candidates failed the automatic check (code fetched each URL and "
    "parsed the reply):\n%s\nDo not propose them again. For each, find the "
    "endpoint that works: web_fetch it and see dated numbers in the reply before "
    "you name it. Return replacements only, in the same JSON; an empty list if "
    "you found none.")


def market_of(asset):
    from config import FULL_ASSET_MAP, radar_category

    if str(FULL_ASSET_MAP.get(asset, "")).endswith("=X"):
        return "fx"
    return radar_category(asset)


def symbol(asset, kind):
    from config import FULL_ASSET_MAP

    sym = str(FULL_ASSET_MAP.get(asset, asset))
    if kind == "pair":
        return sym.split("-")[0] + "USDT"
    if kind == "secid":
        return asset
    return sym


def fill(template, asset, kind, today=None):
    today = today or datetime.date.today()
    start = today - datetime.timedelta(days=FROM_DAYS)
    out = template
    for key, day in (("date", today), ("from", start)):
        out = out.replace("{%s}" % key, day.isoformat())
        out = out.replace("{%s_dmy}" % key, day.strftime("%d/%m/%Y"))
    if asset is not None:
        out = out.replace("{%s}" % kind, symbol(asset, kind)) if kind in PLACEHOLDERS else out
    return out


def parse_rows(text):
    """A list of row dicts from JSON, MOEX ISS JSON or CSV; [] for anything else."""
    text = (text or "").strip()
    if text[:1] in ("[", "{"):
        try:
            data = json.loads(text)
        except ValueError:
            return []
        if isinstance(data, dict):
            for v in data.values():
                if isinstance(v, dict) and isinstance(v.get("columns"), list) \
                        and isinstance(v.get("data"), list):
                    return [dict(zip(v["columns"], row, strict=False)) for row in v["data"]]
            data = next((v for v in data.values() if isinstance(v, list)), [])
        if not isinstance(data, list):
            return []
        if data and all(isinstance(v, list) for v in data) and all(
                not isinstance(x, (list, dict)) for v in data for x in v):
            # rows of arrays (Binance klines): the columns by position
            return [{str(i): x for i, x in enumerate(v)} for v in data]
        # [metadata, [rows]] (World Bank): the rows are the longest inner list.
        inner = [v for v in data if isinstance(v, list)]
        if inner:
            data = max(inner, key=len)
        return [r for r in data if isinstance(r, dict)]
    if text[:1] == "<":
        return _xml_rows(text)
    reader = csv.DictReader(io.StringIO(text))
    if any(_is_num(h) or _as_date(h) for h in reader.fieldnames or [] if h.strip()):
        return []       # no header row (CFTC's f_disagg.txt): the first data row named the columns
    rows = list(reader)
    return rows if rows and len(rows[0]) >= 2 else []


def _xml_rows(text):
    """Rows of an XML reply: the most repeated element that carries data, each one
    its attributes plus its leaf children (a leaf's text, or its only attribute when it
    has no text: SDMX's <ObsValue value="1.16"/>). [] for HTML, a DOCTYPE (entity
    tricks) or anything unparseable."""
    if re.search(r"<!DOCTYPE|<!ENTITY|<html", text[:2000], re.IGNORECASE):
        return []
    try:
        # a str with an encoding declaration (CBR's windows-1251) is refused by the parser
        root = ElementTree.fromstring(re.sub(r"^<\?xml[^>]*\?>", "", text))
    except ElementTree.ParseError:
        return []

    def tag(e):
        return e.tag.rsplit("}", 1)[-1].split(":")[-1]

    def row(e):
        out = {k.rsplit("}", 1)[-1]: v for k, v in e.attrib.items()}
        for c in e:
            if len(c):
                continue
            val = (c.text or "").strip()
            if not val and len(c.attrib) == 1:
                val = next(iter(c.attrib.values()))
            out[tag(c)] = val
        return out

    groups = {}
    for e in root.iter():
        if e.attrib or any(not len(c) for c in e):
            groups.setdefault(tag(e), []).append(e)
    if not groups:
        return []
    # the most repeated element whose rows carry a date (SDMX repeats its <Value id=..>
    # key parts more often than its <Obs>); on a tie the richer record
    tables = [[row(e) for e in g] for g in groups.values()]
    dated = [t for t in tables if _date_key(t)]
    return max(dated or tables, key=lambda t: (len(t), len(t[0])))


def _share(rows, test):
    return sum(1 for r in rows if test(r)) >= 0.8 * len(rows)


def _is_num(v):
    try:
        float(str(v).replace(",", ""))
        return True
    except ValueError:
        return False


def _as_date(v):
    """A date from "2026-10-14", "20261014", "2026-10-14T00:00", "14.10.2026" or a unix
    timestamp in seconds or milliseconds; None for anything else, a year outside
    1900-2100 included."""
    s = str(v if v is not None else "").strip()
    try:
        if _EPOCH.match(s) and not isinstance(v, float):
            d = datetime.datetime.fromtimestamp(int(s[:10]), datetime.timezone.utc).date()  # noqa: UP017
            return d if 1990 <= d.year <= 2100 else None
        m = _DATE.match(s)
        d = datetime.date(int(m[1]), int(m[2]), int(m[3])) if m else None
        m = None if d else _DMY.match(s)
        d = datetime.date(int(m[3]), int(m[2]), int(m[1])) if m else d
    except (ValueError, OverflowError, OSError):
        return None
    return d if d and 1900 <= d.year <= 2100 else None


def _date_key(rows):
    """The field that holds a date in most rows, or None. Fields named like a date go
    first, so a column of large integers is not taken for timestamps when a date exists."""
    if not rows:
        return None
    keys = sorted(rows[0], key=lambda k: not _TIMEY.search(str(k)))
    return next((k for k in keys if _share(rows, lambda r, k=k: _as_date(r.get(k)) is not None)),
                None)


def verify(cand, fetch, asset=None, today=None):
    """(ok, reason, sample): the candidate checked against a real reply."""
    today = today or datetime.date.today()
    template = str(cand.get("url_template") or "")
    if not template.startswith(("http://", "https://")):
        return False, "not an http(s) url", None
    if evidence.blocked(template):
        return False, "opinion site", None
    url = fill(template, asset, cand.get("symbol_kind"), today)
    try:
        rows = parse_rows(fetch(url))
    except Exception as exc:
        # the status tells the brain a wrong path (404) from a refusal (403) or a dead host
        code = getattr(getattr(exc, "response", None), "status_code", None)
        return False, "fetch failed: %s" % ("HTTP %s" % code if code else type(exc).__name__), None
    if not rows:
        return False, "no rows (not JSON/CSV/XML data, or a CSV with no header row)", None
    if len(rows) < MIN_ROWS:
        return False, "too few rows (%d): a record, not a series" % len(rows), None
    keys = list(rows[0])
    date_key = _date_key(rows)
    if date_key is None:
        return False, "no date field", None
    if not any(_share(rows, lambda r, k=k: _is_num(r.get(k))) for k in keys if k != date_key):
        return False, "no numeric field", None
    newest = max((d for d in (_as_date(r.get(date_key)) for r in rows) if d), default=None)
    limit = FRESH_DAYS.get(str(cand.get("frequency")), FRESH_DAYS["daily"])
    if newest is None or (today - newest).days > limit:
        return False, "stale: newest %s, limit %d days" % (newest, limit), None
    return True, "ok", json.dumps(rows[-3:], ensure_ascii=False, default=str)[:800]


def _con(db_path=None):
    con = sqlite3.connect(db_path or DB_PATH)
    con.execute(DDL)
    return con


def save(cand, found_by, sample, db_path=None):
    con = _con(db_path)
    try:
        with con:
            con.execute("INSERT OR REPLACE INTO analyst_sources VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                cand["name"], cand.get("market"), cand["url_template"], cand.get("format"),
                cand.get("symbol_kind"), cand.get("frequency"), cand.get("fields"),
                "verified", found_by, datetime.date.today().isoformat(), sample))
    finally:
        con.close()


def listing(market=None, status=None, db_path=None):
    con = _con(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute("SELECT * FROM analyst_sources ORDER BY market, name")]
    finally:
        con.close()
    markets = None if market is None else ({market} if isinstance(market, str) else set(market))
    return [r for r in rows if (markets is None or r["market"] in markets)
            and (status is None or r["status"] == status)]


def set_status(name, status, db_path=None, checked=False):
    """checked=True also stamps today as the last verification."""
    con = _con(db_path)
    try:
        with con:
            if checked:
                return con.execute("UPDATE analyst_sources SET status=?, verified_at=? "
                                   "WHERE name=?", (status, datetime.date.today()
                                                    .isoformat(), name)).rowcount
            return con.execute("UPDATE analyst_sources SET status=? WHERE name=?",
                               (status, name)).rowcount
    finally:
        con.close()


def _validate(obj):
    if not isinstance(obj, dict) or not isinstance(obj.get("sources"), list):
        return None
    out = [s for s in obj["sources"] if isinstance(s, dict) and s.get("name")
           and s.get("url_template")]
    return out or None


def run(market, call, fetch=None, brain="", db_path=None, today=None, log=print):
    """Ask `call` for candidates, verify each, save the good ones. Report lines."""
    from core.analyst import agent

    fetch = fetch or tools._get
    example = EXAMPLE.get(market)
    prompt = PROMPT % (market, example or "none (macro series)")
    report, tried, failed = [], set(), []
    # a brain writes API paths from memory even when told to fetch first (2026-10-19: 41
    # of 47 candidates were dead URLs), so what failed goes back with the reason, for
    # replacements it has fetched
    for attempt in range(1 + RETRIES):
        if attempt:
            if not failed:
                break
            log("  retry %d: %d failed candidate(s) back to the brain" % (attempt, len(failed)))
            ask = prompt + RETRY % "\n".join("- %s %s -> %s" % f for f in failed)
        else:
            ask = prompt
        cands = [c for c in agent.ask_json(ask, call, _validate, asset=example) or []
                 if str(c["url_template"]) not in tried]
        failed = []
        for c in cands:
            name = re.sub(r"[^a-z0-9_]", "_", str(c["name"]).lower())[:40]
            c = {**c, "name": name, "market": market}
            tried.add(str(c["url_template"]))
            ok, why, sample = verify(c, fetch, asset=example, today=today)
            if ok:
                save(c, brain, sample, db_path=db_path)
            else:
                failed.append((name, c["url_template"], why))
            report.append("%s %s: %s" % ("KEPT" if ok else "no  ", name, why))
            log("  " + report[-1])
    if not tried:
        report.append("the brain returned no usable candidates")
        log("  " + report[-1])
    return report


def recheck(fetch=None, db_path=None, today=None):
    """Re-verify every verified or broken source; returns (still_ok, broken)."""
    fetch = fetch or tools._get
    good = bad = 0
    for r in listing(db_path=db_path):
        if r["status"] == "off":
            continue
        ok, _, _ = verify(r, fetch, asset=EXAMPLE.get(r["market"]), today=today)
        set_status(r["name"], "verified" if ok else "broken", db_path=db_path, checked=True)
        good, bad = good + ok, bad + (not ok)
    return good, bad


def _raw_source(asset, today=None, name=""):
    market = market_of(asset) if asset else "macro"
    if not name:
        return [{"name": r["name"], "market": r["market"], "fields": r["fields"],
                 "frequency": r["frequency"]}
                for r in listing(market=(market, "macro"), status="verified")]
    row = next((r for r in listing(status="verified") if r["name"] == name), None)
    if row is None:
        return {"error": "no verified source named %r; call raw_source with no name "
                         "for the list" % name}
    asset_for = asset if row["market"] != "macro" else None
    rows = parse_rows(tools._get(fill(row["url_template"], asset_for, row["symbol_kind"])))
    key = _date_key(rows)
    if key:        # some feeds list the newest first; the tail must be the newest
        rows.sort(key=lambda r: _as_date(r.get(key)) or datetime.date.min)
    return rows[-30:]


tools.register(tools.Tool(
    name="raw_source", args={"name": "a source name, or empty for the list"},
    rewinds=False,
    describe="raw data sources found and verified for this market (empty name "
             "lists them; a name returns its latest rows)",
    run=_raw_source))
