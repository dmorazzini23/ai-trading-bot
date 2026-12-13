"""The CIK-to-security map: synthetic masters, daily files and SEC stores only, no network and no real data."""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import stat
import io
import json
import logging
import random
import re
import os
import socket
import subprocess
import sys
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_trading.tools import cik_security_map as cm
from ai_trading.tools import earnings_calendar as cal
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools import sec_fundamentals as sf
from ai_trading.tools.registered_strategy_trial import digest

REPO = Path(__file__).resolve().parents[2]
HOLDOUT = trial.policy_holdout(REPO)
NEW_YORK = ZoneInfo("America/New_York")
BOUND = "2018-12-31"
HEADER = ["table", "permaticker", "ticker", "name", "exchange", "isdelisted", "category", "cusips", "firstpricedate",
          "lastpricedate", "secfilings"]
COMMON = "Domestic Common Stock"
PRIMARY, SECONDARY = "Domestic Common Stock Primary Class", "Domestic Common Stock Secondary Class"
PREFERRED, ADR = "Domestic Preferred Stock", "ADR Common Stock"
SPLIT = (PRIMARY, SECONDARY)


def _link(cik):
    return "" if cik is None else f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={int(cik):010d}"


def _row(perma, ticker, first, last, cik, category=COMMON, exchange="NYSE", cusips="SYNTH0001", table="stocks",
         link=None):
    return dict(table=table, permaticker=perma, ticker=ticker, name="Synthetic Co", exchange=exchange,
                isdelisted="N", category=category, cusips=cusips, firstpricedate=first, lastpricedate=last,
                secfilings=_link(cik) if link is None else link)


ROWS = [
    _row("101", "SYN_A", "2015-01-02", "2026-03-02", 1001, PRIMARY, cusips="SYNTH0001 SYNTH1001"),
    _row("102", "SYN_B", "2015-01-02", "2026-03-02", 1001, SECONDARY),
    _row("103", "SYN_P", "2016-06-01", "2017-06-30", 1001, PREFERRED),
    _row("201", "SYN_C", "2014-03-03", "2017-09-29", 2002, exchange="NASDAQ"),
    _row("202", "SYN_D", "2017-10-02", "2018-12-31", 2002, exchange="NASDAQ"),
    _row("301", "SYN_E", "2015-01-02", "2018-06-29", None, exchange="NYSEMKT"),
    _row("302", "SYN_F", "2016-01-04", "2016-12-30", None, link="https://www.sec.gov/cgi-bin/browse-edgar?action=x"),
    _row("401", "SYN_G", "2015-01-02", "2026-01-05", 4004, ADR),
    _row("501", "SYN_H", "2019-03-01", "2026-03-02", 5005),
    _row("601", "SYN_I", "2017-03-01", "2026-03-02", 6006),
    _row("701", "SYN_J", "2015-01-02", "2026-03-02", 7007, table="funds"),
]
DAYS = {"2015-01-02": ["SYN_A", "SYN_B", "SYN_E", "SYN_G", "SYN_C", "SYN_D", "SYN_X"], "2015-01-03": [],
        "2017-10-02": ["SYN_A", "SYN_B", "SYN_D", "SYN_G", "SYN_I"],
        "2018-12-31": ["SYN_A", "SYN_D", "SYN_G", "SYN_I", "SYN_C"]}


def _policy(categories=cm.ANY, exchanges=cm.ANY, shared="all_flagged"):
    return cm.JoinPolicy(categories=categories, exchanges=exchanges, shared_cik=shared)


POLICIES = (_policy(), _policy(SPLIT, shared="unique_only"), _policy(shared="prefer_primary_class_label"),
            _policy((PREFERRED,), shared="unique_only"), _policy(exchanges=("NYSE",), shared="unique_only"),
            _policy(shared="unique_only"))


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("network use in a test")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _master(directory: Path, rows=ROWS, header=HEADER) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "TICKERS.csv"
    pd.DataFrame(rows, columns=header).to_csv(path, index=False)
    return path


def _days(directory: Path, days=DAYS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for day, tickers in days.items():
        (directory / f"{day}.csv").write_text("".join(f"{t},{day},1,1,1,1,100,1,1,2026-01-01\n" for t in tickers))
    return directory


def _built(tmp_path, rows=ROWS, days=True, name="map", bound=BOUND):
    master = _master(tmp_path / f"{name}-input", rows)
    price_days = _days(tmp_path / f"{name}-days") if days else None
    manifest = cm.build(tmp_path / name, master=master, price_days_dir=price_days, bound=bound)
    return tmp_path / name, manifest, master, price_days


@pytest.fixture
def built(tmp_path):
    return _built(tmp_path)


def _reader(built, policies=POLICIES):
    root, manifest, _, _ = built
    return cm.CikSecurityMapReader(root, expected_map_sha256=manifest["map_sha256"], policies=policies)


def _view(built, day, policies=POLICIES):
    return _reader(built, policies).as_of(date.fromisoformat(day))


def _evidence(cik_status, day="2017-03-15", complete="2015-04-01", as_of=None, missing=0, stale=False):
    coverage = pd.DataFrame(dict(cik=list(cik_status), status=list(cik_status.values()),
                                 filings_visible=[0] * len(cik_status), index_filings_missing=[missing] * len(cik_status),
                                 latest_may_be_stale=[stale] * len(cik_status)))
    cut = as_of if as_of is not None else datetime.fromisoformat(day).replace(tzinfo=NEW_YORK)
    return sf.FundamentalsRead(facts=pd.DataFrame(), coverage=coverage, as_of_utc=cut.astimezone(UTC),
                               history_complete_from_utc=datetime.fromisoformat(complete).replace(
                                   tzinfo=NEW_YORK).astimezone(UTC), store_sha256="e" * 64,
                               manifest_sha256="f" * 64, definition_sha256="0" * 64, acceptance_check="confirmed",
                               unchecked_quarters_accepted=(), supplements_included=(), known_gaps=(), files_read={})


def _reseal(root):
    """Rewrite the manifest with its map_sha256 recomputed (a hash-consistent edit) and return it."""
    path = root / "map" / cm.MANIFEST_FILE
    manifest = json.loads(path.read_text())
    manifest["map_sha256"] = cm.map_hash(manifest)
    path.write_text(json.dumps(manifest))
    return manifest


# --- build ----------------------------------------------------------------------------------------------------------

def test_the_build_writes_one_row_per_price_security_keyed_by_its_permanent_id(built):
    root, manifest, _, _ = built
    table = pd.read_csv(root / "map" / cm.SECURITIES_FILE, dtype=str, keep_default_na=False)
    assert list(table.columns) == cm.MAP_COLUMNS
    assert table.security_id.tolist() == ["101", "102", "103", "201", "202", "301", "302", "401", "601"]
    assert dict(zip(table.security_id, table.cik)) == {"101": "1001", "102": "1001", "103": "1001", "201": "2002",
                                                       "202": "2002", "301": "", "302": "", "401": "4004", "601": "6006"}
    assert manifest["outputs"][cm.SECURITIES_FILE]["sha256"] == hashlib.sha256(
        (root / "map" / cm.SECURITIES_FILE).read_bytes()).hexdigest()
    assert manifest["code_sha256"]["tools/cik_security_map.py"] == digest(Path(cm.__file__))
    assert manifest["network_used"] is False and len(manifest["definition"]["join_fingerprint"]) == 64
    assert manifest["inputs"]["price_days"]["files"] == 4 and manifest["inputs"]["price_days"]["empty_files"] == 1
    assert "directory" not in manifest["inputs"]["price_days"] and set(manifest["input_paths"]) == {"master",
                                                                                                    "price_days"}


def test_no_date_after_the_bound_and_no_later_security_reaches_the_store(built):
    root, manifest, _, _ = built
    text = (root / "map" / cm.SECURITIES_FILE).read_text()
    assert max(re.findall(r"\d{4}-\d{2}-\d{2}", text)) <= BOUND
    assert "SYN_H" not in text
    table = pd.read_csv(root / "map" / cm.SECURITIES_FILE, dtype=str, keep_default_na=False).set_index("security_id")
    assert table.loc["101", "last_price_date"] == "" and table.loc["202", "last_price_date"] == ""  # on the bound
    assert table.loc["201", "last_price_date"] == "2017-09-29"
    counts = manifest["counts"]
    assert counts["master_dropped_first_priced_after_bound"] == 1 and counts["master_dropped_other_tables"] == 1
    assert counts["last_price_date_blank_or_on_or_after_bound_stored_blank"] == 5
    assert counts["master_rows_read"] == len(ROWS) and counts["securities_written"] == 9


def test_the_rule_counts_cover_shared_ciks_missing_ciks_and_labels(built):
    counts = built[1]["counts"]
    assert counts["a_ciks_with_one_security"] == 2 and counts["a_ciks_with_several_securities"] == 2
    assert counts["a_securities_on_ciks_with_several"] == 5
    assert counts["a_ciks_with_securities_priced_on_a_common_day"] == 1
    assert counts["a_of_which_two_common_stock_labels"] == 1 and counts["a_of_which_a_preferred_label"] == 1
    assert counts["b_ciks_with_securities_one_after_another_only"] == 1
    assert counts["b_securities_with_several_cusip_issuer_codes"] == 1
    assert counts["c_securities_without_secfilings_link"] == 1 and counts["c_securities_with_link_but_no_cik"] == 1
    assert counts["c_securities_with_cik_zero_blanked"] == 0
    assert counts["e_securities_by_label"]["category"] == {ADR: 1, COMMON: 5, PRIMARY: 1, PREFERRED: 1, SECONDARY: 1}


def test_a_cik_zero_link_is_stored_blank_and_counted(tmp_path):
    root, manifest, _, _ = _built(tmp_path, rows=ROWS + [_row("801", "SYN_Z", "2016-01-04", "", 0)], days=False)
    table = pd.read_csv(root / "map" / cm.SECURITIES_FILE, dtype=str, keep_default_na=False).set_index("security_id")
    assert table.loc["801", "cik"] == "" and manifest["counts"]["c_securities_with_cik_zero_blanked"] == 1
    view = cm.CikSecurityMapReader(root, expected_map_sha256=manifest["map_sha256"]).as_of(date(2017, 1, 3))
    assert view.cik_for_security("801", evidence=None).reason == "no_cik_in_master"
    with pytest.raises(ValueError, match="not a CIK"):
        cm.normal_cik(0)
    assert cm.normal_cik("0000001001") == "1001"


def test_the_price_day_files_are_compared_with_the_master_spans(built):
    root, manifest, _, _ = built
    counts = manifest["counts"]
    assert counts["d_price_tickers_not_in_map"] == 1  # a ticker with rows that the map does not hold
    assert counts["d_securities_with_rows_before_master_first_date"] == 1
    assert counts["d_securities_with_rows_after_master_last_date"] == 1
    assert counts["d_securities_first_row_later_than_master_first_date"] == 1
    assert counts["d_securities_last_row_earlier_than_master_last_date"] == 1
    assert counts["d_securities_without_rows_inside_file_range"] == 2
    table = pd.read_csv(root / "map" / cm.SECURITIES_FILE, dtype=str, keep_default_na=False).set_index("security_id")
    assert table.loc["201", ["observed_first_price_date", "observed_last_price_date"]].tolist() == [
        "2015-01-02", "2018-12-31"]
    assert table.loc["103", "observed_first_price_date"] == ""


def test_a_rebuild_of_the_same_inputs_keeps_the_hash_and_the_bytes(built, tmp_path):
    root, manifest, master, days = built
    first = (root / "map" / cm.SECURITIES_FILE).read_bytes()
    again = cm.build(root, master=master, price_days_dir=days, bound=BOUND)
    assert again["map_sha256"] == manifest["map_sha256"] and (root / "map" / cm.SECURITIES_FILE).read_bytes() == first
    shuffled = _master(tmp_path / "shuffled", list(reversed(ROWS)))
    other = cm.build(tmp_path / "other", master=shuffled, price_days_dir=days, bound=BOUND)
    assert other["outputs"] == manifest["outputs"]  # row order of the export does not matter
    assert other["map_sha256"] != manifest["map_sha256"]  # the input bytes differ, and the pin says so


def _loosen_evidence_cut(original):
    """The first review's blocking bug put back: any cut up to the end of the day is read as the day's start."""
    def cik_for_security(self, security_id, *, evidence):
        if (evidence is not None and evidence.as_of_utc.tzinfo is not None
                and evidence.as_of_utc <= cal.as_of_instant(self.day + timedelta(days=1))):
            evidence = dataclasses.replace(evidence, as_of_utc=cal.as_of_instant(self.day))
        return original(self, security_id, evidence=evidence)
    return cik_for_security


def _accept_naive_cut(original):
    def cik_for_security(self, security_id, *, evidence):
        if evidence is not None and evidence.as_of_utc.tzinfo is None:
            evidence = dataclasses.replace(evidence, as_of_utc=evidence.as_of_utc.replace(tzinfo=NEW_YORK))
        return original(self, security_id, evidence=evidence)
    return cik_for_security


def _skip_named_policy_check(original):
    def securities_for_cik(self, cik, policy):
        object.__setattr__(self, "policies", (*self.policies, policy))
        return original(self, cik, policy)
    return securities_for_cik


def _ignore_bound(original):
    return lambda frame, day, **options: original(frame, day, **(options | dict(upper_bound="9999-12-31")))


def _accept_datetime_day(original):
    return lambda frame, day, **options: original(frame, day.date() if isinstance(day, datetime) else day, **options)


@pytest.mark.parametrize(("target", "mutation"), [
    ((cm.MapView, "cik_for_security"), _loosen_evidence_cut),
    ((cm.MapView, "cik_for_security"), _accept_naive_cut),
    ((cm.MapView, "securities_for_cik"), _skip_named_policy_check),
    ((cm, "_check_policies"), lambda original: lambda policies, categories, exchanges: tuple(policies)),
    ((cm, "_view_of"), _ignore_bound),
    ((cm, "_view_of"), _accept_datetime_day),
], ids=["end_of_day_evidence", "naive_evidence", "unnamed_policy", "unknown_labels", "after_bound", "datetime_day"])
def test_a_change_to_any_refusal_rule_changes_the_join_fingerprint(monkeypatch, target, mutation):
    baseline = cm.join_fingerprint()
    owner, name = target
    monkeypatch.setattr(owner, name, mutation(getattr(owner, name)))
    cm.join_fingerprint.cache_clear()
    try:
        assert cm.join_fingerprint() != baseline
    finally:
        monkeypatch.undo()
        cm.join_fingerprint.cache_clear()
    assert cm.join_fingerprint() == baseline


def test_views_are_built_only_by_the_reader_which_checks_the_policies():
    assert not hasattr(cm, "view_of") and callable(cm._view_of)


def test_the_join_fingerprint_is_in_the_definition_so_join_behaviour_changes_the_pin(built, monkeypatch):
    root, manifest, master, days = built
    assert manifest["definition"]["join_fingerprint"] == cm.join_fingerprint()
    original = cm.resolve_shared
    monkeypatch.setattr(cm, "resolve_shared", lambda candidates, policy: original(candidates[:1], policy))
    cm.join_fingerprint.cache_clear()
    try:
        assert cm.join_fingerprint() != manifest["definition"]["join_fingerprint"]
        with pytest.raises(ValueError, match="join code now behaves differently"):
            _reader(built)
        assert cm.build(root, master=master, price_days_dir=days, bound=BOUND)["map_sha256"] != manifest["map_sha256"]
    finally:
        cm.join_fingerprint.cache_clear()


def test_the_bound_must_precede_the_holdout_and_2026(tmp_path):
    master = _master(tmp_path / "input")
    for bound in (HOLDOUT[0], "2026-01-02", "2018-02-30"):
        with pytest.raises(ValueError):
            cm.build(tmp_path / "map", master=master, bound=bound)
    assert not (tmp_path / "map").exists()


def test_the_store_and_the_inputs_must_sit_outside_the_checkout(tmp_path):
    with pytest.raises(ValueError, match="outside every git checkout"):
        cm.build(REPO / "cik-map-test", master=_master(tmp_path / "input"), bound=BOUND)
    with pytest.raises(ValueError, match="data/ or artifacts/"):
        cm.build(tmp_path / "map", master=REPO / "README.md", bound=BOUND)
    with pytest.raises(ValueError, match="not a file"):
        cm.build(tmp_path / "map", master=tmp_path / "absent.csv", bound=BOUND)


@pytest.mark.parametrize(("extra", "message"), [
    (_row("901", "SYN_A", "2016-01-04", "2016-02-01", 9009), r"2 stocks rows .* share a ticker \(first on lines 2 and 13\)"),
    (_row("101", "SYN_K", "2016-01-04", "2016-02-01", 9009), r"share a permanent security id"),
    (_row("902", " ", "2016-01-04", "2016-02-01", 9009), r"have no ticker \(first on line 13\)"),
    (_row("903", "SYN_L", "2016-01-04", "2015-02-01", 9009), r"last price date before the first \(first on line 13\)"),
    (_row("904", "SYN_M", "2016/01/04", "2016-02-01", 9009), "firstpricedate"),
    (_row("905", "SYN_N", "2016-01-04", "2016-02-30", 9009), "lastpricedate"),
], ids=["ticker", "permaticker", "blank", "backwards", "first_date", "last_date"])
def test_a_master_that_is_not_one_row_per_security_with_iso_dates_is_refused(tmp_path, extra, message):
    with pytest.raises(ValueError, match=message) as refused:
        cm.build(tmp_path / "map", master=_master(tmp_path / "input", ROWS + [extra]), bound=BOUND)
    assert "SYN_" not in str(refused.value) and "101" not in str(refused.value)  # line numbers, never values


def test_a_repeat_only_among_securities_first_priced_after_the_bound_does_not_stop_the_build(tmp_path):
    rows = ROWS + [_row("106", "SYN_A", "2019-06-03", "", 9009), _row("501", "SYN_Q", "2019-07-01", "", 9009)]
    manifest = _built(tmp_path, rows=rows, days=False)[1]
    assert manifest["counts"]["master_dropped_first_priced_after_bound"] == 3


def test_a_master_without_a_needed_column_is_refused(tmp_path):
    header = [c for c in HEADER if c != "cusips"]
    rows = [{k: v for k, v in r.items() if k != "cusips"} for r in ROWS]
    with pytest.raises(ValueError, match="lacks columns:cusips"):
        cm.build(tmp_path / "map", master=_master(tmp_path / "input", rows, header), bound=BOUND)


def test_a_price_day_file_after_the_bound_stops_the_build_before_any_file_is_opened(tmp_path, monkeypatch):
    days = _days(tmp_path / "days")
    (days / "2019-01-02.csv").write_text("not,a,row\n")
    opened = []
    monkeypatch.setattr(Path, "read_bytes", lambda self: opened.append(self.name) or b"")
    with pytest.raises(ValueError, match="1 price-day file") as refused:
        cm.scan_price_days(days, BOUND)
    assert opened == [] and "2019" not in str(refused.value)


def test_an_empty_price_day_directory_is_refused(tmp_path):
    (tmp_path / "days").mkdir()
    with pytest.raises(ValueError, match="holds no file"):
        cm.build(tmp_path / "map", master=_master(tmp_path / "input"), price_days_dir=tmp_path / "days", bound=BOUND)


@pytest.mark.parametrize(("name", "body", "message"), [
    ("2016-01-04.tmp", "", "not named YYYY-MM-DD.csv"),
    ("2016-02-30.csv", "", "price-day file name"),
    ("2016-01-04.csv", "SYN_A,2016-01-05,1,1,1,1,1,1,1,x\n", "line 1 does not start"),
    ("2016-01-04.csv", "ticker,date,open,high,low,close,volume,closeadj,closeunadj,lastupdated\n", "line 1"),
    ("2016-01-04.csv", "SYN_A,2016-01-04,1\n,2016-01-04,1,1\n", "line 2"),
], ids=["name", "calendar", "other_date", "header", "blank_ticker"])
def test_a_price_day_file_that_is_not_a_dated_day_of_rows_is_refused(tmp_path, name, body, message):
    days = _days(tmp_path / "days")
    (days / name).write_text(body)
    with pytest.raises(ValueError, match=message):
        cm.scan_price_days(days, BOUND)


# --- reader and point in time ---------------------------------------------------------------------------------------

def test_the_reader_needs_the_pinned_hash_and_refuses_another(built):
    root, manifest, _, _ = built
    with pytest.raises(ValueError, match="64-hex"):
        cm.CikSecurityMapReader(root, expected_map_sha256="")
    with pytest.raises(ValueError, match="not the pinned one"):
        cm.CikSecurityMapReader(root, expected_map_sha256="0" * 64)
    reader = _reader(built)
    assert reader.map_sha256 == manifest["map_sha256"] and reader.upper_bound == BOUND


@pytest.mark.parametrize("edit", [
    lambda m: m["outputs"][cm.SECURITIES_FILE].update(sha256="1" * 64),
    lambda m: m["counts"].update(securities_written=999),
    lambda m: m["inputs"]["price_days"].update(last_file_date="2026-06-30"),
    lambda m: m["inputs"]["master"].update(bytes=1),
], ids=["output", "counts", "price_days", "master"])
def test_any_edit_to_a_hashed_manifest_field_is_refused(built, edit):
    path = built[0] / "map" / cm.MANIFEST_FILE
    manifest = json.loads(path.read_text())
    edit(manifest)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="map_sha256 does not match"):
        _reader(built)


def test_unhashed_manifest_fields_are_only_the_build_time_and_paths(built):
    path = built[0] / "map" / cm.MANIFEST_FILE
    manifest = json.loads(path.read_text())
    manifest["built_at_utc"], manifest["input_paths"] = "2026-09-09T00:00:00+00:00", {"master": "/elsewhere"}
    path.write_text(json.dumps(manifest))
    assert _reader(built).map_sha256 == built[1]["map_sha256"]
    assert set(manifest) - set(cm.HASHED_MANIFEST_FIELDS) == {
        "schema", "builder_version", "upper_bound", "definition", "code_sha256", "input_paths", "network_used",
        "built_at_utc", "map_sha256"}  # schema to code hashes are checked against the running code; the rest are
    # the input paths, a constant, the build time and the hash itself


def test_the_reader_refuses_an_edited_store_or_changed_code_or_schema(built, monkeypatch):
    root = built[0]
    table = root / "map" / cm.SECURITIES_FILE
    original = table.read_text()
    table.write_text(original.replace("1001", "1009"))
    with pytest.raises(ValueError, match="sha256 differs"):
        _reader(built)
    table.write_text(original)
    with monkeypatch.context() as patched:
        patched.setattr(cm, "code_hashes", lambda: {name: "2" * 64 for name in cm.CODE_FILES})
        with pytest.raises(ValueError, match="built by other code"):
            _reader(built)
    with monkeypatch.context() as patched:
        patched.setattr(cm, "BUILDER_VERSION", "cik_security_map_v0")
        with pytest.raises(ValueError, match="is not a cik_security_map_manifest_v2 / cik_security_map_v0"):
            _reader(built)
    assert _reader(built).map_sha256 == built[1]["map_sha256"]


def test_a_hash_consistent_manifest_with_a_holdout_bound_or_bad_rows_is_refused(built):
    root = built[0]
    path = root / "map" / cm.MANIFEST_FILE
    manifest = json.loads(path.read_text())
    manifest["upper_bound"], manifest["definition"] = HOLDOUT[0], cm.definition(HOLDOUT[0])
    manifest["definition_sha256"] = cm.definition_hash(HOLDOUT[0])
    path.write_text(json.dumps(manifest))
    sealed = _reseal(root)
    with pytest.raises(ValueError, match="must fall before"):
        cm.CikSecurityMapReader(root, expected_map_sha256=sealed["map_sha256"])
    for old, new, message in (("first_price_date", "first_day", "columns are not"),
                              ("2017-09-29", "2019-01-02", "ISO date on or before the bound")):
        root, manifest, master, days = _built(root.parent, name=f"bad-{new}")
        table = root / "map" / cm.SECURITIES_FILE
        table.write_text(table.read_text().replace(old, new))
        record = json.loads((root / "map" / cm.MANIFEST_FILE).read_text())
        record["outputs"][cm.SECURITIES_FILE]["sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
        (root / "map" / cm.MANIFEST_FILE).write_text(json.dumps(record))
        with pytest.raises(ValueError, match=message):
            cm.CikSecurityMapReader(root, expected_map_sha256=_reseal(root)["map_sha256"])


def test_a_view_holds_only_what_was_known_on_its_day(built):
    view = _view(built, "2017-06-30")
    frame = view.securities
    assert list(frame.columns) == cm.VIEW_COLUMNS
    assert view.hindsight == ("snapshot_cik_link", "snapshot_price_ticker", "last_recorded_labels")
    assert set(frame.security_id) == {"101", "102", "103", "201", "301", "302", "401", "601"}  # 202 is listed later
    assert (frame.first_price_date <= "2017-06-30").all()
    assert frame.set_index("security_id").last_price_date.to_dict() == {
        "101": "", "102": "", "103": "", "201": "", "301": "", "302": "2016-12-30", "401": "", "601": ""}
    later = _view(built, "2017-10-02").securities.set_index("security_id").last_price_date
    assert later["201"] == "2017-09-29" and later["103"] == "2017-06-30" and later["101"] == ""


def test_a_view_does_not_change_when_only_the_future_does(built, tmp_path):
    """The same master with every later fact altered gives the same view and the same answers on the day."""
    day = "2016-06-30"
    altered = []
    for row in ROWS:
        row = dict(row)
        if row["lastpricedate"] > day:
            row["lastpricedate"] = "2017-12-29" if row["lastpricedate"] < "2026-01-01" else "2018-11-30"
        altered.append(row)
    altered += [_row("801", "SYN_R", "2016-08-01", "2018-01-02", 1001, PRIMARY),
                _row("802", "SYN_S", "2018-02-01", "2018-03-01", 9009)]
    other = _built(tmp_path, rows=altered, days=False, name="altered")
    first, second = _view(built, day), _view(other, day)
    assert first.securities.equals(second.securities)
    for policy in POLICIES:
        for cik in ("1001", "2002", "4004", "6006", "9009", "5005"):
            a, b = first.securities_for_cik(cik, policy), second.securities_for_cik(cik, policy)
            assert (a.status, a.reason, a.securities, a.candidates) == (b.status, b.reason, b.securities, b.candidates)
    for sec in ("101", "201", "202", "301", "601", "801", "802", "999"):
        a, b = first.cik_for_security(sec, evidence=None), second.cik_for_security(sec, evidence=None)
        assert (a.status, a.reason, a.cik, a.shared_with) == (b.status, b.reason, b.cik, b.shared_with)


FUZZ_CATEGORIES = (COMMON, PRIMARY, SECONDARY, PREFERRED, ADR)
FUZZ_EXCHANGES = ("NYSE", "NASDAQ", "NYSEMKT")


def _fuzz_day(rng, low=date(2014, 1, 2), high=date(2026, 6, 1)):
    return (low + timedelta(days=rng.randrange((high - low).days + 1))).isoformat()


def _fuzz_master(rng):
    # every label is held by a security first priced before any fuzz day, so the policies' labels are always known
    rows = [_row(str(100 + i), f"SYN_W{i}", "2014-01-02", "", 20 + i, category=c, exchange=e)
            for i, (c, e) in enumerate((c, e) for c in FUZZ_CATEGORIES for e in FUZZ_EXCHANGES)]
    for i in range(25):
        first = _fuzz_day(rng, high=date(2019, 6, 1))
        rows.append(_row(str(1000 + i), f"SYN_T{i}", first, rng.choice(["", _fuzz_day(rng, date.fromisoformat(first))]),
                         rng.choice([None, *range(1, 9)]), category=rng.choice(FUZZ_CATEGORIES),
                         exchange=rng.choice(FUZZ_EXCHANGES)))
    return rows


def _fuzz_after(rng, rows, day):
    out = []
    for row in rows:
        row = dict(row)
        if row["firstpricedate"] > day:  # unknown on the day: anything may change but its being later
            row["firstpricedate"] = _fuzz_day(rng, date.fromisoformat(day) + timedelta(days=1), date(2019, 6, 1))
            row["lastpricedate"] = rng.choice(["", _fuzz_day(rng, date.fromisoformat(row["firstpricedate"]))])
            row["category"], row["exchange"] = rng.choice(FUZZ_CATEGORIES), rng.choice(FUZZ_EXCHANGES)
            row["secfilings"] = _link(rng.choice([None, *range(1, 9)]))
        elif row["lastpricedate"] == "" or row["lastpricedate"] >= day:  # priced on the day: its end may move
            row["lastpricedate"] = rng.choice(["", day, _fuzz_day(rng, date.fromisoformat(day))])
        out.append(row)
    for k in range(rng.randrange(4)):
        first = _fuzz_day(rng, date.fromisoformat(day) + timedelta(days=1), date(2019, 6, 1))
        out.append(_row(str(5000 + k), f"SYN_N{k}", first, "", rng.choice(range(1, 9)),
                        category=rng.choice(FUZZ_CATEGORIES), exchange=rng.choice(FUZZ_EXCHANGES)))
    rng.shuffle(out)
    return out


def _answers(view, ids, tickers, policies):
    out: list = [view.securities.sort_values("security_id").reset_index(drop=True).to_csv()]
    for cik in range(1, 10):
        for policy in policies:
            r = view.securities_for_cik(cik, policy)
            out.append((cik, repr(policy), r.status, r.reason, r.securities, r.candidates, r.left_out_by_labels,
                        r.shared, r.hindsight))
    for sec in ids:
        r = view.cik_for_security(sec, evidence=None)
        out.append((sec, r.status, r.reason, r.cik, r.shared_with, r.hindsight))
    out += [(t, view.security_for_price_ticker(t).security_id) for t in tickers]
    return out


@pytest.mark.parametrize("seed", range(12))
def test_no_answer_on_a_day_depends_on_later_facts_property(tmp_path, seed):
    rng = random.Random(seed)
    rows = _fuzz_master(rng)
    day = _fuzz_day(rng, date(2014, 6, 1), date(2018, 12, 31))
    altered = _fuzz_after(rng, rows, day)
    policies = tuple(_policy(c, e, s) for s in cm.SHARED_CIK_POLICIES
                     for c, e in ((cm.ANY, cm.ANY), ((COMMON,), ("NYSE",)), ((PREFERRED,), ("NASDAQ",)), (SPLIT, cm.ANY)))
    a = _view(_built(tmp_path, rows=rows, days=False, name="a"), day, policies)
    b = _view(_built(tmp_path, rows=altered, days=False, name="b"), day, policies)
    ids = sorted({r["permaticker"] for r in rows + altered})
    tickers = sorted({r["ticker"] for r in rows + altered})
    assert _answers(a, ids, tickers, policies) == _answers(b, ids, tickers, policies)


def test_the_view_refuses_a_day_after_the_bound_or_a_datetime(built):
    reader = _reader(built)
    with pytest.raises(ValueError, match="after the map's upper bound"):
        reader.as_of(date(2019, 1, 2))
    with pytest.raises(ValueError, match="by day"):
        reader.as_of(datetime(2017, 1, 3, tzinfo=NEW_YORK))


# --- joins ----------------------------------------------------------------------------------------------------------

def test_shared_ciks_attach_only_under_an_explicit_policy(built):
    view = _view(built, "2017-06-30")
    every = view.securities_for_cik("0000001001", _policy())
    assert (every.status, every.reason, every.securities, every.shared) == (
        "mapped", "shared_all_flagged", ("101", "102", "103"), True)
    assert every.hindsight == ("snapshot_cik_link",)
    unique = view.securities_for_cik(1001, _policy(SPLIT, shared="unique_only"))
    assert (unique.status, unique.reason, unique.securities, unique.candidates, unique.left_out_by_labels) == (
        "unmapped", "ambiguous_shared_cik", (), ("101", "102"), 1)
    assert unique.hindsight == ("snapshot_cik_link", "last_recorded_labels")
    primary = view.securities_for_cik("1001", _policy(shared="prefer_primary_class_label"))
    assert (primary.status, primary.reason, primary.securities) == ("mapped", "primary_class_label", ("101",))
    assert "last_recorded_labels" in primary.hindsight
    preferred = view.securities_for_cik("1001", _policy((PREFERRED,), shared="unique_only"))
    assert (preferred.reason, preferred.securities) == ("unique", ("103",))
    gone = _view(built, "2017-07-03").securities_for_cik("1001", _policy((PREFERRED,), shared="unique_only"))
    assert (gone.status, gone.reason, gone.left_out_by_labels) == ("unmapped", "left_out_by_labels", 2)
    nyse_only = view.securities_for_cik("2002", _policy(exchanges=("NYSE",), shared="unique_only"))
    assert nyse_only.reason == "left_out_by_labels"


def test_the_primary_class_policy_is_ambiguous_without_exactly_one_primary_label(tmp_path):
    rows = [_row("1", "SYN_A", "2016-01-04", "", 11, PRIMARY), _row("2", "SYN_B", "2016-01-04", "", 11, PRIMARY),
            _row("3", "SYN_C", "2016-01-04", "", 22, COMMON), _row("4", "SYN_D", "2016-01-04", "", 22, SECONDARY)]
    policy = _policy(shared="prefer_primary_class_label")
    view = _view(_built(tmp_path, rows=rows, days=False), "2016-06-01", (policy,))
    for cik in ("11", "22"):  # two primary labels; none
        result = view.securities_for_cik(cik, policy)
        assert (result.status, result.reason, result.candidates) == ("unmapped", "ambiguous_shared_cik",
                                                                     ("1", "2") if cik == "11" else ("3", "4"))


def test_a_policy_has_no_default_is_named_once_and_refuses_unknown_labels(built):
    root, manifest, _, _ = built
    with pytest.raises(ValueError, match="no default"):
        cm.JoinPolicy(categories=cm.ANY, exchanges=cm.ANY, shared_cik="")
    with pytest.raises(ValueError, match="tuple of labels or ANY"):
        cm.JoinPolicy(categories="Domestic Common Stock", exchanges=cm.ANY, shared_cik="unique_only")
    with pytest.raises(ValueError, match="non-empty tuple"):
        cm.JoinPolicy(categories=(), exchanges=cm.ANY, shared_cik="unique_only")
    with pytest.raises(ValueError, match="non-empty tuple"):
        cm.JoinPolicy(categories=[COMMON], exchanges=cm.ANY, shared_cik="unique_only")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="labels the map does not hold"):
        cm.CikSecurityMapReader(root, expected_map_sha256=manifest["map_sha256"],
                                policies=[_policy(("Domestic Common Stocks",))])
    with pytest.raises(ValueError, match="JoinPolicy objects"):
        cm.CikSecurityMapReader(root, expected_map_sha256=manifest["map_sha256"], policies=["unique_only"])
    view = _view(built, "2017-06-30", (_policy(),))
    with pytest.raises(ValueError, match="name the policy when opening the reader"):
        view.securities_for_cik("1001", _policy(shared="unique_only"))
    with pytest.raises(ValueError, match="not a CIK"):
        view.securities_for_cik("CIK1001", _policy())


def test_policy_labels_are_checked_the_same_way_for_every_day(built):
    """A label held only by a security first priced later is accepted once; on an earlier day it admits nothing."""
    view = _view(built, "2016-01-04", (_policy((PREFERRED,), shared="unique_only"),))
    early = view.securities_for_cik("1001", _policy((PREFERRED,), shared="unique_only"))
    assert (early.status, early.reason, early.left_out_by_labels) == ("unmapped", "left_out_by_labels", 2)


def test_a_cik_maps_to_nothing_before_its_security_is_known_and_after_it_ends(built):
    policy = _policy(shared="unique_only")
    assert _view(built, "2017-06-30").securities_for_cik("2002", policy).securities == ("201",)
    gap = _view(built, "2017-09-30").securities_for_cik("2002", policy)
    assert (gap.status, gap.reason) == ("unmapped", "no_security_priced_on_day")
    assert _view(built, "2017-10-02").securities_for_cik("2002", policy).securities == ("202",)
    early = _view(built, "2017-01-03")
    for cik in ("6006", "5005", "7007", "9999"):  # listed later, after the bound, a fund, unknown: told apart by none
        result = early.securities_for_cik(cik, policy)
        assert (result.status, result.reason) == ("unmapped", "no_security_known_by_day")


def test_a_security_maps_to_its_cik_or_a_reason(built):
    view = _view(built, "2017-10-02")
    mapped = view.cik_for_security("101", evidence=None)
    assert (mapped.status, mapped.reason, mapped.cik, mapped.shared_with, mapped.registrant_check) == (
        "mapped", "mapped", "1001", ("102",), "not_checked")
    assert mapped.hindsight == ("snapshot_cik_link",) and mapped.map_sha256 == view.map_sha256
    assert mapped.evidence_as_of_utc is None and mapped.evidence_store_sha256 is None
    ended = view.cik_for_security("201", evidence=None)
    assert (ended.reason, ended.hindsight) == ("after_last_price_date", ())
    assert view.cik_for_security("301", evidence=None).reason == "no_cik_in_master"
    assert view.cik_for_security("302", evidence=None).reason == "after_last_price_date"
    assert _view(built, "2016-06-01").cik_for_security("302", evidence=None).reason == "no_cik_in_master"
    early = _view(built, "2017-06-30")
    for sec in ("202", "999999", "501"):  # listed later; unknown; first priced after the bound: not told apart
        unknown = early.cik_for_security(sec, evidence=None)
        assert (unknown.reason, unknown.hindsight) == ("not_known_by_day", ())


def test_the_registrant_check_unmaps_a_cik_with_no_filing_visible_on_the_day(built):
    view = _view(built, "2017-03-15")
    none = view.cik_for_security("601", evidence=_evidence({"6006": "no_filing_visible"}))
    assert (none.status, none.reason, none.cik, none.registrant_check) == (
        "unmapped", "cik_no_filing_visible", None, "cik_no_filing_visible")
    assert none.evidence_store_sha256 == "e" * 64
    assert none.evidence_as_of_utc == cal.as_of_instant(date(2017, 3, 15))
    seen = view.cik_for_security("601", evidence=_evidence({"6006": "visible"}))
    assert (seen.status, seen.cik, seen.registrant_check) == ("mapped", "6006", "cik_filing_visible")
    held = view.cik_for_security("601", evidence=_evidence({"6006": "quarantined"}))
    assert (held.status, held.reason, held.registrant_check) == (
        "unmapped", "cik_quarantined_in_fundamentals", "not_checked")
    early = view.cik_for_security("601", evidence=_evidence({"6006": "no_filing_visible"}, complete="2017-04-01"))
    assert (early.status, early.registrant_check) == ("mapped", "before_evidence_history")


def test_index_gaps_and_stale_evidence_are_told_apart_from_no_filing(built):
    view = _view(built, "2017-03-15")
    gap = view.cik_for_security("601", evidence=_evidence({"6006": "no_filing_visible"}, missing=2, stale=True))
    assert (gap.status, gap.reason, gap.registrant_check) == (
        "unmapped", "cik_filing_indexed_not_in_store", "cik_filing_indexed_not_in_store")
    stale = view.cik_for_security("601", evidence=_evidence({"6006": "visible"}, missing=1, stale=True))
    assert (stale.status, stale.cik, stale.registrant_check) == (
        "mapped", "6006", "cik_filing_visible_latest_may_be_stale")
    assert set(cm.REGISTRANT_CHECKS) >= {gap.registrant_check, stale.registrant_check}
    assert {"cik_no_filing_visible", "cik_filing_indexed_not_in_store"} <= set(cm.SECURITY_TO_CIK_REASONS)


def test_evidence_must_be_cut_exactly_at_the_start_of_the_day(built):
    """The review's case: a first filing public after the close of the day must not map the security for that day."""
    view = _view(built, "2017-03-15")
    at_start = view.cik_for_security("601", evidence=_evidence({"6006": "no_filing_visible"}))
    assert (at_start.status, at_start.reason) == ("unmapped", "cik_no_filing_visible")
    for cut in (datetime(2017, 3, 16, tzinfo=NEW_YORK),  # end of the day: an evening filing would be visible
                datetime(2017, 3, 15, 9, 30, tzinfo=NEW_YORK),  # after the start of the day
                datetime(2017, 3, 15, 0, 0, 1, tzinfo=NEW_YORK),
                datetime(2017, 3, 14, 23, 59, 59, tzinfo=NEW_YORK),  # earlier: would miss filings
                datetime(2016, 1, 4, tzinfo=NEW_YORK)):
        with pytest.raises(ValueError, match="must be the fundamentals read as of the view's day"):
            view.cik_for_security("601", evidence=_evidence({"6006": "visible"}, as_of=cut))
    with pytest.raises(ValueError, match="does not cover this security's CIK"):
        view.cik_for_security("601", evidence=_evidence({"1001": "visible"}))


def test_a_price_ticker_names_a_security_only_while_it_is_priced_and_is_flagged(built):
    view = _view(built, "2017-10-02")
    match = view.security_for_price_ticker("SYN_D")
    assert (match.security_id, match.hindsight, match.day) == ("202", ("snapshot_price_ticker",), date(2017, 10, 2))
    assert view.security_for_price_ticker("SYN_C").security_id is None
    assert _view(built, "2017-06-30").security_for_price_ticker("SYN_D").security_id is None
    assert view.security_for_price_ticker("SYN_X").security_id is None


# --- validate -------------------------------------------------------------------------------------------------------

def test_validate_rebuilds_the_map_and_refuses_changed_inputs(built):
    root, manifest, master, days = built
    result = cm.validate(root, expected_map_sha256=manifest["map_sha256"], master=master, price_days_dir=days)
    assert result["rebuilt_identical"] is True and result["price_days_checked"] is True
    with pytest.raises(ValueError, match="in: price_days"):
        cm.validate(root, expected_map_sha256=manifest["map_sha256"], master=master)
    (days / "2015-01-02.csv").write_text("SYN_A,2015-01-02,1,1,1,1,1,1,1,x\n")
    with pytest.raises(ValueError, match="in: price_days, securities.csv, counts"):
        cm.validate(root, expected_map_sha256=manifest["map_sha256"], master=master, price_days_dir=days)
    _master(master.parent, ROWS[:-2] + [ROWS[-1]])
    with pytest.raises(ValueError, match="in: master, price_days"):
        cm.validate(root, expected_map_sha256=manifest["map_sha256"], master=master, price_days_dir=days)


# --- coverage -------------------------------------------------------------------------------------------------------

def _filings(rows):
    """A synthetic ``submissions.parquet``: (cik, form, public New York datetime, source_kind)."""
    table = pa.table(dict(cik=pa.array([int(r[0]) for r in rows], pa.int64()), form=[r[1] for r in rows],
                          public_utc=pa.array([r[2].astimezone(UTC) for r in rows], sf.TIMESTAMP),
                          source_kind=[r[3] for r in rows]))
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


FILINGS = [("1001", "10-Q", datetime(2016, 5, 5, 16, 5, tzinfo=NEW_YORK), "fsds"),
           ("2002", "10-K", datetime(2015, 3, 2, 8, tzinfo=NEW_YORK), "fsds"),
           ("4004", "20-F", datetime(2016, 4, 1, 8, tzinfo=NEW_YORK), "fsds"),
           ("6006", "10-Q", datetime(2017, 5, 10, 8, tzinfo=NEW_YORK), "fsds"),
           ("7007", "10-K", datetime(2016, 3, 1, 8, tzinfo=NEW_YORK), "fsds"),
           ("8008", "40-F", datetime(2016, 8, 1, 8, tzinfo=NEW_YORK), "2016q3_notes")]


@pytest.fixture
def stores(monkeypatch):
    """The SEC stores' readers replaced by synthetic ones that record how they were asked."""
    asked = {}
    manifest = dict(store_sha256="a" * 64, first_quarter="2014q1", upper_bound=BOUND,
                    supplements_applied={"2016q3_notes": {}}, definition=dict(known_gaps={"2016q3": {}}))
    monkeypatch.setattr(sf, "read_manifest", lambda root: (manifest, "b" * 64))
    monkeypatch.setattr(sf, "_verified", lambda root, m, name: asked.setdefault("verified", name) and _filings(FILINGS))
    calendar_manifest = dict(parsed_ciks=["1001", "2002", "9009"], upper_bound=BOUND,
                             stores=[dict(ciks_not_found_at_fetch=["7007"])])
    monkeypatch.setattr(cal, "read_manifest", lambda root: (calendar_manifest, "c" * 64))

    def load_calendar(as_of, **options):
        asked["calendar"] = (as_of, options)
        rows = pd.DataFrame(dict(cik=["1001", "2002", "9009", "2002"],
                                 first_tradable_session=["2016-05-06", "2015-03-03", "2016-01-04", "2019-01-02"]))
        coverage = pd.DataFrame(dict(cik=["1001", "2002", "9009"], status=["parsed", "parsed", "quarantined"]))
        return cal.CalendarRead(rows=rows, coverage=coverage, as_of_utc=as_of, calendar_sha256="d" * 64,
                                manifest_sha256="c" * 64, definition_sha256="0" * 64)
    monkeypatch.setattr(cal, "load_calendar", load_calendar)
    return asked


def test_coverage_counts_both_directions_and_the_registrant_spans(built, stores, tmp_path):
    root, manifest, _, _ = built
    report = cm.coverage(root, expected_map_sha256=manifest["map_sha256"], fundamentals_root=tmp_path,
                         expected_fundamentals_sha256="a" * 64, calendar_root=tmp_path,
                         expected_calendar_sha256="d" * 64)
    assert stores["verified"] == sf.SUBMISSIONS_FILE
    assert report["fundamentals"]["filings"] == 5  # the supplement's filing is left out unless named
    assert report["fundamentals_ciks"] == 5 and report["fundamentals_ciks_with_a_security"] == 4
    assert report["c_fundamentals_ciks_without_a_security"] == 1 and report["map_ciks_not_in_fundamentals"] == 0
    assert report["c_fundamentals_ciks_without_a_security_foreign_forms_only"] == 0
    assert report["e_fundamentals_ciks_foreign_forms_only"] == 1
    assert report["e_fundamentals_ciks_foreign_forms_only_with_a_security"] == 1
    assert report["e_securities_of_foreign_forms_only_ciks_by_label"] == {ADR: 1}
    assert report["filings_by_attachment_on_public_day"] == {
        "any_labels_all_flagged:mapped:shared_all_flagged": 1, "any_labels_all_flagged:mapped:unique": 3,
        "any_labels_all_flagged:unmapped:no_security_known_by_day": 1,
        "calendar_scope_unique_only:mapped:unique": 2, "calendar_scope_unique_only:unmapped:ambiguous_shared_cik": 1,
        "calendar_scope_unique_only:unmapped:left_out_by_labels": 1,
        "calendar_scope_unique_only:unmapped:no_security_known_by_day": 1}
    assert report["b_registrant"] == {
        "securities_with_a_priced_span_before_cik_first_filing_after_complete_history": 4,
        "of_which_listed_after_complete_history_first_filing_within_new_listing_days": 1,
        "of_which_longer_or_listed_earlier": 3,
        "securities_priced_over_400_days_after_cik_last_filing": 7}
    # month starts 2015-04 to 2018-12 in the calendar's scope: 101 and 102 share a CIK (never resolved), 301 and 302
    # have no CIK, 201 then 202 and 601 resolve
    days = cm._month_days("2015-04-01", BOUND)
    priced = {sec: [d for d in days if first <= d and (last == "" or last >= d)] for sec, first, last in (
        ("101", "2015-01-02", ""), ("102", "2015-01-02", ""), ("201", "2014-03-03", "2017-09-29"),
        ("202", "2017-10-02", ""), ("301", "2015-01-02", "2018-06-29"), ("302", "2016-01-04", "2016-12-30"),
        ("601", "2017-03-01", ""))}
    members = sum(len(v) for v in priced.values())
    resolved = len(priced["201"]) + len(priced["202"]) + len(priced["601"])
    assert report["calendar_scope_month_start_members"] == members
    assert report["calendar_scope_month_start_resolved_share"] == resolved / members
    calendar = report["calendar"]
    assert calendar["parsed_ciks_with_a_security"] == 2 and calendar["c_parsed_ciks_without_a_security"] == 1
    assert calendar["calendar_scope_ciks"] == 3 and calendar["calendar_scope_ciks_parsed"] == 2
    events = calendar["events_by_attachment_on_first_tradable_session"]
    assert events["calendar_scope_unique_only:mapped:unique"] == 1
    assert events["any_labels_all_flagged:unmapped:after_map_bound"] == 1  # an event after the map's bound
    as_of, options = stores["calendar"]
    assert as_of == cal.as_of_instant(date(2019, 1, 1)) and options["expected_calendar_sha256"] == "d" * 64
    written = json.loads((root / "coverage" / cm.COVERAGE_FILE).read_text())
    assert written["map_sha256"] == manifest["map_sha256"]


def test_coverage_reads_a_supplement_only_when_named_and_pins_both_stores(built, stores, tmp_path):
    root, manifest, _, _ = built
    options = dict(expected_map_sha256=manifest["map_sha256"], fundamentals_root=tmp_path)
    named = cm.coverage(root, expected_fundamentals_sha256="a" * 64, include_supplements=("2016q3_notes",), **options)
    assert named["fundamentals"]["filings"] == 6 and named["c_fundamentals_ciks_without_a_security"] == 2
    assert named["c_fundamentals_ciks_without_a_security_foreign_forms_only"] == 1
    with pytest.raises(ValueError, match="does not hold"):
        cm.coverage(root, expected_fundamentals_sha256="a" * 64, include_supplements=("2017q1_notes",), **options)
    with pytest.raises(ValueError, match="not the pinned one"):
        cm.coverage(root, expected_fundamentals_sha256="9" * 64, **options)
    for calendar in (dict(calendar_root=tmp_path), dict(expected_calendar_sha256="d" * 64)):
        with pytest.raises(ValueError, match="give both the calendar root"):
            cm.coverage(root, expected_fundamentals_sha256="a" * 64, **options, **calendar)


def test_the_private_store_helpers_coverage_relies_on_keep_their_signatures():
    """``sec_fundamentals`` cannot gain a public reader without changing the code hash its store checks; coverage calls
    its private ``_verified``, so a change of either signature must fail here."""
    assert list(inspect.signature(sf._verified).parameters) == ["root", "manifest", "name"]
    assert list(inspect.signature(sf.read_manifest).parameters) == ["root", "format_check"]
    assert sf.SUBMISSIONS_FILE == "submissions.parquet"


def _tsv(columns, rows):
    return "\n".join(["\t".join(columns)] + ["\t".join(str(r.get(c, "")) for c in columns) for r in rows]) + "\n"


def _fsds(subs):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, columns, rows in (("sub.txt", sf.SUB_COLUMNS, subs), ("tag.txt", sf.TAG_COLUMNS, []),
                                    ("pre.txt", sf.PRE_COLUMNS, []),
                                    ("num.txt", sf.NUM_COLUMNS, [dict(adsh=s["adsh"], tag="Assets",
                                                                      version="us-gaap/2024", ddate=s["period"],
                                                                      qtrs=0, uom="USD", value="1") for s in subs])):
            archive.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), _tsv(columns, rows))
    return buffer.getvalue()


def _fundamentals_store(root: Path) -> Path:
    """A real (tiny) fundamentals store built by ``sec_fundamentals.build`` from two synthetic quarters."""
    quarters = {"2025q3": [("0000001001-25-000001", "1001", "10-Q", "2025-08-05 16:05:00", "20250805", "20250630"),
                           ("0000001002-25-000001", "1002", "10-Q", "2025-08-08 09:00:00", "20250808", "20250630")],
                "2025q4": [("0000001003-25-000001", "1003", "20-F", "2025-11-04 09:00:00", "20251104", "20250930")]}
    for quarter, filings in quarters.items():
        subs = [dict(adsh=a, cik=c, name="Synthetic Co", form=f, period=p, fy="2025", fp="Q2", filed=d, accepted=t,
                     prevrpt="0") for a, c, f, t, d, p in filings]
        index = ["Description:           XBRL Index", " ", sf.XBRL_INDEX_HEADER, "-" * 80] + [
            f"{c}|Synthetic Co|{f}|{d[:4]}-{d[4:6]}-{d[6:]}|edgar/data/{c}/{a}.txt" for a, c, f, t, d, p in filings]
        for name, data in ((f"fsds/{quarter}.zip", _fsds(subs)),
                           (f"full-index/2025/QTR{quarter[-1]}/xbrl.idx", ("\n".join(index) + "\n").encode())):
            path = root / "raw" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            sf.append_receipt(root / "raw" / sf.RECEIVED_FILE, dict(file=name, sha256=hashlib.sha256(data).hexdigest(),
                                                                    bytes=len(data), upper_bound="2025-12-31"))
    sf.build(root, bound="2025-12-31", first_quarter="2025q3", time_references=[])
    return root


def test_coverage_reads_a_real_fundamentals_store_through_its_own_checks(tmp_path, caplog):
    store = _fundamentals_store(tmp_path / "sec")
    pinned = sf.read_manifest(store)[0]["store_sha256"]
    rows = [_row("1", "SYN_A", "2025-01-02", "", 1001), _row("2", "SYN_B", "2025-01-02", "", 1003, ADR),
            _row("3", "SYN_C", "2025-01-02", "", 1004)]
    root, manifest, _, _ = _built(tmp_path, rows=rows, days=False, bound="2025-12-31")
    with caplog.at_level(logging.INFO):
        assert cm.main(["--root", str(root), "coverage", "--expected-map-sha256", manifest["map_sha256"],
                        "--fundamentals-root", str(store), "--expected-fundamentals-sha256", pinned]) == 0
    assert "CIK_SECURITY_MAP_COVERAGE" in caplog.text
    report = json.loads((root / "coverage" / cm.COVERAGE_FILE).read_text())
    assert report["fundamentals"]["store_sha256"] == pinned and report["fundamentals"]["filings"] == 3
    assert (report["fundamentals_ciks"], report["fundamentals_ciks_with_a_security"], report["map_ciks"],
            report["map_ciks_not_in_fundamentals"]) == (3, 2, 3, 1)
    assert report["e_fundamentals_ciks_foreign_forms_only_with_a_security"] == 1
    assert report["filings_by_attachment_on_public_day"]["any_labels_all_flagged:mapped:unique"] == 2
    with pytest.raises(ValueError, match="not the pinned one"):
        cm.coverage(root, expected_map_sha256=manifest["map_sha256"], fundamentals_root=store,
                    expected_fundamentals_sha256="0" * 64)


# --- command line ---------------------------------------------------------------------------------------------------

def test_the_command_line_builds_validates_and_logs_without_printing(tmp_path, caplog, capsys):
    master, days = _master(tmp_path / "input"), _days(tmp_path / "days")
    root = tmp_path / "map"
    with caplog.at_level(logging.INFO):
        assert cm.main(["--root", str(root), "build", "--master", str(master), "--price-days-dir", str(days),
                        "--upper-bound", BOUND]) == 0
    assert "CIK_SECURITY_MAP_BUILT" in caplog.text
    pinned = json.loads((root / "map" / cm.MANIFEST_FILE).read_text())["map_sha256"]
    with caplog.at_level(logging.INFO):
        assert cm.main(["--root", str(root), "validate", "--expected-map-sha256", pinned, "--master", str(master),
                        "--price-days-dir", str(days)]) == 0
    assert "CIK_SECURITY_MAP_VALIDATED" in caplog.text
    assert capsys.readouterr().out == ""
    with pytest.raises(SystemExit):
        cm.main(["--root", str(root)])  # a stage is required
    with pytest.raises(ValueError, match="give both the calendar root"):
        cm.main(["--root", str(root), "coverage", "--expected-map-sha256", pinned, "--fundamentals-root",
                 str(tmp_path), "--expected-fundamentals-sha256", "a" * 64, "--expected-calendar-sha256", "d" * 64])


def test_the_evidence_cut_is_recorded_in_utc_whatever_zone_it_was_given_in(built):
    view = _view(built, "2017-03-15")
    given = datetime(2017, 3, 15, tzinfo=NEW_YORK)
    evidence = dataclasses.replace(_evidence({"6006": "visible"}), as_of_utc=given)
    result = view.cik_for_security("601", evidence=evidence)
    assert result.evidence_as_of_utc == given and result.evidence_as_of_utc.utcoffset() == timedelta(0)
    assert result.evidence_as_of_utc.tzinfo is UTC


def test_the_stored_rows_are_readable_by_the_owner_only_even_after_a_wider_file(built):
    root, _, master, days = built
    table = root / "map" / cm.SECURITIES_FILE
    assert stat.S_IMODE(table.stat().st_mode) == 0o600
    table.chmod(0o664)
    (root / "map" / f".{cm.SECURITIES_FILE}.partial").write_text("left over")
    (root / "map" / f".{cm.SECURITIES_FILE}.partial").chmod(0o664)
    cm.build(root, master=master, price_days_dir=days, bound=BOUND)
    assert stat.S_IMODE(table.stat().st_mode) == 0o600
    assert stat.S_IMODE((root / "map" / cm.MANIFEST_FILE).stat().st_mode) == 0o600


def test_the_join_fingerprint_is_the_same_outside_the_test_clock():
    """The suite freezes the clock (its date classes differ); the fingerprint must not depend on them, or a store built
    by the real command would not match what the tests check."""
    code = "from ai_trading.tools import cik_security_map as cm; import sys; sys.stdout.write(cm.join_fingerprint())"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO,
                         env={**os.environ, "PYTHONPATH": str(REPO)})
    assert run.stdout.strip().splitlines()[-1] == cm.join_fingerprint()
