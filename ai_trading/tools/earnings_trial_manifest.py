"""Write the earnings runner's data manifest from the three parsers' outputs in one inputs directory.

Offline; it reads only the parsers' provenance records and hashes their output files. The inputs directory,
outside every git checkout, must hold what the parsers wrote for this very contract:

* ``securities.csv`` and ``prices.csv`` with ``sharadar_provenance.json`` (``earnings_trial_sharadar.py``);
* ``benchmark.csv`` with ``benchmark_provenance.json`` (``earnings_trial_sharadar_funds.py``);
* ``filings.csv`` and ``filings_ciks.txt`` with ``filings_provenance.json`` (``earnings_trial_edgar.py``).

Each piece is checked exactly as the runner will check it (``verify_provenance``: the accepted parser at the code
hash now running, this contract's hash and input readings, the declared basis, the file's name and hash) before
``manifest.json`` is written; a missing or mismatched piece stops it and nothing is written. Market caps are
optional and have no parser, so they are never listed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ai_trading.logging import get_logger
from ai_trading.runtime.atomic_io import atomic_write_text
from ai_trading.tools import earnings_preannouncement_trial as trial
from ai_trading.tools.registered_strategy_trial import digest

LOGGER = get_logger(__name__)
RECORDS = {"securities": "sharadar_provenance.json", "prices": "sharadar_provenance.json",
           "benchmark": "benchmark_provenance.json", "filings": "filings_provenance.json"}


def write_manifest(inputs_dir: Path, contract: dict[str, Any], root: Path) -> Path:
    """Check every piece and write ``<inputs_dir>/manifest.json``; return its path."""
    directory = trial.outside_every_checkout(inputs_dir)
    trial.check_contract_holdout(contract, trial.policy_holdout(root))
    spec = trial.contract_spec(contract)
    canonical = trial.contract_hash(contract)
    files: dict[str, dict[str, str]] = {}
    for name, record_name in RECORDS.items():
        record_path = directory / record_name
        if not record_path.is_file():
            raise ValueError(f"{name}: provenance record {record_name} is missing from {directory}")
        record = json.loads(record_path.read_text())
        output = ((record.get("outputs") if isinstance(record, dict) else None) or {}).get(name)
        if not isinstance(output, dict) or not isinstance(output.get("file"), str):
            raise ValueError(f"{name}: {record_name} names no {name} output")
        path = directory / output["file"]
        if path.parent != directory or not path.is_file():
            raise ValueError(f"{name}: {output['file']} is missing from {directory}")
        source = dict(path=path.name, sha256=digest(path), provenance=record_name)
        trial.verify_provenance(name, source, record, spec, canonical, synthetic_inputs=False)
        if name == "filings":  # the EDGAR parser's list of parsed companies must sit beside its filings
            trial.edgar_coverage(record, directory)
        files[name] = source
    manifest = dict(schema=trial.INPUT_SCHEMA, contract_hash=canonical, files=files)
    target = directory / "manifest.json"
    atomic_write_text(target, json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--repository-root", type=Path, required=True,
                        help="the git top-level of the running code; holds config/research_reset.json (the holdout)")
    parser.add_argument("--contract", type=Path, required=True, help="the contract the inputs were parsed for")
    parser.add_argument("--inputs-dir", type=Path, required=True,
                        help="the one directory (outside every git checkout) the three parsers wrote into")
    args = parser.parse_args(argv)
    root = trial.require_repository_root(args.repository_root)
    contract = json.loads((root / args.contract).resolve().read_text())
    target = write_manifest(args.inputs_dir, contract, root)
    LOGGER.info("EARNINGS_TRIAL_MANIFEST_WRITTEN", extra=dict(manifest=str(target)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
