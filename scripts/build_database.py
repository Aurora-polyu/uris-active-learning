#!/usr/bin/env python3
"""Build and validate the version-1 URIS molecular database.

This script reads the immutable upstream CSV files, joins them on their shared
identifier, validates the resulting records, and atomically writes the derived
CSV and its Markdown validation report.  It deliberately does not implement
any featurisation beyond retaining the 12 upstream fingerprint columns.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import math
import os
import statistics
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from rdkit import Chem, rdBase
except ImportError as error:  # pragma: no cover - depends on the runtime
    raise SystemExit(
        "RDKit is required to validate SMILES. Install it (for example, "
        "`uv run --with rdkit python scripts/build_database.py`) and rerun."
    ) from error


EXPECTED_ML_ROWS = 3_239
REQUIRED_FINGERPRINT_COUNT = 12
EXPECTED_ORGANIC_GENOME_SHA256 = "8d8217346b7895fa1e606725c8b3921490241f461c4d33f352e8a62c55c50230"
EXPECTED_ML_DATASET_SHA256 = "2e833fdc0213cf239cab49ee2a4c0e185f090e9e1a40b15d7f3f6195e9ec87fd"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORGANIC_GENOME = ROOT / "data/raw/01-organic-genome.csv"
DEFAULT_ML_DATASET = ROOT / "data/raw/13-machine-learning-input-dataframe.csv"
DEFAULT_OUTPUT = ROOT / "data/processed/uris_molecules_v1.csv"
DEFAULT_REPORT = ROOT / "docs/database_validation.md"


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read a CSV without modifying its values or coercing its identifier."""
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no data rows")
    return rows, reader.fieldnames


def sha256(path: Path) -> str:
    """Return a content hash to make the immutable raw inputs auditable."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_raw_hash(path: Path, expected: str, label: str, *, strict: bool = False) -> str:
    """Record raw-input provenance and optionally enforce the frozen reference hash."""
    actual = sha256(path)
    if actual != expected:
        message = f"{label} SHA-256 mismatch: expected {expected}, got {actual}"
        if strict:
            raise ValueError(message)
        logging.warning("%s; continuing after structural and dataset sanity checks", message)
    else:
        logging.info("%s SHA-256 matches the recorded reference: %s", label, actual)
    return actual


def inferred_type(values: list[str]) -> str:
    """Return a conservative, log-friendly type inferred from nonblank cells."""
    nonblank = [value for value in values if value.strip()]
    if not nonblank:
        return "empty"
    try:
        integers = [int(value) for value in nonblank]
    except ValueError:
        integers = []
    if integers and all(str(value) == original for value, original in zip(integers, nonblank)):
        return "integer"
    try:
        [float(value) for value in nonblank]
    except ValueError:
        return "string"
    return "float"


def log_schema(label: str, rows: list[dict[str, str]], columns: list[str]) -> None:
    logging.info("%s rows: %d", label, len(rows))
    logging.info("%s columns: %s", label, ", ".join(columns))
    logging.info(
        "%s inferred types: %s",
        label,
        ", ".join(f"{column}={inferred_type([row[column] for row in rows])}" for column in columns),
    )
    logging.info("%s first 3 rows: %s", label, rows[:3])


def resolve_column(columns: list[str], semantic_name: str, candidates: tuple[str, ...]) -> str:
    """Resolve a required source column using explicit, case-insensitive names."""
    normalised = {column.casefold(): column for column in columns}
    matches = list(
        dict.fromkeys(normalised[candidate.casefold()] for candidate in candidates if candidate.casefold() in normalised)
    )
    if len(matches) != 1:
        raise ValueError(
            f"Could not resolve exactly one {semantic_name} column from {columns}; "
            f"accepted names: {list(candidates)}"
        )
    return matches[0]


def numeric(value: str, column: str, identifier: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(f"Non-numeric {column} for identifier {identifier!r}: {value!r}") from error
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite {column} for identifier {identifier!r}: {value!r}")
    return parsed


def markdown_table(rows: list[tuple[str, Any]]) -> str:
    body = ["| Check | Result |", "| --- | ---: |"]
    body.extend(f"| {name} | {value} |" for name, value in rows)
    return "\n".join(body)


def build_report(
    *,
    organic_columns: list[str],
    ml_columns: list[str],
    identifier_column: str,
    smiles_column: str,
    generation_column: str,
    homo_column: str,
    lumo_column: str,
    fingerprint_columns: list[str],
    metrics: dict[str, Any],
) -> str:
    stats = metrics["statistics"]
    generation_lines = "\n".join(
        f"| {generation} | {count} |" for generation, count in metrics["generation_counts"].items()
    )
    stat_lines = "\n".join(
        f"| {name} | {values['min']:.6f} | {values['max']:.6f} | {values['mean']:.6f} | {values['std']:.6f} |"
        for name, values in stats.items()
    )
    return f"""# Database validation: URIS molecules v1

## Result

The derived database passed all critical integrity checks and contains the exact 3,239 records from the ML input dataset.

## Source schema and join

- `data/raw/01-organic-genome.csv`: {metrics['organic_rows']} rows; columns: `{', '.join(organic_columns)}`.
- `data/raw/13-machine-learning-input-dataframe.csv`: {metrics['ml_rows']} rows; columns: `{', '.join(ml_columns)}`.
- Raw-file SHA-256: organic-genome = `{metrics['organic_sha256']}`; ML dataset = `{metrics['ml_sha256']}`.
- Join key: `{identifier_column}`. It is present in both inputs and is unique in the ML input.
- Resolved fields: canonical SMILES = `{smiles_column}`; generation = `{generation_column}`; HOMO = `{homo_column}`; LUMO = `{lumo_column}`.
- Fingerprint features ({len(fingerprint_columns)}): `{', '.join(fingerprint_columns)}`.

## Integrity checks

{markdown_table([
    ('Final row count', metrics['final_rows']),
    ('Expected row count', EXPECTED_ML_ROWS),
    ('Unique identifiers', metrics['unique_identifiers']),
    ('Duplicate identifiers', metrics['duplicate_identifiers']),
    ('Unmatched ML identifiers', metrics['unmatched_ml_identifiers']),
    ('Duplicate identifiers in organic-genome', metrics['duplicate_organic_identifiers']),
    ('Missing identifier', metrics['missing']['identifier']),
    ('Missing canonical SMILES', metrics['missing']['smiles_canonical']),
    ('Missing generation', metrics['missing']['generation']),
    ('Missing HOMO', metrics['missing']['HOMO']),
    ('Missing LUMO', metrics['missing']['LUMO']),
    ('HOMO numeric values', metrics['numeric']['HOMO']),
    ('LUMO numeric values', metrics['numeric']['LUMO']),
    ('RDKit SMILES parse failures', metrics['invalid_smiles']),
    ('Duplicate canonical SMILES', metrics['duplicate_smiles']),
    ('Rows where LUMO <= HOMO', metrics['nonpositive_gap']),
    ('Fingerprint feature columns', len(fingerprint_columns)),
])}

## Energy summary (eV)

| Property | Min | Max | Mean | Standard deviation |
| --- | ---: | ---: | ---: | ---: |
{stat_lines}

## Counts by generation

| Generation | Count |
| --- | ---: |
{generation_lines}

## Reproduction

From the repository root, run:

```bash
uv run --with rdkit python scripts/build_database.py
```

The script reads only from `data/raw/`, writes the derived CSV to `data/processed/`, and regenerates this report. It used RDKit `{metrics['rdkit_version']}` for this validation. Raw-input SHA-256 values are recorded for provenance and mismatches warn by default; use `--strict-input-hashes` to enforce the frozen reference hashes. Structural and dataset sanity checks remain blocking.
"""


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as temporary:
        temporary.write(content)
        temporary_name = temporary.name
    os.replace(temporary_name, path)


def csv_text(rows: list[dict[str, Any]], columns: list[str]) -> str:
    from io import StringIO

    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--organic-genome", type=Path, default=DEFAULT_ORGANIC_GENOME)
    parser.add_argument("--ml-dataset", type=Path, default=DEFAULT_ML_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--strict-input-hashes",
        action="store_true",
        help="Fail if raw input SHA-256 values differ from the recorded frozen references.",
    )
    args = parser.parse_args()
    configure_logging()

    organic_sha256 = validate_raw_hash(
        args.organic_genome, EXPECTED_ORGANIC_GENOME_SHA256, "organic-genome",
        strict=args.strict_input_hashes,
    )
    ml_sha256 = validate_raw_hash(
        args.ml_dataset, EXPECTED_ML_DATASET_SHA256, "ML dataset",
        strict=args.strict_input_hashes,
    )
    organic_rows, organic_columns = read_csv(args.organic_genome)
    ml_rows, ml_columns = read_csv(args.ml_dataset)
    logging.info("RDKit version: %s", rdBase.rdkitVersion)
    log_schema("organic-genome", organic_rows, organic_columns)
    log_schema("ML dataset", ml_rows, ml_columns)

    identifier_column = resolve_column(ml_columns, "identifier", ("identifier", "id"))
    organic_identifier_column = resolve_column(organic_columns, "identifier", ("identifier", "id"))
    smiles_column = resolve_column(organic_columns, "canonical SMILES", ("smiles_canonical", "canonical_smiles"))
    generation_column = resolve_column(organic_columns, "generation", ("generation",))
    homo_column = resolve_column(ml_columns, "HOMO", ("HOMO", "homo"))
    lumo_column = resolve_column(ml_columns, "LUMO", ("LUMO", "lumo"))
    fingerprint_columns = [
        column for column in ml_columns if column not in {identifier_column, homo_column, lumo_column}
    ]
    if len(fingerprint_columns) != REQUIRED_FINGERPRINT_COUNT:
        raise ValueError(
            f"Expected {REQUIRED_FINGERPRINT_COUNT} ML fingerprint columns, found "
            f"{len(fingerprint_columns)}: {fingerprint_columns}"
        )
    logging.info("Resolved join key: ML.%s = organic-genome.%s", identifier_column, organic_identifier_column)
    logging.info("Resolved fingerprint columns (%d): %s", len(fingerprint_columns), ", ".join(fingerprint_columns))

    if len(ml_rows) != EXPECTED_ML_ROWS:
        raise ValueError(f"ML dataset has {len(ml_rows)} rows; expected {EXPECTED_ML_ROWS}")
    ml_identifiers = [row[identifier_column] for row in ml_rows]
    organic_identifiers = [row[organic_identifier_column] for row in organic_rows]
    duplicate_ml_identifiers = len(ml_identifiers) - len(set(ml_identifiers))
    duplicate_organic_identifiers = len(organic_identifiers) - len(set(organic_identifiers))
    if duplicate_ml_identifiers:
        raise ValueError(f"ML dataset has {duplicate_ml_identifiers} duplicate identifiers")
    if duplicate_organic_identifiers:
        raise ValueError(f"organic-genome has {duplicate_organic_identifiers} duplicate identifiers")
    organic_by_identifier = {row[organic_identifier_column]: row for row in organic_rows}
    unmatched = [identifier for identifier in ml_identifiers if identifier not in organic_by_identifier]
    if unmatched:
        raise ValueError(f"{len(unmatched)} ML identifiers have no organic-genome match; examples: {unmatched[:10]}")

    output_columns = [
        "identifier", "smiles_canonical", "generation", "HOMO", "LUMO", "gap", *fingerprint_columns
    ]
    output_rows: list[dict[str, Any]] = []
    missing = Counter()
    invalid_smiles: list[str] = []
    for ml_row in ml_rows:
        identifier = ml_row[identifier_column]
        organic_row = organic_by_identifier[identifier]
        values = {
            "identifier": identifier,
            "smiles_canonical": organic_row[smiles_column],
            "generation": organic_row[generation_column],
            "HOMO": ml_row[homo_column],
            "LUMO": ml_row[lumo_column],
        }
        for field, value in values.items():
            if not value.strip():
                missing[field] += 1
        homo = numeric(values["HOMO"], "HOMO", identifier)
        lumo = numeric(values["LUMO"], "LUMO", identifier)
        if Chem.MolFromSmiles(values["smiles_canonical"]) is None:
            invalid_smiles.append(identifier)
        gap = lumo - homo
        output_rows.append({
            **values,
            # Write a stable decimal representation rather than a binary-float artifact.
            "gap": format(gap, ".12g"),
            **{column: ml_row[column] for column in fingerprint_columns},
        })

    if missing:
        raise ValueError(f"Missing required values after merge: {dict(missing)}")
    if invalid_smiles:
        raise ValueError(f"RDKit could not parse {len(invalid_smiles)} SMILES; examples: {invalid_smiles[:10]}")
    if len(output_rows) != EXPECTED_ML_ROWS:
        raise ValueError(f"Final row count is {len(output_rows)}; expected {EXPECTED_ML_ROWS}")

    smiles_counts = Counter(row["smiles_canonical"] for row in output_rows)
    duplicate_smiles = sum(count - 1 for count in smiles_counts.values() if count > 1)
    energies = {
        "HOMO": [float(row["HOMO"]) for row in output_rows],
        "LUMO": [float(row["LUMO"]) for row in output_rows],
        "gap": [float(row["gap"]) for row in output_rows],
    }
    statistics_by_energy = {
        name: {
            "min": min(values),
            "max": max(values),
            "mean": statistics.mean(values),
            "std": statistics.stdev(values),
        }
        for name, values in energies.items()
    }
    generation_counts = Counter(row["generation"] for row in output_rows)
    metrics = {
        "organic_rows": len(organic_rows),
        "ml_rows": len(ml_rows),
        "organic_sha256": organic_sha256,
        "ml_sha256": ml_sha256,
        "rdkit_version": rdBase.rdkitVersion,
        "final_rows": len(output_rows),
        "unique_identifiers": len(set(row["identifier"] for row in output_rows)),
        "duplicate_identifiers": duplicate_ml_identifiers,
        "unmatched_ml_identifiers": len(unmatched),
        "duplicate_organic_identifiers": duplicate_organic_identifiers,
        "missing": {field: missing[field] for field in ("identifier", "smiles_canonical", "generation", "HOMO", "LUMO")},
        "numeric": {"HOMO": len(energies["HOMO"]), "LUMO": len(energies["LUMO"])},
        "invalid_smiles": len(invalid_smiles),
        "duplicate_smiles": duplicate_smiles,
        "nonpositive_gap": sum(gap <= 0 for gap in energies["gap"]),
        "statistics": statistics_by_energy,
        "generation_counts": dict(sorted(generation_counts.items(), key=lambda item: float(item[0]))),
    }
    logging.info("Validation metrics: %s", metrics)

    report = build_report(
        organic_columns=organic_columns,
        ml_columns=ml_columns,
        identifier_column=identifier_column,
        smiles_column=smiles_column,
        generation_column=generation_column,
        homo_column=homo_column,
        lumo_column=lumo_column,
        fingerprint_columns=fingerprint_columns,
        metrics=metrics,
    )
    atomic_write(args.output, csv_text(output_rows, output_columns))
    atomic_write(args.report, report)
    logging.info("Wrote %s", args.output)
    logging.info("Wrote %s", args.report)


if __name__ == "__main__":
    main()
