# Database validation: URIS molecules v1

## Result

The derived database passed all critical integrity checks and contains the exact 3,239 records from the ML input dataset.

## Source schema and join

- `data/raw/01-organic-genome.csv`: 40620 rows; columns: `identifier, smiles_canonical, generation`.
- `data/raw/13-machine-learning-input-dataframe.csv`: 3239 rows; columns: `identifier, ringcount, linkage_p, six_ring_p, primaryamine, linker_length, linker_position, hetero_nitrogen, fluorination, furan, pyrrole, sidechain_on_linker, sidechain_on_backbone, HOMO, LUMO`.
- Raw-file SHA-256: organic-genome = `8d8217346b7895fa1e606725c8b3921490241f461c4d33f352e8a62c55c50230`; ML dataset = `2e833fdc0213cf239cab49ee2a4c0e185f090e9e1a40b15d7f3f6195e9ec87fd`.
- Join key: `identifier`. It is present in both inputs and is unique in the ML input.
- Resolved fields: canonical SMILES = `smiles_canonical`; generation = `generation`; HOMO = `HOMO`; LUMO = `LUMO`.
- Fingerprint features (12): `ringcount, linkage_p, six_ring_p, primaryamine, linker_length, linker_position, hetero_nitrogen, fluorination, furan, pyrrole, sidechain_on_linker, sidechain_on_backbone`.

## Integrity checks

| Check | Result |
| --- | ---: |
| Final row count | 3239 |
| Expected row count | 3239 |
| Unique identifiers | 3239 |
| Duplicate identifiers | 0 |
| Unmatched ML identifiers | 0 |
| Duplicate identifiers in organic-genome | 0 |
| Missing identifier | 0 |
| Missing canonical SMILES | 0 |
| Missing generation | 0 |
| Missing HOMO | 0 |
| Missing LUMO | 0 |
| HOMO numeric values | 3239 |
| LUMO numeric values | 3239 |
| RDKit SMILES parse failures | 0 |
| Duplicate canonical SMILES | 0 |
| Rows where LUMO <= HOMO | 0 |
| Fingerprint feature columns | 12 |

## Energy summary (eV)

| Property | Min | Max | Mean | Standard deviation |
| --- | ---: | ---: | ---: | ---: |
| HOMO | -18.448800 | -9.276910 | -12.269432 | 1.500618 |
| LUMO | -13.311300 | -5.578000 | -7.549799 | 1.158217 |
| gap | 2.302000 | 6.829000 | 4.719633 | 0.706287 |

## Counts by generation

| Generation | Count |
| --- | ---: |
| 0.0 | 1 |
| 1.0 | 15 |
| 2.0 | 236 |
| 3.0 | 2987 |

## Reproduction

From the repository root, run:

```bash
uv run --with rdkit python scripts/build_database.py
```

The script reads only from `data/raw/`, writes the derived CSV to `data/processed/`, and regenerates this report. Raw-input SHA-256 values are recorded for provenance; mismatches warn by default. Use `--strict-input-hashes` when reproducing a deliberately frozen build. Structural, row-count, join, and data sanity checks remain blocking.
