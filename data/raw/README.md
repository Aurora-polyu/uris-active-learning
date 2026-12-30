# Raw Data Sources

The two upstream CSV files are not redistributed directly in `data/raw/`. Instead, they are pinned via the read-only git submodule at `external/inverse-design-2d-perovskites/` (commit `18aff85574e4c1f5ff065f699f8e8fb92a6e7c60`).

To rebuild `data/processed/uris_molecules_v1.csv` from raw inputs:

```bash
git submodule update --init --recursive
cp external/inverse-design-2d-perovskites/02-metadata/06-csv-files/01-organic-genome.csv data/raw/
cp external/inverse-design-2d-perovskites/02-metadata/06-csv-files/13-machine-learning-input-dataframe.csv data/raw/
python scripts/build_database.py --strict-input-hashes
```

Expected SHA-256 checksums:

- `01-organic-genome.csv`: `8d8217346b7895fa1e606725c8b3921490241f461c4d33f352e8a62c55c50230`
- `13-machine-learning-input-dataframe.csv`: `2e833fdc0213cf239cab49ee2a4c0e185f090e9e1a40b15d7f3f6195e9ec87fd`
