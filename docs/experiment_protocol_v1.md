# Experimental protocol v1: fixed holdout split

## Fixed split

The v1 experimental split is made from the 3,239 identifiers in `data/processed/uris_molecules_v1.csv` using the explicit random seed `20260907`. The deterministic 80/20 allocation has 2,591 pool identifiers and 648 test identifiers:

- `data/splits/pool_ids_v1.csv`
- `data/splits/test_ids_v1.csv`

Each file contains only the `identifier` column. Regenerate and validate both files from the repository root with:

```bash
python scripts/make_split.py
python -m unittest tests/test_split.py
```

The split generator verifies that the files are disjoint, contain every one of the 3,239 known identifiers exactly once, contain no unknown identifier, and reproduce exactly when rerun with the same seed.

## Holdout rule

The test set is fixed and is never used for acquisition or training. All initial labels and every later active-learning acquisition must come only from the pool.

Random sampling and uncertainty-guided GPR must use this same fixed test set and matched initial labelled sets. This makes their results directly comparable. No modeling, acquisition procedure, label budget, batch size, or hyperparameter policy is defined by this protocol version.
