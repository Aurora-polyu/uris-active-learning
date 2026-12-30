# HPC run plan — replicated active-learning experiment

**Completed on 2026-11-15.** Across 10 paired repetitions on the fixed 648-molecule test set, AL had lower mean RMSE for both targets at 128, 192, and 256 labels. At 256 labels, mean HOMO RMSE was 0.228 eV for AL and 0.245 eV for random (7.1% lower with AL). Mean LUMO RMSE was 0.230 and 0.244 eV, respectively (5.9% lower with AL).

[Summary](../outputs/al_rep_summary/20261115T111846Z/summary.csv) · [Per-repetition results](../outputs/al_rep_summary/20261115T111846Z/per_rep.csv) · [HOMO learning curve](../outputs/al_rep_summary/20261115T111846Z/homo_rmse.svg) · [LUMO learning curve](../outputs/al_rep_summary/20261115T111846Z/lumo_rmse.svg)

Note on repetition 9 (`random`): the first attempt failed during the 192-label HOMO warm start when `match_decay` rounded to `1.0`. The completed retry in [outputs/al_rep/20261115T081743Z_rep9_random/](../outputs/al_rep/20261115T081743Z_rep9_random/) used `--recover-match-decay` to reuse the finite optimizer value at the 192- and 256-label HOMO warm starts.

## 1. Decisions

- Run order: first rerun AL-v1 unchanged on the cluster as a port check, then run the replicated experiment.
- Repetitions: **10**. Each repetition has its own 64-molecule initial set; AL and random start from the same set.
- Label budgets: 64 / 128 / 192 / 256, batch size 64 (same as AL-v1).
- Device: CPU only, as in AL-v1.

## 2. Cluster environment

Runs were executed on a Torque/PBS CPU cluster (`qsub job.pbs`, `#PBS -l nodes=1:ppn=N`) with CentOS/RHEL 7 (glibc 2.17) and an Anaconda module (`anaconda3-2022.05`).

## 3. One-time setup

1. Check available Anaconda modules, `ldd --version` (glibc version), and queue limits (`qstat -q`).
2. Put the repository on the cluster as a real git checkout (`scripts/run_al_v1.py` calls git during preflight).
3. Build the environment, following `docs/flowmo_windows_compatibility.md`:
   - `module load anaconda3-2022.05`
   - `conda create -n flowmo python=3.11.9 git`, activate it
   - `pip install -r requirements-flowmo-ucaic.txt`
   - clone FlowMO into `vendor/FlowMO`, check out `924a4a2ed87a0aaef713131d8f003f8658e7798e`, apply `patches/flowmo-gpflow-compatibility.patch`
4. Run `python scripts/flowmo_compat_smoke.py`.

Recorded environment deviations from `requirements-flowmo.txt` (setup done 2026-11-14; cluster glibc is 2.17):
- Packages: `requirements-flowmo-ucaic.txt` relaxes six pins that have no glibc 2.17 wheel: `dm-tree` 0.1.10 → 0.1.9, `h5py` 3.16.0 → 3.14.0, `optree` 0.20.0 → 0.16.0, `pillow` 12.3.0 → 12.2.0, `rdkit` 2024.3.6 → 2024.3.2, `scipy` 1.17.1 → 1.16.3.
- Conda `git` is installed in the environment because the system git (1.8.3) is too old for `git -C`.

## 4. Port check — AL-v1 unchanged

- One PBS job (`jobs/port_check_al_v1.pbs`), `nodes=1:ppn=26`, walltime 12 h, `OMP_NUM_THREADS=$PBS_NUM_PPN`, running `python scripts/run_al_v1.py` in development mode.
- Compare the new `learning_curves.csv` and `selections.csv` with the committed run in `outputs/al_v1/20261005T053505Z_53982945f87e/`.
- Result: reproduced the original AL-v1 selections and final RMSE to four decimal places (`outputs/al_v1/20261114T090849Z_cc305f163ad5/metrics.csv`).

## 5. Replicated experiment

### Script

`scripts/run_al_rep.py` runs one trajectory per call:

```bash
python scripts/run_al_rep.py --rep 3 --strategy AL
```

- Existing pilot and AL-v1 scripts are not changed.
- Reuses `fit_target_gpr` and `predict_gpr` from `scripts/flowmo_gpr.py`, so the model, optimizer, warm start, and target standardization are identical to AL-v1.
- Follows `docs/AL_v1_protocol.md` sections 4–7: acquisition score `sqrt(σ_H² + σ_L²)` in eV from `predict_f`, top 64 at once, ties broken by smaller numeric molecule ID; RMSE, MAE, and 95% coverage (from `predict_y`) on the fixed 648-molecule test set.
- Seeds for repetition `r` = 1…10, NumPy PCG64 with the same recipe as AL-v1:
  - initial set: `2026111400 + r`
  - random order: `2026111450 + r`
- Each run writes to `outputs/al_rep/<UTC timestamp>_rep<r>_<strategy>/` containing `settings.json`, `selections.csv`, `metrics.csv`, `predictions.csv`, and `run.log`.

### Jobs

- Repetition 1 used separate jobs (`jobs/al_rep.pbs`) for AL and random. Repetitions 2–10 each used `jobs/al_rep_pair.pbs` to run AL followed by random in a single 16-core allocation with 24 h walltime.
- Measured repetition 1 times on 16 cores were about 102 minutes for AL and 80 minutes for random.

### Summary

`scripts/summarize_al_rep.py` reads every completed `metrics.csv` under `outputs/al_rep/` and writes, to a timestamped folder, the mean and standard deviation per strategy and budget plus learning curves with spread bands.

## 6. Checks

- Smoke test prints finite kernel and GPR values.
- Port check matches the Windows AL-v1 baseline.
- Final output set contains 20 completed run folders (10 AL + 10 random), each with 4 budget rows; the summary has 8 rows (2 strategies × 4 budgets) with `n = 10`.
