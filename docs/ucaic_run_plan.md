# UCAIC run plan — replicated active-learning experiment

**Completed on 2026-11-15.** Across 10 paired repetitions on the fixed 648-molecule test set, AL had lower mean RMSE for both targets at 128, 192, and 256 labels. At 256 labels, mean HOMO RMSE was 0.228 eV for AL and 0.245 eV for random (7.1% lower with AL). Mean LUMO RMSE was 0.230 and 0.244 eV, respectively (5.9% lower with AL).

[Summary](../outputs/al_rep_summary/20261115T111846Z/summary.csv) · [Per-repetition results](../outputs/al_rep_summary/20261115T111846Z/per_rep.csv) · [HOMO learning curve](../outputs/al_rep_summary/20261115T111846Z/homo_rmse.svg) · [LUMO learning curve](../outputs/al_rep_summary/20261115T111846Z/lumo_rmse.svg)

Repetition 9 has two random-run folders. Job 262348 completed AL and saved random results at 64 and 128 labels before the HOMO warm start failed at 192. PBS then canceled dependent summary job 262350. The archive preserves the [partial run](../outputs/al_rep/20261115T071741Z_rep9_random/) and the [completed retry](../outputs/al_rep/20261115T081743Z_rep9_random/) from job 262354. The retry reused the finite optimizer value when match decay rounded to 1.0 at the 192- and 256-label HOMO warm starts. The final summary uses the completed retry and skips the partial run.

## 1. Decisions

- Run order: first rerun AL-v1 unchanged on UCAIC as a port check, then the replicated experiment.
- Repetitions: **10**. Each repetition has its own 64-molecule initial set; AL and random start from the same set.
- Label budgets: 64 / 128 / 192 / 256, batch size 64 (same as AL-v1).
- Device: CPU only, as in AL-v1.
- Project stage: explore.

## 2. UCAIC facts

Taken from the UCAIC guides kept locally in the shared folder `../../../ucaic/guides/`. Confirm on the cluster before relying on them.

- Login host: `ubdaplatform.polyu.edu.hk`, SSH and SFTP on port 22, with NetID and NetPassword. Off campus, connect the Research VPN first.
- Scheduler: Torque/PBS. Submit with `qsub job.pbs`, check with `qstat -na`. Resources are requested as `#PBS -l nodes=1:ppn=N`.
- Python: `module load anaconda3-2020.02`, then a personal conda environment.
- Home directory: `/ubda/home/<NetID>`, 200 GB quota.
- Limits: 6 jobs per queue, 104 cores, 7 days walltime.
- CPU queue: `q2s01`, 25 nodes × 26 cores. Other queues: `q4s01` (3 × 64 cores), `qgpu01` (GPU nodes), `qmic01` (2 × 68 cores).

## 3. One-time setup

1. Complete the UCAIC service subscription in URFMS.
2. Log in by SSH and record the output of:
   - `module avail` — which Anaconda versions exist
   - `ldd --version` — the glibc version, which decides whether the pinned pip wheels install
   - `curl -sI https://pypi.org | head -1` — whether the login node reaches the internet
   - `qstat -q` — queue names and limits as actually configured
3. Put the repository on the cluster as a real git checkout (`scripts/run_al_v1.py` calls git during preflight): `git clone` if the node has internet, otherwise `git bundle` locally and copy the bundle over.
4. Build the environment, following `docs/flowmo_windows_compatibility.md`:
   - `module load anaconda3-2020.02`
   - `conda create -n flowmo python=3.11`, activate it
   - `pip install -r requirements-flowmo.txt`
   - clone FlowMO into `vendor/FlowMO`, check out `924a4a2ed87a0aaef713131d8f003f8658e7798e`, apply `patches/flowmo-gpflow-compatibility.patch`
5. Run `python scripts/flowmo_compat_smoke.py`.

Risk: if the cluster's glibc is old, some pinned wheels (for example `scipy==1.17.1`) may not install. Any relaxed pin is a deviation from the lock and must be written down here.

Recorded deviations (setup done 2026-11-14; cluster glibc is 2.17):
- Packages: install `requirements-flowmo-ucaic.txt` instead of `requirements-flowmo.txt`. It relaxes six pins that have no glibc 2.17 wheel: dm-tree 0.1.10 → 0.1.9, h5py 3.16.0 → 3.14.0, optree 0.20.0 → 0.16.0, pillow 12.3.0 → 12.2.0, rdkit 2024.3.6 → 2024.3.2, scipy 1.17.1 → 1.16.3.
- Module: `anaconda3-2022.05` instead of `anaconda3-2020.02`, with `conda create -n flowmo python=3.11.9 git`. The env's git is needed because the system git (1.8.3) is too old for `git -C`.

## 4. Port check — AL-v1 unchanged

- One PBS job on `q2s01`, `nodes=1:ppn=26`, walltime 12 h, `OMP_NUM_THREADS=$PBS_NUM_PPN`, running `python scripts/run_al_v1.py` in development mode. The script is not modified.
- Compare the new `learning_curves.csv` and `selections.csv` with the committed run in `outputs/al_v1/20261005T053505Z_53982945f87e/`.
- Pass: the 64-label rows agree closely and the AL selections are the same or nearly the same. Small numeric differences between Windows and Linux are expected.
- If the selections clearly diverge, stop and investigate before section 5.
- The per-round timings from this job set the walltime for section 5. Reference: on the Windows CPU the AL trajectory took 2.1 h and the random trajectory 1.5 h.

## 5. Replicated experiment

### Script

A new script (working name `scripts/run_al_rep.py`) that runs one trajectory per call:

```
python scripts/run_al_rep.py --rep 3 --strategy AL
```

- Existing pilot and AL-v1 scripts are not changed.
- It reuses `fit_target_gpr` and `predict_gpr` from `scripts/flowmo_gpr.py`, so the model, optimizer, warm start and target standardization are identical to AL-v1.
- It follows `docs/AL_v1_protocol.md` sections 4–7: acquisition score `sqrt(σ_H² + σ_L²)` in eV from `predict_f`, top 64 at once, ties to the smaller molecule ID; RMSE, MAE and 95% coverage (from `predict_y`) on the fixed 648-molecule test set.
- Seeds for repetition `r` = 1…10, NumPy PCG64 with the same recipe as AL-v1:
  - initial set: `2026111400 + r`
  - random order: `2026111450 + r`
- Each run writes to a new folder `outputs/al_rep/<UTC timestamp>_rep<r>_<strategy>/` containing `settings.json` (seeds, budgets, strategy), `selections.csv`, `metrics.csv` and `run.log`.
- It prints a progress line per stage: stage, done/total, elapsed, ETA.

### Jobs

- Repetition 1 used separate jobs for AL and random. Repetitions 2–10 each use `jobs/al_rep_pair.pbs` to run AL followed by random in a single 16-core allocation with 24 h walltime. Each strategy still writes to its own run folder.
- Six jobs × 16 cores = 96 cores, inside the 6-job and 104-core limits, so jobs go in waves of six.
- Measured repetition 1 times on 16 cores were about 102 minutes for AL and 80 minutes for random.

### Summary

A second new script (working name `scripts/summarize_al_rep.py`) reads every `metrics.csv` under `outputs/al_rep/` and writes, to a new timestamped folder, the mean and standard deviation per strategy and budget plus the learning curves with spread bands.

## 6. Bringing results back

Copy `outputs/al_rep/` and the port-check run folder back, commit them, and update the status table in `README.md`.

## 7. Checks

- Setup: the smoke test prints finite kernel and GPR values.
- Port check: the comparison in section 4.
- Before the full submission: run `--rep 1 --strategy random` alone; the four output files exist and the 64-label HOMO RMSE is in the 0.3–0.4 eV range seen in AL-v1. Then confirm AL and random for repetition 1 have identical 64-label rows.
- At the end: 20 run folders, each with 4 budget rows; the summary has 8 rows (2 strategies × 4 budgets) with n = 10.

## 8. Open items

- Whether to write a protocol document for the replicated run, like `docs/AL_v1_protocol.md`.
- Whether to add statistical tests on the AL-vs-random difference.
- Whether to try `qgpu01` later as a speed-up.
