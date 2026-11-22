# WNN Alfa Connectome — winning solution: reproduction guide

Final submission: `packages/submission_RT125v6_ct7xf_r13tworoutes_soup3_fastkv6_int8.zip` (md5 `89dbc5fc29e824127ec42cf7803e0b42`).
Technical report: [`REPORT.md`](../REPORT.md).

## 1. What is in this repository

| Path | Content |
|---|---|
| `packages/` | The exact submitted zip (`solution.py`, `weights.npz` with every network, C kernels `mgu16x.c` / `wlob5_c.c`, prebuilt `.so`) and the other packages selected for the final. |
| `repro/` | **Reproduction pipeline**: single entry point `train.sh`, Dockerfile, pinned `requirements.txt`, stage scripts. |
| `cx/` | Training code used during the competition: data conversion, mask model, minGRU trainer (`train.py`, `common.py`), WorldLOB trainers and models (`agy_exp/train_wlob4.py`, `train_wlob5.py`, `train_wlob5_spec.py`, `models_v4.py`, `models_v5.py`), mirror augmentation (`mirror.py`), soups, packers, C kernels, evaluation; logs of the original runs in `cx/logs`, `cx/agy_exp/logs`. |
| `r1_machine/`, `other_session_shm/`, `claude_tools/` | Scripts and original logs from the other training machines (teacher builders, Gen-7 recipes, package builders). |
| `checkpoints/` | Full-precision checkpoints of the networks of the final packages and of their bases (for reference / inspection). |
| `cx/LIBRO_NERO.md`, `cx/PLAN.md` | Lab notebook (Italian): every experiment, including negative results, with numbers. |

## 2. Environment

- Hardware used in the competition: Vast.ai instances with RTX 4090 24 GB (2–3 trainings per GPU), plus RTX 3090 for some runs.
- Reproduction run: 1 machine, 4× RTX 4090, 48 CPU cores, 252 GB RAM, 400 GB disk, `/dev/shm` ≥ 64 GB.
- Software: Python 3.12, torch 2.14.0+cu130, numpy 2.5.3, scikit-learn 1.9.1 — full pinned list in `repro/requirements.txt` (from `pip freeze` of the training machines).

```bash
docker build -t wnn-train -f repro/Dockerfile .
docker run --gpus all --shm-size=96g -v /path/to/large/disk:/workspace wnn-train      # runs repro/train.sh
```
Without Docker (any machine with the image `vastai/pytorch:cuda-13.0.3-auto` or equivalent):
```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r repro/requirements.txt
cp -r . /workspace/repo && bash /workspace/repo/repro/train.sh
```
The code uses absolute paths under `/workspace` (as on the training machines), which is why the repository must sit at `/workspace/repo`; `train.sh` links `cx/` to `/workspace/cx`.

## 3. Training pipeline (one command)

`bash repro/train.sh` runs everything from the raw parquet files to the submission zip; `bash repro/train.sh N` resumes at stage N. Finished jobs are skipped on restart.

| Stage | What | Script | Time on 4× RTX 4090 |
|---|---|---|---|
| 0 | Download data; parquet → memmaps; tick unit / regime per sequence; causal mask model (row weights for train); decode tables; **SHA256 check against the arrays used in the competition** | `cx/convert.py`, `repro/make_units.py`, `cx/maskmodel.py`, `cx/repro/recover_tables.py`, `cx/repro/build_mirror_tabs.sh`, `repro/check_hashes.py` | ~30 min |
| 1 | 17 label-only teacher members (WorldLOB4 ×5, WorldLOB5 RG-LRU ×6, WorldLOB5 GLA ×6: production + cross-fit twins) | `repro/jobs_stage1.py` | 3 h 40 min |
| 2 | Teachers CT2 / CT4 / CT6 (+ cross-fitted valid versions), competition formulas and weights | `repro/build_teachers.py` | 20 min |
| 3–5 | Base students, side-A minGRU pair, Gen-2 train-only soups + SPEC_PROD and CT7XF teachers, r3 train-route specialists, Gen-7 F step + regime specialists, 2/3-seed soups (137 jobs) | `repro/jobs_students.py` + `repro/jobs_ct7.py` | 6 h 10 min |
| 6 | Package: int8 block quantisation, C-kernel self-test (VNNI / AVX2 / gcc fallback), per-state rule fit | `repro/pack_rt125.py` | ~15 min |
| 7 | Official-metric evaluation of the rebuilt package next to the shipped one | `repro/eval_package.py` | ~5 min |

**Total: about 11 hours on 4× RTX 4090** (run of 2026-11-19/20; all logs in `repro/results/logs/`).

Key hyper-parameters are command-line arguments of the trainers (`--lr --bs --chunk --epochs --hid --layers --cell --kd --kdreg --wd --odrop --ema --seed …`).
**Every training command in stages 3–5 is rebuilt verbatim from the `Namespace(...)` line printed at the top of the original competition log of that run** (`repro/ns2cmd.py`), so the hyper-parameters are exactly those of the shipped models; only file locations are remapped.

## 4. Seeds and determinism

- Every run has a fixed seed (`--seed`, visible in the run names: `_s96`, `_s197`, `_s300`); data order, mirror augmentation and dropout derive from it; data splits use `RandomState(0)`; the per-state rule uses `StratifiedKFold(random_state=5)`.
- Stage 0 is bit-exact: the regenerated `train_x`, `valid_x`, targets, mask, tick units **and the mask-model output `train_pm` (a GPU training)** have the same SHA256 as the files used in the competition (fingerprints in `cx/handoff/literature_nov09/remote_setup/dataset_equivalence.json`).
- GPU training is not guaranteed bit-identical across GPU models / drivers (cuDNN autotuning, atomics in scatter-add backward, bf16 autocast); on the same hardware and software stack the runs are repeatable up to these effects.

## 5. Inference

`packages/submission_RT125v6_….zip` is the file that was submitted: unzip it and use `solution.py` as in the starter kit. `weights.npz` contains all networks (int8 blocks + fp16 scales) and constants; the C kernels are compiled automatically with gcc if the shipped `.so` fails its self-test.

## 6. Result of the reproduction run

| Check | Result |
|---|---|
| Data arrays from raw parquet (`train_x`, `valid_x`, targets, mask, tick units, r3 cluster labels) | SHA256 identical to the competition files |
| Mask-model output `train_pm` (GPU training) | SHA256 identical |
| Label-only teacher members (stage 1) | 16 of 17 have an archived log: 14 give the same validation scores to every printed digit, the other two (`WL4P_s197`, `WL5GV1_s96`) differ by at most 1e-5; WL5GP_s96 / WL5GP_s197 weights **bit-identical** to the archived checkpoints (104/104 tensors) |
| Spread-estimate weights, regime classifier, per-state rule | identical / identical / equal up to 1e-9 |
| Gen-7 teacher CT7XF, V2 (honest, cross-fitted) | 0.71778 (original 0.71656) |
| **Rebuilt package `repro/results/submission_RT125v6_repro.zip`, V2 official metric** | **0.71914** (r0 .84341, r1 .79463, r2 .75800, r3 .49092) |
| Shipped package, same evaluation | 0.72016 (r0 .84558, r1 .79412, r2 .75848, r3 .49209) |

V2 is in-sample for the production networks (they train on all of valid, as in the competition): it is a like-for-like comparison of the two packages, not an estimate of the test score. The −0.0010 gap likely comes from the differences below.

## 7. Differences between the reproduction and the original chain (honest list)

1. **Oldest teacher generation not rebuilt.** The original teacher chain started from minGRU / TCN / LRU ensembles (MQ*, CT) and WorldLOB2/3 members whose checkpoints and some recipes were not archived. In the reproduction the CT2 level is the WorldLOB4 member ensemble; CT4 and CT6 then use the original formulas and weights. CT3F (used only by one F step) is replaced by CT4F.
2. **Gen-7 teacher CT7XF is rebuilt with the original builder** (`other_session_shm/agy_day/build_gen7_teachers.py`, wrapped by `repro/build_ct7xf.py`, blending code unchanged): 16 train-only Gen-2 soups, the intermediate SPEC_PROD teacher with its 6 out-of-fold nets, cross-fitted r3 nets (`repro/jobs_ct7.py`). Uncertain points: the train side of CT7XF is taken to be CT6 (no builder of `train_tchCT7XF.npy` was archived; the builder links the analogous files to CT6); the second fold of the cross-fitted r3 nets is the first-fold command with `--addvalid v2`; 7 soup families had no archived log and are rebuilt from their launcher scripts.
3. **Decode tables** (quantile maps / un-mixing matrices of the anonymised features) were derived by a long exploratory analysis (`cx/qt*/`). They are recovered **bit-exactly** from the submitted package (`cx/repro/recover_tables.py`, verified by re-packing); the minGRU volume table is recovered to float32 precision; the mirror-augmentation tables are rebuilt from the data with the original script (`cx/qt5/mk_mirror_tabs.py`), reproducing the original table sizes.
4. Seed counts of a few soups follow what was actually shipped (some "soup3" are 2-seed averages: see `other_session_shm/agy_day/logs/prod2b_main_v2.status`).
