# MorphMamba: Morphology-Guided Convolutional and Selective State Space Modeling for Pavement Crack Segmentation

**Muhammad Awais · research software v0.1.0**

MorphMamba combines a convolutional branch for local crack structure with eight directional selective state-space scans for extended context. Image-derived occupancy, axial orientation, curvature, apparent width, junction likelihood and reliability condition the network. The same geometry is supervised from augmented training annotations; inference requires only RGB imagery and a checkpoint.

This repository contains the Python/PyTorch model, geometry supervision, resumable training, full-image tiled inference, evaluation, a local Streamlit workbench and numerical regression tests. It was authored from the supplied concise methodology and execution specification. The referenced `morphmamba_research.zip` was not supplied; no unseen reference implementation has been audited.

**Performance status:** full-size numerical backward checks and reduced real-data overfit checks are software evidence. Full 150-epoch benchmark experiments, independent seeds, cross-domain scores and state-of-the-art claims are **NOT RUN**. No validated pavement-assessment checkpoint is bundled. Manuscript publication status and a paper DOI were not provided. The [Zenodo software release](https://zenodo.org/records/25106213) is published as version 0.1.0 with DOI [10.5281/zenodo.25106213](https://doi.org/10.5281/zenodo.25106213).

## Contents

- [Scope](#scope)
- [Architecture and equations](#architecture-and-equations)
- [Windows quickstart](#windows-quickstart)
- [Datasets and audit decisions](#datasets-and-audit-decisions)
- [Training and resume](#training-and-resume)
- [Evaluation and cross-domain experiments](#evaluation-and-cross-domain-experiments)
- [Application](#application)
- [Verification and reproducibility](#verification-and-reproducibility)
- [Results and limitations](#results-and-limitations)
- [Release and citation](#release-and-citation)

## Scope

The intended application is pavement-condition perception for intelligent transportation research. The objectives are to inspect crack masks and geometry, test the morphology-conditioned retention hypothesis, and run reproducible comparisons. Morphology guidance improving accuracy or connectivity is a **hypothesis**, not an established finding from this release. This is not a safety-certified autonomous-driving or vehicle-control system. Apparent width is measured in image pixels; millimeters require camera calibration and a separate measurement model.

## Architecture and equations

![Seven-component model](results/figures/architecture.png)

```mermaid
flowchart LR
  I[RGB image] --> E[1 Hierarchical embedding]
  E --> M[2 Shared morphology]
  E --> C[3 Guided convolution]
  E --> S[4 Selective SSM: eight scans]
  M --> C
  M --> S
  C --> F[5 Feature fusion]
  S --> F
  F --> D[6 Hierarchical decoder]
  E --> D
  M --> D
  D --> R[7 Boundary refinement]
  R --> P[Full-resolution crack logits]
```

| Tensor | Width | Resolution for 512×512 input |
|---|---:|---:|
| Shallow feature | 16 | 512×512 |
| Stem / shared geometry | 32 / 7 | 256×256 |
| Encoder stage 1, one local block | 64 | 128×128 |
| Encoder stage 2, two dual blocks | 128 | 64×64 |
| Encoder stage 3, two dual blocks | 256 | 32×32 |
| Encoder stage 4, two dual blocks | 512 | 16×16 |
| Hierarchical decoder | 128 | matched to skips |
| Stem / shallow decoder | 64 / 32 | 256×256 / 512×512 |
| Refined mask, boundary, skeleton | 1 each | 512×512 |

The morphology channels are `[p,u,v,curvature,width,junction,reliability]`. Orientation uses `(u,v)=(cos(2θ),sin(2θ))`, with θ measured from the positive x axis. Target PCA points are converted from array `(y,x)` to geometric `(x,y)` before eigendecomposition. Seven-pixel neighborhoods, quadratic tangent-normal fits, EDT widths and twice-dilated crossing-number junctions follow the supplied methodology. Endpoints, isolated points, invalid fits and junction regions have explicit geometry validity masks. Morphology is recomputed **after** paired flips/rotations.

Five local supports are 3×3, 1×5, 5×1, diagonal 5×5 and anti-diagonal 5×5. The last two register only five support weights per channel, avoiding inactive off-support parameters. Spatial softmax weights blend the responses. Occupancy-weighted multiscale pooling renormalizes orientation and discounts reliability when orientations conflict.

For each boundary-started independent line, channel `c` and state `n`:

```text
A[c,n] = -exp(clamp(A_log[c,n], -12, 12))
delta[t,c] = clamp(softplus(W_delta(x[t])[c]), 1e-4, 1)
Abar[t,c,n] = exp(delta[t,c] * A[c,n])
Bbar[t,c,n] = expm1(delta[t,c] * A[c,n]) / A[c,n] * B[t,n]
rho[t,k,c] = exp(-eta * softplus(gamma[c]) * mismatch[t,k])
h[t,k,c,n] = rho[t,k,c] * Abar[t,c,n] * h[t-1,k,c,n]
             + Bbar[t,c,n] * x[t,c]
y[t,k,c] = sum_n(C[t,n] * h[t,k,c,n]) + D[c] * x[t,c]
```

Mismatch is the mean of directional disagreement, adjacent axial orientation change, foreground transition and width change, with the occupancy/reliability/junction/curvature factors of methodology Eq. 13. Each term is in `[0,1]`. The first token uses itself as predecessor. `eta=0` recovers the ungated recurrence; zero mismatch gives unit retention. History attenuation preserves current input injection. State parameters are shared across directions. Horizontal, vertical and diagonal lines, including reversals, are packed by exact length without padding and restored by scatter indices.

If forcing is bounded by `M` and transition contraction is uniformly bounded by `amax<1`, then `||h_t||∞ <= amax^t ||h_0||∞ + M(1-amax^t)/(1-amax)`. Here the theoretical bound is `amax=exp(-1e-4*exp(-12))`. This is an exact-arithmetic **hidden-state** bound; it does not establish gradient or whole-network training stability. FP32 can round a theoretical contraction to one and exponential underflow can occur.

The affine prefix composition is associative. This portable implementation uses checkpointed Hillis–Steele scans within token chunks, carries the final state to the next chunk, and batches lines. It is **not a fused work-efficient CUDA kernel**. The reference cost is approximately `O(K N C² + K N C d_state log Lmax + N C k²)` plus decoder/indexing/recomputation. The legacy P620 runs many small reference operations slowly. FLOPs/MACs have not been measured.

## Windows quickstart

The requested local root is `C:\Users\Javed\Desktop\12-12-2026\MorphMamba`. It overrides the attachment's illustrative `Desktop\R1` destination. Keep source, environment, datasets, checkpoints and exports inside this project. Commands are spaces-safe and work from another checkout after setup.

Requirements: Windows, Python **3.12**, Git, internet for initial packages/data, and free space for the environment and archives. The tested workstation has 64 GB RAM and an NVIDIA Quadro P620 with 4 GB VRAM. PyTorch **2.7.1 with CUDA 11.8** retains support for this GPU; use the official [PyTorch version instructions](https://pytorch.org/get-started/previous-versions/) when selecting another build. CPU inference and testing are supported. BF16 is not supported by the P620; FP32 is the baseline.

```powershell
Set-Location -LiteralPath 'C:\Users\Javed\Desktop\12-12-2026\MorphMamba'
powershell -ExecutionPolicy Bypass -File .\scripts\powershell\00_setup.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\powershell\02_verify.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\powershell\05_launch_app.ps1
```

Open the URL printed by the launcher (normally **http://127.0.0.1:8501**, or the next available port). The app binds only to localhost. Initial setup needs internet; inference is offline after packages and a checkpoint are local. `00_setup.ps1 -TorchBuild cpu` uses CPU PyTorch and the direct requirements rather than the CUDA-specific environment lock. The lock is an exact version snapshot, not a hash-verified lock. CPU builds may resolve different transitive versions.

Project layout:

```text
configs/                     model and training settings
morphmamba/                   models, ssm, morphology, data, losses, metrics, inference
app/                         Streamlit workbench
scripts/powershell/           setup, download, verify, train, evaluate, app, Git, Zenodo
scripts/python/               reporting and archive helpers
tests/                        unit, integration, regression, smoke
data/{raw,processed,manifests}/ local images/labels and portable CSV manifests
experiments/  checkpoints/    local real run logs and weights
results/  reports/  logs/     measured artifacts and audit decisions
release/                     software archive, checksums, dependency manifest
inputs/  archive/  cache/     local originals, backups and caches (excluded from Git)
```

## Datasets and audit decisions

Only CRACK500, DeepCrack537 and CFD are included. Archives were downloaded on **2026-12-12 (Asia/Shanghai)**. Raw inputs remain intact. No dataset bytes, labels or sample photos are shipped to GitHub/Zenodo. Acquisition, original repository revisions, archive checksums, pixel distributions, annotation modes, exact splits and all exclusions are persisted under [reports/dataset_cards](reports/dataset_cards).

| Dataset | Audited train / val / test | Preparation and comparability |
|---|---|---|
| CRACK500 | 242 / 49 / 200 | User-specified Kaggle mirror, initially 250/50/200 originals. Quarantine 3 mismatched training pairs and overlapping lower-priority original IDs. Use original images, not supplied prior predictions or crop folders. Modified protocol. |
| DeepCrack537 | 164 / 29 / 237 | Official archive contains 300/237. Initial 30 validation examples drawn from training with seed 42. Conservative filename-parent grouping and split-overlap quarantine retain every official test example but reduce development counts. Modified protocol. |
| CFD | 57 / 14 / 46 | 118 annotated pairs selected from 155 JPEGs. Explicit custom seed-42 58/14/46 split, then exclude reported mismatched pair 042. Labels 2 and 4 are crack; 1 and 3 are background. Custom protocol. |

CFD label semantics and the reported 042 mismatch are described in [Augustauskas & Lipnickas, Sensors 2020, Section 3.1](https://www.mdpi.com/1424-8220/20/9/2557). Label 3 is an enclosed surface region and is not blindly treated as crack. This release's explicit 2+4 foreground policy differs from studies that keep only class 2. Comparisons require the same label/split/scoring protocol.

Sources: [CRACK500 authors' repository](https://github.com/fyangneil/pavement-crack-detection), [user-specified Kaggle mirror](https://www.kaggle.com/datasets/pauldavid22/crack50020220509t090436z001), [DeepCrack archive](https://github.com/yhlleo/DeepCrack/tree/master/dataset), [original CFD](https://github.com/cuilimeng/CrackForest-dataset). CFD source terms allow non-commercial research. General redistribution permission has not been established for these datasets. The project MIT license does not relicense them.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\powershell\01_download_datasets.ps1
.\.venv\Scripts\python.exe -m morphmamba.cli audit --manifest data/manifests/CFD.csv
```

Manifests contain relative image/mask paths, dataset, split, original ID, resolution, image SHA-256, annotation encoding, foreground polarity and optional threshold. Pair dimensions, corrupt files, ambiguous masks, group IDs, exact content and exact dHash collisions are checked. Quarantine priority is test > validation > training. The parent-ID heuristic is deliberately conservative and is not independent camera-provenance verification; exact dHash does not prove absence of all near duplicates. PENDING: manual review of all adjacent-frame/near-duplicate groups.

Splitting occurs before augmentation/cropping. Training preserves pixel scale, pads smaller images, crops a square patch and applies synchronized flips/90-degree rotations. Morphology is regenerated afterward. Validation/test use whole-image overlapping tiles with a Hann window floor to avoid zero coverage. No test-driven threshold selection occurs in deployment scoring. No normalization statistics are fitted on held-out data.

## Training and resume

The full-width, seed-42 workflow can be launched as a supervised background process:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\powershell\08_run_full_benchmark.ps1
```

It runs CFD, DeepCrack537 and CRACK500 in sequence. For each dataset it first runs a 120-epoch, two-example **full-width 512×512** overfit check with an explicit diagnostic configuration, then (only if that check passes) starts the separate 150-epoch full-training-manifest run using the defaults below. A fresh model is used for full-data training. The best validation checkpoint is subsequently evaluated on the held-out test set using its validation-selected threshold. Reduced checkpoints are not reused or relabeled.

Actual running state is saved in `reports/training/full_benchmark_status.json`, and each training directory has batch/epoch `progress.json` plus resumable checkpoints. The local application's **Experiments** page displays this state. Completed test metrics populate `results/tables/full_morphmamba_test_comparison.csv`; pending cells remain empty. Background execution requires the computer to remain on and awake. Training resumes at completed epoch boundaries after a restart. Incomplete evaluation exports are archived before evaluation restarts. The launcher avoids starting a second supervisor when one is already running.

This is a long-running compute workflow. Starting the queue or passing its subset check does not establish completion of full-data training or test-set accuracy.

Defaults: 512×512 patches, widths `[64,128,256,512]`, depths `[1,2,2,2]`, state dimension 16, AdamW `lr=1e-4`, weight decay `1e-4`, 150 epochs, five-epoch warmup/cosine decay, effective batch 8 with microbatch 1, FP32, clip norm 1. Guidance `eta=clip((epoch-20)/30,0,1)` uses one-based completed epoch numbers. Inference uses eta=1.

The joint objective is `seg + .3*morph + .5*boundary + .3*skeleton + .3*topology`. Segmentation terms use BCE plus image-averaged soft Dice; regression uses pooled validity weights; orientation uses reliability-weighted cosine loss; junctions use focal BCE. Ten-iteration soft skeletonization supports clDice, averaged over nonempty ground-truth images. Empty target batches contribute zero topology loss; segmentation still penalizes false positives. Soft clDice does not guarantee exact connectivity.

Reduced software check (two real 64×64 crops, not the benchmark configuration):

```powershell
.\.venv\Scripts\python.exe -m morphmamba.cli train --dataset CFD --manifest data/manifests/CFD.csv --config configs/training/smoke.json --overfit --device cpu --output experiments/CFD/new_smoke_seed42
```

Before a costly full run, a passing overfit report is required with the **same model, patch size and manifest**. A tiny smoke report cannot unlock full-width training. The explicit criterion is final joint loss below 60% of initial and training micro F1 at least 0.8 at threshold 0.5. Review the actual two examples and predictions as well.

```powershell
# Full-width two-example overfit gate; expensive on this workstation:
.\.venv\Scripts\python.exe -m morphmamba.cli train --dataset CFD --manifest data/manifests/CFD.csv --overfit --epochs 120 --device cpu --output checkpoints/CFD/overfit_full_seed42
# Inspect config/data without training:
.\.venv\Scripts\python.exe -m morphmamba.cli train --dataset CFD --manifest data/manifests/CFD.csv --dry-run --output checkpoints/CFD/full_seed42
# Full train after the gate passes:
.\.venv\Scripts\python.exe -m morphmamba.cli train --dataset CFD --manifest data/manifests/CFD.csv --device cpu --output checkpoints/CFD/full_seed42
# Resume with identical configuration:
.\.venv\Scripts\python.exe -m morphmamba.cli train --dataset CFD --manifest data/manifests/CFD.csv --device cpu --output checkpoints/CFD/full_seed42 --resume checkpoints/CFD/full_seed42/latest.pt
```

Checkpoints contain model, optimizer, LR scheduler, AMP scaler, Python/NumPy/Torch/CUDA RNG, epoch, step, sampler generator state, validation threshold, best F1, manifest hash and configuration. Resume is tested at completed **epoch boundaries**. Interrupted partial epochs restart from the last completed epoch; their sampler position is not preserved. Source commit may be `UNCOMMITTED` for development smoke jobs; those runs do not establish committed benchmark provenance. Future runs record the checked-out commit.

All seeds/datasets: `03_train_all.ps1` defaults to seeds 42/123/2026 and requires matching full-width gates. `-OverfitOnly` runs the full-width subset checks first. OOM errors fail visibly without silently changing model width or experiment scale. Reduce microbatch via a declared config or choose CPU. AMP is opt-in; P620 BF16 is rejected. Full-model AMP parity/accuracy remains NOT VALIDATED.

## Evaluation and cross-domain experiments

```powershell
.\.venv\Scripts\python.exe -m morphmamba.cli evaluate --dataset CFD --manifest data/manifests/CFD.csv --checkpoint checkpoints/CFD/full_seed42/best.pt --device cpu --output results/metrics/CFD_seed42
powershell -ExecutionPolicy Bypass -File .\scripts\powershell\04_evaluate_all.ps1 -CrossDomain
```

Deployment uses the checkpoint's source-validation threshold on all target datasets without target tuning. Outputs include per-image masks/probabilities/geometry/metadata, micro confusion counts, accuracy, precision, recall, F1/Dice, foreground/background IoU, mIoU, image-macro scores, Brier score, 101-threshold trapezoidal PR area, hard clDice, boundary F1 within 2 Euclidean pixels and HD95. Both empty masks give geometry score 1 and HD95=0; one empty mask gives score 0 and undefined HD95=null with explicit counts. HD95 is measured on boundary pixels. This PR area is a declared grid approximation, not average precision.

Optional `--oracle` labels 101-grid pixel ODS/OIS-style sweeps as **oracle analysis**, separate from deployment. It does not reproduce the original CRACK500 MATLAB NMS and boundary matching evaluation. Do not compare these as identical metrics. Latency excludes a whole-image warmup, synchronizes CUDA, records p50/p95, whole-image FPS and GPU allocation. I/O/export cost is excluded; CPU transfers in tiled prediction are included.

Six controlled branch ablations are `cnn`, `ssm`, `plain`, `generic`, `morph`, `full`. Use `--variant NAME` with the same config/seeds/data/training. Every variant retains the shared morphology supervision and decoder; these are within-architecture ablations, not standalone published CNN/SSM baselines. Widths, depths, state dimension and scan directions are fixed. Components absent from a branch are not registered. [Actual parameter counts](results/tables/variant_parameters.csv) show remaining differences; **equal budgets are not claimed**. Parameter-budget-matched external baselines and repeated-seed benchmark tables remain NOT RUN.

## Application

Launch `python run_app.py` or `05_launch_app.ps1`:

- **Overview:** local dataset/checkpoint inventory and measured numerical checks.
- **Images & morphology:** JPEG/PNG/BMP/TIFF batch uploads, checkpoint/device/threshold/tile selection, original-resolution masks, overlays, probability maps, geometry inspection and ZIP export. A reduced overfit checkpoint is labeled SMOKE ONLY.
- **Video:** bounded-memory frame-by-frame processing, sampling, silent annotated MP4 and per-frame CSV. No real-time claim; webcam support is not implemented.
- **Datasets:** original image/mask gallery, audit notes, split counts and record inspection.
- **Experiments:** local training subprocess, resume, PID/exit/log status, epoch curves and confirmed stop. Keep the launching session open; it is not a persistent service scheduler.
- **Results:** only actual saved evaluation reports; missing benchmarks display NOT RUN.
- **Release:** repository/upload status and prepared archive. No Zenodo Publish control.

Do not load checkpoints from untrusted sources. The app offers local project checkpoints; it does not offer remote arbitrary weight downloads. Treat prediction quality separately from numerical validity.

## Verification and reproducibility

The recorded suite has **49 passing tests**, covering scan permutations on rectangles, independent line initial states, exact ZOH sequential/parallel outputs and gradients at eta 0/1 on CPU/CUDA, bounds/contraction fixtures, empty/point/line/arc/loop/T/Y/X geometry, all six model variants, complete-loss backward, checkpoint round trips, deterministic interrupted/resumed training, annotation polarity/ambiguity/leakage, nonempty overfit crops, original-resolution tiling, dashboard navigation and video decoding/encoding.

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/verification/pytest.xml
.\.venv\Scripts\python.exe -m morphmamba.cli verify --device cpu
.\.venv\Scripts\python.exe -m morphmamba.cli verify --device cuda
.\.venv\Scripts\python.exe -m ruff check morphmamba app scripts/python tests run_app.py
.\.venv\Scripts\python.exe -m mypy morphmamba
.\.venv\Scripts\python.exe -m pip_audit
.\.venv\Scripts\python.exe scripts/python/build_reports.py
```

FP32 scan tolerances are forward `rtol=3e-5, atol=3e-6`, gradient `rtol=5e-4, atol=3e-5`. Full-width 512×512 complete-loss backward reports are in [reports/verification](reports/verification). Gradient-connected parameter counts are measured separately from total registered counts. Numerical verification uses a synthetic geometry fixture and is labeled as such.

`requirements-lock.txt` records exact dependencies. Seeds are fixed; cuDNN benchmark is off. Deterministic algorithms use `warn_only=True` because CUDA scatter-add and interpolation may remain nondeterministic. GPU reproducibility across drivers/hardware is not guaranteed. CPU epoch-resume equality is tested within an execution backend. Changing the scan backend preserves the recurrence within FP32 tolerances but does not promise a bitwise identical optimization trajectory.

### Optional CPU acceleration and bounded runs

Install `pip install -e ".[cpu]"` for the optional Numba CPU scan. Set `MORPHMAMBA_SCAN_BACKEND=numba` to use the compiled sequential scan and analytic first-order adjoint; the default remains the portable Torch scan. It uses FP32 with fast-math disabled and preserves the exact ZOH equations, independent lines, all eight directions, state size, model parameters and checkpoint keys. Higher-order derivatives are unsupported by this optional backend. On a 64-GB machine, `MORPHMAMBA_CHECKPOINT=off` avoids activation recomputation while using more RAM. Unsupported CPU dtype/device combinations fail explicitly.

On this workstation a full 7,618,069-parameter model with a real CFD 512×512 crop took 32.53 seconds for reference forward/backward versus 11.74 seconds for the compiled scan without recomputation (4 CPU threads, FP32; about 2.77×). These are individual step measurements, not a full-training throughput guarantee. Loss and input/parameter-gradient parity tests cover eta 0/1, chunk carry and all eight directions. Alternative fused-discretization and channels-last experiments were rejected and are not used. See `reports/training/cpu_scan_profile.json` for the measured attempts.

For a new bounded run, use `scripts/powershell/09_run_three_hours.ps1 -Hours 3`; it refuses a duplicate live supervisor. `scripts/python/run_three_hour_training.py` consumes the absolute deadline in `reports/training/three_hour_budget.json`. It rotates ten-epoch diagnostic chunks through all three datasets, stopping a diagnostic as soon as its unchanged loss/F1 criteria pass, then rotates full-data training by complete epochs. `--stop-after-epoch` pauses without changing the 150-epoch scheduler. `--deadline-utc` pauses between batches; an independent watchdog terminates the registered process tree at the hard deadline. Only completed epochs are resumable; a partially visited epoch is explicitly incomplete. Preserve checkpoints and use `--resume` to continue later. The bounded run may finish before benchmark training or evaluation, and cannot promise three completed test comparisons in three hours.

All local code, datasets, logs, weights and results are saved beneath `C:\Users\Javed\Desktop\12-12-2026\MorphMamba`. Live progress is `reports/training/full_benchmark_status.json`; checkpoints and all loss components are in each dataset's `checkpoints/*/*/epochs.jsonl`. Full-data test results remain pending until a trained checkpoint has been evaluated on the entire held-out manifest. Diagnostic crop scores are never substituted for those results.

## Results and limitations

### Locally trained model comparisons

The active comparison workflow covers seven external baselines and the six MorphMamba variants on the same audited CFD, DeepCrack537 and CRACK500 manifests: **39 independent seed-42 runs**. The initial plan is 150 epochs per run, FP32, original-scale 512-pixel crops/padding, AdamW 1e-4 with five warm-up epochs, cosine decay, effective batch eight with microbatch one, and gradient clipping at one. Every training row is visited in each complete epoch. Whole-image validation runs at epoch one, every five epochs, and epoch 150; its threshold/checkpoint selection never uses test labels. Remaining seeds and cross-domain experiments are not claimed as completed.

| Model used locally | Total parameters | Gradient-connected parameters |
|---|---:|---:|
| U-Net, base width 64, transposed-convolution decoder | 31,037,633 | 31,037,633 |
| HRNetV2-W32 | 29,537,857 | 29,537,857 |
| SegFormer-B2, decoder width 768 | 27,347,393 | 27,347,393 |
| DeepCrack-Zou, five side heads and fused head | 30,905,011 | 30,905,011 |
| Crackmer, current author-uploaded source | 5,633,600 | 5,628,800 |
| DeepLabV3+ with ResNet-50, stride 16 | 39,756,705 | 39,756,705 |
| SECrackSeg, explicitly labeled paper reconstruction | 223,489,496 | 11,340,200 |

Six baselines start from random initialization. SECrackSeg uses the official original SAM2 Hiera-L foundation checkpoint with a frozen encoder and trainable 64-wide adapters/decoder. An author implementation of SECrackSeg was not located during setup: this reconstruction implements the paper's five dilation rates, hybrid upsampling, Laplacian/channel/spatial edge attention and three supervised heads. The decoder width, attention reduction, spatial kernel, weighted-loss pooling kernel and interpolation settings are explicit reconstruction choices recorded in `configs/baselines/registry.json`. It is not presented as an exact author-code reproduction. Sources: [SECrackSeg paper](https://doi.org/10.3390/s25092642), [official SAM2](https://github.com/facebookresearch/sam2).

Other upstream sources and exact revisions are pinned in that registry: [U-Net](https://github.com/milesial/Pytorch-UNet), [HRNet](https://github.com/HRNet/HRNet-Semantic-Segmentation), [SegFormer implementation](https://github.com/huggingface/transformers), [DeepCrack-Zou](https://github.com/qinnzou/DeepCrack), [Crackmer](https://github.com/zZhiG/crackmer), [DeepLabV3+](https://github.com/VainF/DeepLabV3Plus-Pytorch). These configurations have different parameter budgets and differ from some published reference-table configurations; published scores are never substituted for their local results. In particular, current Crackmer source is about 5.63M parameters, not the 9.63M reference-table version. Its `c2_3` reuses `conv2_2`, leaving the registered `conv2_3` inactive; the upstream forward graph is preserved and the 4,800 inactive parameters are disclosed. Shared normalization module identities are preserved. Only a singleton `N*H*W=1` batch-normalization input falls back to running statistics; other BN behavior is unchanged. DeepCrack's memory-heavy fusion operations use exact activation recomputation on CUDA; CPU executes them directly.

Baseline training uses BCE+Dice, averaged across auxiliary logits for DeepCrack. SECrackSeg uses its three weighted BCE/IoU objectives. MorphMamba retains its complete joint objective. Joint loss magnitudes are therefore not comparable across these methods; compare the held-out segmentation metrics and masks under the recorded protocol.

Set up optional dependencies/upstream sources before launching:

```powershell
.\scripts\powershell\11_setup_baselines.ps1
.\scripts\powershell\10_train_comparisons.ps1
```

Setup checks out pinned source revisions and verifies the official SAM2 checkpoint SHA256. Upstream checkouts, foundation weights, dataset images and derived images stay local and retain their respective terms; they are excluded from the MIT code archive. The initial seed-42 benchmark may start after a matching full-size finite-gradient check using `--initial-seed42`. This does not label a two-crop diagnostic as passing; the ordinary CLI gate remains available and additional seeds are pending diagnostic/seed-42 review.

The supervisor runs one CPU training lane, one GPU lane, and a one-thread CPU preview exporter, with no three-hour deadline after the user's explicit extension. Full model sizes and dataset manifests are unchanged. Measured device checks select CPU when a model would overcommit dedicated GPU memory. Epoch-boundary optimizer/scheduler/RNG resume and per-image evaluation resume preserve completed work. Content audits are cached only while manifest bytes and all image/mask sizes and mtimes remain unchanged; any change triggers a full audit. Training masks are identical when unused geometry-target generation is omitted for baselines.

Live status is `reports/training/model_comparison_status.json`, with all losses/progress in `results/tables/all_model_comparison_progress.csv` and per-run logs under `logs/training/comparisons/`. The Streamlit Experiments/Results pages show this workflow. The 150-epoch plan is a long workstation job, not an instantaneous result; full scores remain pending until complete held-out evaluation. A failed stage produces REVIEW_REQUIRED with saved logs/checkpoints.

`configs/evaluation/comparison_cases.json` fixes the same first two held-out originals from each dataset for every model. After each complete full-data training epoch, real predictions are exported with their validation-selected thresholds. `results/qualitative/model_comparisons/<dataset>/` contains all-model, baseline, ablation and available-model figures, always with Full MorphMamba last. Pending columns are explicitly marked; diagnostic weights are excluded. Interim figures show the actual completed epoch counts. Final evaluation scores every held-out original at full resolution, while metrics-only export avoids unnecessary large geometry archives. No test-selected threshold or best-looking test-example selection is used.

For real qualitative previews from the current full-size checkpoints, run `python scripts/python/export_full_model_previews.py --samples 2 --threads 2`. It snapshots each dataset's latest checkpoint, takes the first held-out manifest images without selecting by prediction quality, and processes their complete original resolution with 512-pixel tiles. Input, ground truth, predicted mask, probability and color-coded errors remain local under `results/qualitative/full_model_previews/`. The figures identify the checkpoint epoch and diagnostic/full-data phase. These selected images are not a completed test benchmark. Missing baseline and variant predictions are recorded as unavailable; no substitute or fabricated outputs are drawn.

| Experiment | Epochs / metrics status |
|---|---|
| Full 150-epoch per-dataset runs | IN PROGRESS, seed 42; see live comparison status |
| Seeds 123 and 2026 | NOT RUN |
| Full benchmark F1 / IoU / precision / recall | N/A — NOT RUN |
| 3×3 cross-domain matrix | NOT RUN |
| Completed-seed mean ± standard deviation | N/A — NOT RUN |
| Reduced two-crop checks | See actual per-dataset `experiments/*/smoke_seed42/summary.json` |

The checkpoint files stay local. Aggregate real smoke loss curves are under [results/curves](results/curves). They describe overfitting two crops, not held-out accuracy. Data galleries and qualitative exports remain local because dataset redistribution permission is not established. A numerical backward pass does not establish efficacy or manuscript reproduction.

Outstanding research work includes manual provenance/near-duplicate review, completing benchmark training/evaluation and remaining seeds, measured GFLOPs, and full AMP verification. CPU scan output/gradient parity and local baseline plumbing are verified; their complete benchmark accuracy remains pending. Runtime limits large-scale experimentation on this workstation.

Troubleshooting: use the project Python rather than another system interpreter; preserve an existing output directory and use `--resume`; run the data audit before training; explicit mask thresholds are needed for antialiased labels; choose CPU if CUDA is unavailable; choose a smaller declared microbatch if VRAM is insufficient. Dataset downloads requiring authentication fail with a visible error rather than substituting synthetic data.

## Release and citation

Software is MIT licensed; dependency/dataset terms remain separate. A code-only archive includes owned source, tests, configs, manifests, documentation and aggregate verification evidence. It excludes environments, credentials, raw/processed data, private manuscript inputs, model weights and videos. Release checksums and the software/dependency manifest are under `release/manifests/`.

GitHub changes are submitted on `codex/morphmamba-research-app` with a draft PR, preserving a reviewable history. No automatic merge occurs. The reviewed Zenodo software record was published on explicit user instruction on December 12, 2026: DOI [10.5281/zenodo.25106213](https://doi.org/10.5281/zenodo.25106213), [final publication](https://zenodo.org/records/25106213). The archive remains the exact source snapshot identified in its manifest; subsequent citation/status updates do not change the published archive. The authenticated helper reads a local `ZENODO_TOKEN` environment variable without logging it and verifies remote filename, size and MD5. Official workflow: [Zenodo developer documentation](https://developers.zenodo.org/).

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\powershell\07_zenodo_draft.ps1
```

If authentication is missing, it writes READY_TO_UPLOAD with the archive SHA-256. This is preparation, not an upload. The current published record is [10.5281/zenodo.25106213](https://doi.org/10.5281/zenodo.25106213). See `reports/release/zenodo_upload.json` for actual status. Cite [CITATION.cff](CITATION.cff); ORCID, affiliation and funding were not supplied.

```bibtex
@software{awais2026morphmamba,
  author = {Awais, Muhammad},
  title = {MorphMamba: Morphology-Guided Convolutional and Selective State Space Modeling for Pavement Crack Segmentation},
  version = {0.1.0},
  doi = {10.5281/zenodo.25106213},
  year = {2026},
  url = {https://github.com/Awaisjd266/MorphMamba}
}
```
