# Implementation audit

This is a new implementation from the supplied methodology. The reference ZIP named in the execution specification was absent. No assertion is made about unseen `reference.py`, `model.py`, `targets.py`, `losses.py`, `train.py` or prior test logs. Function locations are generated in `reports/audits/symbol_locations.json`; the Git commit supplies the reviewed source version.

| Severity | File / symbol | Finding and action | Evidence / remaining scope |
|---|---|---|---|
| High | `ssm/scan.py:selective_chunk` | Implement exact diagonal ZOH using expm1/A. Apply rho only to history, never to forcing. | CPU/CUDA sequential-versus-prefix output and gradient parity, eta 0/1. |
| High | `ssm/scan.py:line_groups` | Start each directional line at a map boundary; zero independent state; group exact lengths and invert using indices. | Rectangle/odd-shape permutation tests for all eight directions; no padded diagonal cross-talk. |
| Medium | `ssm/scan.py:affine_scan` | Keep a portable reference implementation; checkpoint token chunks. | O(L log L) work per prefix, not a fused linear-work kernel; acceleration not implemented. |
| High | `morphology/targets.py:morphology_targets` | Initial junction-mask advanced indexing failed on empty junctions. Corrected to per-channel masking. | Empty/point/horizontal/vertical/diagonal/arc/loop/T/Y/X regression fixtures. |
| High | `datasets/data.py:read_mask` | Make polarity explicit and reject ambiguous antialias/palette labels rather than using blind >0. | Polarity and ambiguity tests; dataset pixel distributions persisted. |
| High | `datasets/prepare.py:prepare` | CRACK500 has three wrong-size original pairs and overlapping group IDs. Quarantine development conflicts; preserve all source bytes and test rows. | 242/49/200 manifest, exact exclusions JSON. Modified protocol; original crops excluded. |
| High | `datasets/prepare.py:prepare` | DeepCrack has filename-parent groups shared across partitions. Retain official test; quarantine lower-priority parent conflicts. | 164/29/237 manifest. Parent identity is inferred conservatively, not independently verified scene provenance. |
| High | `datasets/prepare.py:prepare` | CFD contains 155 JPEGs, only 118 with MAT annotations, and labels 1–4. Use paired set and explicit 2+4 foreground policy; exclude reported mismatched 042. | 57/14/46 custom split, source/protocol notes; no claim of original benchmark reproduction. |
| High | `datasets/data.py:CrackDataset` | Initial center-crop CRACK500 overfit selected background-only crops. Archive those runs; center foreground fixtures on an actual annotated pixel and record positive counts. | Nonempty-crop regression and new foreground overfit summaries. Empty-only fixtures cannot pass the gate. |
| High | `training/engine.py:train` | Add scheduler/AMP/gradient finite checks, sample-weighted accumulation and resumable optimizer/LR/scaler/RNG/sampler state. | Exact CPU equality after a simulated interrupted epoch; partial-epoch positions are not preserved. |
| High | `training/engine.py:train` | Reduced smoke evidence must not authorize a full experiment. Gate compares model configuration, patch size and manifest hash. | Full-width gates and 150-epoch runs remain not run. |
| Medium | `models/network.py:EncoderBlock` | Register only branches used by a variant, use common depth/width settings and measure gradient-connected parameters. | Six variants tested; actual budgets differ and are disclosed. External parameter-matched baselines pending. |
| High | `training/losses.py:morphology_loss` | Pool validity/reliability before regression, mask degenerate orientations and clamp empty denominators. | Complete-loss finite backward on empty geometry and full 512 model. |
| Medium | `inference/predict.py:predict_image` | Replace distorted square resize with original-scale overlapping tiles and nonzero blending weights. | Original dimensions and constant-probability reconstruction tested. |
| Medium | `metrics/evaluation.py` | Distinguish micro, image macro, oracle sweeps, boundary tolerance and undefined HD95. | Hand-computed counts and empty protocols tested. Official MATLAB/NMS benchmark scoring not implemented. |
| Medium | `run_app.py` | Existing unrelated app occupied port 8501. Find a free localhost port without stopping it. | Live UI observed on 8502; automated navigation and video tests pass. |
| High | Packaging | Never bundle credentials, raw/processed data, manuscripts or weights in software archives. | Git allowlist/archive audit, content hashes and archive verification. |

Both CPU and CUDA full-width complete-loss checks passed in FP32 on PyTorch 2.7.1+cu118, all 7,618,069 parameters gradient-connected and finite. Full model AMP behavior, GFLOPs, kernel acceleration, benchmark model selection and full independent-seed evaluation remain pending.
