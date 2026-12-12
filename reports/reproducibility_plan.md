# Reproducibility plan and provenance

The direct user request controls the destination: all persistent project work is beneath Desktop/12-12-2026/MorphMamba, not the attachment's illustrative R1 path. Muhammad Awais and Awaisjd266/MorphMamba were explicitly confirmed. No ORCID, affiliation or funding was inferred. Original DOCX inputs are local and excluded from release. Initial package installation used the host's default pip cache; subsequent caches are redirected beneath the project. Temporary pip build files may be managed by the host; they are not deliverables.

Python 3.12, PyTorch 2.7.1+cu118 and the version snapshot in requirements-lock.txt define the tested environment. The full hardware/package record stays local in reports/environment.json. Final numerical checks record their own torch_version. First exploratory checks used 2.5.1+cu118; final checks were rerun after upgrading. The dependency audit had two supporting-package findings initially; filelock/setuptools were upgraded and the final audit found no known vulnerabilities. This is a dated scanner result, not a guarantee of security.

1. Preserve original archives; verify stored SHA-256. Data sources can change upstream, so an observed repository revision alone is not an archive identity guarantee.
2. Regenerate/audit relative-path manifests using explicit dataset-specific policies. Preserve held-out examples and record all quarantines. Manual scene/adjacent-frame review remains required before publication-quality comparison.
3. Run unit/integration/regression/UI/video tests. Validate full [64,128,256,512], depths [1,2,2,2], state 16, 512×512 complete-loss finite backward on CPU and optionally CUDA.
4. Overfit two real, foreground-containing examples at the same model/patch/manifest settings as each proposed full experiment. A 64-pixel reduced smoke does not unlock full-width training.
5. Seed 42 independently for each dataset. Select checkpoints/thresholds using validation only. Then repeat seeds 123 and 2026. Save completed epochs, optimizer/scheduler/scaler/RNG/sampler state and source commit.
6. Evaluate each completed source on all target test partitions using the source-validation threshold, with no target fine-tuning. Keep optional oracle ODS/OIS-style sweeps distinct.
7. Train all six within-architecture ablations under common settings. Disclose parameter differences. Add externally matched baselines before claiming fair method-level superiority.
8. Aggregate mean and sample standard deviation only for completed independent seeds; mark incomplete cells N/A. Do not promote subset scores to test results.
9. Build a code-only archive from an exact Git commit, record per-file hashes, dependency manifest, ZIP checksum and licensing exclusions. Stage a Zenodo draft; publish only after user review.

Deterministic seeds, cuDNN settings and warn-only deterministic operators are set. CUDA scatter-add/interpolation may be nondeterministic; underflow/rounding limits exact stability arguments. CPU epoch-boundary resume is tested for exact final-weight equality. Partial epochs are restarted, not resumed mid-sampler. The portable checkpointed prefix kernel has substantial dispatch/indexing overhead; it is a correctness reference rather than a speed result.

All full benchmark training, full-width overfit, seeds 123/2026, cross-domain evaluation, official benchmark NMS matching, full AMP verification and measured GFLOPs remain NOT RUN. They require sustained compute beyond the present interactive software implementation/verification run.
