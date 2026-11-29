# Amazon ML Challenge 2026 — Colab Teammate Handover

Share this entire file with the teammate. The **single prompt** below is the instruction to give their coding agent. The remaining sections are the factual README that supports the prompt.

## Single copy-paste prompt

```text
You are taking over an active Amazon ML Challenge 2026 business-entity-resolution project. Work autonomously and continue from the supplied repository and Colab artifacts; do not restart the solution from scratch.

Your immediate objective is to finish the resumable accelerated E03 inference in private Google Colab, preserve checkpoints in Google Drive, assemble a complete candidate/matching submission, run every required validator, and return a submission-ready artifact with hashes and a concise report. The user has explicitly authorized transferring the supplied competition data and derived artifacts to their private Google Colab and Google Drive. This authorization does not permit external data enrichment, web lookups of business records, hosted embedding APIs, geocoders, registries, maps, or third-party entity-resolution services.

Start by reading these files completely:
- colab/TEAMMATE_HANDOVER.md
- colab/README.md
- colab/e03_residual_runner.ipynb
- colab/run_e03_colab.py
- configs/e03_accelerated_delta.json
- reports/e03_accelerated_delta.md
- reports/full_gallery_validation.md
- AGENTS.md, treating the user’s explicit private-Colab/Drive authorization in this handover as the approved exception to its external-transfer sentence.

Current immutable baseline:
- Branch: e03-residual-retrieval
- Preserved commit: 094ecc5
- Public E02 scores: 0.687 at threshold 0.70 and 0.715 at threshold 0.93
- Reported leader: 0.990556
- Do not modify or overwrite output/ or output_v2/.

Run the existing Colab handoff first:
1. Upload artifacts/colab/e03_colab_input.zip to My Drive/amazon_ml_2026/e03_colab_input.zip.
2. Upload colab/e03_residual_runner.ipynb to Colab.
3. Select a High-RAM CPU runtime. Do not pay for or depend on a GPU for this SQLite-bound job.
4. Run all notebook cells in order. The runner rebuilds the two indexes on VM-local SSD, restores the included partial delta shards, runs two workers, checkpoints to My Drive/amazon_ml_2026/e03_checkpoints every five minutes, and writes My Drive/amazon_ml_2026/e03_delta_results.zip.
5. If the runtime is replaced, rerun the notebook. The indexes rebuild, then inference resumes from Drive checkpoints. Never discard a valid checkpoint merely to obtain a clean run.

The current input archive is 615,303,687 bytes and must have SHA-256 14339a1785ae717697158bc5aed5e33027d1330c92bc7715da92ecee8cc2d860. It contains the raw test TSVs, code, model, two weak-query shards, and about 17,000 completed rows in each delta shard. It intentionally excludes output_v2/ and artifacts/e02_inference/scored_pairs.tsv, so the supplied notebook produces delta results rather than a complete submission.

After delta completion, finish the job in one of these ways:
- Preferred if the original Windows workspace remains available: return e03_delta_results.zip there, extract it under artifacts/e03_delta_colab/, then run src.ber.e03_delta_assemble and all validators using the preserved local output_v2 and scored-pair manifest.
- If everything must remain in Colab: transfer output_v2/, artifacts/e02_inference/scored_pairs.tsv, student_resource/utils/validate_submission.py, and src/strict_validate.py into the private Drive workspace. Assemble output_v3 with src.ber.e03_delta_assemble, run src.ber.e03_delta_validate with --weak-gate and --expected-routed 268643, run the full streaming consistency check, and run memory-bounded strict and official validation shards. Do not treat output_v3 as ready until every check passes.

Required E03 production policy:
- Preserve every E02 candidate for ordinary and routed queries.
- Route exactly the saved label-free weak gate: 268,643 test queries.
- Channels: larger_limits and rare_numeric.
- larger_limits: per_key 120, cap_per_source 45.
- rare_numeric: one longest eligible address numeric span, two longest lexical tokens, AND operator, 25 retrieved/source before quality pruning and 12/source after pruning.
- Existing E03 LightGBM model: trained/e03_validation_model.txt.
- Ordinary-query threshold: 0.93.
- Routed US/India threshold: 0.96.
- Routed unseen-country threshold: 0.97.
- No numeric-conflict rejection, margin rule, accepted-match cap, test-ID rule, row-order rule, or leaderboard-derived routing.
- Final matches must be a subset of the exact persisted candidate manifest scored by the model.

Validation and reporting requirements:
- Confirm all 1,732,544 Source-1 queries are present in order.
- Confirm exactly 268,643 routed queries and no duplicate or trailing delta rows.
- Confirm every baseline candidate remains in routed candidate sets.
- Confirm score range, threshold decisions, sorted unique IDs, ID prefixes, and match-subset relations.
- Run the supplied official validator with full target-ID checks in bounded-memory shards and the repository strict wrapper; retain every pass result.
- Record SHA-256 hashes for matching_results.tsv, candidate_pairs.tsv, the scored-pair manifest, both delta shards, and the input archive.
- Save final files, configuration, measurements, logs, and a report to Drive before releasing the runtime.
- Keep output/ and output_v2/ unchanged.
- Do not upload a competition submission unless the user separately authorizes the upload; prepare and validate it fully first.

Be candid about expected quality. The accelerated bounded E03 variant measured 0.781294 macro F0.5 on realistic full-gallery validation, with candidate recall 0.660622 and candidate-oracle F0.5 0.853705. It is an incremental submission and is not a credible route to 0.989. The broader full E03 measured 0.811996 but its original retrieval projected 190.8 serial hours. Bridge/cap probes also failed to establish deployable 0.989 headroom. Finish and validate this submission first. If time remains, propose a separate measured dense-retrieval/hard-negative/calibration architecture, but do not delay or endanger the valid E03 package and do not claim unmeasured leaderboard performance.

Work continuously until one of these concrete outcomes occurs:
1. A fully validated output_v3 package and hashes are saved; or
2. A measured Colab resource failure blocks completion, in which case preserve the latest checkpoints and report the exact failure, completed counts, remaining work, and safest recovery command.
```

## Current project state

| Item | State |
|---|---|
| Branch | `e03-residual-retrieval` |
| Preserved commit | `094ecc5` |
| Working tree | Contains uncommitted E03 acceleration/profiling files and the Colab handoff; do not clean or reset it |
| Original E02 submission | `output/`, public score `0.687` |
| Conservative E02 submission | `output_v2/`, public score `0.715` |
| Leader reported by user | `0.990556` |
| Current Colab job | Accelerated bounded E03 residual retrieval |
| Complete weak-query population | `268,643` |
| Existing partial progress | Approximately `17,000` rows in each of two shards, included in the archive |
| Complete result produced by notebook | `My Drive/amazon_ml_2026/e03_delta_results.zip` |

## Measured model and retrieval evidence

| Variant | Realistic full-gallery macro F0.5 | Candidate recall | Candidate oracle F0.5 |
|---|---:|---:|---:|
| Conservative E02 | 0.753410 | 0.640220 | 0.821898 |
| Full E03 | 0.811996 | 0.705635 | 0.900089 |
| Accelerated bounded E03 | 0.781294 | 0.660622 | 0.853705 |

The original full E03 benchmark projected **190.8 serial hours**. The retained bounded variant benchmarked at **76.61 seconds per 1,000 queries with two workers**, projecting **5.72 hours** for all weak queries before the existing partial progress. Local construction of the two required indexes took approximately **2.43 hours** total. Colab performance may differ.

The important negative result is architectural: measured finite cap and bridge variants did not provide a deployable path to 0.989. An uncapped block truth-membership diagnostic reached candidate-oracle 0.976226 without materializing false-candidate neighborhoods or producing a deployable policy. This must not be represented as an achievable model score.

## Colab artifacts

| Artifact | Location | Notes |
|---|---|---|
| Notebook | `colab/e03_residual_runner.ipynb` | Upload through Colab’s **File → Upload notebook** |
| Runner | `colab/run_e03_colab.py` | Called by the notebook |
| Input archive | `artifacts/colab/e03_colab_input.zip` | 615,303,687 bytes |
| Archive metadata | `artifacts/colab/e03_colab_input.json` | Contains size and SHA-256 |
| Drive input path | `My Drive/amazon_ml_2026/e03_colab_input.zip` | Exact path expected by notebook |
| Drive checkpoints | `My Drive/amazon_ml_2026/e03_checkpoints/` | Updated every five minutes |
| Drive result | `My Drive/amazon_ml_2026/e03_delta_results.zip` | Appears only after both workers complete |

Input archive SHA-256:

```text
14339a1785ae717697158bc5aed5e33027d1330c92bc7715da92ecee8cc2d860
```

Use a **High-RAM CPU** runtime with at least 28 GiB of free VM-local disk and 12 GiB RAM. The notebook enforces both checks. A GPU is unnecessary for the current SQLite and LightGBM inference path.

## What the archive contains

- `student_resource/dataset/test/test_source1.tsv`
- `student_resource/dataset/test/test_source2.tsv`
- `student_resource/dataset/test/test_source3.tsv`
- Repository `src/` code required by E03
- `trained/e03_validation_model.txt`
- `artifacts/e03_all_weak_test/queries_0.tsv`
- `artifacts/e03_all_weak_test/queries_1.tsv`
- `artifacts/e03_all_weak_test/scan.json`
- Existing resumable `delta_0.tsv` and `delta_1.tsv` checkpoints plus their immutable identities
- `requirements.lock`, `pyproject.toml`, and the Colab support files

It does **not** contain:

- `output_v2/`
- `artifacts/e02_inference/scored_pairs.tsv`
- Complete prebuilt SQLite indexes
- A complete `output_v3/`

This omission keeps the upload below 600 MiB. The notebook rebuilds approximately 19 GB of indexes on Colab-local SSD and returns the delta overlay.

## Local completion after Colab

If final assembly is performed in the original workspace, download `e03_delta_results.zip`, place it at `artifacts/colab/e03_delta_results.zip`, and extract it to `artifacts/e03_delta_colab/`. Then run:

```powershell
$py = "C:\Users\Hindu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

& $py -m src.ber.e03_delta_assemble `
  --delta artifacts/e03_delta_colab/delta_0.tsv artifacts/e03_delta_colab/delta_1.tsv `
  --out output_v3 `
  --scores artifacts/e03_delta_output/scored_pairs.tsv

& $py -m src.ber.e03_delta_validate `
  --delta artifacts/e03_delta_colab/delta_0.tsv artifacts/e03_delta_colab/delta_1.tsv `
  --out output_v3 `
  --scores artifacts/e03_delta_output/scored_pairs.tsv `
  --weak-gate `
  --expected-routed 268643
```

After this independent stream check, prepare memory-bounded validation shards and run both `src/strict_validate.py` and `student_resource/utils/validate_submission.py` over every shard with full ID checking. Preserve the pass records and hashes.

## Files that contain the evidence

- `reports/e03_accelerated_delta.md`
- `reports/full_gallery_validation.md`
- `reports/metrics/e03_bounded_complete_metrics.json`
- `reports/metrics/e03_bounded_1000_benchmark.json`
- `reports/metrics/e03_bridge_and_cap_probe.json`
- `configs/e03_accelerated_delta.json`
- `colab/README.md`

## Non-negotiable safeguards

- Preserve `output/` and `output_v2/` byte-for-byte.
- Preserve existing delta checkpoints and immutable identity files.
- Do not infer labels from test IDs, row order, leaderboard changes, or manual record inspection.
- Do not use external business data or hosted record-enrichment services.
- Do not call a package submission-ready until complete streaming, strict, and supplied official validation pass.
- Do not promise a 0.989 score from the bounded E03 implementation; measured evidence does not support it.
