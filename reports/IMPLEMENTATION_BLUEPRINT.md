# Implementation blueprint and execution contract

## Delivered versus specified

**Implemented in this workspace:** full-data streaming audit, cached numeric audit arrays, exact-key training diagnostics, exact F0.5 and expected-utility reference functions, validation-oracle reference CLI, metric/decoder/validator tests, stricter official-validator wrapper, research evidence checkout and code-cell inspection, baseline configuration, experiment ledger, and this architecture/validation program.

**Specified for the engineering phase:** production sparse/ANN retrievers, full pair-feature engine, boosted/neural training, nested cross-fitting, calibrated cardinality model, global proposal optimizer, inference/package builder. These are not claimed as trained, benchmarked or complete software. The CLI below for those stages is an exact proposed interface, not a set of existing executable entry points. There are no invented OOF scores, leaderboard results or final submission files. This distinction is essential: the requested deliverable is an implementation-ready architecture and experimentation program, not a claim that unrun experiments succeeded.

## Repository layout

```text
student_resource/                  # unmodified supplied README, validator, data, template
src/
  audit.py                         # implemented full-file profiling
  diagnostics.py                   # implemented exact-key/label diagnostics
  decision.py                      # implemented score and GFM reference
  oracle.py                        # implemented offline scored-pair oracle reference
  strict_validate.py               # implemented stronger validation wrapper
  inspect_repositories.py          # implemented read-only notebook-cell export
tests/test_decision.py              # exhaustive correctness checks
configs/baseline.json               # frozen initial specification
artifacts/audit/                    # measured summaries, arrays, source SHA256
reports/                           # all requested research/design deliverables
evidence/                          # research only; NEVER on training data path
experiments.csv                    # append-only planned/measured experiment ledger

# Proposed production package, to implement:
src/ber/
  cli.py, io.py, normalize.py, folds.py, provenance.py
  retrieval/{sparse,keys,dense,union}.py
  features/{pair,neighborhood}.py
  models/{linear,gbdt,crossencoder,cardinality,calibration}.py
  train.py, mining.py, oof.py, metrics.py, oracles.py
  decode/{threshold,gfm,conflicts}.py
  infer.py, export.py, validate.py, package.py
```

Production module contracts:

| Module | Inputs | Outputs | Invariants |
|---|---|---|---|
| ingest/views | Six original source TSVs, immutable normalization config | Parquet/memory-mapped raw IDs+views, dictionaries | Preserve IDs/text; no network; blank distinct from literal `NA` |
| folds | Train truth, record signatures | Every train record→component/role/fold/repeat | No component overlap; stratification report; fixed lockbox |
| retrieve | Fit transforms, query/gallery manifests | Long pair shards with channel metadata | Distinct IDs, source-aware, every query accounted for |
| features | Pair shards and views | Float32 feature shards + schema JSON | Row-key stable; no labels or IDs as predictors |
| train | Fit pair shards, sampled labels, config | Booster/neural models and feature ordering | No held-out fit; early stopping inner only |
| oof | Saved fold models and held-out inputs | Complete held-out scored candidates | One score/pair/model; no forced positives |
| calibrate/meta | Inner-OOF complete neighborhoods | Calibrators/cardinality/policy parameters | Split provenance recorded for each fit |
| decode | Scores, neighborhood models, conflict config | Selected candidate IDs and utility diagnostics | No invented IDs; cap/empty logic tested |
| export | Full test S1 manifest, scored candidates, selections | Two exact TSVs | Every S1 once, sets unique, match⊆candidate |
| package | Frozen run + licenses + docs + environment | Final zip and checksums | No research corpora; clean offline reproducibility |

## Commands that run now

PowerShell from the workspace root. The bundled Python was Python 3.12.14 at inspection; no dependency installation is needed for the delivered audit/decision utilities beyond the bundled NumPy.

```powershell
$berPython = 'C:\Users\Hindu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
& $berPython src/audit.py --data student_resource/dataset --out artifacts/audit
& $berPython src/diagnostics.py --audit artifacts/audit
& $berPython -m unittest discover -s tests -v
```

After supplying a validation-score JSON in the schema documented at the top of `src/oracle.py`, run `python src/oracle.py --input artifacts/validation_scores.json --out artifacts/oracles.json`. This reference utility exhausts global thresholds and uses a 21-quantile source-threshold grid; production should use the 101-quantile/incremental protocol in the validation document. It is designed for diagnostic subsets, not hundreds of millions of candidates.

Audit caching assumes immutable source files. To analyze changed data, use a **new output directory**; do not reuse old arrays under a new input version. Each profile records SHA256. The current audit numeric-ID adapter asserts the supplied `S[123]-integer` shape; production IDs should remain opaque strings mapped to dense integers, not use the audit encoding as a generic identifier parser.

Once real outputs exist, these implemented validators can run:

```powershell
& $berPython src/strict_validate.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir student_resource/dataset/test --scored-pairs artifacts/final/scored_pairs.tsv
& $berPython student_resource/utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir student_resource/dataset/test --check-ids
Get-FileHash output/matching_results.tsv -Algorithm SHA256
Get-FileHash output/candidate_pairs.tsv -Algorithm SHA256
```

`scored_pairs.tsv` has exactly `source1_entity_id`, `candidate_entity_id` and optional score columns, one row for every actual scorer input. Current strict wrapper intentionally uses the official in-memory mappings; large candidate exports may need >128 GB. Production `ber validate` must perform external-sort merge joins instead: sort source allowed IDs and both output lists, reject duplicates/unknowns, compare every S1 universe, compare selected⊆candidate and candidate=scored. Then run the official validator on a sufficiently provisioned host; do not silently skip ID validation to save memory.

## Exact proposed production CLI

The following commands are the implementation contract for `src/ber/cli.py`; **the `ber` package has not been implemented here**. Each command must support `--config`, `--run-id`, deterministic resume and an immutable manifest; reject missing prerequisites instead of silently rebuilding with changed settings.

```text
python -m ber.cli audit --config configs/baseline.json --run-id E00
python -m ber.cli folds --config configs/baseline.json --run-id E00 --seeds 17 43 --folds 5 --lockbox 0.10
python -m ber.cli candidates --config configs/baseline.json --run-id E01 --split train --repeat 17 --outer-fold 0 --role fit
python -m ber.cli candidates --config configs/baseline.json --run-id E01 --split train --repeat 17 --outer-fold 0 --role validation
python -m ber.cli features --config configs/baseline.json --run-id E02 --candidates artifacts/E01/manifest.json
python -m ber.cli train --config configs/baseline.json --run-id E02 --repeat 17 --outer-fold 0 --inner-folds 3
python -m ber.cli mine --config configs/baseline.json --run-id E04 --parent E02 --round 1 --scope inner-oof
python -m ber.cli oof --config configs/baseline.json --run-id E02 --repeats 17 43 --outer-folds all
python -m ber.cli calibrate --config configs/baseline.json --run-id E05 --parent E02 --methods platt beta isotonic --scope nested
python -m ber.cli optimize-decoder --config configs/baseline.json --run-id E06 --parent E05 --policies global-threshold source-threshold prefix independent-gfm cardinality-gfm --scope inner-policy
python -m ber.cli evaluate --config configs/baseline.json --run-id E06 --scope outer-oof --oracles all --bootstrap 2000
python -m ber.cli evaluate --config configs/baseline.json --run-id E06 --scope loco --directions US:India India:US
python -m ber.cli freeze --config configs/baseline.json --run-id FINAL01 --parent E06 --evaluate-lockbox
python -m ber.cli train-final --config configs/baseline.json --run-id FINAL01 --all-train --policy frozen
python -m ber.cli infer --config configs/baseline.json --run-id FINAL01 --split test --offline
python -m ber.cli submission --config configs/baseline.json --run-id FINAL01 --out output
python -m ber.cli validate --config configs/baseline.json --run-id FINAL01 --strict --check-scored-manifest --external-sort
python -m ber.cli package --config configs/baseline.json --run-id FINAL01 --team TEAM_NAME --documentation Documentation_template.md
python -m ber.cli reproduce --manifest artifacts/FINAL01/manifest.json --out artifacts/reproduction/FINAL01 --offline --verify-checksums
```

The CLI's country-held-out options take arbitrary labels; US/India above specify two experiments, not a hardcoded supported-country list. Test inference must discover France and any other labels automatically.

## Training orchestration pseudocode

```python
for repeat, outer_fold in manifest.outer_splits:
    fit, heldout = get_component_disjoint_records(repeat, outer_fold)
    inner_oof = []
    for inner_train, inner_valid in split_components(fit, n=3):
        transforms = fit_views_idf_and_optional_encoder(inner_train)
        c_train = retrieve(inner_train, transforms)
        c_valid = retrieve(inner_valid, transforms)
        base = train_pairs(sample_negatives(c_train), labels(inner_train))
        inner_oof += score_all(base, c_valid)
    # Separate/cross-fit these meta stages; do not evaluate on their fit rows.
    calibrator, cardinality, policy = fit_meta_with_policy_holdout(inner_oof)
    final_base = refit_base_on_outer_fit(fit, chosen_iterations)
    c_outer = retrieve(heldout, final_base.transforms)
    save_predictions(decode(score_all(final_base, c_outer), calibrator, cardinality, policy))
report_outer_metrics_and_oracles()
```

Final training uses all supplied labeled components after hyperparameters are frozen. Keep the OOF-trained meta-models or cross-fitted ensemble design consistent with score distribution at deployment; a full-data single model can shift logits, so compare its held-out calibration before replacing an ensemble. No full train model can be calibrated against its own in-sample labels and called OOF.

## Reproducibility

Seeds: fold 17/43; bootstrap 71; fixed lockbox 20260925; model seeds 17,43,97 only if model variance matters. Set Python/NumPy/framework seeds, thread count, deterministic booster flags and GPU determinism where supported; record nondeterministic kernels and require score tolerance even if byte-identical weights cannot be guaranteed. Output sorting by original S1 order and numeric internal candidate index makes final TSV deterministic.

Cache key = SHA256 of input file hashes + component manifest + role/fold/repeat + normalization schema + feature schema + weight revision + retrieval parameters + code hash. Store independent candidates/features/scores rather than overwriting one path. Keep `run.json`, `metrics.json`, `segments.tsv`, `oracles.json`, `environment.lock`, `licenses.json`, `candidate_manifest.json`, `model_manifest.json`, `output_sha256.json`. Never reuse learned retrieval embeddings across folds with different fine-tuned weights.

Pin final production dependencies after a successful environment smoke test and retain wheel hashes. Initial proposed versions: Python 3.12, NumPy 2.2.6, SciPy 1.15.3, pandas 2.2.3, scikit-learn 1.6.1, LightGBM 4.6.0, RapidFuzz 3.13.0; optional CatBoost 1.2.8, XGBoost 3.0.2, PyTorch 2.7.1, Transformers 4.52.4. These are compatibility candidates, not a tested lockfile. Do not represent them as the delivered runtime; its actual NumPy version is captured in `environment.audit.json`. Resolve CUDA wheels separately for the chosen GPU. Production final requirements must be truly pinned and tested; optional libraries do not belong in the stable baseline environment unless used.

Licenses verified from upstream sources: [RapidFuzz MIT](https://github.com/rapidfuzz/RapidFuzz/blob/main/LICENSE), [FAISS MIT](https://github.com/facebookresearch/faiss/blob/main/LICENSE), [NumPy BSD](https://github.com/numpy/numpy/blob/main/LICENSE.txt), [scikit-learn BSD](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING), [pandas BSD](https://github.com/pandas-dev/pandas/blob/main/LICENSE), [SciPy BSD](https://github.com/scipy/scipy/blob/main/LICENSE.txt), [Transformers Apache-2.0](https://github.com/huggingface/transformers/blob/main/LICENSE), [PyTorch BSD-style with third-party notices](https://github.com/pytorch/pytorch/blob/main/LICENSE), [Lucene Apache-2.0 with bundled notices](https://github.com/apache/lucene/blob/main/LICENSE.txt), plus model libraries in the dossier. Every exact installed distribution and transitive dependency must appear in the final software bill of materials. No bundled benchmark datasets, remote embedding API modules or unverified checkpoints may be packaged as training resources.

Final zip layout must be exactly the supplied structure: `output/{matching_results.tsv,candidate_pairs.tsv}`, `code/business_entity_resolution/{src,README.md,requirements.txt}`, and root `Documentation_template.md`. Include any local tokenizer/model files required for offline inference with their licenses inside the code bundle, or an organizer-permitted reproducible weight acquisition step; do not rely on a mutable remote `main` branch. Fill real team/date fields at packaging, never invent them.
