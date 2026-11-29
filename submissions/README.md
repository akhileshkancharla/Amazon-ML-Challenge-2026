# Amazon ML Challenge 2026: E00/E01 foundation

E03 validation-only residual retrieval is documented in [E03_RESIDUAL_RETRIEVAL.md](reports/E03_RESIDUAL_RETRIEVAL.md). The measured delta-inference proposal is in [E03_DELTA_INFERENCE_PLAN.md](reports/E03_DELTA_INFERENCE_PLAN.md). E03 did not generate complete-test outputs.

This repository implements offline integrity checks, exact per-entity F0.5, component-safe folds, and a disk-backed multi-view sparse candidate retriever. It uses only the supplied data in `../student_resource/dataset/`. It does not train a pair matcher or produce competition predictions.

## Runtime

Tested on Python 3.12.14 with SQLite 3.53.1 (FTS5 enabled). E00/E01 use the Python standard library; `requirements.lock` records this runtime. On the supplied Windows workspace, the interpreter is:

```powershell
$berPython = 'C:\Users\Hindu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$env:PYTHONPATH = 'src'
& $berPython -m unittest discover -s tests -v
```

From this repository directory, reproduce the full fold manifests and the measured benchmark:

```powershell
& $berPython -m ber.cli folds --config configs/e00_e01.json --data ../student_resource/dataset/train --out artifacts/e00_folds
& $berPython -m ber.verify --fold-dir artifacts/e00_folds --audit ../artifacts/audit/audit.json
& $berPython -m ber.target_folds --fold-dir artifacts/e00_folds --truth ../student_resource/dataset/train/train_ground_truth.tsv
& $berPython -m ber.baselines --truth ../student_resource/dataset/train/train_ground_truth.tsv --out artifacts/e00_folds/all_empty_baseline.json
& $berPython -m ber.cli index --config configs/e01_paired_10k.json --data ../student_resource/dataset/train --out artifacts/e01_gallery
& $berPython -m ber.parallel --config configs/e01_paired_1000.json --data ../student_resource/dataset/train --gallery-dir artifacts/e01_gallery --out artifacts/e01_paired_1000 --workers 8
& $berPython -m ber.manifest_validate --out artifacts/e01_paired_1000
& $berPython -m ber.target_segments --out artifacts/e01_paired_1000
& $berPython -m ber.channel_analysis --out artifacts/e01_paired_1000
& $berPython -m ber.missed_detail --data ../student_resource/dataset/train --run artifacts/e01_paired_1000
& $berPython -m ber.resources --gallery-dir artifacts/e01_gallery --run-dir artifacts/e01_paired_1000 --full-query-count 2206821
& $berPython -m ber.provenance --data ../student_resource/dataset/train --gallery-dir artifacts/e01_gallery --run-dir artifacts/e01_paired_1000 --config configs/e01_paired_1000.json
```

The index command writes a resumable SQLite gallery; the parallel command writes an exact deduplicated `candidate_manifest.tsv`, raw candidates, per-query summaries, `evaluation.json`, `sweep.json`, and `sharded_benchmark.json`. The index is hard linked into the parallel run on the same volume. The 5% gallery was built with the 10,000-query configuration, including all true targets of that selected sample. The reported 1,000 queries are a deterministic subset of those 10,000, so their true targets are present in the gallery. Retrieval must still find them. This is an evaluation-only sampled gallery; recall may fall against the full 10.32 million secondary records.

The candidate manifest is the later pair model's input contract. It includes one row per `(source1_entity_id,candidate_entity_id)`, source, channel membership, per-channel ranks, and scores. The pruning policy preserves each channel's top candidates before filling a per-source cap with reciprocal-rank fusion. `query_summary.jsonl` records raw count and explicit cap-pruned or mandatory-spill counts. A future matcher must score every row in this persisted manifest and never introduce other IDs.

Normalization leaves raw text intact and creates accent-preserving, accent-stripped, token-sorted, terminal-suffix-free, acronym, numeric, and separate local Indic romanization views. Country is an open-set string; the ordinary channels prefer country equality, while a bounded global name channel rescues missing or corrupted country. FTS5 BM25 supplies an external-memory sparse ranker for character n-grams and lexical tokens. This is a measured practical alternative to a full in-memory TF-IDF matrix; it is **not exact TF-IDF cosine**, and the distinction remains a retrieval experiment for the next iteration.

See [E00/E01 results](reports/E00_E01.md) for measured outputs, scale limits, and remaining recall gaps. Experiment decisions and hashes are appended to `experiments.jsonl`. The current run is a diagnostic, not fold-scoped out-of-fold or submission validation.

The full-training candidate run was not attempted: the sampled-gallery query projection alone is about 20 days. Its exact launch commands, for a machine with sufficient time, memory and disk, are:

```powershell
$fullConfig = Get-Content configs/e01_paired_1000.json -Raw | ConvertFrom-Json
$fullConfig.query_count = 2206821
$fullConfig.gallery_fraction = 1.0
$fullConfig | ConvertTo-Json -Depth 10 | Set-Content -Encoding utf8 configs/e01_full_local.json
& $berPython -m ber.cli index --config configs/e01_full_local.json --data ../student_resource/dataset/train --out artifacts/e01_full_gallery
& $berPython -m ber.parallel --config configs/e01_full_local.json --data ../student_resource/dataset/train --gallery-dir artifacts/e01_full_gallery --out artifacts/e01_full_candidates --workers 8
& $berPython -m ber.manifest_validate --out artifacts/e01_full_candidates
```

The full-gallery index streams and resumes from committed checkpoints. The query sharder reuses completed shards on restart, but it holds selected queries and labels in memory while assigning jobs; memory for an all-query invocation has not been measured. The resource report's full-query time and full-index size are linear projections, not promises of completion.

## First LightGBM baseline

Install the exact local dependencies and run the one grouped validation split, then complete test inference:

```powershell
& $berPython -m pip install -r requirements.lock
& $berPython -m ber.fast_blocks --source artifacts/e01_gallery/gallery.sqlite --from-gallery --out artifacts/e02_train_blocks
& $berPython -m ber.baseline_model --data ../student_resource/dataset/train --fold-manifest artifacts/e00_folds/folds_seed17.tsv --index artifacts/e02_train_blocks --out artifacts/e02_baseline --sample 5000
& $berPython -m ber.fast_blocks --source ../student_resource/dataset/test --out artifacts/e02_test_blocks
& $berPython -m ber.parallel_infer --test-dir ../student_resource/dataset/test --index artifacts/e02_test_blocks --model-dir artifacts/e02_baseline --out output --work artifacts/e02_inference --part-queries 5000 --workers 3
& $berPython -m ber.stream_validate --test-dir ../student_resource/dataset/test --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --scored artifacts/e02_inference/scored_pairs.tsv --threshold 0.70 --out artifacts/e02_inference/stream_validation.json
& $berPython -m ber.sharded_validate --test-dir ../student_resource/dataset/test --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --work artifacts/e02_validation_shards --strict ../src/strict_validate.py --official ../student_resource/utils/validate_submission.py --shard-queries 175000 --expected-queries 1732544
```

The sparse index uses the E01 normalization views and preserves source, channel ranks, and scores for each candidate scored by the model. The complete-test index and part files are local ignored artifacts; final `output/` files are ignored so business IDs are not committed. Three inference workers fit the measured machine; six workers failed with a process `MemoryError`. Repeating the parallel command resumes completed parts with the same model, index, input, and part size. The full-file strict validator exceeded memory while parsing 50.3 million candidate pairs, so the last command partitions Source-1/output rows, hard-links the unchanged secondary test files, and runs the supplied strict and official validators on every shard. The preceding full-file streaming check verifies global row coverage, score decisions, and exact candidate/scored-pair equality. See [E02 measured baseline](reports/E02_BASELINE.md) for results and validation limitations.
