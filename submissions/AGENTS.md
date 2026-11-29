# Repository instructions

Build a reproducible, rules-compliant entity-resolution pipeline for the supplied Amazon ML Challenge 2026 dataset.

## Authoritative inputs

Read the relevant documents in `../reports/` before implementing a stage. The supplied problem statement, dataset, and validator under `../student_resource/` are authoritative for competition rules.

Never send supplied business names, addresses, IDs, rows, embeddings, or predictions to an external service. Do not use registries, search engines, maps, geocoders, hosted entity-resolution services, remote embedding APIs, or external identity data. General methodological research is allowed, but competition records must remain local.

## Engineering rules

- Use entity-component grouped validation. Never split linked records across train and validation.
- Fit vocabularies, IDF statistics, calibration, hard-negative mining, and thresholds inside the appropriate training fold.
- Score the exact macro per-Source-1 F0.5 metric, including the special empty/empty singleton score of 1.
- Treat country as an open-set string. Do not hardcode only US and India.
- Do not use IDs, row order, or file offsets as predictive features.
- Stream large intermediate data and use bounded memory. The full dataset contains more than 24 million records.
- Every experiment must have an immutable config, data/code hashes, measurements, and a decision in the experiment ledger.
- Distinguish measured results from proposals in reports and code comments.
- Keep final matches a subset of the exact persisted candidate manifest scored by the matcher.
- Run strict validation and the supplied validator before treating output as submission-ready.
- Use only license-compatible final models and keep the total retained model parameters within the competition limit.

## Development sequence

Implement and validate one stage at a time:

1. E00 integrity, metric, grouping, folds, and baselines.
2. E01 sparse multi-view candidate retrieval and oracle analysis.
3. E02 feature-rich LightGBM baseline.
4. E03 numeric and address contradiction features.
5. E04 out-of-fold hard-negative mining.
6. E05 calibration.
7. E06 cardinality-aware expected-F0.5 decoding.
8. Later dense retrieval, neural reranking, and ensembles only after measured oracle gaps justify them.

Do not implement later stages merely to make the repository appear complete. Finish, test, benchmark, and document the active milestone first.

## Completion standard

For every task, inspect the existing implementation, make the requested changes, run focused tests, run a representative data smoke test, and update documentation and experiment metadata. Continue until the requested milestone is working end to end or a concrete resource limitation has been measured and documented.

