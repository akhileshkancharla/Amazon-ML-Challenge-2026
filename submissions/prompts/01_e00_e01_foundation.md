# Build prompt: E00 and E01 foundation

You are the lead ML engineer implementing the first production milestone of a large-scale business entity-resolution competition solution.

Work inside this repository and persist until the milestone is complete. Read `AGENTS.md`, then read the relevant parent documents:

- `../reports/STRATEGY.md`
- `../reports/DATASET_FINDINGS.md`
- `../reports/ARCHITECTURE.md`
- `../reports/VALIDATION_AND_EXPERIMENTS.md`
- `../reports/IMPLEMENTATION_BLUEPRINT.md`
- `../student_resource/README.md`
- `../student_resource/utils/validate_submission.py`

The supplied data is in `../student_resource/dataset/`. Do not perform external lookup or send any supplied record to a remote service.

## Objective

Implement E00 and E01 end to end: a trustworthy evaluation foundation and scalable multi-view candidate-generation system. Do not implement neural retrieval, the final pair classifier, or leaderboard inference in this task.

## Required implementation

1. Create a clean Python package, pinned environment file, typed configuration, deterministic seeds, command-line entry points, and focused tests.
2. Implement exact competition parsing with explicit tab separators and literal empty-field preservation.
3. Implement the exact macro per-entity F0.5 metric. Empty truth plus empty prediction must score 1; empty truth plus any prediction must score 0.
4. Build connected entity components from training truth and generate reproducible grouped folds. Keep linked records and their Source 1 entity together. Produce fold manifests and validation checks proving there is no component leakage.
5. Implement non-destructive normalization views for names and addresses: Unicode normalization, case folding, punctuation/space normalization, accent-preserving and accent-stripped forms, token-sorted forms, controlled terminal legal-suffix handling, character n-grams, numeric spans, acronyms, and transliteration as a separate view when an allowed local dependency is available.
6. Implement separate Source 2 and Source 3 sparse retrieval indexes with a union of:
   - name character n-gram TF-IDF;
   - address character n-gram TF-IDF;
   - combined name/address lexical retrieval;
   - suffix-free name retrieval;
   - transliterated retrieval;
   - rare-token blocking;
   - rare-token plus numeric-signature blocking;
   - exact normalized keys;
   - a small unrestricted-country rescue channel.
7. Treat country dynamically as an open-set string. Prefer same-country retrieval while retaining a bounded rescue path for missing or corrupted country values.
8. Persist one deduplicated candidate manifest keyed by `(source1_entity_id, candidate_entity_id)` with source, channel membership, channel ranks, and retrieval scores. This manifest must be the exact input contract for the later pair model.
9. Add a deterministic pruning policy that preserves each channel's strongest candidates before applying a total cap. Never silently drop candidates without recording the reason.
10. Implement candidate evaluation containing:
    - true-edge recall;
    - percentage of Source 1 entities for which all true matches were retrieved;
    - candidate count mean and percentiles;
    - reduction ratio;
    - perfect-candidate-scorer macro F0.5;
    - metrics by country, Source 2/Source 3, cardinality, missing fields, and detected script;
    - missed-link samples for local inspection;
    - runtime, peak memory, disk use, and projected full-run cost.
11. Provide a parameter sweep for channel top-k and total cap. Select a conservative configuration from measured recall-versus-cost results rather than assuming the proposal in `../configs/baseline.json` is optimal.
12. Update an append-only experiment ledger with exact configuration, code hash, artifact hashes, measurements, and keep/reject decision.

## Scale and execution

The dataset contains over 24 million records. Start with unit tests and a deterministic tiny fixture, then benchmark approximately 10,000 Source 1 queries against realistically sized galleries. Use the benchmark to choose streaming, sharding, sparse matrix, and cache designs before attempting a full run.

Avoid quadratic all-pairs computation. Avoid materializing hundreds of millions of Python objects. Prefer memory-mapped or columnar artifacts and batch processing. Resume safely after interruption.

If the full run exceeds available resources, do not stop at a vague warning. Measure the bottleneck, preserve the working implementation, estimate required resources, and implement the strongest feasible sharded or external-memory alternative.

## Acceptance gates

The milestone is complete only when:

- focused tests pass;
- parsing and folds pass integrity checks;
- a representative end-to-end smoke run succeeds;
- benchmark measurements are recorded;
- the full training candidate evaluation has been run if resources allow;
- candidate artifacts can be reproduced from configuration;
- all reported figures are generated from saved machine-readable artifacts;
- documentation contains exact commands and observed results;
- no result is represented as measured when it is merely proposed.

Target at least 99% true-edge candidate recall and preferably 99.5%, but report the actual result. Do not manipulate validation or hide missed links to satisfy the target.

At completion, report the measured candidate ceiling, average and tail candidate burden, runtime/resource requirements, largest recall gaps, and the exact next experiment. Do not claim a leaderboard-ready solution until the later matcher and inference stages exist.

