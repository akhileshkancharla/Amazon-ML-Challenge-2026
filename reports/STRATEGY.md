# Business Entity Resolution: research and implementation program

Prepared 25 September 2026 from the supplied student-resource archive and complete pasted problem statement. This document follows the requested deliverable order. Detailed specifications are linked at each section; measured results are kept separate from proposals.

## 1. Executive conclusion

Recommend **high-recall multi-view sparse retrieval → engineered similarity/contradiction features → LightGBM → cross-fitted calibration and cardinality → entity-level F0.5 decisions**, with optional multilingual retrieval and compact cross-encoder reranking only after ablations prove their value. Global secondary-record ownership resolution is conditional on the train graph and held-out improvements. This design targets the actual failure modes: lost candidate links, same-name different-branch false merges, singleton mistakes and unseen-country shift.

The most transferable adjacent evidence is staged retrieval plus boosted/neural evidence in [Foursquare's author-reported first-place code](https://github.com/TakoiHirokazu/Kaggle-Foursquare-Location-Matching), contrastive blocking evaluated at fixed recall in [SC-Block](https://arxiv.org/abs/2303.03132), and entity/cardinality-aware decision theory in [F-measure maximization](https://papers.nips.cc/paper_files/paper/2011/hash/71ad16ad2c4d81f348082ff6c4b20768-Abstract.html). None proves top-30 performance on this data.

Largest uncertainties: sparse candidate recall at the real gallery size; whether labels distinguish branches consistently; France's unobserved label distribution; calibration of singleton/cardinality predictions; and available training hardware. The raw data is large enough that feature materialization and exhaustive neural pair scoring can dominate the project. Do not start with an 8B LLM merely because it fits the parameter ceiling.

Three highest-value experiments:

1. **Recall-versus-cost curve for a sparse union including transliteration**, at full distractor-gallery scale, including exact candidate-oracle F0.5 and recall by source/country/script. Devanagari secondary names versus ASCII Indian reference names make this an immediate requirement to test.
2. **Feature-rich boosted baseline with hard negatives and numeric contradictions**, evaluated on component-held-out folds and both held-out-country directions.
3. **Nested comparison of calibrated thresholds versus cardinality-conditioned expected F0.5**, including singleton loss and policy-oracle gap.

Measured audit: 24,229,173 source records; 2,206,821 training references; 1,732,544 test references including 259,452 French references. Training has 7,638,365 links, 5.5848% singletons and 80.4799% two-secondary-source support. No labeled secondary ownership conflicts or country-crossing true links were found. Exact normalized name-or-address retrieval recovers only 28.8043% of true edges, with a perfect-candidate-scorer ceiling of .518766. A strict full-signature matcher scores .082999, versus .055848 for all-empty. These fixed-rule diagnostics establish why retrieval work precedes decoder sophistication; they are not learned-model OOF results. See [audit evidence](DATASET_FINDINGS.md).

The delivered work is a completed research/design package with audit and decision reference utilities. Full learned-model training, repeated OOF experiments and portal submissions are future execution steps; their results are explicitly unmeasured.

## 2. Rule and compliance summary

Authority: supplied [problem statement/README](../student_resource/README.md), supplied [validator](../student_resource/utils/validate_submission.py), and pasted problem statement (which additionally includes platform participation guidelines). Where helper behavior conflicts with the written rules, obey the stricter written rule.

| Requirement / rejection or review risk | Required implementation / check |
|---|---|
| Inputs and both outputs are tab-separated | Explicit UTF-8 TSV parsing, `sep='\t'`, preserve literal text rather than automatic NA conversion |
| Source1 is reference; zero/one/many matches across S2/S3 | No exactly-one or one-per-source assumption; full S1 universe retained |
| Country is open-set; France appears only in test | Dynamic country handling, all labels included, no train-country-only filtering/one-hot schema |
| Matching header exactly `source1_entity_id`, `matched_entity_ids` | Exact header check, single tab, comma-separated unquoted ID lists |
| One row per test S1; missing/duplicate rows rejected | Compare row count and ID set to source1; enforce uniqueness and no extra query IDs |
| Empty field for singleton prediction | Write trailing tab plus newline, not `[]`, `None`, `nan` or a quoted string |
| Only real test S2/S3 IDs; no S1 self IDs or duplicate list entries | Validate source prefix, membership, within-row uniqueness, no whitespace corruption |
| Candidate header `source1_entity_id`, `candidate_entity_ids`; same row/list rules | Independent validation and full S1 left join |
| Candidate file is exact last-stage input to the final matcher | Persist scored-pair manifest; compare exported pair set for equality; final matches must be a subset |
| Portal upload only matching_results.tsv | Preserve both artifacts locally; do not upload candidate TSV as predictions |
| Final ZIP contains both outputs, runnable source under code/business_entity_resolution, README and pinned environment, root methodology template | Packaging manifest and clean reproduction; no omitted tokenizer/model requirements |
| Methodology includes blocking, model/features and relevant details; no page limit | Fill supplied template with actual chosen configuration and measured results |
| Final model MIT or Apache-2.0 and ≤8B parameters | Archive exact code/weight licenses and count all retained parameters; conservative ensemble-total budget |
| No external data lookup or internet augmentation | Offline inference, supplied-data allowlist; no business searches, geocoding, registries, commercial ER APIs, external company/French datasets |
| Any lookup can cause immediate disqualification; code audited | Separate research evidence from training inputs; keep provenance and no remote-encoder path |
| Macro per-S1 F0.5; singleton empty-empty=1, any false singleton match=0 | Exact tested metric; include all S1 queries in denominator; no pair-F1 proxy |
| Public test subset during contest, remaining private subset decides final rank | Predict full test; local validation primary; no per-record score probing |
| Registered teams eligible; organizer/Unstop retain eligibility/authenticity/final judgment | No inferred organizer approval; team/date placeholders filled by team; respect portal controls |
| Platform says no negative marking | Does not override F0.5 false-positive penalties; score remains specified formula |

**Validator discrepancies verified in source:** `--check-ids` is off by default; absent candidate file is a warning; matches outside candidates are warnings; header handling is more permissive than the exact prescribed format. Validator comments also claim nonexistent IDs merely lower score, while the statement says rejection. Use `--check-ids`, require both files and treat all these warnings as failures in the release gate. The official validator is unchanged. A local PASS without provenance does not prove the candidate export equals the scored set.

**Metric precision:** the statement's example is correct (~.714). Its “2×” description is informal: the count denominator assigns FP coefficient 1 and FN .25. Use the formula, not prose-based cost heuristics.

## 3. Research dossier

See [verified sources, dates, authors, techniques, performance evidence, transfer risks and licenses](RESEARCH_DOSSIER.md). No exact-version predecessor winner was verified. Adjacent competitions are explicitly labeled. Unretrievable full write-ups and unverified numeric rankings are not embellished. General algorithm research is permitted by the user; externally resolving supplied businesses is excluded.

## 4. Lessons from repositories

[Actual source-code review](RESEARCH_DOSSIER.md#actual-code-findings) covers three pinned repositories: Ditto, Foursquare and SC-Block. Reusable ideas are field-aware pair serialization, multiple candidate channels, hard pair evidence, grouping by true entities and retrieval/matcher separation. Avoid copied leakage, self-match/transitive logic, remote embedding branches, unverified weight licenses and quadratic dense retrieval. No upstream notebooks were executed.

## 5. Dataset findings

[Full audit and descriptive baselines](DATASET_FINDINGS.md) gives exact source/split/country counts, missingness, duplicates, lengths, Unicode/numeric/suffix patterns, truth cardinality, singleton prevalence, ownership, country consistency, ID/ordering diagnostics and unsupervised train/test drift. Underlying [audit JSON](../artifacts/audit/audit.json), [diagnostics](../artifacts/audit/diagnostics.json) and [audit program](../src/audit.py) are inspectable. Exact-match diagnostics are not claimed as repeated learned-model OOF results.

## 6. Architecture

[Complete module specification and diagram](ARCHITECTURE.md) covers all requested A–J layers: non-destructive views; per-source multi-channel retrieval with quotas/caps; feature schema and pair-table construction; hard-negative loop; contradiction modeling; singleton/cardinality; coherent expected-F0.5 decoder; conditional global conflicts; France robustness; and cross-fitted calibration/ensembles. It includes resource arithmetic and inference provenance.

The decoder's mathematical optimum is conditional on its estimated joint distribution. Unknown dependence and country shift prevent calling it theoretically optimal for the competition. The supplied reference implementation verifies the algebra, not predictive calibration.

## 7. Validation design

[Validation and oracles](VALIDATION_AND_EXPERIMENTS.md) specifies component construction, two repeated five-fold runs, a fixed lockbox, held-out-country tests, fold-scoped learning/mining, nested calibration/policy selection, paired component bootstrap and segment reporting. It defines candidate, threshold, source-threshold, top-k and prefix oracles and explains why calibration/decoder losses cannot always be additively separated.

“Within 0.001%” is replaced with measured oracle gaps and confidence intervals. There is no assertion of an identifiable theoretical best or a guaranteed leaderboard rank.

## 8. Ranked experiment roadmap

[Evidence matrix and E00–E14 roadmap](VALIDATION_AND_EXPERIMENTS.md#evidence-matrix-and-ranked-experiments) ranks essentials, likely improvements, high-upside experiments and rejected ideas. [Experiment ledger](../experiments.csv) records planned hypotheses and leaves unmeasured fields empty. No numerical expected gain is invented; each component's maximum useful opportunity is bounded by its measured oracle gap.

## 9. Submission strategy

[Submission policy](VALIDATION_AND_EXPERIMENTS.md#submission-policy) maintains stable, best-validated and experimental versions, tests major predeclared hypotheses, preserves exact hashes and treats public scores as supporting evidence. No upload, publication, paid compute job or automation has been started. Every final version must reproduce both files from the supplied data and frozen model bundle.

## 10. Implementation blueprint

[Repository structure, module contracts, caching, deterministic seeds, environment policy and exact CLI specification](IMPLEMENTATION_BLUEPRINT.md). Runnable audit/test/validator commands are clearly distinguished from future production CLI commands. The latter are engineering specifications, not stubbed software passed off as a working training pipeline.

## 11. Immediate action plan

**First 48 hours:**

- Hours 0–4: confirm full audit, fix any integrity failures, freeze data hashes and component manifests, test metric/output format on tiny fixtures. Benchmark CPU/RAM/disk and 10K-query retrieval throughput.
- Hours 4–16: sparse/name/address/combined candidate union, sweep k and pruning, audit missed true links locally; establish candidate-oracle and reduction-ratio reports on realistic galleries. Do not train a costly matcher before this gate.
- Hours 16–30: generate streamed pair features; train sparse linear and LightGBM pilot on 100K then 500K components; validate singleton/branch errors and numeric contradictions. Preserve conservative baseline.
- Hours 30–40: one inner-OOF hard-negative round; fit calibration on complete held-out neighborhoods; compare nested global/source thresholds. Expand promising system to full folds as compute allows.
- Hours 40–48: implement cardinality summary model and independent/conditional utility comparison; freeze a locally validated candidate, run strict plus official checks, build reproducible output bundle. Upload only after the team's submission choice; no invented deadline or quota.

**First week:** complete repeated grouped CV and both leave-one-country-out runs; add dense retrieval only if sparse misses justify its cost; compact cross-encoder on residual uncertainty; one complementary booster comparison; paired confidence intervals, ablations, label-ambiguity review and lockbox evaluation. Optimize runtime after measuring actual bottlenecks. If the competition's portal deadline is shorter, prioritize the first 48 hours and the stable model; verify the actual deadline rather than assume a week is available.

**Later optimization, if time remains:** learned blocking at fixed recall, coherent joint-cardinality refinement, small conflict-component optimization and only then DeepSets/set transformer or graph experiments. Stop a branch when it cannot close a material oracle gap or survive repeated validation. Final day: freeze configuration and versions, offline clean-run reproduction, license/parameter review, exact output checksums and completed methodology template. Keep the stable system intact throughout.
