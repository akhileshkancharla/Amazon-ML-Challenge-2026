# E03 residual candidate retrieval: fixed validation result

## Scope and protocol

This branch starts at `c45b160`. E02's scoring submission and its test output files were not touched. E03 uses the same seed-17 component-grouped fold 0, the same deterministic 5,000-query selection, and the same 5% training gallery with selected true targets forced into that gallery. There are 3,608 training queries, 893 validation queries, 3,088 validation truth edges, and 42 singleton validation queries. Folds 1–4 train the matcher; the fixed lockbox is excluded. No neural model or complete test inference was run.

The [immutable configuration](../configs/e03_residual_retrieval.json), [validation metrics](metrics/e03_residual_validation.json), [channel overlap](metrics/e03_channel_overlap.json), and [saved validation model](../trained/e03_validation_model.txt) preserve the measured run. The configuration records input index, fold, code, audit, metrics, baseline model, and E03 model SHA-256 hashes. The local raw audit is `artifacts/e03_final_v2/missed_true_links.tsv`; the tracked [700-link audit](e03_missed_links.tsv) keeps IDs and classifications without copying supplied business text. Its SHA-256 is `714353a106bee513ace46a279860732f6037f44b3915989ef07bb3756bc7ffb0`.

## Exhaustive E02 candidate-miss audit

E02 retrieved 2,388 of 3,088 truth edges; all 700 other edges appear once in the per-link audit. Categories are deterministic, nonexclusive diagnostics, so proportions can sum above 100%. Each proportion uses 700 as denominator. A match with no rule hit is `other`.

| Category | Missed edges | Proportion |
|---|---:|---:|
| Transliteration or writing-script mismatch | 200 | 28.57% |
| Spelling corruption | 371 | 53.00% |
| Token reordering | 31 | 4.43% |
| Legal-suffix variation | 25 | 3.57% |
| Missing or partial address | 90 | 12.86% |
| Address abbreviation | 159 | 22.71% |
| Strong numeric agreement | 468 | 66.86% |
| Candidate-cap truncation | 131 | 18.71% |
| Weak name but strong address | 88 | 12.57% |
| Weak address but strong name | 86 | 12.29% |
| Source-specific pattern | 47 | 6.71% |
| Other | 17 | 2.43% |

The operational rules are in `e03_experiment.categories`. Script mismatch compares Unicode script views; spelling corruption means a partial name similarity of 0.45–0.90 without matching suffix-free names; reordering and legal suffix use exact normalized sorted/suffix-free views. Missing or partial address includes blanks and strict containment. Address abbreviation checks a small local abbreviation map. Numeric agreement requires at least one shared digit span. Candidate-cap truncation means the truth edge appears when E02's key and source limits are enlarged. Weak name/address categories use 0.60 and 0.75 pair-similarity boundaries. Source-specific pattern records a blank target name or address. These labels are heuristic diagnoses, not manually adjudicated causal explanations. Of the 700 misses, 306 are India and 394 US; 335 are Source-2 and 365 Source-3.

## Label-free weak-query route and ablations

The E02 validation model scores its ordinary candidate neighborhood first. A query is weak if it has no selection at 0.70, best probability below 0.85, fewer than 12 candidates, non-Latin letters, a missing name or address, or ambiguous evidence. Name/address disagreement exceeds 0.35 on the top candidate and applies when its probability is below 0.98; a top-two margin below 0.15 applies when the best probability is below 0.95. The same functions can run from query text, candidate records, and E02 scores at test time without labels. This routes 97/893 validation queries (10.86%). Earlier broad routing sent 886/893 queries and was rejected on cost and false-positive evidence.

Every channel below was tested alone as an addition to E02, on the same 893 queries. Search ran only for the 97 weak queries. Added candidates are deduplicated per query. Runtime is measured serial validation search time on this machine; peak working set is a cumulative process peak at each channel, not the channel's incremental allocation.

| Channel | Recovered truth edges | Oracle macro F0.5 | Added candidates/query | Search seconds | Decision |
|---|---:|---:|---:|---:|---|
| E02 unchanged | 0 | 0.899502 | 0 | — | Baseline |
| Larger E02 block limits | 16 | 0.907891 | 4.114 | 0.37 | Drop: zero unique edges in union |
| Local Unicode transliteration | 90 | 0.936988 | 2.352 | 7.46 | Retain |
| Name character n-grams | 33 | 0.921363 | 2.296 | 12.83 | Drop: one unique edge, 0.000102 oracle |
| Address character n-grams | 93 | 0.936963 | 2.489 | 4.38 | Retain |
| Token-sorted suffix-free name | 3 | 0.902022 | 0.072 | 0.05 | Drop: zero unique edges in union |
| Rare words plus numeric address spans | 59 | 0.923745 | 1.766 | 2.13 | Retain |
| Existing lexical fallback after unresolved | 0 | 0.899502 | 0 | 0.02 | Drop |

The three retained channels each contribute 3–4 unique truth edges to the six-channel union and at least 0.0013 macro oracle in leave-one-out measurement. Dropping the other three loses one truth edge and 0.000102 oracle while reducing added candidates from 12.122 to 6.183 per query. The retained union recovers **104** E02 candidate misses. It retrieves **2,492/3,088** truth edges, yielding **0.806995 candidate recall** and **0.943240 candidate-oracle macro F0.5**. Channel-specific and union country/source recall are in the metrics JSON. The existing lexical FTS implementation is called only for weak unresolved queries; the fallback is called only if preceding channels add no new candidate. The three retained channels reuse that indexed search implementation over the sampled validation gallery.

## Existing LightGBM retrained with expanded hard negatives

The same 120-round LightGBM binary architecture was retrained on folds 1–4. Residual candidates were added through the label-free weak route; every retrieved positive and up to 50 ranked hard negatives per training query were kept. The existing 37 pair features were extended with seven residual-channel indicators and two locally transliterated similarity features. The threshold grid remained 0.01–0.99, with 0.60 selected on validation. At the unchanged E02 threshold 0.70, E03 still scores 0.917711 macro F0.5.

| Measure | E02 | E03 | Change |
|---|---:|---:|---:|
| Macro F0.5 | 0.881817 | **0.920263** | +0.038447 |
| Pair precision | 0.986418 | **0.980186** | −0.006232 |
| Pair recall | 0.752591 | **0.784974** | +0.032383 |
| Candidate recall | 0.773316 | **0.806995** | +0.033679 |
| Candidate oracle macro F0.5 | 0.899502 | **0.943240** | +0.043738 |
| Singleton accuracy | 42/42 | **42/42** | unchanged |
| India macro F0.5 | 0.850871 | **0.908803** | +0.057932 |
| India precision / recall | 0.981380 / 0.728455 | **0.968876 / 0.784553** | — |
| US macro F0.5 | 0.903308 | **0.928223** | +0.024914 |
| US precision / recall | 0.989605 / 0.768568 | **0.987813 / 0.785253** | — |

Candidate recall by country rises from 0.751220 to 0.809756 in India and from 0.787944 to 0.805167 in the US. Source-2 candidate recall rises from 0.775770 to 0.809906; Source-3 rises from 0.771016 to 0.804266. Retrained Source-2 precision/recall are 0.980913/0.791165; Source-3 are 0.979495/0.779172. The validation run took **255.77 s**, including audit, seven ablations, retraining and scoring. Its peak process working set was **722,206,720 bytes**. Retained-channel search alone took 13.97 s for 97 weak queries on the sampled gallery. Eight focused repository tests passed.

The score is a fixed-fold diagnostic, not a leaderboard estimate: true targets were forced into the 5% gallery, channels and the 0.60 threshold were chosen on the reported validation labels, and no France validation labels exist. The E02 model that gates training queries is fit on those training queries, whereas validation and future test gating are out of sample. Full-gallery search latency and candidate volume remain unmeasured. No E03 complete-test output was produced.

## Decision

Keep the three-channel residual retriever and retrained validation model as the E03 candidate for a later delta inference. Do not replace the E02 submission while it is scoring. The measured gain is large enough to justify the next bounded test of the proposed inference path, with the full-gallery and threshold risks explicitly unresolved.
