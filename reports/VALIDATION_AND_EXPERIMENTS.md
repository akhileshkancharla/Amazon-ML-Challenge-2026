# Validation, oracle analysis and experiment program

This is the predeclared evaluation protocol. No trained-model OOF score, calibration result, confidence interval or leaderboard result is claimed until the corresponding run exists. The audit's deterministic baselines are descriptive diagnostics, not independently selected model validation results.

## Folds and gallery construction

1. Validate every train ID and truth edge. Make a graph containing all source records with supplied positive edges. Union-find connected components. Queries sharing a secondary ID, if any, must remain together.
2. Conservatively merge components for identical **nonempty name+address+country** normalized reference signatures. Do not union on name alone: chains would produce giant artificial components. Add a sensitivity split grouped by suffix-free name plus address numeric/locality signature to test related-branch leakage, without declaring all such records equal.
3. Reserve 10% of components as a fixed local lockbox before feature tuning. Hash `seed=20260925` plus canonical component ID; approximate stratification by query country, singleton, cardinality buckets 0/1/2/3–4/5+, missingness and ambiguity decile. For components spanning strata use count vectors, not just a majority label.
4. On remaining 90%, create five folds, seeds 17 and 43. Sort components by size, then stable seeded hash; greedily assign to the fold minimizing weighted squared relative imbalance of all stratum counts and total query count. Weights: total=1, country=1, singleton=2, cardinality=1, missingness=1. Save the complete assignment manifest; compare per-fold proportions and largest-component fraction.
5. To accelerate initial screening use three folds on a deterministic 100K-component subset, then promote only survivors to full five-fold repeated evaluation. Do not mix the pilot score with full CV averages.
6. For an outer fold V: all learned normalization dictionaries, IDF, training negatives, encoders, quantizers, scalers, calibrators, cardinality and decision policies fit only on T. Validation target gallery contains secondary records belonging to held-out components plus a fixed disjoint shard of unlinked secondary records. Fit gallery contains the complementary records. No held-out component appears in fit pairs.
7. A reduced gallery can make retrieval too easy. Also run a **full-gallery distractor stress test**: index all supplied training secondary text with the fold-fitted retrieval transforms, but use no held-out labels in fitting, and score only V queries. Clearly label this transductive-gallery protocol and report it separately from strict component-disjoint CV. This tests production-sized collision burden; it is not permission to fit IDF on held-out text.
8. Each unlinked secondary record receives a stable hash partition independent of queries. It is not automatically a singleton reference; it can be a useful negative/distractor. Never copy true secondary aliases across fit and validation to increase positive density.
9. Run two country-held-out protocols: fit US→validate India; fit India→validate US. All linked component records follow the held-out country; audit any mixed-country component before partitioning. No France labels exist. Calibrator fallback must be chosen without France score feedback.

**Nested fitting:** outer T itself gets three component folds. Produce inner-OOF base pair scores; train stacks/cardinality using those scores. To assess those meta-models, cross-fit their training and calibration on another inner split. Reserve inner policy-validation components for thresholds/risk parameters. A practical alternative is a three-way T split (base fit 70%, calibration/meta 15%, policy 15%) for the first baseline; rotate roles for finalists. Do not fit a stack and report its score on the same OOF rows used to fit it. After fixing all policies, train outer-fit base models and apply the calibrated meta-pipeline to V. Finally score the untouched lockbox once before release.

## Exact score

```python
def entity_score(truth, prediction):
    truth, prediction = set(truth), set(prediction)
    if len(truth) == 0:
        return float(len(prediction) == 0)
    return 1.25 * len(truth & prediction) / (len(prediction) + .25 * len(truth))

# Verify identical query universes; do not average over only predicted queries.
macro = sum(entity_score(T[q], P[q]) for q in every_validation_query) / N_queries
```

The F0.5 formula weights false positives four times false negatives in its count-form denominator, `1.25 TP/(1.25 TP + FP + .25 FN)`. The supplied “precision 2×” prose is not the numerical implementation. The official example is 5/7 ≈ .714286. Empty-empty=1 is essential. Tests for this and expected utility are included in `tests/test_decision.py`.

Report micro pair precision/recall with explicit zero-denominator conventions (undefined→null), macro per-query precision/recall separately, exact macro F0.5, empty-set accuracy on true singletons, false-singleton rate on nonsingletons, candidate recall, all-links-recovered fraction and reduction ratio. Source-specific F0.5 scores are diagnostics only: averaging S2 and S3 scores is not the official metric. Total-cardinality denominator includes both sources.

## Uncertainty and promotion rule

For each repeat compute the entity-level OOF score over all eligible queries. Give mean/std across fold means, worst fold, repeat means and pooled entity score. Repeats use the same entities and are **not independent samples**; never divide repeat variance by sqrt(10) to manufacture a tight interval.

Use paired component bootstrap for baseline-versus-treatment differences: resample complete components 2,000 times, seed 71, weight each component by its number of S1 queries in the resampled numerator/denominator. When each component contains one query, this reduces to query bootstrap. Stratify by country if estimating the observed-country mixture; additionally give country-reweighted stress estimates. Use percentile 2.5/97.5% intervals, noting they condition on trained models and do not cover unknown-France shift. Aggregate each entity's repeated predictions/scores before bootstrap or show each repeat separately. Record seed variability separately.

Promotion: predeclare the single change, require a positive paired lower 95% bound on full repeated CV for expensive additions, no material regression in worst fold, and no >.002 absolute drop in either held-out-country score unless a documented tradeoff is accepted. The .002 tolerance is a proposed operating rule, not a contest rule. For cheap bug fixes or clearly improved blocking, use engineering evidence plus a full regression check. Multiple comparisons require a final untouched lockbox; do not reinterpret every nominal 95% interval as family-wise certainty.

Required segment report columns: segment definition, query count, truth edge count, predicted count, TP/FP/FN, macro F0.5, candidate edge recall, singleton accuracy, mean cardinality, candidate oracle, prefix oracle, calibrated acceptance precision, bootstrap CI. Segment by country; source; truth cardinality 0/1/2/3–4/5+; blank fields; short-name decile; normalized-name frequency; candidate burden decile; contradiction flags; exact/nearly-exact evidence; Unicode/accents; and source overlap.

## Ten oracle diagnostics

1. **Perfect candidate scorer:** output `Y_i∩C_i`. For t>0, c recovered truths, oracle=`1.25c/(c+.25t)`; singleton oracle=1. Averaging c/t alone is not this ceiling.
2. **Oracle global threshold:** sweep all distinct validation scores (ties grouped), update affected entity scores incrementally; include all-empty. Fit/evaluate on same validation labels only as a diagnostic upper bound for this fixed score family, never deploy its apparent gain as unbiased CV.
3. **Oracle source thresholds:** evaluate a predeclared 101×101 quantile grid for S2/S3 with incremental cached per-query TP/FP counts. Call it a **grid oracle**, not a proven continuous optimum. For a small sample exhaust all unique boundaries and report discretization gap.
4. **Oracle shared top-k:** choose one k for all queries over 0..cap, under frozen ranking; add source-specific k2/k3 grid as a separate policy family. Compare a learned k policy evaluated on outer folds.
5. **Oracle per-entity prefix:** maximum true score over all prefixes including empty for each query. This upper-bounds any decoder restricted to that fixed order; it does not upper-bound arbitrary re-ranked sets.
6. **Blocking loss:** 1−candidate oracle. This is an optimistic label-based ceiling, not a theorem that all supplied labels are identifiable from features.
7. **Ranking loss:** candidate oracle−prefix oracle under a stated fixed ranking. Use full candidate count, not a top-12 cap, then report cap loss separately.
8. **Calibration effect:** compare the exact same ranking/decision policy using raw versus cross-fitted calibrated scores; report Brier/logloss and score delta. A unique additive “calibration loss” is not identifiable because calibration and decoding interact; oracle threshold gaps are not pure calibration loss.
9. **Decoder gap:** prefix oracle−deployed for fixed-prefix decoders, or candidate oracle−deployed for general sets. Compare independent utility, cardinality-conditioned utility, risk-adjusted utility and learned policy on the same outer rows. Do not add overlapping oracle gaps together.
10. **Singleton loss:** `N_singleton/N_total * (1−singleton_accuracy)`, an exact contribution to total loss. Also report losses among true nonempty queries. Empty-only baseline equals singleton prevalence.

Compute every oracle after each candidate or ranking change. If perfect candidate score is low, decoder work cannot recover missing IDs. If candidate oracle≈prefix oracle but deployed is lower, prioritize calibrated cardinality/decision policies. If singleton loss dominates, inspect high-name/contradictory-address negatives and calibration; do not simply increase a threshold based on leaderboard.

## What “within 0.001% of theoretical best” could mean

An absolute 0.001 percentage-point gap on a [0,1] score is `1e−5`. A relative 0.001% gap is `1e−5 * optimum`; the optimum is unknown. The supplied finite labels define oracle ceilings for a candidate/ranking family, not a learnable Bayes optimum. At 2.2M references, one full-score query changes the mean by about 4.53e−7, so 1e−5 is roughly 22 full-score query equivalents. At smaller validation/public subsets it is fewer. Label ambiguity and country shift can dominate that tolerance.

Operational targets: candidate oracle gap, deploy-to-policy-oracle gap, paired CI width, worst-country robustness, and repeated-seed stability. A score increase smaller than measurement uncertainty is unresolved, not proof of optimality. Report a ceiling interval if candidate-recall auditing is sampled. Never promise top 30 or a gap to an unknowable theoretical best.

## Evidence matrix and ranked experiments

CPU units below mean a proposed 32-core run; GPU means one 24–48 GB device. Benefits are hypotheses, not fabricated effect sizes. Quantitative opportunity bounds come from measured oracle gaps. `Actual`, `CI`, `public`, `artifact`, `checksum` remain null until a run produces them.

| ID / group | Technique / controlled hypothesis | Supporting evidence | Expected benefit / main risk | Compute / difficulty | License/compliance | Promotion |
|---|---|---|---|---|---|---|
| E00 essential | Integrity, exact score, grouped folds, empty/exact baselines | Supplied rules, local audit | Prevent invalid evaluation; hash collision/label assumptions | CPU low / low | Local data, original code | Required |
| E01 essential | Sparse multi-channel retrieval with script-transliteration ablation vs name-only | [WDC Block](https://webdatacommons.org/largescaleproductcorpus/wdc-block/), measured Devanagari/ASCII mismatch | Recover address/name noise and script differences; huge common-token blocks | CPU 1–12h / medium | Permitted local indexes and generic text transforms | Reach recall gate and measure ceiling |
| E02 essential | Feature-rich LightGBM vs sparse linear model, same candidates | [Foursquare code](https://github.com/TakoiHirokazu/Kaggle-Foursquare-Location-Matching) | Strong similarity interactions; sampling bias | CPU .5–4h/fold / medium | MIT final model | Establish conservative baseline |
| E03 high confidence | Add explicit numeric/rare-token contradictions | Audit repeated names; precision-heavy objective | Reduce false merges; parser errors | CPU +10–30% / low | No gazetteer | Paired gain; inspect positive contradiction violations |
| E04 high confidence | One inner-OOF hard-negative round | [WDC Products](https://arxiv.org/abs/2301.09521), classifier error analysis | Reduce realistic false positives; contaminate folds if careless | CPU 1–2 baseline runs / medium | Supplied labels only | Gain in ambiguity/singletons and overall |
| E05 high confidence | Platt vs beta vs isotonic, identical raw scores | [Beta calibration](https://proceedings.mlr.press/v54/kull17a.html) | Better acceptance utility; country shift | CPU minutes / medium | Local OOF | Score and high-score reliability improve |
| E06 high upside | Cardinality-conditioned utility vs nested threshold | [GFM](https://papers.nips.cc/paper_files/paper/2011/hash/71ad16ad2c4d81f348082ff6c4b20768-Abstract.html) | Close decision gap; incoherent probabilities | CPU .5–3h / high | Original code | Survive all folds and singleton ablation |
| E07 high confidence conditional | Ownership proposal optimization vs independent decisions | Full train graph audit | Resolve secondary collisions; false exclusivity | CPU small components / medium | Local graph only | Only if graph and OOF support |
| E08 high upside | E5-small retrieval union, same downstream model | [E5 report](https://arxiv.org/abs/2402.05672), SC-Block | Recover sparse misses; semantic false friends | GPU 2–20h encoding / medium-high | MIT pinned weights | Gain in candidate oracle per extra million pairs |
| E09 high upside | Train supervised contrastive retriever on fit components | [SC-Block](https://arxiv.org/abs/2303.03132) | Smaller candidates at fixed recall; domain overfit | GPU 2–12h + reindex / high | Independent MIT implementation/backbone | Improve held-out country recall too |
| E10 high upside | MiniLM reranking of uncertain pairs | [Ditto](https://arxiv.org/abs/2004.00584) | Resolve hard aliases; latency/digit errors | GPU 2–12h train + measured inference / high | MIT checkpoint gate | Positive paired CI vs added cost |
| E11 high confidence conditional | CatBoost/XGBoost complementary blend | Foursquare multi-model evidence | Reduce different errors; correlated models add nothing | 1–3× booster cost / medium | Apache-2.0 | Error-complementarity and nested-CV gain |
| E12 high upside | Two-branch contradiction model vs one booster | Original proposal motivated by errors | Focus veto evidence; redundant calibration | ~2× booster / medium | Original model | Remove if monolithic model matches it |
| E13 high upside | DeepSets then set transformer vs summary booster | [Deep Sets](https://arxiv.org/abs/1703.06114) | Learn alias dependence; overfit/truncation | GPU 1–8h / high | Original, license-gated dependencies | Require significant repeated gain |
| E14 high confidence | Country-invariant perturbations and fallback calibration | [WDC unseen entities](https://arxiv.org/abs/2301.09521), local drift | Robustness; synthetic noise mismatch | +20–100% training / medium | Supplied data only | Worst-country improvement without mixed-CV loss |
| R01 reject | External registries/geocoding/entity APIs/hosted record resolution | Supplied prohibition | Disqualification | Irrelevant | Prohibited | Never |
| R02 reject by default | LLM on every pair or end-to-end all-pairs transformer | Scale calculation, [2026 distillation study](https://arxiv.org/abs/2606.28823) | Large cost without local evidence; wrong identity prior | Extreme / high | Only local ≤8B MIT/Apache potentially eligible | Reconsider only tiny controlled residual experiment |
| R03 reject by default | GNN and unrestricted transitive closure | No supplied graph beyond noisy candidates | Can propagate one false merge broadly | High / high | Local graph possible, but unproven | Only after calibrated local models plateau |
| R04 reject | ID/order memorization, fixed one-match/source, hard US/India filtering | Rules and leakage risks | Invalid assumptions and shift | Cheap / low | Violates robustness/scope | Never without evidence; IDs excluded regardless |

Maintain three versioned pointers: `stable` (E02+only reliable fixes), `best_validated` (full promotion gate), `experimental` (never replaces stable automatically). Each points to immutable config, data hashes, feature/candidate hashes, model bundle, environment lock, code hash, OOF report and two output hashes. A version pointer is not evidence of model quality.

Experiment ledger columns are supplied in `experiments.csv`: ID, hypothesis, controlled change, compute, CV mean/std/worst, segment file, expected opportunity bound, actual paired delta, CI bounds, public score, decision, config/code/artifact version and matching/candidate SHA256. Fill measured values only; preserve failed and rejected runs.

## Active error analysis

After each promoted stage, inspect a fixed 200-query sample drawn only from inner validation: 50 worst singleton false merges, 50 highest-loss nonsingletons, 50 blocking misses and 50 uncertain/random controls, stratified country/source. Review supplied record text side by side locally. Tag typo, abbreviation, missing address, branch conflict, numeric role error, alias, country conflict, probable label ambiguity. Freeze review set for two iterations, then refresh with disjoint queries. Do not hand-edit held-out/test predictions; convert consistent findings into train-fold rules/features and validate globally. Never resolve a disputed identity with external search.

## Submission policy

Upload only matching_results.tsv to the portal; retain candidate TSV for every version and include it in final ZIP. This work does not upload anything. Follow the portal's actual quota/deadline if provided; the supplied statement gives no numeric daily limit, so none is invented.

Pre-register each submission's hypothesis, predicted segments affected and local acceptance evidence. Use one stable reference, then major validated changes (new blocker, new model family, new decoder), not a threshold lottery. If public improves while repeated CV or held-out-country deteriorates, retest locally; do not automatically promote. If public worsens, compare output diffs and cardinality/singleton changes before concluding local validation is wrong. Do not infer individual test labels from public-score deltas. Public/private composition is unknown; maintain a robust model rather than estimating France thresholds from public feedback. Rationale: [Blum and Hardt, The Ladder](https://proceedings.mlr.press/v37/blum15.html).

For each result append date, exact checksum, public score and difference from previous version; attribute the model change to blocking/ranking/calibration/singleton/global/domain changes with local evidence. Public performance is supporting evidence, not a substitute for that attribution. Select final version primarily by predeclared local criteria and document any exception. Archive all artifacts and rerun from a clean environment before packaging.
