# Implementation-ready architecture

All hyperparameters, targets, resource budgets and expected benefits below are **proposals**, not measured competition performance. Supporting research and licenses are in [the dossier](RESEARCH_DOSSIER.md). Full-data measurements are in [the audit](DATASET_FINDINGS.md). No architectural component is promoted merely because a paper or adjacent competition used it.

```mermaid
flowchart TD
 A[Supplied TSVs and train labels] --> B[Integrity checks and component folds]
 B --> C[Raw and non-destructive text views]
 C --> D[Per-source sparse retrieval and exact keys]
 C --> E[Optional multilingual dense retrieval]
 D --> F[Union, deduplicate, recall-tested cap]
 E --> F
 F --> G[Immutable final candidate manifest]
 G --> H[Pair features and LightGBM]
 G --> I[Optional compact cross-encoder]
 H --> J[Cross-fitted calibration and ensemble]
 I --> J
 J --> K[Neighborhood cardinality and missing-match model]
 K --> L[Expected F0.5 set decisions]
 L --> M[Validated ownership conflict resolution]
 M --> N[Matching TSV and exact candidate TSV]
 N --> O[Strict checks, official validator, hashes]
```

## A. Text views

One normalized record table keyed by immutable original `entity_id`; source derived from prefix, validated against file. Country is a Unicode string, never an enumeration restricted to train countries. Never use numeric ID, row position or file offset as model features.

| View | Deterministic definition | Helps / danger |
|---|---|---|
| raw | Original Unicode strings, including punctuation | Audit trail; necessary for ambiguity and number parsing |
| nfkc_casefold | NFKC, Unicode casefold, collapse whitespace | Width/case differences; compatibility normalization can conflate symbols |
| accent_preserving | Above plus Unicode punctuation → spaces | Main lexical representation; apostrophe splitting can fragment names |
| accent_stripped | NFD then remove combining marks, NFC | French accents; never replace the preserving view |
| transliteration | Add ICU `Any-Latin; Latin-ASCII` as a separate retrieval view, pin transform version; alternatively fit a character transliterator solely on fit-fold positive variants | Audit observes substantial Devanagari in secondary records versus ASCII reference names. Generic script transforms are not identity lookup; preserve raw text and do not use an external business/translation dictionary. Accent removal alone is not full transliteration |
| token_sorted | Sort tokens, preserve multiplicities | Reordering; loses compositional meaning |
| suffix_standard | Terminal sequences only: corp/corporation→corp; inc/incorporated→inc; ltd/limited→ltd; pvt/private→pvt | Based on supplied statement and training examples; never replace interior words unconditionally |
| suffix_removed | Remove only recognized terminal legal sequence; retain removed-token flags | Alias retrieval; generic residual names cause false positives |
| char ngrams | Boundary-marked 3–5 grams; separate name/address fields | Typos and glued words; common fragments flood blocks |
| word ngrams | Unigrams and bigrams, fold-fitted IDF | Rare lexical evidence; long addresses dominate unless field-normalized |
| numeric | Ordered spans, multiset, leading span, digit-count/length and optional parse-role confidence | House/unit/postal agreement; missing or reassigned roles are not hard contradictions |
| rare tokens | Top 3 non-suffix tokens by training-fold IDF per field | Selective blockers; do not learn rare dictionary from validation labels |
| acronym | Initials of all tokens and suffix-free tokens separately | Initialisms; short acronyms have collisions |

Do not stem business names, remove all numbers, globally map `st` to `street` (could mean saint), or strip all legal words from the only representation. Keep `&`/`and` as an additional view, not a replacement. Country labels get only whitespace/case normalization for equality; retain original labels for reports. Suffix list expansion is a controlled train-fold transformation, not external French business enrichment. ICU's [generic transforms](https://unicode-org.github.io/icu/userguide/transforms/general/) and [Unicode license with notices](https://github.com/unicode-org/icu/blob/main/LICENSE) were checked; ICU is a text-processing dependency, not the final ML model. Archive its exact version/license. Treat romanization as a noisy additional view: conventional business spellings need not match deterministic romanization.

## B. Candidate generation

Build separate S2 and S3 indexes. Primary retrieval is country-equal or country-missing, with an unrestricted rescue channel so country corruption cannot permanently exclude a match. Enumerate observed countries dynamically. These are initial quotas **per secondary source**, swept on validation at k={10,20,40,80,160} where applicable:

| Channel | Index / query | Initial k or cap |
|---|---|---:|
| N | Name character 3–5 gram TF-IDF cosine, sparse inverted index / block-max top-k | 40 |
| A | Address character 3–5 gram TF-IDF | 30 |
| W | Word BM25, combined name/address, field weights 2:1 | 30 |
| S | Suffix-free token-sorted name, char grams | 20 |
| T | Transliterated name and address char grams, separate indexes | 30 name + 20 address |
| R | Two rare name tokens, or rare name token + rare address token | 30 per query, reranked by lexical overlap |
| D | Rare name token + digit span; or rare address token + name acronym | 20 |
| X | Exact normalized full signature; exact name plus numeric/locality evidence | 30 initially; oversized blocks retained in a separate spill lane |
| E | Optional E5-small name+address embedding ANN | 30 |
| G | Unrestricted-country name retrieval | 5; increase for blank or conflicting country |

Union by `(query_id,candidate_id)` preserving all channel scores, ranks and masks. Never discard S2 in favor of S3 before measuring recall by source. Initial final cap is 160 per source, keeping exact-key candidates and the best 10 per channel before reciprocal-rank-fusion fill, `sum 1/(60+rank)`. If mandatory candidates exceed cap, spill beyond cap and log it. No hard numeric veto at blocking. Raw quotas can produce ~510–570 pairs/query before deduplication; actual average is a measurement, not 320 by assumption. Candidate pruning is label-free on validation and test, and tuned only on inner folds.

Do not silently drop frequent tokens: skip unselective rare-key postings but retain a character/BM25 route. For empty names, prioritize address channels. For empty addresses, retain name retrieval with stronger decoder uncertainty. For both empty, output an empty candidate list unless another supplied field provides identity evidence; country alone is insufficient.

Gate: ≥99% overall **micro edge recall**, pursue 99.5% if feasible; also macro positive-query recall, all-links-recovered fraction, singleton candidate burden and each country/source stratum. “99.5%” comes from the evaluation target, not a promise. Optimize final candidate-set oracle F0.5, not recall alone. Failed target triggers k/channel expansion and targeted missing-pair diagnosis before expensive model tuning. [SC-Block](https://arxiv.org/abs/2303.03132) motivates testing runtime at fixed recall; it does not establish achievable recall here.

Reduction ratio = `1 - unique_candidate_pairs / (N1*(N2+N3))`; report an additional within-country denominator explicitly, never switch denominators in comparisons. A 99% reduction can still leave far too many pairs at this scale.

Production sparse retrieval must be an inverted top-k engine, not a dense query-by-gallery matrix. Suggested Apache-2.0 Lucene implementation with char-ngram and fielded BM25 indexes; a sparse dot-product implementation is an ablation if it meets memory limits. ANN is FAISS HNSW or IVF/PQ, trained only on fit-fold embeddings; tune ANN recall independently of model recall on a 10K-query exact-search reference. Preserve raw dense cosine as a feature. Hash shards by query only; never truncate gallery by matching query shard.

**Candidate file contract:** materialize immutable final candidate rows before the pair scorer. All candidate rows receive a final scorer value. If a cross-encoder runs only on uncertain pairs, the combined scorer still handles every row via lexical fallback; export that complete scorer input. Never shrink the exported file to neural-only or accepted pairs. Store sorted unique integer pair IDs plus a SHA256 manifest; candidate TSV is serialized from this manifest. Match writer can only select these IDs. A graph-discovered new pair must enter this manifest and be scored before export.

## C. Pair table and evidence model

One row per unique final candidate pair per split/repeat/fold. Required metadata: `query_id`, `candidate_id`, `source` (2/3), `component_id`, `fold`, `repeat`, `retrieval_version`, `feature_version`, `is_positive` (train only), `sampling_probability`, `row_weight`. IDs are join keys only. Float32 features; boolean UInt8; rank UInt16 with absent rank=65535 and separate presence bit. Missing similarities use NaN plus observed flags, never missing=perfect agreement.

| Feature family | Explicit fields |
|---|---|
| Text equality | raw/casefold/accent/sorted/suffix-free equality for each field, nonempty gate |
| Character similarity | normalized Levenshtein, Jaro-Winkler, character 3/4/5 Jaccard and cosine per field/view |
| Token similarity | Jaccard, Dice, overlap/min-size, ordered bigram overlap, token multiplicity overlap, IDF-weighted Jaccard |
| Retrieval | all channel scores and ranks, reciprocal ranks, source-local score z/range statistics, channel-presence mask and count |
| Rare evidence | matched rare token count; matched IDF mass; unmatched maximum-IDF name/address token; frequency of full normalized name |
| Names | acronym equality/containment, suffix agreement/mismatch/removal flags, name length and token-count ratios |
| Numbers | digit multiset Jaccard/exact, shared numeric spans, disjoint span flags, leading-number agreement, role-confidence-weighted building/unit/postal contradictions, number-missing flags |
| Locality | tail-token overlap and rare locality token disagreement; no external gazetteer; ambiguous parsing confidence retained |
| Missingness | each raw field blank/sentinel on each side, pair missingness pattern, Unicode/script flags |
| Cross-field | name-high/address-low; address-high/name-low; rare-name agreement×number contradiction; name in other address and reverse |
| Source/country | source2/source3, country equal/missing/conflict, country unseen relative to fit vocabulary; no raw country one-hot |
| Neighborhood | score/rank gap to next candidate; reverse best-S1 competition score/margin from OOF retrieval/scorers |
| Neural optional | E5 cosine, cross-encoder logit, calibrated probability, inference-present flag, ensemble disagreement |

Precise construction: generate candidates for fit queries against fit-side gallery; label 1 iff candidate belongs to the query's supplied truth set, else 0 under the explicit complete-label assumption. Do not inject missing positives into validation candidates. Missing training positives can be added only to a separate pair-training augmentation table, tagged `forced_positive=1`; never count them as retrieved. Measure with/without such augmentation and exclude retrieval-rank features on forced rows or give absent ranks. Complete-label uncertainty is tracked in the ambiguity review rather than silently relabeling negatives.

Start LightGBM binary logloss: 63 leaves, min_data_in_leaf=200, learning_rate=.05, feature_fraction=.85, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, max_bin=127, up to 2000 rounds with 100-round inner early stopping; CPU deterministic/force_col_wise flags. These are starting settings, not searched optima. Track group macro F0.5 for checkpoints/decoder selection and logloss for calibration. First run 100K query components, then 500K, then full; inspect learning curves before committing to every fold at full scale.

Compare sparse linear logistic regression on pair-cooccurrence plus numeric features, CatBoost depth 6–8, and XGBoost histogram with the same candidate manifests and train sampling. Select by paired outer-entity score difference and runtime, not training accuracy. Drop a booster family if it adds no complementary out-of-fold errors.

Optional cross-encoder: multilingual MiniLM (~117M, MIT card) plus two-class head; serialize `[NAME] ... [ADDRESS] ... [COUNTRY] ...` on each side with explicit missing markers, preserve digits. Start max 192 subwords/pair; allocate each side at least 32 name and 48 address tokens before remainder. Batch 64 with gradient accumulation 2 on a 24-GB GPU, mixed precision, AdamW 2e-5, weight decay .01, 10% warmup, 1–3 epochs on 1–3M stratified hard pairs. Actual batch size depends on measured memory. Tokenizer exception is documented in the [MiniLM card](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384). Keep a raw numeric-feature branch; never ask a language model to recall the business.

## D. Hard-negative loop

All mining happens within outer-fit components. Round 0: keep all retrieved positives, up to 20 negatives/query, including singleton queries. Of sampled negatives allocate 40% top lexical nonmatches, 20% high-name/low-address, 15% high-address/low-name, 15% same-name branch/numeric conflicts, 10% uniform retrieved. Deduplicate and backfill from remaining candidate pool; record inclusion probabilities for stochastic strata. Do not pretend deterministic top-k sampling has nonzero inclusion probability outside its stratum.

Round 1: obtain inner-OOF scores; replace half negative quota with highest-scored false positives, adding reverse-S1 second-best competitors and spelling distractors. Round 2 only if missed error classes remain and repeated validation improves. Include 25% of the previous hard set to prevent forgetting; never mine by outer-validation labels. Positives sharing a component must not become contrastive negatives. Draw synthetic hard nonmatches by swapping address/number spans only within fit folds, label them synthetic and never put them in calibration/validation. Max synthetic share 10%, ablate to zero.

Because hard-negative sampling distorts prevalence, calibrate on **all** candidates of a held-out query sample, not balanced pairs. If training uses inverse selection weights, cap them and report the bias/variance tradeoff. Query weighting `1/n_sampled_query_pairs` is an ablation against unweighted pair logloss; the final objective remains entity macro F0.5.

## E. Contradictions

Baseline: explicit observed-only contradictions inside the boosted classifier. Experiment: positive-evidence booster using similarity/support features, plus negative-evidence booster predicting nonmatch from high-similarity candidates and number/locality disagreement. Use true binary labels, not an invented “true contradiction” label. Fit a small monotonic logistic stack on inner-OOF branch outputs: positive coefficient on match evidence, negative coefficient on nonmatch evidence. Calibrate the stack on separate fit-held-out neighborhoods.

Optional neural multitask auxiliary labels may mark observable digit/locality disagreement, but this predicts disagreement, not semantic nonidentity. A missing postal code is not a veto. A different building number can reflect a typo, unit or relocation. Permit hard vetoes only when validation shows a predeclared rule has sufficiently low positive violation rate with confidence bounds across both countries; otherwise a large learned penalty. Compare false-merge reduction versus recall loss explicitly.

## F. Singleton/cardinality and outside-candidate model

Train a boosted multiclass neighborhood model from **cross-fitted pair scores**. Features: top 1/2/3/5/10 scores per source; top gaps; sum probabilities; Bernoulli score entropy sum; softmax concentration as a separate statistic; counts above .1/.3/.5/.7/.9; channel agreements; two-source support; missingness; contradictions; normalized-view agreement; model-score variance; reverse ownership margins; candidate count and truncation/spill indicators.

Predict total cardinality `M=0,1,...,Mmax` with an explicit tail bucket if needed. Learn Mmax from fit labels; do not assume one match/source. Separately predict candidate-contained cardinality K and missing cardinality R=M−K through a coherent joint distribution `pi[k,r]`. Start K categories 0–12 plus tail, R 0/1/2+; expand based on actual labels and blocker miss distribution. A tail category must be expanded to an empirical fit-fold integer distribution before expected utility; never substitute a class index for its count. Fit class probabilities with multiclass logloss and cross-fitted calibration. `P(M=0)=pi[0,0]`; an empty candidate list does not prove a singleton.

Compare summary booster first, DeepSets second (two 128-wide pair layers, mean/max/sum pooling, 128-wide head), Set Transformer last (two layers, four heads, 32 inducing points, top-64 plus tail summaries). Permutation invariance, not network depth, is the purpose. Neither neural set architecture has demonstrated a gain here; remove it unless the same candidate set and score inputs yield repeated improvements. [Deep Sets](https://arxiv.org/abs/1703.06114), [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html).

## G. Expected-F0.5 decoder: exact objective and estimable approximation

Let Y be the unknown true set, M=|Y| including unretrieved truths, A the proposed predicted set, k=|A|, and T=|A∩Y|. For k>0,

`F0.5(A,Y) = 1.25*T / (k + .25*M)`.

For k=0 the expected score is `P(M=0)` under the supplied singleton convention. A nonempty prediction on a true singleton scores zero.

Define `q[j,m] = P(candidate j is true AND M=m | all local evidence)`. Then

`U(A) = sum(j in A) sum(m>=1) 1.25*q[j,m]/(k+.25*m)`.

For each fixed k compute `w[j,k]` as the inner sum and choose the k candidates with largest w. Compare its sum with the empty score, and choose maximum. This is exact expected-utility maximization for a **given coherent joint distribution**, with no global conflicts. It need not be a prefix of marginal pair probabilities because weights can depend on k. Enumerating only fixed-ranking prefixes is an approximation; compare both. The included `src/decision.py` implements this algebra and is verified against exhaustive small independent-label examples, including blocking misses. Basis: [general F-measure maximization](https://papers.nips.cc/paper_files/paper/2011/hash/71ad16ad2c4d81f348082ff6c4b20768-Abstract.html); beta=.5 adaptation here is our derivation.

**Do not** multiply unrelated pair marginals by P(M=m) and call it exact; q must satisfy consistency, such as sum_j q[j,m]≤mP(M=m), equality when all truths are in candidates. Pair marginals and cardinality alone generally do not determine q.

Implement three increasingly expressive approximations:

1. Conditional-independent Bernoulli pairs, R=0. Compute Poisson-binomial distribution excluding each j, then q[j,m]=p_j P(M_-j=m−1). Empty probability is product(1−p). This gives a transparent reference but underestimates correlation and blocking misses.
2. Cardinality-conditioned weighted subsets. From calibrated p, set positive odds weights `w_j=exp(clip(logit(p_j)/T,-12,12))`. Given K=k and R=r from pi, distribute k truths across candidates with `P(S|K=k) ∝ product(w_j for j in S)`. Inclusion probability is `w_j*e_(k−1)(w_except_j)/e_k(w)`. Elementary symmetric polynomials e are computed with forward/backward **log-space** dynamic programming. Sum `pi[k,r]*inclusion(j,k)` into q[j,k+r]. This is coherent, but its reconstructed marginals may differ from original p; measure that difference and recalibrate the joint model rather than asserting both are preserved.
3. Direct q estimation or low-rank joint head only if 2 fails and labels support it; consistency projection required. More parameters do not establish better domain transfer.

pi support must obey 0≤K≤candidate_count; impossible mass is masked and renormalized. For large candidate lists use a score-based shortlist plus an explicit residual candidate pool in the joint model; candidates omitted from selectable sets still count toward M and remain in candidate_pairs.tsv. Start k_max=min(12,n), expand to all observed fit cardinalities/tail and quantify cap-oracle loss. Never claim the cap is harmless without measurement.

Risk adjustment: average utilities across calibrated fold/seed models; generate union of each model's optimal sets and fixed prefixes, then score every proposal under every member. Choose `mean(U)−lambda*sd(U)` with lambda in {0,.25,.5,1} chosen on inner folds. This is model-disagreement sensitivity, not a formal coverage guarantee. A penalty destroys the simple separability of exact GFM; restrict the proposal pool explicitly and measure its oracle gap. Prefer smaller set on numerical ties. No unconditional singleton preference: a poor empty decision also scores zero when M>0.

## H. Global ownership conflicts

Only activate if the full train graph has no multi-owner secondary IDs and repeated validation supports transfer. This is an empirical hypothesis, not an explicit submission rule. S1 is deduplicated but noisy supplied labels may still contradict exclusivity.

Generate per-query proposal sets (empty, threshold set, utility sets, alternatives removing each contested ID). For each connected conflict component solve `max sum_i,sum_a utility[i,a]*z[i,a]`, subject to one proposal/query and `sum_(i,a containing j) z[i,a]≤1` for every secondary j. Include empty choice and use entity expected F0.5 as utility, not sum pair logodds. For small components enumerate/branch-and-bound; for >20 queries use deterministic coordinate improvement and abstain on unresolved near-ties. Report optimality gap or heuristic status. Source1 capacity is unrestricted; Hungarian one-to-one assignment would be wrong.

Recompute entity utility after removals. Reverse-best margin and contradiction evidence already enter probabilities; do not double-count penalties blindly. Disable if validation deteriorates or true conflicts exist. Blind transitive closure is rejected: a shared chain name can merge different branches and inflate false positives.

## I. Unseen-country robustness

US→India and India→US evaluation independently of mixed-country CV; neither is an estimate of French performance. France has no labels and only unsupervised drift reports are allowed. Retain character/digit evidence, accent-preserving and stripped views, country equality/missing flags and source features. Reject train-country one-hot or country-specific thresholds with an arbitrary France default. Use pooled fallback calibration for unseen countries, selected by held-out-country stress tests.

Perturb only fit positives with punctuation/case changes, abbreviations drawn from supplied train variants, dropped address components, within-field token reordering and accent removal. Some perturbations are identity-destructive (changing arbitrary numbers); reserve those for explicit synthetic-negative tests, not label-preserving augmentation. Stress calibration by source, short names, missing addresses, highest ambiguity decile, and a calibration intercept/temperature grid learned from held-out-country behavior. No French company data, postal gazetteer or lookup.

## J. Calibration and ensembling

Use separate inner cross-fitting for pair training, meta-features, calibration, cardinality and decoder selection. For each outer fold, no outer labels influence any of those fits. Calibration sample consists of full candidate neighborhoods. Compare Platt (logit→logistic), beta (log p and log(1−p)) and isotonic; isotonic needs adequate tail support and can overfit rare high-score bins. Report Brier, logloss, adaptive-bin ECE with counts, observed precision in the acceptance region and singleton calibration. Pair ECE alone is insufficient.

Rank-average is a retrieval/ranking baseline, not a calibrated probability. Probability blends require OOF weights and a post-blend calibrator. Stack with a regularized logistic model only if residual mistakes are complementary on the same query set. Validate learned blend weights on another inner fold, then score outer folds once. Three-fold/seed models may form final ensemble; count retained parameters cumulatively. Drop members that only improve a public score or a single fold. References: [beta calibration](https://proceedings.mlr.press/v54/kull17a.html), [neural calibration](https://arxiv.org/abs/1706.04599).

## Compute and deployment contract

Use 32 CPU cores, 128 GB RAM, 300+ GB scratch and optional 24–48 GB GPU as the planning workstation; this is a budget recommendation, not detected hardware. Local disk available at initial inspection was ~320 GB. Run train and test stages sequentially, release galleries promptly and shard features to avoid filling disk. A 16–32 GB machine can audit with memory-mapped arrays but should not materialize full feature matrices.

For Q queries and average C candidates, pair work is Q*C. At Q=2.2M, C=120 implies 264M rows; 180 float32 features alone occupy ~190 GB uncompressed, excluding IDs/index overhead. Store retrieval metadata separately, generate feature batches of ≤100K pairs, train on sampled negatives and stream inference. At C=320 this becomes >700M rows: treat the cap as a worst-case safeguard, not a target average.

For N=10M records, 384-dim FP16 embeddings occupy 7.68 GB before ANN graph/IDs; FP32 doubles this. ANN overhead is index dependent. Do not embed every fold's entire gallery afresh if the encoder is unchanged; cache by weight+text-view hash, but a fine-tuned fold model requires separate embeddings. Any fitted ANN quantizer is fold-scoped.

Planning estimates, to replace with measured 10K-query timings: audit 10–60 CPU minutes; sparse index/retrieval 1–12 hours; feature extraction/inference 2–24 CPU hours; sampled booster training .5–4 hours/fold; neural fine-tune 2–12 GPU hours; dense corpus encoding 2–20 GPU hours. Broad ranges intentionally reflect unknown hardware and actual candidate count. If a cross-encoder sustains 500 pairs/s, 264M pairs require ~147 GPU hours before overhead; therefore score only an uncertainty subset, e.g. 5M pairs (~2.8 hours at that rate), while retaining lexical scores for all final candidates. Benchmark rather than assume 500/s.

Inference order is frozen: verify inputs → deterministic views → indexes → union/prune → candidate manifest → features → every-row pair scorer → calibration/meta-neighborhoods → utility decoder → conflict policy → full S1 left-join → TSVs → strict validation → official validator → checksums and package. No network calls in this path.
