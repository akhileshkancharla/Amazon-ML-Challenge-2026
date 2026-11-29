# Full training-gallery validation and submission decision

## Protocol

The fixed 893 Source 1 queries in grouped fold 0 were replayed against all 10,320,219 training Source 2/3 records (5,034,616 and 5,285,603 respectively). The index uses the same E02 block keys, per-key limit 40, and candidate cap 20 per source as complete test inference. No validation truth target was inserted or promoted by retrieval. The models were trained on folds 1–4; fold 0 labels were used only for evaluation and policy selection. The lockbox remained excluded. This is a full-gallery distractor stress test with target text available for indexing, not a new model fit or an independent test-set estimate.

The sampled-gallery comparator replayed the same queries and models against the prior 547,229-row sampled training gallery. Its target construction included validation truth rows and roughly 5% of other targets. Scores use exact macro per-query F0.5, including the empty/empty singleton case.

## Measured E02 gallery effect

| Measure | Sampled gallery | Full training gallery |
|---|---:|---:|
| E02 candidate pairs | 25,232 | 25,168 |
| Candidates per query | 28.255 | 28.184 |
| True links retrieved / 3,088 | 2,388 | 1,977 |
| Candidate recall | 0.773316 | 0.640220 |
| All links recovered among non-singletons | 0.533490 | 0.330200 |
| Candidate-oracle macro F0.5 | 0.899502 | 0.821898 |
| E02 macro F0.5 at submitted threshold 0.70 | 0.881817 | 0.732961 |
| Pair precision at 0.70 | 0.986418 | 0.861360 |
| Pair recall at 0.70 | 0.752591 | 0.623705 |

The candidate count barely changed because of retrieval limits, while 411 true links disappeared from the candidate sets. The smaller gallery and forced truth inclusion therefore concealed candidate-cap collisions. Full-gallery false candidates also score too confidently: 310 false links are accepted at 0.70; 56 false candidates score at least 0.99. Among full-gallery negatives, the 99th percentile score is 0.8495 overall and 0.9725 for Source 3.

The E02 public leaderboard score is **0.687**. The controlled local gallery replacement lowers the same validation replay by 0.148856 absolute, from 0.881817 to 0.732961 at threshold 0.70. The remaining 0.045961 local-to-public difference cannot be attributed to the gallery alone: public test includes unseen France, a different country mix, and a final E02 model trained on a different role set.

Full-gallery candidate recall is 0.672228 in US and 0.591870 in India; their candidate oracles are 0.853985 and 0.775696. Source 2 recall is 0.637216 and Source 3 recall is 0.643036. At threshold 0.93, Source 2 pair precision/recall are 0.923313/0.604418, while Source 3 are 0.911153/0.604768. Source 3 false candidates have a 0.9725 score at the 99th percentile, versus 0.5265 for Source 2. This is a source-specific overconfidence pattern, not a claim that every high-scoring false pair is a numeric contradiction.

## E02 full-gallery threshold and cardinality diagnosis

The 0.60–0.99 sweep peaks at a global threshold of **0.93**, macro F0.5 **0.753410**, pair precision **0.916994**, recall **0.604598**, and singleton accuracy **29/42 = 0.690476**. At 0.70, singleton accuracy is **24/42 = 0.571429**. US improves from 0.777141 to 0.800713; India improves from 0.669345 to 0.685297. At 0.93, the output averages 2.280 matches per query, still below training truth's roughly 3.46 because candidate recall is only 0.640220.

Choosing a threshold on US alone selects 0.93 and yields 0.685297 on India; choosing on India alone selects 0.93 and yields 0.800713 on US. Source-specific thresholds 0.90/0.92 score 0.753658, a 0.000249 gain over the simpler global rule. A cap of 6 scores 0.753547; cap 5 scores 0.753492. Numeric-conflict rejection scores 0.739681, and every tested margin rule lowers the score. The defensible E02 fallback is a global 0.93 threshold, including unseen countries; the US↔India holdouts agree on it. France remains unlabeled, so this is a stress-tested fallback rather than a France accuracy claim.

## E03 and bounded hybrid

The full training lexical index contains all 10,320,219 targets and occupies 11.13 GB. Its final resumed build invocation took 4,926 seconds, after an earlier partial indexing run; this is not the total wall time. The 893-query E02/E03/hybrid replay took 393 seconds and peaked at 0.473 GB working set. The label-free E02 gate marked 120/893 queries weak (13.44%). E03 adds 7,302 candidate pairs overall, recovering 202 additional true links.

| Full-gallery measure | E02 | E03 | Weak-only hybrid |
|---|---:|---:|---:|
| Candidate recall | 0.640220 | 0.705635 | 0.705635 |
| All links recovered among non-singletons | 0.330200 | 0.401880 | 0.401880 |
| Candidate oracle macro F0.5 | 0.821898 | 0.900089 | 0.900089 |
| Best global threshold in 0.60–0.99 sweep | 0.93 | 0.96 | 0.96 |
| Model macro F0.5 at best threshold | 0.753410 | 0.811996 | 0.806394 |
| Pair precision | 0.916994 | 0.925770 | 0.917014 |
| Pair recall | 0.604598 | 0.642163 | 0.640544 |
| Singleton accuracy | 0.690476 | 0.571429 | 0.571429 |
| US macro F0.5 | 0.800713 | 0.834445 | 0.832121 |
| India macro F0.5 | 0.685297 | 0.779672 | 0.769351 |

At threshold 0.96, E03 Source 2 precision/recall are 0.929195/0.641232 and Source 3 are 0.922592/0.643036. Its full-gallery candidate recall is 0.712594 in US and 0.695122 in India. E03 has a clear local validation gain over E02 in both countries, but the gain is measured on the same fold used for threshold selection and does not establish performance on unseen France.

The paired E03–E02 macro F0.5 gain at their selected thresholds is **0.058587**. Across the 893 grouped components, 117 queries improve, 55 worsen, and 721 are unchanged. A 2,000-replicate component bootstrap gives a conditional 95% interval **[0.040318, 0.075859]**. This interval conditions on the fixed models and threshold choices; it is not an uncertainty interval for unseen France or public test performance.

E03 itself also shows sampled-gallery optimism: its sampled candidate recall 0.806995 and candidate oracle 0.943240 fall to 0.705635 and 0.900089 on the full gallery; its best sampled model score 0.920263 falls to 0.811996. Both iterations therefore need full-gallery evidence for retrieval and policy selection.

The hybrid retains E02 scores on ordinary queries and applies E03 residual retrieval and scoring only to label-free weak queries. Its implementation reproduced the prior sampled-gallery E02 and E03 scores exactly; sampled hybrid F0.5 was 0.920172 at its best threshold, versus 0.920263 for full E03 rescoring. On the realistic gallery, the hybrid gives up 0.005602 F0.5 versus full E03 at their respective best thresholds, but avoids a second model pass on ordinary test queries.

The E03 threshold holdouts select 0.95 from US and 0.97 from India. A conservative unseen-country threshold of 0.97 is the stress-tested fallback. Source thresholds 0.98/0.94 score 0.812484, only 0.000487 above the simple global 0.96 threshold. Numeric rejection and tested margin requirements decrease the score; caps at 5 or 6 do not materially improve it.

## Conditional decision and verification

The complete E03 test lexical index contains all 9,969,589 Source 2/3 test rows and occupies 11.36 GB. A deterministic scan of all 1,732,544 test queries and 50,288,193 preserved E02 candidate scores found 268,643 queries weak under the complete label-free gate (15.506%). The first, faster score-only pass found 232,247; checking best-candidate name/address disagreement added 36,396 queries. The final weak-query distribution is India 169,042, US 72,959, and France 26,642. The 1,000-query benchmark sample was selected by stable query hash from this full weak pool (India 628, US 282, France 90).

The measured residual retrieval benchmark took **2,556.90 seconds for 1,000 weak queries**, 2.55681 seconds/query on average (median 2.17922, p90 4.14053, p99 8.97507). It generated 61.168 candidates per weak query on average and peaked at 434,057,216 bytes working set. At that rate, retrieving all 268,643 weak test queries would take **190.8 hours serially**, or 23.85 hours at ideal eight-way scaling, before scoring, output assembly, or validation. The remaining day cannot accommodate the E03 test pass. No complete E03 test inference or E03 output was generated.

The conditional choice is therefore the E02-derived conservative submission with one global **0.93** threshold. The preserved 2.4 GB E02 scored-pair manifest was streamed once, producing 1,732,544 matching rows and 4,138,566 selected links from 50,288,193 scored candidates in 147.30 seconds. The candidate manifest is byte-for-byte identical to E02. Selected links/query are 2.46550 in US, 2.14772 in India, and 2.94487 in France. This changes the original E02 test averages of 2.77217, 2.39833, and 3.69811 respectively. The global 0.93 rule is based on full-gallery grouped validation; there is no France truth feedback or leaderboard probing in this policy.

The final `output_v2/` files passed an independent full streaming consistency check covering every query, candidate, scored pair, selected match, row order, ID prefix, subset relation, and exact saved threshold policy. Their matching SHA-256 is `d2d9cbd09c486d5e0b5d1e18968111c1761a217cbeecc42d8c6965c37a493925`; candidate SHA-256 is `9ec133edf14a8fc718aa22732d9c14c1d063fe830e706b646575fb40113e9d09`. The staged and final hashes agree. **All 18 memory-bounded shards passed both strict and supplied official validation** (1,732,544 queries total), including full Source 2/3 ID checks. Those shards were prepared from the staged files whose hashes match the final copy and the saved validation manifest. The first 175,000-query shard attempt exceeded memory while the benchmark was active; it did not expose a file error. The completed 100,000-query retry passed after the benchmark released memory. The original E02 files remain untouched. No upload has been made.
