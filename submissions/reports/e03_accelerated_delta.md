# Bounded E03 delta retrieval and submission

## Decision

Preserved baseline: `094ecc5`, including `output/` and `output_v2/`. The reported public E02 scores are 0.687 at the original policy and **0.715** for the conservative 0.93 policy; the reported leader is **0.990556**. These public scores were used to assess overall architecture headroom, never to infer individual labels or select test-query rules.

The existing indexes and models were reused. The retained fast variant widens indexed block retrieval on weak queries and adds a narrower numeric intersection search. It scores **0.781294** on the realistic 893-query grouped validation set, versus **0.753410** for conservative E02. It is a useful incremental variant; the measured bridge and cap probes do not establish a deployable route to 0.989+ within the remaining architecture and time.

The fresh synchronized 1,000-query full-pipeline benchmark passed in **76.61 seconds** with two workers. All 268,643 weak queries project to **5.72 hours**, or **7.15 hours with a 25% allowance**, before assembly and validation. The run started around 06:35 UTC on September 26, with an eight-hour limit and a cutoff preserving at least three hours before the assumed midnight India-time deadline. The exact deadline was requested from the user; the assumption remains explicit. Final submission files are not considered ready until the complete stream and strict/official validators pass.

## What took 2.56 seconds per query

An instrumented fixed 50-query sample from the original 1,000-query benchmark measured 143.68 seconds of residual retrieval. Transliteration used 68.06 seconds, address character grams 53.51, and rare-token/numeric retrieval 22.11. SQL statement execution and row fetches used approximately 141.35 seconds: 139.48 seconds in the two FTS joins ordered by `bm25,entity_id`, and 1.88 seconds in 6,907 individual target-row lookups. The FTS ranking/sort accounted for about 97% of retrieval time. The original 1,000-query measurement remains the uninstrumented throughput baseline; the 50-query profile identifies components rather than claiming a new 1,000-query profile.

The Python profile measured 3.67 cumulative seconds in normalized views, including 2.89 in normalization and 1.72 in transliteration; these overlap and must not be summed. Query-term construction was under 0.06 seconds. FTS result fetching was approximately 0.11 seconds. Pair features, measured separately for the first 20 queries, used 1.88 seconds for 1,296 returned pairs, including deliberately repeated base/residual feature computation. The fresh retained-policy benchmark separately measured 109.10 worker-seconds in retrieval, 33.86 in pair features, and 2.06 in LightGBM prediction for 1,000 queries.

## Retained implementation changes

- Persistent read-only SQLite connections per worker, a 256-statement cache, query-only mode, bounded 64 MiB page caches, and file-based temporary sorting.
- Batched target-row lookup for each numeric channel, cached normalized views, and a bounded 4,096-entry FTS result cache.
- Candidate objects are constructed after quality pruning; ranking and pair features reproduce the original broad numeric channel exactly on a fixed 20-query sample and a focused database test.
- Existing term deduplication is retained. Read-only inference performs no write transactions; batching target reads addresses the actual lookup overhead without adding transactions.
- Two disjoint, resumable query shards with immutable query/model/semantic settings and a hard time limit.
- Transliteration and address-gram channels are dropped for this variant because they dominate SQL time. Normalization/transliteration features remain in the existing model.

The narrowed numeric search is an **explicit semantic change**: it uses the longest eligible address numeric span and requires the two longest available normalized name/address tokens together. E03 originally used up to four numeric spans and eight lexical tokens with OR. Both variants were measured separately on the complete gallery. The index and FTS scoring are unchanged.

Memory-mapped/immutable read attempts hit SQLite I/O errors in worker tests; four-worker attempts also encountered Windows resource failures. A rank-order shortcut did not produce a retained speedup in its bounded smoke attempt. These attempts were rejected. The final ordinary read-only, file-temp, two-worker configuration passed a fresh complete benchmark. The root cause of the earlier I/O errors is not established; a worker error fails the run rather than silently omitting queries.

## New full-gallery channel measurements

All experiments use the saved fixed 893-query fold, the existing fold 1–4 E03 model, and every training Source 2/3 row. Ordinary queries retain E02 scores and threshold 0.93; weak queries use E03 threshold 0.96. No model or index was rebuilt.

| Weak-query channels | Macro F0.5 | Candidate recall | Residual retrieval seconds on 120 weak queries |
|---|---:|---:|---:|
| Broad rare-token/numeric only | 0.793980 | 0.683938 | 44.05 |
| One numeric span, two OR tokens | 0.784355 | 0.663860 | 39.42 |
| One numeric span, two AND tokens | 0.773402 | 0.652850 | 7.03 |
| Wider blocks only, 120/key and 45/source | 0.770601 | 0.651554 | 4.18 |
| Wider blocks plus numeric AND | **0.781294** | **0.660622** | **7.89** |

Broad numeric-only retrieval passed a mixed weak-query retrieval benchmark in 246.91 seconds with two workers, but the complete pipeline on prioritized India/numeric queries took about 1.28 seconds per worker per query and an immutable-reader shard failed. The cheap mixed-sample rate therefore could not justify a long prioritized run. The retained combination was benchmarked afresh on the complete weak-query sampling frame.

| Realistic validation measure | Conservative E02 | Retained bounded E03 |
|---|---:|---:|
| Macro F0.5 | 0.753410 | 0.781294 |
| Pair precision | 0.916994 | 0.918543 |
| Pair recall | 0.604598 | 0.620790 |
| Candidate recall | 0.640220 | 0.660622 |
| Candidate oracle macro F0.5 | 0.821898 | 0.853705 |
| All links recovered among non-singletons | 0.330200 | 0.339600 |
| Candidates/query | 28.184 | 33.727 |
| Singleton accuracy | 0.690476 | 0.690476 |
| US macro F0.5 | 0.800713 | 0.816147 |
| India macro F0.5 | 0.685297 | 0.731109 |

The bounded variant retrieves 2,040/3,088 true links, 63 more than E02, with 4,950 additional validation candidates. Source 2 precision/recall are 0.926780/0.618474; Source 3 are 0.911009/0.622961. Full details and country/source tables are retained in the complete metrics JSON.

## Routing gains and cost

Saved full-gallery scores were used to measure routing reasons, confidence/margin bands, shared numeric evidence, country, and combinations. Missing-field, non-Latin and small-neighborhood routes had no support in this fixed validation fold, so no special benefit estimate was assigned to them. Query IDs appear only in diagnostic audit rows and deterministic benchmark sampling, never in the production routing rule.

The broad numeric-only variant gives +0.024627 macro F0.5 by routing 41 India low-confidence/numeric validation queries, and +0.036562 by routing all 83 low-confidence/numeric queries. The retained combination gives +0.013780 and +0.021262 respectively; applying it to all 120 existing weak queries gives +0.027884. The complete weak gate is selected because the measured retained-policy projection fits eight hours with allowance. This preserves the full measured gain rather than choosing a smaller subset merely to save time.

| Retained-policy cumulative route | Validation queries | Macro gain over E02 | Corresponding test count |
|---|---:|---:|---:|
| India, no current match, numeric address | 38 | 0.012980 | 90,995 |
| India, best probability below 0.85, numeric address | 41 | 0.013780 | 98,457 |
| All countries, no current match, numeric address | 78 | 0.020462 | 157,160 |
| All countries, best probability below 0.85, numeric address | 83 | 0.021262 | 174,368 |
| Complete existing weak gate | 120 | 0.027884 | 268,643 |

The final weak test distribution is India 169,042, US 72,959, France 26,642. Ordinary queries preserve conservative E02 candidates, scores and matches. Selected weak queries retain every E02 candidate, add only the retained channels, and are rescored with the existing E03 model. The threshold is 0.96 for the seen countries US/India and 0.97 for unseen countries, as supported by the previously completed US↔India stress tests. No additional threshold tuning, numeric rejection, margin requirement or accepted-match cap is introduced.

## Bridge and cap headroom gate

One-hop S2↔S3 sibling retrieval combines existing normalized blocks, transliterated blocks when different, narrow numeric intersections, and address character evidence. No new siblings become seeds. The deployable variant uses saved candidate probabilities at least 0.98, at most six seeds, strict name/address agreement, short numeric contradiction rejection, reciprocal indexed evidence, and existing-model probability at least 0.98 for new accepted links. Truth labels choose seeds only in the separate oracle diagnostic.

| Probe | Candidate recall | All links recovered | Candidate oracle F0.5 | Model/policy F0.5 | Pair precision | Added candidates/query |
|---|---:|---:|---:|---:|---:|---:|
| Oracle true seeds, bounded bridge | 0.774935 | 0.524089 | 0.921486 | 0.825570 | 0.922647 | 45.328 |
| Deployable high-confidence reciprocal bridge | 0.715674 | 0.418331 | 0.903019 | 0.814758 | 0.926335 | 0.040 |

Oracle seeds total 2,179; deployable seeds total 1,978 with measured seed precision 0.946916. The oracle variant took 118.12 seconds, and the deployable pass took 6.93 incremental seconds after shared seed-retrieval caches were populated by the oracle pass; that 6.93 is not a standalone production runtime estimate. The full probe including cap measurements took 220.82 seconds.

Increasing S1 retrieval to 120/key and 45/source gives oracle 0.862299 with 59,994 candidates; 500/key and 200/source gives 0.896587 with 253,495 candidates. An uncapped indexed-block truth-membership diagnostic gives recall 0.937824 and oracle 0.976226, while an uncapped block bridge from existing oracle seeds gives recall 0.888601 and oracle 0.957976. These uncapped diagnostics do not materialize the potentially enormous false-candidate neighborhoods and have no deployable precision or runtime result. Even perfect recovery from existing E03 true seeds has a query-coverage ceiling of 0.986562, because 12 queries have no retrieved true seed.

Neither measured deployable bridge nor finite cap expansion raises the candidate oracle above 0.97 with deployable precision. The bounded bridge/cap oracles remain below 0.95. The remaining architecture and time do not support a 0.989+ submission; the final run is limited to the fastest validated incremental variant.

## Completion evidence

The two delta shards are running under the saved configuration. Final assembly, independent full streaming consistency, all-row strict and supplied official validation, output hashes, preserved-baseline hashes, and the clean commit will be recorded here after they complete. No upload has been made by this task.
