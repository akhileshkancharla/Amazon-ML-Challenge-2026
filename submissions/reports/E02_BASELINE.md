# E02 first LightGBM baseline

## Fixed evaluation protocol

Seed 17's grouped fold 0 is the sole validation role. Folds 1–4 are training roles; the fixed lockbox is excluded. A deterministic 5,000-query sample of the supplied training references yielded **3,608 training queries** and **893 validation queries** after excluding lockbox queries. All positive pairs found by the sparse blocker were retained; up to 25 high-ranked false candidates per training query were used as hard negatives. There was no cross-validation or model hyperparameter search. One 120-round LightGBM binary model selected the threshold on validation; a second model with the same settings was fit on training plus validation pairs for test inference.

The blocker uses the E01 normalization views and a disk-backed sparse key index: exact normalized name/address, suffix-free name, long name tokens, number plus address token, and name character-gram signatures. It retains channel ranks and scores for pair features. The bounded 40-hit-per-key and 20-per-source policy is applied identically in training and test. It was chosen for full-set feasibility; its candidate ceiling is lower than the earlier multi-channel FTS5 diagnostic. The train gallery was a 5% sample with selected true targets forced into the gallery for E01 measurement. Thus the validation result is a diagnostic on that gallery, not an unbiased full-gallery estimate. The final test index contains every supplied test Source-2 and Source-3 record.

## Measured grouped validation

| Measure | Result |
|---|---:|
| Queries | 893 |
| Truth edges | 3,088 |
| Candidate-retrieved truth edges | 2,388 |
| Candidate recall | 0.773316 |
| Perfect-candidate-scorer macro F0.5 | 0.899502 |
| Selected probability threshold | 0.70 |
| Model macro F0.5 | 0.881817 |
| Pair precision | 0.986418 |
| Pair recall | 0.752591 |
| Singleton accuracy | 42 / 42 |

The threshold search included empty prediction for every query and chose the highest threshold among tied maxima. The model predicted zero matches for 84 queries, one for 123, two for 223, three for 221, four for 139, five for 64, six for 28, seven for 9, eight for 1, and nine for 1. India scored **0.850871** macro F0.5 (precision **0.981380**, recall **0.728455**) and US **0.903308** (precision **0.989605**, recall **0.768568**). Source-2 precision/recall were **0.985166 / 0.755689** and Source-3 **0.987603 / 0.749686**.

The validation set contains no France labels. Candidate recall is the largest measured bottleneck: the model is within about 0.0177 macro F0.5 of its sampled-gallery candidate oracle. Threshold selection on the same validation labels makes the displayed score optimistic as an estimate of an unseen leaderboard score. The singleton accuracy estimate is based on only 42 cases.

The saved final model has **120 trees**, **37 numeric features**, and a **418,739-byte** text representation. LightGBM 4.6.0 is MIT licensed in the installed package metadata. No raw name, address, ID, row order, or file offset is passed as a model feature.

## Complete-test execution and validation

The full test contains **1,732,544** Source-1 queries, **4,887,273** Source-2 records, and **5,082,316** Source-3 records. The complete test secondary index was built from **9,969,589** records in **4,988.05 s** and occupies **8,877,662,208 bytes**. A 5,000-query local throughput slice through the final candidate retrieval, features, model scoring, and output writing took **51.63 s** and scored **138,916** candidate pairs against the smaller training gallery while the test index was building concurrently. This is a measurement, not a full-test runtime prediction; the complete test gallery has many more distractors. The test index streams source files, commits every 10,000 records, and resumes from the last committed row. Inference writes atomic 5,000-query parts and resumes completed parts. Six concurrent inference processes failed with `MemoryError` during Windows process startup; three concurrent workers progressed within observed memory, using completed parts from earlier starts.

The complete run wrote **1,732,544** rows in each required output, **50,288,193** candidate pairs, and **4,740,340** selected matches. The streaming validator passed every row and confirmed that the saved candidate list exactly equals the model-scored pair list and that all matches follow the selected 0.70 threshold. The matching file is **83,630,965 bytes** (SHA-256 `dfee90891d30e34b4e0f2777b86c24dae8c96c4508a83d054cfdd5f03addaa67`); the candidate file is **670,608,889 bytes** (SHA-256 `9ec133edf14a8fc718aa22732d9c14c1d063fe830e706b646575fb40113e9d09`). The scored-pair manifest is **2,396,332,321 bytes** (SHA-256 `21cde5f7581d59b88c068985b49ab3e320e996b3adf1b898017be95a7b74bfce`). All files remain local.

The unmodified full-file strict validator loaded all **9,969,589** target IDs and validated all **1,732,544** matching rows, then raised `MemoryError` while building its candidate mapping. This is a validator resource limit, not a reported format error. The reproducible bounded-memory alternative partitions the original Source-1 and output rows into **10 disjoint shards** of at most **175,000** queries. Each shard hard-links the unchanged full Source-2 and Source-3 test files. The repository strict validator and supplied official validator (with `--check-ids`) each passed **all 10 shards**, with no warnings. The full-file streaming check covers global ordering, row coverage, duplicate/unsorted candidates, matched-subset relation, and exact scored-pair equality across the partitions. The supplied validator itself was not modified. See `reports/metrics/e02_submission.json` for output hashes and validator summary.

The files are structurally valid under these exhaustive local checks and can be submitted. This is a first baseline, not an optimal model. The measured validation score is from a 5% sampled training gallery with forced truth inclusion and threshold selection on the same fold, so it is an optimistic estimate of hidden-test performance. France had no validation labels, and sparse candidate recall of **0.773316** limits attainable accuracy.
