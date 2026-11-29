# Dataset findings — full supplied data audit

Measured from the supplied local TSVs. No business identity was looked up externally. All six source files and all training truth rows were processed; no test labels exist. Counts and SHA256 are in `artifacts/audit/audit.json`; runnable code is `src/audit.py` and `src/diagnostics.py`.

## Counts and field quality

| Split/source | Country | Rows | Blank name/address | Non-ASCII name/address | Digit-bearing address | Duplicate full signatures, raw / normalized | Repeated-name affected rows |
|---|---|---:|---:|---:|---:|---:|---:|
| train_source1 | US | 1,323,633 | 0.000% / 0.000% | 0.000% / 0.000% | 100.000% | 0.000% / 0.000% | 35.812% |
| train_source1 | India | 883,188 | 0.000% / 0.000% | 0.000% / 0.063% | 91.278% | 0.000% / 0.000% | 44.398% |
| train_source2 | India | 2,017,799 | 0.000% / 2.867% | 27.874% / 23.709% | 91.317% | 0.857% / 1.494% | 29.574% |
| train_source2 | US | 3,016,817 | 0.000% / 3.683% | 6.701% / 0.002% | 90.197% | 0.284% / 1.252% | 26.615% |
| train_source3 | US | 3,170,056 | 0.000% / 3.501% | 6.800% / 0.002% | 91.296% | 0.324% / 1.124% | 26.237% |
| train_source3 | India | 2,115,547 | 0.000% / 3.070% | 18.490% / 22.525% | 90.055% | 0.406% / 0.705% | 26.801% |
| test_source1 | US | 663,106 | 0.000% / 0.000% | 0.000% / 0.000% | 100.000% | 0.000% / 0.000% | 29.126% |
| test_source1 | France | 259,452 | 0.000% / 0.000% | 15.721% / 28.265% | 99.580% | 0.000% / 0.000% | 34.093% |
| test_source1 | India | 809,986 | 0.000% / 0.000% | 0.000% / 0.057% | 91.266% | 0.000% / 0.000% | 43.756% |
| test_source2 | India | 2,312,565 | 0.000% / 2.282% | 27.615% / 23.846% | 93.032% | 0.681% / 1.193% | 26.794% |
| test_source2 | France | 703,378 | 0.000% / 3.062% | 24.541% / 24.050% | 93.148% | 0.391% / 1.514% | 30.582% |
| test_source2 | US | 1,871,330 | 0.000% / 2.945% | 6.248% / 0.002% | 92.054% | 0.222% / 0.966% | 21.262% |
| test_source3 | India | 2,405,000 | 0.000% / 2.463% | 18.208% / 22.922% | 91.879% | 0.334% / 0.577% | 24.297% |
| test_source3 | France | 731,615 | 0.000% / 2.944% | 23.945% / 24.318% | 93.385% | 0.430% / 1.455% | 30.664% |
| test_source3 | US | 1,945,701 | 0.000% / 2.843% | 6.395% / 0.002% | 92.919% | 0.263% / 0.893% | 21.126% |

Blank = whitespace-only; sentinel checks also cover null/none/n/a/nan/unknown. Exact duplicates exclude entity_id and compare name+address+country; normalized signatures use NFKC, casefold, punctuation→spaces and collapsed whitespace, retaining accents. Duplicate rates above count excess rows beyond one/group; repeated-name rates count all rows belonging to a repeated-name group. Country blank values appear as their own group if present. Primary ID uniqueness is checked independently. Hash-based signature comparisons use 64-bit BLAKE2; collisions are extremely unlikely but raw-string confirmation is needed before manually declaring label errors.

## Match graph and labels

- Training reference/truth rows: **2,206,821**; labeled positive edges: **7,638,365**.
- Singleton rate: **5.585%**. The all-empty baseline macro F0.5 is **0.055848**.
- Matches in both secondary sources: **80.480%** of all references (not only nonsingletons).
- Secondary IDs with more than one labeled owner: **0**. Country disagreements on true edges: **0**.
- Unknown truth targets: 0; truth queries missing from S1: 0; S1 without truth: 0; duplicate IDs inside truth lists: 0.
- On true links, normalized name equality=21.848%, address equality=8.266%, complete numeric-token-set equality=63.494%. Numeric disagreement is therefore not automatically a semantic contradiction.

| True matches | Reference entities | Share |
|---:|---:|---:|
| 0 | 123,247 | 5.585% |
| 1 | 119,157 | 5.399% |
| 2 | 375,212 | 17.002% |
| 3 | 530,841 | 24.055% |
| 4 | 484,115 | 21.937% |
| 5 | 321,957 | 14.589% |
| 6 | 164,868 | 7.471% |
| 7 | 63,968 | 2.899% |
| 8 | 18,680 | 0.846% |
| 9 | 4,205 | 0.191% |
| 10 | 534 | 0.024% |
| 11 | 37 | 0.002% |

| Country | References | Singletons | Both secondary sources |
|---|---:|---:|---:|
| US | 1,323,633 | 5.583% | 80.465% |
| India | 883,188 | 5.588% | 80.502% |

Ownership interpretation: absence of multiple labeled owners supports testing exclusivity, but does not prove it on test. Use the global-policy ablation. A nonzero count forbids a universal exclusivity constraint without explicitly modeling exceptions. Cardinality limits must cover the observed tail; do not hardcode one match/source.

## Text length, Unicode, suffixes and numeric evidence

| Split/source | Country | Name chars p50 / p95 / max | Address chars p50 / p95 / max | Accent-bearing name/address | Devanagari name/address |
|---|---|---:|---:|---:|---:|
| train_source1 | US | 22 / 35 / 68 | 34 / 48 / 93 | 0.000% / 0.000% | 0.000% / 0.000% |
| train_source1 | India | 27 / 38 / 105 | 76 / 116 / 256 | 0.000% / 0.063% | 0.000% / 0.000% |
| train_source2 | India | 27 / 42 / 104 | 68 / 110 / 249 | 27.197% / 18.179% | 13.352% / 13.754% |
| train_source2 | US | 23 / 39 / 87 | 32 / 43 / 73 | 6.701% / 0.002% | 0.000% / 0.000% |
| train_source3 | US | 23 / 40 / 88 | 39 / 53 / 104 | 6.800% / 0.002% | 0.000% / 0.000% |
| train_source3 | India | 27 / 43 / 123 | 58 / 106 / 240 | 17.946% / 17.274% | 7.469% / 13.040% |
| test_source1 | US | 22 / 35 / 66 | 34 / 48 / 92 | 0.000% / 0.000% | 0.000% / 0.000% |
| test_source1 | France | 19 / 29 / 50 | 48 / 65 / 147 | 15.721% / 27.831% | 0.000% / 0.000% |
| test_source1 | India | 27 / 38 / 92 | 76 / 116 / 268 | 0.000% / 0.057% | 0.000% / 0.000% |
| test_source2 | India | 28 / 44 / 102 | 68 / 110 / 269 | 26.980% / 18.254% | 13.366% / 13.767% |
| test_source2 | France | 20 / 35 / 60 | 40 / 59 / 136 | 24.541% / 18.140% | 0.000% / 0.000% |
| test_source2 | US | 24 / 39 / 85 | 32 / 43 / 75 | 6.248% / 0.002% | 0.000% / 0.000% |
| test_source3 | India | 28 / 44 / 103 | 59 / 106 / 267 | 17.684% / 17.556% | 7.529% / 13.267% |
| test_source3 | France | 20 / 36 / 69 | 41 / 60 / 139 | 23.945% / 18.594% | 0.000% / 0.000% |
| test_source3 | US | 24 / 41 / 85 | 39 / 53 / 107 | 6.395% / 0.002% | 0.000% / 0.000% |

The column labeled accent-bearing is operationally NFD decomposition containing a combining mark: it includes Indic marks and must not be interpreted as a Latin-accent rate. Script probes cover Devanagari and Cyrillic, not a complete Unicode script taxonomy; non-ASCII counts capture the remaining non-ASCII population. Transliteration equivalence cannot be inferred from script alone. However, the substantial Devanagari secondary-name population against entirely ASCII Indian reference names is direct evidence for testing a script-transliteration retrieval view immediately.

Terminal token frequencies are empirical, not proof that a token is a legal suffix. The suffix probe counts selected tokens anywhere in the name; production suffix removal must be terminal-only.

| Reference split/country | Top probed suffix tokens, count (% of rows) | Most frequent terminal tokens |
|---|---|---|
| train_source1/US | llc: 355,725 (26.875%); inc: 238,308 (18.004%); corp: 27,904 (2.108%); corporation: 7,428 (0.561%); ltd: 2,658 (0.201%) | llc (355,725), inc (238,306), c (45,556), corp (26,928), group (26,754), pc (25,821), pllc (20,531) |
| train_source1/India | limited: 521,781 (59.079%); private: 431,960 (48.909%); ltd: 145,940 (16.524%); pvt: 121,461 (13.753%); llp: 38,640 (4.375%) | limited (521,776), ltd (145,937), llp (38,639), co (16,953), trust (7,130), company (6,918), corp (6,833) |
| test_source1/US | llc: 178,356 (26.897%); inc: 119,197 (17.976%); corp: 13,929 (2.101%); corporation: 3,731 (0.563%); ltd: 1,317 (0.199%) | llc (178,355), inc (119,196), c (22,436), group (13,453), corp (13,450), pc (12,930), pllc (10,220) |
| test_source1/France | sarl: 73,486 (28.324%); sas: 52,278 (20.149%); eurl: 16,980 (6.545%); sa: 12,766 (4.920%); corporation: 17 (0.007%) | sarl (73,480), sas (52,276), eurl (16,979), sa (12,753), sasu (10,721), sci (8,360), ei (4,182) |
| test_source1/India | limited: 478,384 (59.061%); private: 396,316 (48.929%); ltd: 133,326 (16.460%); pvt: 110,858 (13.686%); llp: 35,503 (4.383%) | limited (478,384), ltd (133,322), llp (35,503), co (15,572), trust (6,720), corporation (6,584), corp (6,331) |

## Drift and construction/leakage checks

| Source | Shared train/test IDs | Shared normalized full signatures |
|---|---:|---:|
| 1 | 0 | 0 |
| 2 | 0 | 1,602 |
| 3 | 0 | 1,292 |

| Reference country | Train share | Test share |
|---|---:|---:|
| US | 59.979% | 38.274% |
| India | 40.021% | 46.751% |
| France | 0.000% | 14.975% |

France contributes 259,452 reference records with no labeled training-country counterpart. Its observed text length/suffix/Unicode distribution is above. These are unsupervised facts; no French accuracy, singleton rate or threshold is inferable from them.

ID-to-cardinality Pearson correlation: -0.000021. True-pair numeric-ID correlation: 0.000140. Mean true cardinalities by ascending reference-ID decile: 3.4631, 3.4579, 3.4632, 3.4616, 3.4576, 3.4622, 3.4632, 3.4632, 3.4603, 3.4602.

File-order versus numeric-ID correlations: train_source1=0.000029, train_source2=-0.000350, train_source3=0.000566, test_source1=0.000358, test_source2=0.000278, test_source3=0.000073.

These simple diagnostics do not establish absence of every leakage mechanism. IDs and row order are excluded from production features. Any future construction hypothesis needs complete-component folds, a name/address signature stress split and ID permutation/renumbering tests before consideration. No suspected ID leak is used here.

## Exact-key candidate ceilings and baseline

| Diagnostic candidate rule | True-edge recall | Perfect scorer macro F0.5 | All links recovered among nonsingletons |
|---|---:|---:|---:|
| exact_name | 21.848% | 0.431553 | 2.800% |
| exact_address | 8.266% | 0.209075 | 0.614% |
| exact_name_or_address | 28.804% | 0.518766 | 4.444% |
| exact_full | 1.309% | 0.082999 | 0.081% |

Predicting every exact normalized full-signature candidate gives **0.082999 macro F0.5**, precision **1.000000**, singleton accuracy **1.000000**, across **99,983 pairs**; reduction ratio **0.9999999956** against all S1×(S2+S3) pairs. False-positive exact-signature edges: **0**.

Empirical fixed-rule bootstrap 95% interval: [0.08265253813910345, 0.08335473515264616]. Paired delta versus empty-only 95% interval: [0.026975301979192446, 0.02731842507476542]. These condition on observed queries and the fixed rule, and do not quantify France or learned-model uncertainty.

This is a fixed-rule full-training diagnostic, not a learned classifier or an independently tuned OOF score. It can expose text-indistinguishable negative pairs but does not prove labels are wrong. Exact-name/address-union recall shows what equality channels miss; fuzzy/dense retrieval remains an unrun experiment. Calibration, learned ranking, threshold/source-threshold oracles and learned-decoder performance remain unmeasured.

## Findings, severity and next checks

- **High, observed:** repeated names make name-only acceptance unsafe; require rare/address evidence and realistic same-name hard negatives.
- **High, observed:** France is absent from training and changes the country mixture; use held-out-country stress tests and pooled fallback rather than a guessed French threshold.
- **High, observed:** Devanagari secondary records versus ASCII Indian reference names require cross-script retrieval tests; accent removal is insufficient.
- **Medium, observed:** secondary train/test full-signature overlap exists despite disjoint IDs. Do not use it as presumed labels; use signature-grouped sensitivity splits and keep test analysis unsupervised.
- **High, engineering:** millions of references and secondary rows require indexed retrieval, candidate quotas, streamed features and exact candidate provenance.
- **Medium, interpretation:** differences in numeric signatures among true links mean digit-disagreement vetoes need role-confidence and ablations.
- **Potential label ambiguity:** exact-text false positives and duplicate signatures are investigation queues, not permission to correct supplied labels. Inspect only supplied records, preserve labels in official evaluation and report ambiguity separately.
- **Unresolved:** true transliteration prevalence, semantic label correctness, French match prevalence, full fuzzy-blocking ceiling and trained-model uncertainty require further model/error experiments; they cannot be manufactured from this audit.

Source provenance: the profile SHA256 fields bind results to each supplied TSV. The archive was extracted locally; research corpus files were never joined to these records. A memory failure during the first pass was corrected by disk-backed arrays; resumed elapsed time is not a valid end-to-end hardware benchmark.
