# VoiceMiner Test Execution Report (Phase 7)

- **Execution Timestamp:** `2026-12-03 11:46:13 IST` (`2026-12-03 06:16:13 UTC`)
- **Platform:** Windows 11 (`win32`, 16 CPU cores, CPU-only PyTorch `2.14.0+cpu`)
- **Python Version:** `3.11.9` (`pytest 9.1.1`, `pluggy 1.7.0`, `anyio 4.14.2`)

## Summary Counts

| Suite Command | Collected | Passed | Failed | Skipped | Duration | Supporting Log |
|---|---:|---:|---:|---:|---:|---|
| `pytest backend/tests/test_enhanced_clustering_validation.py -v` | 7 | 7 | 0 | 0 | 76.58s | `task-3042` |
| `pytest backend/tests/test_enhanced_sentiment_validation.py -v` | 7 | 7 | 0 | 0 | 73.13s | `task-3042` |
| `pytest backend/tests -v` (Full Suite) | **66** | **66** | **0** | **0** | **213.64s** | `experiments/enhanced_validation/pytest_full_suite.log` |

## New Regression Tests Verified (Phase 7 Additions)
1. **Paired Bootstrap Alignment (`test_paired_bootstrap_identical_indices_and_mcnemar_exact_table`):** Verified identical index resampling per bootstrap iteration, deterministic seeded CIs, and 2×2 McNemar contingency sum invariance (`both_correct + b_only + a_only + both_wrong == n`).
2. **Cached Replay Guard (`test_roberta_cache_and_identical_population_alignment`):** Verified `is_cached_replay=True` never populates `inference_runtime_seconds`.
3. **SHA-256 Matrix Cache Invalidation (`test_embedding_cache_signature_changes_when_middle_text_changes`):** Verified modifying a middle text record (with unchanged boundary records) changes `dataset_hash` and `signature`, triggering recomputation and saving full provenance metadata.
4. **CV Fold & Historical Artifact Integrity (`test_logreg_cv_folds_metadata_and_historical_artifacts_preserved`):** Verified `cv_folds == 3` metadata and untouched `498`-row / `120`-row historical JSON benchmarks.
5. **Label-Leakage-Free Clustering (`test_no_negativereason_leakage_in_clustering_fit`, `test_external_validation_zero_label_leakage`):** Verified corrupting external `negativereason` produces identical internal K-selection and centroid cluster metrics.

## Warnings / Blockers
- **Blockers:** None (`0` failures, `0` skipped tests).
- **Note:** Cleanup check should remove any `data/raw/upload_*_evil.csv` test fixture leftovers before git commit (`test_api_security.py`).
