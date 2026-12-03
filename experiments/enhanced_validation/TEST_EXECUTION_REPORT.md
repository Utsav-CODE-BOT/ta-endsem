# VoiceMiner Test Execution Report (Final Verification)

- **Execution Timestamp:** `2026-12-03 13:39:18 IST` (`2026-12-03 08:09:18 UTC`)
- **Platform:** Windows 11 (`win32`, 16 CPU cores, CPU-only PyTorch `2.14.0+cpu`)
- **Python Version:** `3.11.9` (`pytest 9.1.1`, `pluggy 1.7.0`, `anyio 4.14.2`)

## Summary Counts

| Suite Run | Collected | Passed | Failed | Skipped | Duration | Supporting Log |
|---|---:|---:|---:|---:|---:|---|
| Previous Verified Baseline (`d129e83`) | 66 | 66 | 0 | 0 | 213.64s | `experiments/enhanced_validation/pytest_full_suite.log` |
| **Final Expanded Suite (`pytest backend/tests -v`)** | **78** | **78** | **0** | **0** | **163.12s** | `experiments/enhanced_validation/pytest_final_suite.log` |

## New Phase 7 Regression Tests Added (`+12` tests)
1. **CORS Security (`backend/tests/test_api_security.py`, `+4` tests):** Localhost/loopback allowlist verification (`3000` & `5173`), unapproved origin rejection on `GET` and preflight `OPTIONS`, `CORS_ALLOW_CREDENTIALS=False` default + wildcard rejection, and missing/malformed env parsing (`parse_cors_origins` fails closed on invalid strings).
2. **EmergingScore & Controlled Surge (`backend/tests/test_emerging_and_temporal_validation.py`, `+5` tests):** Unchanged `DEFAULT_WEIGHTS`, normalization & negative/NaN/zero-sum rejection, deterministic ranking & Spearman/Kendall math, zero-growth sigmoid baseline (`0.5`, floor `0.15`), label non-leakage, prior-only zero-lookahead Z-score/CUSUM, sustained surge detection delay, missing/sparse timestamp guardrails.
3. **Evidence Stance Preparation (`backend/tests/test_evidence_stance_validation.py`, `+3` tests):** Unique `example_id`s across `100` sampled items, blind `annotation_template.csv` hiding predictions with blank reviewer columns, strict `NOT RUN — AWAITING HUMAN ANNOTATIONS` pending state without score fabrication, and synthetic evaluator verification of Cohen's kappa, confusion-matrix sum invariant, and invalid-label rejection.

## Warnings / Blockers
- **Blockers:** None (`0` failures, `0` skipped tests).
- **Cleanup note:** Remove any `data/raw/upload_*_evil.csv` test fixture artifacts created by security tests prior to final git commit.
