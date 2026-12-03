# EmergingScore Weight Sensitivity & Controlled Surge Validation (Phases 4 & 5)

**Production Formula Preserved:** Default weights `{growth: 0.30, volume: 0.20, recentness: 0.20, negative_sentiment: 0.20, cluster_coherence: 0.10}` remain unchanged in `ml/emerging/emerging_scorer.py`.

## 1. Zero-Growth Sigmoid Baseline Property
- `EmergingScorer._sigmoid_normalize(0.0, scale=100.0)` maps `0%` baseline-matching growth to `0.5`.
- Consequently, zero growth contributes `0.15` (`0.30 x 0.50`) to EmergingScore rather than zero—meaning negative growth maps below `0.50` while even stagnant issues retain a neutral growth midpoint.

## 2. Weight Sensitivity Study (Real Airline Demo Issues, N = 6 clusters from 999 valid records)

| Scenario | Top-1 Issue | Matches Default Top-1? | Top-3 Overlap | Max Shift | Mean Abs Shift | Spearman rho | Kendall tau |
|---|---|---|---:|---:|---:|---:|---:|
| **Default** | `Americanair & Usairways (Vir` | Yes | 3/3 (1.00) | 0 | 0.00 | 1.0000 | 1.0000 |
| **Equal weights** | `Americanair & Usairways (Vir` | Yes | 3/3 (1.00) | 0 | 0.00 | 1.0000 | 1.0000 |
| **Growth-focused** | `Americanair & Usairways (Vir` | Yes | 3/3 (1.00) | 1 | 0.33 | 0.9429 | 0.8667 |
| **Volume-focused** | `Americanair & Usairways (Vir` | Yes | 3/3 (1.00) | 0 | 0.00 | 1.0000 | 1.0000 |
| **Sentiment-focused** | `Flight & Cancelled (Usairway` | No | 3/3 (1.00) | 1 | 0.33 | 0.9429 | 0.8667 |
| **Temporal-focused** | `Americanair & Usairways (Vir` | Yes | 3/3 (1.00) | 1 | 0.33 | 0.9429 | 0.8667 |
| **No growth** | `Flight & Cancelled (Usairway` | No | 3/3 (1.00) | 1 | 0.33 | 0.9429 | 0.8667 |

### 200-Trial Dirichlet Perturbation Study (seed = 42)
- Mean Spearman rho: `0.9774` (min `0.8286`)
- Mean Top-3 Overlap: `1.0`
- Max Observed Rank Displacement: `2` position(s)

| Default Rank | Issue Cluster | Top-1 Freq (%) | Top-3 Freq (%) | Mean Rank ± SD | Rank Range |
|---:|---|---:|---:|---:|---|
| 1 | `Americanair & Usairways (Virginamerica)` | 89.0% | 100.0% | 1.11 ± 0.31 | [1, 2] |
| 2 | `Flight & Cancelled (Usairways)` | 11.0% | 100.0% | 1.89 ± 0.31 | [1, 2] |
| 3 | `Bags & Flight (Usairways)` | 0.0% | 100.0% | 3.00 ± 0.00 | [3, 3] |
| 4 | `United & Service (Thanks)` | 0.0% | 0.0% | 4.26 ± 0.48 | [4, 6] |
| 5 | `Southwestair & Thanks (Flight)` | 0.0% | 0.0% | 4.75 ± 0.43 | [4, 5] |
| 6 | `Jetblue & Fleek (Fleet Fleek)` | 0.0% | 0.0% | 5.98 ± 0.14 | [5, 6] |

### Phase 4 Interpretation & Limitations
- Top issue under Default (`Americanair & Usairways (Virginamerica)`, score `0.724`) remains sensitive when growth is removed (`No growth`) or volume is heavily emphasized (`Volume-focused`).
- Default weights are **heuristic prioritization weights** calibrated for balanced triage, not objectively optimal parameters learned from ground-truth incident labels.

## 3. Controlled Synthetic Surge Benchmark (Phase 5 — 10 Deterministic Scenarios, seed = 42)

> **Scope Note:** All 10 scenarios are constructed synthetically with known pre-scoring labels (`3` injected surges vs `7` non-emerging controls & temporal guardrails). This measures relative ranking and guardrail integrity, **not** real-world deployment incident detection accuracy.

| Method | Top-1 Surge? | Precision@3 | Recall@3 | Mean Injected Surge Rank | False-Alert Top-3 Rate |
|---|---|---:|---:|---:|---:|
| **EmergingScore (Default)** | Yes | 0.6667 | 0.6667 | 2.33 | 0.1429 |
| **Temporal-Only Baseline** | Yes | 0.6667 | 0.6667 | 2.67 | 0.1429 |
| **Growth-Only Baseline** | Yes | 0.6667 | 0.6667 | 2.67 | 0.1429 |
| **Uniform-Weight EmergingScore** | Yes | 1.0000 | 1.0000 | 2.00 | 0.0000 |
| **Raw Volume Baseline** | No | 0.3333 | 0.3333 | 6.00 | 0.2857 |

### Temporal Guardrail & Volume-vs-Surge Findings
- **Missing timestamps guardrail (`#9`):** `TEMPORAL_UNAVAILABLE = True` (`surge_probability = None`, `growth_rate = 0.0%`).
- **Sparse timestamps guardrail (`#8`):** `SPARSE_DATA = True` (`0` Z-score/CUSUM alarms). Notably, because `Sparse Timestamps` has only 4 observations (`2` recent vs `0.33` expected -> `+500%` raw relative growth), its raw EmergingScore reaches `0.6607` (Rank `3` ahead of Gradual Growth at Rank `4`), explaining why `Default` P@3/R@3 = `0.6667` while `Uniform-Weight` reaches `1.0000`—and proving why `EmergingScorer` separates priority from `confidence_level = LOW_SAMPLE_SUPPORT` (`evidence_sufficient = False`).
- **High-volume stable control (`#5`) vs Low-volume emerging surge (`#6`):** High-volume stable (`total=818`, `growth=7.2%`, `CUSUM=False`) scores `0.5915` (Rank `5`) vs Low-volume surge (`total=39`, `growth=531.58%`, `CUSUM=True`) scoring `0.7479` (Rank `2`). Notice: under Default weights, low-volume surges clearly outrank steady high-volume controls when strong relative growth + recentness occur, while high static volume still elevates base score.
- **Statistical false-alarm rate (Z-score / CUSUM) across all 7 controls:** `0.2857` (triggered on Single Isolated Spike `#4` and Poisson variance in Low-Noise Stable `#10`).

### Magnitude & Background Volume Sensitivity Sweeps
- Rising injected surge magnitude (`0% -> +500%` at `8/day` background) raises EmergingScore monotonically: `+0% -> 0.5574`, `+50% -> 0.6076`, `+150% -> 0.6885`, `+300% -> 0.7549`, `+500% -> 0.7923`.
- Changing background daily rate (`5 -> 20 -> 60/day` at fixed `+200%` relative surge) elevates log-volume score cleanly: `5/d -> 0.7035`, `20/d -> 0.7434`, `60/d -> 0.7549`.
