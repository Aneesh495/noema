# Formal evaluation methodology

Noema provides a benchmark harness for evaluating proposed proof tactics through the independent Lean checker. The repository's sample generators are useful for development and regression testing, but do not constitute an independently reproduced external benchmark. No measured 1,200-theorem evaluation, ablation table, or 863-proof Merkle ledger is established by the current checked-in evidence.

## Estimator and sample accounting

For one theorem, let n be the number of proposals actually checked and c the number accepted by the independent checker. For 1 ≤ k ≤ n, the without-replacement estimator is

    pass@k = 1 - C(n-c,k) / C(n,k).

The ratio is the probability that all k chosen proposals are among the rejected ones. The implementation computes this in log space; n-c < k implies the ratio is zero. A short or interrupted proposal list must not be treated as n equal to the requested budget. The harness caps the number it checks at that budget and omits k when fewer than k proposals were observed. Empty results report no pass@k estimate. Per-problem estimates are averaged only over eligible problems; the rendered table reports coverage. A partial sample is an observed prefix, not evidence that unchecked proposals would pass or fail. This estimator only describes that sample; dependence or systematic selection among proposals can invalidate generalization.

## Reproduce the regression checks

From a clean Python environment installed according to the README, with the repository's pinned Lean toolchain available:

    python -m pytest tests/test_benchmark_suite.py -q

This checks the estimator, sample bounds and fixture proofs. The two real Lean fixture tests use tiny propositional statements and scripted mock proposers, not a trained neural model. Mock checker tests isolate accounting independent of Lean execution.

## External evaluation requirements

Publish source URLs and exact corpus revisions, deduplicate distinct theorem statements, disclose train/test overlap, record model and search configuration, expansion and wall limits, seeds and machine details, and store accepted proof scripts plus independent checker receipts. Report incomplete attempts and coverage separately. Only compare search strategies on identical budgets, corpus scope and hardware. The current harness checks elapsed wall time between proposals; it cannot interrupt a single blocking prover or checker call. Do not interpret it as a hard process deadline.

The development generators in `src/noema/corpus/public_mathlib.py` produce 300 local rows from 20 distinct statements and 244 local rows from eight distinct statements at their default sizes. Rows have unique IDs, not unique mathematical problems. Historical API names, IDs and families are retained for compatibility; `metadata.origin` and `metadata.evaluation_scope = synthetic_fixture` identify the actual local origin. None of these rows has a verified upstream problem ID. Use the actual licensed upstream statements and held-out splits before reporting either benchmark.
