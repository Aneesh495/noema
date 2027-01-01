# Uniform dangling mass in personalized PageRank

Noema's premise graph points from a theorem to its declared dependencies.
The retriever propagates probability along that direction and combines its
result with dense premise-relevance scores. This document describes
`PersonalizedPageRankRetriever.compute_ppr`, not a theorem-proving accuracy
or model-training result.

Let $p_t(u)$ be the current vector, $q(v)$ the normalized teleport vector,
$a$ the damping factor, and $D$ the set of nodes without dependencies.
For a graph with $n>0$ nodes, the implemented iteration is

```text
p_next[v] = (1-a) q[v]
          + sum(a p[u] / outdegree(u) : u -> v)
          + sum(a p[u] / n : u in D)
```

The final sum has no dependence on $v$. Its matrix contribution is a
rank-one uniform redistribution: compute the scalar once per iteration,
then add it to every destination's teleport value. The remaining walk
visits each real edge in the original sorted source order. This is not
personalized dangling redistribution; only the restart vector is
personalized, preserving Noema's existing model.

With $m$ declared edges, the former recurrence required
$O(n + m + |D| n)$ work per sweep. The new probability-domain path
requires $O(n+m)$ work per sweep, with $O(n)$ auxiliary vectors/source
lists, after sorting the node identifiers once. When there are no dangling nodes, the implementation bypasses uniform
aggregation and its domain checks, retaining the original contribution
order and asymptotic cost. Duplicate declarations are removed by
the graph constructor. All dependencies registered through that constructor
have corresponding nodes.

For finite nonnegative normalized probabilities and damping in [0,1],
exact arithmetic preserves the original recurrence and total mass:
the outflow of each source sums to $a p_t(u)$, regardless of whether it
is dangling, and restart adds $1-a$. In floating point the reordered
additions may change low bits; convergence remains the existing L1
criterion and near-tied rankings are not guaranteed bit-identical. Exact
numerical ties still use the existing stable insertion-order selector.
Unusual signed or non-finite inputs and out-of-range damping retain the
literal recurrence rather than silently changing prior numeric behavior.

Verification in `tests/test_graph_retriever.py` includes independent
rational dense stochastic-matrix sweeps, the original scalar recurrence
as a paired reference, uniform ties, adversarial missing/zero seeds,
and exceptional numeric controls. A counted scalar damping factor checks
actual uniform-source multiplication work without a timing threshold.
The paired timing test measures eight sweeps at a fixed graph size with
many dangling nodes, no dangling nodes, and a small control. The fully linked cohort uses fifteen alternating pairs and the other cohorts five; each reports both median and observed range. These
measurements are host-dependent; they are not end-to-end proof search
benchmarks.


The normalized restart term ((1-a)q) is invariant across sweeps. For
ordinary Python float inputs it is computed once, copied without
recomputation in the fully linked case, and combined with the uniform
mass in the dangling case. Each sweep still adds edge contributions in
sorted source order. The one-time (O(n)) vector does not change the
asymptotic bound but removes repeated multiplication and mapping
lookups. Custom numeric classes retain the scalar path so overloaded
arithmetic dispatch is not silently changed. The fully linked regression
compares zero, one, eight and forty iterations bit-for-bit against the
literal reference and checks custom damping's restart-operation count.
