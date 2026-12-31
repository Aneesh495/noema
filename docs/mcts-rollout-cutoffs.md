# Proof search cutoffs and exhausted states

A depth budget is a property of a rollout's path, not of a transposition.
Marking a shared node exhausted when it is reached at the depth limit can
discard a proof reachable along a shorter route. The selection path retains
visited IDs and treats depth/cycle cutoffs as a zero-value rollout, without
changing a shared node's exhaustion status.

For a finite supplied candidate set, an expanded node is exhausted when
all of its edges are exhausted. An AND edge is exhausted when any required
child is exhausted; it is proved only if the bridge reports a terminal proof
or every required child is present and proved. The selector excludes
exhausted edges and the backpropagation refreshes these statuses going up the
selected path. A fresh search clears its graph, including cached histories.

The current bridge produces an entire proof after-state, represented by one
child. Proof extraction follows an acyclic sequence of proved edges, bounded
by the depth limit. Multi-child extraction is not claimed. A synthetic
transposition graph is a selection control, not evidence of a Lean proof.
The independent checker remains necessary for actual theorem validation.

The tests include a long route to a shared state with a viable shorter
alternative, an exhausted high-prior branch next to a low-prior solution,
and reuse of a search object across two invocations. These examples test
completeness relative to the supplied tactic proposals, not general theorem
proving completeness or model pass rates.
