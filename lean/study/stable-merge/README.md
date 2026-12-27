# Standalone finite stable-merge study

Native Lean 4.8.0 definitions and proofs over finite lists of labelled natural-number keys. No model, training, search or retrieval dependencies are included.

- `StableMerge.lean`: fuel-bounded merge, exact length and labelled occurrence conservation.
- `StableMergeOrder.lean`: lower-bound invariants, sortedness with sufficient fuel, and exact equal-key fibre stability for sorted inputs.
- `StableMergeCross.lean`: exact strict cross-inversion accumulation with sufficient fuel and ordered inputs.
- `StableMergeCorpus.lean`: independently enumerates 56 nondecreasing lists of up to five keys in a three-key alphabet, checks 3,136 pairs, 29,792 fuel budgets and 9,408 key projections.

The proof is for abstract finite lists, not operational sorting throughput or model behavior. Compile with the pinned toolchain via `lake build`; the finite corpus executes during native Lean compilation. Rebuild the reproducible source package with `python3 package.py study.zip`, extract independently and repeat compilation.

The archive includes only the listed proof sources, toolchain declaration, build file, README and packager.
