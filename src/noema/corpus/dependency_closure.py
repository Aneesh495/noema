"""Dependency closure calculation and declaration prefix auditing."""

from __future__ import annotations

import networkx as nx
from noema.contracts.environment import EnvironmentSpec, PremiseDecl
from noema.contracts.theorems import TheoremSpec


class DependencyGraph:
    """Directed acyclic graph of mathematical premise dependencies."""

    def __init__(self):
        self.graph = nx.DiGraph()

    def add_declaration(self, name: str, dependencies: list[str], module: str = "") -> None:
        # An edge name -> dep closes a cycle exactly when dep already reaches name.
        # Validate every edge before touching either nodes or module metadata.
        for dep in dependencies:
            if dep == name or (
                dep in self.graph and name in self.graph and nx.has_path(self.graph, dep, name)
            ):
                raise ValueError(f"declaration dependency cycle: {name} -> {dep}")
        self.graph.add_node(name, module=module)
        for dep in dependencies:
            self.graph.add_edge(name, dep)

    def get_transitive_dependencies(self, name: str) -> set[str]:
        """Compute the set of all premises required to prove or define name."""
        if name not in self.graph:
            return set()
        return set(nx.descendants(self.graph, name))

    def get_downstream_dependents(self, name: str) -> set[str]:
        """Compute all declarations that depend on name."""
        if name not in self.graph:
            return set()
        return set(nx.ancestors(self.graph, name))

    def verify_no_downstream_leakage(
        self,
        target_name: str,
        candidate_premises: list[str],
    ) -> tuple[bool, list[str]]:
        """Verify that no candidate premise depends on the target theorem."""
        downstream = self.get_downstream_dependents(target_name)
        downstream.add(target_name)
        
        leaked = [p for p in candidate_premises if p in downstream]
        return (len(leaked) == 0, leaked)

    def build_eligible_environment(
        self,
        target_name: str,
        all_premises: dict[str, PremiseDecl],
        toolchain: str = "leanprover/lean4:v4.8.0",
    ) -> EnvironmentSpec:
        """Create an EnvironmentSpec excluding target_name and all downstream dependents."""
        downstream = self.get_downstream_dependents(target_name)
        downstream.add(target_name)

        eligible = {
            k: v for k, v in all_premises.items()
            if k not in downstream
        }

        return EnvironmentSpec(
            toolchain=toolchain,
            eligible_premises=eligible,
            declaration_prefix=target_name,
        )

    def premise_reachability_certificate(self) -> dict:
        """Report the mathematical declaration cover without changing premises.

        A redundant edge here is redundant for unweighted graph reachability
        only, not a valid replacement for a direct Lean premise or proof step.
        """
        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError("reachability certificate requires acyclic declarations")
        cover = nx.transitive_reduction(self.graph)
        retained = sorted(cover.edges())
        omitted = []
        for source, target in sorted(self.graph.edges()):
            if cover.has_edge(source, target):
                continue
            # Deterministic shortest path in the reduced graph, rather than
            # relying on the original insertion order.
            paths = [(source,)]
            seen = {source}
            for path in paths:
                if path[-1] == target:
                    omitted.append({"edge": (source, target), "witness": path})
                    break
                for child in sorted(cover.successors(path[-1])):
                    if child not in seen:
                        seen.add(child)
                        paths.append((*path, child))
            else:
                raise AssertionError("cover did not preserve reachability")
        return {"retained": retained, "omitted": omitted}
