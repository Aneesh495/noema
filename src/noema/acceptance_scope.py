"""Scope-aware statements for the sampled acceptance campaign.

This runner produces local observations, not evidence of every original gate.
A valid partial bundle is useful, but it cannot be promoted to full acceptance.
"""
from __future__ import annotations

import math

COMMANDS = ("make bootstrap", "make doctor", "make build", "make test", "make demo", "make bench")


def command_observations():
    return [{"cmd": command, "status": "not_executed", "exit": None} for command in COMMANDS]


def _counts(metrics):
    total = metrics["total_theorems"]
    attempted = metrics["attempted"]
    solved = metrics["solved"]
    outcomes = metrics["outcomes"]
    if (any(type(x) is not int for x in (total, attempted, solved))
            or not 0 <= solved <= attempted <= total
            or any(type(n) is not int or n < 0 for n in outcomes.values())
            or sum(outcomes.values()) != attempted
            or not math.isclose(metrics["solve_rate"], solved / max(1, attempted),
                                rel_tol=1e-12, abs_tol=1e-12)):
        raise ValueError("inconsistent benchmark counts or solve rate")
    return {"total": total, "attempted": attempted, "solved": solved}


def _kernel_observations(throughput):
    from noema.formal.types import TransitionStatus

    rows = throughput["kernel_samples"]
    if len(rows) != 15:
        raise ValueError("Missing raw kernel transition observations")
    statuses = {s.value for s in TransitionStatus}
    durations = []
    accepted = 0
    for i, row in enumerate(rows):
        duration = row["duration_ms"]
        valid = row["transition_valid"]
        status = row["transition_status"]
        items = row["items_processed"]
        if (row["sample_id"] != i or row["workload_type"] != "kernel_transition"
                or not math.isfinite(duration) or duration <= 0
                or status not in statuses or type(valid) is not bool
                or (valid and status not in {"success", "proved"})
                or type(items) is not int or items != int(valid)
                or not math.isclose(row["throughput_per_sec"], items / duration * 1000,
                                    rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError("Invalid raw kernel transition observation")
        durations.append(duration)
        accepted += items
    rate = accepted / math.fsum(durations) * 1000
    if not math.isclose(throughput["kernel_transition_throughput_per_sec"], rate,
                        rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Kernel throughput disagrees with raw accepted transitions")
    return len(rows), accepted


def scope_summary(source, datasets, retrieval, benchmarks, ablations, perturbations, throughput):
    attempted_transitions, accepted_transitions = _kernel_observations(throughput)
    mode = source["campaign_mode"]
    if mode not in {"fast_sample", "standard_sample"}:
        raise ValueError("unknown campaign scope")
    if datasets["public_origin"] != "local_logic_templates" or datasets["minif2f_origin"] != "local_arithmetic_templates":
        raise ValueError("unexpected external fixture provenance")
    counts = {name: _counts(benchmarks[name]) for name in ("controlled", "public", "minif2f")}
    expected = (5, 3, 3) if mode == "fast_sample" else (50, 30, 24)
    keys = ("num_controlled_eval", "num_public_heldout", "num_minif2f")
    for name, key, limit in zip(counts, keys, expected):
        if counts[name]["total"] != datasets[key] or counts[name]["attempted"] != min(limit, datasets[key]):
            raise ValueError("benchmark scope disagrees with actual campaign sampling")
    audit = datasets["split_audit"]
    if (audit["num_train"] != datasets["num_controlled_train"]
            or audit["num_eval"] != datasets["num_controlled_eval"]
            or any(audit[key] != 0 for key in ("statement_collisions", "name_collisions", "id_collisions"))):
        raise ValueError("invalid or contaminated split accounting")

    seeds = sorted({r["seed"] for r in ablations["depth_runs"] + ablations["strategy_runs"]})
    expected_seeds = [42] if mode == "fast_sample" else [42, 43, 44]
    if seeds != expected_seeds:
        raise ValueError("ablation seed labels disagree with campaign mode")
    for row in ablations["depth_runs"] + ablations["strategy_runs"]:
        _counts(row["metrics"])

    def gate(status, description, **observations):
        return {"status": status, "description": description, "observations": observations}

    variants = perturbations.get("perturbation_observations")
    if variants is not None:
        count = perturbations["total_perturbations_tested"]
        observed = sum(row["valid"] for row in variants)
        if (len(variants) != count or observed != perturbations["perturbation_invariance_passes"]
                or any(type(row["valid"]) is not bool or (row["valid"] and row["status"] != "verified")
                       for row in variants)):
            raise ValueError("inconsistent native perturbation observations")
    return {
        "schema": "noema-partial-campaign-v1",
        "status": "PARTIAL",
        "campaign_mode": mode,
        "gates": {
            "NA01": gate("unverified", "Build and test commands not executed by this campaign"),
            "NA02": gate("partial", "Generated controlled split audit only",
                         train=datasets["num_controlled_train"], evaluation=datasets["num_controlled_eval"]),
            "NA03": gate("partial", "One architecture checkpoint and probe, not trained multi-seed evidence"),
            "NA04": gate("partial" if retrieval["eligible_queries"] else "unverified",
                         "Local lexical fixture label overlap, not external learned retrieval",
                         eligible=retrieval["eligible_queries"], unique=retrieval["unique_statements"]),
            "NA05": gate("partial", "Sample of controlled held-out suite", **counts["controlled"]),
            "NA06": gate("partial", "Local logic template sample, not external Mathlib", **counts["public"]),
            "NA07": gate("partial", "Local arithmetic template sample, not external miniF2F", **counts["minif2f"]),
            "NA08": gate("unverified", "No independent formal transition trace reconciliation supplied"),
            "NA09": gate("partial", "Sampled depth and strategy runs; seed labels are not trained-seed evidence",
                         depth_runs=len(ablations["depth_runs"]), strategy_runs=len(ablations["strategy_runs"]),
                         seed_labels=seeds),
            "NA10": gate("partial", ("Local reflexivity variants checked by Lean; certificate-audit negative controls, not full perturbation invariance"
                          if variants is not None else "Statement hash and certificate audit controls, not kernel perturbation invariance"),
                         perturbations=perturbations["total_perturbations_tested"],
                         native_verified=perturbations["perturbation_invariance_passes"] if variants is not None else 0,
                         invalid_rejected=perturbations["invalid_cases_rejected"]),
            "NA11": gate("partial", "Local timed forward passes and observed accepted transition calls",
                         neural_short=len(throughput["short_samples"]), neural_long=len(throughput["long_samples"]),
                         transition_attempts=attempted_transitions, transition_accepted=accepted_transitions),
            "NA12": gate("unverified", "Checked demo and full acceptance independently unverified"),
        },
    }
