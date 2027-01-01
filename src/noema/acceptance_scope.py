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


def scope_summary(source, datasets, retrieval, benchmarks, ablations, perturbations, throughput):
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
            "NA10": gate("partial", "Statement hash and certificate audit controls, not kernel perturbation invariance",
                         perturbations=perturbations["total_perturbations_tested"],
                         invalid_rejected=perturbations["invalid_cases_rejected"]),
            "NA11": gate("partial", "Local timed forward passes and attempted transition calls",
                         neural_short=len(throughput["short_samples"]), neural_long=len(throughput["long_samples"]),
                         transition_attempts=len(throughput["kernel_samples"])),
            "NA12": gate("unverified", "Checked demo and full acceptance independently unverified"),
        },
    }
