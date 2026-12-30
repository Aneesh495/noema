"""Lean 4 goal output and state parser."""

from __future__ import annotations

import re
from noema.contracts.states import LocalHypothesis, ProofGoal, ProofState


class GoalParser:
    """Parses raw Lean 4 goal state output into structured ProofGoal and ProofState objects."""

    _MVAR_PATTERN = re.compile(r"\?m\.\d+")
    _GOAL_HEADER = re.compile(r"^\d+\s+goals?\s*\n")

    @classmethod
    def parse_goals(cls, raw_output: str, prefix_mvar: str = "?m") -> list[ProofGoal]:
        text = raw_output.strip()
        if not text or text.casefold().removesuffix(".") == "no goals":
            return []

        # Lean may prefix its pretty-printed goals with a count. It is
        # metadata, not a goal. Retain the previous fallback for header-only
        # or otherwise unrecognized output rather than claiming success.
        body = cls._GOAL_HEADER.sub("", text)
        sections: list[str] = []
        current: list[str] = []
        has_target = False

        # Anonymous goals are separated by blank lines; a multiline target
        # may also have blank lines, so split only when the next block has
        # its own turnstile. Named goals are explicit boundaries.
        for block in re.split(r"\n[ \t]*\n+", body):
            if not block.strip():
                continue
            lines = block.splitlines()
            if has_target and any(line.strip().startswith("⊢ ") for line in lines):
                sections.append("\n".join(current))
                current = []
                has_target = False
            for line in lines:
                if line.startswith("case ") and current:
                    sections.append("\n".join(current))
                    current = []
                    has_target = False
                current.append(line)
                has_target |= line.strip().startswith("⊢ ")
        if current:
            sections.append("\n".join(current))
        if not sections:
            sections = [text]

        parsed_goals: list[ProofGoal] = []
        all_found_mvars: list[str] = cls._MVAR_PATTERN.findall(raw_output)

        for idx, sec in enumerate(sections):
            goal = cls._parse_single_goal(sec, goal_idx=idx, prefix_mvar=prefix_mvar)
            # Find metavariables present in other goals for coupling
            coupled = [m for m in all_found_mvars if m != goal.mvar_id]
            goal.coupled_mvars = sorted(list(set(coupled)))
            parsed_goals.append(goal)

        return parsed_goals

    @classmethod
    def _parse_single_goal(cls, text: str, goal_idx: int, prefix_mvar: str) -> ProofGoal:
        lines = text.strip().splitlines()
        hypotheses: list[LocalHypothesis] = []
        target = ""
        in_target = False
        target_lines: list[str] = []

        pending_name: str | None = None
        pending_parts: list[str] = []
        pending_indent = 0

        def flush_hypothesis() -> None:
            nonlocal pending_name, pending_parts
            if pending_name is None:
                return
            rest = " ".join(part for part in pending_parts if part)
            type_str, separator, value = rest.partition(":=")
            hypotheses.append(LocalHypothesis(
                name=pending_name,
                type_str=type_str.strip(),
                val_str=value.strip() if separator else None,
                is_let_binding=bool(separator),
            ))
            pending_name, pending_parts = None, []

        for line in lines:
            line_str = line.strip()
            if line.startswith("case ") and not in_target:
                flush_hypothesis()
                continue
            if line_str.startswith("⊢ "):
                flush_hypothesis()
                in_target = True
                target_lines.append(line_str[2:].strip())
            elif in_target:
                if line_str:
                    target_lines.append(line_str)
            elif line_str:
                indent = len(line) - len(line.lstrip())
                # A wrapped local declaration may contain additional colons:
                # indentation, not punctuation, identifies its continuation.
                if pending_name is not None and indent > pending_indent:
                    pending_parts.append(line_str)
                elif ":" in line_str:
                    flush_hypothesis()
                    name, rest = line_str.split(":", 1)
                    pending_name = name.strip()
                    pending_parts = [rest.strip()]
                    pending_indent = indent
        flush_hypothesis()

        target = " ".join(target_lines).strip()
        if not target and lines:
            # Fallback for short unadorned goal target
            target = lines[-1].strip()

        mvars_in_target = cls._MVAR_PATTERN.findall(target)
        mvar_id = mvars_in_target[0] if mvars_in_target else f"{prefix_mvar}.{goal_idx}"

        return ProofGoal(
            goal_id=f"g_{goal_idx}_{mvar_id.replace('?', '').replace('.', '_')}",
            target=target,
            hypotheses=hypotheses,
            mvar_id=mvar_id,
        )

    @classmethod
    def make_proof_state(
        cls,
        raw_output: str,
        env_hash: str = "",
        depth: int = 0,
        parent_state_id: str | None = None
    ) -> ProofState:
        goals = cls.parse_goals(raw_output)
        is_solved = len(goals) == 0
        state_id = ProofState.compute_state_id(goals, {}, env_hash=env_hash)
        return ProofState(
            state_id=state_id,
            goals=goals,
            parent_state_id=parent_state_id,
            depth=depth,
            is_terminal=is_solved,
            is_solved=is_solved,
        )
