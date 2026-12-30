"""Bounded, data-only interface to the original propositional tableau solver."""
import itertools
import json
import re

from tableau import Atom, Not, And, Or, Imp, SemanticTableauProver

TOKEN = re.compile(r"\s*(->|[A-E!&|()])")


def parse(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 120:
        raise ValueError("Enter a formula of 1–120 characters.")
    text = text.strip()
    pos, tokens = 0, []
    while pos < len(text):
        match = TOKEN.match(text, pos)
        if not match:
            raise ValueError("Use atoms A–E and operators !, &, |, ->, parentheses.")
        tokens.append(match.group(1))
        pos = match.end()
    if len(tokens) > 27:
        raise ValueError("Use at most 27 tokens.")
    index, nodes = 0, 0

    def node(result):
        nonlocal nodes
        nodes += 1
        if nodes > 15:
            raise ValueError("Use at most 15 formula nodes.")
        return result

    def take(expected=None):
        nonlocal index
        if index >= len(tokens):
            return None
        token = tokens[index]
        if expected is not None and token != expected:
            return None
        index += 1
        return token

    def unary():
        if take("!"):
            return node(Not(unary()))
        if take("("):
            result = implies()
            if not take(")"):
                raise ValueError("Missing closing parenthesis.")
            return result
        token = take()
        if token not in ("A", "B", "C", "D", "E"):
            raise ValueError("Expected an atom or parenthesized formula.")
        return node(Atom(token))

    def conjunction():
        result = unary()
        while take("&"):
            result = node(And(result, unary()))
        return result

    def disjunction():
        result = conjunction()
        while take("|"):
            result = node(Or(result, conjunction()))
        return result

    def implies():
        result = disjunction()
        if take("->"):
            result = node(Imp(result, implies()))
        return result

    result = implies()
    if index != len(tokens):
        raise ValueError("Unexpected trailing token.")
    return result


def atoms(f):
    if isinstance(f, Atom):
        return {f.name}
    if isinstance(f, Not):
        return atoms(f.inner)
    return atoms(f.left) | atoms(f.right)


def evaluate(f, values):
    if isinstance(f, Atom):
        return values[f.name]
    if isinstance(f, Not):
        return not evaluate(f.inner, values)
    left, right = evaluate(f.left, values), evaluate(f.right, values)
    if isinstance(f, And):
        return left and right
    if isinstance(f, Or):
        return left or right
    if isinstance(f, Imp):
        return not left or right
    raise TypeError("Unknown formula node")


def solve(text):
    try:
        f = parse(text)
    except ValueError as e:
        return {"error": str(e)}
    names = sorted(atoms(f))
    table = []
    for bits in itertools.product((False, True), repeat=len(names)):
        env = dict(zip(names, bits))
        table.append({"values": env, "truth": evaluate(f, env)})
    native_valid, branches = SemanticTableauProver(max_depth=50).prove(f)
    literal_valid = all(row["truth"] for row in table)
    if native_valid != literal_valid:
        raise RuntimeError("Native tableau disagrees with independent truth table.")
    shown = []
    for branch in branches:
        trues = {s.formula.name for s in branch.formulas if s.sign and isinstance(s.formula, Atom)}
        falses = {s.formula.name for s in branch.formulas if not s.sign and isinstance(s.formula, Atom)}
        overlap = sorted(trues & falses)
        if branch.is_closed != bool(overlap):
            raise RuntimeError("Native closure disagrees with literal atomic contradiction.")
        shown.append({"closed":branch.is_closed, "formulas":[str(s) for s in branch.formulas],
                      "contradictions":overlap})
    return {"formula":str(f), "valid":native_valid, "atoms":names, "branches":shown, "truthTable":table,
            "counterexample":next((row["values"] for row in table if not row["truth"]), None)}


def dispatch(text):
    return json.dumps(solve(text),ensure_ascii=False,sort_keys=True)
