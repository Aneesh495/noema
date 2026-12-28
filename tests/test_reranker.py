"""Tests for cross-encoder premise reranking with joint attention."""

import pytest
import torch
from noema.contracts.environment import PremiseDecl
from noema.contracts.states import ProofGoal
from noema.retrieval.reranker import PremiseCrossEncoder, PremiseReranker
from noema.tokenizer.math_tokenizer import MathTokenizer


@pytest.fixture
def tokenizer() -> MathTokenizer:
    tok = MathTokenizer()
    tok.train_from_corpus([
        "∀ (x y : Nat), x + y = y + x",
        "Nat.add_comm : ∀ (n m : Nat), n + m = m + n",
        "Nat.zero_add : ∀ (n : Nat), 0 + n = n",
        "Nat.mul_comm : ∀ (n m : Nat), n * m = m * n",
    ])
    return tok


def test_cross_encoder_forward_pass():
    model = PremiseCrossEncoder(
        vocab_size=100,
        d_model=32,
        num_layers=2,
        num_heads=2,
        d_ff=64,
        max_seq_len=64,
    )
    model.eval()

    input_ids = torch.randint(0, 100, (2, 16))
    attn_mask = torch.ones(2, 16)
    logits = model(input_ids, attention_mask=attn_mask)

    assert logits.shape == (2,)


def test_premise_reranker_ranking(tokenizer):
    model = PremiseCrossEncoder(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        num_layers=2,
        num_heads=2,
        d_ff=64,
        max_seq_len=128,
    )
    reranker = PremiseReranker(model=model, tokenizer=tokenizer)

    goal = ProofGoal(
        goal_id="g1",
        mvar_id="?m1",
        target="x + y = y + x",
        hypotheses=[],
    )

    candidates = [
        PremiseDecl(
            name="Nat.add_comm",
            module="Init.Data.Nat.Basic",
            type_str="∀ (n m : Nat), n + m = m + n",
        ),
        PremiseDecl(
            name="Nat.zero_add",
            module="Init.Data.Nat.Basic",
            type_str="∀ (n : Nat), 0 + n = n",
        ),
    ]

    results = reranker.rerank(goal, candidates, top_k=2)
    assert len(results) == 2
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert 0.0 <= results[0].score <= 1.0
    assert results[0].score >= results[1].score


def test_premise_reranker_empty_candidates(tokenizer):
    model = PremiseCrossEncoder(vocab_size=tokenizer.vocab_size, d_model=16, num_layers=1, num_heads=2)
    reranker = PremiseReranker(model=model, tokenizer=tokenizer)
    goal = ProofGoal(goal_id="g1", mvar_id="?m1", target="x = x", hypotheses=[])
    res = reranker.rerank(goal, [])
    assert res == []


def test_bounded_attention_reranker_matches_real_unbatched_reference(tokenizer):
    import statistics
    import time
    from noema.retrieval.reranker import _RERANK_ATTENTION_CELLS

    torch.manual_seed(104)
    model = PremiseCrossEncoder(vocab_size=tokenizer.vocab_size, d_model=32,
        num_layers=1, num_heads=2, d_ff=64, max_seq_len=128, dropout=0.)
    reranker = PremiseReranker(model, tokenizer, max_seq_len=128)
    goal = ProofGoal(goal_id="g1", mvar_id="?m1", target="x + y = y + x", hypotheses=[])
    candidates = [
        PremiseDecl(name=f"p{i}", module="Test", type_str=("Nat.add_comm " * 160 if i%24==0
                   else "Nat.zero_add " * (1+i%4)))
        for i in range(96)
    ]
    shapes = []
    hook = model.register_forward_pre_hook(lambda _, args: shapes.append(tuple(args[0].shape)))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        times = [[], []]
        costs = [[], []]
        for rep in range(3):
            results = [None, None]
            for side in ((0,1) if rep%2==0 else (1,0)):
                shapes.clear()
                start = time.perf_counter()
                results[side] = (prior_rerank(reranker, goal, candidates, 96) if side==0
                                 else reranker.rerank(goal, candidates, 96))
                times[side].append((time.perf_counter()-start)*1000)
                costs[side].append((sum(b*w*w for b,w in shapes), max(b*w*w for b,w in shapes)))
            prior_scores = {x.premise_name:x.score for x in results[0]}
            actual_scores = {x.premise_name:x.score for x in results[1]}
            assert prior_scores.keys() == actual_scores.keys()
            assert all(abs(prior_scores[k]-actual_scores[k]) <= 2e-6 for k in prior_scores)
            assert costs[1][-1][1] <= max(_RERANK_ATTENTION_CELLS, 128**2)
            assert costs[1][-1][0] < costs[0][-1][0]
        print(f"RERANK shape cells total/peak {costs[0][0]} -> {costs[1][0]}, "
              f"paired {statistics.median(times[0]):.3f} -> {statistics.median(times[1]):.3f} ms")
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        assert [r.premise_name for r in reranker.rerank(goal,candidates,12)] == [p.name for p in candidates[:12]]
    finally:
        hook.remove()
        torch.set_num_threads(previous_threads)


from noema.retrieval.reranker import ScoredPremise
from typing import Sequence

def prior_rerank(
    self,
    goal: ProofGoal,
    candidate_premises: Sequence[PremiseDecl],
    top_k: int = 10,
) -> list[ScoredPremise]:
    """Rerank candidate premises according to joint cross-attention relevance."""
    if not candidate_premises:
        return []

    self.model.eval()
    batch_tokens = []
    max_len = 0

    # Construct concatenated joint strings: "⊢ goal_target [SEP] premise_type"
    for p in candidate_premises:
        joint_text = f"⊢ {goal.target} [SEP] {p.name} : {p.type_str}"
        ids = self.tokenizer.encode(joint_text)
        if len(ids) > self.max_seq_len:
            ids = ids[: self.max_seq_len]
        batch_tokens.append(ids)
        max_len = max(max_len, len(ids))

    # Pad batch
    bsz = len(batch_tokens)
    input_ids = torch.full((bsz, max_len), self.tokenizer.pad_token_id, dtype=torch.long, device=self.device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.float32, device=self.device)

    for i, ids in enumerate(batch_tokens):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
        attn_mask[i, : len(ids)] = 1.0

    with torch.no_grad():
        logits = self.model(input_ids, attention_mask=attn_mask)
        scores = torch.sigmoid(logits).cpu().tolist()

    if isinstance(scores, float):
        scores = [scores]

    scored: list[ScoredPremise] = []
    for i, p in enumerate(candidate_premises):
        scored.append(
            ScoredPremise(
                premise_name=p.name,
                score=float(scores[i]),
                statement=p.type_str,
                rank=0,
            )
        )

    # Sort by score descending
    scored.sort(key=lambda sp: sp.score, reverse=True)
    for rank, sp in enumerate(scored[:top_k], start=1):
        object.__setattr__(sp, "rank", rank)

    return scored[:top_k]

