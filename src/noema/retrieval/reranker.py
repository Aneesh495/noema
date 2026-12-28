"""Cross-encoder neural reranker with joint goal-premise cross-attention."""

from __future__ import annotations

import math
import heapq
from bisect import bisect_left, bisect_right
from itertools import pairwise, chain
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Sequence
from noema.contracts.environment import PremiseDecl
from noema.contracts.states import ProofGoal
from noema.tokenizer.math_tokenizer import MathTokenizer


@dataclass(frozen=True)
class ScoredPremise:
    """A candidate premise scored by cross-encoder joint relevance."""
    premise_name: str
    score: float
    statement: str
    rank: int


class PremiseCrossEncoder(nn.Module):
    """Deep cross-encoder model scoring joint (goal, premise) relevance."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Compute scalar relevance logit for concatenated goal-premise token sequence."""
        bsz, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.embedding(input_ids) + self.pos_embedding(positions)

        src_key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        h = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Pooled representation (first token / CLS token representation)
        cls_rep = h[:, 0, :]
        logits = self.classifier(cls_rep).squeeze(-1)
        return logits



# Bound padded attention work per forward, with one unusually long example
# still permitted to run alone. This is a shape budget, not a byte estimate.
_RERANK_ATTENTION_CELLS = 262_144


def _rerank_batches(lengths: list[int]) -> list[list[int]]:
    if len(lengths) * max(lengths) ** 2 <= _RERANK_ATTENTION_CELLS:
        return [list(range(len(lengths)))]
    batches: list[list[int]] = []
    batch: list[int] = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        width = max(1, lengths[i])
        if batch and ((len(batch) + 1) * width**2 > _RERANK_ATTENTION_CELLS
                      or width > 2 * max(1, lengths[batch[0]])):
            batches.append(batch)
            batch = []
        batch.append(i)
    if batch:
        batches.append(batch)
    return batches


def _ranked_premises(candidates: Sequence[PremiseDecl], scores: list[float],
                     top_k: int) -> list[ScoredPremise]:
    """Select the stable score prefix before materializing response objects."""
    n = len(scores)
    if 0 < top_k * 4 < n and all(math.isfinite(score) for score in scores):
        # Candidate retrieval can already be ordered. Descending ties retain
        # their first occurrence; ascending ties at the cutoff must do so too.
        if scores[0] >= scores[-1] and all(a >= b for a, b in pairwise(scores)):
            indexes = list(range(top_k))
        elif scores[0] <= scores[-1] and all(a <= b for a, b in pairwise(scores)):
            cutoff = scores[n - top_k]
            left, right = bisect_left(scores, cutoff), bisect_right(scores, cutoff)
            need = top_k - (n - right)
            indexes = sorted(chain(range(left, left + need), range(right, n)),
                             key=scores.__getitem__, reverse=True)
        else:
            indexes = heapq.nlargest(top_k, range(n), key=scores.__getitem__)
    else:
        # Keep stable sorting and ordinary slice semantics for dense,
        # nonfinite, zero, and negative requests.
        indexes = sorted(range(n), key=scores.__getitem__, reverse=True)[:top_k]
    return [ScoredPremise(premise_name=candidates[i].name,
                          score=float(scores[i]), statement=candidates[i].type_str,
                          rank=rank) for rank, i in enumerate(indexes, 1)]


class PremiseReranker:
    """Manages cross-encoder scoring and reranking over candidate premises."""

    def __init__(
        self,
        model: PremiseCrossEncoder,
        tokenizer: MathTokenizer,
        device: torch.device | None = None,
        max_seq_len: int = 512,
    ):
        self.device = device or torch.device("cpu")
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def rerank(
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

        # Construct concatenated joint strings: "⊢ goal_target [SEP] premise_type"
        for p in candidate_premises:
            joint_text = f"⊢ {goal.target} [SEP] {p.name} : {p.type_str}"
            ids = self.tokenizer.encode(joint_text)
            if len(ids) > self.max_seq_len:
                ids = ids[: self.max_seq_len]
            batch_tokens.append(ids)

        # Length buckets retain each item's original token positions and mask;
        # restore scores by original candidate index before stable ranking.
        scores = [0.0] * len(batch_tokens)
        for indexes in _rerank_batches([len(ids) for ids in batch_tokens]):
            max_len = max(len(batch_tokens[i]) for i in indexes)
            bsz = len(indexes)
            input_ids = torch.full((bsz, max_len), self.tokenizer.pad_token_id, dtype=torch.long, device=self.device)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.float32, device=self.device)
            for row, i in enumerate(indexes):
                ids = batch_tokens[i]
                input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attn_mask[row, : len(ids)] = 1.0
            with torch.no_grad():
                logits = self.model(input_ids, attention_mask=attn_mask)
                batch_scores = torch.sigmoid(logits).cpu().tolist()
            if isinstance(batch_scores, float):
                batch_scores = [batch_scores]
            for i, score in zip(indexes, batch_scores, strict=True):
                scores[i] = score

        return _ranked_premises(candidate_premises, scores, top_k)
