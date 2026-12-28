"""Uncertainty quantification, Expected Calibration Error (ECE), and temperature scaling."""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Sequence
from noema.conformal_rank import bounded_conformal_threshold


_INTEGER_LABELS = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _probability_rows(probs: torch.Tensor, *, allow_empty: bool = False) -> None:
    if probs.ndim != 2 or probs.shape[1] == 0 or (not allow_empty and probs.shape[0] == 0):
        raise ValueError("probabilities must be a nonempty row matrix")
    if not torch.is_floating_point(probs):
        raise ValueError("probabilities must be floating-point")
    if not torch.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("invalid probability entries")
    sums = probs.sum(dim=-1)
    tolerance = max(1e-6, 4 * torch.finfo(probs.dtype).eps)
    if not torch.allclose(sums, torch.ones_like(sums), atol=tolerance, rtol=0):
        raise ValueError("probabilities must sum to one per row")


def _class_targets(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if targets.shape != (probs.shape[0],) or targets.dtype not in _INTEGER_LABELS:
        raise ValueError("targets must be one integer class per row")
    if targets.device != probs.device:
        raise ValueError("targets and probabilities must share a device")
    if (targets < 0).any() or (targets >= probs.shape[1]).any():
        raise ValueError("target class outside probability rows")
    return targets.long()


@dataclass(frozen=True)
class CalibrationMetrics:
    """Quantitative metrics evaluating prediction calibration and confidence alignment."""
    expected_calibration_error: float
    max_calibration_error: float
    brier_score: float
    optimal_temperature: float


class TemperatureCalibrator(nn.Module):
    """Post-hoc temperature scaling calibrator for classification logits.
    
    References:
    - Guo et al. (2017) On Calibration of Modern Neural Networks
    """

    def __init__(self, init_temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor([float(init_temperature)]))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by learned temperature parameter."""
        temp = torch.clamp(self.temperature, min=0.01, max=50.0)
        return logits / temp

    def fit(
        self,
        val_logits: torch.Tensor,
        val_targets: torch.Tensor,
        lr: float = 0.01,
        max_iters: int = 100,
    ) -> float:
        """Optimize temperature parameter using NLL loss on held-out validation data."""
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iters)
        criterion = nn.CrossEntropyLoss()

        def eval_loss():
            optimizer.zero_grad()
            scaled = self.forward(val_logits)
            loss = criterion(scaled, val_targets)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        return float(self.temperature.item())

    @staticmethod
    def compute_ece(
        probs: torch.Tensor,
        targets: torch.Tensor,
        num_bins: int = 15,
    ) -> tuple[float, float, float]:
        """Compute Expected Calibration Error (ECE), Max Calibration Error (MCE), and Brier Score."""
        _probability_rows(probs)
        targets = _class_targets(probs, targets)
        if type(num_bins) is not int or num_bins <= 0:
            raise ValueError("num_bins must be a positive integer")
        # Work with the represented probabilities in binary64, including
        # bin boundaries and accumulation, rather than default float32.
        probs = probs.to(torch.float64)
        confidences, predictions = torch.max(probs, dim=-1)
        accuracies = predictions.eq(targets)

        bin_boundaries = torch.arange(num_bins + 1, device=probs.device, dtype=probs.dtype) / num_bins
        ece = torch.zeros(1, device=probs.device, dtype=probs.dtype)
        mce = torch.zeros(1, device=probs.device, dtype=probs.dtype)

        n_samples = probs.shape[0]

        for i in range(num_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]

            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.to(probs.dtype).mean()

            if prop_in_bin.item() > 0:
                acc_in_bin = accuracies[in_bin].to(probs.dtype).mean()
                conf_in_bin = confidences[in_bin].mean()
                gap = torch.abs(acc_in_bin - conf_in_bin)
                ece += gap * (in_bin.sum().to(probs.dtype) / n_samples)
                mce = torch.maximum(mce, gap)

        # Brier Score: 1/N * sum (p_i - y_i)^2
        one_hot = torch.zeros_like(probs).scatter_(-1, targets.unsqueeze(-1), 1.0)
        brier = torch.mean(torch.sum((probs - one_hot) ** 2, dim=-1))

        return float(ece.item()), float(mce.item()), float(brier.item())


class ConformalTacticPredictor:
    """Split conformal prediction for tactical actions with formal coverage guarantees."""

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha  # Desired error rate (1 - coverage)
        self.quantile_threshold: float = 1.0

    def calibrate(self, val_probs: torch.Tensor, val_targets: torch.Tensor) -> float:
        """Compute non-conformity quantile on calibration set."""
        _probability_rows(val_probs)
        val_targets = _class_targets(val_probs, val_targets)
        n = val_probs.shape[0]
        # Non-conformity score: 1.0 - true_class_probability
        true_probs = val_probs[torch.arange(n, device=val_probs.device), val_targets]
        scores = 1.0 - true_probs

        # Exact order statistic, with full bounded support when the requested
        # rank is beyond the calibration sample.
        self.quantile_threshold = bounded_conformal_threshold(
            scores.detach().cpu().tolist(), self.alpha
        )
        return self.quantile_threshold

    def predict_set(self, test_probs: torch.Tensor) -> list[list[int]]:
        """Generate prediction sets for candidate tactic choices ensuring coverage guarantee."""
        _probability_rows(test_probs, allow_empty=True)
        sets: list[list[int]] = []
        # Score for any class k is 1.0 - p_k <= threshold  <=>  p_k >= 1.0 - threshold

        for i in range(test_probs.shape[0]):
            cands = torch.nonzero(1.0 - test_probs[i] <= self.quantile_threshold).squeeze(-1).tolist()
            if isinstance(cands, int):
                cands = [cands]
            elif not cands:
                # If empty set, include argmax as standard fallback
                cands = [int(torch.argmax(test_probs[i]).item())]
            sets.append(cands)

        return sets


@dataclass(frozen=True)
class VectorBrierPartition:
    """A finite mathematical decomposition for an explicit row partition."""
    score: float
    reliability: float
    resolution: float
    uncertainty: float
    within_group_variance: float
    within_group_covariance: float

    @property
    def reconstructed_score(self) -> float:
        return (self.reliability - self.resolution + self.uncertainty
                + self.within_group_variance - 2*self.within_group_covariance)


def vector_brier_partition(
    probabilities: torch.Tensor, labels: torch.Tensor, groups: torch.Tensor,
) -> VectorBrierPartition:
    """Offline categorical squared-error decomposition for a supplied partition.

    All rows are equally weighted; the uncertainty is the vector one-hot
    variance. Grouping can be arbitrary, not just equal forecasts. The signed
    correction accounts for variation within each group. This helper is
    independent of training, temperature fitting and tactic selection.
    """
    if probabilities.ndim != 2 or probabilities.shape[0] == 0 or probabilities.shape[1] == 0:
        raise ValueError("probabilities must be a nonempty row matrix")
    n, k = probabilities.shape
    if labels.shape != (n,) or groups.shape != (n,):
        raise ValueError("labels and groups must identify every row")
    p = probabilities.detach().cpu().to(torch.float64)
    labels = labels.detach().cpu()
    groups = groups.detach().cpu()
    if labels.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("labels must be integer class indices")
    if groups.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("partition identifiers must be integers")
    if not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("invalid probability entries")
    if not torch.allclose(p.sum(dim=1), torch.ones(n, dtype=p.dtype), atol=1e-7, rtol=0):
        raise ValueError("probabilities must sum to one per row")
    if (labels < 0).any() or (labels >= k).any():
        raise ValueError("class index outside probability rows")
    y = torch.nn.functional.one_hot(labels.long(), num_classes=k).to(p.dtype)
    avg = y.mean(dim=0)
    score = (p-y).square().sum().item()/n
    uncertainty = (y-avg).square().sum().item()/n
    rel = res = var = cov = 0.0
    for group in torch.unique(groups):
        mask = groups == group
        pg, yg = p[mask], y[mask]
        pbar, ybar = pg.mean(dim=0), yg.mean(dim=0)
        weight = len(pg)/n
        rel += weight*(pbar-ybar).square().sum().item()
        res += weight*(ybar-avg).square().sum().item()
        var += (pg-pbar).square().sum().item()/n
        cov += ((pg-pbar)*(yg-ybar)).sum().item()/n
    return VectorBrierPartition(score, rel, res, uncertainty, var, cov)
