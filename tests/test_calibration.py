"""Tests for uncertainty quantification, ECE calibration, and conformal prediction sets."""

import pytest
import torch
from noema.models.calibration import ConformalTacticPredictor, TemperatureCalibrator


def test_compute_ece_perfect_calibration():
    # Exactly confident with 100% accuracy -> ECE = 0.0
    probs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([0, 1, 0, 1])

    ece, mce, brier = TemperatureCalibrator.compute_ece(probs, targets, num_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-5)
    assert mce == pytest.approx(0.0, abs=1e-5)
    assert brier == pytest.approx(0.0, abs=1e-5)


def test_temperature_scaling_optimization():
    torch.manual_seed(42)
    calibrator = TemperatureCalibrator(init_temperature=1.0)

    # Create overconfident synthetic logits
    logits = torch.randn(200, 5) * 5.0
    targets = torch.randint(0, 5, (200,))

    orig_probs = torch.softmax(logits, dim=-1)
    orig_ece, _, _ = TemperatureCalibrator.compute_ece(orig_probs, targets)

    # Fit temperature
    opt_temp = calibrator.fit(logits, targets, lr=0.05, max_iters=50)
    assert opt_temp > 0.0

    scaled_probs = torch.softmax(calibrator(logits), dim=-1)
    calibrated_ece, _, _ = TemperatureCalibrator.compute_ece(scaled_probs, targets)

    # Calibration should improve ECE on overconfident data
    assert calibrated_ece <= orig_ece + 1e-4


def test_conformal_prediction_coverage():
    torch.manual_seed(123)
    # Generate 500 calibration samples
    val_probs = torch.softmax(torch.randn(500, 10), dim=-1)
    val_targets = torch.randint(0, 10, (500,))

    predictor = ConformalTacticPredictor(alpha=0.10)  # 90% target coverage
    threshold = predictor.calibrate(val_probs, val_targets)
    assert 0.0 <= threshold <= 1.0

    # Test on 200 held-out samples
    test_probs = torch.softmax(torch.randn(200, 10), dim=-1)
    test_targets = torch.randint(0, 10, (200,))

    pred_sets = predictor.predict_set(test_probs)
    assert len(pred_sets) == 200

    # Calculate empirical coverage
    covered = 0
    for i, target in enumerate(test_targets.tolist()):
        if target in pred_sets[i]:
            covered += 1

    empirical_coverage = covered / 200.0
    # Expected around 90% (allow standard binomial sampling margin)
    assert empirical_coverage >= 0.80


def test_unsupported_rank_keeps_all_tactics_and_supported_rank_is_exact():
    calibrator = ConformalTacticPredictor(alpha=.05)
    scores = torch.tensor([[.9,.1]]*4,dtype=torch.float64)
    assert calibrator.calibrate(scores,torch.zeros(4,dtype=torch.long)) == 1.0
    assert calibrator.predict_set(torch.tensor([[1.,0.]])) == [[0,1]]
    calibrator = ConformalTacticPredictor(alpha=.2)
    p = torch.arange(1,10,dtype=torch.float64)/10
    cal = torch.stack((1-p,p),dim=1)
    threshold=calibrator.calibrate(cal,torch.zeros(9,dtype=torch.long))
    assert threshold == pytest.approx(.8)


def test_vector_partition_independent_exact_three_class_score():
    from fractions import Fraction
    from itertools import product
    from noema.models.calibration import vector_brier_partition

    # Enumerate 3-class row vectors over quarters. Labels and explicit
    # group partitions are unrelated to any trained model.
    vectors = [(a, b, 4-a-b) for a in range(5) for b in range(5-a)]
    for a, b in product(vectors, repeat=2):
        rows = [a, b]
        p = torch.tensor(rows, dtype=torch.float64)/4
        for labels in ([0, 1], [2, 2]):
            y = torch.tensor(labels)
            oracle = sum((Fraction(v,4)-int(c == target))**2
                         for row,target in zip(rows,labels)
                         for c,v in enumerate(row))/2
            for groups in ([0, 0], [0, 1]):
                r = vector_brier_partition(p, y, torch.tensor(groups))
                assert r.score == pytest.approx(float(oracle), abs=1e-14)
                assert r.reconstructed_score == pytest.approx(float(oracle), abs=1e-14)
                if groups == [0, 1]:
                    assert r.within_group_variance == 0
                    assert r.within_group_covariance == 0


def test_vector_partition_invalid_rows_and_group_relabeling():
    from noema.models.calibration import vector_brier_partition
    p = torch.tensor([[0.75,0.25,0.0],[0.5,0.25,0.25],[0.0,0.5,0.5]], dtype=torch.float64)
    y = torch.tensor([0,1,2])
    a = vector_brier_partition(p,y,torch.tensor([0,0,1]))
    b = vector_brier_partition(p,y,torch.tensor([9,9,-1]))
    assert a.reconstructed_score == pytest.approx(b.reconstructed_score)
    assert a.reliability == pytest.approx(b.reliability)
    with pytest.raises(ValueError):
        vector_brier_partition(p*0.5,y,torch.tensor([0,0,1]))
    with pytest.raises(ValueError):
        vector_brier_partition(p,y,torch.tensor([0.0,0.0,1.0]))


def test_calibration_rejects_invalid_distribution_and_empty_metric_batch():
    labels = torch.tensor([0])
    for invalid in [torch.tensor([[0.8, 0.8]]), torch.tensor([[float("nan"), 0.5]]),
                    torch.tensor([[-0.1, 1.1]])]:
        with pytest.raises(ValueError):
            TemperatureCalibrator.compute_ece(invalid, labels)
    with pytest.raises(ValueError):
        TemperatureCalibrator.compute_ece(torch.empty(0, 2), torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError):
        TemperatureCalibrator.compute_ece(torch.tensor([[0.6, 0.4]]), labels, num_bins=0)


def test_conformal_calibration_rejects_invalid_rows_without_replacing_threshold():
    predictor = ConformalTacticPredictor(alpha=0.5)
    valid = torch.tensor([[0.9, 0.1], [0.8, 0.2]], dtype=torch.float64)
    labels = torch.tensor([0, 0])
    threshold = predictor.calibrate(valid, labels)
    with pytest.raises(ValueError):
        predictor.calibrate(torch.tensor([[0.8, 0.8], [0.8, 0.2]]), labels)
    assert predictor.quantile_threshold == threshold
    with pytest.raises(ValueError):
        predictor.calibrate(valid, labels.reshape(2, 1))
    with pytest.raises(ValueError):
        predictor.predict_set(torch.tensor([[float("nan"), 0.5]]))
    assert predictor.predict_set(torch.empty(0, 2)) == []


def test_ece_double_precision_bin_edges_and_accumulation():
    # In mathematical bins (0.6, 0.7] and (0.7, 0.8], these two
    # represented float64 confidences belong to distinct bins.
    probabilities = torch.tensor([[0.7, 0.3], [0.71, 0.29]], dtype=torch.float64)
    ece, mce, brier = TemperatureCalibrator.compute_ece(
        probabilities, torch.tensor([0, 1]), num_bins=10
    )
    assert ece == pytest.approx(0.505, abs=1e-14)
    assert mce == pytest.approx(0.71, abs=1e-14)
    assert brier == pytest.approx(0.5941, abs=1e-14)
    # Binary-exact boundary belongs in the lower bin, not the next one.
    p = torch.tensor([[0.625, 0.375], [0.75, 0.25]], dtype=torch.float64)
    ece, mce, _ = TemperatureCalibrator.compute_ece(p, torch.tensor([0, 1]), num_bins=8)
    assert ece == pytest.approx(0.5625, abs=1e-14)
    assert mce == pytest.approx(0.75, abs=1e-14)
