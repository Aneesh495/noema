"""Raw benchmark observations distinguish attempted and accepted transitions."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from noema.benchmarks.throughput import BenchmarkRunner, BenchmarkSample, get_current_rss_mb
from noema.formal.types import TransitionStatus


class ScriptedBridge:
    def __init__(self, results):
        self.results = iter(results)

    def get_initial_state(self, theorem):
        return object(), None

    def step(self, *args, **kwargs):
        status, valid = next(self.results)
        return SimpleNamespace(status=status, is_valid_transition=valid)


def test_transition_rates_count_only_accepted_results(monkeypatch, tmp_path):
    bridge = ScriptedBridge([
        (TransitionStatus.PROVED, True),
        (TransitionStatus.INVALID_TACTIC, False),
        (TransitionStatus.SUCCESS, True),
        (TransitionStatus.TIMEOUT, False),
        (TransitionStatus.SUCCESS, False),
    ])
    runner = BenchmarkRunner(bridge)
    clock = iter([0.0, 0.1, 1.0, 1.2, 2.0, 2.3, 3.0, 3.3, 4.0, 4.1])
    monkeypatch.setattr("noema.benchmarks.throughput.time.perf_counter", lambda: next(clock))
    samples = runner.benchmark_kernel_transitions(5)
    assert [s.items_processed for s in samples] == [1, 0, 1, 0, 0]
    assert [s.transition_status for s in samples] == ["proved", "invalid_tactic", "success", "timeout", "success"]
    assert [s.transition_valid for s in samples] == [True, False, True, False, False]
    assert samples[1].throughput_per_sec == samples[3].throughput_per_sec == 0
    n = BenchmarkSample(sample_id=0, workload_type="neural_short", duration_ms=20,
                        items_processed=10, throughput_per_sec=500, memory_rss_mb=1)
    monkeypatch.setattr(runner, "benchmark_neural_throughput", lambda **_: ([n], [n]))
    monkeypatch.setattr(runner, "benchmark_kernel_transitions", lambda **_: samples)
    report = runner.run_full_benchmark(tmp_path)
    assert len(report.kernel_samples) == 5
    assert report.kernel_transition_throughput_per_sec == pytest.approx(2.0)


@pytest.mark.parametrize("platform,maxrss", [("linux", 512 * 1024), ("darwin", 512 * 1024 * 1024)])
def test_peak_rss_platform_units(monkeypatch, platform, maxrss):
    import resource
    import sys
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=maxrss))
    assert get_current_rss_mb() == 512.0


@pytest.mark.parametrize("clock", [(1.0, 1.0), (1.0, 0.5), (0.0, float("inf"))])
def test_invalid_timing_cannot_produce_benchmark_evidence(monkeypatch, clock):
    runner = BenchmarkRunner(ScriptedBridge([(TransitionStatus.PROVED, True)]))
    ticks = iter(clock)
    monkeypatch.setattr("noema.benchmarks.throughput.time.perf_counter", lambda: next(ticks))
    with pytest.raises(ValueError, match="duration"):
        runner.benchmark_kernel_transitions(1)


def test_kernel_scope_rejects_empty_or_inflated_raw_samples():
    from noema.acceptance_scope import _kernel_observations
    rows = [{"sample_id": i, "workload_type": "kernel_transition", "duration_ms": 100.0,
             "transition_status": "proved" if i == 0 else "timeout", "transition_valid": i == 0,
             "items_processed": int(i == 0), "throughput_per_sec": 10.0 if i == 0 else 0.0}
            for i in range(15)]
    evidence = {"kernel_samples": rows, "kernel_transition_throughput_per_sec": 1 / 1.5}
    assert _kernel_observations(evidence) == (15, 1)
    evidence["kernel_transition_throughput_per_sec"] = 10.0
    with pytest.raises(ValueError, match="throughput"):
        _kernel_observations(evidence)
    evidence["kernel_transition_throughput_per_sec"] = 1 / 1.5
    rows[1]["transition_valid"] = True
    rows[1]["items_processed"] = 1
    with pytest.raises(ValueError, match="observation"):
        _kernel_observations(evidence)
