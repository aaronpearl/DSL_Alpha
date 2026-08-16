from benchmarks.benchmark_pipeline import compare, run


def test_quick_benchmark_covers_core_pipeline_and_is_finite():
    result = run(quick=True)
    assert set(result["measurements"]) == {
        "operator_evaluation",
        "candidate_throughput",
        "validation_resampling",
        "portfolio_backtest",
    }
    for measurement in result["measurements"].values():
        assert measurement["seconds"] >= 0
        assert measurement["peak_mb"] >= 0


def test_benchmark_comparison_rejects_numerical_change_and_large_regression():
    baseline = {"measurements": {"case": {"seconds": 1.0, "peak_mb": 10.0, "checksum": 2.0}}}
    changed = {"measurements": {"case": {"seconds": 1.0, "peak_mb": 10.0, "checksum": 3.0}}}
    slower = {"measurements": {"case": {"seconds": 1.2, "peak_mb": 10.0, "checksum": 2.0}}}
    assert compare(changed, baseline, 0.10) == ["case: numerical checksum changed"]
    assert compare(slower, baseline, 0.10)
