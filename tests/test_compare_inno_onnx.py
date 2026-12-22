import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "compare_inno_onnx", Path(__file__).resolve().parents[1] / "local_test" / "compare_inno_onnx.py"
)
assert SPEC and SPEC.loader
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


@pytest.fixture
def synthesis_metrics():
    # Observed in build-release #87 for the synthetic harmonic reference.
    return {
        "length_equal": True,
        "duration_timing_equal": True,
        "correlation": 0.9988626408876219,
        "mean_abs_error": 0.0021031786376651384,
        "rms_delta": 3.11937601550627e-06,
        "peak_delta": 0.0075070858001708984,
    }


def test_synthesis_accepts_small_decoder_phase_differences(synthesis_metrics):
    assert compare._synthesis_within_tolerance(synthesis_metrics)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("length_equal", False),
        ("duration_timing_equal", False),
        ("correlation", 0.994),
        ("mean_abs_error", 0.006),
        ("rms_delta", 0.002),
        ("peak_delta", 0.021),
    ],
)
def test_synthesis_rejects_out_of_tolerance_metrics(synthesis_metrics, field, value):
    synthesis_metrics[field] = value
    assert not compare._synthesis_within_tolerance(synthesis_metrics)
