import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "compare_inno_onnx", Path(__file__).resolve().parents[1] / "local_test" / "compare_inno_onnx.py"
)
assert SPEC and SPEC.loader
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


def test_synthesis_comparison_uses_matching_onnx_random_streams(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    helper = onnx.helper
    tensor = onnx.TensorProto
    value = helper.make_tensor_value_info("x", tensor.FLOAT, [100])
    output = helper.make_tensor_value_info("y", tensor.FLOAT, [100])
    graph = helper.make_graph(
        [helper.make_node("RandomNormalLike", ["x"], ["y"])],
        "random_decoder",
        [value],
        [output],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)

    class Config:
        def __init__(self, **kwargs):
            pass

    class Pipeline:
        def __init__(self, config):
            self.session = ort.InferenceSession(model.SerializeToString())

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run(self, *args, **kwargs):
            audio = self.session.run(None, {"x": np.zeros(100, dtype=np.float32)})[0]
            return types.SimpleNamespace(audio=audio, phoneme_segments=[])

    pykokoro = types.ModuleType("pykokoro")
    pykokoro.GenerationConfig = Config
    pykokoro.PipelineConfig = Config
    pykokoro.KokoroPipeline = Pipeline
    tokenizer = types.ModuleType("pykokoro.tokenizer")
    tokenizer.TokenizerConfig = Config
    monkeypatch.setitem(sys.modules, "pykokoro", pykokoro)
    monkeypatch.setitem(sys.modules, "pykokoro.tokenizer", tokenizer)
    (tmp_path / "kokoro-v1.0.onnx").touch()
    (tmp_path / "vocab-v1.0.json").touch()

    pack = np.zeros((510, 1, 256), dtype=np.float32)
    metrics = compare._synthesis_pack_metrics(pack, pack, asset_dir=tmp_path, text="test")

    assert metrics["within_tolerance"]
    assert metrics["mean_abs_error"] == 0
