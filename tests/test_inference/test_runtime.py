"""Tests for inference runtime selection and ONNX Runtime thread sizing."""

import pytest

from src.inference import runtime


@pytest.mark.parametrize(
    ("cuda", "mps", "ort", "expected"),
    [
        (True, True, True, ("torch", "cuda")),
        (False, True, True, ("torch", "mps")),  # native Apple Silicon run
        (False, False, True, ("onnx", "cpu")),  # Linux container image
        (False, False, False, ("torch", "cpu")),
    ],
)
def test_auto_prefers_gpu_then_onnx_then_torch_cpu(monkeypatch, cuda, mps, ort, expected):
    monkeypatch.setattr(runtime, "torch_cuda_available", lambda: cuda)
    monkeypatch.setattr(runtime, "torch_mps_available", lambda: mps)
    monkeypatch.setattr(runtime, "is_onnx_available", lambda: ort)
    monkeypatch.setattr(runtime, "get_ort", lambda: object() if ort else None)
    monkeypatch.setattr(runtime, "is_torch_available", lambda: True)
    monkeypatch.setattr(runtime, "get_torch", lambda: object())
    selected = runtime.resolve_runtime("auto", "auto", "auto")
    assert (selected.backend, selected.accelerator) == expected


@pytest.mark.parametrize(
    ("env", "threads"),
    [(None, 0), ("2", 2), ("4,2", 4), ("", 0), ("auto", 0)],
)
def test_onnx_session_options_honours_omp_num_threads(monkeypatch, env, threads):
    pytest.importorskip("onnxruntime")
    if env is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", env)
    assert runtime.onnx_session_options().intra_op_num_threads == threads


@pytest.mark.parametrize("cached", [True, False])
def test_from_pretrained_local_first_hits_the_hub_only_on_a_cache_miss(cached):
    calls = []

    class Loader:
        @staticmethod
        def from_pretrained(source, **kwargs):
            calls.append(kwargs)
            if kwargs.get("local_files_only") and not cached:
                raise OSError("not in the local cache")
            return source

    assert runtime.from_pretrained_local_first(Loader, "repo/model", model_max_length=8) == (
        "repo/model"
    )
    expected = [{"local_files_only": True, "model_max_length": 8}]
    if not cached:
        expected.append({"model_max_length": 8})
    assert calls == expected
