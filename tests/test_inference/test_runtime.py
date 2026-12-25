"""Tests for ONNX Runtime thread sizing."""

import pytest

pytest.importorskip("onnxruntime")

from src.inference.runtime import onnx_session_options  # noqa: E402


@pytest.mark.parametrize(
    ("env", "threads"),
    [(None, 0), ("2", 2), ("4,2", 4), ("", 0), ("auto", 0)],
)
def test_onnx_session_options_honours_omp_num_threads(monkeypatch, env, threads):
    if env is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", env)
    assert onnx_session_options().intra_op_num_threads == threads
