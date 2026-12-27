"""Shared inference runtime selection helpers."""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from typing import Any, Literal

InferenceBackend = Literal["auto", "torch", "onnx"]
ExecutionProvider = Literal["auto", "cpu", "cuda", "coreml"]

_UNSET: Any = object()
_torch_module: Any = _UNSET
_ort_module: Any = _UNSET


def is_torch_available() -> bool:
    """Return whether torch is installed without eagerly importing it."""
    if _torch_module is not _UNSET:
        return _torch_module is not None
    if "torch" in sys.modules:
        return sys.modules["torch"] is not None
    return importlib.util.find_spec("torch") is not None


def is_onnx_available() -> bool:
    """Return whether onnxruntime is installed without eagerly importing it."""
    if _ort_module is not _UNSET:
        return _ort_module is not None
    if "onnxruntime" in sys.modules:
        return sys.modules["onnxruntime"] is not None
    return importlib.util.find_spec("onnxruntime") is not None


def get_torch() -> Any:
    """Lazily import and return the torch module, or None if unavailable."""
    global _torch_module
    if _torch_module is _UNSET:
        try:
            import torch as _torch

            _torch_module = _torch
        except ImportError:  # pragma: no cover - exercised in CPU-only runtime images
            _torch_module = None
    return _torch_module


def from_pretrained_local_first(loader: Any, source: str, **kwargs: Any) -> Any:
    """``loader.from_pretrained`` from the local Hugging Face cache; the Hub only on a miss.

    Without ``local_files_only`` transformers HEADs the Hub for every file even when
    the model is fully cached, and huggingface_hub retries a dead Hub for ~46 s per
    model (166 s when packets are dropped). Refresh a cached model with
    ``huggingface-cli download <repo>``.
    """
    try:
        return loader.from_pretrained(source, local_files_only=True, **kwargs)
    except OSError:
        return loader.from_pretrained(source, **kwargs)


def get_ort() -> Any:
    """Lazily import and return the onnxruntime module, or None if unavailable."""
    global _ort_module
    if _ort_module is _UNSET:
        try:
            import onnxruntime as _ort

            _ort_module = _ort
        except ImportError:  # pragma: no cover - exercised in local/dev installs without ORT
            _ort_module = None
    return _ort_module


def __getattr__(name: str) -> Any:
    """Lazy backward-compatible module attributes for torch/onnxruntime."""
    if name == "torch":
        return get_torch()
    if name == "ort":
        return get_ort()
    if name == "TORCH_AVAILABLE":
        return is_torch_available()
    if name == "ONNX_AVAILABLE":
        return is_onnx_available()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class RuntimeSelection:
    """Resolved runtime for a model invocation."""

    backend: Literal["torch", "onnx"]
    accelerator: Literal["cpu", "cuda", "mps", "coreml"]
    torch_device: str | None = None
    onnx_provider: str | None = None


def torch_cuda_available() -> bool:
    """Return whether CUDA is available to torch."""
    if sys.platform == "darwin" and "torch" not in sys.modules:
        return False
    if not is_torch_available():
        return False
    torch_mod = get_torch()
    return bool(torch_mod is not None and torch_mod.cuda.is_available())


def torch_mps_available() -> bool:
    """Return whether MPS is available to torch."""
    if not is_torch_available():
        return False
    torch_mod = get_torch()
    return bool(torch_mod is not None and torch_mod.backends.mps.is_available())


def gpu_available() -> bool:
    """Expose GPU availability for health/status endpoints without eager torch import."""
    if "torch" not in sys.modules:
        if sys.platform == "darwin":
            return False
        # /dev/dxg: WSL2 exposes the GPU through DirectX, not the NVIDIA device nodes.
        if sys.platform.startswith("linux") and not any(
            os.path.exists(dev) for dev in ("/dev/nvidiactl", "/dev/dxg")
        ):
            return False
    return torch_cuda_available()


def onnx_session_options() -> Any:
    """ORT session options whose intra-op pool honours OMP_NUM_THREADS.

    ORT sizes its pool from the visible CPUs and ignores both OMP_NUM_THREADS and a
    container's CPU quota, so under docker-compose's `cpus: 2` it runs one thread per
    VM CPU and gets throttled. Unset, ORT keeps its own default.
    """
    import onnxruntime  # local: independent of how this module exposes `ort`

    options = onnxruntime.SessionOptions()
    threads = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if threads.isdigit():
        options.intra_op_num_threads = int(threads)
    return options


def _ensure_torch_available() -> None:
    if not is_torch_available() or get_torch() is None:
        raise RuntimeError(
            "Torch backend requested but 'torch' is not installed. "
            "Install torch or switch the backend to ONNX."
        )


def _ensure_onnx_available() -> None:
    if not is_onnx_available() or get_ort() is None:
        raise RuntimeError(
            "ONNX backend requested but 'onnxruntime' is not installed. "
            "Install onnxruntime or switch the backend to torch."
        )


def resolve_runtime(
    backend: InferenceBackend,
    device: str,
    execution_provider: ExecutionProvider,
) -> RuntimeSelection:
    """Resolve the concrete runtime to use for inference."""
    if backend == "torch":
        _ensure_torch_available()
        return _resolve_torch_runtime(device)

    if backend == "onnx":
        _ensure_onnx_available()
        return _resolve_onnx_runtime(device, execution_provider)

    if device == "cuda":
        _ensure_torch_available()
        return _resolve_torch_runtime(device)
    if device == "mps":
        _ensure_torch_available()
        return _resolve_torch_runtime(device)
    if execution_provider != "auto":
        _ensure_onnx_available()
        return _resolve_onnx_runtime(device, execution_provider)

    if torch_cuda_available():
        return RuntimeSelection(
            backend="torch",
            accelerator="cuda",
            torch_device="cuda",
        )
    if torch_mps_available():
        return RuntimeSelection(
            backend="torch",
            accelerator="mps",
            torch_device="mps",
        )
    if is_onnx_available() and get_ort() is not None:
        return RuntimeSelection(
            backend="onnx",
            accelerator="cpu",
            onnx_provider="CPUExecutionProvider",
        )

    _ensure_torch_available()
    return RuntimeSelection(
        backend="torch",
        accelerator="cpu",
        torch_device="cpu",
    )


def _resolve_torch_runtime(device: str) -> RuntimeSelection:
    _ensure_torch_available()

    if device == "auto":
        if torch_cuda_available():
            return RuntimeSelection(
                backend="torch",
                accelerator="cuda",
                torch_device="cuda",
            )
        if torch_mps_available():
            return RuntimeSelection(
                backend="torch",
                accelerator="mps",
                torch_device="mps",
            )
        return RuntimeSelection(
            backend="torch",
            accelerator="cpu",
            torch_device="cpu",
        )

    if device == "cuda":
        if not torch_cuda_available():
            raise RuntimeError("Torch CUDA backend requested but CUDA is unavailable.")
        return RuntimeSelection(
            backend="torch",
            accelerator="cuda",
            torch_device="cuda",
        )

    if device == "mps":
        if not torch_mps_available():
            raise RuntimeError("Torch MPS backend requested but MPS is unavailable.")
        return RuntimeSelection(
            backend="torch",
            accelerator="mps",
            torch_device="mps",
        )

    return RuntimeSelection(
        backend="torch",
        accelerator="cpu",
        torch_device="cpu",
    )


def _resolve_onnx_runtime(
    device: str,
    execution_provider: ExecutionProvider,
) -> RuntimeSelection:
    _ensure_onnx_available()
    ort_mod = get_ort()

    if execution_provider != "auto":
        provider = _provider_name(execution_provider)
    elif device == "cuda":
        provider = "CUDAExecutionProvider"
    elif device == "mps":
        provider = "CoreMLExecutionProvider"
    else:
        provider = "CPUExecutionProvider"

    accelerator = _accelerator_name(provider)
    available_providers = set(ort_mod.get_available_providers())
    if provider not in available_providers:
        if provider == "CPUExecutionProvider":
            raise RuntimeError("ONNX CPU provider is unavailable in this environment.")
        raise RuntimeError(
            f"Requested ONNX provider '{provider}' is unavailable. "
            f"Available providers: {sorted(available_providers)}"
        )

    return RuntimeSelection(
        backend="onnx",
        accelerator=accelerator,
        onnx_provider=provider,
    )


def _provider_name(execution_provider: ExecutionProvider) -> str:
    return {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "coreml": "CoreMLExecutionProvider",
    }.get(execution_provider, "CPUExecutionProvider")


def _accelerator_name(provider: str) -> Literal["cpu", "cuda", "coreml"]:
    return {
        "CUDAExecutionProvider": "cuda",
        "CoreMLExecutionProvider": "coreml",
    }.get(provider, "cpu")
