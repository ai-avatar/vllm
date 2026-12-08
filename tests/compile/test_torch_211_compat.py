# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from vllm.compilation.backends import split_graph
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
from vllm.platforms import current_platform


def _split_kwargs(monkeypatch, version: str) -> dict:
    captured: list[dict] = []
    real = torch.fx.passes.split_module.split_module

    def record(*args, **kwargs):
        captured.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr("torch.fx.passes.split_module.split_module", record)
    monkeypatch.setattr(torch, "__version__", version)

    def model_fn(x):
        return torch.relu(x)

    split_graph(make_fx(model_fn)(torch.randn(2, 2)), [])
    assert len(captured) == 1
    return captured[0]


def test_split_module_omits_tuple_return_on_torch_211(monkeypatch):
    kwargs = _split_kwargs(monkeypatch, "2.11.0+cu129")
    assert kwargs["keep_original_order"] is True
    assert "tuple_return" not in kwargs


def test_split_module_passes_tuple_return_on_torch_212(monkeypatch):
    kwargs = _split_kwargs(monkeypatch, "2.12.0+cu129")
    assert kwargs["tuple_return"] is True


def _cleanup_with_accelerator(monkeypatch, accel) -> None:
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr("vllm.triton_utils.HAS_TRITON", False)
    monkeypatch.setattr("vllm.distributed.parallel_state.torch.accelerator", accel)
    cleanup_dist_env_and_memory()


def test_cleanup_skips_missing_empty_host_cache(monkeypatch):
    calls: list[str] = []

    class _Accel:
        @staticmethod
        def empty_cache():
            calls.append("empty_cache")

    _cleanup_with_accelerator(monkeypatch, _Accel)
    assert calls == ["empty_cache"]


def test_cleanup_empties_host_cache_when_present(monkeypatch):
    calls: list[str] = []

    class _Accel:
        @staticmethod
        def empty_cache():
            calls.append("empty_cache")

        @staticmethod
        def empty_host_cache():
            calls.append("empty_host_cache")

    _cleanup_with_accelerator(monkeypatch, _Accel)
    assert calls == ["empty_cache", "empty_host_cache"]
