# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V2 logits processor for Whisper timestamp tokens.

Enable it with ``--logits-processors
vllm.model_executor.models.whisper_logits:WhisperTimestampLogitsProcessor``
and pass the token ids in ``SamplingParams.extra_args``:

* ``whisper_timestamp_begin``: id of ``<|0.00|>`` (defaults to
  ``whisper_no_timestamps_token_id + 1``).
* ``whisper_no_timestamps_token_id``: id of ``<|notimestamps|>``.
* ``whisper_eos_token_id``: EOS id.
* ``whisper_max_initial_timestamp_index``: optional cap on the first timestamp.

Requests without those keys are left unchanged, so the processor can be
registered on an engine that also serves other models.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.model_executor.models.whisper_timestamp import (
    apply_whisper_timestamp_logits_batch,
)
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsProcessor,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.logits_processor.interface import (
        LogitsContext,
        LogitsProcRequestState,
    )

logger = init_logger(__name__)

_BEGIN = "whisper_timestamp_begin"
_NO_TIMESTAMPS = "whisper_no_timestamps_token_id"
_EOS = "whisper_eos_token_id"
_MAX_INITIAL = "whisper_max_initial_timestamp_index"


class WhisperTimestampLogitsProcessor(LogitsProcessor):
    """Per-row Whisper timestamp mask. See ``whisper_timestamp``.

    Slot config lives in GPU tensors filled from pinned host memory when the
    request is admitted. ``apply`` only indexes those tensors. It does not
    build a tensor from a Python list, which would sync the host to the GPU
    on every step.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        req_states: LogitsProcRequestState,
    ) -> None:
        del vllm_config
        self.req_states = req_states
        n = req_states.max_num_reqs
        device = req_states.device
        pin = device.type == "cuda" and torch.cuda.is_available()
        self._begin_cpu = torch.zeros(n, dtype=torch.long, pin_memory=pin)
        self._no_ts_cpu = torch.zeros(n, dtype=torch.long, pin_memory=pin)
        self._eos_cpu = torch.zeros(n, dtype=torch.long, pin_memory=pin)
        self._cap_cpu = torch.full((n,), -1, dtype=torch.long, pin_memory=pin)
        self._active_cpu = torch.zeros(n, dtype=torch.bool, pin_memory=pin)
        self._active_np = self._active_cpu.numpy()
        self._begin_gpu = torch.zeros(n, dtype=torch.long, device=device)
        self._no_ts_gpu = torch.zeros(n, dtype=torch.long, device=device)
        self._eos_gpu = torch.zeros(n, dtype=torch.long, device=device)
        self._cap_gpu = torch.full((n,), -1, dtype=torch.long, device=device)
        self._active_gpu = torch.zeros(n, dtype=torch.bool, device=device)
        self._dirty = False
        self._copy_non_blocking = device.type == "cuda"

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra = sampling_params.extra_args
        if not extra or _NO_TIMESTAMPS not in extra:
            return
        for key in (_NO_TIMESTAMPS, _EOS):
            _require_int(extra, key)
        if _BEGIN in extra:
            _require_int(extra, _BEGIN)
        if _MAX_INITIAL in extra and extra[_MAX_INITIAL] is not None:
            _require_int(extra, _MAX_INITIAL)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        extra = sampling_params.extra_args or {}
        if _NO_TIMESTAMPS not in extra or _EOS not in extra:
            self._clear_slot(req_idx)
            return False
        no_timestamps = int(extra[_NO_TIMESTAMPS])
        cap = extra.get(_MAX_INITIAL)
        self._begin_cpu[req_idx] = int(extra.get(_BEGIN, no_timestamps + 1))
        self._no_ts_cpu[req_idx] = no_timestamps
        self._eos_cpu[req_idx] = int(extra[_EOS])
        self._cap_cpu[req_idx] = -1 if cap is None else int(cap)
        self._active_np[req_idx] = True
        self._dirty = True
        return True

    def apply_staged_writes(self) -> None:
        if not self._dirty:
            return
        non_blocking = self._copy_non_blocking
        self._begin_gpu.copy_(self._begin_cpu, non_blocking=non_blocking)
        self._no_ts_gpu.copy_(self._no_ts_cpu, non_blocking=non_blocking)
        self._eos_gpu.copy_(self._eos_cpu, non_blocking=non_blocking)
        self._cap_gpu.copy_(self._cap_cpu, non_blocking=non_blocking)
        self._active_gpu.copy_(self._active_cpu, non_blocking=non_blocking)
        self._dirty = False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        try:
            return self._apply_impl(logits, ctx)
        except Exception:
            # A bad row used to raise out of the sampler and kill every
            # request on the engine. Leave this step unmasked instead.
            logger.exception(
                "Whisper timestamp processor failed; leaving this step's "
                "logits unchanged."
            )
            return logits

    def _apply_impl(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        n = len(ctx.idx_mapping_np)
        if n == 0 or not self._active_np[ctx.idx_mapping_np].any():
            return logits
        # CUDA graphs pad seq_lens_upper_bound past the real request count.
        # idx_mapping and pos are one entry per real request (no spec decode).
        n = min(
            n,
            logits.shape[0],
            int(ctx.idx_mapping.shape[0]),
            int(ctx.pos.shape[0]),
        )
        if n == 0 or not self._active_np[ctx.idx_mapping_np[:n]].any():
            return logits
        slots = ctx.idx_mapping[:n]
        prompt_lens = self.req_states.prompt_len.gpu[slots].to(dtype=torch.long)
        # Exact length of the token being sampled. pos is already on device.
        seq_lens = ctx.pos[:n].to(dtype=torch.long) + 1
        token_ids = self.req_states.all_token_ids.gpu[slots]
        uniform = self._uniform_begin(ctx.idx_mapping_np[:n])
        apply_whisper_timestamp_logits_batch(
            token_ids,
            logits[:n],
            prompt_lens,
            seq_lens,
            self._begin_gpu[slots],
            self._no_ts_gpu[slots],
            self._eos_gpu[slots],
            self._cap_gpu[slots],
            self._active_gpu[slots],
            uniform_timestamp_begin=uniform,
        )
        return logits

    def _uniform_begin(self, idx_np: np.ndarray) -> int | None:
        active = self._active_np[idx_np]
        if not active.any():
            return None
        begins = self._begin_cpu.numpy()[idx_np][active]
        first = int(begins[0])
        if np.all(begins == first):
            return first
        return None

    def _clear_slot(self, req_idx: int) -> None:
        self._active_np[req_idx] = False
        self._begin_cpu[req_idx] = 0
        self._no_ts_cpu[req_idx] = 0
        self._eos_cpu[req_idx] = 0
        self._cap_cpu[req_idx] = -1
        self._dirty = True


def _require_int(extra: dict[str, Any], key: str) -> None:
    value = extra.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an int, got {value!r}")
