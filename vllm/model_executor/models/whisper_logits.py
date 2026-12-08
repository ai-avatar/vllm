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
    try_apply_whisper_timestamp_indexed,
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
_SUPPRESS_BLANK = "whisper_suppress_blank"
_BLANK_TOKEN_ID = "whisper_blank_token_id"


class WhisperTimestampLogitsProcessor(LogitsProcessor):
    """Per-row Whisper timestamp and step-0 blank mask. See ``whisper_timestamp``.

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
        self._blank_cpu = torch.full((n,), -1, dtype=torch.long, pin_memory=pin)
        self._active_cpu = torch.zeros(n, dtype=torch.bool, pin_memory=pin)
        self._active_np = self._active_cpu.numpy()
        self._suppress_blank_cpu = torch.zeros(n, dtype=torch.bool, pin_memory=pin)
        self._suppress_blank_np = self._suppress_blank_cpu.numpy()
        self._begin_gpu = torch.zeros(n, dtype=torch.long, device=device)
        self._no_ts_gpu = torch.zeros(n, dtype=torch.long, device=device)
        self._eos_gpu = torch.zeros(n, dtype=torch.long, device=device)
        self._cap_gpu = torch.full((n,), -1, dtype=torch.long, device=device)
        self._blank_gpu = torch.full((n,), -1, dtype=torch.long, device=device)
        self._active_gpu = torch.zeros(n, dtype=torch.bool, device=device)
        self._suppress_blank_gpu = torch.zeros(n, dtype=torch.bool, device=device)
        # The fused mask kernel indexes int flags. Filled with the bool copies,
        # only when a request is admitted.
        self._active_i32_gpu = torch.zeros(n, dtype=torch.int32, device=device)
        self._suppress_blank_i32_gpu = torch.zeros(n, dtype=torch.int32, device=device)
        self._dirty = False
        self._copy_non_blocking = device.type == "cuda"
        # Empty unless a test injects a per-slot failure. The hot path only
        # checks that the set is empty.
        self._fail_slots: set[int] = set()
        self._beam_slots: set[int] = set()
        self._failures: list[tuple[int, str]] = []
        self.failure_count = 0

    # Tests set this to fail every beam row. Unset, apply does not read it
    # beyond the boolean check below.
    fail_beam_requests: bool = False

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra = sampling_params.extra_args
        if not extra:
            return
        if _SUPPRESS_BLANK in extra and not isinstance(extra[_SUPPRESS_BLANK], bool):
            raise ValueError(
                f"{_SUPPRESS_BLANK} must be a bool, got {extra[_SUPPRESS_BLANK]!r}"
            )
        has_ts = _NO_TIMESTAMPS in extra
        sb_enabled = bool(extra.get(_SUPPRESS_BLANK, False))
        if not has_ts and not sb_enabled:
            return
        _require_int(extra, _EOS)
        if has_ts:
            _require_int(extra, _NO_TIMESTAMPS)
            if _BEGIN in extra:
                _require_int(extra, _BEGIN)
            if _MAX_INITIAL in extra and extra[_MAX_INITIAL] is not None:
                _require_int(extra, _MAX_INITIAL)
        if _BLANK_TOKEN_ID in extra and extra[_BLANK_TOKEN_ID] is not None:
            _require_int(extra, _BLANK_TOKEN_ID)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        width = sampling_params.beam_width or 0
        if width > 1:
            self._beam_slots.add(req_idx)
        else:
            self._beam_slots.discard(req_idx)
        extra = sampling_params.extra_args or {}
        has_ts = _NO_TIMESTAMPS in extra and _EOS in extra
        sb_enabled = bool(extra.get(_SUPPRESS_BLANK, False)) and _EOS in extra
        if not has_ts and not sb_enabled:
            self._clear_slot(req_idx)
            return False
        self._eos_cpu[req_idx] = int(extra[_EOS])
        blank = extra.get(_BLANK_TOKEN_ID)
        self._blank_cpu[req_idx] = -1 if blank is None else int(blank)
        self._suppress_blank_np[req_idx] = sb_enabled
        if has_ts:
            no_timestamps = int(extra[_NO_TIMESTAMPS])
            cap = extra.get(_MAX_INITIAL)
            self._begin_cpu[req_idx] = int(extra.get(_BEGIN, no_timestamps + 1))
            self._no_ts_cpu[req_idx] = no_timestamps
            self._cap_cpu[req_idx] = -1 if cap is None else int(cap)
            self._active_np[req_idx] = True
        else:
            self._begin_cpu[req_idx] = 0
            self._no_ts_cpu[req_idx] = 0
            self._cap_cpu[req_idx] = -1
            self._active_np[req_idx] = False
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
        self._blank_gpu.copy_(self._blank_cpu, non_blocking=non_blocking)
        self._active_gpu.copy_(self._active_cpu, non_blocking=non_blocking)
        self._suppress_blank_gpu.copy_(
            self._suppress_blank_cpu, non_blocking=non_blocking
        )
        self._active_i32_gpu.copy_(
            self._active_cpu.to(dtype=torch.int32), non_blocking=non_blocking
        )
        self._suppress_blank_i32_gpu.copy_(
            self._suppress_blank_cpu.to(dtype=torch.int32),
            non_blocking=non_blocking,
        )
        self._dirty = False

    def _any_enabled(self, idx_np: np.ndarray) -> bool:
        return bool(
            self._active_np[idx_np].any() or self._suppress_blank_np[idx_np].any()
        )

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        n = self._row_count(logits, ctx)
        if n == 0:
            return logits
        if self._fail_slots or (
            type(self).fail_beam_requests and self._beam_failure_in(ctx, n)
        ):
            return self._apply_isolated(logits, ctx, n)
        if not self._any_enabled(ctx.idx_mapping_np[:n]):
            return logits
        try:
            return self._apply_impl(logits, ctx)
        except Exception:
            # A bad row used to raise out of the sampler and kill the engine,
            # and a catch-all used to return unconstrained logits. Retry each
            # row. A row that still fails is recorded and masked to -inf so
            # it cannot be sampled. The scheduler finishes that request.
            logger.exception(
                "Whisper timestamp processor failed; failing the affected requests."
            )
            return self._apply_isolated(logits, ctx, n)

    def take_failures(self) -> list[tuple[int, str]]:
        """Batch-row failures since the last call, then clear them."""
        failed = self._failures
        self._failures = []
        return failed

    def _record_failure(self, row: int, message: str) -> None:
        self._failures.append((row, message))
        self.failure_count += 1

    def _row_count(self, logits: torch.Tensor, ctx: LogitsContext) -> int:
        # CUDA graphs pad seq_lens_upper_bound past the real request count.
        # idx_mapping and pos are one entry per real request (no spec decode).
        n = len(ctx.idx_mapping_np)
        return min(
            n,
            logits.shape[0],
            int(ctx.idx_mapping.shape[0]),
            int(ctx.pos.shape[0]),
        )

    def _apply_impl(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        n = self._row_count(logits, ctx)
        if n == 0 or not self._any_enabled(ctx.idx_mapping_np[:n]):
            return logits
        slots = ctx.idx_mapping[:n]
        if try_apply_whisper_timestamp_indexed(
            logits[:n],
            self.req_states.all_token_ids.gpu,
            slots,
            self.req_states.prompt_len.gpu,
            ctx.pos[:n],
            self._begin_gpu,
            self._no_ts_gpu,
            self._eos_gpu,
            self._cap_gpu,
            self._active_i32_gpu,
            blank_token_id=self._blank_gpu,
            suppress_blank=self._suppress_blank_i32_gpu,
        ):
            return logits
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
            suppress_blank=self._suppress_blank_gpu[slots],
            blank_token_id=self._blank_gpu[slots],
        )
        return logits

    def _apply_isolated(
        self, logits: torch.Tensor, ctx: LogitsContext, n: int
    ) -> torch.Tensor:
        """Mask each row on its own. A failed row does not unmask the others."""
        for row in range(n):
            slot = int(ctx.idx_mapping_np[row])
            if slot in self._fail_slots or (
                type(self).fail_beam_requests and slot in self._beam_slots
            ):
                self._record_failure(
                    row, "injected Whisper timestamp processor failure"
                )
                logits[row].fill_(float("-inf"))
                continue
            if not (self._active_np[slot] or self._suppress_blank_np[slot]):
                continue
            try:
                self._apply_impl(logits[row : row + 1], self._slice_ctx(ctx, row))
            except Exception as exc:
                logger.exception(
                    "Whisper timestamp processor failed for batch row %s.", row
                )
                self._record_failure(row, str(exc))
                logits[row].fill_(float("-inf"))
        return logits

    @staticmethod
    def _slice_ctx(ctx: LogitsContext, row: int) -> LogitsContext:
        from vllm.v1.worker.gpu.sample.logits_processor.interface import (
            LogitsContext,
        )

        return LogitsContext(
            expanded_idx_mapping=ctx.expanded_idx_mapping[row : row + 1],
            idx_mapping=ctx.idx_mapping[row : row + 1],
            idx_mapping_np=ctx.idx_mapping_np[row : row + 1],
            expanded_local_pos=ctx.expanded_local_pos[row : row + 1],
            input_ids=ctx.input_ids[row : row + 1],
            pos=ctx.pos[row : row + 1],
            seq_lens_upper_bound_np=ctx.seq_lens_upper_bound_np[row : row + 1],
        )

    def _uniform_begin(self, idx_np: np.ndarray) -> int | None:
        active = self._active_np[idx_np]
        if not active.any():
            return None
        begins = self._begin_cpu.numpy()[idx_np][active]
        first = int(begins[0])
        if np.all(begins == first):
            return first
        return None

    def _beam_failure_in(self, ctx: LogitsContext, n: int) -> bool:
        if not type(self).fail_beam_requests or n == 0:
            return False
        return any(int(ctx.idx_mapping_np[row]) in self._beam_slots for row in range(n))

    def _clear_slot(self, req_idx: int) -> None:
        self._active_np[req_idx] = False
        self._suppress_blank_np[req_idx] = False
        self._begin_cpu[req_idx] = 0
        self._no_ts_cpu[req_idx] = 0
        self._eos_cpu[req_idx] = 0
        self._cap_cpu[req_idx] = -1
        self._blank_cpu[req_idx] = -1
        self._dirty = True


def collect_logits_processor_failures(
    processors: list[Any], req_ids: list[str]
) -> dict[str, str]:
    """Map processor batch-row failures onto request ids.

    The first failure for a request wins. Rows outside the batch are ignored.
    """
    errors: dict[str, str] = {}
    for processor in processors:
        take = getattr(processor, "take_failures", None)
        if take is None:
            continue
        for row, message in take():
            if not 0 <= row < len(req_ids):
                continue
            req_id = req_ids[row]
            errors.setdefault(req_id, f"Whisper timestamp processor failed: {message}")
    return errors


def _require_int(extra: dict[str, Any], key: str) -> None:
    value = extra.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an int, got {value!r}")
